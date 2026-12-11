"""Host policy and SM120 CUDA tests for decode MoE PDL, route planning, W4A16 occupancy, and inline CSF."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import pytest
import torch
import triton
import triton.language as tl

from b12x._lib.compile_plan import load_programs, program_keys
from b12x._lib.program_cache import PreparationProgramCache
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe import fused_moe
from b12x.moe._shared.kernels.dynamic import kernel as dynamic_kernel_module
from b12x.moe._shared.kernels.reference import moe_reference_nvfp4
from b12x.moe._shared.kernels.w4a16 import route_pack as route_pack_module
from b12x.moe._shared.kernels.w4a16.host import route_pack_capacity
from b12x.moe.fused_moe import _impl, _preparation, _tuning
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
)

from .test_cute_migration_moe_standard_corpus import (
    _assert_oracle,
    _make_inputs,
    _make_nvfp4_weights,
)
from .test_w4a16_csf_tp6 import _logical_scales, _planes, _swizzled
from .test_w4a16_route_pack import _expected_route_pack
from ..conftest import require_b12x

_BASE_QWEN_QUERY = _tuning.MoeDecodeQuery(
    quant_mode="nvfp4",
    quant_modes=("nvfp4",),
    source_format="modelopt_nvfp4",
    activation="silu",
    num_experts=512,
    hidden_size=2560,
    intermediate_size=320,
    top_k=10,
    num_tokens=1,
    routed_rows=10,
    io_dtype="bfloat16",
    output_layout="token",
    deterministic_output=False,
    shared_input_scales=True,
    csf_inline_scales=False,
    weight_layouts=("modelopt",),
    controls=FrozenMapping(),
    route_num_experts=0,
    route_logits_dtype=None,
    apply_router_weight_on_input=False,
    collect_activation_amax=False,
    swiglu_limit=None,
    swiglu_alpha=None,
    swiglu_beta=None,
    w13_layout="w13",
    w4a16_weight_layout=None,
    w4a16_scale_format=None,
    w4a16_block_size_m=None,
    fast_math=False,
    numerical_recipe=None,
)


def _qwen_nvfp4_query(
    *,
    num_tokens: int,
    num_experts: int = 512,
    top_k: int = 10,
    intermediate_size: int = 320,
    deterministic_output: bool = False,
    csf_inline_scales: bool = False,
) -> _tuning.MoeDecodeQuery:
    return replace(
        _BASE_QWEN_QUERY,
        num_experts=num_experts,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_tokens=num_tokens,
        routed_rows=num_tokens * top_k,
        deterministic_output=deterministic_output,
        csf_inline_scales=csf_inline_scales,
    )


def _qwen_w4a16_csf_query(
    *,
    num_tokens: int,
    num_experts: int = 512,
    top_k: int = 10,
    intermediate_size: int = 320,
    controls: FrozenMapping = FrozenMapping(),
) -> _tuning.MoeDecodeQuery:
    return replace(
        _BASE_QWEN_QUERY,
        quant_mode="w4a16",
        quant_modes=("w4a16",),
        num_experts=num_experts,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_tokens=num_tokens,
        routed_rows=num_tokens * top_k,
        shared_input_scales=False,
        csf_inline_scales=True,
        weight_layouts=("mma_packed",),
        controls=controls,
        route_num_experts=num_experts,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        w4a16_weight_layout="packed",
        w4a16_scale_format="e4m3_k16",
        fast_math=True,
    )


def test_route_pack_single_cta_thresholds_cover_m64_decode() -> None:
    assert route_pack_module._SORTED_PACK_MAX_ROUTES >= 1024
    assert route_pack_module._SMALL_PREFIX_MAX_PACKED_ROUTES >= 8192
    assert route_pack_module._SMALL_PREFIX_MAX_ROUTE_BLOCKS >= 1024

    numel_cap, max_packed, max_blocks = route_pack_capacity(64 * 10, 8, 512, topk=10)
    assert numel_cap == 640
    assert numel_cap <= route_pack_module._SORTED_PACK_MAX_ROUTES
    assert (
        route_pack_module._next_power_of_2(max_packed)
        <= route_pack_module._SMALL_PREFIX_MAX_PACKED_ROUTES
    )
    assert (
        route_pack_module._next_power_of_2(max_blocks)
        <= route_pack_module._SMALL_PREFIX_MAX_ROUTE_BLOCKS
    )


def test_heuristic_sm120_nvfp4_selects_multi_chunk_triton_planner() -> None:
    sm120 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=110,
        product_name="RTX PRO 5000",
    )
    for tokens in (1, 4):
        cfg_small = _impl._heuristic_moe_decode_config(
            _qwen_nvfp4_query(num_tokens=tokens), sm120
        )
        assert cfg_small.backend == "micro"
        assert cfg_small.route_planner == "internal"

    for tokens in (6, 8, 16, 32, 64, 128, 256):
        query = _qwen_nvfp4_query(num_tokens=tokens)
        cfg = _impl._heuristic_moe_decode_config(query, sm120)
        assert cfg.backend == "dynamic"
        assert cfg.dynamic_tile_m == 16
        assert cfg.dynamic_route_mode == "grouped"
        assert cfg.route_planner == "triton"
        _tuning.validate_moe_decode_config(query, cfg, sm120)

    # Above 4096 routed rows falls back to internal route planning.
    cfg_m512 = _impl._heuristic_moe_decode_config(
        _qwen_nvfp4_query(num_tokens=512), sm120
    )
    assert cfg_m512.backend == "dynamic"
    assert cfg_m512.route_planner == "internal"

    # Deterministic output never selects the Triton route planner.
    cfg_det = _impl._heuristic_moe_decode_config(
        _qwen_nvfp4_query(num_tokens=8, deterministic_output=True), sm120
    )
    assert cfg_det.route_planner == "internal"

    # Promoting dynamic_tile_m from 16 to 32 under CSF resets route_planner to internal.
    csf_promote_query = _qwen_nvfp4_query(
        num_tokens=512,
        num_experts=288,
        top_k=8,
        intermediate_size=1024,
        csf_inline_scales=True,
    )
    cfg_csf = _tuning.TUNING.configure(csf_promote_query, device=sm120).default
    assert cfg_csf.backend == "dynamic"
    assert cfg_csf.dynamic_tile_m == 32
    assert cfg_csf.route_planner == "internal"
    assert cfg_csf.csf_inline_scales is True


def test_w4a16_inline_csf_defaults_stay_at_m16() -> None:
    sm120 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=110,
        product_name="RTX PRO 5000",
    )
    for tokens in (1, 4, 8, 12, 15):
        cfg = _tuning.TUNING.configure(
            _qwen_w4a16_csf_query(num_tokens=tokens), device=sm120, search=False
        ).default
        assert cfg.backend == "w4a16"
        assert cfg.csf_inline_scales is False

    for tokens in (16, 32, 64):
        cfg = _tuning.TUNING.configure(
            _qwen_w4a16_csf_query(num_tokens=tokens), device=sm120, search=False
        ).default
        assert cfg.backend == "w4a16"
        assert cfg.csf_inline_scales is True


def test_plan_execution_w4a16_small_m_occupancy_override_validation(
    monkeypatch,
) -> None:
    from types import SimpleNamespace

    weight_plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=16, hidden_size=256, intermediate_size=128
        ),
    )
    w1 = torch.empty((16, 256, 128), dtype=torch.uint8)
    w2 = torch.empty((16, 256, 64), dtype=torch.uint8)
    s1 = torch.empty((16, 256, 16), dtype=torch.uint8)
    s2 = torch.empty((16, 256, 8), dtype=torch.uint8)
    fake_experts = fused_moe.PreparedExperts(
        plan=weight_plan,
        _impl=_impl.B12XFP4ExpertWeights(
            plan=weight_plan._impl,
            w1_fp4=w1,
            w2_fp4=w2,
            w1_blockscale=s1,
            w2_blockscale=s2,
            w1_alphas=torch.ones(16),
            w2_alphas=torch.ones(16),
            a1_gscale=torch.ones(16),
            a2_gscale=torch.ones(16),
            representation=_impl._PreparedWeightRepresentation(
                quant_mode="w4a16",
                layout=weight_plan._impl.required_weight_layout("w4a16"),
                value=SimpleNamespace(w13=w1, w2=w2, w13_scale=s1, w2_scale=s2),
            ),
        ),
    )
    monkeypatch.delenv("B12X_W4A16_SMALL_M_OCCUPANCY", raising=False)
    plan_default = fused_moe.plan_execution(
        experts=fake_experts,
        capacity=fused_moe.ExecutionCapacity(max_tokens=8, top_k=4),
    )
    assert plan_default.query.controls["w4a16_small_m_occupancy"] == 1

    plan_occ2 = fused_moe.plan_execution(
        experts=fake_experts,
        capacity=fused_moe.ExecutionCapacity(max_tokens=8, top_k=4),
        invocation={"w4a16_small_m_occupancy": 2},
    )
    assert plan_occ2.query.controls["w4a16_small_m_occupancy"] == 2
    assert _tuning.TUNING.encode_query(
        plan_default.query
    ) != _tuning.TUNING.encode_query(plan_occ2.query)

    monkeypatch.setenv("B12X_W4A16_SMALL_M_OCCUPANCY", "2")
    plan_occ1 = fused_moe.plan_execution(
        experts=fake_experts,
        capacity=fused_moe.ExecutionCapacity(max_tokens=8, top_k=4),
        invocation={"w4a16_small_m_occupancy": 1},
    )
    assert plan_occ1.query.controls["w4a16_small_m_occupancy"] == 1

    for bad_type in (True, False, 2.0, "2"):
        with pytest.raises(TypeError, match="w4a16_small_m_occupancy"):
            fused_moe.plan_execution(
                experts=fake_experts,
                capacity=fused_moe.ExecutionCapacity(max_tokens=8, top_k=4),
                invocation={"w4a16_small_m_occupancy": bad_type},
            )
    for bad_val in (0, 3, -1):
        with pytest.raises(ValueError, match="w4a16_small_m_occupancy"):
            fused_moe.plan_execution(
                experts=fake_experts,
                capacity=fused_moe.ExecutionCapacity(max_tokens=8, top_k=4),
                invocation={"w4a16_small_m_occupancy": bad_val},
            )


def test_dynamic_workspace_packs_launch_control_words_contiguously() -> None:
    plan = _impl._plan_core_workspace(
        implementation="dynamic",
        quant_mode="nvfp4",
        state_E=64,
        weight_E=64,
        routed_rows=640,
        max_rows=640,
        k=512,
        n=320,
        num_topk=10,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
    )
    names = [spec.name for spec in plan.tensor_specs[:5]]
    assert names == [
        "row_counts",
        "barrier_count",
        "barrier_epoch",
        "producers_done_count",
        "task_head",
    ]
    for spec in plan.tensor_specs[1:5]:
        assert spec.shape == (1,)


def test_dynamic_kernel_pdl_contract() -> None:
    # AST wait-ordering contract for dynamic/kernel.py lives in
    # test_sm120_decode_pdl.py::test_pdl_ast_contract_all_decode_kernels.
    with pytest.raises(ValueError, match="external_route_plan"):
        dynamic_kernel_module.MoEDynamicKernelBackend(
            sf_vec_size=16,
            mma_tiler_mn=(16, 128),
            external_route_plan=False,
            use_pdl=True,
        )


def test_dynamic_pdl_kill_switch_and_compile_cache_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace

    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    monkeypatch.delenv("B12X_W4A8_COMPACT_PDL", raising=False)
    monkeypatch.delenv("B12X_MOE_PHASE_PDL", raising=False)
    assert (
        _impl._dynamic_pdl_enabled(
            torch.device("cpu"),
            external_route_plan=True,
            quant_mode="nvfp4",
            activation="silu",
        )
        is False
    )

    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 90)
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    assert (
        _impl._dynamic_pdl_enabled(
            0, external_route_plan=True, quant_mode="nvfp4", activation="silu"
        )
        is False
    )

    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    assert (
        _impl._dynamic_pdl_enabled(
            0, external_route_plan=True, quant_mode="nvfp4", activation="silu"
        )
        is True
    )
    assert (
        _impl._dynamic_pdl_enabled(
            0, external_route_plan=False, quant_mode="nvfp4", activation="silu"
        )
        is False
    )
    assert (
        _impl._dynamic_pdl_enabled(
            0, external_route_plan=True, quant_mode="w4a8_mx", activation="silu"
        )
        is False
    )
    assert (
        _impl._dynamic_pdl_enabled(
            0, external_route_plan=True, quant_mode="nvfp4", activation="relu2"
        )
        is False
    )

    for off_val in ("0", "false", "off"):
        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", off_val)
        assert (
            _impl._dynamic_pdl_enabled(
                0, external_route_plan=True, quant_mode="nvfp4", activation="silu"
            )
            is False
        )
        assert _preparation._fused_moe_pdl_key(None, None, None, None, 0) == (
            False,
            False,
            False,
        )

    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    assert _preparation._fused_moe_pdl_key(None, None, None, None, 0) == (
        True,
        True,
        True,
    )
    monkeypatch.setenv("B12X_W4A8_COMPACT_PDL", "0")
    assert _preparation._fused_moe_pdl_key(None, None, None, None, 0) == (
        False,
        True,
        True,
    )
    monkeypatch.delenv("B12X_W4A8_COMPACT_PDL", raising=False)
    monkeypatch.setenv("B12X_MOE_PHASE_PDL", "0")
    assert _preparation._fused_moe_pdl_key(None, None, None, None, 0) == (
        True,
        True,
        False,
    )
    monkeypatch.delenv("B12X_MOE_PHASE_PDL", raising=False)
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    assert _preparation._fused_moe_pdl_key(None, None, None, None, 0) == (
        True,
        True,
        True,
    )

    warmup_kwargs: list[dict[str, object]] = []

    def _fake_warmup(*_args, **kwargs):
        warmup_kwargs.append(kwargs)
        return (kwargs["USE_PDL"], kwargs["launch_pdl"])

    monkeypatch.setattr(torch.cuda, "device", lambda _ordinal: nullcontext())
    monkeypatch.setattr(
        _impl, "_dynamic_route_plan_kernel", SimpleNamespace(warmup=_fake_warmup)
    )
    payload = {
        "num_experts": 64,
        "tile_m": 16,
        "ids_dtype": "int32",
        "use_pdl": True,
    }
    with PreparationProgramCache().activate():
        monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
        entry_default = _preparation.compile_dynamic_route_plan(payload, 0)
        assert entry_default == (True, True)
        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
        assert _preparation.compile_dynamic_route_plan(payload, 0) is entry_default

        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
        entry_off = _preparation.compile_dynamic_route_plan(payload, 0)
        assert entry_off == (False, False)
        assert entry_off is not entry_default
        assert _preparation.compile_dynamic_route_plan(payload, 0) is entry_off
        assert len(warmup_kwargs) == 2

        # Ineligible payloads stay USE_PDL=False regardless of B12X_SM120_CONSUMER_PDL.
        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
        assert _preparation.compile_dynamic_route_plan(
            {**payload, "use_pdl": False}, 0
        ) == (False, False)


@pytest.mark.parametrize("live_routes", [0, 1, 7, 255, 256, 257, 640, 2560, 4096])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("use_pdl", [False, True])
def test_dynamic_route_plan_kernel_multi_chunk_exact(
    live_routes: int, ids_dtype: torch.dtype, use_pdl: bool
) -> None:
    device = require_b12x()
    if use_pdl and torch.cuda.get_device_capability(device)[0] < 12:
        pytest.skip("SM120+ required for PDL")
    num_experts = 512
    tile_m = 16
    block_e = 512
    gen = torch.Generator(device="cpu").manual_seed(7700 + live_routes)
    if live_routes > 0:
        ids_cpu = torch.randint(-4, num_experts + 4, (live_routes,), generator=gen)
        if ids_dtype == torch.int64 and live_routes >= 4:
            ids_cpu[0] = (1 << 32) + 3
            ids_cpu[1] = -(1 << 32) + 5
            ids_cpu[2] = (1 << 63) - 1
            ids_cpu[3] = -(1 << 63)
        topk_ids = ids_cpu.to(dtype=ids_dtype, device=device)
    else:
        ids_cpu = torch.empty((0,), dtype=torch.int64)
        topk_ids = torch.empty((1,), dtype=ids_dtype, device=device)

    row_counts = torch.full((num_experts,), 99, dtype=torch.int32, device=device)
    expert_tile_base = torch.full(
        (num_experts + 1,), -7, dtype=torch.int32, device=device
    )
    barrier_count = torch.tensor([55], dtype=torch.int32, device=device)
    barrier_epoch = torch.tensor([44], dtype=torch.int32, device=device)
    task_head = torch.tensor([33], dtype=torch.int32, device=device)
    p2_task_head = torch.tensor([22], dtype=torch.int32, device=device)

    _impl._dynamic_route_plan_kernel[(1,)](
        topk_ids,
        row_counts,
        expert_tile_base,
        barrier_count,
        barrier_epoch,
        task_head,
        p2_task_head,
        live_routes,
        NUM_EXPERTS=num_experts,
        TILE_M=tile_m,
        BLOCK_E=block_e,
        BLOCK_ROUTES=_impl._DYNAMIC_EXTERNAL_ROUTE_PLAN_BLOCK_ROUTES,
        USE_PDL=use_pdl,
        num_warps=8,
        launch_pdl=use_pdl,
    )
    torch.cuda.synchronize(device)

    assert barrier_count.item() == 0
    assert barrier_epoch.item() == 0
    assert task_head.item() == 0
    assert p2_task_head.item() == 0

    valid_ids = ids_cpu[(ids_cpu >= 0) & (ids_cpu < num_experts)]
    expected_counts = torch.bincount(valid_ids, minlength=num_experts).to(torch.int32)
    expected_tiles = (expected_counts + tile_m - 1) // tile_m
    expected_base = torch.zeros((num_experts + 1,), dtype=torch.int32)
    expected_base[1:] = expected_tiles.cumsum(0)
    assert torch.equal(row_counts.cpu(), expected_counts)
    assert torch.equal(expert_tile_base.cpu(), expected_base)


def test_zero_launch_control_adjacent_and_nonadjacent_cuda_graph() -> None:
    device = require_b12x()
    plan = _impl._plan_core_workspace(
        implementation="dynamic",
        quant_mode="nvfp4",
        state_E=64,
        weight_E=64,
        routed_rows=640,
        max_rows=640,
        k=512,
        n=320,
        num_topk=10,
        device=device,
        dtype=torch.bfloat16,
    )
    arena = torch.empty(
        _impl._core_workspace_nbytes(plan), dtype=torch.uint8, device=device
    )
    views = _impl._map_core_workspace_views(plan, arena, do_init=False)
    controls = (
        views["barrier_count"],
        views["barrier_epoch"],
        views["producers_done_count"],
        views["task_head"],
    )
    sentinel_before = views["row_counts"]
    sentinel_after = views["token_map"]

    # Adjacent arena path captures into CUDA graph and leaves neighboring tensors intact.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _impl._zero_launch_control(*controls)

    for _ in range(2):
        sentinel_before.fill_(1234)
        sentinel_after.fill_(5678)
        for t in controls:
            t.fill_(99)
        before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before
        assert all(t.item() == 0 for t in controls)
        assert bool((sentinel_before == 1234).all().item())
        assert bool((sentinel_after == 5678).all().item())
    graph.reset()

    # Non-adjacent fallback path.
    separate = tuple(
        torch.tensor([77], dtype=torch.int32, device=device) for _ in range(4)
    )
    _impl._zero_launch_control(*separate)
    torch.cuda.synchronize(device)
    assert all(t.item() == 0 for t in separate)


@pytest.mark.parametrize(
    "tokens,topk,num_experts",
    [
        (64, 10, 512),
        (64, 16, 1024),
    ],
)
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("mapped", [False, True])
def test_w4a16_route_pack_single_cta_at_640_and_1024_routes_poison_replay(
    tokens: int, topk: int, num_experts: int, ids_dtype: torch.dtype, mapped: bool
) -> None:
    device = require_b12x()
    block_size = 8
    launches = route_pack_module.compile_w4a16_route_pack_launches(
        tokens=tokens,
        topk=topk,
        block_size=block_size,
        num_experts=num_experts,
        ordinal=int(device.index or 0),
    )
    assert launches.use_small_prefix is True
    assert launches.numel_capacity <= route_pack_module._SORTED_PACK_MAX_ROUTES

    buffers = dict(
        packed_route_indices=torch.empty(
            launches.max_packed_routes, dtype=torch.int32, device=device
        ),
        block_expert_ids=torch.empty(
            launches.max_route_blocks, dtype=torch.int32, device=device
        ),
        packed_route_count=torch.empty(1, dtype=torch.int32, device=device),
        expert_offsets=torch.empty(num_experts + 1, dtype=torch.int32, device=device),
        expert_counts=torch.empty(num_experts, dtype=torch.int32, device=device),
    )
    expert_map = None
    if mapped:
        expert_map = torch.arange(
            num_experts - 1, -1, -1, dtype=torch.int32, device=device
        )
        expert_map[::5] = -1
    ids = torch.empty((tokens, topk), dtype=ids_dtype, device=device)
    load_programs(launches.carriers())

    def run():
        return route_pack_module.pack_topk_routes_by_expert(
            ids,
            block_size,
            num_experts,
            expert_map=expert_map,
            launches=launches,
            **buffers,
        )

    ids.copy_(
        torch.arange(tokens * topk, dtype=ids_dtype, device=device)
        .remainder_(num_experts)
        .reshape(tokens, topk)
    )
    run()
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with kernel_resolution_guard("single-CTA W4A16 route pack"):
        with torch.cuda.graph(graph):
            out_routes, out_blocks, out_count = run()
        for pattern in range(3):
            for t in buffers.values():
                t.fill_(-999)
            if pattern == 0:
                ids.copy_(
                    (torch.arange(tokens * topk, device=device) * 7 + 3)
                    .remainder_(num_experts)
                    .to(ids_dtype)
                    .reshape(tokens, topk)
                )
            elif pattern == 1:
                ids.fill_(-1)
            else:
                gen = torch.Generator(device="cpu").manual_seed(9001 + tokens + topk)
                raw = torch.randint(-2, num_experts + 2, (tokens, topk), generator=gen)
                if ids_dtype == torch.int64:
                    raw[0, 0] = (1 << 32) + 7
                    raw[0, 1] = -(1 << 32) + 7
                ids.copy_(raw.to(dtype=ids_dtype, device=device))
            before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before
            expected_ids, valid, expected_count, expected_blocks = _expected_route_pack(
                ids, block_size, num_experts, expert_map
            )
            assert torch.equal(out_count.cpu(), expected_count)
            valid_blocks = int(expected_blocks.numel())
            assert torch.equal(out_blocks[:valid_blocks].cpu(), expected_blocks)
            assert bool((out_blocks[valid_blocks:] == -1).all().item())
            assert bool(
                (out_routes[int(expected_count.item()) :] == tokens * topk).all().item()
            )
            host_routes = out_routes.cpu().to(torch.int64)
            payload = host_routes[host_routes < tokens * topk]
            expected_payload = torch.nonzero(valid).flatten()
            assert torch.equal(payload.sort().values, expected_payload)
            for blk, exp in enumerate(expected_blocks.tolist()):
                blk_routes = host_routes[blk * block_size : (blk + 1) * block_size]
                blk_payload = blk_routes[blk_routes < tokens * topk]
                assert bool((expected_ids[blk_payload] == exp).all().item())
    graph.reset()


def _make_w4a16_csf_experts(
    device: torch.device,
    *,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    seed: int = 2026,
):
    from b12x.loader._csf_blocks import export_csf_blocks

    rng = np.random.default_rng(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w13 = torch.randint(
        0,
        256,
        (num_experts, 2 * intermediate_size, hidden_size // 2),
        generator=gen,
        dtype=torch.uint8,
    ).to(device)
    w2 = torch.randint(
        0,
        256,
        (num_experts, hidden_size, intermediate_size // 2),
        generator=gen,
        dtype=torch.uint8,
    ).to(device)
    l13 = _logical_scales(
        rng, num_experts, 2 * intermediate_size, hidden_size // 16, 0.03
    )
    l2 = _logical_scales(rng, num_experts, hidden_size, intermediate_size // 16, 0.03)
    one = torch.ones(num_experts, dtype=torch.float32, device=device)

    weight_plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        ),
    )

    def _to_csf(logical):
        fixed, exceptions = _planes(logical)
        rows, cols = logical.shape[1:]
        return fused_moe.CsfBlockPlanes(
            tuple(
                export_csf_blocks(f, x, rows=rows, columns=cols, quantization="nvfp4")
                for f, x in zip(fixed, exceptions, strict=True)
            )
        )

    packed = fused_moe.PackedWeights(
        w13=w13,
        w2=w2,
        w13_block_scales=_swizzled(l13, device),
        w2_block_scales=_swizzled(l2, device),
        w13_global_scales=one,
        w2_global_scales=one,
        input_scale=one,
        intermediate_scale=one,
        immutable_input_scales=True,
    )
    return fused_moe.prepare_weights(
        plan=weight_plan,
        weights=fused_moe.Nvfp4CsfWeights(
            packed=packed,
            w13_scales=_to_csf(l13),
            w2_scales=_to_csf(l2),
        ),
    )


@pytest.mark.parametrize("tokens", [1, 4, 8, 12, 16, 32, 64])
def test_w4a16_decode_inline_csf_occupancy_and_fp32_sum_parity(
    tokens: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = require_b12x()
    monkeypatch.delenv("B12X_W4A16_SMALL_M_OCCUPANCY", raising=False)
    monkeypatch.setenv("B12X_W4A16_PREFILL_FUSED_SUM", "0")

    num_experts, hidden, intermediate, topk = 128, 2560, 320, 10
    experts = _make_w4a16_csf_experts(
        device,
        num_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=intermediate,
        seed=4000 + tokens,
    )
    gen = torch.Generator(device="cpu").manual_seed(4100 + tokens)
    x = (torch.randn((tokens, hidden), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    ids = torch.stack(
        [torch.randperm(num_experts, generator=gen)[:topk] for _ in range(tokens)]
    ).to(device=device, dtype=torch.int32)
    weights = torch.softmax(torch.randn((tokens, topk), generator=gen), dim=-1).to(
        device=device, dtype=torch.float32
    )

    capacity = fused_moe.ExecutionCapacity(max_tokens=tokens, top_k=topk)
    plan_occ1_default = fused_moe.plan_execution(
        experts=experts,
        capacity=capacity,
        invocation={"fast_math": True, "w4a16_small_m_occupancy": 1},
    )
    plan_occ2_default = fused_moe.plan_execution(
        experts=experts,
        capacity=capacity,
        invocation={"fast_math": True, "w4a16_small_m_occupancy": 2},
    )
    # Build explicit opposite inline-CSF mode at occ=1 to verify bit-exact parity
    # (expanded default vs inline override at M=8,12; inline default vs expanded at M>=16 on SM120).
    live_cc = torch.cuda.get_device_capability(device)
    live_dev = DeviceIdentity(
        vendor="nvidia",
        compute_capability=live_cc,
        sm_count=int(torch.cuda.get_device_properties(device).multi_processor_count),
        product_name="cuda",
    )
    default_cfg = _tuning.TUNING.configure(
        plan_occ1_default.query, device=live_dev, search=False
    ).default
    assert default_cfg.csf_inline_scales is (live_cc == (12, 0) and tokens >= 16)
    sm120_dev = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=110,
        product_name="SM120",
    )
    sm120_default_cfg = _tuning.TUNING.configure(
        plan_occ1_default.query, device=sm120_dev, search=False
    ).default
    assert sm120_default_cfg.csf_inline_scales is (tokens >= 16)
    plan_occ1_alt_csf = fused_moe.plan_execution(
        experts=experts,
        capacity=capacity,
        invocation={"fast_math": True, "w4a16_small_m_occupancy": 1},
        override=replace(
            default_cfg, csf_inline_scales=not default_cfg.csf_inline_scales
        ),
    )

    def _make_prep(p):
        def _prep(state):
            sc = tuple(
                torch.empty(spec.shape, dtype=spec.dtype, device=device)
                for spec in state.scratch.scratch_specs()
            )
            out = torch.empty_like(x)
            bd = state.bind(
                a=x,
                topk_ids=ids,
                topk_weights=weights,
                output=out,
                scratch=sc,
                input_scales_static=True,
            )
            return PreparedCall(run=lambda: state.run(bd), output=out, owners=(sc, bd))

        return _prep

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                plan_occ1_default.request(
                    name="occ1-default", prepare_call=_make_prep(plan_occ1_default)
                ),
                plan_occ2_default.request(
                    name="occ2-default", prepare_call=_make_prep(plan_occ2_default)
                ),
                plan_occ1_alt_csf.request(
                    name="occ1-alt-csf", prepare_call=_make_prep(plan_occ1_alt_csf)
                ),
            )
        )

        def _bind_and_run(p):
            sc = tuple(
                torch.empty(spec.shape, dtype=spec.dtype, device=device)
                for spec in p.scratch_specs()
            )
            out = torch.full_like(x, float("nan"))
            bd = fused_moe.bind(
                p,
                a=x,
                topk_ids=ids,
                topk_weights=weights,
                output=out,
                scratch=sc,
                input_scales_static=True,
            )
            # Strictly preserve deterministic FP32 W4A16TopKSumKernel (no BF16 atomic scatter-add).
            assert bd.fused_launch is not None
            assert not bool(getattr(bd.fused_launch, "tc_decode_fused_sum", False))
            assert bd.topk_sum_launch is not None
            fused_moe.run(binding=bd)
            return out, bd

        out_occ1, bd_occ1 = _bind_and_run(plan_occ1_default)
        out_occ2, bd_occ2 = _bind_and_run(plan_occ2_default)
        out_alt_csf, bd_alt_csf = _bind_and_run(plan_occ1_alt_csf)
        torch.cuda.synchronize(device)

        assert bd_occ1.fused_launch.blocks_per_sm == 1
        if tokens >= 4:
            assert bd_occ2.fused_launch.blocks_per_sm == 2
        if tokens == 64:
            assert bd_occ2.route_pack_launches is not None
            assert bd_occ2.route_pack_launches.use_small_prefix is True

        for out in (out_occ1, out_occ2, out_alt_csf):
            assert torch.isfinite(out).all() and torch.count_nonzero(out)

        # Inline CSF vs expanded scales at identical occupancy (occ=1):
        # both schedules use ordered split-K turns and deterministic FP32 top-k
        # reduction with identical E4M3 scales -> bit-exact parity.
        if tokens >= 8:
            assert torch.equal(out_occ1, out_alt_csf), (
                f"M={tokens}: inline CSF diverged from expanded scales "
                f"(max_abs={(out_occ1.float() - out_alt_csf.float()).abs().max().item()})"
            )

        # occ=2 vs occ=1 parity: bit-exact when both share blocks_per_sm==1 (M=1);
        # when occ=2 doubles grid_x (110 -> 220), tail split-K partitioning changes
        # FP32 K-slice associativity before 7-bit BF16 rounding (<= 1 BF16 ULP).
        out1_f32 = out_occ1.float()
        out2_f32 = out_occ2.float()
        diff = (out2_f32 - out1_f32).abs()
        scale = float(out1_f32.abs().max().item())
        if bd_occ2.fused_launch.blocks_per_sm == bd_occ1.fused_launch.blocks_per_sm:
            assert torch.equal(out_occ2, out_occ1), (
                f"M={tokens}: occ=2 diverged from occ=1 at identical grid "
                f"(max_abs={diff.max().item()})"
            )
        else:
            differ = out_occ2 != out_occ1
            differ_frac = float(differ.sum().item()) / float(out_occ1.numel())
            rel_l2 = float(diff.norm().item()) / max(
                float(out1_f32.norm().item()), 1e-12
            )
            cos = float(
                torch.nn.functional.cosine_similarity(
                    out1_f32.reshape(1, -1), out2_f32.reshape(1, -1)
                ).item()
            )
            assert differ_frac <= 0.01, f"M={tokens}: differ_frac={differ_frac:.4f}"
            assert rel_l2 <= 1e-3, f"M={tokens}: rel_l2={rel_l2:.3e}"
            assert cos >= 0.99999, f"M={tokens}: cos={cos:.8f}"
            if bool(differ.any().item()):
                assert float(diff[differ].max().item()) <= 2.0**-8 * scale, (
                    f"M={tokens}: max_abs/scale={float(diff[differ].max().item()) / scale:.3e}"
                )

        # Verify torch.compile(fullgraph=True) + CUDA graph poison-replay for occ=2.
        out_compiled = torch.empty_like(x)
        sc_compiled = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in plan_occ2_default.scratch_specs()
        )
        bd_compiled = fused_moe.bind(
            plan_occ2_default,
            a=x,
            topk_ids=ids,
            topk_weights=weights,
            output=out_compiled,
            scratch=sc_compiled,
            input_scales_static=True,
        )
        torch.compiler.reset()
        compiled_step = torch.compile(
            lambda: fused_moe.run(binding=bd_compiled),
            fullgraph=True,
            dynamic=False,
        )
        compiled_step()
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled_step()
        session.freeze()

        x.neg_()
        ids.add_(3).remainder_(num_experts)
        eager_ref = torch.empty_like(x)
        bd_ref = fused_moe.bind(
            plan_occ2_default,
            a=x,
            topk_ids=ids,
            topk_weights=weights,
            output=eager_ref,
            scratch=sc_compiled,
            input_scales_static=True,
        )
        fused_moe.run(binding=bd_ref)
        torch.cuda.synchronize(device)

        for _ in range(2):
            out_compiled.fill_(float("nan"))
            before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before
            assert torch.isfinite(out_compiled).all()
            assert torch.equal(out_compiled, eager_ref), (
                f"M={tokens}: CUDA graph replay diverged from eager at occ=2 "
                f"(max_abs={(out_compiled.float() - eager_ref.float()).abs().max().item()})"
            )
        graph.reset()


def _make_nvfp4_pdl_fixture(
    device: torch.device,
    *,
    tokens: int,
    topk: int,
    num_experts: int,
    hidden: int = 512,
    intermediate: int = 320,
    seed: int = 921,
):
    weights = _make_nvfp4_weights(
        device,
        seed=seed,
        num_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=intermediate,
    )
    a1_scale = torch.full((num_experts,), 64.0, device=device)
    a2_scale = torch.linspace(256.0, 512.0, num_experts, device=device)
    weights = replace(
        weights,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        w1_alpha=weights.w1_alpha / a1_scale,
        w2_alpha=weights.w2_alpha / a2_scale,
    )
    inputs = _make_inputs(
        device,
        m=tokens,
        seed=seed + 1 + tokens,
        route_shift=0,
        num_experts=num_experts,
        hidden_size=hidden,
        topk=topk,
    )
    gen = torch.Generator(device="cpu").manual_seed(seed + 2 + tokens)
    router_logits = torch.randn((tokens, num_experts), generator=gen).to(
        dtype=torch.bfloat16, device=device
    )
    weight_plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a4", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden,
            intermediate_size=intermediate,
        ),
    )
    experts = fused_moe.prepare_weights(
        plan=weight_plan,
        weights=fused_moe.PackedWeights(
            w13=weights.w1_fp4,
            w2=weights.w2_fp4,
            w13_block_scales=weights.w1_scale,
            w2_block_scales=weights.w2_scale,
            w13_global_scales=weights.w1_alpha * weights.a1_scale,
            w2_global_scales=weights.w2_alpha * weights.a2_scale,
            input_scale=weights.a1_scale,
            intermediate_scale=weights.a2_scale,
            immutable_input_scales=True,
        ),
    )
    return weights, inputs, router_logits, experts


def _nvfp4_route_plan(tokens: int, num_experts: int, topk: int):
    return fused_moe.plan_route_topk(
        fused_moe.RouteTopKInvocation(
            num_tokens=tokens,
            num_experts=num_experts,
            top_k=topk,
            logits_dtype="bfloat16",
            score_func="softmax",
            renormalize=True,
            routed_scaling_factor=1.0,
            logits_row_stride=num_experts,
            topk_row_stride=topk,
            ids_row_stride=topk,
            weights_row_stride=topk,
        )
    )


@pytest.mark.parametrize(
    "tokens,topk,tile_m,planner",
    [
        (1, 10, None, "internal"),
        (4, 10, None, "internal"),
        (6, 10, 16, "triton"),
        (8, 10, 16, "triton"),
        (16, 10, 16, "triton"),
        (32, 10, 16, "triton"),
        (64, 10, 16, "triton"),
        (256, 10, 16, "triton"),
    ],
)
def test_nvfp4_pdl_route_plan_compile_and_poison_replay_parity(
    tokens: int, topk: int, tile_m: int | None, planner: str
) -> None:
    device = require_b12x()
    hidden, intermediate = 512, 320
    num_experts = 64 if tokens == 256 else 32
    weights, inputs, router_logits, experts = _make_nvfp4_pdl_fixture(
        device,
        tokens=tokens,
        topk=topk,
        num_experts=num_experts,
        hidden=hidden,
        intermediate=intermediate,
        seed=921,
    )
    selected_logits = torch.empty((tokens, topk), dtype=torch.float32, device=device)
    topk_ids = torch.empty((tokens, topk), dtype=torch.int32, device=device)
    topk_weights = torch.empty((tokens, topk), dtype=torch.float32, device=device)
    route_plan = _nvfp4_route_plan(tokens, num_experts, topk)
    if tile_m is None:
        config = fused_moe.MoeDecodeConfig(
            backend="micro",
            route_planner="internal",
            max_active_clusters=None,
        )
    else:
        config = fused_moe.MoeDecodeConfig(
            backend="dynamic",
            route_planner=planner,
            max_active_clusters=None,
            dynamic_tile_m=tile_m,
            dynamic_route_mode="grouped",
            nvfp4_share_input=True,
        )
    plan = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(max_tokens=tokens, top_k=topk),
        invocation={"fast_math": False},
        override=config,
    )

    def prepare_moe(state):
        sc = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in state.scratch.scratch_specs()
        )
        out = torch.empty_like(inputs.a)
        bd = state.bind(
            a=inputs.a,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            scratch=sc,
            output=out,
            input_scales_static=True,
        )
        return PreparedCall(run=bd.run, output=out, owners=(bd, sc))

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                route_plan.request(
                    name="route",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            router_logits, selected_logits, topk_ids, topk_weights
                        )
                    ),
                ),
                plan.request(name="moe", prepare_call=prepare_moe),
            )
        )
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in plan.scratch_specs()
        )
        output = torch.empty_like(inputs.a)
        binding = fused_moe.bind(
            plan,
            a=inputs.a,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            scratch=scratch,
            output=output,
            input_scales_static=True,
        )

        def step():
            fused_moe.route_topk(
                route_plan, router_logits, selected_logits, topk_ids, topk_weights
            )
            fused_moe.run(binding=binding)

        torch.compiler.reset()
        compiled_step = torch.compile(step, fullgraph=True, dynamic=False)
        compiled_step()
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled_step()
        session.freeze()

        inputs.a.neg_()
        router_logits.neg_()
        for _ in range(3):
            output.fill_(float("nan"))
            allocated = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize(device)
            assert (
                torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocated
            )
            assert torch.isfinite(output).all()
            reference = moe_reference_nvfp4(
                inputs.a,
                weights.w1_fp4,
                weights.w1_scale,
                weights.w1_alpha,
                weights.w2_fp4,
                weights.w2_scale,
                weights.w2_alpha,
                weights.a1_scale,
                weights.a2_scale,
                topk_ids,
                topk_weights,
                num_experts,
                hidden,
                intermediate,
                quant_scale_math="reciprocal_multiply"
                if tile_m is None
                else "dynamic_precise",
            )
            _assert_oracle(
                output,
                reference,
                context=f"tokens={tokens}-tile_m={tile_m}-{planner}",
                min_cos=0.999 if tile_m is None else 0.9999,
                max_normalized_rmse=0.03 if tile_m is None else 0.015,
            )
        graph.reset()


def test_nvfp4_dynamic_pdl_kill_switch_parity_and_cache_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B12X_SM120_CONSUMER_PDL=0 disables consumer PDL, isolates caches, and preserves parity."""
    device = require_b12x()
    if torch.cuda.get_device_capability(device)[0] < 12:
        pytest.skip("SM120+ required for PDL")
    ordinal = int(device.index or 0)
    tokens, topk, num_experts, hidden, intermediate = 8, 10, 32, 512, 320

    payload = {
        "num_experts": num_experts,
        "tile_m": 16,
        "ids_dtype": "int32",
        "use_pdl": True,
    }
    with PreparationProgramCache().activate():
        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
        route_prog_on = _preparation.compile_dynamic_route_plan(payload, ordinal)
        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
        route_prog_off = _preparation.compile_dynamic_route_plan(payload, ordinal)
    assert route_prog_on is not route_prog_off
    assert program_keys(route_prog_on) != program_keys(route_prog_off)

    weights, inputs, router_logits, experts = _make_nvfp4_pdl_fixture(
        device,
        tokens=tokens,
        topk=topk,
        num_experts=num_experts,
        hidden=hidden,
        intermediate=intermediate,
        seed=951,
    )
    config = fused_moe.MoeDecodeConfig(
        backend="dynamic",
        route_planner="triton",
        max_active_clusters=None,
        dynamic_tile_m=16,
        dynamic_route_mode="grouped",
        nvfp4_share_input=True,
    )
    orig_get_dynamic = _impl._get_dynamic_kernel
    orig_launch_triton = _impl.launch_triton

    def _run_mode(pdl_env: str):
        expected = pdl_env == "1"
        dyn_calls: list[tuple[bool, object]] = []
        route_calls: list[tuple[bool, bool]] = []

        def _spy_get_dynamic(*args, **kwargs):
            result = orig_get_dynamic(*args, **kwargs)
            dyn_calls.append((bool(kwargs.get("use_pdl", False)), result[0]))
            return result

        def _spy_launch_triton(kernel, grid, *args, **kwargs):
            if kernel is _impl._dynamic_route_plan_kernel:
                route_calls.append(
                    (
                        bool(kwargs.get("USE_PDL", False)),
                        bool(kwargs.get("launch_pdl", False)),
                    )
                )
            return orig_launch_triton(kernel, grid, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setenv("B12X_SM120_CONSUMER_PDL", pdl_env)
            mp.setattr(_impl, "_get_dynamic_kernel", _spy_get_dynamic)
            mp.setattr(_impl, "launch_triton", _spy_launch_triton)
            selected_logits = torch.empty(
                (tokens, topk), dtype=torch.float32, device=device
            )
            topk_ids = torch.empty((tokens, topk), dtype=torch.int32, device=device)
            topk_weights = torch.empty(
                (tokens, topk), dtype=torch.float32, device=device
            )
            route_plan = _nvfp4_route_plan(tokens, num_experts, topk)
            plan = fused_moe.plan_execution(
                experts=experts,
                capacity=fused_moe.ExecutionCapacity(max_tokens=tokens, top_k=topk),
                invocation={"fast_math": False},
                override=config,
            )

            def _prepare_moe(state):
                sc = tuple(
                    torch.empty(spec.shape, dtype=spec.dtype, device=device)
                    for spec in state.scratch.scratch_specs()
                )
                out = torch.empty_like(inputs.a)
                bd = state.bind(
                    a=inputs.a,
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                    scratch=sc,
                    output=out,
                    input_scales_static=True,
                )
                return PreparedCall(run=bd.run, output=out, owners=(bd, sc))

            with PreparationSession(
                device=device, autotune=False, compile_workers=0
            ) as session:
                session.prepare(
                    (
                        route_plan.request(
                            name="route",
                            prepare_call=lambda st: PreparedCall(
                                run=lambda: st.run(
                                    router_logits,
                                    selected_logits,
                                    topk_ids,
                                    topk_weights,
                                )
                            ),
                        ),
                        plan.request(name="moe", prepare_call=_prepare_moe),
                    )
                )
                scratch = tuple(
                    torch.empty(spec.shape, dtype=spec.dtype, device=device)
                    for spec in plan.scratch_specs()
                )
                output = torch.empty_like(inputs.a)
                binding = fused_moe.bind(
                    plan,
                    a=inputs.a,
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                    scratch=scratch,
                    output=output,
                    input_scales_static=True,
                )

                def step():
                    fused_moe.route_topk(
                        route_plan,
                        router_logits,
                        selected_logits,
                        topk_ids,
                        topk_weights,
                    )
                    fused_moe.run(binding=binding)

                step()
                torch.cuda.synchronize(device)
                assert dyn_calls and all(flag is expected for flag, _ in dyn_calls)
                assert route_calls and all(
                    pair == (expected, expected) for pair in route_calls
                )
                compiled_kernel = dyn_calls[-1][1]

                graph = torch.cuda.CUDAGraph()
                with session.capture(), torch.cuda.graph(graph):
                    step()
                session.freeze()

                for _ in range(2):
                    output.fill_(float("nan"))
                    before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                    graph.replay()
                    torch.cuda.synchronize(device)
                    assert (
                        torch.cuda.memory_stats(device)["allocation.all.allocated"]
                        == before
                    )
                    assert torch.isfinite(output).all()
                graph.reset()
                return (
                    output.clone(),
                    topk_ids.clone(),
                    topk_weights.clone(),
                    compiled_kernel,
                )

    out_on, ids_on, weights_on, compiled_on = _run_mode("1")
    out_off, ids_off, weights_off, compiled_off = _run_mode("0")
    assert compiled_on is not compiled_off
    assert program_keys(compiled_on) != program_keys(compiled_off)
    assert torch.equal(ids_off, ids_on)
    assert torch.equal(weights_off, weights_on)

    reference = moe_reference_nvfp4(
        inputs.a,
        weights.w1_fp4,
        weights.w1_scale,
        weights.w1_alpha,
        weights.w2_fp4,
        weights.w2_scale,
        weights.w2_alpha,
        weights.a1_scale,
        weights.a2_scale,
        ids_on,
        weights_on,
        num_experts,
        hidden,
        intermediate,
        quant_scale_math="dynamic_precise",
    )
    for label, out in (("pdl=1", out_on), ("pdl=0", out_off)):
        _assert_oracle(
            out,
            reference,
            context=f"kill-switch-{label}",
            min_cos=0.9999,
            max_normalized_rmse=0.015,
        )
    _assert_oracle(
        out_off,
        out_on.float(),
        context="kill-switch-pdl0-vs-pdl1",
        min_cos=0.9999,
        max_normalized_rmse=0.01,
    )


@pytest.mark.parametrize("tokens", [16, 32])
def test_legacy_caps_w4a16_inline_csf_matches_expanded(tokens: int) -> None:
    """``plan(Caps(...))`` without a prepared W4A16 launch must not read encoded scales.

    On SM120 the default W4A16 config selects inline CSF from 16 tokens. The
    eager W4A16 launch compiles an expanded-scale kernel, so the binding has to
    expand the scales. Forcing the inline config reproduces that on any SM12x.
    """
    from b12x.moe.fused_moe import Caps, plan
    from b12x.moe.fused_moe._impl import b12x_moe_fp4

    require_b12x()
    # Caps validates scratch against an indexed device.
    device = torch.device("cuda", torch.cuda.current_device())
    num_experts, hidden, intermediate, topk = 128, 2560, 320, 10
    experts = _make_w4a16_csf_experts(
        device,
        num_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=intermediate,
        seed=5000 + tokens,
    )._impl
    gen = torch.Generator(device="cpu").manual_seed(5100 + tokens)
    x = (torch.randn((tokens, hidden), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    ids = torch.stack(
        [torch.randperm(num_experts, generator=gen)[:topk] for _ in range(tokens)]
    ).to(device=device, dtype=torch.int32)
    weights = torch.softmax(torch.randn((tokens, topk), generator=gen), dim=-1).to(
        device=device, dtype=torch.float32
    )

    def caps(decode_config=None):
        return Caps(
            max_tokens=tokens,
            num_topk=topk,
            device=device,
            weight_plan=experts.plan,
            quant_mode="w4a16",
            decode_config=decode_config,
        )

    # Pin both arms: on SM120 the default config is already inline here.
    default = caps()
    assert default.decode_config.backend == "w4a16"
    expanded = caps(replace(default.decode_config, csf_inline_scales=False))
    inline = caps(replace(default.decode_config, csf_inline_scales=True))
    assert not expanded.decode_config.csf_inline_scales
    assert inline.decode_config.csf_inline_scales
    outputs = []
    for scratch_caps in (expanded, inline):
        scratch_plan = plan(scratch_caps)
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in scratch_plan.scratch_specs()
        )
        output = torch.empty_like(x)
        binding = scratch_plan.bind(
            scratch=scratch,
            a=x,
            experts=experts,
            topk_weights=weights,
            topk_ids=ids,
            output=output,
            input_scales_static=True,
        )
        assert binding.fused_launch is None
        b12x_moe_fp4(binding=binding)
        outputs.append(output)
    torch.cuda.synchronize()
    assert torch.isfinite(outputs[0]).all() and torch.count_nonzero(outputs[0])
    assert torch.equal(outputs[0].view(torch.int16), outputs[1].view(torch.int16))


def test_dynamic_route_plan_pdl_wait_precedes_scratch_zeroing() -> None:
    """``_dynamic_route_plan_kernel`` must wait on PDL before zeroing workspace buffers.

    Graph memory planners can alias dead producer outputs (such as router
    ``topk_logits``) with ``row_counts`` or control scalars. Zeroing those
    buffers before ``griddepcontrol.wait`` races with in-flight global stores
    from ``_route_topk_kernel``.
    """
    from b12x.moe._shared.routing import route_topk

    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    m, num_experts, top_k, tile_m = 8, 512, 10, 16

    compiled = _impl._dynamic_route_plan_kernel.warmup(
        torch.empty((m * top_k,), dtype=torch.int32, device=device),
        torch.empty((num_experts,), dtype=torch.int32, device=device),
        torch.empty((num_experts + 1,), dtype=torch.int32, device=device),
        torch.empty((1,), dtype=torch.int32, device=device),
        torch.empty((1,), dtype=torch.int32, device=device),
        torch.empty((1,), dtype=torch.int32, device=device),
        torch.empty((1,), dtype=torch.int32, device=device),
        m * top_k,
        NUM_EXPERTS=num_experts,
        TILE_M=tile_m,
        BLOCK_E=512,
        BLOCK_ROUTES=64,
        USE_PDL=True,
        num_warps=8,
        launch_pdl=True,
        grid=(1,),
    )
    ptx_lines = compiled.asm["ptx"].splitlines()
    wait_lines = [
        i for i, line in enumerate(ptx_lines) if "griddepcontrol.wait;" in line
    ]
    store_lines = [i for i, line in enumerate(ptx_lines) if "st.global" in line]
    load_lines = [i for i, line in enumerate(ptx_lines) if "ld.global" in line]
    assert wait_lines, "expected griddepcontrol.wait in _dynamic_route_plan_kernel PTX"
    assert store_lines, "expected st.global stores in _dynamic_route_plan_kernel PTX"
    assert load_lines, "expected ld.global loads in _dynamic_route_plan_kernel PTX"
    assert wait_lines[0] < store_lines[0], (
        f"griddepcontrol.wait (line {wait_lines[0]}) must precede first st.global (line {store_lines[0]})"
    )
    assert wait_lines[0] < load_lines[0], (
        f"griddepcontrol.wait (line {wait_lines[0]}) must precede first ld.global (line {load_lines[0]})"
    )

    gen = torch.Generator(device="cpu").manual_seed(0)
    logits = (torch.randn((m, num_experts), generator=gen) * 10.0 + 5.0).to(
        device=device, dtype=torch.bfloat16
    )
    shared = torch.empty((num_experts,), dtype=torch.int32, device=device)
    topk_logits = shared[: m * top_k].view(torch.float32).view(m, top_k)
    topk_ids = torch.empty((m, top_k), dtype=torch.int32, device=device)
    topk_weights = torch.empty((m, top_k), dtype=torch.float32, device=device)
    expert_tile_base = torch.empty((num_experts + 1,), dtype=torch.int32, device=device)
    barrier_count = torch.empty((1,), dtype=torch.int32, device=device)
    barrier_epoch = torch.empty((1,), dtype=torch.int32, device=device)
    task_head = torch.empty((1,), dtype=torch.int32, device=device)
    p2_task_head = torch.empty((1,), dtype=torch.int32, device=device)
    totals = torch.empty((48,), dtype=torch.int32, device=device)
    big = torch.randn((64, 2560), dtype=torch.bfloat16, device=device)
    w = torch.randn((2560, 2560), dtype=torch.bfloat16, device=device)
    side = torch.cuda.Stream(device=device)

    def run_pair() -> None:
        route_topk(
            logits,
            topk_logits,
            topk_ids,
            topk_weights,
            renormalize=True,
            score_func="softmax",
        )
        _impl.launch_triton(
            _impl._dynamic_route_plan_kernel,
            (1,),
            topk_ids.view(-1),
            shared,
            expert_tile_base,
            barrier_count,
            barrier_epoch,
            task_head,
            p2_task_head,
            m * top_k,
            NUM_EXPERTS=num_experts,
            TILE_M=tile_m,
            BLOCK_E=512,
            BLOCK_ROUTES=64,
            USE_PDL=True,
            num_warps=8,
            launch_pdl=True,
        )

    with torch.cuda.stream(side):
        _ = big @ w
    run_pair()
    torch.cuda.synchronize()
    expected_total = int(expert_tile_base[num_experts].item())
    assert 0 < expected_total <= m * top_k

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            for i in range(48):
                ev = torch.cuda.Event()
                ev.record()
                with torch.cuda.stream(side):
                    side.wait_event(ev)
                    _ = big @ w
                run_pair()
                totals[i].copy_(expert_tile_base[num_experts])
                ev2 = torch.cuda.Event()
                ev2.record(side)
                torch.cuda.current_stream(device).wait_event(ev2)

        for _ in range(200):
            graph.replay()
            torch.cuda.synchronize()
            assert torch.all(totals == expected_total), (
                f"expected {expected_total}, got range [{int(totals.min())}, {int(totals.max())}]"
            )
    finally:
        graph.reset()


@triton.jit
def _pdl_globaltimer_ns():
    return tl.inline_asm_elementwise(
        "mov.u64 $0, %globaltimer;",
        constraints="=l",
        args=[],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _delayed_route_pdl_producer_kernel(
    dst_logits_ptr,
    dst_ids_ptr,
    dst_wts_ptr,
    src_logits_ptr,
    src_ids_ptr,
    src_wts_ptr,
    n_routes,
    BLOCK_N: tl.constexpr,
    DELAY_NS: tl.constexpr,
):
    tl.extra.cuda.gdc_launch_dependents()
    started = _pdl_globaltimer_ns()
    now = started
    while now - started < DELAY_NS:
        now = _pdl_globaltimer_ns()
    offs = tl.arange(0, BLOCK_N)
    mask = offs < n_routes
    tl.store(
        dst_logits_ptr + offs, tl.load(src_logits_ptr + offs, mask=mask), mask=mask
    )
    tl.store(dst_ids_ptr + offs, tl.load(src_ids_ptr + offs, mask=mask), mask=mask)
    tl.store(dst_wts_ptr + offs, tl.load(src_wts_ptr + offs, mask=mask), mask=mask)


def test_nvfp4_decode_route_group_and_zero_pdl_wait_precedes_global_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``Nvfp4DecodeRouteGroupAndZero`` must wait on PDL before reading routes or zeroing output."""
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Uint32
    from cutlass.cute.runtime import make_ptr

    from b12x._lib.compiler import clear_compile_cache
    from b12x._lib.utils.device import current_cuda_stream
    from b12x.moe._shared.kernels import nvfp4_decode_tc as nvfp4_decode_tc_mod
    from b12x.moe._shared.routing import route_topk

    from ..test_sm120_decode_pdl import _extract_em_cuda_cubins, _find_cuobjdump

    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    m, k, inter, num_experts, top_k = 8, 2560, 640, 512, 10

    cache_dir = tmp_path / "pdl_group_sass_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))

    clear_compile_cache()
    nvfp4_decode_tc_mod._COMPILED_CACHE.clear()
    try:
        k_grp = nvfp4_decode_tc_mod.compile_nvfp4_decode_tc(
            m=m,
            k=k,
            inter=inter,
            top_k=top_k,
            num_experts=num_experts,
            device_ordinal=device.index,
        )[0]

        # 1. Deterministic SASS audit: ACQBULK must appear in the entry block
        # before any branch or global load/store across both CTA roles.
        cuobjdump = _find_cuobjdump()
        if cuobjdump is not None:
            objs = sorted(cache_dir.rglob("*.o"))
            assert objs, f"expected compiled objects under {cache_dir}"
            gmem_re = re.compile(r"\b(LDG|STG|UTMALDG|LDGSTS|ATOM|RED)\b")
            bra_re = re.compile(r"\bBRA\b")
            audited_group_funcs = 0
            for obj in objs:
                for cubin in _extract_em_cuda_cubins(obj):
                    with tempfile.NamedTemporaryFile(suffix=".cubin") as tf:
                        tf.write(cubin)
                        tf.flush()
                        sass = subprocess.check_output(
                            [cuobjdump, "-sass", tf.name], text=True
                        )
                    for block in re.split(r"(?=Function\s*:\s*)", sass):
                        m_fn = re.search(r"Function\s*:\s*(\S+)", block)
                        if not m_fn or "Nvfp4DecodeRouteGroupAndZero" not in m_fn.group(
                            1
                        ):
                            continue
                        audited_group_funcs += 1
                        fname = m_fn.group(1)
                        acq_seen = False
                        gmem_before_acq: list[str] = []
                        bra_before_acq: list[str] = []
                        ldg_after_acq = False
                        stg_after_acq = False
                        ldg_const: list[str] = []
                        for line in block.splitlines():
                            if "ACQBULK" in line:
                                acq_seen = True
                                continue
                            if not acq_seen and bra_re.search(line):
                                bra_before_acq.append(line.strip())
                            if gmem_re.search(line):
                                if not acq_seen:
                                    gmem_before_acq.append(line.strip())
                                else:
                                    if "LDG" in line:
                                        ldg_after_acq = True
                                    if "STG" in line:
                                        stg_after_acq = True
                                if "LDG" in line and "CONSTANT" in line:
                                    ldg_const.append(line.strip())
                        assert acq_seen, f"{fname}: missing ACQBULK in SASS"
                        assert not bra_before_acq, (
                            f"{fname}: branch precedes ACQBULK: {bra_before_acq[:3]}"
                        )
                        assert not gmem_before_acq, (
                            f"{fname}: global access precedes ACQBULK: {gmem_before_acq[:3]}"
                        )
                        assert ldg_after_acq and stg_after_acq, (
                            f"{fname}: expected both LDG and STG after ACQBULK"
                        )
                        assert not ldg_const, (
                            f"{fname}: non-coherent LDG.E.CONSTANT in consumer-PDL SASS: {ldg_const[:3]}"
                        )
            assert audited_group_funcs == 1, (
                f"expected 1 audited Nvfp4DecodeRouteGroupAndZero kernel, got {audited_group_funcs}"
            )

        gen = torch.Generator(device="cpu").manual_seed(1)
        logits = (torch.randn((m, num_experts), generator=gen) * 10.0 + 5.0).to(
            device=device, dtype=torch.bfloat16
        )
        output = torch.empty((m, k), dtype=torch.bfloat16, device=device)
        topk_logits = output.view(torch.float32).reshape(-1)[: m * top_k].view(m, top_k)
        topk_ids = torch.empty((m, top_k), dtype=torch.int32, device=device)
        topk_weights = torch.empty((m, top_k), dtype=torch.float32, device=device)
        u_expert = torch.empty((m * top_k,), dtype=torch.int32, device=device)
        u_slot = torch.empty((m * top_k,), dtype=torch.int32, device=device)
        u_count = torch.empty((m * top_k,), dtype=torch.int32, device=device)
        u_tok = torch.empty((m * top_k * 8,), dtype=torch.int32, device=device)
        u_wt = torch.empty((m * top_k * 8,), dtype=torch.float32, device=device)
        u_num = torch.empty((1,), dtype=torch.int32, device=device)
        dummy_i32 = torch.empty((1,), dtype=torch.int32, device=device)
        u_nums = torch.empty((48,), dtype=torch.int32, device=device)
        out_nz = torch.empty((48,), dtype=torch.int32, device=device)
        big = torch.randn((64, 2560), dtype=torch.bfloat16, device=device)
        w = torch.randn((2560, 2560), dtype=torch.bfloat16, device=device)
        side = torch.cuda.Stream(device=device)

        gmem = cute.AddressSpace.gmem
        p_ids = make_ptr(Int32, topk_ids.data_ptr(), gmem, assumed_align=4)
        p_wts = make_ptr(Float32, topk_weights.data_ptr(), gmem, assumed_align=4)
        p_dum = make_ptr(Int32, dummy_i32.data_ptr(), gmem, assumed_align=4)
        p_ue = make_ptr(Int32, u_expert.data_ptr(), gmem, assumed_align=4)
        p_us = make_ptr(Int32, u_slot.data_ptr(), gmem, assumed_align=4)
        p_uc = make_ptr(Int32, u_count.data_ptr(), gmem, assumed_align=4)
        p_ut = make_ptr(Int32, u_tok.data_ptr(), gmem, assumed_align=4)
        p_uw = make_ptr(Float32, u_wt.data_ptr(), gmem, assumed_align=4)
        p_un = make_ptr(Int32, u_num.data_ptr(), gmem, assumed_align=4)
        p_out = make_ptr(Uint32, output.data_ptr(), gmem, assumed_align=16)

        def launch_group() -> None:
            k_grp(
                p_ids,
                p_wts,
                p_dum,
                p_dum,
                p_dum,
                p_ue,
                p_us,
                p_uc,
                p_ut,
                p_uw,
                p_un,
                p_out,
                Int32(m),
                Int32(m * top_k),
                current_cuda_stream(),
            )

        def run_pair() -> None:
            topk_ids.fill_(-1)
            topk_weights.zero_()
            route_topk(
                logits,
                topk_logits,
                topk_ids,
                topk_weights,
                renormalize=True,
                score_func="softmax",
            )
            launch_group()

        with torch.cuda.stream(side):
            _ = big @ w
        run_pair()
        torch.cuda.synchronize()
        expected_u = int(u_num.item())
        assert 0 < expected_u <= m * top_k
        assert not bool(output.view(torch.int16).ne(0).any().item())
        ref_ids = topk_ids.clone()
        ref_wts = topk_weights.clone()
        # Include -0.0 (0x80000000 -> BF16 int16(-32768)) alongside non-zero floats
        # to catch both signed-min bit patterns and regular float writes on WAW races.
        ref_logits = torch.full((m * top_k,), 1.0, dtype=torch.float32, device=device)
        ref_logits[0::2] = -0.0
        ref_u_expert = u_expert[:expected_u].clone()
        ref_u_count = u_count[:expected_u].clone()
        ref_u_tok = u_tok[: expected_u * 8].clone()
        ref_u_wt = u_wt[: expected_u * 8].clone()

        # 2. Deterministic early-release delayed PDL producer -> Nvfp4DecodeRouteGroupAndZero:
        # verifies CTA 0 RAW safety against poisoned topk_ids/topk_weights and
        # CTAs > 0 WAW safety against late aliased topk_logits writes.
        def run_delayed_pair() -> None:
            _impl.launch_triton(
                _delayed_route_pdl_producer_kernel,
                (1,),
                topk_logits.view(-1),
                topk_ids.view(-1),
                topk_weights.view(-1),
                ref_logits,
                ref_ids.view(-1),
                ref_wts.view(-1),
                m * top_k,
                BLOCK_N=128,
                DELAY_NS=500_000,
                launch_pdl=False,
            )
            launch_group()

        run_delayed_pair()
        torch.cuda.synchronize()

        delayed_graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(delayed_graph):
                run_delayed_pair()
            for _ in range(3):
                topk_ids.fill_(-1)
                topk_weights.zero_()
                u_num.fill_(-1)
                u_expert.fill_(-1)
                u_count.zero_()
                u_tok.fill_(-1)
                u_wt.zero_()
                output.fill_(1.0)
                torch.cuda.synchronize()
                delayed_graph.replay()
                torch.cuda.synchronize()
                assert int(u_num.item()) == expected_u
                assert torch.equal(u_expert[:expected_u], ref_u_expert)
                assert torch.equal(u_count[:expected_u], ref_u_count)
                for u_idx in range(expected_u):
                    cnt = int(ref_u_count[u_idx].item())
                    lo = u_idx * 8
                    hi = lo + cnt
                    assert torch.equal(u_tok[lo:hi], ref_u_tok[lo:hi])
                    assert torch.equal(u_wt[lo:hi], ref_u_wt[lo:hi])
                assert not bool(output.view(torch.int16).ne(0).any().item())
        finally:
            delayed_graph.reset()

        # 3. 48-layer aliased-buffer route_topk -> Nvfp4DecodeRouteGroupAndZero
        # CUDA-graph replay under concurrent side-stream GEMM load.
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                for i in range(48):
                    ev = torch.cuda.Event()
                    ev.record()
                    with torch.cuda.stream(side):
                        side.wait_event(ev)
                        _ = big @ w
                    run_pair()
                    u_nums[i].copy_(u_num[0])
                    out_nz[i].copy_(
                        output.view(torch.int16).ne(0).any().to(torch.int32)
                    )
                    ev2 = torch.cuda.Event()
                    ev2.record(side)
                    torch.cuda.current_stream(device).wait_event(ev2)

            for _ in range(200):
                graph.replay()
                torch.cuda.synchronize()
                assert torch.all(u_nums == expected_u)
                assert torch.all(out_nz == 0)
        finally:
            graph.reset()
    finally:
        clear_compile_cache()
        nvfp4_decode_tc_mod._COMPILED_CACHE.clear()
