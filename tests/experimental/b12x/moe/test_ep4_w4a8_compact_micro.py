"""CPU policy, contract, and SM120 GPU tests for EP4 W4A8_MX compact-micro and ep_local_world_size."""

from __future__ import annotations

from dataclasses import replace

import pytest

from b12x._lib.quant.nvfp4_csf import Nvfp4CsfDecoder, _mode2_ballot_grid_y
from b12x.moe._shared.kernels.w4a8_compact_micro import _DirectW4A8CompactLaunch
from b12x.moe.fused_moe._impl import (
    _heuristic_moe_decode_config,
    _uses_w4a8_n64_repack,
    _w4a8_mx_micro_preferred,
)
from b12x.moe.fused_moe._preparation import _program_query_payload
from b12x.moe.fused_moe._tuning import (
    TUNING,
    MoeDecodeConfig,
    MoeDecodeQuery,
    contract_for_query,
    validate_moe_decode_config,
)
from b12x.moe.fused_moe.execution import ExecutionCapacity
from b12x.preparation import DeviceIdentity, FrozenMapping


def _ep4_query(
    *,
    num_tokens: int,
    intermediate_size: int = 2304,
    activation: str = "silu",
    ep_local_world_size: int = 1,
    csf_inline_scales: bool = False,
    prequantized_input: bool = False,
    deterministic_output: bool = True,
) -> MoeDecodeQuery:
    top_k = 6
    return MoeDecodeQuery(
        quant_mode="w4a8_mx",
        quant_modes=("w4a8_mx",),
        source_format="fp4_e8m0_k32",
        activation=activation,
        io_dtype="bfloat16",
        num_experts=96,
        hidden_size=5120,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_tokens=num_tokens,
        routed_rows=num_tokens * top_k,
        route_num_experts=None,
        route_logits_dtype=None,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=deterministic_output,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        w13_layout="gate_up",
        weight_layouts=("qmma_repacked",),
        w4a16_weight_layout=None,
        w4a16_scale_format=None,
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe=None,
        controls=FrozenMapping(),
        csf_inline_scales=csf_inline_scales,
        prequantized_input=prequantized_input,
        ep_local_world_size=ep_local_world_size,
    )


def test_uses_w4a8_n64_repack_predicate():
    assert _uses_w4a8_n64_repack(576, "silu")
    assert _uses_w4a8_n64_repack(576, "situ")
    assert _uses_w4a8_n64_repack(1152, "silu")
    assert _uses_w4a8_n64_repack(2048, "silu")
    assert _uses_w4a8_n64_repack(2304, "silu")
    assert not _uses_w4a8_n64_repack(1024, "silu")
    assert not _uses_w4a8_n64_repack(2304, "situ")
    assert not _uses_w4a8_n64_repack(2304, "geglu")
    assert not _uses_w4a8_n64_repack(768, "silu")


def test_direct_compact_launch_decouples_n64_repacked_from_tail():
    ep4 = _DirectW4A8CompactLaunch(
        max_tokens=16,
        num_topk=6,
        k=5120,
        n=2304,
        experts=96,
        input_scale_count=96,
        down_scale_count=96,
        swiglu_limit=None,
        fast_math=True,
        sm_count=128,
    )
    assert ep4.n64_repacked is True
    assert ep4.n64_tail is False
    assert ep4.projection.n64_repacked is True
    assert ep4.projection.n64_tail is False
    assert ep4.phase2.n64_repacked is True
    assert ep4.phase2.n64_tail is False

    tp4 = _DirectW4A8CompactLaunch(
        max_tokens=16,
        num_topk=6,
        k=5120,
        n=576,
        experts=96,
        input_scale_count=96,
        down_scale_count=96,
        swiglu_limit=None,
        fast_math=True,
        sm_count=128,
    )
    assert tp4.n64_repacked is True
    assert tp4.n64_tail is True


def test_ep4_micro_cap_dense_vs_ep_local_and_contract_isolation():
    rtx = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    assert _w4a8_mx_micro_preferred(_ep4_query(num_tokens=32), rtx) is True
    assert _w4a8_mx_micro_preferred(_ep4_query(num_tokens=48), rtx) is False
    assert (
        _w4a8_mx_micro_preferred(_ep4_query(num_tokens=48, ep_local_world_size=4), rtx)
        is True
    )
    assert (
        _w4a8_mx_micro_preferred(_ep4_query(num_tokens=128, ep_local_world_size=4), rtx)
        is True
    )
    assert (
        _w4a8_mx_micro_preferred(_ep4_query(num_tokens=129, ep_local_world_size=4), rtx)
        is False
    )

    q_w1 = _ep4_query(num_tokens=64, ep_local_world_size=1)
    q_w4 = _ep4_query(num_tokens=64, ep_local_world_size=4)
    assert contract_for_query(q_w1) is TUNING
    assert "ep_local_world_size" not in q_w1.to_dict()
    assert (
        contract_for_query(q_w4).query_schema_version == TUNING.query_schema_version + 1
    )
    assert "ep_local_world_size" not in _program_query_payload(q_w4)

    w1_backends = {c.backend for _, c in contract_for_query(q_w1).choices(q_w1, rtx)}
    w4_backends = {c.backend for _, c in contract_for_query(q_w4).choices(q_w4, rtx)}
    assert "micro" not in w1_backends
    assert "micro" in w4_backends
    assert contract_for_query(q_w1).default_config(q_w1, rtx).dynamic_tile_m == 64
    q_w4_csf = replace(q_w4, csf_inline_scales=True)
    assert (
        contract_for_query(q_w4_csf).default_config(q_w4_csf, rtx).csf_inline_scales
        is False
    )


def test_ep4_situ_dynamic_tile_m_128_floor():
    rtx = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    cfg = _heuristic_moe_decode_config(_ep4_query(num_tokens=8, activation="situ"), rtx)
    assert cfg.backend == "dynamic"
    assert cfg.dynamic_tile_m == 128


def test_ep4_situ_m128_promotion_respects_output_layout_and_controls():
    rtx = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    base = _ep4_query(num_tokens=8, activation="situ")

    cfg_routes = _heuristic_moe_decode_config(
        replace(base, output_layout="routes"), rtx
    )
    assert cfg_routes.backend == "dynamic"
    assert cfg_routes.dynamic_tile_m != 128

    cfg_ready_queue = _heuristic_moe_decode_config(
        replace(base, controls=FrozenMapping({"dynamic_work_source": "ready_queue"})),
        rtx,
    )
    assert cfg_ready_queue.backend == "dynamic"
    assert cfg_ready_queue.dynamic_tile_m != 128

    cfg_explicit_tile = _heuristic_moe_decode_config(
        replace(base, controls=FrozenMapping({"dynamic_tile_mn": (32, 128)})),
        rtx,
    )
    assert cfg_explicit_tile.backend == "dynamic"
    assert cfg_explicit_tile.dynamic_tile_m != 128


def test_execution_capacity_validates_ep_local_world_size():
    assert ExecutionCapacity(max_tokens=32, top_k=6).ep_local_world_size == 1
    assert (
        ExecutionCapacity(
            max_tokens=32, top_k=6, ep_local_world_size=4
        ).ep_local_world_size
        == 4
    )
    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="ep_local_world_size"):
            ExecutionCapacity(max_tokens=32, top_k=6, ep_local_world_size=bad)


def test_mode2_ballot_grid_y_with_ep_local_divisor():
    assert _mode2_ballot_grid_y(96, (32 * 6 + 3) // 4) == 12
    assert _mode2_ballot_grid_y(96, (48 * 6 + 3) // 4) == 24
    assert _mode2_ballot_grid_y(96, 32 * 6) == 96


@pytest.mark.parametrize("intermediate_size", (1024, 1152, 2304))
def test_validate_rejects_micro_fc1_tile_n64_on_128_aligned_compact_width(
    intermediate_size,
):
    q = _ep4_query(num_tokens=4, intermediate_size=intermediate_size)
    cfg_n64 = MoeDecodeConfig(
        backend="micro",
        route_planner="internal",
        max_active_clusters=None,
        micro_fc1_tile_n=64,
    )
    with pytest.raises(ValueError, match="N64 FC1 tiles"):
        validate_moe_decode_config(q, cfg_n64, None)
    cfg_n128 = replace(cfg_n64, micro_fc1_tile_n=128)
    validate_moe_decode_config(q, cfg_n128, None)


def test_validate_accepts_micro_fc1_tile_n64_on_n64_tail_width():
    q = _ep4_query(num_tokens=4, intermediate_size=576)
    cfg_n64 = MoeDecodeConfig(
        backend="micro",
        route_planner="internal",
        max_active_clusters=None,
        micro_fc1_tile_n=64,
    )
    validate_moe_decode_config(q, cfg_n64, None)


@pytest.mark.parametrize("bad", (0, -1, True, None, "4"))
def test_invalid_ep_local_world_size_does_not_alias_v33_or_raise_type_error(bad):
    q_single = _ep4_query(num_tokens=4, ep_local_world_size=1)
    q_bad = _ep4_query(num_tokens=4, ep_local_world_size=bad)
    contract = contract_for_query(q_bad)
    assert contract is TUNING
    payload = q_bad.to_dict()
    assert payload != q_single.to_dict()
    assert payload["ep_local_world_size"] == bad
    assert type(payload["ep_local_world_size"]) is type(bad)
    with pytest.raises(ValueError, match="ep_local_world_size"):
        contract.validate_query(q_bad, None)


@pytest.mark.parametrize("bad", (0, -1, True, 1.5, "4"))
def test_csf_decoder_rejects_invalid_route_divisor_unconditionally(bad):
    decoder = object.__new__(Nvfp4CsfDecoder)
    with pytest.raises(ValueError, match="route_divisor"):
        decoder.decode(None, None, None, route_divisor=bad)


@pytest.mark.parametrize("intermediate_size", (576, 1024, 2304))
@pytest.mark.parametrize("activation", ("silu", "situ"))
def test_sm120_prequantized_csf_prefill_m4096_eligible_and_off_effort(
    intermediate_size, activation
):
    """SM120 prequantized CSF prefill at M>=4096 keeps route_planner='triton' eligible."""
    rtx = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    q = _ep4_query(
        num_tokens=4096,
        intermediate_size=intermediate_size,
        activation=activation,
        prequantized_input=True,
        csf_inline_scales=True,
        deterministic_output=False,
    )
    default = TUNING.default_config(q, rtx)
    assert default.route_planner == "triton"

    eligible = TUNING.eligible_plan(q, rtx)
    assert default in {cfg for _, cfg in eligible.candidates}

    cfg_default = TUNING.configure(q, device=rtx)
    default_payload = TUNING.config_payload(cfg_default.default)
    cfg_default.space.validate(default_payload)
    assert TUNING.lower(q, rtx, default_payload) == cfg_default.default

    q_off = replace(q, autotune_effort="off")
    cfg_off = TUNING.configure(q_off, device=rtx)
    assert list(TUNING.iterate(cfg_off)) == [
        (TUNING.config_payload(cfg_off.default), cfg_off.default)
    ]


@pytest.mark.parametrize("intermediate_size", (1152, 2304))
def test_ep4_wide_n_compact_micro_csf_inline_pdl_sm120_parity(intermediate_size):
    """SM120 coalesced compact micro with wide N, csf_inline_scales=True, and default PDL compiles and matches native dense scales."""
    import torch

    from b12x.moe import fused_moe as moe
    from b12x.moe._shared.kernels.w4a8_compact_micro import w4a8_compact_pdl_enabled
    from b12x.moe.fused_moe._csf_preparation import prepare_online_csf_weights
    from b12x.preparation import PreparationSession, PreparedCall, detect_device
    from tests.experimental.b12x.conftest import require_b12x

    device = require_b12x()
    assert w4a8_compact_pdl_enabled(device)

    h, n, e, topk, tokens = 2048, intermediate_size, 8, 4, 32
    g = torch.Generator(device=device).manual_seed(41 + n)
    w13 = torch.randint(
        0, 256, (e, 2 * n, h // 2), generator=g, device=device, dtype=torch.uint8
    )
    w2 = torch.randint(
        0, 256, (e, h, n // 2), generator=g, device=device, dtype=torch.uint8
    )

    def _make_scales(shape):
        base = torch.randint(
            120, 125, shape[:-1] + (1,), generator=g, device=device, dtype=torch.int32
        )
        off = torch.randint(0, 2, shape, generator=g, device=device, dtype=torch.int32)
        sc = (base + off).to(torch.uint8)
        mask = torch.rand(shape, generator=g, device=device) < 0.04
        wild = torch.randint(
            110, 117, shape, generator=g, device=device, dtype=torch.uint8
        )
        return torch.where(mask, wild, sc)

    w13_s = _make_scales((e, 2 * n, h // 32))
    w2_s = _make_scales((e, h, n // 32))
    one = torch.ones(e, device=device, dtype=torch.float32)

    wplan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w31"),
        activation=moe.ActivationSpec(
            mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16, swiglu_limit=None
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=n),
    )
    nat = moe.prepare_weights(
        plan=wplan,
        weights=moe.PackedWeights(
            w13=w13.clone(),
            w2=w2.clone(),
            w13_block_scales=w13_s.clone(),
            w2_block_scales=w2_s.clone(),
            w13_global_scales=one.clone(),
            w2_global_scales=one.clone(),
        ),
    )
    scratch_scales = (
        torch.empty_like(nat._impl.w1_blockscale).view(torch.uint8),
        torch.empty_like(nat._impl.w2_blockscale).view(torch.uint8),
    )
    csf = prepare_online_csf_weights(
        wplan,
        moe.PackedWeights(
            w13=w13.clone(),
            w2=w2.clone(),
            w13_block_scales=w13_s.clone(),
            w2_block_scales=w2_s.clone(),
            w13_global_scales=one.clone(),
            w2_global_scales=one.clone(),
        ),
        scratch_scales,
    )

    x = torch.randn((tokens, h), generator=g, dtype=torch.bfloat16, device=device) * 0.1
    logits = torch.randn((tokens, e), generator=g, dtype=torch.float32, device=device)
    vals, ids = torch.topk(logits, topk, dim=-1)
    weights = torch.softmax(vals, dim=-1).to(torch.float32)
    ids = ids.to(torch.int32)

    dev_id = detect_device(device).identity
    outputs = {}
    for kind, owner, inline in (("native", nat, False), ("csf_inl", csf, True)):
        plan = moe.plan_execution(
            experts=owner,
            capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=topk),
            invocation={"fast_math": False},
            routing=moe.RoutingSpec(deterministic_output=True),
        )
        base_cfg = plan.contract.default_config(plan.query, dev_id)
        cfg = replace(
            base_cfg,
            backend="micro",
            micro_fc1_tile_n=128,
            dynamic_tile_m=None,
            dynamic_route_mode=None,
            csf_inline_scales=inline,
        )
        plan = replace(plan, override=cfg)

        def prepare_call(state):
            sc = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in state.scratch.scratch_specs()
            )
            out = torch.empty_like(x)
            b = state.bind(
                a=x,
                topk_ids=ids,
                topk_weights=weights,
                output=out,
                scratch=sc,
                input_scales_static=True,
            )
            return PreparedCall(run=lambda: state.run(b), output=out, owners=(sc, b))

        with PreparationSession(
            device=device, autotune=False, compile_workers=4
        ) as sess:
            sess.prepare(
                (plan.request(name=f"ep4-micro-{kind}-{n}", prepare_call=prepare_call),)
            )
            sc = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in plan.scratch_specs()
            )
            out = torch.empty_like(x)
            binding = moe.bind(
                plan,
                a=x,
                topk_ids=ids,
                topk_weights=weights,
                output=out,
                scratch=sc,
                input_scales_static=True,
            )
            if inline:
                for buf in scratch_scales:
                    buf.fill_(0x7F)
            moe.run(binding=binding)
            torch.cuda.synchronize()
            outputs[kind] = out.clone()

    assert torch.isfinite(outputs["csf_inl"]).all()
    assert torch.count_nonzero(outputs["csf_inl"]) > 0
    assert torch.equal(outputs["csf_inl"], outputs["native"])


def test_ep4_local_world_size_route_divisor_masked_routes_sm120_parity():
    """SM120 GPU parity for ep_local_world_size=4 (route_divisor=4) with masked -1 routes across external CSF, inline CSF, and native dense scales."""
    import torch

    from b12x.moe import fused_moe as moe
    from b12x.moe.fused_moe._csf_preparation import prepare_online_csf_weights
    from b12x.preparation import PreparationSession, PreparedCall, detect_device
    from tests.experimental.b12x.conftest import require_b12x

    device = require_b12x()

    h, n, e, topk, tokens = 2048, 2304, 16, 6, 48
    g = torch.Generator(device=device).manual_seed(4994)
    w13 = torch.randint(
        0, 256, (e, 2 * n, h // 2), generator=g, device=device, dtype=torch.uint8
    )
    w2 = torch.randint(
        0, 256, (e, h, n // 2), generator=g, device=device, dtype=torch.uint8
    )

    def _make_scales(shape):
        base = torch.randint(
            120, 125, shape[:-1] + (1,), generator=g, device=device, dtype=torch.int32
        )
        off = torch.randint(0, 2, shape, generator=g, device=device, dtype=torch.int32)
        sc = (base + off).to(torch.uint8)
        mask = torch.rand(shape, generator=g, device=device) < 0.04
        wild = torch.randint(
            110, 117, shape, generator=g, device=device, dtype=torch.uint8
        )
        return torch.where(mask, wild, sc)

    w13_s = _make_scales((e, 2 * n, h // 32))
    w2_s = _make_scales((e, h, n // 32))
    one = torch.ones(e, device=device, dtype=torch.float32)

    wplan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w31"),
        activation=moe.ActivationSpec(
            mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16, swiglu_limit=None
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=n),
    )
    nat = moe.prepare_weights(
        plan=wplan,
        weights=moe.PackedWeights(
            w13=w13.clone(),
            w2=w2.clone(),
            w13_block_scales=w13_s.clone(),
            w2_block_scales=w2_s.clone(),
            w13_global_scales=one.clone(),
            w2_global_scales=one.clone(),
        ),
    )
    scratch_scales = (
        torch.empty_like(nat._impl.w1_blockscale).view(torch.uint8),
        torch.empty_like(nat._impl.w2_blockscale).view(torch.uint8),
    )
    csf = prepare_online_csf_weights(
        wplan,
        moe.PackedWeights(
            w13=w13.clone(),
            w2=w2.clone(),
            w13_block_scales=w13_s.clone(),
            w2_block_scales=w2_s.clone(),
            w13_global_scales=one.clone(),
            w2_global_scales=one.clone(),
        ),
        scratch_scales,
    )

    x = torch.randn((tokens, h), generator=g, dtype=torch.bfloat16, device=device) * 0.1
    logits = torch.randn(
        (tokens, e * 4), generator=g, dtype=torch.float32, device=device
    )
    vals, global_ids = torch.topk(logits, topk, dim=-1)
    weights = torch.softmax(vals, dim=-1).to(torch.float32)
    # Only experts in [0, e) belong to this EP4 rank; remote routes are masked to -1.
    ids = torch.where(global_ids < e, global_ids, torch.full_like(global_ids, -1)).to(
        torch.int32
    )
    assert (ids == -1).any()
    assert (ids >= 0).any()

    dev_id = detect_device(device).identity
    outputs = {}
    for kind, owner, inline in (
        ("native", nat, False),
        ("csf_ext_div4", csf, False),
        ("csf_inl_div4", csf, True),
    ):
        plan = moe.plan_execution(
            experts=owner,
            capacity=moe.ExecutionCapacity(
                max_tokens=tokens, top_k=topk, ep_local_world_size=4
            ),
            invocation={"fast_math": False},
            routing=moe.RoutingSpec(deterministic_output=True),
        )
        base_cfg = plan.contract.default_config(plan.query, dev_id)
        cfg = replace(
            base_cfg,
            backend="micro",
            micro_fc1_tile_n=128,
            dynamic_tile_m=None,
            dynamic_route_mode=None,
            csf_inline_scales=inline,
        )
        plan = replace(plan, override=cfg)

        def prepare_call(state):
            sc = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in state.scratch.scratch_specs()
            )
            out = torch.empty_like(x)
            b = state.bind(
                a=x,
                topk_ids=ids,
                topk_weights=weights,
                output=out,
                scratch=sc,
                input_scales_static=True,
            )
            return PreparedCall(run=lambda: state.run(b), output=out, owners=(sc, b))

        with PreparationSession(
            device=device, autotune=False, compile_workers=4
        ) as sess:
            sess.prepare(
                (plan.request(name=f"ep4-div4-{kind}", prepare_call=prepare_call),)
            )
            sc = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in plan.scratch_specs()
            )
            out = torch.empty_like(x)
            binding = moe.bind(
                plan,
                a=x,
                topk_ids=ids,
                topk_weights=weights,
                output=out,
                scratch=sc,
                input_scales_static=True,
            )
            if kind != "native":
                for buf in scratch_scales:
                    buf.fill_(0x7F)
            moe.run(binding=binding)
            torch.cuda.synchronize()
            outputs[kind] = out.clone()

    assert torch.isfinite(outputs["csf_ext_div4"]).all()
    assert torch.isfinite(outputs["csf_inl_div4"]).all()
    assert torch.count_nonzero(outputs["native"]) > 0
    # Tokens with all routes masked to -1 must produce exact zeros.
    fully_masked = (ids == -1).all(dim=-1)
    if fully_masked.any():
        for kind in outputs:
            assert torch.equal(
                outputs[kind][fully_masked],
                torch.zeros_like(outputs[kind][fully_masked]),
            )
    assert torch.equal(outputs["csf_ext_div4"], outputs["native"])
    assert torch.equal(outputs["csf_inl_div4"], outputs["native"])


def test_ep4_prequantized_sm120_m128_crossover_and_m16_pruning():
    rtx = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")

    # Prequantized DP-EP wide-intermediate (N=2304, E=96, K=6): M128 starts at M=512 (32 * E).
    assert (
        _heuristic_moe_decode_config(
            _ep4_query(num_tokens=256, prequantized_input=True), rtx
        ).dynamic_tile_m
        == 64
    )
    for tokens in (512, 1024, 2048, 12288):
        cfg = _heuristic_moe_decode_config(
            _ep4_query(num_tokens=tokens, prequantized_input=True), rtx
        )
        assert cfg.backend == "dynamic"
        assert cfg.dynamic_tile_m == 128

    # Broader expert counts (E=32/64/128) require both per-expert density (32 * E)
    # and an intermediate-size-dependent total routed-row floor:
    # - I == 1024 (< 1536) requires >= 3072 routed rows so small-M shapes
    #   (E=32 M=256..384, E=64 M=256..416) stay on M64.
    # - I >= 1536 (1536/2048/2304) uses >= 2048 routed rows so M=342..511
    #   (rr=2052..3066) capture M128 gains while M=256 (rr=1536) stays on M64.
    q_e32_256 = replace(
        _ep4_query(num_tokens=256, intermediate_size=1024, prequantized_input=True),
        num_experts=32,
        routed_rows=256 * 6,
    )
    assert _heuristic_moe_decode_config(q_e32_256, rtx).dynamic_tile_m == 64
    q_e32_384_i1024 = replace(q_e32_256, num_tokens=384, routed_rows=384 * 6)
    assert _heuristic_moe_decode_config(q_e32_384_i1024, rtx).dynamic_tile_m == 64
    q_e32_512 = replace(q_e32_256, num_tokens=512, routed_rows=512 * 6)
    assert _heuristic_moe_decode_config(q_e32_512, rtx).dynamic_tile_m == 128

    for inter in (1536, 2048, 2304):
        q_e64_256 = replace(
            _ep4_query(
                num_tokens=256, intermediate_size=inter, prequantized_input=True
            ),
            num_experts=64,
            routed_rows=256 * 6,
        )
        assert _heuristic_moe_decode_config(q_e64_256, rtx).dynamic_tile_m == 64
        q_e64_342 = replace(q_e64_256, num_tokens=342, routed_rows=342 * 6)
        assert _heuristic_moe_decode_config(q_e64_342, rtx).dynamic_tile_m == 128
        q_e32_342 = replace(q_e64_342, num_experts=32)
        assert _heuristic_moe_decode_config(q_e32_342, rtx).dynamic_tile_m == 128

    q_e64_384_i1024 = replace(
        _ep4_query(num_tokens=384, intermediate_size=1024, prequantized_input=True),
        num_experts=64,
        routed_rows=384 * 6,
    )
    assert _heuristic_moe_decode_config(q_e64_384_i1024, rtx).dynamic_tile_m == 64
    q_e64_512_i1024 = replace(q_e64_384_i1024, num_tokens=512, routed_rows=512 * 6)
    assert _heuristic_moe_decode_config(q_e64_512_i1024, rtx).dynamic_tile_m == 128

    q_e128_512 = replace(
        _ep4_query(num_tokens=512, intermediate_size=2048, prequantized_input=True),
        num_experts=128,
        routed_rows=512 * 6,
    )
    assert _heuristic_moe_decode_config(q_e128_512, rtx).dynamic_tile_m == 64
    q_e128_1024 = replace(q_e128_512, num_tokens=1024, routed_rows=1024 * 6)
    assert _heuristic_moe_decode_config(q_e128_1024, rtx).dynamic_tile_m == 128

    # Non-prequantized BF16 keeps the > 64 * E threshold (M=1024 -> 64, M=2048 -> 128).
    assert (
        _heuristic_moe_decode_config(
            _ep4_query(num_tokens=1024, prequantized_input=False), rtx
        ).dynamic_tile_m
        == 64
    )
    assert (
        _heuristic_moe_decode_config(
            _ep4_query(num_tokens=2048, prequantized_input=False), rtx
        ).dynamic_tile_m
        == 128
    )

    # Standard tuning prunes dynamic_tile_m=16 on SM120 wide-intermediate prequantized EP4
    # for M >= 128 (including large hetero-receive envelopes), while audit still exposes it.
    for tokens in (128, 512, 12288):
        q_std = _ep4_query(
            num_tokens=tokens, prequantized_input=True, deterministic_output=False
        )
        std_tiles = {
            c.dynamic_tile_m
            for _, c in contract_for_query(q_std).choices(q_std, rtx)
            if c.backend == "dynamic"
        }
        assert 16 not in std_tiles
        assert {64, 128}.issubset(std_tiles)

        q_audit = replace(q_std, autotune_effort="audit")
        audit_tiles = {
            c.dynamic_tile_m
            for _, c in contract_for_query(q_audit).choices(q_audit, rtx)
            if c.backend == "dynamic"
        }
        assert 16 in audit_tiles
