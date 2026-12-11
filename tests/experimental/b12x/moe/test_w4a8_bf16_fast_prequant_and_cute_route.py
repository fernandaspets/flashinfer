"""CPU regression tests for BF16 fast-prequant eligibility, int64 route planning, and CuTe route_topk."""

from __future__ import annotations

import ast
import glob
import inspect
import os
import re
import tempfile
from types import SimpleNamespace

import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_ptr
from cutlass.cutlass_dsl import Float32, Int32, Int64
import pytest
import torch

from b12x.moe._shared.kernels import prequant_route_cute
from b12x.moe._shared.kernels.prequant_route_cute import PrequantRoutePlanCute
from b12x.moe._shared.routing_cute import _RouteTopKCuteKernel
from b12x.moe.fused_moe import _impl, _preparation


def _extract_ptx_entry(ptx: str, entry_name: str) -> str:
    match = re.search(rf"\.visible\s+\.entry\s+\S*{entry_name}\S*\(", ptx)
    assert match is not None, f"{entry_name} entry not found in PTX"
    rest = ptx[match.start() :]
    next_entry = re.search(r"\n\.visible\s+\.entry\s+", rest[1:])
    return rest if next_entry is None else rest[: next_entry.start() + 1]


def test_route_topk_cute_ptx_guards_nan_and_unfilled_slots():
    """SM120a PTX for _RouteTopKCuteKernel must guard NaNs and empty best==0 slots."""
    kernel = _RouteTopKCuteKernel(
        num_experts=64,
        top_k=6,
        renormalize=True,
        has_correction_bias=True,
        has_image_bias=False,
        has_valid_tokens=False,
        warps_per_cta=1,
        use_pdl=True,
    )
    stream = make_fake_stream(use_tvm_ffi_env_stream=False)
    with tempfile.TemporaryDirectory(prefix="route_topk_cute_ptx_") as td:
        cute.compile(
            kernel,
            make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=2),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=1),
            make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int64(64),
            Int64(6),
            Int64(6),
            Int64(6),
            Int64(1),
            Int64(1),
            Int64(1),
            Float32(1.0),
            Int32(16),
            stream,
            options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={td}",
        )
        ptx_files = sorted(glob.glob(os.path.join(td, "*.ptx")))
        assert ptx_files, "expected CuTe PTX dump for _RouteTopKCuteKernel"
        ptx = open(ptx_files[0], encoding="utf-8").read()

    # Two 32-lane chunks: _triton_log1p_nonneg_f32 canonicalizes NaN to 0f7FC00000
    # and selectable filters NaN logits/selection scores.
    assert len(re.findall(r"setp\.nan\.f32", ptx)) >= 4
    # Six top_k slots each test best != 0 before unpacking and emit qNaN if unfilled.
    assert len(re.findall(r"setp\.ne\.b64", ptx)) >= 6
    assert len(re.findall(r"0f7FC00000", ptx)) >= 8


def test_prequant_route_cute_uses_full_width_local_expert_id_for_int64():
    """All four route-ID bounds checks must go through local_expert_id with 64-bit compares."""
    src = inspect.getsource(prequant_route_cute)
    assert "topk_ids[idx].to(Int32)" not in src
    tree = ast.parse(src)
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "local_expert_id"
    ]
    assert len(calls) == 4

    def fake_i64(n: int):
        return make_fake_compact_tensor(
            cutlass.Int64, (n,), stride_order=(0,), assumed_align=8
        )

    def fake_i32(n: int):
        return make_fake_compact_tensor(
            cutlass.Int32, (n,), stride_order=(0,), assumed_align=4
        )

    def fake_f32(n: int):
        return make_fake_compact_tensor(
            cutlass.Float32, (n,), stride_order=(0,), assumed_align=4
        )

    fake_bf16 = make_fake_compact_tensor(
        cutlass.BFloat16, (1, 8), stride_order=(1, 0), assumed_align=16
    )
    stream = make_fake_stream(use_tvm_ffi_env_stream=False)
    planner = PrequantRoutePlanCute(
        tile_m=64,
        num_topk=6,
        store_pair_idx=True,
        zero_scatter=False,
        use_pdl=True,
    )
    with tempfile.TemporaryDirectory(prefix="prequant_route_i64_ptx_") as td:
        cute.compile(
            planner,
            fake_i64(96),
            fake_f32(96),
            fake_i32(32),
            fake_i32(32),
            fake_i32(33),
            fake_i32(34 * 64),
            fake_f32(34 * 64),
            fake_i32(34 * 9),
            fake_i32(34 * 9),
            fake_bf16,
            fake_i32(1),
            fake_i32(1),
            Int32(9),
            stream,
            options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={td}",
        )
        ptx_files = sorted(glob.glob(os.path.join(td, "*.ptx")))
        assert ptx_files, "expected CuTe PTX dump for PrequantRoutePlanCute"
        ptx = open(ptx_files[0], encoding="utf-8").read()

    for entry, min_cmp64 in (
        ("hist_kernel", 2),
        ("scatter_kernel", 2),
        ("fused_single_cta_kernel", 4),
    ):
        body = _extract_ptx_entry(ptx, entry)
        cmp64 = re.findall(r"setp\.(?:gt|ge|lt|le)\.[su]64", body)
        assert len(cmp64) >= min_cmp64, (
            f"{entry}: expected >={min_cmp64} 64-bit compares"
        )


def test_bf16_fast_prequant_eligible_matches_capacity_and_raw_routes():
    """Shared eligibility guard rejects raw_routes and insufficient packed scale scratch."""
    base = dict(
        prequantized_input=False,
        external_route_plan=False,
        raw_routes=False,
        quant_mode="w4a8_mx",
        w4a8_repacked=True,
        share_input_across_experts=True,
        materialize_intermediate=True,
        selected_tile_m=64,
        direct_routing=False,
        w4a8_trellis=False,
        m=128,
        k=512,
        input_dtype=torch.bfloat16,
        packed_a_bytes=128 * 512,
        scale_bytes=4096,
    )
    assert _impl._w4a8_bf16_fast_prequant_eligible(**base) is True
    # E=1, top_k=1, m=128, k=512, tile_m=64 allocates only 2048 scale bytes vs 4096 required.
    assert (
        _impl._w4a8_bf16_fast_prequant_eligible(**{**base, "scale_bytes": 2048})
        is False
    )
    # Insufficient packed_input byte capacity also disables the fast path.
    assert (
        _impl._w4a8_bf16_fast_prequant_eligible(
            **{**base, "packed_a_bytes": 128 * 512 - 1}
        )
        is False
    )
    # raw_routes disables the fast path even when w4a8_n64_repacked forces materialization.
    assert (
        _impl._w4a8_bf16_fast_prequant_eligible(**{**base, "raw_routes": True}) is False
    )
    # Live m fitting the scratch stays off when planned capacity_m does not fit.
    assert (
        _impl._w4a8_bf16_fast_prequant_eligible(**{**base, "m": 128, "capacity_m": 192})
        is False
    )


@pytest.mark.parametrize(
    "scale_rows,raw_routes,expected_prequant",
    [
        (128, False, False),  # 2048 B < 4096 B required for m=128, k=512
        (256, True, False),  # raw_routes=True stays off even when scratch fits
        (256, False, True),  # 4096 B fits m=128, k=512 with raw_routes=False
    ],
)
def test_program_carriers_respects_bf16_fast_prequant_capacity_and_raw_routes(
    monkeypatch, scale_rows: int, raw_routes: bool, expected_prequant: bool
):
    """_program_carriers must only precompile prequantized_input=True when eligible."""
    import b12x._lib.quant.mxfp8_rows as mxfp8_rows

    m, k, n = 128, 512, 576
    plan = SimpleNamespace(
        implementation="dynamic",
        quant_mode="w4a8_mx",
        activation="silu",
        weight_E=1,
        k=k,
        n=n,
        num_topk=1,
        routed_rows=m,
        max_rows=m,
        dtype=torch.bfloat16,
        deterministic_output=False,
        device=torch.device("cuda", 0),
        decode_config=SimpleNamespace(nvfp4_materialize_intermediate=False),
        controls={},
        swiglu_limit=None,
        swiglu_clamp_after_silu=False,
        swiglu_alpha=None,
        swiglu_beta=None,
    )
    core_plan = SimpleNamespace(
        tensor_specs=(
            SimpleNamespace(name="packed_input", shape=(1, m, k), dtype=torch.uint8),
            SimpleNamespace(
                name="packed_input_scale",
                shape=(scale_rows, k // 32),
                dtype=torch.uint8,
            ),
        )
    )
    scratch = SimpleNamespace(
        launch_plan=plan,
        _core_workspace_plan=core_plan,
        full_rotation=False,
        _prewarmed_fused_launches=(),
        _prewarmed_topk_sum_launches=(),
        _mixed_trellis_launches=(),
        _exl3_roofline_launches=None,
        _prewarmed_route_pack_launches=None,
    )
    caps = SimpleNamespace(
        w4a16_fast_math=False,
        reserve_sms=0,
        split_fc1_scales=False,
        output_layout="token",
        weight_plan=SimpleNamespace(
            trellis_bits=0,
            trellis_codebook=None,
            source_format="fp4_e8m0_k32",
            w4a8_weight_layout="qmma_repacked",
            intermediate_hadamard=False,
        ),
    )
    monkeypatch.setattr(
        _preparation,
        "_dynamic_program_arguments",
        lambda _plan, _caps: dict(
            n=n,
            w4a8_repacked=True,
            w4a8_n64_repacked=True,
            csf_inline_scales=False,
            direct_routing=False,
            external_route_plan=False,
            share_input_across_experts=True,
            prequantized_input=False,
            planned_tile_m=64,
            mma_warps=4,
            materialized_fc1_cta_budget=2,
            raw_routes=raw_routes,
        ),
    )
    monkeypatch.setattr(
        _preparation, "_trellis_kernel_options", lambda _plan: (None, False, False)
    )
    monkeypatch.setattr(
        _preparation, "sm120_consumer_pdl_enabled", lambda *_a, **_kw: True
    )
    monkeypatch.setattr(
        _preparation, "sm120_decode_pdl_default", lambda *_a, **_kw: True
    )
    monkeypatch.setattr(_impl, "_dynamic_pdl_enabled", lambda *_a, **_kw: False)
    quant_calls: list[tuple] = []
    monkeypatch.setattr(
        mxfp8_rows,
        "_get_compiled_mxfp8_rows_quant",
        lambda *args, **kwargs: (quant_calls.append((args, kwargs)) or object()),
    )
    dynamic_prequant: list[bool] = []
    monkeypatch.setattr(
        _impl,
        "_get_dynamic_kernel",
        lambda *_args, **kwargs: (
            dynamic_prequant.append(bool(kwargs["prequantized_input"]))
            or (object(), None)
        ),
    )

    _preparation._program_carriers(
        scratch,
        caps,
        None,
        input_scale_count=1,
        intermediate_scale_count=1,
    )
    assert dynamic_prequant == [expected_prequant, expected_prequant]
    assert len(quant_calls) == (1 if expected_prequant else 0)
