"""CPU contract tests for b12x decode GEMM, WO projection, KV RoPE, and compact MoE optimizations."""

from __future__ import annotations

import inspect
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.preparation import DeviceIdentity, FrozenMapping

RTX = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
GB10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")


@pytest.mark.parametrize(
    "device,rows,out_features,source_contiguous,use_tc_gemv,expected_tile_n",
    [
        # SM120 contiguous: M<=28 any N; M=29..32 N<=2560; M=33..48 N<=1024.
        (RTX, 28, 5128, True, True, 16),
        (RTX, 28, 2560, True, True, 32),
        (RTX, 29, 2560, True, True, 32),
        (RTX, 29, 2568, True, False, None),
        (RTX, 32, 2560, True, True, 32),
        (RTX, 32, 2568, True, False, None),
        (RTX, 33, 1024, True, True, 32),
        (RTX, 33, 1032, True, False, None),
        (RTX, 48, 1024, True, True, 32),
        (RTX, 48, 1032, True, False, None),
        (RTX, 49, 1024, True, False, None),
        # SM120 strided remains capped at M<=32.
        (RTX, 32, 5128, False, True, 16),
        (RTX, 32, 2560, False, True, 32),
        (RTX, 33, 5128, False, False, None),
        (RTX, 33, 1024, False, False, None),
        (RTX, 64, 5128, False, False, None),
        # SM121 (GB10) retains M<=28 contiguous / M<=32 strided and uses tile_n=32 for M>=17, 512<=N<=2560.
        (GB10, 28, 5128, True, True, 16),
        (GB10, 28, 2560, True, True, 32),
        (GB10, 29, 1024, True, False, None),
        (GB10, 29, 2560, True, False, None),
        (GB10, 32, 2560, True, False, None),
        (GB10, 48, 1024, True, False, None),
        (GB10, 32, 2560, False, True, 32),
        (GB10, 33, 2560, False, False, None),
    ],
)
def test_mxfp8_tc_gemv_default_limits_decode_width_and_strided_rows(
    device, rows, out_features, source_contiguous, use_tc_gemv, expected_tile_n
):
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery, TUNING

    query = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=rows,
        out_features=out_features,
        in_features=5120,
        padded_in_features=5120,
        source_contiguous=source_contiguous,
        autotune_effort="off",
    )
    config = TUNING.default_config(query, device)
    assert config.mode == ("a16" if use_tc_gemv else "quantized")
    assert (config.a16_backend == "tc_gemv") is use_tc_gemv
    assert config.tile_n == expected_tile_n
    TUNING.validate_config(query, config, device)
    choices = TUNING.choices(query, device)
    assert any(c == config for _, c in choices)


@pytest.mark.parametrize("device", [RTX, GB10])
@pytest.mark.parametrize("out_features", [64, 256, 504, 512, 1024, 2560, 2568, 5120])
def test_mxfp8_tc_gemv_choices_off_effort_and_sm121_unchanged(device, out_features):
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery, TUNING

    for rows in (16, 17, 24, 28, 29, 32, 48):
        for in_features in (1024, 2048, 5120):
            query = BlockscaledQuery(
                recipe="mxfp8",
                num_tokens=rows,
                out_features=out_features,
                in_features=in_features,
                padded_in_features=in_features,
                source_contiguous=True,
                autotune_effort="off",
            )
            default = TUNING.default_config(query, device)
            choices = TUNING.choices(query, device)
            assert choices
            assert any(cfg == default for _, cfg in choices)
            if device == GB10 and rows >= 29:
                assert default.mode == "quantized"
            elif default.a16_backend == "tc_gemv":
                want_n32 = (
                    rows >= 17 and in_features >= 2048 and 512 <= out_features <= 2560
                )
                assert default.tile_n == (32 if want_n32 else 16)


@pytest.mark.parametrize("sm_count", [170, 188])
@pytest.mark.parametrize("expected_m", [2048, 4096, 8192])
def test_high_sm_mxfp8_bk64_prefill_shapes_and_plan_guard(sm_count, expected_m):
    from b12x._lib.dense_gemm.policy import (
        _select_default_dense_gemm_plan,
        _select_mxfp8_tile_k,
        _use_high_sm_mxfp8_bk64_prefill,
        _validate_mxfp8_bk64_plan,
    )
    from b12x.gemm._tuning import DenseGemmQuery, TUNING as DENSE_TUNING

    device = DeviceIdentity("nvidia", (12, 0), sm_count, f"SM120-{sm_count}")
    # (5120, 8192) also exercises the k>=8192 exclusion guard in _select_default_dense_gemm_plan.
    for n, k in ((5120, 8192), (2048, 5120)):
        assert _use_high_sm_mxfp8_bk64_prefill(expected_m, n, k, sm_count)
        plan = _select_default_dense_gemm_plan(
            expected_m, n, k, sm_count, is_mxfp8=True, expected_m=expected_m
        )
        tile_k = _select_mxfp8_tile_k(expected_m, n, k, expected_m, sm_count)
        assert plan.mma_tiler_mn == (128, 128)
        assert tile_k == 64
        _validate_mxfp8_bk64_plan(tile_k, plan.mma_tiler_mn, plan.swap_ab)
        query = DenseGemmQuery(
            recipe="mxfp8",
            entry_point="gemm.blockscaled.mm",
            weight_storage="native",
            output_dtype="bfloat16",
            batch=1,
            max_rows=expected_m,
            in_features=k,
            out_features=n,
            expected_m=expected_m,
            sm_count=sm_count,
            autotune_effort="off",
        )
        default = DENSE_TUNING.default_config(query, device)
        assert (default.tile_m, default.tile_n, default.tile_k) == (128, 128, 64)
        assert any(cfg == default for _, cfg in DENSE_TUNING.choices(query, device))

        # Low-SM (GB10, 48 SMs) remains unaffected by high-SM BK64 additions;
        # only its existing 1536..2048 wide-N medium-prefill rule uses BK64.
        assert not _use_high_sm_mxfp8_bk64_prefill(expected_m, n, k, GB10.sm_count)
        expected_gb10_tk = 64 if (expected_m == 2048 and n >= 4096) else 128
        assert (
            _select_mxfp8_tile_k(expected_m, n, k, expected_m, GB10.sm_count)
            == expected_gb10_tk
        )

    # (1792, 5120) retains (128, 64) / BK128 on high-SM devices.
    assert not _use_high_sm_mxfp8_bk64_prefill(expected_m, 1792, 5120, sm_count)
    plan_1792 = _select_default_dense_gemm_plan(
        expected_m, 1792, 5120, sm_count, is_mxfp8=True, expected_m=expected_m
    )
    assert plan_1792.mma_tiler_mn == (128, 64)
    assert _select_mxfp8_tile_k(expected_m, 1792, 5120, expected_m, sm_count) == 128


# ---------------------------------------------------------------------------
# 1. wo_projection persistent split-K flags & zero-memset execution
# ---------------------------------------------------------------------------


def test_wo_a16_splitk_flags_live_in_caller_scratch_and_zero_per_launch(monkeypatch):
    from b12x._lib.scratch_layout import align_up
    from b12x.gemm._shared.wo_mxfp8 import WOProjectionScratchCaps
    from b12x.gemm.wo_projection._preparation import (
        _A16WOScratchState,
        _PreparedWO,
        plan as wo_plan,
    )
    from b12x.gemm.wo_projection._tc_gemv import (
        wo_a16_tc_gemv_flags_bytes,
        wo_a16_tc_gemv_scratch_bytes,
        wo_a16_tc_gemv_splitk_bytes,
        wo_a16_tc_gemv_tmp_bytes,
    )
    from b12x.gemm.wo_projection._tuning import WoProjectionConfig

    caps = WOProjectionScratchCaps(
        device="cpu",
        max_tokens=8,
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=5120,
    )
    # Scratch holds tmp + split-K partials + 256B-aligned completion flags.
    assert wo_a16_tc_gemv_flags_bytes(2, 1024, split_k=2) == 128 * 4
    assert wo_a16_tc_gemv_flags_bytes(2, 1024, split_k=1) == 0
    assert wo_a16_tc_gemv_scratch_bytes(8, 2, 1024, split_k=2) == (
        wo_a16_tc_gemv_tmp_bytes(8, 2, 1024)
        + wo_a16_tc_gemv_splitk_bytes(8, 2, 1024, 2)
        + align_up(wo_a16_tc_gemv_flags_bytes(2, 1024, 2), 256)
    )

    declaration = wo_plan(
        caps,
        invocation=dict(
            operation="inv_rope",
            heads_per_group=8,
            nope_dim=448,
            rope_dim=64,
            positions_dtype="int64",
            cos_sin_dtype="float32",
        ),
    )
    dev = SimpleNamespace(ordinal=0, identity=RTX)
    cfg_sk2 = WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=2,
        wo_a_warps=4,
        wo_b_warps=4,
    )
    mem_sk2 = declaration._memory_requirements(cfg_sk2, dev)
    assert mem_sk2.persistent == ()
    assert mem_sk2.scratch[0].nbytes == wo_a16_tc_gemv_scratch_bytes(8, 2, 1024, 2)

    cfg_sk1 = replace(cfg_sk2, wo_a_split_k=1)
    mem_sk1 = declaration._memory_requirements(cfg_sk1, dev)
    assert mem_sk1.persistent == ()
    assert mem_sk1.scratch[0].nbytes == wo_a16_tc_gemv_scratch_bytes(8, 2, 1024, 1)

    # _A16WOScratchState slices splitk_flags from caller scratch into binding.tmp_q.
    scratch_state = _A16WOScratchState(caps, cfg_sk2)
    storage = torch.full(
        (mem_sk2.scratch[0].nbytes,), 0xFF, dtype=torch.uint8, device="cpu"
    )
    tmp, splitk_scratch, splitk_flags, _ = scratch_state._slice_scratch(
        storage, 8, None
    )
    assert splitk_scratch is not None
    assert splitk_flags is not None
    assert splitk_flags.dtype == torch.uint32
    assert splitk_flags.numel() == 128
    assert splitk_flags.data_ptr() >= splitk_scratch.data_ptr() + splitk_scratch.nbytes

    # _PreparedWO.run and run_inv_rope zero binding.tmp_q on the active stream.
    zeroed = []
    captured = {}

    def fake_zero_u32_async(tensor, stream=None):
        zeroed.append((tensor, stream))

    monkeypatch.setattr("b12x._lib.utils.device.zero_u32_async", fake_zero_u32_async)

    def fake_wo_a(*args):
        captured["wo_a"] = args

    def fake_wo_b(*args):
        captured["wo_b"] = args

    prepared = _PreparedWO(
        _scratch_state=None,
        query=declaration.query,
        ordinary_a=None,
        ordinary_b=None,
        fused_b=None,
        quantizers=None,
        a16_wo_a=fake_wo_a,
        a16_wo_b=fake_wo_b,
        a16_split_k=2,
    )
    dummy_out = torch.empty((8, 5120, 1), dtype=torch.bfloat16)
    dummy_weights = SimpleNamespace(
        wo_a=SimpleNamespace(values="wa", scale_mma="sa"),
        wo_b=SimpleNamespace(values="wb", scale_mma="sb"),
    )
    binding = SimpleNamespace(
        o="o",
        source_tgd="src",
        positions="pos",
        cos_sin_cache="cs",
        weights=dummy_weights,
        tmp=tmp,
        x_q=splitk_scratch,
        tmp_q=splitk_flags,
        output=dummy_out,
        return_3d=False,
    )
    prepared.run_inv_rope(binding, stream=1234)
    assert captured["wo_a"][7] is splitk_flags
    assert zeroed[-1] == (splitk_flags, 1234)
    prepared.run(binding, stream=5678)
    assert captured["wo_a"][7] is splitk_flags
    assert zeroed[-1] == (splitk_flags, 5678)


def test_all_tc_gemv_families_drop_process_global_flag_caches():
    from b12x.gemm.bf16_gemv import _preparation as bf16_prep, _tensor_core as bf16_tc
    from b12x.gemm.bf16_gemv._tuning import GemvConfig, GemvQuery
    from b12x.gemm.blockscaled import _mxfp8_tc_gemv, _nvfp4_tc_gemv
    from b12x.gemm.wo_projection import _tc_gemv as wo_tc

    assert not hasattr(bf16_tc, "_TC_SPLITK_BUFFERS")
    assert not hasattr(bf16_tc, "tc_splitk_buffers")
    assert not hasattr(_mxfp8_tc_gemv, "_FLAGS_CACHE")
    assert not hasattr(_mxfp8_tc_gemv, "cached_mxfp8_tc_gemv_flags")
    assert not hasattr(_nvfp4_tc_gemv, "_FLAGS_CACHE")
    assert not hasattr(_nvfp4_tc_gemv, "cached_nvfp4_tc_gemv_flags")
    assert not hasattr(wo_tc, "_WOA_FLAGS_CACHE")
    assert not hasattr(wo_tc, "cached_wo_a16_tc_gemv_flags")

    # bf16_gemv split-K declares scratch memory (not persistent memory).
    query = GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=16,
        in_features=2048,
        out_features=128,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        output_dtype="bfloat16",
        output_contiguous=True,
        output_aligned=True,
        bias_dtype=None,
    )
    decl = bf16_prep.plan(query)
    dev = SimpleNamespace(ordinal=0, identity=RTX)
    cfg = GemvConfig(backend="tc", split_k=4)
    mem = decl._memory_requirements(cfg, dev)
    assert mem.persistent == ()
    assert len(mem.scratch) == 1
    assert mem.scratch[0].name == "bf16_gemv.tc_splitk"
    assert mem.scratch[0].nbytes == bf16_tc.tc_splitk_workspace_bytes(16, 128, 4)


# ---------------------------------------------------------------------------
# 2. K % 64 == 0 (K=576 shared.down & K=160) active-K warp math & dequant
# ---------------------------------------------------------------------------


def test_mxfp8_tc_gemv_k576_uses_9_active_chunks_and_3_balanced_warps():
    from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
        MXFP8MultiRowTCGemvKernel,
        effective_mxfp8_tc_gemv_warps,
        mxfp8_tc_gemv_active_k,
    )
    from b12x.gemm.blockscaled._preparation import _workspace_bytes
    from b12x.gemm.blockscaled._tuning import (
        BlockscaledConfig,
        BlockscaledQuery,
        TUNING as BLOCKSCALED_TUNING,
        mxfp8_a16_dequant,
        mxfp8_a16_tc_gemv_splits,
    )

    assert mxfp8_tc_gemv_active_k(576, 640) == 576
    assert mxfp8_tc_gemv_active_k(160, 256) == 192
    assert mxfp8_tc_gemv_active_k(5120, 5120) == 5120

    # 9 chunks with mma_warps=4 uses 3 balanced warps instead of dropping to 2 warps on 10 padded chunks.
    assert effective_mxfp8_tc_gemv_warps(576, 1, 4) == 3
    assert effective_mxfp8_tc_gemv_warps(576, 3, 4) == 3
    assert effective_mxfp8_tc_gemv_warps(192, 1, 4) == 3

    kern = MXFP8MultiRowTCGemvKernel(
        n=5120,
        in_features=576,
        padded_k=640,
        max_m_tiles=1,
        split_k=1,
        warps=4,
    )
    assert kern.k == 640  # physical row stride preserved for K128 TMA weights
    assert kern.active_k == 576
    assert kern.chunks_per_split == 9
    assert kern.warps == 3
    assert kern.chunks_per_warp == 3

    # Default config for shared.down [5120, 576] (padded to 640) at M=8 uses tc_gemv cleanly.
    q_m8 = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=8,
        in_features=576,
        padded_in_features=640,
        out_features=5120,
        output_mode="provided",
        workspace_form="provided",
    )
    default_m8 = BLOCKSCALED_TUNING.default_config(q_m8, RTX)
    assert default_m8.mode == "a16"
    assert default_m8.a16_backend == "tc_gemv"
    assert default_m8.split_k == 1
    BLOCKSCALED_TUNING.validate_config(q_m8, default_m8, RTX)

    # Small-N K=576 exposes split_k=3 cleanly (9 chunks divisible by 3).
    q_small_n = replace(q_m8, out_features=512)
    assert 3 in mxfp8_a16_tc_gemv_splits(q_small_n)
    cfg_sk3 = replace(default_m8, split_k=3, mma_warps=4)
    BLOCKSCALED_TUNING.validate_config(q_small_n, cfg_sk3, RTX)

    # At M=128 (C=16 verify), shared.down [5120, 576] unlocks mxfp8_a16_dequant without padding waste.
    q_m128 = replace(q_m8, num_tokens=128)
    cfg_a16 = BlockscaledConfig(
        mode="a16", tile_m=16, tile_n=64, tile_k=64, split_k=1, mma_warps=4
    )
    assert mxfp8_a16_dequant(q_m128, cfg_a16) is True
    assert _workspace_bytes(q_m128, cfg_a16, RTX) == 5120 * 576 * 2


# ---------------------------------------------------------------------------
# 3. bf16_gemv router split_k selection & dense GEMM evict_first=(False,)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "out_features,expected_min_ctas",
    [(384, 96), (128, 96), (32, 32)],
)
def test_bf16_gemv_router_defaults_use_split_k_on_sm120(
    out_features, expected_min_ctas
):
    from b12x.gemm.bf16_gemv._tuning import GemvQuery, TUNING as BF16_TUNING

    q = GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=8,
        in_features=5120,
        out_features=out_features,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        output_dtype="float32",
    )
    cfg = BF16_TUNING.default_config(q, RTX)
    assert cfg.backend == "tc"
    assert cfg.split_k > 1
    n_blocks = (out_features + 15) // 16
    assert n_blocks * cfg.split_k >= expected_min_ctas
    BF16_TUNING.validate_config(q, cfg, RTX)
    choices = {c for _, c in BF16_TUNING.choices(q, RTX)}
    assert cfg in choices


def test_dense_gemm_ready_small_mxfp8_disables_evict_first():
    from b12x.gemm._tuning import DenseGemmQuery, TUNING as DENSE_TUNING, knob_values

    for effort in ("default", "audit"):
        q = DenseGemmQuery(
            recipe="mxfp8",
            entry_point="gemm.mm",
            weight_storage="native",
            output_dtype="bfloat16",
            batch=1,
            max_rows=8,
            in_features=1280,
            out_features=8192,
            output_mode="provided",
            alpha_mode="unit",
            rhs_prefetch_ready=True,
            expected_m=8,
            autotune_effort=effort,
        )
        assert knob_values(q)["evict_first"] == (False,)
        assert all(not cfg.evict_first for _, cfg in DENSE_TUNING.choices(q, RTX))


# ---------------------------------------------------------------------------
# 4. MoE compact W4A8 inline CSF default, token cutover, & expert_id < 0 gating
# ---------------------------------------------------------------------------


def test_compact_w4a8_defaults_enable_inline_csf_and_bound_micro_tokens():
    from b12x.moe.fused_moe._impl import (
        _COMPACT_W4A8_MAX_TOKENS,
        _COMPACT_W4A8_MAX_TOKENS_SM121,
    )
    from b12x.moe.fused_moe._tuning import TUNING as MOE_TUNING
    from tests.experimental.b12x.moe.test_compact_w4a8_backend_race import _query

    assert 8 <= _COMPACT_W4A8_MAX_TOKENS <= 128
    assert _COMPACT_W4A8_MAX_TOKENS_SM121 == 16

    # SM120: micro through _COMPACT_W4A8_MAX_TOKENS, dynamic M64 above the
    # threshold; inline CSF enabled by default.
    sm120_tokens = (
        1,
        4,
        7,
        8,
        14,
        16,
        _COMPACT_W4A8_MAX_TOKENS,
        _COMPACT_W4A8_MAX_TOKENS + 1,
        64,
        128,
    )
    for tokens in sm120_tokens:
        cfg = MOE_TUNING.default_config(_query(tokens), RTX)
        if tokens <= _COMPACT_W4A8_MAX_TOKENS:
            assert cfg.backend == "micro"
        else:
            assert cfg.backend == "dynamic"
            assert cfg.dynamic_tile_m == 64
            assert cfg.dynamic_route_mode == "grouped"
        assert cfg.csf_inline_scales is True

    # High-density prefill amortizes expansion (routed_rows > dynamic_tile_m * 384).
    cfg_prefill = MOE_TUNING.default_config(_query(8192), RTX)
    assert cfg_prefill.backend == "dynamic"
    assert cfg_prefill.csf_inline_scales is False

    # SM121 (GB10 Spark): coalesced micro through _COMPACT_W4A8_MAX_TOKENS_SM121,
    # dynamic M16 above the threshold; inline CSF enabled by default.
    for tokens in (4, 7, 8, 16, 17):
        cfg = MOE_TUNING.default_config(_query(tokens), GB10)
        expected = "micro" if tokens <= _COMPACT_W4A8_MAX_TOKENS_SM121 else "dynamic"
        assert cfg.backend == expected
        assert cfg.csf_inline_scales is True
        if expected == "micro":
            assert cfg.max_active_clusters == (
                12 if tokens < 12 else (16 if tokens <= 48 else 24)
            )
            assert cfg.micro_fc1_tile_n == (64 if tokens >= 4 else 128)
    assert 12 in {
        cfg.max_active_clusters
        for _, cfg in MOE_TUNING.eligible_plan(_query(16), GB10).candidates
        if cfg.backend == "micro"
    }


def test_w4a8_compact_kernels_gate_negative_expert_ids_cleanly():
    from b12x.moe._shared.kernels.w4a8_compact_activation import (
        W4A8CompactMicroActivationKernel,
    )
    from b12x.moe._shared.kernels.w4a8_compact_projection import (
        W4A8CompactMicroProjectionActivationKernel,
        W4A8CompactMicroProjectionKernel,
    )
    from b12x.moe._shared.kernels.w4a8_phase2 import W4A8MaterializedPhase2Kernel

    # Projection and activation kernels skip _run_task / activate_tile when expert < 0.
    proj_src = inspect.getsource(W4A8CompactMicroProjectionKernel.kernel)
    fused_src = inspect.getsource(
        W4A8CompactMicroProjectionActivationKernel.fused_kernel
    )
    act_src = inspect.getsource(W4A8CompactMicroActivationKernel.kernel)
    assert "expert >= Int32(0) and expert < Int32(alpha.shape[0])" in proj_src
    assert "expert >= Int32(0) and expert < Int32(alpha.shape[0])" in fused_src
    assert "expert >= Int64(0) and expert < Int64(self.num_experts)" in act_src

    # Phase 2 direct-routes kernel instantiates cleanly and has CTA-uniform skip for invalid pairs.
    phase2 = W4A8MaterializedPhase2Kernel(
        source_tile_m=1,
        deterministic_output=True,
        direct_routes=True,
        fused_topk=6,
        n64_repacked=True,
        n64_tail=True,
    )
    assert phase2.direct_routes and phase2.fused_topk == 6 and phase2.fused_groups == 2
    phase2_src = inspect.getsource(W4A8MaterializedPhase2Kernel.kernel)
    assert "if valid0 or valid1:" in phase2_src


def test_wo_quant_chunks_64():
    from b12x.gemm._shared.wo_mxfp8 import _wo_quant_chunks_per_program

    assert _wo_quant_chunks_per_program(4096, maximum=64) == 64
    assert _wo_quant_chunks_per_program(5120, maximum=64) == 32
    assert _wo_quant_chunks_per_program(512, maximum=64) == 16
    with pytest.raises(ValueError, match="chunk limit"):
        _wo_quant_chunks_per_program(5120, maximum=128)


def test_sm121_mxfp8_mma_warps_8_and_compact_search_candidates():
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery, TUNING

    qkv_a_m6 = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=6,
        in_features=5120,
        padded_in_features=5120,
        out_features=2112,
        activation_mode="auto",
    )
    default_m6 = TUNING.default_config(qkv_a_m6, GB10)
    assert default_m6.a16_backend == "tc_gemv"
    assert default_m6.mma_warps == 8

    cands_m6 = [cfg for _, cfg in TUNING.eligible_plan(qkv_a_m6, GB10).candidates]
    assert any(
        cfg.mode == "a16"
        and cfg.a16_backend == "auto"
        and cfg.tile_m == 16
        and cfg.tile_n == 64
        for cfg in cands_m6
    )

    engram_m16 = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=16,
        in_features=1536,
        padded_in_features=1536,
        out_features=25600,
        activation_mode="auto",
    )
    cands_engram = [cfg for _, cfg in TUNING.eligible_plan(engram_m16, GB10).candidates]
    assert any(
        cfg.mode == "quantized"
        and cfg.dense_config is not None
        and cfg.dense_config["tile_m"] == 64
        and cfg.dense_config["tile_n"] == 64
        for cfg in cands_engram
    )


def test_mxfp8_tc_gemv_evict_ptx_and_dense_split_k_underoccupied_m():
    import inspect

    from b12x.gemm._tuning import (
        DenseGemmConfig,
        DenseGemmQuery,
        TUNING as DENSE_TUNING,
    )
    from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
        _ld_global_nc_evict_v8_u32,
        _ld_global_nc_v4_u32_ro,
    )

    assert "ld.global.nc.L2::evict_first.v8.b32" in inspect.getsource(
        _ld_global_nc_evict_v8_u32
    )
    assert "ld.global.nc.v4.u32" in inspect.getsource(_ld_global_nc_v4_u32_ro)

    # Underoccupied 17 <= M <= tile_m (33 CTAs < 48 SMs) allows split_k_slices in (2, 4).
    underoccupied = DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=24,
        in_features=5120,
        out_features=2112,
        output_mode="provided",
        alpha_mode="unit",
        workspace_form="provided",
        workspace_nbytes=4 * 24 * 2112 * 4,
    )
    choices = [cfg for _, cfg in DENSE_TUNING.choices(underoccupied, GB10)]
    m64_n64_splits = {
        cfg.split_k_slices
        for cfg in choices
        if cfg.tile_m == 64 and cfg.tile_n == 64 and not cfg.swap_ab
    }
    assert m64_n64_splits == {1, 2, 4}

    # M > tile_m still rejects split_k_slices > 1.
    too_tall = DenseGemmConfig(
        backend="cutedsl",
        tile_m=16,
        tile_n=64,
        tile_k=128,
        load_path="tma",
        swap_ab=False,
        split_k_slices=2,
        large_m_unroll=False,
        target_occupancy=None,
    )
    with pytest.raises(ValueError, match="split-K"):
        DENSE_TUNING.validate_config(underoccupied, too_tall, GB10)

    # Saturated non-split CTA count (>= sm_count) rejects split_k_slices > 1 for M > 16.
    saturated = DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=24,
        in_features=5120,
        out_features=25600,
        output_mode="provided",
        alpha_mode="unit",
        workspace_form="provided",
        workspace_nbytes=4 * 24 * 25600 * 4,
    )
    sat_split = DenseGemmConfig(
        backend="cutedsl",
        tile_m=64,
        tile_n=64,
        tile_k=128,
        load_path="tma",
        swap_ab=False,
        split_k_slices=2,
        large_m_unroll=False,
        target_occupancy=None,
    )
    with pytest.raises(ValueError, match="split-K"):
        DENSE_TUNING.validate_config(saturated, sat_split, GB10)


def test_dense_gemm_decode_enables_evict_first_on_sm121_and_blockscaled_search():
    from b12x.gemm._tuning import (
        DenseGemmQuery,
        TUNING as DENSE_TUNING,
        knob_values,
    )
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery, TUNING as BS_TUNING

    decode_q = DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=24,
        in_features=5120,
        out_features=1920,
        output_mode="provided",
        alpha_mode="unit",
        rhs_prefetch_ready=False,
    )
    assert knob_values(decode_q)["evict_first"] == (False, True)
    assert DENSE_TUNING.default_config(decode_q, GB10).evict_first is True
    assert DENSE_TUNING.default_config(decode_q, RTX).evict_first is False

    bs_q = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=24,
        in_features=5120,
        padded_in_features=5120,
        out_features=25600,
        activation_mode="quantized",
    )
    quant_evict = [
        cfg
        for _, cfg in BS_TUNING.choices(bs_q, GB10)
        if cfg.mode == "quantized"
        and cfg.dense_config is not None
        and cfg.dense_config["evict_first"]
    ]
    assert quant_evict

    # Multi-M-tile GEMMs (max_rows > tile_m) reuse B/SFB across M-blocks and
    # must reject evict_first=True to avoid evicting shared weights from L2.
    multi_tile_q = DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=96,
        in_features=5120,
        out_features=1920,
        output_mode="provided",
        alpha_mode="unit",
        rhs_prefetch_ready=False,
    )
    from b12x.gemm._tuning import DenseGemmConfig

    bad_evict = DenseGemmConfig(
        backend="cutedsl",
        tile_m=64,
        tile_n=64,
        tile_k=128,
        load_path="tma",
        swap_ab=False,
        split_k_slices=1,
        large_m_unroll=False,
        target_occupancy=None,
        evict_first=True,
    )
    with pytest.raises(ValueError, match="max_rows <= tile_m"):
        DENSE_TUNING.validate_config(multi_tile_q, bad_evict, GB10)

    prefill_q = DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=256,
        in_features=5120,
        out_features=1920,
        output_mode="provided",
        alpha_mode="unit",
        rhs_prefetch_ready=False,
    )
    assert knob_values(prefill_q)["evict_first"] == (False,)
    assert DENSE_TUNING.default_config(prefill_q, GB10).evict_first is False


def test_w4a8_coalesced_fc1_min_blocks_and_split_lagged_max_tokens():
    from b12x.moe._shared.kernels.w4a8_compact_activation import (
        W4A8CompactMicroActivationKernel,
    )
    from b12x.moe._shared.kernels.w4a8_compact_projection import (
        W4A8CompactCoalescedFC1Kernel,
    )
    from b12x.norm.mhc._split_lagged import (
        SPLIT_LAGGED_MAX_TOKENS,
        split_lagged_partials_shape,
    )

    act = W4A8CompactMicroActivationKernel(960, 64, swiglu_limit=None, fast_math=True)
    assert (
        W4A8CompactCoalescedFC1Kernel(
            5120, 960, 8, 64, act, tile_n=64, pipeline_stages=2
        ).min_blocks_per_mp
        == 4
    )
    assert (
        W4A8CompactCoalescedFC1Kernel(
            5120, 960, 8, 64, act, tile_n=128, max_copy_groups=1, pipeline_stages=1
        ).min_blocks_per_mp
        == 4
    )
    # Native max_pairs=64 upgrades to 4-stage SMEM ring (min_blocks_per_mp=1),
    # while csf_inline / wider max_pairs keeps 2 stages (min_blocks_per_mp=2).
    fc1_4stage = W4A8CompactCoalescedFC1Kernel(
        5120, 960, 8, 64, act, tile_n=128, max_copy_groups=2, pipeline_stages=2
    )
    assert fc1_4stage.stages == 4 and fc1_4stage.min_blocks_per_mp == 1
    fc1_2stage = W4A8CompactCoalescedFC1Kernel(
        5120,
        960,
        8,
        128,
        act,
        tile_n=128,
        max_copy_groups=2,
        pipeline_stages=2,
    )
    assert fc1_2stage.stages == 2 and fc1_2stage.min_blocks_per_mp == 2
    assert SPLIT_LAGGED_MAX_TOKENS == 256
    assert split_lagged_partials_shape(256, 5120) == (256, 160, 32)
