# Copyright (c) 2026 FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Contract tests for MXFP8 128x256x64 full-wave DP4 gating."""

from __future__ import annotations

import pytest

from b12x.gemm._tuning import (
    TUNING as DENSE_TUNING,
    DenseGemmConfig,
    DenseGemmQuery,
    _mxfp8_128x256_row_eligible,
    validate_config,
)
from types import SimpleNamespace


def _sm120_device(sm_count: int = 188):
    return SimpleNamespace(
        compute_capability=(12, 0),
        sm_count=sm_count,
        shared_memory_per_sm=101_376,
    )


@pytest.mark.parametrize(
    "max_rows,out_features,sm_count,expected",
    [
        (512, 1792, 188, True),
        (2048, 4608, 188, True),
        # DP4 64-head q_b at C512 verify M=363: ceil(363/128)*ceil(36864/256) = 3*144 = 432 >= 188.
        (363, 36864, 188, True),
        (363, 32768, 188, True),
        (256, 36864, 188, True),
        # Underfilled verify shapes remain excluded below M=512.
        (363, 5120, 188, False),
        (363, 4608, 188, False),
        (192, 36864, 188, False),
        # Low-SM threshold still requires >= 128 tiles when device is omitted.
        (256, 16384, None, True),
        (256, 8192, None, False),
    ],
)
def test_mxfp8_128x256_full_wave_row_eligibility(
    max_rows: int, out_features: int, sm_count: int | None, expected: bool
) -> None:
    assert _mxfp8_128x256_row_eligible(max_rows, out_features, sm_count) is expected


def test_gemm_tuning_admits_128x256_on_dp4_qb_m363_and_rejects_narrow_n() -> None:
    dev = _sm120_device(188)
    qb_query = DenseGemmQuery(
        recipe="mxfp8",
        max_rows=363,
        out_features=36864,
        in_features=1280,
        batch=1,
        weight_storage="native",
        output_dtype="bfloat16",
        entry_point="gemm.mm",
    )
    cfg = DenseGemmConfig(
        backend="cutedsl",
        tile_m=128,
        tile_n=256,
        tile_k=64,
        load_path="tma",
        swap_ab=False,
        split_k_slices=1,
        large_m_unroll=True,
        target_occupancy=None,
        prefill_variant="v15_241_dp",
    )
    validate_config(qb_query, cfg, dev)
    plan = DENSE_TUNING.eligible_plan(qb_query, dev)
    assert any(
        c.tile_m == 128
        and c.tile_n == 256
        and c.tile_k == 64
        and c.prefill_variant == "v15_241_dp"
        for _, c in plan.candidates
    )

    narrow_query = DenseGemmQuery(
        recipe="mxfp8",
        max_rows=363,
        out_features=5120,
        in_features=8192,
        batch=1,
        weight_storage="native",
        output_dtype="bfloat16",
        entry_point="gemm.mm",
    )
    with pytest.raises(ValueError, match="128x256x64|outside its recipe/caller domain"):
        validate_config(narrow_query, cfg, dev)


def test_blockscaled_tuning_admits_128x256_on_dp4_qb_m363() -> None:
    from b12x.gemm.blockscaled._tuning import (
        TUNING as BLOCKSCALED_TUNING,
        BlockscaledQuery,
    )

    dev = _sm120_device(188)
    qb_query = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=363,
        in_features=1280,
        padded_in_features=1280,
        out_features=36864,
        activation_mode="quantized",
        source_contiguous=True,
        source_aligned=True,
        output_mode="provided",
        workspace_form="provided",
        workspace_nbytes=128 * 1024 * 1024,
    )
    qb_plan = BLOCKSCALED_TUNING.eligible_plan(qb_query, dev)
    assert any(
        c.mode == "quantized"
        and c.dense_config is not None
        and c.dense_config["tile_m"] == 128
        and c.dense_config["tile_n"] == 256
        and c.prefill_variant == "v15_241_dp"
        for _, c in qb_plan.candidates
    )

    narrow_query = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=363,
        in_features=8192,
        padded_in_features=8192,
        out_features=5120,
        activation_mode="quantized",
        source_contiguous=True,
        source_aligned=True,
        output_mode="provided",
        workspace_form="provided",
        workspace_nbytes=128 * 1024 * 1024,
    )
    narrow_plan = BLOCKSCALED_TUNING.eligible_plan(narrow_query, dev)
    assert all(c.prefill_variant is None for _, c in narrow_plan.candidates)


@pytest.mark.parametrize("shape", [(4096, 4096, 4096), (4096, 3792, 4608)])
def test_low_sm_mxfp8_default_config_clears_preserve_raster(shape):
    """Low-SM MXFP8 BK64 sets large_m_unroll=False, so default_config must not emit preserve_raster=True."""
    m, n, k = shape
    dev = _sm120_device(48)
    query = DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        max_rows=m,
        in_features=k,
        out_features=n,
        batch=1,
        weight_storage="native",
        output_dtype="bfloat16",
        expected_m=m,
        sm_count=48,
    )
    cfg = DENSE_TUNING.configure(query, device=dev)
    assert cfg.default.large_m_unroll is False
    assert cfg.default.preserve_raster is False


def test_split_k_elements_tracks_streamk_auto_enable():
    """Stream-K scratch reservation must match resolve_prefill_128x256_flags for auto vs explicit SK."""
    from b12x._lib.dense_gemm._prefill_128x256 import (
        streamk_required_bytes,
        streamk_should_auto_enable,
    )
    from b12x.gemm._preparation import _configured_lowering, _split_k_elements

    dev = _sm120_device(188)
    # Pick a high-wave shape where Stream-K is feasible (>0 bytes) but auto-SK stays disabled.
    q_dp = DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        max_rows=4096,
        in_features=1280,
        out_features=36864,
        batch=1,
        weight_storage="native",
        output_dtype="bfloat16",
        expected_m=4096,
        sm_count=188,
    )
    assert streamk_required_bytes(4096, 36864, 1, 1280, 188) > 0
    assert not streamk_should_auto_enable(4096, 36864, 1, 1280, 188)
    cfg_auto = DenseGemmConfig(
        backend="cutedsl",
        tile_m=128,
        tile_n=256,
        tile_k=64,
        load_path="tma",
        swap_ab=False,
        split_k_slices=1,
        large_m_unroll=True,
        target_occupancy=None,
        preserve_raster=False,
        prefill_variant=None,
    )
    p_auto = _configured_lowering(q_dp, cfg_auto, dev)
    assert _split_k_elements(p_auto, allow_streamk_scratch=True) == 0

    cfg_sk = DenseGemmConfig(**(cfg_auto.__dict__ | {"prefill_variant": "v15_241_sk"}))
    p_sk = _configured_lowering(q_dp, cfg_sk, dev)
    assert _split_k_elements(p_sk, allow_streamk_scratch=True) > 0
