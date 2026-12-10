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
