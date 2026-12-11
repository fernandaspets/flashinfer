# Copyright (c) 2026 FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for high-SM MXFP8 dense GEMM DP4 tile-policy refinements."""

from __future__ import annotations

import pytest

from b12x._lib.dense_gemm.policy import (
    _select_default_dense_gemm_plan,
    _select_mxfp8_tile_k,
    _use_high_sm_mxfp8_bk64_prefill,
)


def _plan(m: int, n: int, k: int, sm_count: int = 170, *, block_fp8: bool = False):
    expected_m = m
    plan = _select_default_dense_gemm_plan(
        m,
        n,
        k,
        sm_count,
        is_mxfp8=True,
        block_fp8=block_fp8,
        expected_m=expected_m,
    )
    tk = 128 if block_fp8 else _select_mxfp8_tile_k(m, n, k, expected_m, sm_count)
    return plan.mma_tiler_mn, tk


@pytest.mark.parametrize("sm_count", [170, 188])
@pytest.mark.parametrize("n", [32768, 36864])
def test_dp4_wide_short_k_qb_policy(sm_count: int, n: int) -> None:
    assert _plan(47, n, 1280, sm_count) == ((64, 128), 128)
    assert _plan(64, n, 1280, sm_count) == ((64, 128), 128)
    assert _plan(128, n, 1280, sm_count) == ((128, 128), 64)
    assert _plan(153, n, 1280, sm_count) == ((64, 128), 128)
    assert _plan(182, n, 1280, sm_count) == ((64, 128), 128)
    assert _plan(192, n, 1280, sm_count) == ((64, 128), 128)
    assert _plan(193, n, 1280, sm_count) == ((128, 128), 64)
    assert _plan(256, n, 1280, sm_count) == ((128, 128), 64)
    expected_mid = ((64, 128), 128) if n >= 36864 else ((128, 128), 64)
    assert _plan(257, n, 1280, sm_count) == expected_mid
    assert _plan(305, n, 1280, sm_count) == expected_mid
    assert _plan(320, n, 1280, sm_count) == expected_mid
    assert _plan(321, n, 1280, sm_count) == ((128, 128), 64)
    assert _plan(363, n, 1280, sm_count) == ((128, 128), 64)
    assert _plan(384, n, 1280, sm_count) == ((128, 128), 64)


@pytest.mark.parametrize("sm_count", [170, 188])
def test_dp4_wo_b_full_shared_gu_and_shared_down_policy(sm_count: int) -> None:
    # wo_b_full (5120 x 8192): BK64 starts at M=257.
    assert _plan(256, 5120, 8192, sm_count)[1] == 128
    for m in (257, 305, 363, 384, 512):
        assert _plan(m, 5120, 8192, sm_count) == ((128, 128), 64)

    # shared_gu (4608 x 5120): BK64 for M=257..384 (3x36=108 CTAs).
    assert _plan(256, 4608, 5120, sm_count)[1] == 128
    for m in (257, 305, 363, 384):
        assert _plan(m, 4608, 5120, sm_count) == ((128, 128), 64)
    assert _plan(512, 4608, 5120, sm_count)[1] == 128

    # shared_down (5120 x 2304): BK64 at M=1024 and M>=2048.
    assert _plan(1024, 5120, 2304, sm_count) == ((128, 128), 64)
    assert _plan(2048, 5120, 2304, sm_count) == ((128, 128), 64)
    assert _plan(4096, 5120, 2304, sm_count) == ((128, 128), 64)


def test_dp4_policy_does_not_alter_low_sm_or_expected_m_none() -> None:
    assert _select_mxfp8_tile_k(305, 5120, 8192, 305, 48) == 128
    assert _select_mxfp8_tile_k(305, 4608, 5120, 305, 48) == 128
    assert _use_high_sm_mxfp8_bk64_prefill(2048, 5120, 2304, 48) is False
    assert _select_mxfp8_tile_k(305, 5120, 8192, None, 170) == 128
    assert _plan(47, 32768, 1280, 170, block_fp8=True)[0] != (64, 128)
