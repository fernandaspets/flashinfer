# Copyright (c) 2026 FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for high-SM multi-M MXFP8 split-K tuning admission."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from b12x.gemm._tuning import DenseGemmConfig, DenseGemmQuery, TUNING, validate_config


def _query(
    *,
    m: int,
    n: int,
    k: int,
    sm_count: int = 170,
    recipe: str = "mxfp8",
    allow_atomic: bool = False,
    workspace_nbytes: int | None = None,
) -> DenseGemmQuery:
    return DenseGemmQuery(
        entry_point="gemm.mm",
        recipe=recipe,
        batch=1,
        max_rows=m,
        in_features=k,
        out_features=n,
        output_dtype="bfloat16",
        output_mode="provided",
        alpha_mode="unit",
        weight_storage="native",
        expected_m=m,
        sm_count=sm_count,
        allow_bf16_atomic_reduction=allow_atomic,
        workspace_nbytes=workspace_nbytes,
    )


def _cfg(*, tile_m: int = 64, tile_n: int = 128, tile_k: int = 128, split_k: int = 4):
    return DenseGemmConfig(
        backend="cutedsl",
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        load_path="tma",
        swap_ab=False,
        split_k_slices=split_k,
        large_m_unroll=False,
        target_occupancy=None,
    )


@pytest.mark.parametrize("allow_atomic", [False, True])
@pytest.mark.parametrize(
    "m,n,k,sm_count,split_k",
    [
        (78, 1792, 5120, 170, 4),
        (92, 1792, 5120, 170, 4),
        (128, 1792, 5120, 170, 4),
        (153, 1792, 5120, 170, 4),
        (182, 1792, 5120, 170, 4),
        (182, 1856, 5120, 188, 4),
        (256, 1792, 5120, 170, 2),
        (92, 4608, 5120, 170, 2),
        (128, 5120, 8192, 170, 2),
    ],
)
def test_high_sm_multi_m_mxfp8_split_k_admitted(
    allow_atomic: bool, m: int, n: int, k: int, sm_count: int, split_k: int
) -> None:
    q = _query(m=m, n=n, k=k, sm_count=sm_count, allow_atomic=allow_atomic)
    dev = SimpleNamespace(sm_count=sm_count)
    validate_config(q, _cfg(split_k=split_k), dev)


def test_high_sm_multi_m_mxfp8_split_k_guards() -> None:
    dev_hi = SimpleNamespace(sm_count=170)
    dev_lo = SimpleNamespace(sm_count=48)
    assert TUNING.candidate_contract_version == 50

    # Oversubscribing the single SM wave is rejected above tile_m.
    with pytest.raises(ValueError, match="split-K"):
        validate_config(
            _query(m=182, n=4608, k=5120, sm_count=170), _cfg(split_k=2), dev_hi
        )

    # Rows past 256 remain rejected.
    with pytest.raises(ValueError, match="split-K"):
        validate_config(
            _query(m=257, n=1792, k=5120, sm_count=170), _cfg(split_k=2), dev_hi
        )

    # Low-SM cards (<128 SMs) do not expand multi-M split-K above tile_m.
    with pytest.raises(ValueError, match="split-K"):
        validate_config(
            _query(m=92, n=512, k=5120, sm_count=48), _cfg(split_k=2), dev_lo
        )

    # Short K (< 4 K-tiles per split slice) is rejected above tile_m.
    with pytest.raises(ValueError, match="split-K"):
        validate_config(
            _query(m=92, n=1792, k=1536, sm_count=170), _cfg(split_k=4), dev_hi
        )

    # Insufficient explicit caller workspace is still rejected for FP32 reduction.
    with pytest.raises(ValueError, match="workspace"):
        validate_config(
            _query(
                m=92,
                n=1792,
                k=5120,
                sm_count=170,
                allow_atomic=False,
                workspace_nbytes=1024,
            ),
            _cfg(split_k=4),
            dev_hi,
        )

    # block_fp8 stays capped at M<=8.
    with pytest.raises(ValueError, match="split-K"):
        validate_config(
            _query(
                m=92,
                n=1792,
                k=5120,
                sm_count=170,
                recipe="block_fp8",
                allow_atomic=True,
            ),
            _cfg(split_k=2),
            dev_hi,
        )
