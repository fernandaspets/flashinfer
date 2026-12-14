# Copyright (c) 2026 FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for high-SM multi-M MXFP8 split-K tuning admission."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.gemm._preparation import _configured_lowering
from b12x.gemm._tuning import (
    DenseGemmConfig,
    DenseGemmQuery,
    TUNING,
    validate_config,
)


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
        workspace_form="provided" if workspace_nbytes is not None else "owned",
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
    cfg = _cfg(split_k=split_k)
    validate_config(q, cfg, dev)
    lowering = _configured_lowering(q, cfg, dev)
    assert lowering.split_k_all_m is (m > cfg.tile_m)


def test_high_sm_multi_m_mxfp8_split_k_polarity_and_m128_continuity() -> None:
    dev_170 = SimpleNamespace(sm_count=170)
    dev_128 = SimpleNamespace(sm_count=128)

    # tile_m=64: m<=64 keeps split_k_all_m=False; m>64 flips split_k_all_m=True.
    q64 = _query(m=64, n=1792, k=5120, sm_count=170)
    assert (
        _configured_lowering(q64, _cfg(tile_m=64, split_k=4), dev_170).split_k_all_m
        is False
    )
    q182 = _query(m=182, n=1792, k=5120, sm_count=170)
    assert (
        _configured_lowering(q182, _cfg(tile_m=64, split_k=4), dev_170).split_k_all_m
        is True
    )

    # tile_m=128: BF16 atomic split-K is valid; m=128 keeps split_k_all_m=False, m=182 flips True.
    q128_at = _query(m=128, n=1792, k=5120, sm_count=170, allow_atomic=True)
    validate_config(q128_at, _cfg(tile_m=128, split_k=5), dev_170)
    assert (
        _configured_lowering(
            q128_at, _cfg(tile_m=128, split_k=5), dev_170
        ).split_k_all_m
        is False
    )
    q182_at = _query(m=182, n=1792, k=5120, sm_count=170, allow_atomic=True)
    validate_config(q182_at, _cfg(tile_m=128, split_k=4), dev_170)
    assert (
        _configured_lowering(
            q182_at, _cfg(tile_m=128, split_k=4), dev_170
        ).split_k_all_m
        is True
    )

    # M=128 with tile_m=64, split_k=5 is admitted continuously (matching M=127).
    q128 = _query(m=128, n=1792, k=5120, sm_count=170)
    validate_config(q128, _cfg(tile_m=64, split_k=5), dev_170)
    assert (
        _configured_lowering(q128, _cfg(tile_m=64, split_k=5), dev_170).split_k_all_m
        is True
    )

    # Exact sm_count=128 boundary admits multi-M split-K when non_split_ctas * sk <= 128.
    q_bdy = _query(m=92, n=1792, k=5120, sm_count=128)
    validate_config(q_bdy, _cfg(tile_m=64, split_k=4), dev_128)
    assert (
        _configured_lowering(q_bdy, _cfg(tile_m=64, split_k=4), dev_128).split_k_all_m
        is True
    )


def test_high_sm_multi_m_mxfp8_split_k_sm120_gpu_refcheck() -> None:
    """SM120 GPU numerical refcheck for non-divisible-M split_k_all_m=True (atomic BF16 and FP32 partial)."""
    from b12x import gemm
    from b12x.gemm._shared.wo_mxfp8 import (
        dequantize_mxfp8_rows_torch,
        quantize_mxfp8_rows_torch,
    )
    from b12x.preparation import PreparationSession, PreparedCall
    from ..conftest import require_b12x

    device = require_b12x()
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    if sm_count < 128:
        pytest.skip("requires SM120 GPU with >= 128 SMs")

    gen = torch.Generator(device=device).manual_seed(49801)
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        for m, n, k, tile_m, split_k, atomic_modes in (
            (78, 1792, 5120, 64, 4, (False, True)),
            (182, 1792, 5120, 64, 4, (False, True)),
            (182, 1792, 5120, 128, 4, (True,)),
        ):
            a_bf16 = (
                torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=gen)
                * 0.25
            )
            b_bf16 = (
                torch.randn((n, k), dtype=torch.bfloat16, device=device, generator=gen)
                * 0.25
            )
            a_q = quantize_mxfp8_rows_torch(a_bf16)
            b_q = quantize_mxfp8_rows_torch(b_bf16)
            a_deq = dequantize_mxfp8_rows_torch(a_q.values, a_q.scale_rows).float()
            b_deq = dequantize_mxfp8_rows_torch(b_q.values, b_q.scale_rows).float()
            oracle = (a_deq @ b_deq.T).to(torch.bfloat16)

            for allow_atomic in atomic_modes:
                ws_nbytes = 0 if allow_atomic else split_k * m * n * 4
                q = gemm.DenseGemmQuery(
                    entry_point="gemm.mm",
                    recipe="mxfp8",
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
                    workspace_form="owned" if allow_atomic else "provided",
                    workspace_nbytes=None if allow_atomic else ws_nbytes,
                )
                cfg = _cfg(tile_m=tile_m, tile_n=128, tile_k=128, split_k=split_k)
                plan = gemm.plan(q, override=cfg)
                out = torch.empty((m, n, 1), dtype=torch.bfloat16, device=device)
                ws = (
                    None
                    if allow_atomic
                    else torch.empty(ws_nbytes // 4, dtype=torch.float32, device=device)
                )

                def _prep(state, a_q=a_q, b_q=b_q, out=out, ws=ws, m=m, n=n, k=k):
                    return PreparedCall(
                        run=lambda: state.run(
                            a_q.values.view(m, k, 1),
                            a_q.scale_mma,
                            b_q.values.view(n, k, 1),
                            b_q.scale_mma,
                            None,
                            out,
                            ws,
                            torch.bfloat16,
                            None,
                        ),
                        owners=(a_q, b_q, out) if ws is None else (a_q, b_q, out, ws),
                    )

                session.prepare(
                    (
                        plan.request(
                            name=f"m{m}-tm{tile_m}-sk{split_k}-at{int(allow_atomic)}",
                            prepare_call=_prep,
                        ),
                    )
                )
                gemm.mm(
                    (a_q.values.view(m, k, 1), a_q.scale_mma),
                    (b_q.values.view(n, k, 1), b_q.scale_mma),
                    out=out,
                    workspace=ws,
                    plan=plan,
                )
                torch.cuda.synchronize(device)
                got = out[:, :, 0]
                assert torch.isfinite(got).all()
                cos = torch.nn.functional.cosine_similarity(
                    got.float().reshape(-1), oracle.float().reshape(-1), dim=0
                ).item()
                assert cos > 0.9999, (
                    f"m={m} n={n} k={k} tm={tile_m} sk={split_k} atomic={allow_atomic} cos={cos:.6f}"
                )
                max_err = (got.float() - oracle.float()).abs().max().item()
                assert max_err <= 0.25, (
                    f"m={m} n={n} k={k} tm={tile_m} sk={split_k} atomic={allow_atomic} max_err={max_err:.4f}"
                )


def test_high_sm_multi_m_mxfp8_split_k_guards() -> None:
    dev_hi = SimpleNamespace(sm_count=170)
    dev_lo = SimpleNamespace(sm_count=48)
    assert TUNING.candidate_contract_version == 51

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
