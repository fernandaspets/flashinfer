# Copyright (c) 2026 FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Contracts for single-pass source_tile_m=64 W4A8 phase 2 and conditional L2 policy."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import pytest
from cutlass.cutlass_dsl import Int32

from b12x._lib.quant.csf_inline import CsfInlineReader
from b12x.moe._shared.kernels.w4a8_phase1 import (
    W4A8MaterializedPhase1Kernel,
    _create_l2_policy_for_tile_count,
)
from b12x.moe._shared.kernels.w4a8_phase2 import W4A8MaterializedPhase2Kernel

SM120_MAX_SMEM_BYTES = 101_376


@pytest.mark.parametrize("n64_tail", [False, True])
def test_phase2_fast_k64_m64_uses_single_pass_tile_and_fits_sm120_smem(
    n64_tail: bool,
) -> None:
    kernel = W4A8MaterializedPhase2Kernel(
        source_tile_m=64,
        deterministic_output=True,
        n64_repacked=True,
        n64_tail=n64_tail,
    )
    assert kernel.fast_k64_src is True
    assert kernel.tile_m == 64
    assert kernel.source_halves == 1
    assert kernel.launch_cta_budget == 2
    assert kernel.shared_words * 4 * kernel.launch_cta_budget <= SM120_MAX_SMEM_BYTES

    # Inline CSF scale bounds must stay resident within the SM120 shared-memory cap.
    kernel.csf_inline = True
    kernel.csf_reader = CsfInlineReader(
        (5120, 2304 // 32, 1, 9, 5120, 2304 // 32, 96, 8, 1, 3, 1)
    )
    assert kernel._region_words * 4 * kernel.launch_cta_budget <= SM120_MAX_SMEM_BYTES


@pytest.mark.parametrize("source_tile_m", [16, 64, 128])
@pytest.mark.parametrize("n64_repacked", [False, True])
def test_phase2_materialized_smem_budget(
    source_tile_m: int, n64_repacked: bool
) -> None:
    kernel = W4A8MaterializedPhase2Kernel(
        source_tile_m=source_tile_m,
        n64_repacked=n64_repacked,
    )
    assert kernel.shared_words * 4 * kernel.launch_cta_budget <= SM120_MAX_SMEM_BYTES


def test_create_l2_policy_for_tile_count_emits_both_policies(tmp_path) -> None:
    @cute.kernel
    def _probe_kernel(out_ptr: cute.Pointer, multi: Int32):
        out = cute.make_tensor(out_ptr, cute.make_layout((1,)))
        out[0] = _create_l2_policy_for_tile_count(multi)

    @cute.jit
    def probe(out_ptr: cute.Pointer, multi: Int32):
        _probe_kernel(out_ptr, multi).launch(grid=(1, 1, 1), block=(1, 1, 1))

    out_ptr = cute.runtime.make_ptr(
        cutlass.Uint64, 0, cute.AddressSpace.gmem, assumed_align=8
    )
    cute.compile(
        probe,
        out_ptr,
        Int32(0),
        options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir={tmp_path}",
    )
    ptx_files = list(tmp_path.glob("*.ptx"))
    assert ptx_files, "expected --keep-ptx output"
    ptx = "\n".join(p.read_text(encoding="utf-8") for p in ptx_files)
    assert "createpolicy.fractional.L2::evict_first.b64" in ptx
    assert "createpolicy.fractional.L2::evict_normal.b64" in ptx
    assert "selp.b64" in ptx


def test_phase1_fast_m64_uses_expected_tile_and_budget() -> None:
    kernel = W4A8MaterializedPhase1Kernel(
        fast_math=True,
        cta_budget=2,
        source_tile_m=64,
        n64_repacked=True,
    )
    assert isinstance(kernel, W4A8MaterializedPhase1Kernel)
    assert kernel.tile_m == 64
    assert kernel.launch_cta_budget == 2
    assert kernel.shared_words * 4 * kernel.launch_cta_budget <= SM120_MAX_SMEM_BYTES


def test_phase1_and_phase2_m128_enable_tma_fast_path() -> None:
    p1 = W4A8MaterializedPhase1Kernel(source_tile_m=128, n64_repacked=True)
    p2 = W4A8MaterializedPhase2Kernel(source_tile_m=128, n64_repacked=True)
    assert isinstance(p1, W4A8MaterializedPhase1Kernel)
    assert isinstance(p2, W4A8MaterializedPhase2Kernel)
    assert p1.use_tma_b is True
    assert p1.icache_opt is True
    assert p1.p1_tma_first is True
    assert p2.use_tma_b is True
    assert p2.icache_opt is True
    assert p2.fused_ldsm_mma4x is True
    assert p2.l2_fix is True
    assert p2.p2_prune_k1_sync is True
    assert p1.shared_words * 4 * p1.launch_cta_budget <= SM120_MAX_SMEM_BYTES
    assert p2.shared_words * 4 * p2.launch_cta_budget <= SM120_MAX_SMEM_BYTES
