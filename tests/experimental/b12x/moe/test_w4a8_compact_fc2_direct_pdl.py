"""CPU exactness proofs, offline SM120a cubin/SASS checks, and GPU 0-ULP tests for W4A8Compact FC2 direct-register streaming & PDL."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile

import cutlass
import cutlass.base_dsl.runtime.cuda as cutlass_cuda
import cutlass.cute as cute
import pytest
import torch
from cutlass.cute.runtime import make_fake_stream
from cutlass.cutlass_dsl import Int32

from b12x._lib.utils.pointers import make_ptr
from b12x.moe._shared.kernels.w4a8_compact_micro import _DirectW4A8CompactLaunch
from b12x.moe._shared.kernels.w4a8_compact_projection import (
    W4A8CompactCoalescedFC2Kernel,
)


def _fake_sm120_attr(attr, device_id=0):
    name = str(attr)
    if "COMPUTE_CAPABILITY_MAJOR" in name:
        return 12
    if "COMPUTE_CAPABILITY_MINOR" in name:
        return 0
    if "SHARED_MEMORY" in name or "OPTIN" in name:
        return 101376
    if "REGISTERS_PER_MULTIPROCESSOR" in name:
        return 65536
    if "THREADS_PER_MULTIPROCESSOR" in name:
        return 1536
    return 101376


def _dummy_ptr(dtype, align=16):
    return make_ptr(dtype, align, cute.AddressSpace.gmem, assumed_align=align)


def _parse_resource_usage(cuobjdump_out: str) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    current_tag: str | None = None
    for line in cuobjdump_out.splitlines():
        s = line.strip()
        if s.startswith("Function "):
            if "CoalescedFC2" in s:
                current_tag = "FC2"
            elif "CoalescedFC1" in s:
                current_tag = "FC1"
            elif "TopkSum" in s:
                current_tag = "TopkSum"
            elif "CoalesceRoutes" in s:
                current_tag = "Coalesce"
            else:
                current_tag = s
            out[current_tag] = {"fn_name": s.split()[1].rstrip(":")}  # type: ignore[dict-item]
        elif current_tag is not None and "REG:" in s:
            for key in ("REG", "STACK", "SHARED", "LOCAL"):
                m = re.search(rf"\b{key}:(\d+)", s)
                if m:
                    out[current_tag][key] = int(m.group(1))
    return out


# =============================================================================
# 1. Exhaustive Algebraic / Address / Swizzle / Shuffle / IEEE-754 Proofs (CPU)
# =============================================================================


def test_a_smem_swizzle_bijection_roundtrip_and_zero_bank_conflicts():
    """Verify vec ^ ((row & 3) << 1) round-trips identically and has 0 SMEM bank conflicts."""
    # Bijection on {0..7} for every row in 0..7.
    for row in range(8):
        mapped = [vec ^ ((row & 3) << 1) for vec in range(8)]
        assert sorted(mapped) == list(range(8))

    # Writer (cp.async + fused input quant) vs reader (ld_shared_v2_u32) exact byte match.
    smem = bytearray(8 * 128)
    for row in range(8):
        for byte_col in range(128):
            vec = byte_col // 16
            in_vec = byte_col % 16
            phys_vec = vec ^ ((row & 3) << 1)
            smem[row * 128 + phys_vec * 16 + in_vec] = (row * 131 + byte_col) & 0xFF

    # Verify _stage_compact_input_k128_swizzled writes the exact same byte positions.
    smem_fused = bytearray(8 * 128)
    for row in range(8):
        for lane in range(32):
            vec = (lane >> 2) ^ ((row & 3) << 1)
            word_in_vec = lane & 3
            for b in range(4):
                byte_col = lane * 4 + b
                smem_fused[row * 128 + vec * 16 + word_in_vec * 4 + b] = (
                    row * 131 + byte_col
                ) & 0xFF
    assert smem_fused == smem

    # Verify reader loads the exact logical 8-byte (a0, a2) payload AND has 0 bank conflicts.
    for kb in range(4):
        for half_warp in (0, 1):
            banks_hit: list[int] = []
            for lane in range(half_warp * 16, (half_warp + 1) * 16):
                q = lane >> 2
                c = lane & 3
                u_phys = (kb * 2 + (c >> 1)) ^ ((q & 3) << 1)
                addr = q * 128 + u_phys * 16 + ((c & 1) << 3)
                got = bytes(smem[addr : addr + 8])
                logical_off = kb * 32 + c * 8
                expected = bytes((q * 131 + logical_off + b) & 0xFF for b in range(8))
                assert got == expected
                # 64-bit load accesses 2 consecutive 4-byte banks.
                bank0 = (addr // 4) % 32
                bank1 = (bank0 + 1) % 32
                banks_hit.extend([bank0, bank1])
            # All 32 banks hit exactly once per half-warp -> zero bank conflicts!
            assert sorted(banks_hit) == list(range(32))


@pytest.mark.parametrize("k,n", [(512, 64), (5120, 576), (5120, 1600)])
def test_direct_b_address_matches_original_n64_tail(k: int, n: int):
    """Exhaustively prove direct-register B byte addresses match original _stage_n64_b."""
    total_k32 = n // 32
    expert_words = k * total_k32 * 4
    full_slices = n // 128
    intermediate_tiles = (n + 127) // 128
    output_tiles = k // 128

    for expert_idx in (0, 7, 383):
        for output_tile in (0, 1, output_tiles - 1):
            output_base = output_tile * (128 * total_k32 * 4)
            task_k32_off = expert_idx * (k * total_k32) + output_tile * (
                128 * total_k32
            )
            for tid in range(128):
                warp_idx = tid >> 5
                lane = tid & 31
                b_ptr_bytes = (task_k32_off * 4 + warp_idx * 128 + lane * 4) * 4
                assert b_ptr_bytes % 16 == 0
                for s in range(intermediate_tiles):
                    k32_count = 2 if s == full_slices else 4
                    for kb in range(k32_count):
                        # Original _stage_n64_b + SMEM consumer mapping:
                        # Consumer reads b_base + ((kb*4 + warp_idx)*32 + lane) * 16.
                        # Producer idx = tid + i*128 = i*128 + warp_idx*32 + lane
                        # => producer n32 == warp_idx, producer kb == i.
                        orig_word = (
                            expert_idx * expert_words
                            + output_base
                            + s * 2048
                            + kb * 512
                            + warp_idx * 128
                            + lane * 4
                        )
                        orig_bytes = orig_word * 4
                        new_bytes = b_ptr_bytes + s * 8192 + kb * 2048
                        assert new_bytes == orig_bytes


@pytest.mark.parametrize("k,n", [(512, 512), (5120, 512), (5120, 1024), (5120, 1536)])
def test_direct_b_address_matches_original_packed(k: int, n: int):
    """Exhaustively prove direct-register B byte addresses match original packed _stage_slice."""
    intermediate_tiles = n // 128
    packed_output_tiles = k // 256
    output_tiles = k // 128

    for expert_idx in (0, 3, 63):
        for output_tile in (0, 1, 2, output_tiles - 1):
            packed_tile = output_tile // 2
            packed_n32 = (output_tile % 2) * 4
            b_tile0 = (
                expert_idx * packed_output_tiles + packed_tile
            ) * intermediate_tiles
            for tid in range(128):
                warp_idx = tid >> 5
                lane = tid & 31
                b_ptr_bytes = (
                    b_tile0 * 4096 + (packed_n32 + warp_idx) * 128 + lane * 4
                ) * 4
                assert b_ptr_bytes % 16 == 0
                for s in range(intermediate_tiles):
                    b_tile = b_tile0 + s
                    for kb in range(4):
                        orig_word = (
                            b_tile * 4096
                            + kb * (8 * 32 * 4)
                            + (packed_n32 + warp_idx) * (32 * 4)
                            + lane * 4
                        )
                        new_bytes = b_ptr_bytes + s * 16384 + kb * 4096
                        assert new_bytes == orig_word * 4


@pytest.mark.parametrize("k,n", [(512, 64), (5120, 576), (5120, 1600)])
def test_direct_dense_sfb_and_shuffle_matches_original_n64_tail(k: int, n: int):
    """Prove direct dense SFB loads + warp shuffles match original _stage_n64_sfb 100%."""
    total_k32 = n // 32
    expert_bytes = k * total_k32
    full_slices = n // 128
    intermediate_tiles = (n + 127) // 128

    for expert_idx in (0, 17):
        for output_tile in (0, 1, k // 128 - 1):
            output_base = output_tile * (128 * total_k32)
            task_k32_off = expert_idx * expert_bytes + output_base
            for s in range(intermediate_tiles):
                is_tail = s == full_slices
                # Original SMEM table sfb[0..127] = (byte_offset, width_bytes)
                orig_sfb = {}
                for tid in range(128):
                    source_base = task_k32_off + s * 512
                    if not is_tail:
                        orig_sfb[tid] = (source_base + tid * 4, 4)
                    else:
                        # Original: scales_u16[source_base // 2 + tid] -> byte offset source_base + tid * 2
                        assert source_base % 2 == 0
                        orig_sfb[tid] = (source_base + tid * 2, 2)

                # New per-lane direct loads + warp shuffle
                for warp_idx in range(4):
                    warp_loaded = {}
                    for lane in range(32):
                        tid = warp_idx * 32 + lane
                        sfb_ptr = task_k32_off + tid * 4 + s * 512
                        if not is_tail:
                            warp_loaded[lane] = (sfb_ptr, 4)
                        else:
                            warp_loaded[lane] = (sfb_ptr - tid * 2, 2)
                    for lane in range(32):
                        q = lane >> 2
                        for nt in range(2):
                            n8 = warp_idx * 4 + nt * 2 + (lane & 1)
                            orig_idx = n8 * 8 + q
                            src_lane = ((nt * 2 + (lane & 1)) << 3) + q
                            assert 0 <= src_lane < 32
                            assert warp_loaded[src_lane] == orig_sfb[orig_idx]


@pytest.mark.parametrize("k,n", [(512, 512), (5120, 512), (5120, 1536)])
def test_direct_dense_sfb_and_shuffle_matches_original_packed(k: int, n: int):
    """Prove direct dense SFB loads + warp shuffles match original packed _stage_slice."""
    intermediate_tiles = n // 128
    packed_output_tiles = k // 256

    for expert_idx in (0, 5):
        for output_tile in (0, 1, 2, k // 128 - 1):
            packed_tile = output_tile // 2
            packed_n32 = (output_tile % 2) * 4
            b_tile0 = (
                expert_idx * packed_output_tiles + packed_tile
            ) * intermediate_tiles
            for s in range(intermediate_tiles):
                b_tile = b_tile0 + s
                # Original: tid < 32 copies 4 u32 words -> 128 u32 words in SMEM.
                orig_sfb = {}
                for t in range(32):
                    src_w = b_tile * 256 + packed_n32 * 32 + t * 4
                    for w in range(4):
                        orig_sfb[t * 4 + w] = (src_w + w) * 4
                for warp_idx in range(4):
                    warp_loaded = {}
                    for lane in range(32):
                        tid = warp_idx * 32 + lane
                        sfb_ptr_bytes = (
                            b_tile0 * 256 + packed_n32 * 32 + tid
                        ) * 4 + s * 1024
                        warp_loaded[lane] = sfb_ptr_bytes
                    for lane in range(32):
                        q = lane >> 2
                        for nt in range(2):
                            n8 = warp_idx * 4 + nt * 2 + (lane & 1)
                            orig_idx = n8 * 8 + q
                            src_lane = ((nt * 2 + (lane & 1)) << 3) + q
                            assert warp_loaded[src_lane] == orig_sfb[orig_idx]


def test_csf_expand_warp_rows_is_strictly_warp_private():
    """Prove hoisted CSF sfb_0/sfb_1 reads stay strictly inside each warp's 32-word partition."""
    for warp_idx in range(4):
        lo, hi = warp_idx * 32, (warp_idx + 1) * 32
        for lane in range(32):
            q = lane >> 2
            n8_0 = warp_idx * 4 + (lane & 1)
            n8_1 = n8_0 + 2
            idx0 = n8_0 * 8 + q
            idx1 = n8_1 * 8 + q
            assert lo <= idx0 < hi
            assert lo <= idx1 < hi
            # Matches original formula for nt in (0, 1).
            assert idx0 == ((warp_idx * 4 + 0 * 2 + (lane & 1)) * 8 + q)
            assert idx1 == ((warp_idx * 4 + 1 * 2 + (lane & 1)) * 8 + q)


def test_n64_tail_negative_zero_canonicalization_matches_zero_mma_bitwise():
    """Prove x + float32(+0.0) matches fma(0.0, 0.0, x) bit-for-bit across special floats."""
    vals = torch.tensor(
        [
            0.0,
            -0.0,
            1.0,
            -1.0,
            1e-38,
            -1e-38,
            1e-44,
            -1e-44,
            3.1415927,
            -65504.0,
            float("inf"),
            float("-inf"),
        ],
        dtype=torch.float32,
    )
    zero = torch.zeros_like(vals)
    via_zero_mma = torch.addcmul(vals, zero, zero)  # 0*0 + x
    via_canon = vals + 0.0
    assert torch.equal(via_canon.view(torch.uint32), via_zero_mma.view(torch.uint32))
    # Verify -0.0 specifically becomes +0.0 (0x00000000).
    assert int(via_canon[1].view(torch.uint32).item()) == 0


def test_fc2_smem_geometry_and_occupancy_contracts():
    """Verify SMEM reduction, preload_all_a threshold, and SM120 8-CTA/SM fit."""
    # DS41 N=576 dense and CSF fit 8 CTAs/SM inside SM120's 101,376 B SMEM.
    fc2_dense = W4A8CompactCoalescedFC2Kernel(
        5120, 576, 48, csf_inline=False, use_pdl=True
    )
    assert fc2_dense.preload_all_a is True
    assert fc2_dense.min_blocks_per_mp == 8
    assert fc2_dense.shared_bytes == 5 * 1152  # 5,760 B
    aligned_dense = ((fc2_dense.shared_bytes + 1023) // 1024) * 1024
    assert aligned_dense * 8 <= 101376

    fc2_csf = W4A8CompactCoalescedFC2Kernel(
        5120, 576, 48, csf_inline=True, use_pdl=True
    )
    assert fc2_csf.preload_all_a is True
    assert fc2_csf.min_blocks_per_mp == 8
    assert (
        fc2_csf.shared_bytes == 7424
    )  # 5,760 A + 128 pad + 1,280 CSF slots (5*256) + 256 bounds
    aligned_csf = ((fc2_csf.shared_bytes + 1023) // 1024) * 1024
    assert aligned_csf * 8 <= 101376

    # N=1024 stays on 8-CTA/SM interleaved preload; dense N=1536 and N=2304 (EP4/DSpark)
    # use packed contiguous A + compact SFA preload fitting 4 CTAs/SM on SM120.
    # Under csf_inline=True, wide N>1024 keeps the 2-stage ring (6 CTAs/SM, 3,072 B SMEM)
    # because preloading 18 CSF stages adds serial staging latency and drops occupancy;
    # N=2560 falls back to 2-stage ring in both modes.
    fc2_1024 = W4A8CompactCoalescedFC2Kernel(
        5120, 1024, 48, csf_inline=False, use_pdl=True
    )
    assert fc2_1024.preload_all_a is True
    assert fc2_1024.packed_preload is False
    assert fc2_1024.min_blocks_per_mp == 8

    fc2_1536 = W4A8CompactCoalescedFC2Kernel(
        5120, 1536, 48, csf_inline=False, use_pdl=True
    )
    assert fc2_1536.preload_all_a is True
    assert fc2_1536.packed_preload is True
    assert fc2_1536.min_blocks_per_mp == 4
    assert fc2_1536.shared_bytes <= 24576

    fc2_2304_dense = W4A8CompactCoalescedFC2Kernel(
        5120, 2304, 192, csf_inline=False, use_pdl=True, n64_repacked=True
    )
    assert fc2_2304_dense.preload_all_a is True
    assert fc2_2304_dense.packed_preload is True
    assert fc2_2304_dense.prefetch_sfb is True
    assert fc2_2304_dense.min_blocks_per_mp == 4
    assert fc2_2304_dense.shared_bytes == 19200
    assert ((fc2_2304_dense.shared_bytes + 1023) // 1024) * 1024 * 4 <= 101376

    fc2_2304_csf = W4A8CompactCoalescedFC2Kernel(
        5120, 2304, 192, csf_inline=True, use_pdl=True, n64_repacked=True
    )
    assert fc2_2304_csf.preload_all_a is False
    assert fc2_2304_csf.packed_preload is False
    assert fc2_2304_csf.prefetch_sfb is False
    assert fc2_2304_csf.min_blocks_per_mp == 6
    assert fc2_2304_csf.shared_bytes == 3072
    assert ((fc2_2304_csf.shared_bytes + 1023) // 1024) * 1024 * 6 <= 101376

    fc2_2560 = W4A8CompactCoalescedFC2Kernel(
        5120, 2560, 48, csf_inline=False, use_pdl=True
    )
    assert fc2_2560.preload_all_a is False
    assert fc2_2560.packed_preload is False
    assert fc2_2560.min_blocks_per_mp == 6
    assert fc2_2560.shared_bytes == 2 * 1152


# =============================================================================
# 2. Offline SM120a Cubin / Resource / PTX / SASS Verification Suite
# =============================================================================


@pytest.mark.parametrize(
    "label,kwargs",
    [
        (
            "ds41_c1_csf_pdl",
            dict(
                max_tokens=8,
                num_topk=6,
                k=5120,
                n=576,
                experts=384,
                input_scale_count=1,
                down_scale_count=1,
                swiglu_limit=10.0,
                fast_math=True,
                fc1_tile_n=64,
                csf_inline_scales=True,
                coalesced=True,
                use_pdl=True,
            ),
        ),
        (
            "ds41_c1_dense_pdl",
            dict(
                max_tokens=8,
                num_topk=6,
                k=5120,
                n=576,
                experts=384,
                input_scale_count=1,
                down_scale_count=1,
                swiglu_limit=10.0,
                fast_math=True,
                fc1_tile_n=64,
                csf_inline_scales=False,
                coalesced=True,
                use_pdl=True,
            ),
        ),
        (
            "ds41_c32_csf_pdl",
            dict(
                max_tokens=128,
                num_topk=6,
                k=5120,
                n=576,
                experts=384,
                input_scale_count=1,
                down_scale_count=1,
                swiglu_limit=10.0,
                fast_math=True,
                fc1_tile_n=128,
                csf_inline_scales=True,
                coalesced=True,
                use_pdl=True,
            ),
        ),
        (
            "ds41_c1_csf_nopdl",
            dict(
                max_tokens=8,
                num_topk=6,
                k=5120,
                n=576,
                experts=384,
                input_scale_count=1,
                down_scale_count=1,
                swiglu_limit=10.0,
                fast_math=True,
                fc1_tile_n=64,
                csf_inline_scales=True,
                coalesced=True,
                use_pdl=False,
            ),
        ),
        (
            "ds41_c1_csf_pdl_fused_quant",
            dict(
                max_tokens=8,
                num_topk=6,
                k=5120,
                n=576,
                experts=384,
                input_scale_count=1,
                down_scale_count=1,
                swiglu_limit=10.0,
                fast_math=True,
                fc1_tile_n=64,
                csf_inline_scales=True,
                fuse_input_quantization=True,
                coalesced=True,
                use_pdl=True,
            ),
        ),
        (
            "packed_n512_dense_pdl",
            dict(
                max_tokens=8,
                num_topk=6,
                k=5120,
                n=512,
                experts=384,
                input_scale_count=1,
                down_scale_count=1,
                swiglu_limit=10.0,
                fast_math=True,
                fc1_tile_n=128,
                csf_inline_scales=False,
                coalesced=True,
                use_pdl=True,
            ),
        ),
        (
            "packed_n1024_boundary_pdl",
            dict(
                max_tokens=8,
                num_topk=6,
                k=5120,
                n=1024,
                experts=64,
                input_scale_count=1,
                down_scale_count=1,
                swiglu_limit=10.0,
                fast_math=True,
                fc1_tile_n=128,
                csf_inline_scales=False,
                coalesced=True,
                use_pdl=True,
            ),
        ),
        (
            "tiny_n64_tail_only_pdl",
            dict(
                max_tokens=4,
                num_topk=2,
                k=512,
                n=64,
                experts=8,
                input_scale_count=1,
                down_scale_count=1,
                swiglu_limit=10.0,
                fast_math=True,
                fc1_tile_n=64,
                csf_inline_scales=False,
                coalesced=True,
                use_pdl=True,
            ),
        ),
        (
            "packed_preload_n1536_dense_pdl",
            dict(
                max_tokens=8,
                num_topk=6,
                k=5120,
                n=1536,
                experts=64,
                input_scale_count=1,
                down_scale_count=1,
                swiglu_limit=10.0,
                fast_math=True,
                fc1_tile_n=128,
                csf_inline_scales=False,
                coalesced=True,
                use_pdl=True,
            ),
        ),
        (
            "packed_preload_n1600_csf_pdl",
            dict(
                max_tokens=8,
                num_topk=6,
                k=5120,
                n=1600,
                experts=64,
                input_scale_count=1,
                down_scale_count=1,
                swiglu_limit=10.0,
                fast_math=True,
                fc1_tile_n=128,
                csf_inline_scales=True,
                coalesced=True,
                use_pdl=True,
            ),
        ),
        (
            "packed_preload_n2304_dense_pdl",
            dict(
                max_tokens=32,
                num_topk=6,
                k=5120,
                n=2304,
                experts=96,
                input_scale_count=1,
                down_scale_count=1,
                swiglu_limit=10.0,
                fast_math=True,
                fc1_tile_n=128,
                csf_inline_scales=False,
                coalesced=True,
                use_pdl=True,
            ),
        ),
        (
            "packed_preload_n2304_csf_pdl",
            dict(
                max_tokens=32,
                num_topk=6,
                k=5120,
                n=2304,
                experts=96,
                input_scale_count=1,
                down_scale_count=1,
                swiglu_limit=10.0,
                fast_math=True,
                fc1_tile_n=128,
                csf_inline_scales=True,
                coalesced=True,
                use_pdl=True,
            ),
        ),
        (
            "fallback_2stage_n2560_pdl",
            dict(
                max_tokens=8,
                num_topk=6,
                k=5120,
                n=2560,
                experts=64,
                input_scale_count=1,
                down_scale_count=1,
                swiglu_limit=10.0,
                fast_math=True,
                fc1_tile_n=128,
                csf_inline_scales=False,
                coalesced=True,
                use_pdl=True,
            ),
        ),
    ],
)
def test_offline_sm120_cubin_resources_pdl_and_sass(
    monkeypatch, label: str, kwargs: dict
):
    """Compile all 4 coalesced kernels offline to sm_120a and assert zero spills, occupancy, and PDL."""
    cuobjdump = "/usr/local/cuda/bin/cuobjdump"
    if not os.path.exists(cuobjdump):
        pytest.skip("cuobjdump unavailable")
    monkeypatch.setattr(cutlass_cuda, "get_device_attribute", _fake_sm120_attr)

    launch = _DirectW4A8CompactLaunch(**kwargs)
    args = (
        _dummy_ptr(cutlass.Uint8),
        _dummy_ptr(cutlass.Uint8),
        _dummy_ptr(cutlass.BFloat16, 2),
        _dummy_ptr(cutlass.Uint32),
        _dummy_ptr(cutlass.Uint32),
        _dummy_ptr(cutlass.Uint32),
        _dummy_ptr(cutlass.BFloat16),
        _dummy_ptr(cutlass.Int32, 4),
        _dummy_ptr(cutlass.BFloat16),
        _dummy_ptr(cutlass.Float32, 4),
        _dummy_ptr(cutlass.Int32, 4),
        _dummy_ptr(cutlass.Float32),
        _dummy_ptr(cutlass.Float32),
        _dummy_ptr(cutlass.Uint32),
        _dummy_ptr(cutlass.Uint32),
        _dummy_ptr(cutlass.BFloat16),
        _dummy_ptr(cutlass.Float32),
        _dummy_ptr(cutlass.Float32),
        Int32(min(36, kwargs["max_tokens"] * kwargs["num_topk"])),
        Int32(0),
        make_fake_stream(use_tvm_ffi_env_stream=False),
    )

    with tempfile.TemporaryDirectory() as tmp:
        opts = f"--gpu-arch=sm_120a --keep-cubin --keep-ptx --dump-dir={tmp}"
        cute.compile(launch, *args, options=opts)
        cubins = [f for f in os.listdir(tmp) if f.endswith(".cubin")]
        ptxs = [f for f in os.listdir(tmp) if f.endswith(".ptx")]
        assert len(cubins) == 1 and len(ptxs) == 1

        cubin_path = os.path.join(tmp, cubins[0])
        res_out = subprocess.check_output(
            [cuobjdump, "--dump-resource-usage", cubin_path], text=True
        )
        usage = _parse_resource_usage(res_out)
        for tag in ("Coalesce", "FC1", "FC2", "TopkSum"):
            assert tag in usage, f"{label}: missing {tag} in {usage}"
            assert usage[tag]["STACK"] == 0, f"{label} {tag}: {usage[tag]}"
            assert usage[tag]["LOCAL"] == 0, f"{label} {tag}: {usage[tag]}"

        if launch.phase2.packed_preload:
            assert usage["FC2"]["REG"] <= 128, f"{label} FC2 reg={usage['FC2']['REG']}"
        elif launch.phase2.preload_all_a:
            assert usage["FC2"]["REG"] <= 64, f"{label} FC2 reg={usage['FC2']['REG']}"
        else:
            assert usage["FC2"]["REG"] <= 84, f"{label} FC2 reg={usage['FC2']['REG']}"

        ptx = open(os.path.join(tmp, ptxs[0])).read()
        entries = {}
        for chunk in ptx.split(".visible .entry ")[1:]:
            ename = chunk.split("(")[0].strip()
            if "CoalescedFC2" in ename:
                entries["FC2"] = chunk
            elif "CoalescedFC1" in ename:
                entries["FC1"] = chunk
            elif "TopkSum" in ename:
                entries["TopkSum"] = chunk

        fc2_ptx = entries["FC2"]
        assert "fence.proxy" not in fc2_ptx, f"{label}: unexpected fence.proxy in FC2"
        assert "L1::evict_first.L2::cache_hint.v4.u32" in fc2_ptx
        if not kwargs["csf_inline_scales"]:
            if kwargs["n"] % 128 == 64:
                assert "L1::evict_first.L2::cache_hint.u16" in fc2_ptx
            if kwargs["n"] >= 128:
                assert "L1::evict_first.L2::cache_hint.u32" in fc2_ptx

        sass = subprocess.check_output(
            [
                cuobjdump,
                "--dump-sass",
                "--function",
                usage["FC2"]["fn_name"],
                cubin_path,
            ],
            text=True,
        )
        assert "LDG.E.EF.128.CONSTANT" in sass
        assert "STL" not in sass and "LDL" not in sass
        if launch.phase2.preload_all_a:
            # Exactly 2 BAR.SYNC: 1 pre-loop + 1 persistent multi-task loop (0 inside K-loop).
            assert sass.count("BAR.SYNC") == 2, (
                f"{label}: BAR.SYNC={sass.count('BAR.SYNC')}"
            )

        if kwargs["use_pdl"]:
            assert "griddepcontrol.wait" in fc2_ptx
            assert "griddepcontrol.launch_dependents" in fc2_ptx
            assert "griddepcontrol.launch_dependents" in entries["FC1"]
            assert "griddepcontrol.wait" in entries["TopkSum"]
            # TopkSum pre-loads topk_ids before griddepcontrol.wait.
            topk_wait = entries["TopkSum"].index("griddepcontrol.wait")
            assert "ld.global" in entries["TopkSum"][:topk_wait]
            # For CSF + PDL, CSF LDGSTS runs BEFORE ACQBULK in SASS.
            if kwargs["csf_inline_scales"]:
                acq_idx = sass.index("ACQBULK")
                assert "LDGSTS" in sass[:acq_idx], (
                    f"{label}: expected pre-ACQBULK CSF LDGSTS"
                )
        else:
            assert "griddepcontrol" not in fc2_ptx


# =============================================================================
# 3. Live GPU 0-ULP Bit-Exact Parity Gate (Runs on SM120 Cards, Skips on CPU)
# =============================================================================


@pytest.mark.parametrize("num_tokens", [1, 4, 6, 8, 16, 64, 96, 128])
@pytest.mark.parametrize("n", [64, 512, 576, 960, 1536])
@pytest.mark.parametrize("csf_inline", [False, True])
@pytest.mark.parametrize("use_pdl", [False, True])
def test_gpu_fc2_direct_pdl_zero_ulp_parity(
    num_tokens: int, n: int, csf_inline: bool, use_pdl: bool
):
    """Bit-exact 0-ULP parity against non-coalesced reference across shapes, CSF, PDL, and multi-task grids."""
    from b12x.moe._shared.kernels.w4a8_compact_micro import (
        launch_w4a8_compact_micro,
        micro_scratch_nbytes,
    )
    from tests.experimental.b12x.conftest import require_b12x
    from tests.experimental.b12x.moe.test_w4a8_compact_coalesced import _make_experts

    device = require_b12x()
    if csf_inline and n % 128 != 64:
        pytest.skip("csf_inline requires N % 128 == 64")
    if n in (64, 960) and num_tokens > 8:
        pytest.skip("n=64/960 covered at low M")
    k = 512 if n == 64 else 1024
    num_experts = 16
    top_k = 6 if num_tokens <= 128 else 4
    fc1_tile_n = 64 if (n % 128 == 64 and num_tokens <= 8) else 128

    experts, _, _, _, _ = _make_experts(
        device,
        num_experts=num_experts,
        hidden_size=k,
        intermediate_size=n,
        csf=csf_inline,
        seed=42 + n,
    )
    impl = experts._impl
    rep = impl.representation.value
    w13_scales = impl.nvfp4_csf.first.scales.storage if csf_inline else rep.w13_sfb
    w2_scales = impl.nvfp4_csf.second.scales.storage if csf_inline else rep.w2_sfb

    gen = torch.Generator(device="cpu").manual_seed(200 + num_tokens + n)
    a = (torch.randn((num_tokens, k), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    ids = torch.randint(
        0, num_experts, (num_tokens, top_k), generator=gen, dtype=torch.int32
    )
    ids[:, 0] = 3  # force heavy expert coalescing across tokens
    if num_tokens >= 4:
        ids[-1, :] = -1  # exercise inactive -1 slots
    ids = ids.to(device)
    weights = torch.softmax(torch.randn((num_tokens, top_k), generator=gen), dim=-1).to(
        device=device, dtype=torch.float32
    )

    scratch = torch.empty(
        micro_scratch_nbytes(num_tokens, k, n, top_k), dtype=torch.uint8, device=device
    )
    out_ref = torch.empty((num_tokens, k), dtype=torch.bfloat16, device=device)
    out_got = torch.empty((num_tokens, k), dtype=torch.bfloat16, device=device)

    common = dict(
        scratch=scratch,
        a=a,
        topk_ids=ids,
        topk_weights=weights,
        w13=rep.w13_rp,
        w13_scales=w13_scales,
        w2=rep.w2_rp,
        w2_scales=w2_scales,
        alpha1=impl.w1_alphas,
        alpha2=impl.w2_alphas,
        input_scale=impl.a1_gscale,
        down_scale=impl.a2_gscale,
        max_tokens=num_tokens,
        num_topk=top_k,
        swiglu_limit=10.0,
        fast_math=True,
        fc1_tile_n=fc1_tile_n,
        csf_inline_scales=csf_inline,
    )
    launch_w4a8_compact_micro(**common, output=out_ref, coalesced=False, use_pdl=False)
    for max_active_clusters in (None, 2):
        launch_w4a8_compact_micro(
            **common,
            output=out_got,
            coalesced=True,
            use_pdl=use_pdl,
            max_active_clusters=max_active_clusters,
        )
        torch.cuda.synchronize()
        assert torch.equal(out_got.view(torch.uint16), out_ref.view(torch.uint16))
