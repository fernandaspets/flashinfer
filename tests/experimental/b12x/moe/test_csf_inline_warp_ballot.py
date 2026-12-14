# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contracts and SM120 GPU parity tests for warp-cooperative compact 1-bit inline CSF decoding."""

import ast
from pathlib import Path

import pytest
import torch

from b12x._lib.quant.csf_inline import (
    COMPACT_1BIT_MAX_STAGED_EXCEPTIONS,
    COMPACT_1BIT_SLOT_BYTES,
    CsfInlineReader,
    _validate_warp_band,
)
from tests.experimental.b12x.conftest import require_b12x

_KERNELS_DIR = (
    Path(__file__).resolve().parents[4]
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "moe"
    / "_shared"
    / "kernels"
)


@pytest.mark.parametrize(
    ("warp_row_lo", "warp_rows"),
    [
        (0, None),
        (None, 16),
        (0, 0),
        (0, -16),
        (0, 12),
        (0, True),
        (0, 16.0),
    ],
)
def test_validate_warp_band_rejects_invalid_args(warp_row_lo, warp_rows):
    with pytest.raises(ValueError):
        _validate_warp_band(warp_row_lo is not None, warp_rows)


@pytest.mark.parametrize(
    ("warp_row_lo", "warp_rows"),
    [(None, None), (0, 16), (32, 32), (64, 16)],
)
def test_validate_warp_band_accepts_valid_args(warp_row_lo, warp_rows):
    _validate_warp_band(warp_row_lo is not None, warp_rows)


@pytest.mark.parametrize(
    ("filename", "expect_pair", "expect_words"),
    [
        ("w4a8_phase1.py", True, True),
        ("w4a8_phase2.py", False, True),
    ],
)
def test_w4a8_phase_kernels_pass_warp_band_to_inline_csf(
    filename: str, expect_pair: bool, expect_words: bool
):
    tree = ast.parse((_KERNELS_DIR / filename).read_text())
    pair_calls = 0
    word_calls = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr not in {
            "decode_compact_1bit_pair_words",
            "decode_compact_1bit_words",
        }:
            continue
        kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
        assert "warp_row_lo" in kw, f"{filename}:{node.lineno} missing warp_row_lo"
        assert "warp_rows" in kw, f"{filename}:{node.lineno} missing warp_rows"
        if node.func.attr == "decode_compact_1bit_pair_words":
            pair_calls += 1
        else:
            word_calls += 1
    assert (pair_calls > 0) is expect_pair
    assert (word_calls > 0) is expect_words


def _build_boundary_csf_storage(
    device: torch.device,
    *,
    section_rows: int,
    sections: int,
    counts: tuple[int, ...],
    destination: int = 2,
    pad_first: int = 3,
):
    """Build a compact 1-bit CSF payload hitting exact exception counts and odd/mod-4 alignments."""
    from b12x._lib.quant._csf_prepare import prepare_csf_payload
    from b12x._lib.quant.csf_encode import encode_csf_source

    num_groups = (
        len(counts) + 2
    )  # group 0 = alignment pad, 1..len(counts) = targets, last = parity pad
    cols = num_groups * 4
    scales = torch.full(
        (sections, section_rows, cols), 120, dtype=torch.uint8, device=device
    )
    # Put 1-bit base+1 pattern across all rows/cols so codes are non-trivial.
    sec_idx = torch.arange(sections, device=device).view(sections, 1, 1)
    row_idx = torch.arange(section_rows, device=device).view(1, section_rows, 1)
    col_idx = torch.arange(cols, device=device).view(1, 1, cols)
    scales = scales + (((sec_idx * 7 + row_idx * 5 + col_idx * 3) & 1).to(torch.uint8))

    def _inject_exceptions(sec: int, grp: int, count: int, seed_off: int) -> None:
        # Pick distinct (r, c) within [0, min(128, section_rows)) x [0, 4)
        # covering all 4 32-row bands (and both 64-row halves).
        row_span = min(128, section_rows)
        for i in range(count):
            r = (i * 19 + seed_off * 7) % row_span
            c = (i // row_span + i * 3 + seed_off) % 4
            while int(scales[sec, r, grp * 4 + c].item()) not in (120, 121):
                r = (r + 1) % row_span
                if r == 0:
                    c = (c + 1) % 4
            scales[sec, r, grp * 4 + c] = 105 + ((i * 11 + seed_off) % 13)

    for sec in range(sections):
        _inject_exceptions(sec, 0, pad_first, sec * 13 + 1)
        for gi, cnt in enumerate(counts, start=1):
            _inject_exceptions(sec, gi, cnt, sec * 31 + gi * 5)

    # Ensure total exceptions is even so with pad_first=3, group 1 has first%2==1 and (vo_lo+first)%4==3.
    total_exc = sections * (pad_first + sum(counts))
    if total_exc % 2 == 1:
        _inject_exceptions(0, num_groups - 1, 1, 97)

    src = encode_csf_source(
        scales.reshape(1, section_rows * sections, cols), quantization="mxfp4"
    )
    payload = prepare_csf_payload(src, destination=destination, group_rows=section_rows)
    assert payload.num_experts == sections and payload.sections == sections
    geometry = (
        section_rows,
        cols,
        payload.num_experts,
        9,
        section_rows,
        cols,
        1,
        8,
        1,
        destination,
        payload.sections,
    )
    return scales, payload.storage, geometry, num_groups


def test_csf_inline_decode_words_and_pair_words_sm120_boundary_parity():
    """SM120 GPU bit-exact parity for decode_compact_1bit_words (warp_rows=32 vs None)
    and decode_compact_1bit_pair_words (warp_rows=16 vs None) across boundary exception
    counts 0, 1, 16, 17, 32, 33, 55, 56, 57, 80 with odd first and value_start % 4 == 3.
    """
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Uint32
    from cutlass.cute.runtime import from_dlpack
    from b12x._lib.intrinsics.memory import shared_ptr_to_u32
    from b12x._lib.utils.device import current_cuda_stream

    device = require_b12x()
    assert COMPACT_1BIT_MAX_STAGED_EXCEPTIONS == 56
    counts = (0, 1, 16, 17, 32, 33, 55, 56, 57, 80)
    scales, storage, geometry, num_groups = _build_boundary_csf_storage(
        device, section_rows=128, sections=2, counts=counts, destination=2, pad_first=3
    )
    reader = CsfInlineReader(geometry, branchless=True)

    # Verify group 1 actually exercises odd first and (vo_lo + first) % 4 == 3.
    vo_lo = int(storage[:8].view(torch.int64).item()) & 0xFFFFFFFF
    assert vo_lo % 4 == 0
    assert (vo_lo + 3) % 4 == 3

    # 1. decode_compact_1bit_words (warp_rows=32 vs warp_rows=None)
    class _WordsParityKernel:
        def __init__(self, csf_reader: CsfInlineReader, use_ballot: bool):
            self.csf_reader = csf_reader
            self.use_ballot = use_ballot

        @cute.jit
        def __call__(self, storage_t, out_t, n_groups: Int32, stream):
            self.kernel(storage_t, out_t, n_groups).launch(
                grid=(n_groups, 1, 1), block=(128, 1, 1), stream=stream
            )

        @cute.kernel
        def kernel(self, storage_t, out_t, n_groups: Int32):
            tid = Int32(cute.arch.thread_idx()[0])
            col_group = Int32(cute.arch.block_idx()[0])
            warp_idx = tid >> Int32(5)
            lane = tid & Int32(31)
            q = lane >> Int32(2)

            smem = cutlass.memory.SmemAllocator()
            slot = smem.allocate_tensor(
                cutlass.Uint8,
                cute.make_layout((COMPACT_1BIT_SLOT_BYTES,)),
                byte_alignment=16,
            )
            bounds = smem.allocate_tensor(
                cutlass.Uint8,
                cute.make_layout((self.csf_reader.compact_1bit_bounds_bytes,)),
                byte_alignment=16,
            )
            slot_addr = shared_ptr_to_u32(slot.iterator)
            bounds_addr = shared_ptr_to_u32(bounds.iterator)

            self.csf_reader.prefetch_column_bounds_smem(
                storage_t.iterator, Int32(0), Int32(0), bounds_addr, tid, num_threads=32
            )
            cute.arch.sync_threads()
            if warp_idx == Int32(0):
                self.csf_reader.stage_compact_1bit(
                    storage_t.iterator,
                    Int32(0),
                    slot_addr,
                    lane,
                    (Int32(0), Int32(0), col_group),
                    bounds_smem=bounds_addr,
                )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            # Each warp covers 32 contiguous rows: r0 = warp_idx*32 + q, row_stride=8, n_fragments=4.
            r0 = (warp_idx << Int32(5)) + q
            bases = self.csf_reader.load_lane_bases_packed(
                storage_t.iterator, Int32(0), Int32(0), r0, row_stride=8, n_fragments=4
            )
            words = cute.make_rmem_tensor((4,), Uint32)
            if cutlass.const_expr(self.use_ballot):
                self.csf_reader.decode_compact_1bit_words(
                    storage_t.iterator,
                    slot_addr,
                    bounds_addr,
                    col_group,
                    bases,
                    r0,
                    words,
                    row_stride=8,
                    n_fragments=4,
                    warp_row_lo=warp_idx << Int32(5),
                    warp_rows=32,
                )
            else:
                self.csf_reader.decode_compact_1bit_words(
                    storage_t.iterator,
                    slot_addr,
                    bounds_addr,
                    col_group,
                    bases,
                    r0,
                    words,
                    row_stride=8,
                    n_fragments=4,
                )
            if (lane & Int32(3)) == Int32(0):
                for nt in cutlass.range_constexpr(4):
                    out_t[col_group, r0 + Int32(nt * 8)] = words[nt]

    out_ballot = torch.empty((num_groups, 128), dtype=torch.uint32, device=device)
    out_serial = torch.empty((num_groups, 128), dtype=torch.uint32, device=device)
    stream = current_cuda_stream()
    s_dl = from_dlpack(storage, assumed_align=16)
    _WordsParityKernel(reader, True)(
        s_dl, from_dlpack(out_ballot, assumed_align=16), Int32(num_groups), stream
    )
    _WordsParityKernel(reader, False)(
        s_dl, from_dlpack(out_serial, assumed_align=16), Int32(num_groups), stream
    )
    torch.cuda.synchronize(device)
    assert torch.equal(out_ballot, out_serial)

    # Also verify exact match against logical uint8 ground truth bytes for section 0.
    got_bytes = (
        out_ballot.view(torch.uint8)
        .reshape(num_groups, 128, 4)
        .permute(1, 0, 2)
        .reshape(128, num_groups * 4)
    )
    assert torch.equal(got_bytes, scales[0, :128])

    # 2. decode_compact_1bit_pair_words (warp_rows=16 vs warp_rows=None, both halves 0 and 64)
    class _PairParityKernel:
        def __init__(self, csf_reader: CsfInlineReader, use_ballot: bool):
            self.csf_reader = csf_reader
            self.use_ballot = use_ballot

        @cute.jit
        def __call__(self, storage_t, gate_out, up_out, n_groups: Int32, stream):
            self.kernel(storage_t, gate_out, up_out, n_groups).launch(
                grid=(n_groups, 2, 1), block=(128, 1, 1), stream=stream
            )

        @cute.kernel
        def kernel(self, storage_t, gate_out, up_out, n_groups: Int32):
            tid = Int32(cute.arch.thread_idx()[0])
            col_group = Int32(cute.arch.block_idx()[0])
            half_idx = Int32(cute.arch.block_idx()[1])
            warp_idx = tid >> Int32(5)
            lane = tid & Int32(31)
            q = lane >> Int32(2)

            smem = cutlass.memory.SmemAllocator()
            gate_slot = smem.allocate_tensor(
                cutlass.Uint8,
                cute.make_layout((COMPACT_1BIT_SLOT_BYTES,)),
                byte_alignment=16,
            )
            up_slot = smem.allocate_tensor(
                cutlass.Uint8,
                cute.make_layout((COMPACT_1BIT_SLOT_BYTES,)),
                byte_alignment=16,
            )
            bounds = smem.allocate_tensor(
                cutlass.Uint8,
                cute.make_layout((2 * self.csf_reader.compact_1bit_bounds_bytes,)),
                byte_alignment=16,
            )
            gate_slot_addr = shared_ptr_to_u32(gate_slot.iterator)
            up_slot_addr = shared_ptr_to_u32(up_slot.iterator)
            gate_bounds_addr = shared_ptr_to_u32(bounds.iterator)
            up_bounds_addr = gate_bounds_addr + Int32(
                self.csf_reader.compact_1bit_bounds_bytes
            )

            self.csf_reader.prefetch_column_bounds_smem(
                storage_t.iterator,
                Int32(1),
                Int32(0),
                gate_bounds_addr,
                tid,
                num_threads=32,
            )
            self.csf_reader.prefetch_column_bounds_smem(
                storage_t.iterator,
                Int32(0),
                Int32(0),
                up_bounds_addr,
                tid,
                num_threads=32,
            )
            cute.arch.sync_threads()
            if warp_idx == Int32(0):
                self.csf_reader.stage_compact_1bit(
                    storage_t.iterator,
                    Int32(0),
                    gate_slot_addr,
                    lane,
                    (Int32(1), Int32(0), col_group),
                    bounds_smem=gate_bounds_addr,
                    half_idx=half_idx,
                )
            elif warp_idx == Int32(1):
                self.csf_reader.stage_compact_1bit(
                    storage_t.iterator,
                    Int32(0),
                    up_slot_addr,
                    lane,
                    (Int32(0), Int32(0), col_group),
                    bounds_smem=up_bounds_addr,
                    half_idx=half_idx,
                )
            if warp_idx < Int32(2):
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            local_r0 = (warp_idx << Int32(4)) + q
            half_off = half_idx << Int32(6)
            pair_bases = self.csf_reader.load_lane_pair_bases_packed(
                storage_t.iterator,
                Int32(1),
                Int32(0),
                Int32(0),
                half_off + local_r0,
                row_stride=8,
            )
            gw = cute.make_rmem_tensor((2,), Uint32)
            uw = cute.make_rmem_tensor((2,), Uint32)
            if cutlass.const_expr(self.use_ballot):
                self.csf_reader.decode_compact_1bit_pair_words(
                    storage_t.iterator,
                    gate_slot_addr,
                    up_slot_addr,
                    gate_bounds_addr,
                    col_group,
                    pair_bases,
                    local_r0,
                    half_off,
                    gw,
                    uw,
                    warp_row_lo=half_off + (warp_idx << Int32(4)),
                    warp_rows=16,
                )
            else:
                self.csf_reader.decode_compact_1bit_pair_words(
                    storage_t.iterator,
                    gate_slot_addr,
                    up_slot_addr,
                    gate_bounds_addr,
                    col_group,
                    pair_bases,
                    local_r0,
                    half_off,
                    gw,
                    uw,
                )
            if (lane & Int32(3)) == Int32(0):
                for nt in cutlass.range_constexpr(2):
                    r = half_off + local_r0 + Int32(nt * 8)
                    gate_out[col_group, r] = gw[nt]
                    up_out[col_group, r] = uw[nt]

    g_bal = torch.empty((num_groups, 128), dtype=torch.uint32, device=device)
    u_bal = torch.empty((num_groups, 128), dtype=torch.uint32, device=device)
    g_ser = torch.empty((num_groups, 128), dtype=torch.uint32, device=device)
    u_ser = torch.empty((num_groups, 128), dtype=torch.uint32, device=device)
    _PairParityKernel(reader, True)(
        s_dl,
        from_dlpack(g_bal, assumed_align=16),
        from_dlpack(u_bal, assumed_align=16),
        Int32(num_groups),
        stream,
    )
    _PairParityKernel(reader, False)(
        s_dl,
        from_dlpack(g_ser, assumed_align=16),
        from_dlpack(u_ser, assumed_align=16),
        Int32(num_groups),
        stream,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(g_bal, g_ser)
    assert torch.equal(u_bal, u_ser)

    got_u = (
        u_bal.view(torch.uint8)
        .reshape(num_groups, 128, 4)
        .permute(1, 0, 2)
        .reshape(128, num_groups * 4)
    )
    got_g = (
        g_bal.view(torch.uint8)
        .reshape(num_groups, 128, 4)
        .permute(1, 0, 2)
        .reshape(128, num_groups * 4)
    )
    assert torch.equal(got_u, scales[0, :128])
    assert torch.equal(got_g, scales[1, :128])


@pytest.mark.parametrize("section_rows", [128, 192])
@pytest.mark.parametrize("row_stride", [8, 16])
def test_load_lane_pair_bases_packed_sm120_parity(section_rows: int, row_stride: int):
    """SM120 GPU parity for warp-coalesced load_lane_pair_bases_packed across row_stride=8/16 and n64_tail."""
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Uint32
    from cutlass.cute.runtime import from_dlpack
    from b12x._lib.utils.device import current_cuda_stream

    device = require_b12x()
    dest = 3 if section_rows % 128 != 0 else 2
    scales, storage, geometry, _ = _build_boundary_csf_storage(
        device, section_rows=section_rows, sections=2, counts=(1, 17), destination=dest
    )
    reader = CsfInlineReader(geometry, branchless=True)
    row_group = 1 if section_rows > 128 else 0
    # Valid rows inside this 128-row group: 128 for section_rows=128, 64 for n64_tail row_group=1.
    valid_rows = min(128, section_rows - row_group * 128)
    n_warps = valid_rows // (2 * row_stride)

    class _BaseLoadKernel:
        def __init__(self, csf_reader: CsfInlineReader, rs: int, warps: int):
            self.csf_reader = csf_reader
            self.rs = rs
            self.warps = warps

        @cute.jit
        def __call__(self, storage_t, out_pair, out_ref, rg: Int32, stream):
            self.kernel(storage_t, out_pair, out_ref, rg).launch(
                grid=(1, 1, 1), block=(self.warps * 32, 1, 1), stream=stream
            )

        @cute.kernel
        def kernel(self, storage_t, out_pair, out_ref, rg: Int32):
            tid = Int32(cute.arch.thread_idx()[0])
            warp_idx = tid >> Int32(5)
            lane = tid & Int32(31)
            q = lane >> Int32(2)
            if cutlass.const_expr(self.rs == 8):
                r0 = (warp_idx << Int32(4)) + q
            else:
                r0 = (warp_idx * Int32(4) + (lane & Int32(1))) * Int32(8) + q
            got = self.csf_reader.load_lane_pair_bases_packed(
                storage_t.iterator, Int32(1), Int32(0), rg, r0, row_stride=self.rs
            )
            g_ref = self.csf_reader.load_lane_bases_packed(
                storage_t.iterator, Int32(1), rg, r0, row_stride=self.rs, n_fragments=2
            )
            u_ref = self.csf_reader.load_lane_bases_packed(
                storage_t.iterator, Int32(0), rg, r0, row_stride=self.rs, n_fragments=2
            )
            out_pair[tid] = got
            out_ref[tid] = (g_ref & Uint32(0xFFFF)) | (
                (u_ref & Uint32(0xFFFF)) << Uint32(16)
            )

    out_pair = torch.empty((n_warps * 32,), dtype=torch.uint32, device=device)
    out_ref = torch.empty((n_warps * 32,), dtype=torch.uint32, device=device)
    stream = current_cuda_stream()
    _BaseLoadKernel(reader, row_stride, n_warps)(
        from_dlpack(storage, assumed_align=16),
        from_dlpack(out_pair, assumed_align=16),
        from_dlpack(out_ref, assumed_align=16),
        Int32(row_group),
        stream,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(out_pair, out_ref)
