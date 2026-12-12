"""Fused paged MXFP4 tile arithmetic, quantization, and input validation.

Selection requires every query head contributing to the score on each rank.
Hierarchical block selection retains its mandatory newest scored block.
"""

from __future__ import annotations

from dataclasses import dataclass
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint16, Uint32
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from ..._lib.compiler import KernelCompileSpec, compile as b12x_compile
from ..._lib.program_cache import program_cache
from b12x._lib.intrinsics.conversion import (
    cvt_fp32x2_to_e2m1x2,
    f16x2_to_f32x2,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.packed import f32_to_raw_bits
from b12x._lib.intrinsics.memory import (
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    ld_global_evict_l2hint_u32,
    ld_global_nc_evict_u32,
    ld_global_nc_u32,
    ld_global_u32,
    ld_global_v4_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x4_b16,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.atomics import (
    atomic_add_global_i32,
    atomic_add_shared_i32,
    ld_shared_i32,
    ld_shared_u32,
    red_add_shared_i32,
    st_shared_i32,
)
from b12x._lib.intrinsics.sync import threadfence
from ..._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream, effective_cooperative_sms
from b12x._lib.utils.pointers import make_ptr

MXFP4_INDEX_PAGE_SIZE = 64
MXFP4_INDEX_PAGE_BYTES = 64 * 68


def index_mxfp4_page_bytes(page_size: int = MXFP4_INDEX_PAGE_SIZE) -> int:
    """Page storage: ``[page_size,64]`` data, then ``[page_size,4]`` UE8M0.

    Adjacent E2M1 values occupy low/high nibbles. Every data row is 16-byte
    aligned; scales are not interleaved into a 68-byte token stride.
    """
    if page_size <= 0 or page_size % 8:
        raise ValueError("MXFP4 page_size must be a positive multiple of eight")
    return page_size * 68


def _ptr(tensor, dtype):
    return make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=1)


@cute.jit
def _flat(ptr: cute.Pointer):
    # All actual accesses are bounded by runtime extents. The large logical
    # extent avoids narrowing pointer arithmetic for high recycled pool pages.
    return cute.make_tensor(ptr, cute.make_layout((Int64(1) << Int64(40),)))


@dsl_user_op
def _bf16x2_to_f32x2(bf2: Uint32, *, loc=None, ip=None):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(bf2).ir_value(loc=loc, ip=ip)],
        "shl.b32 $0, $2, 16; and.b32 $1, $2, 0xffff0000;",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@cute.jit
def _load_key_64b_quad_v4(
    pool: cute.Tensor,
    key_base_off: Int64,
    valid: cutlass.Boolean,
    lane: Int32,
    *,
    coherent_loads: cutlass.Constexpr[bool] = False,
):
    """Load 64B MXFP4 key across a 4-lane quad directly into MMA operand registers.

    Direct 4x 32-bit loads avoid the 4x shfl.sync.bfly + 12x SEL transpose
    overhead on L2-resident key streams while preserving coherent PDL semantics.
    """
    t = lane & Int32(3)
    off_addr = get_ptr_as_int64(pool, key_base_off) + Int64(t) * Int64(4)
    w0, w1, w2, w3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
    if valid:
        if cutlass.const_expr(coherent_loads):
            w0 = ld_global_u32(off_addr)
            w1 = ld_global_u32(off_addr + Int64(16))
            w2 = ld_global_u32(off_addr + Int64(32))
            w3 = ld_global_u32(off_addr + Int64(48))
        else:
            w0 = ld_global_nc_u32(off_addr)
            w1 = ld_global_nc_u32(off_addr + Int64(16))
            w2 = ld_global_nc_u32(off_addr + Int64(32))
            w3 = ld_global_nc_u32(off_addr + Int64(48))
    return w0, w1, w2, w3


class _Quantize:
    def __init__(self, paged: bool, page_size: int, use_pdl: bool = False):
        self.paged = paged
        self.page_size = page_size
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        q: cute.Pointer,
        scales: cute.Pointer,
        slots: cute.Pointer,
        rows: Int32,
        pool_pages: Int64,
        page_stride: Int64,
        stream: cuda.CUstream,
    ):
        # 4 lanes per 32-elem group = 16 lanes per 128-elem row = 16 rows per 256-thread CTA.
        self.kernel(
            _flat(x),
            _flat(q),
            _flat(scales),
            _flat(slots),
            rows,
            pool_pages,
            page_stride,
        ).launch(
            grid=((rows + Int32(15)) // Int32(16), 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        q: cute.Tensor,
        scales: cute.Tensor,
        slots: cute.Tensor,
        rows: Int32,
        pool_pages: Int64,
        page_stride: Int64,
    ):
        tx_u, _, _ = cute.arch.thread_idx()
        bx_u, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        tx = Int32(tx_u)
        bx = Int32(bx_u)
        row = bx * Int32(16) + (tx >> Int32(4))
        group_in_row = (tx >> Int32(2)) & Int32(3)
        lane_in_group = tx & Int32(3)
        lane_in_row = tx & Int32(15)
        row_ok = row < rows

        v0 = Float32(0.0)
        v1 = Float32(0.0)
        v2 = Float32(0.0)
        v3 = Float32(0.0)
        v4 = Float32(0.0)
        v5 = Float32(0.0)
        v6 = Float32(0.0)
        v7 = Float32(0.0)
        if row_ok:
            elem_off = (
                Int64(row) * Int64(128)
                + Int64(group_in_row) * Int64(32)
                + Int64(lane_in_group) * Int64(8)
            )
            src_addr = get_ptr_as_int64(x, elem_off)
            if (src_addr & Int64(15)) == Int64(0):
                p0, p1, p2, p3 = ld_global_v4_u32(src_addr)
                v0, v1 = _bf16x2_to_f32x2(p0)
                v2, v3 = _bf16x2_to_f32x2(p1)
                v4, v5 = _bf16x2_to_f32x2(p2)
                v6, v7 = _bf16x2_to_f32x2(p3)
            else:
                v0 = Float32(x[elem_off + Int64(0)])
                v1 = Float32(x[elem_off + Int64(1)])
                v2 = Float32(x[elem_off + Int64(2)])
                v3 = Float32(x[elem_off + Int64(3)])
                v4 = Float32(x[elem_off + Int64(4)])
                v5 = Float32(x[elem_off + Int64(5)])
                v6 = Float32(x[elem_off + Int64(6)])
                v7 = Float32(x[elem_off + Int64(7)])

        amax = fmax_f32(
            fmax_f32(
                fmax_f32(fabs_f32(v0), fabs_f32(v1)),
                fmax_f32(fabs_f32(v2), fabs_f32(v3)),
            ),
            fmax_f32(
                fmax_f32(fabs_f32(v4), fabs_f32(v5)),
                fmax_f32(fabs_f32(v6), fabs_f32(v7)),
            ),
        )
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))
        amax = fmax_f32(amax, Float32(6.0 * 2.0**-126))
        _, sf = pow2_ceil_ue8m0(amax * Float32(1.0 / 6.0))
        os = ue8m0_to_output_scale(sf)
        b0 = cvt_fp32x2_to_e2m1x2(v0 * os, v1 * os) & Uint32(0xFF)
        b1 = cvt_fp32x2_to_e2m1x2(v2 * os, v3 * os) & Uint32(0xFF)
        b2 = cvt_fp32x2_to_e2m1x2(v4 * os, v5 * os) & Uint32(0xFF)
        b3 = cvt_fp32x2_to_e2m1x2(v6 * os, v7 * os) & Uint32(0xFF)
        w0 = b0 | (b1 << Uint32(8)) | (b2 << Uint32(16)) | (b3 << Uint32(24))
        w1 = cute.arch.shuffle_sync_down(w0, offset=1)
        w2 = cute.arch.shuffle_sync_down(w0, offset=2)
        w3 = cute.arch.shuffle_sync_down(w0, offset=3)

        sf0 = sf & Uint32(0xFF)
        sf1 = cute.arch.shuffle_sync_down(sf0, offset=4)
        sf2 = cute.arch.shuffle_sync_down(sf0, offset=8)
        sf3 = cute.arch.shuffle_sync_down(sf0, offset=12)

        if row_ok:
            data_base = Int64(row) * Int64(64)
            scale_base = Int64(row) * Int64(4)
            valid = True
            if cutlass.const_expr(self.paged):
                slot = Int64(slots[row])
                if cutlass.const_expr((self.page_size & (self.page_size - 1)) == 0):
                    ps_shift = self.page_size.bit_length() - 1
                    page = slot >> Int64(ps_shift)
                    token = slot & Int64(self.page_size - 1)
                else:
                    page = slot // Int64(self.page_size)
                    token = slot % Int64(self.page_size)
                valid = slot >= Int64(0) and page < pool_pages
                data_base = page * page_stride + token * Int64(64)
                scale_base = (
                    page * page_stride + Int64(self.page_size * 64) + token * Int64(4)
                )
            if valid:
                dst_addr = get_ptr_as_int64(
                    q, data_base + Int64(group_in_row) * Int64(16)
                )
                if (dst_addr & Int64(15)) == Int64(0):
                    if lane_in_group == Int32(0):
                        st_global_v4_u32(dst_addr, w0, w1, w2, w3)
                else:
                    out_off = (
                        data_base
                        + Int64(group_in_row) * Int64(16)
                        + Int64(lane_in_group) * Int64(4)
                    )
                    q[out_off + Int64(0)] = Uint8(b0)
                    q[out_off + Int64(1)] = Uint8(b1)
                    q[out_off + Int64(2)] = Uint8(b2)
                    q[out_off + Int64(3)] = Uint8(b3)
                sc_addr = get_ptr_as_int64(scales, scale_base)
                if (sc_addr & Int64(3)) == Int64(0):
                    if lane_in_row == Int32(0):
                        st_global_u32(
                            sc_addr,
                            sf0
                            | (sf1 << Uint32(8))
                            | (sf2 << Uint32(16))
                            | (sf3 << Uint32(24)),
                        )
                else:
                    if lane_in_group == Int32(0):
                        scales[scale_base + Int64(group_in_row)] = Uint8(sf)


@dsl_user_op
def _mxfp4_mma(
    d0,
    d1,
    d2,
    d3,
    a0,
    a1,
    a2,
    a3,
    b0,
    b1,
    sfa,
    sfb,
    *,
    scale_byte_id=0,
    loc=None,
    ip=None,
):
    """Packed E2M1 m16n8k64 with two UE8M0 group scales per operand row."""
    operands = [Uint32(v).ir_value(loc=loc, ip=ip) for v in (a0, a1, a2, a3, b0, b1)]
    for scale in (sfa, sfb):
        operands.extend(
            (
                Uint32(scale).ir_value(loc=loc, ip=ip),
                Uint16(scale_byte_id).ir_value(loc=loc, ip=ip),
                Uint16(0).ir_value(loc=loc, ip=ip),
            )
        )
    operands.extend(Float32(v).ir_value(loc=loc, ip=ip) for v in (d0, d1, d2, d3))
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        operands,
        """
        mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0
        {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$0,$1,$2,$3},
        {$10}, {$11,$12}, {$13}, {$14,$15};
        """,
        "=f,=f,=f,=f,r,r,r,r,r,r,r,h,h,r,h,h,0,1,2,3",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@cute.jit
def _packed_word(
    data: cute.Tensor,
    offset: Int64,
    coherent_loads: cutlass.Constexpr[bool] = False,
    evict_policy=None,
):
    addr = get_ptr_as_int64(data, offset)
    if cutlass.const_expr(evict_policy is not None):
        if cutlass.const_expr(coherent_loads):
            return ld_global_evict_l2hint_u32(addr, evict_policy)
        return ld_global_nc_evict_u32(addr, evict_policy)
    if cutlass.const_expr(coherent_loads):
        return ld_global_u32(addr)
    return ld_global_nc_u32(addr)


@cute.jit
def _scale_pair(data: cute.Tensor, offset: Int64):
    return Uint32(data[offset]) | (Uint32(data[offset + Int64(1)]) << Uint32(8))


@cute.jit
def _fused_qword(
    data: cute.Tensor,
    offset: Int64,
    aligned_q: cutlass.Constexpr[bool],
    coherent_loads: cutlass.Constexpr[bool] = False,
):
    if cutlass.const_expr(aligned_q):
        return _packed_word(data, offset, coherent_loads=coherent_loads)
    return _scale_pair(data, offset) | (
        _scale_pair(data, offset + Int64(2)) << Uint32(16)
    )


class _TensorCorePagedScore:
    """Packed MXFP4 tile arithmetic with distinct BF16 rounding boundaries."""

    def __init__(self, heads: int, candidates: bool, page_size: int):
        self.heads = heads
        self.candidates = candidates
        self.page_size = page_size

    @cute.jit
    def _load_weight_pairs(self, weights: cute.Tensor, row: Int32):
        tx, _, _ = cute.arch.thread_idx()
        lane = Int32(tx) % Int32(32)
        packed = Uint32(0)
        if lane < Int32((self.heads + 1) // 2):
            w0 = weights[row, lane * Int32(2)]
            w1 = BFloat16(0)
            if cutlass.const_expr(self.heads != 1):
                w1 = weights[row, lane * Int32(2) + Int32(1)]
            packed = _fused_bf16_pack_weights(w0, w1)
        return packed

    @cute.jit
    def _score_tile_fused(
        self,
        q: cute.Tensor,
        qs: cute.Tensor,
        weights: cute.Tensor,
        pool: cute.Tensor,
        pages: cute.Tensor,
        lengths: cute.Tensor,
        active: cute.Tensor,
        candidates: cute.Tensor,
        candidate_lengths: cute.Tensor,
        scores: cute.Tensor,
        rows: Int32,
        width: Int32,
        page_width: Int32,
        page_row_stride: Int64,
        pool_stride: Int64,
        pool_pages: Int64,
        tile_start: Int32,
        row_index: Int32 | None = None,
        local_output: cutlass.Constexpr[bool] = False,
        output_base: Int32 = 0,
        logical_indices: cute.Tensor | None = None,
        hardware_scale_select: cutlass.Constexpr[bool] = False,
        weight_pairs: Uint32 | None = None,
        aligned_q: cutlass.Constexpr[bool] = False,
        output_width: cutlass.Constexpr[int] = 0,
        carry_query_offsets: cutlass.Constexpr[bool] = False,
        logical_query_index: cutlass.Constexpr[bool] = False,
        unsigned_candidate_pages: cutlass.Constexpr[bool] = False,
        q_smem_addr: Uint32 | None = None,
        qs_smem_addr: Uint32 | None = None,
        coherent_loads: cutlass.Constexpr[bool] = False,
    ):
        tx, _, _ = cute.arch.thread_idx()
        _, row, _ = cute.arch.block_idx()
        if cutlass.const_expr(row_index is not None):
            row = row_index
        lane = Int32(tx) % Int32(32)
        store_width = Int32(output_width) if output_width > 0 else width
        col = Int64(tile_start) + Int64(tx // 32) * Int64(16) + Int64(lane // 4)
        kb = cute.make_rmem_tensor((2,), Int64)
        valid_key = cute.make_rmem_tensor((2,), cutlass.Boolean)
        totals = cute.make_rmem_tensor((2,), Float32)
        totals.fill(0.0)
        column = col + Int64(lane % Int32(2)) * Int64(8)
        # Candidate IDs are signed 32-bit; storage offsets remain 64-bit.
        candidate_pos = Int32(-1)
        valid = column < width
        if cutlass.const_expr(self.candidates):
            valid = valid and column < candidate_lengths[row]
            if valid:
                candidate_pos = Int32(candidates[Int64(row) * Int64(width) + column])
        else:
            candidate_pos = Int32(column)
        valid = (
            valid
            and candidate_pos >= Int32(0)
            and candidate_pos < lengths[row]
            and candidate_pos < active[0]
        )
        if cutlass.const_expr(self.candidates and unsigned_candidate_pages):
            candidate_page = Uint32(candidate_pos) // Uint32(self.page_size)
            valid = valid and candidate_page < Uint32(page_width)
        else:
            valid = valid and candidate_pos // Int32(self.page_size) < page_width
        page = Int64(-1)
        if valid:
            if cutlass.const_expr(self.candidates and unsigned_candidate_pages):
                page = Int64(
                    pages[Int64(row) * page_row_stride + Int64(candidate_page)]
                )
            else:
                page = Int64(
                    pages[
                        Int64(row) * page_row_stride
                        + Int64(candidate_pos // Int32(self.page_size))
                    ]
                )
        valid = valid and page >= Int64(0) and page < pool_pages
        if cutlass.const_expr(self.candidates and unsigned_candidate_pages):
            token = Int64(Uint32(candidate_pos) % Uint32(self.page_size))
        else:
            token = Int64(candidate_pos % Int32(self.page_size))
        selected_key_base = page * pool_stride + token * Int64(64)
        selected_scale_base = (
            page * pool_stride + Int64(self.page_size * 64) + token * Int64(4)
        )
        selected_scale_valid = valid
        # Selection starts after a CTA barrier, so IDs can precede their scores.
        if cutlass.const_expr(logical_indices is not None):
            if lane % Int32(4) < Int32(2) and column < width:
                index_offset = Int64(row) * Int64(store_width) + column
                if cutlass.const_expr(local_output):
                    index_offset = Int64(output_base) + column - Int64(tile_start)
                logical_indices[index_offset] = (
                    Int32(candidate_pos) if valid else Int32(-1)
                )
        # Each four-lane group shares both complete 64-bit key bases.
        for part in cutlass.range_constexpr(2):
            address_source_lane = lane // Int32(4) * Int32(4) + Int32(part)
            kb[part] = cute.arch.shuffle_sync(selected_key_base, address_source_lane)
            valid_key[part] = cute.arch.shuffle_sync(
                Int32(valid), address_source_lane
            ) != Int32(0)
        # Hoist K + K-scale loads ONCE outside `for head_tile` using 128-bit coalesced
        # quad loads + 4x4 butterfly transpose (eliminates 4x redundant K loads and 8x
        # redundant sfa loads across heads=32, 100% 0-ULP bit-exact).
        a0_0, a2_0, a0_1, a2_1 = _load_key_64b_quad_v4(
            pool, kb[0], valid_key[0], lane, coherent_loads=coherent_loads
        )
        a1_0, a3_0, a1_1, a3_1 = _load_key_64b_quad_v4(
            pool, kb[1], valid_key[1], lane, coherent_loads=coherent_loads
        )
        sfa = Uint32(0x7F7F7F7F)
        if selected_scale_valid:
            sfa = _packed_word(pool, selected_scale_base, coherent_loads=coherent_loads)
        lane_row = lane >> Int32(2)
        byte_off = Int64(lane & Int32(3)) * Int64(4)
        query_head_index = Int64(row) * Int64(self.heads) + Int64(lane_row)
        qb = (Int64(row) * Int64(self.heads) + Int64(lane_row)) * Int64(64)
        qsb = (Int64(row) * Int64(self.heads) + Int64(lane_row)) * Int64(4)
        for head_tile in cutlass.range((self.heads + 7) // 8, unroll=1):
            b0_0, b1_0, b0_1, b1_1 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            sfb = Uint32(0x7F7F7F7F)
            if cutlass.const_expr(q_smem_addr is not None and qs_smem_addr is not None):
                b0_0, b1_0, b0_1, b1_1 = ld_shared_v4_u32(
                    q_smem_addr
                    + Uint32(((Int32(head_tile) << Int32(5)) + lane) << Int32(4))
                )
                sfb = ld_shared_u32(
                    qs_smem_addr
                    + Uint32(((Int32(head_tile) << Int32(3)) + lane_row) << Int32(2))
                )
            else:
                head = Int32(head_tile * 8) + lane_row
                if cutlass.const_expr(not carry_query_offsets):
                    qb = (Int64(row) * Int64(self.heads) + Int64(head)) * Int64(64)
                    qsb = (Int64(row) * Int64(self.heads) + Int64(head)) * Int64(4)
                elif cutlass.const_expr(logical_query_index):
                    qb = query_head_index * Int64(64)
                    qsb = query_head_index * Int64(4)
                if head < Int32(self.heads):
                    b0_0 = _fused_qword(
                        q, qb + byte_off, aligned_q, coherent_loads=coherent_loads
                    )
                    b1_0 = _fused_qword(
                        q,
                        qb + byte_off + Int64(16),
                        aligned_q,
                        coherent_loads=coherent_loads,
                    )
                    b0_1 = _fused_qword(
                        q,
                        qb + byte_off + Int64(32),
                        aligned_q,
                        coherent_loads=coherent_loads,
                    )
                    b1_1 = _fused_qword(
                        q,
                        qb + byte_off + Int64(48),
                        aligned_q,
                        coherent_loads=coherent_loads,
                    )
                    sfb = _fused_qword(
                        qs, qsb, aligned_q, coherent_loads=coherent_loads
                    )
            d0, d1, d2, d3 = _mxfp4_mma(
                Float32(0),
                Float32(0),
                Float32(0),
                Float32(0),
                a0_0,
                a1_0,
                a2_0,
                a3_0,
                b0_0,
                b1_0,
                sfa,
                sfb,
                scale_byte_id=0,
            )
            d0, d1, d2, d3 = _mxfp4_mma(
                d0,
                d1,
                d2,
                d3,
                a0_1,
                a1_1,
                a2_1,
                a3_1,
                b0_1,
                b1_1,
                sfa,
                sfb,
                scale_byte_id=2,
            )
            dots = cute.make_rmem_tensor((4,), Float32)
            dots[0], dots[1], dots[2], dots[3] = d0, d1, d2, d3
            packed_products = cute.make_rmem_tensor((2,), Uint32)
            if cutlass.const_expr(weight_pairs is None):
                output_head = Int32(head_tile * 8) + (lane % Int32(4)) * Int32(2)
                w0, w1 = BFloat16(0), BFloat16(0)
                if cutlass.const_expr(self.heads >= 8):
                    w0 = weights[Int64(row) * Int64(self.heads) + Int64(output_head)]
                    w1 = weights[
                        Int64(row) * Int64(self.heads) + Int64(output_head + Int32(1))
                    ]
                else:
                    if output_head < Int32(self.heads):
                        w0 = weights[
                            Int64(row) * Int64(self.heads) + Int64(output_head)
                        ]
                    if output_head + Int32(1) < Int32(self.heads):
                        w1 = weights[
                            Int64(row) * Int64(self.heads)
                            + Int64(output_head + Int32(1))
                        ]
                for pair in cutlass.range_constexpr(2):
                    packed_products[pair] = _fused_bf16_products_packed(
                        dots[pair * 2],
                        dots[pair * 2 + 1],
                        w0,
                        w1,
                        fused_relu=not self.candidates,
                    )
            else:
                weight_word = cute.arch.shuffle_sync(
                    weight_pairs, Int32(head_tile * 4) + lane % Int32(4)
                )
                for pair in cutlass.range_constexpr(2):
                    packed_products[pair] = _fused_bf16_products_word(
                        dots[pair * 2],
                        dots[pair * 2 + 1],
                        weight_word,
                        fused_relu=not self.candidates,
                    )
            for head_pair in cutlass.range_constexpr(min(4, (self.heads + 1) // 2)):
                source_lane = lane // Int32(4) * Int32(4) + Int32(head_pair)
                for pair in cutlass.range_constexpr(2):
                    packed = cute.arch.shuffle_sync(packed_products[pair], source_lane)
                    if cutlass.const_expr(self.heads == 1):
                        totals[pair] += u32_as_f32(packed << Uint32(16))
                    else:
                        totals[pair] = _fused_bf16_pair_accumulate(totals[pair], packed)
            if cutlass.const_expr(carry_query_offsets):
                if cutlass.const_expr(not logical_query_index):
                    qb += Int64(8 * 64)
                    qsb += Int64(8 * 4)
                else:
                    query_head_index += Int64(8)
        if lane % Int32(4) == Int32(0):
            for part in cutlass.range_constexpr(2):
                column = col + Int32(part * 8)
                if column < width:
                    value = BFloat16(-float("inf"))
                    if valid_key[part]:
                        value = BFloat16(totals[part])
                    offset = Int64(row) * Int64(store_width) + Int64(column)
                    if cutlass.const_expr(local_output):
                        offset = Int64(output_base) + Int64(column - tile_start)
                    scores[offset] = value

    @cute.jit
    def _score_tiles_direct_register(
        self,
        q: cute.Tensor,
        qs: cute.Tensor,
        weights: cute.Tensor,
        pool: cute.Tensor,
        pages: cute.Tensor,
        lengths: cute.Tensor,
        active: cute.Tensor,
        candidates: cute.Tensor,
        candidate_lengths: cute.Tensor,
        width: Int32,
        page_width: Int32,
        page_row_stride: Int64,
        pool_stride: Int64,
        pool_pages: Int64,
        tile_start: Int32,
        row_index: Int32,
        aligned_q: cutlass.Constexpr[bool] = False,
    ):
        tx, _, _ = cute.arch.thread_idx()
        row = row_index
        lane = Int32(tx) % Int32(32)
        col = Int64(tile_start) + Int64(tx // 32) * Int64(32) + Int64(lane // 4)
        kb = cute.make_rmem_tensor((4,), Int64)
        sb = cute.make_rmem_tensor((4,), Int64)
        valid_key = cute.make_rmem_tensor((4,), cutlass.Boolean)
        logical_ids = cute.make_rmem_tensor((4,), Int32)
        totals = cute.make_rmem_tensor((4,), Float32)
        totals.fill(0.0)
        for part in cutlass.range_constexpr(4):
            column = col + Int32((part % 2) * 8 + (part // 2) * 16)
            pos = column
            valid = column < width
            if cutlass.const_expr(self.candidates):
                valid = valid and column < candidate_lengths[row]
                if valid:
                    pos = Int64(candidates[Int64(row) * Int64(width) + Int64(column)])
            valid = valid and pos >= Int32(0) and pos < lengths[row] and pos < active[0]
            valid = valid and pos // Int32(self.page_size) < page_width
            page = Int64(-1)
            if valid:
                page = Int64(
                    pages[
                        Int64(row) * page_row_stride
                        + Int64(pos // Int32(self.page_size))
                    ]
                )
            valid = valid and page >= Int64(0) and page < pool_pages
            token = Int64(pos % Int32(self.page_size))
            valid_key[part] = valid
            logical_ids[part] = Int32(pos)
            kb[part] = page * pool_stride + token * Int64(64)
            sb[part] = (
                page * pool_stride + Int64(self.page_size * 64) + token * Int64(4)
            )
        # Process 2 keys (1 tile = 8 regs) per pass to stay within REG<=64 with STACK=0.
        scale_first = (lane & Int32(1)) == Int32(0)
        byte_off = Int64(lane & Int32(3)) * Int64(4)
        for tile_idx in cutlass.range_constexpr(2):
            k_lo = tile_idx * 2
            k_hi = k_lo + 1
            a0_0, a2_0, a0_1, a2_1 = _load_key_64b_quad_v4(
                pool, kb[k_lo], valid_key[k_lo], lane
            )
            a1_0, a3_0, a1_1, a3_1 = _load_key_64b_quad_v4(
                pool, kb[k_hi], valid_key[k_hi], lane
            )
            sfa = Uint32(0x7F7F7F7F)
            if valid_key[k_lo] if scale_first else valid_key[k_hi]:
                sfa = _packed_word(pool, sb[k_lo] if scale_first else sb[k_hi])
            for head_tile in cutlass.range((self.heads + 7) // 8):
                head = Int32(head_tile * 8) + lane // Int32(4)
                qb = (Int64(row) * Int64(self.heads) + Int64(head)) * Int64(64)
                qsb = (Int64(row) * Int64(self.heads) + Int64(head)) * Int64(4)
                b0_0, b1_0, b0_1, b1_1 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                sfb = Uint32(0x7F7F7F7F)
                if head < Int32(self.heads):
                    b0_0 = _fused_qword(q, qb + byte_off, aligned_q)
                    b1_0 = _fused_qword(q, qb + byte_off + Int64(16), aligned_q)
                    b0_1 = _fused_qword(q, qb + byte_off + Int64(32), aligned_q)
                    b1_1 = _fused_qword(q, qb + byte_off + Int64(48), aligned_q)
                    sfb = _fused_qword(qs, qsb, aligned_q)
                d0, d1, d2, d3 = _mxfp4_mma(
                    Float32(0),
                    Float32(0),
                    Float32(0),
                    Float32(0),
                    a0_0,
                    a1_0,
                    a2_0,
                    a3_0,
                    b0_0,
                    b1_0,
                    sfa,
                    sfb,
                    scale_byte_id=0,
                )
                d0, d1, d2, d3 = _mxfp4_mma(
                    d0,
                    d1,
                    d2,
                    d3,
                    a0_1,
                    a1_1,
                    a2_1,
                    a3_1,
                    b0_1,
                    b1_1,
                    sfa,
                    sfb,
                    scale_byte_id=2,
                )
                dots = cute.make_rmem_tensor((4,), Float32)
                dots[0], dots[1], dots[2], dots[3] = d0, d1, d2, d3
                contributions = cute.make_rmem_tensor((4,), Float32)
                for part in cutlass.range_constexpr(4):
                    output_head = (
                        Int32(head_tile * 8)
                        + (lane % Int32(4)) * Int32(2)
                        + Int32(part % 2)
                    )
                    weight = Float32(0)
                    if output_head < Int32(self.heads):
                        weight = Float32(
                            weights[Int64(row) * Int64(self.heads) + Int64(output_head)]
                        )
                    dot = fmax_f32(Float32(BFloat16(dots[part])), Float32(0))
                    contributions[part] = Float32(BFloat16(dot * weight))
                packed_products = cute.make_rmem_tensor((2,), Uint32)
                for pair in cutlass.range_constexpr(2):
                    packed_products[pair] = _fused_pack_bf16_pair(
                        BFloat16(contributions[pair * 2]),
                        BFloat16(contributions[pair * 2 + 1]),
                    )
                for head_pair in cutlass.range_constexpr(min(4, (self.heads + 1) // 2)):
                    source_lane = lane // Int32(4) * Int32(4) + Int32(head_pair)
                    for pair in cutlass.range_constexpr(2):
                        packed = cute.arch.shuffle_sync(
                            packed_products[pair], source_lane
                        )
                        if cutlass.const_expr(self.heads == 1):
                            totals[k_lo + pair] += u32_as_f32(packed << Uint32(16))
                        else:
                            totals[k_lo + pair] = _fused_bf16_pair_accumulate(
                                totals[k_lo + pair], packed
                            )
        value0, value1, value2, value3 = (
            Float32(-float("inf")),
            Float32(-float("inf")),
            Float32(-float("inf")),
            Float32(-float("inf")),
        )
        index0, index1, index2, index3 = Int32(-1), Int32(-1), Int32(-1), Int32(-1)
        if lane % Int32(4) == Int32(0):
            if valid_key[0]:
                value0, index0 = Float32(BFloat16(totals[0])), Int32(logical_ids[0])
            if valid_key[1]:
                value1, index1 = Float32(BFloat16(totals[1])), Int32(logical_ids[1])
            if valid_key[2]:
                value2, index2 = Float32(BFloat16(totals[2])), Int32(logical_ids[2])
            if valid_key[3]:
                value3, index3 = Float32(BFloat16(totals[3])), Int32(logical_ids[3])
        return value0, value1, value2, value3, index0, index1, index2, index3


class _SortPositionsKernel:
    """CuTe SMEM bitonic sort (+ vectorized 8x block expansion) for MXFP4 indexer.

    Drop-in 0-ULP bit-exact replacement for Triton ``_sort_positions`` for
    power-of-two ``K in (64, 128, 256, 512, 1024, 2048)``.
    """

    def __init__(self, k: int, expand: bool, *, use_pdl: bool = False):
        if k not in (64, 128, 256, 512, 1024, 2048):
            raise ValueError(f"unsupported CuTe sort K={k}")
        self.k = int(k)
        self.expand = bool(expand)
        self.use_pdl = bool(use_pdl)
        self.threads = self.k // 2
        self.warps = self.threads // 32
        self.levels = self.k.bit_length() - 1

    @cute.jit
    def __call__(
        self,
        indices: cute.Pointer,
        values: cute.Pointer,
        output: cute.Pointer,
        output_values: cute.Pointer,
        lengths: cute.Pointer,
        active_width: cute.Pointer,
        output_lengths: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            indices,
            values,
            output,
            output_values,
            lengths,
            active_width,
            output_lengths,
            rows,
        ).launch(
            grid=(rows, 1, 1),
            block=[self.threads, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        indices_ptr: cute.Pointer,
        values_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        output_values_ptr: cute.Pointer,
        lengths_ptr: cute.Pointer,
        active_width_ptr: cute.Pointer,
        output_lengths_ptr: cute.Pointer,
        rows: Int32,
    ):
        import cutlass.utils as cutlass_utils

        smem = cutlass_utils.SmemAllocator()
        keys_smem = smem.allocate_tensor(Int32, cute.make_layout((self.k,)), 16)
        if cutlass.const_expr(self.expand):
            hist_smem = smem.allocate_tensor(Int32, cute.make_layout((32,)), 16)
        else:
            slots_smem = smem.allocate_tensor(Int32, cute.make_layout((self.k,)), 16)
            scores_smem = smem.allocate_tensor(Float32, cute.make_layout((self.k,)), 16)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        row = Int32(cute.arch.block_idx()[0])
        tx = Int32(cute.arch.thread_idx()[0])
        i0 = tx * Int32(2)
        i1 = i0 + Int32(1)

        if row < rows:
            indices = cute.make_tensor(
                indices_ptr, cute.make_layout((rows * Int32(self.k),))
            )
            values = cute.make_tensor(
                values_ptr, cute.make_layout((rows * Int32(self.k),))
            )
            lengths = cute.make_tensor(lengths_ptr, cute.make_layout((rows,)))
            active_width = cute.make_tensor(active_width_ptr, cute.make_layout((1,)))

            vis_len = Int32(lengths[row])
            vis_act = Int32(active_width[Int32(0)])
            if vis_len < Int32(0):
                vis_len = Int32(0)
            if vis_act < Int32(0):
                vis_act = Int32(0)
            visible = vis_len if vis_len < vis_act else vis_act
            vis64 = Int64(visible)
            neg_inf = Float32(-float("inf"))

            in_base = Int64(row) * Int64(self.k)
            pos0 = Int32(indices[in_base + Int64(i0)])
            pos1 = Int32(indices[in_base + Int64(i1)])
            val0 = Float32(values[in_base + Int64(i0)])
            val1 = Float32(values[in_base + Int64(i1)])

            if cutlass.const_expr(self.expand):
                v0 = (
                    (pos0 >= Int32(0))
                    & (val0 > neg_inf)
                    & (Int64(pos0) * Int64(8) < vis64)
                )
                v1 = (
                    (pos1 >= Int32(0))
                    & (val1 > neg_inf)
                    & (Int64(pos1) * Int64(8) < vis64)
                )
            else:
                v0 = (pos0 >= Int32(0)) & (val0 > neg_inf) & (pos0 < visible)
                v1 = (pos1 >= Int32(0)) & (val1 > neg_inf) & (pos1 < visible)
                scores_smem[i0] = val0
                scores_smem[i1] = val1
                s0 = i0
                s1 = i1
                if cutlass.const_expr(self.k <= 64):
                    cute.arch.sync_threads()

            p0 = pos0 if v0 else Int32(2147483647)
            p1 = pos1 if v1 else Int32(2147483647)

            for level in cutlass.range_constexpr(1, self.levels + 1):
                for stage in cutlass.range_constexpr(level):
                    stride = 1 << (level - 1 - stage)
                    o0 = Int32(2147483647)
                    o1 = Int32(2147483647)
                    if cutlass.const_expr(not self.expand):
                        os0 = Int32(0)
                        os1 = Int32(0)
                    if cutlass.const_expr(stride == 1):
                        o0 = p1
                        o1 = p0
                        if cutlass.const_expr(not self.expand):
                            os0 = s1
                            os1 = s0
                    elif cutlass.const_expr(stride < 64):
                        o0 = cute.arch.shuffle_sync_bfly(p0, offset=stride // 2)
                        o1 = cute.arch.shuffle_sync_bfly(p1, offset=stride // 2)
                        if cutlass.const_expr(not self.expand):
                            os0 = cute.arch.shuffle_sync_bfly(s0, offset=stride // 2)
                            os1 = cute.arch.shuffle_sync_bfly(s1, offset=stride // 2)
                    else:
                        keys_smem[i0] = p0
                        keys_smem[i1] = p1
                        if cutlass.const_expr(not self.expand):
                            slots_smem[i0] = s0
                            slots_smem[i1] = s1
                        cute.arch.sync_threads()
                        partner = tx ^ Int32(stride // 2)
                        o0 = Int32(keys_smem[partner * Int32(2)])
                        o1 = Int32(keys_smem[partner * Int32(2) + Int32(1)])
                        if cutlass.const_expr(not self.expand):
                            os0 = Int32(slots_smem[partner * Int32(2)])
                            os1 = Int32(slots_smem[partner * Int32(2) + Int32(1)])
                        cute.arch.sync_threads()

                    asc0 = (i0 & Int32(1 << level)) == Int32(0)
                    low0 = (i0 & Int32(stride)) == Int32(0)
                    tmin0 = asc0 == low0
                    asc1 = (i1 & Int32(1 << level)) == Int32(0)
                    low1 = (i1 & Int32(stride)) == Int32(0)
                    tmin1 = asc1 == low1

                    if cutlass.const_expr(self.expand):
                        if ((p0 > o0) & tmin0) | ((p0 < o0) & (not tmin0)):
                            p0 = o0
                        if ((p1 > o1) & tmin1) | ((p1 < o1) & (not tmin1)):
                            p1 = o1
                    else:
                        gt0 = (p0 > o0) | ((p0 == o0) & (s0 > os0))
                        lt0 = (p0 < o0) | ((p0 == o0) & (s0 < os0))
                        if (gt0 & tmin0) | (lt0 & (not tmin0)):
                            p0 = o0
                            s0 = os0
                        gt1 = (p1 > o1) | ((p1 == o1) & (s1 > os1))
                        lt1 = (p1 < o1) | ((p1 == o1) & (s1 < os1))
                        if (gt1 & tmin1) | (lt1 & (not tmin1)):
                            p1 = o1
                            s1 = os1

            if cutlass.const_expr(self.expand):
                keys_smem[i0] = p0
                keys_smem[i1] = p1
                local_count = Int32(0)
                if p0 != Int32(2147483647):
                    rem0 = vis64 - Int64(p0) * Int64(8)
                    if rem0 > Int64(0):
                        local_count += Int32(cutlass.min(Int64(8), rem0))
                if p1 != Int32(2147483647):
                    rem1 = vis64 - Int64(p1) * Int64(8)
                    if rem1 > Int64(0):
                        local_count += Int32(cutlass.min(Int64(8), rem1))
                for delta in cutlass.range_constexpr(5):
                    local_count += cute.arch.shuffle_sync_bfly(
                        local_count, offset=1 << delta
                    )
                warp = tx >> Int32(5)
                lane = tx & Int32(31)
                if lane == Int32(0):
                    hist_smem[warp] = local_count
                cute.arch.sync_threads()

                if warp == Int32(0):
                    total = (
                        Int32(hist_smem[lane]) if lane < Int32(self.warps) else Int32(0)
                    )
                    for delta in cutlass.range_constexpr(5):
                        total += cute.arch.shuffle_sync_bfly(total, offset=1 << delta)
                    if lane == Int32(0):
                        out_lens = cute.make_tensor(
                            output_lengths_ptr, cute.make_layout((rows,))
                        )
                        out_lens[row] = total

                # Vectorized 128-bit coalesced 8x expansion (4 contiguous int32s per store).
                out_row_bytes = Int64(row) * Int64(self.k * 8 * 4)
                out_row_addr = output_ptr.toint().to(Int64) + out_row_bytes
                aligned16 = (out_row_addr & Int64(15)) == Int64(0)
                out_flat = cute.make_tensor(
                    output_ptr, cute.make_layout((rows * Int32(self.k * 8),))
                )
                row_base = Int64(row) * Int64(self.k * 8)
                for g in cutlass.range_constexpr(4):
                    s_base = (Int32(g * self.threads) + tx) * Int32(4)
                    blk = Int32(keys_smem[s_base >> Int32(3)])
                    sub = Int64(s_base & Int32(7))
                    t0 = Int32(-1)
                    t1 = Int32(-1)
                    t2 = Int32(-1)
                    t3 = Int32(-1)
                    if blk != Int32(2147483647):
                        b8 = Int64(blk) * Int64(8) + sub
                        if b8 < vis64:
                            t0 = Int32(b8)
                        if b8 + Int64(1) < vis64:
                            t1 = Int32(b8 + Int64(1))
                        if b8 + Int64(2) < vis64:
                            t2 = Int32(b8 + Int64(2))
                        if b8 + Int64(3) < vis64:
                            t3 = Int32(b8 + Int64(3))
                    if aligned16:
                        st_global_v4_u32(
                            out_row_addr + Int64(s_base) * Int64(4),
                            Uint32(t0),
                            Uint32(t1),
                            Uint32(t2),
                            Uint32(t3),
                        )
                    else:
                        out_flat[row_base + Int64(s_base) + Int64(0)] = t0
                        out_flat[row_base + Int64(s_base) + Int64(1)] = t1
                        out_flat[row_base + Int64(s_base) + Int64(2)] = t2
                        out_flat[row_base + Int64(s_base) + Int64(3)] = t3
            else:
                live0 = p0 != Int32(2147483647)
                live1 = p1 != Int32(2147483647)
                out_flat = cute.make_tensor(
                    output_ptr, cute.make_layout((rows * Int32(self.k),))
                )
                out_vals = cute.make_tensor(
                    output_values_ptr, cute.make_layout((rows * Int32(self.k),))
                )
                out_flat[in_base + Int64(i0)] = p0 if live0 else Int32(-1)
                out_flat[in_base + Int64(i1)] = p1 if live1 else Int32(-1)
                out_vals[in_base + Int64(i0)] = (
                    Float32(scores_smem[s0]) if live0 else neg_inf
                )
                out_vals[in_base + Int64(i1)] = (
                    Float32(scores_smem[s1]) if live1 else neg_inf
                )


@dataclass(frozen=True)
class _CompiledLauncher:
    raw: object
    dtypes: tuple

    @property
    def __b12x_dependencies__(self):
        return (self.raw,)

    @property
    def __b12x_programs__(self):
        from b12x._lib.compile_plan import program_keys

        return program_keys(self.raw)


def _mxfp4_compile_pdl_key(kind: str, recipe: tuple, device_index: int):
    del recipe
    from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled, sm120_decode_pdl_default

    if kind == "sort":
        env_var = "B12X_DSA_SORT_PDL"
    elif kind == "quantize":
        env_var = "B12X_DSA_QUANT_PDL"
    else:
        return None
    dev = torch.device("cuda", device_index)
    return sm120_consumer_pdl_enabled(
        dev,
        env_var=env_var,
        default=sm120_decode_pdl_default(dev),
    )


@program_cache(context_key=_mxfp4_compile_pdl_key)
def _compile(kind: str, recipe: tuple, device_index: int):
    if kind == "sort":
        topk, expand = recipe
        if topk in (64, 128, 256, 512, 1024, 2048):
            from b12x._lib.utils.pdl import (
                sm120_consumer_pdl_enabled,
                sm120_decode_pdl_default,
            )

            dev = torch.device("cuda", device_index)
            use_pdl = sm120_consumer_pdl_enabled(
                dev,
                env_var="B12X_DSA_SORT_PDL",
                default=sm120_decode_pdl_default(dev),
            )
            obj = _SortPositionsKernel(topk, expand, use_pdl=use_pdl)
            dtypes = (Int32, Float32, Int32, Float32, Int32, Int32, Int32)
            key = (kind, topk, bool(expand), int(use_pdl))
            raise_if_kernel_resolution_frozen("cute.compile", target=obj, cache_key=key)
            pointers = tuple(
                make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=4) for t in dtypes
            )
            with torch.cuda.device(device_index):
                raw = b12x_compile(
                    obj,
                    *pointers,
                    Int32(1),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key(
                        "attention.indexer.mxfp4.sort", 2, key
                    ),
                )
            return _CompiledLauncher(raw, dtypes)
        from ._position_sort import _sort_positions

        raise_if_kernel_resolution_frozen(
            "triton.compile", target=_sort_positions, cache_key=(kind, recipe)
        )
        with torch.cuda.device(device_index):
            raw = _sort_positions.warmup(
                torch.int32,
                torch.float32,
                torch.int32,
                torch.float32,
                torch.int32,
                torch.int32,
                torch.int32,
                K=topk,
                EXPAND=expand,
                num_warps=8 if expand else 4,
                grid=(1, 1, 1),
            )
        return _CompiledLauncher(raw, ())
    # Pointer-only launch ABIs: all live row/page/width/stride quantities are
    # runtime scalars and do not contribute to compile identity.
    if kind == "quantize":
        from b12x._lib.utils.pdl import (
            sm120_consumer_pdl_enabled,
            sm120_decode_pdl_default,
        )

        dev = torch.device("cuda", device_index)
        use_pdl = sm120_consumer_pdl_enabled(
            dev,
            env_var="B12X_DSA_QUANT_PDL",
            default=sm120_decode_pdl_default(dev),
        )
        obj = _Quantize(*recipe, use_pdl=use_pdl)
        dtypes = (BFloat16, Uint8, Uint8, Int64)
        scalars = (Int32(1), Int64(1), Int64(4352))
        key = (kind, recipe, int(use_pdl))
    else:
        raise ValueError(f"unknown MXFP4 indexer kernel {kind}")
    raise_if_kernel_resolution_frozen("cute.compile", target=obj, cache_key=key)
    pointers = tuple(
        make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=1) for t in dtypes
    )
    raw = b12x_compile(
        obj,
        *pointers,
        *scalars,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key("attention.indexer.mxfp4", 11, key),
    )
    return _CompiledLauncher(raw, dtypes)


def _launch(kind, recipe, tensors, scalars, *, launcher=None):
    if tensors[0].device.type != "cuda":
        raise ValueError("native MXFP4 indexer requires CUDA tensors")
    with torch.cuda.device(tensors[0].device):
        if launcher is None:
            launcher = _compile(kind, recipe, tensors[0].device.index)
        if kind == "sort" and not launcher.dtypes:
            launcher.raw[(scalars[0], 1, 1)](*tensors, *recipe)
            return
        launcher.raw(
            *(
                _ptr(t, dtype)
                for t, dtype in zip(tensors, launcher.dtypes, strict=True)
            ),
            *(Int32(s) if kind == "sort" else s for s in scalars),
            current_cuda_stream(),
        )


class _FusedStateReset:
    def __init__(
        self,
        groups: int,
        row_words: int,
        coarse1: int,
        arrival: int,
        contiguous: bool = False,
    ):
        self.groups = int(groups)
        self.contiguous = bool(contiguous)
        self.words = groups * row_words if self.contiguous else groups * 520
        self.row_words = row_words
        self.coarse1 = coarse1
        self.arrival = arrival

    @cute.jit
    def __call__(self, state: cute.Tensor, live_rows: Int32, stream: cuda.CUstream):
        self.kernel(state, live_rows).launch(
            grid=((self.words + 1023) // 1024, 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, state: cute.Tensor, live_rows: Int32):
        cute.arch.griddepcontrol_launch_dependents()
        tx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        word = Int32(bx) * Int32(1024) + Int32(tx) * Int32(4)
        if cutlass.const_expr(self.contiguous):
            if word + Int32(4) <= Int32(self.words):
                dst_addr = get_ptr_as_int64(state, Int64(word))
                if (dst_addr & Int64(15)) == Int64(0):
                    st_global_v4_u32(
                        dst_addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    )
                else:
                    for j in cutlass.range_constexpr(4):
                        state[Int64(word + Int32(j))] = Int32(0)
            else:
                for j in cutlass.range_constexpr(4):
                    if word + Int32(j) < Int32(self.words):
                        state[Int64(word + Int32(j))] = Int32(0)
        else:
            if (word < Int32(self.words)) & (word // Int32(520) < live_rows):
                group = word // Int32(520)
                slot = word - group * Int32(520)
                physical = slot
                if slot >= Int32(512):
                    physical = slot - Int32(512) + Int32(self.arrival)
                elif slot >= Int32(256):
                    physical = slot - Int32(256) + Int32(self.coarse1)
                offset = Int64(group) * Int64(self.row_words) + Int64(physical)
                st_global_v4_u32(
                    get_ptr_as_int64(state, offset),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                )
            inactive = Int64(live_rows) * Int64(self.row_words) + Int64(word)
            while inactive < Int64(self.groups * self.row_words):
                st_global_v4_u32(
                    get_ptr_as_int64(state, inactive),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                )
                inactive += Int64(((self.words + 1023) // 1024) * 1024)


@dataclass(frozen=True)
class _PreparedFusedMXFP4:
    launcher: object
    args: tuple
    scratch: tuple
    owners: tuple
    rows: int
    reset_launcher: object
    reset_args: tuple

    @property
    def __b12x_dependencies__(self):
        return (
            (self.launcher, self.reset_launcher)
            if self.reset_launcher is not None
            else (self.launcher,)
        )

    @property
    def __b12x_programs__(self):
        from b12x._lib.compile_plan import program_keys

        return program_keys(self.__b12x_dependencies__)

    def __call__(self):
        from b12x._lib.compiler import run_compiled

        with torch.cuda.device(self.scratch[-1].device):
            stream = current_cuda_stream()
            if self.reset_launcher is not None:
                run_compiled(
                    self.reset_launcher, (self.reset_args[0], Int32(self.rows), stream)
                )
            args = (*self.args[:13], stream, self.args[14])
            run_compiled(self.launcher, args)


def prepare_fused_mxfp4(
    *,
    q_mxfp4,
    q_scales,
    query_weights,
    index_k_cache,
    page_table,
    cache_lengths,
    active_width,
    output_indices,
    output_scores=None,
    candidate_indices=None,
    candidate_lengths=None,
    page_size=64,
    ctas_per_row=None,
    reserve_sms: int = 0,
    _vector_output_pairs=None,
):
    """Prepare streaming top-512 selection with complete per-rank head scores.

    Queries and keys use packed E2M1 with four UE8M0 scales per head. Query
    data and scale tensors require four-byte-aligned pointers. Inputs
    remain mutable at fixed addresses. The returned callable resets its fixed
    merge arena, scores and selects without a context-sized score tensor, and
    sorts selected logical positions. Hierarchical block production is separate.
    """
    from .fused_indexer import (
        DSAFusedIndexerKernel,
        _check_mxfp4_cooperative_residency,
        KV_LAYOUT_PAGED,
        _COOP_STATE_WORDS,
        _FUSED_COARSE1,
        _FUSED_STATE_ARRIVAL,
    )
    from .kernel import _to_kernel_tensor

    raise_if_kernel_resolution_frozen(
        "fused MXFP4 preparation", target=prepare_fused_mxfp4
    )
    device = q_mxfp4.device
    if device.type != "cuda" or q_mxfp4.ndim != 3:
        raise ValueError("q_mxfp4 must be a CUDA [rows, heads, 64] tensor")
    rows, heads, packed = map(int, q_mxfp4.shape)
    if rows <= 0 or rows >= 2**31 or heads != 32 or packed != 64:
        raise ValueError(
            "fused MXFP4 requires positive rows and 32 complete index heads"
        )
    page_bytes = index_mxfp4_page_bytes(page_size)

    def checked(tensor, name, shape, dtype, *, contiguous=True, align=1):
        if (
            not isinstance(tensor, torch.Tensor)
            or tuple(tensor.shape) != tuple(shape)
            or tensor.dtype != dtype
            or tensor.device != device
        ):
            raise ValueError(f"{name} must be {dtype} {tuple(shape)} on {device}")
        if contiguous and not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if tensor.data_ptr() % align:
            raise ValueError(f"{name} requires {align}-byte alignment")
        return tensor

    checked(q_mxfp4, "q_mxfp4", (rows, heads, 64), torch.uint8, align=4)
    checked(q_scales, "q_scales", (rows, heads, 4), torch.uint8, align=4)
    checked(query_weights, "query_weights", (rows, heads), torch.bfloat16, align=2)
    checked(cache_lengths, "cache_lengths", (rows,), torch.int32, align=4)
    checked(active_width, "active_width", (1,), torch.int32, align=4)
    checked(output_indices, "output_indices", (rows, 512), torch.int32, align=4)
    if output_scores is None:
        output_scores = torch.empty((rows, 512), device=device, dtype=torch.float32)
    checked(output_scores, "output_scores", (rows, 512), torch.float32, align=4)
    if (
        index_k_cache.ndim != 2
        or index_k_cache.shape[1] < page_bytes
        or index_k_cache.stride(1) != 1
        or index_k_cache.stride(0) < page_bytes
        or index_k_cache.stride(0) % 4
    ):
        raise ValueError("index_k_cache must contain aligned packed MXFP4 pages")
    checked(
        index_k_cache,
        "index_k_cache",
        index_k_cache.shape,
        torch.uint8,
        contiguous=False,
        align=4,
    )
    if (
        page_table.ndim != 2
        or page_table.shape[0] not in (1, rows)
        or page_table.stride(1) != 1
        or page_table.stride(0) < 0
    ):
        raise ValueError("page_table must have one shared row or one row per query")
    checked(
        page_table,
        "page_table",
        page_table.shape,
        torch.int32,
        contiguous=False,
        align=4,
    )
    if page_table.shape[0] == 1:
        page_table = page_table.expand(rows, -1)
    max_width = int(page_table.shape[1]) * page_size
    candidates = candidate_indices is not None
    if candidates:
        if candidate_indices.ndim != 2 or candidate_indices.shape[0] != rows:
            raise ValueError("candidate_indices must have one row per query")
        checked(
            candidate_indices,
            "candidate_indices",
            candidate_indices.shape,
            torch.int32,
            align=4,
        )
        checked(candidate_lengths, "candidate_lengths", (rows,), torch.int32, align=4)
        width = int(candidate_indices.shape[1])
    else:
        if candidate_lengths is not None:
            raise ValueError("candidate_lengths requires candidate_indices")
        width = max_width
        candidate_indices = output_indices
        candidate_lengths = cache_lengths
    if not 0 < width < 2**31 or max_width >= 2**31:
        raise ValueError("logical positions must fit int32")
    sms = effective_cooperative_sms(device, reserve_sms)
    if ctas_per_row is None:
        ctas_per_row = max(1, min((width + 511) // 512, sms // rows))
    ctas_per_row = int(ctas_per_row)
    if ctas_per_row < 1:
        raise ValueError("fused CTAs per row must be positive")
    merge_threshold = width if rows * ctas_per_row > sms else 0
    raw_indices = output_indices
    raw_values = output_scores
    vector_pairs_eligible = (
        max_width <= 65536
        and raw_indices.data_ptr() % 8 == 0
        and raw_values.data_ptr() % 8 == 0
    )
    vector_output_pairs = (
        False if _vector_output_pairs is None else bool(_vector_output_pairs)
    )
    if vector_output_pairs and not vector_pairs_eligible:
        raise ValueError(
            "paired MXFP4 output stores require position capacity <=65536 "
            "and eight-byte-aligned output buffers"
        )
    kernel = DSAFusedIndexerKernel(
        num_heads_static=heads,
        topk=512,
        kv_layout=KV_LAYOUT_PAGED,
        ctas_per_group=ctas_per_row,
        num_sms=sms,
        merge_threshold=merge_threshold,
        max_seq_capacity=width,
        k_quant_page_stride=int(index_k_cache.stride(0)),
        mxfp4=True,
        mxfp4_aligned_q=True,
        candidates=candidates,
        page_size=page_size,
        score_width=width,
        ordered_output=True,
        output_position_capacity=max_width,
        state_reset_pdl=ctas_per_row > 1,
        vector_output_pairs=vector_output_pairs,
    )
    pack_elements, state_elements = kernel.merge_scratch_elements(rows)
    pack_v = torch.empty(pack_elements, dtype=torch.float32, device=device)
    pack_i = torch.empty(pack_elements, dtype=torch.int32, device=device)
    state = torch.zeros(state_elements, dtype=torch.int32, device=device)
    tensors = (
        q_mxfp4,
        query_weights,
        index_k_cache,
        q_scales,
        page_table,
        cache_lengths,
        cache_lengths,
        cache_lengths,
        raw_indices,
        raw_values,
        pack_v,
        pack_i,
        state,
    )
    dtypes = (
        Uint8,
        BFloat16,
        Uint8,
        Uint8,
        Int32,
        Int32,
        Int32,
        Int32,
        Int32,
        Float32,
        Float32,
        Int32,
        Int32,
    )
    key = (
        "mxfp4",
        kernel.constructor_config,
        rows,
        heads,
        page_size,
        width,
        ctas_per_row,
        sms,
        candidates,
        max_width,
        vector_output_pairs,
        kernel.merge_threshold,
        kernel.mxfp4_merge_bits,
        kernel.mxfp4_histogram_count_bits,
        kernel.mxfp4_histogram_bitmap,
        kernel.mxfp4_serial_state_words,
        kernel.state_words_per_group,
        kernel.mxfp4_query_offset_mode,
        kernel.mxfp4_unsigned_candidate_pages,
        tuple(
            (tuple(t.shape), tuple(t.stride()), str(t.dtype))
            for t in (*tensors, active_width, candidate_indices)
        ),
    )
    with torch.cuda.device(device):
        args = []
        for t, d in zip(tensors, dtypes, strict=True):
            alignment = 1
            if t is raw_indices or t is raw_values:
                alignment = 8 if vector_output_pairs else 4
            elif t is pack_v or t is pack_i or t is state:
                alignment = 16
            args.append(_to_kernel_tensor(t, d, assumed_align=alignment))
        args = tuple(args)
        operands = tuple(
            _to_kernel_tensor(t, d, assumed_align=1)
            for t, d in (
                (q_scales, Uint8),
                (active_width, Int32),
                (candidate_indices, Int32),
                (candidate_lengths, Int32),
            )
        )
        operands = (*operands, Int32(width))
        args = (*args, current_cuda_stream(), operands)
        launcher = b12x_compile(
            kernel,
            *args,
            compile_spec=KernelCompileSpec.from_key(
                "attention.indexer.fused_indexer", 13, key
            ),
        )
        _check_mxfp4_cooperative_residency(kernel, launcher, num_rows=rows, num_sms=sms)
        reset_launcher = None
        reset_args = ()
        if kernel.merge_in_kernel:
            reset_args = (
                _to_kernel_tensor(state, Int32, assumed_align=16),
                Int32(rows),
            )
            reset_launcher = b12x_compile(
                _FusedStateReset(
                    rows,
                    kernel.state_words_per_group,
                    _FUSED_COARSE1,
                    _FUSED_STATE_ARRIVAL,
                    contiguous=(kernel.state_words_per_group != _COOP_STATE_WORDS),
                ),
                *reset_args,
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "attention.indexer.mxfp4_state_reset",
                    7,
                    (state.numel(), kernel.state_words_per_group),
                ),
            )
    owners = (
        *tensors,
        active_width,
        candidate_indices,
        candidate_lengths,
        output_indices,
        output_scores,
    )
    prepared = _PreparedFusedMXFP4(
        launcher,
        args,
        (raw_indices, raw_values, pack_v, pack_i, state),
        owners,
        rows,
        reset_launcher,
        reset_args,
    )
    prepared()
    return prepared


def _check(tensor, name, shape, dtype, device):
    if tensor is None or tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {shape}")
    if tensor.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}")
    if tensor.device != device or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous on {device}")


def _quantize_q_mxfp4(
    query: torch.Tensor,
    *,
    q_mxfp4: torch.Tensor,
    q_scales: torch.Tensor,
    launcher,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the prepared query-quantizer launcher into caller-owned buffers."""
    if query.ndim < 2 or query.shape[-1] != 128:
        raise ValueError("query must have shape (...,128)")
    _check(query, "query", query.shape, torch.bfloat16, query.device)
    _check(q_mxfp4, "q_mxfp4", (*query.shape[:-1], 64), torch.uint8, query.device)
    _check(q_scales, "q_scales", (*query.shape[:-1], 4), torch.uint8, query.device)
    rows = query.numel() // 128
    if rows:
        _launch(
            "quantize",
            (False, 64),
            (query, q_mxfp4, q_scales, query),
            (rows, 0, 0),
            launcher=launcher,
        )
    return q_mxfp4, q_scales


def _quantize_write_index_k_mxfp4(
    keys: torch.Tensor,
    *,
    index_k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    page_size: int = 64,
    launcher,
) -> torch.Tensor:
    """Run the prepared paged-key writer against caller-owned physical slots."""
    page_bytes = index_mxfp4_page_bytes(page_size)
    if keys.ndim != 2 or keys.shape[1] != 128:
        raise ValueError("keys must have shape (rows,128)")
    _check(keys, "keys", keys.shape, torch.bfloat16, keys.device)
    _check(slot_mapping, "slot_mapping", (keys.shape[0],), torch.int64, keys.device)
    _check_pool(index_k_cache, page_bytes, keys.device)
    if keys.shape[0]:
        _launch(
            "quantize",
            (True, page_size),
            (keys, index_k_cache, index_k_cache, slot_mapping),
            (keys.shape[0], index_k_cache.shape[0], index_k_cache.stride(0)),
            launcher=launcher,
        )
    return index_k_cache


def _check_pool(pool, page_bytes, device):
    if pool.ndim != 2 or pool.shape[1] != page_bytes or pool.dtype != torch.uint8:
        raise ValueError(f"index_k_cache must be uint8 (pages,{page_bytes})")
    if (
        pool.device != device
        or pool.stride(1) != 1
        or pool.stride(0) < page_bytes
        or pool.stride(0) % 16
        or pool.data_ptr() % 16
    ):
        raise ValueError(
            "index_k_cache must have aligned, nonoverlapping page storage on the plan device"
        )


def bind_mxfp4(
    plan,
    *,
    scratch,
    q_mxfp4,
    q_scales,
    query_weights,
    index_k_cache,
    page_table,
    cache_lengths,
    active_width,
    output_indices,
    output_scores,
    candidate_indices,
    candidate_lengths,
    candidate_output,
    candidate_output_lengths,
    score_width=None,
    request_ids=None,
    query_start_loc=None,
):
    caps = plan.caps
    width_capacity = caps.max_candidates or caps.max_page_table_width * caps.page_size
    if score_width is not None and (
        isinstance(score_width, bool) or not isinstance(score_width, int)
    ):
        raise TypeError("score_width must be an integer")
    score_width = width_capacity if score_width is None else score_width
    if not 0 < score_width <= width_capacity:
        raise ValueError("score_width must be positive and within planned capacity")
    if caps.max_candidates and score_width != caps.max_candidates:
        raise ValueError("candidate scoring retains its planned candidate width")
    if q_mxfp4 is None or q_mxfp4.ndim != 3:
        raise ValueError("MXFP4 recipe requires explicit q_mxfp4 and q_scales")
    rows = q_mxfp4.shape[0]
    if rows <= 0 or rows > caps.max_q_rows:
        raise ValueError("query rows must be positive and within planned capacity")
    _check(q_mxfp4, "q_mxfp4", (rows, caps.num_q_heads, 64), torch.uint8, caps.device)
    _check(q_scales, "q_scales", (rows, caps.num_q_heads, 4), torch.uint8, caps.device)
    if query_weights.ndim == 3 and query_weights.shape[-1] == 1:
        query_weights = query_weights.view(rows, caps.num_q_heads)
    _check(
        query_weights,
        "query_weights",
        (rows, caps.num_q_heads),
        torch.bfloat16,
        caps.device,
    )
    _check_pool(index_k_cache, index_mxfp4_page_bytes(caps.page_size), caps.device)
    if page_table.ndim != 2 or page_table.shape[1] > caps.max_page_table_width:
        raise ValueError("page_table width exceeds planned capacity")
    if (
        page_table.dtype != torch.int32
        or page_table.device != caps.device
        or page_table.stride(1) != 1
    ):
        raise ValueError(
            "page_table must be int32 with unit inner stride on plan device"
        )
    if request_ids is not None and query_start_loc is not None:
        raise ValueError("specify at most one of request_ids or query_start_loc")
    if request_ids is not None:
        _check(request_ids, "request_ids", (rows,), torch.int32, caps.device)
        if page_table.shape[0] < 1:
            raise ValueError("page_table must have at least one request row")
    elif query_start_loc is not None:
        if query_start_loc.ndim != 1 or query_start_loc.shape[0] < 2:
            raise ValueError("query_start_loc must have shape (batch + 1,)")
        _check(
            query_start_loc,
            "query_start_loc",
            query_start_loc.shape,
            torch.int32,
            caps.device,
        )
        if page_table.shape[0] < query_start_loc.shape[0] - 1:
            raise ValueError("page_table rows must cover query_start_loc batch size")
    elif page_table.shape[0] not in (1, rows):
        raise ValueError("page_table must have one shared row or one row per query")
    _check(cache_lengths, "cache_lengths", (rows,), torch.int32, caps.device)
    _check(active_width, "active_width", (1,), torch.int32, caps.device)
    _check(
        output_indices, "output_indices", (rows, caps.topk), torch.int32, caps.device
    )
    if output_scores is not None:
        _check(
            output_scores,
            "output_scores",
            (rows, caps.topk),
            torch.float32,
            caps.device,
        )
    if caps.max_candidates:
        _check(
            candidate_indices,
            "candidate_indices",
            (rows, caps.max_candidates),
            torch.int32,
            caps.device,
        )
        _check(
            candidate_lengths, "candidate_lengths", (rows,), torch.int32, caps.device
        )
    elif candidate_indices is not None or candidate_lengths is not None:
        raise ValueError("candidate inputs require max_candidates in Caps")
    if caps.candidate_topk_blocks:
        _check(
            candidate_output,
            "candidate_output",
            (rows, caps.candidate_topk_blocks * 8),
            torch.int32,
            caps.device,
        )
        _check(
            candidate_output_lengths,
            "candidate_output_lengths",
            (rows,),
            torch.int32,
            caps.device,
        )
    elif candidate_output is not None or candidate_output_lengths is not None:
        raise ValueError("candidate output requires candidate_topk_blocks in Caps")
    runtime = plan.inner.bind(
        scratch=scratch,
        score_width=score_width,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=active_width,
        candidate_indices=candidate_indices,
        candidate_lengths=candidate_lengths,
        candidate_output=candidate_output,
        candidate_output_lengths=candidate_output_lengths,
    )
    return runtime


@dsl_user_op
def _fused_pack_bf16_pair(lo, hi, *, loc=None, ip=None):
    operands = [
        llvm.bitcast(T.i16(), v.ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
        for v in (lo, hi)
    ]
    result = llvm.inline_asm(
        T.i32(),
        operands,
        "mov.b32 $0, {$1, $2};",
        "=r,h,h",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(result)


@dsl_user_op
def _fused_bf16_pair_accumulate(total, packed, *, loc=None, ip=None):
    result = llvm.inline_asm(
        T.f32(),
        [
            Float32(total).ir_value(loc=loc, ip=ip),
            Uint32(packed).ir_value(loc=loc, ip=ip),
        ],
        """{
        .reg .b16 lo, hi;
        .reg .f32 partial;
        mov.b32 {lo, hi}, $2;
        add.rn.f32.bf16 partial, lo, $1;
        add.rn.f32.bf16 $0, hi, partial;
        }""",
        "=f,f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(result)


@dsl_user_op
def _fused_bf16_products_packed(d0, d1, w0, w1, *, fused_relu=False, loc=None, ip=None):
    operands = [Float32(v).ir_value(loc=loc, ip=ip) for v in (d0, d1)]
    operands.extend(
        llvm.bitcast(T.i16(), v.ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
        for v in (w0, w1)
    )
    conversion = (
        "cvt.rn.relu.bf16x2.f32 dots, $2, $1;"
        if fused_relu
        else """cvt.rn.bf16x2.f32 dots, $2, $1;
        mov.b32 zero, 0;
        max.bf16x2 dots, dots, zero;"""
    )
    result = llvm.inline_asm(
        T.i32(),
        operands,
        "{\n.reg .b32 dots, weights, zero;\n"
        + conversion
        + """

        mov.b32 weights, {$3, $4};
        mul.bf16x2 $0, dots, weights;
        }""",
        "=r,f,f,h,h",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(result)


@dsl_user_op
def _fused_bf16_products_word(d0, d1, weights, *, fused_relu=False, loc=None, ip=None):
    operands = [Float32(v).ir_value(loc=loc, ip=ip) for v in (d0, d1)]
    operands.append(Uint32(weights).ir_value(loc=loc, ip=ip))
    conversion = (
        "cvt.rn.relu.bf16x2.f32 dots, $2, $1;"
        if fused_relu
        else """cvt.rn.bf16x2.f32 dots, $2, $1;
        mov.b32 zero, 0;
        max.bf16x2 dots, dots, zero;"""
    )
    result = llvm.inline_asm(
        T.i32(),
        operands,
        "{\n.reg .b32 dots, zero;\n"
        + conversion
        + """

        mul.bf16x2 $0, dots, $3;
        }""",
        "=r,f,f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(result)


@dsl_user_op
def _fused_bf16_pack_weights(w0, w1, *, loc=None, ip=None):
    result = llvm.inline_asm(
        T.i32(),
        [
            llvm.bitcast(T.i16(), v.ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
            for v in (w0, w1)
        ],
        "mov.b32 $0, {$1, $2};",
        "=r,h,h",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(result)


@cute.jit
def _bf16_bits_to_ordered(bits: Uint32) -> Uint32:
    """Bijection from raw 16-bit BF16 pattern to monotonically ordered uint16."""
    neg = (bits & Uint32(0x8000)) != Uint32(0)
    return (
        ((bits ^ Uint32(0xFFFF)) & Uint32(0xFFFF)) if neg else (bits ^ Uint32(0x8000))
    )


@cute.jit
def _smem_red_i32(base: Int32, idx: Int32, val: Int32):
    red_add_shared_i32(base + idx * Int32(4), val)


@cute.jit
def _smem_xadd_i32(base: Int32, idx: Int32, val: Int32) -> Int32:
    return atomic_add_shared_i32(base + idx * Int32(4), val)


@cute.jit
def _smem_st_i32(base: Int32, idx: Int32, val: Int32):
    st_shared_i32(base + idx * Int32(4), val)


@cute.jit
def _smem_ld_i32(base: Int32, idx: Int32) -> Int32:
    return ld_shared_i32(base + idx * Int32(4))


@cute.jit
def _warp_suffix_pivot_256(
    hist_addr: Int32,
    tx: Int32,
    target_k: Int32,
    scalars_addr: Int32,
    record_total: cutlass.Constexpr[bool] = False,
):
    """Single-warp suffix sum over 256 int32 histogram bins to locate pivot & remainder."""
    if tx < Int32(32):
        base = hist_addr + tx * Int32(32)
        c0, c1, c2, c3 = ld_shared_v4_u32(base)
        c4, c5, c6, c7 = ld_shared_v4_u32(base + Int32(16))
        s7 = Int32(c7)
        s6 = s7 + Int32(c6)
        s5 = s6 + Int32(c5)
        s4 = s5 + Int32(c4)
        s3 = s4 + Int32(c3)
        s2 = s3 + Int32(c2)
        s1 = s2 + Int32(c1)
        s0 = s1 + Int32(c0)
        above = s0
        for distance in cutlass.range_constexpr(5):
            other = cute.arch.shuffle_sync_down(above, 1 << distance)
            if tx + Int32(1 << distance) < Int32(32):
                above += other
        above -= s0
        suffix = [
            s0 + above,
            s1 + above,
            s2 + above,
            s3 + above,
            s4 + above,
            s5 + above,
            s6 + above,
            s7 + above,
            above,
        ]
        if cutlass.const_expr(record_total):
            if tx == Int32(0):
                _smem_st_i32(scalars_addr, Int32(3), suffix[0])
        for digit in cutlass.range_constexpr(8):
            if (suffix[digit] >= target_k) & (suffix[digit + 1] < target_k):
                _smem_st_i32(scalars_addr, Int32(1), tx * Int32(8) + Int32(digit))
                _smem_st_i32(scalars_addr, Int32(2), target_k - suffix[digit + 1])


@cute.jit
def _radix_select_u16_to_slots(
    vals_u16,
    base_offset: Int64,
    n_total: Int32,
    topk: cutlass.Constexpr[int],
    tx: Int32,
    hist,
    out_slots,
    scalars,
    threads: cutlass.Constexpr[int] = 512,
    priority_index: Int32 | None = None,
    ids_for_priority=None,
    ids_base: Int64 = Int64(0),
):
    """Select exact top-k valid (> -inf) slots from BF16 raw uint16 values.

    Uses a 4-bank replicated 256-bin histogram (``hist`` needs 1025 int32s) and
    warp-aggregated emits to eliminate SMEM atomic serialization.
    Returns ``(selected_count, cutoff_ordered_u16)``.
    """
    hist_addr = shared_ptr_to_u32(hist.iterator)
    scalars_addr = shared_ptr_to_u32(scalars.iterator)
    lane = tx % Int32(32)
    bank = (tx // Int32(32)) & Int32(3)
    bank_addr = hist_addr + bank * Int32(1024)
    lt_mask = (Uint32(1) << Uint32(lane)) - Uint32(1)

    for z in cutlass.range_constexpr(1024 // threads):
        hist[tx + Int32(z * threads)] = Int32(0)
    if tx == Int32(0):
        hist[Int32(1024)] = Int32(0)
        _smem_st_i32(scalars_addr, Int32(0), Int32(0))
        _smem_st_i32(scalars_addr, Int32(3), Int32(0))
    cute.arch.sync_threads()

    # Round 1: 4-bank histogram on high byte of valid ordered keys (> 0x007F).
    base = Int32(0)
    while base < n_total:
        i = base + tx
        if i < n_total:
            key = _bf16_bits_to_ordered(Uint32(vals_u16[base_offset + Int64(i)]))
            if cutlass.const_expr(priority_index is not None):
                if cutlass.const_expr(ids_for_priority is not None):
                    if Int32(ids_for_priority[ids_base + Int64(i)]) == priority_index:
                        key = Uint32(0xFFFF)
                elif i == priority_index:
                    key = Uint32(0xFFFF)
            if key > Uint32(0x007F):
                _smem_red_i32(bank_addr, Int32(key >> Uint32(8)), Int32(1))
        base += Int32(threads)
    cute.arch.sync_threads()

    if tx < Int32(256):
        hist[tx] = (
            Int32(hist[tx])
            + Int32(hist[Int32(256) + tx])
            + Int32(hist[Int32(512) + tx])
            + Int32(hist[Int32(768) + tx])
        )
    cute.arch.sync_threads()

    _warp_suffix_pivot_256(hist_addr, tx, Int32(topk), scalars_addr, record_total=True)
    cute.arch.sync_threads()

    valid_total = _smem_ld_i32(scalars_addr, Int32(3))
    out_count = Int32(topk)
    cutoff_key = Uint32(0x007F)
    if valid_total <= Int32(topk):
        base = Int32(0)
        while base < n_total:
            i = base + tx
            acc = False
            if i < n_total:
                key = _bf16_bits_to_ordered(Uint32(vals_u16[base_offset + Int64(i)]))
                if cutlass.const_expr(priority_index is not None):
                    if cutlass.const_expr(ids_for_priority is not None):
                        if (
                            Int32(ids_for_priority[ids_base + Int64(i)])
                            == priority_index
                        ):
                            key = Uint32(0xFFFF)
                    elif i == priority_index:
                        key = Uint32(0xFFFF)
                acc = key > Uint32(0x007F)
            mask = cute.arch.vote_ballot_sync(acc)
            wn = Int32(cute.arch.popc(mask))
            wbase = Int32(0)
            if (lane == Int32(0)) & (wn > Int32(0)):
                wbase = _smem_xadd_i32(scalars_addr, Int32(0), wn)
            wbase = cute.arch.shuffle_sync(wbase, Int32(0))
            if acc:
                pos = wbase + Int32(cute.arch.popc(mask & lt_mask))
                if pos < Int32(topk):
                    out_slots[pos] = i
            base += Int32(threads)
        cute.arch.sync_threads()
        out_count = valid_total
    else:
        pivot_hi = _smem_ld_i32(scalars_addr, Int32(1))
        rem_hi = _smem_ld_i32(scalars_addr, Int32(2))
        for z in cutlass.range_constexpr(1024 // threads):
            hist[tx + Int32(z * threads)] = Int32(0)
        cute.arch.sync_threads()

        # Fused Round 1 warp-aggregated emit (hi > pivot_hi) + Round 2 4-bank hist.
        base = Int32(0)
        while base < n_total:
            i = base + tx
            acc_gt = False
            if i < n_total:
                key = _bf16_bits_to_ordered(Uint32(vals_u16[base_offset + Int64(i)]))
                if cutlass.const_expr(priority_index is not None):
                    if cutlass.const_expr(ids_for_priority is not None):
                        if (
                            Int32(ids_for_priority[ids_base + Int64(i)])
                            == priority_index
                        ):
                            key = Uint32(0xFFFF)
                    elif i == priority_index:
                        key = Uint32(0xFFFF)
                if key > Uint32(0x007F):
                    hi = Int32(key >> Uint32(8))
                    if hi > pivot_hi:
                        acc_gt = True
                    elif hi == pivot_hi:
                        _smem_red_i32(bank_addr, Int32(key & Uint32(0xFF)), Int32(1))
            mask = cute.arch.vote_ballot_sync(acc_gt)
            wn = Int32(cute.arch.popc(mask))
            wbase = Int32(0)
            if (lane == Int32(0)) & (wn > Int32(0)):
                wbase = _smem_xadd_i32(scalars_addr, Int32(0), wn)
            wbase = cute.arch.shuffle_sync(wbase, Int32(0))
            if acc_gt:
                pos = wbase + Int32(cute.arch.popc(mask & lt_mask))
                if pos < Int32(topk):
                    out_slots[pos] = i
            base += Int32(threads)
        cute.arch.sync_threads()

        if tx < Int32(256):
            hist[tx] = (
                Int32(hist[tx])
                + Int32(hist[Int32(256) + tx])
                + Int32(hist[Int32(512) + tx])
                + Int32(hist[Int32(768) + tx])
            )
        cute.arch.sync_threads()

        _warp_suffix_pivot_256(hist_addr, tx, rem_hi, scalars_addr, record_total=False)
        cute.arch.sync_threads()

        pivot_lo = _smem_ld_i32(scalars_addr, Int32(1))
        cutoff_key = (Uint32(pivot_hi) << Uint32(8)) | Uint32(pivot_lo)
        # Round 2 warp-aggregated emit (lo > pivot_lo and exact tie count).
        base = Int32(0)
        while base < n_total:
            i = base + tx
            acc_gt = False
            acc_eq = False
            if i < n_total:
                key = _bf16_bits_to_ordered(Uint32(vals_u16[base_offset + Int64(i)]))
                if cutlass.const_expr(priority_index is not None):
                    if cutlass.const_expr(ids_for_priority is not None):
                        if (
                            Int32(ids_for_priority[ids_base + Int64(i)])
                            == priority_index
                        ):
                            key = Uint32(0xFFFF)
                    elif i == priority_index:
                        key = Uint32(0xFFFF)
                if (key > Uint32(0x007F)) & (Int32(key >> Uint32(8)) == pivot_hi):
                    lo = Int32(key & Uint32(0xFF))
                    acc_gt = lo > pivot_lo
                    acc_eq = lo == pivot_lo
            m_gt = cute.arch.vote_ballot_sync(acc_gt)
            n_gt = Int32(cute.arch.popc(m_gt))
            b_gt = Int32(0)
            if (lane == Int32(0)) & (n_gt > Int32(0)):
                b_gt = _smem_xadd_i32(scalars_addr, Int32(0), n_gt)
            b_gt = cute.arch.shuffle_sync(b_gt, Int32(0))
            if acc_gt:
                pos = b_gt + Int32(cute.arch.popc(m_gt & lt_mask))
                if pos < Int32(topk):
                    out_slots[pos] = i
            m_eq = cute.arch.vote_ballot_sync(acc_eq)
            n_eq = Int32(cute.arch.popc(m_eq))
            old_rem = Int32(0)
            if (lane == Int32(0)) & (n_eq > Int32(0)):
                old_rem = _smem_xadd_i32(scalars_addr, Int32(2), -n_eq)
            old_rem = cute.arch.shuffle_sync(old_rem, Int32(0))
            if acc_eq:
                rem_slot = old_rem - Int32(cute.arch.popc(m_eq & lt_mask))
                if rem_slot > Int32(0):
                    out_slots[Int32(topk) - rem_slot] = i
            base += Int32(threads)
        cute.arch.sync_threads()
    return out_count, cutoff_key


@cute.jit
def _trim_smem_u16_512(
    carry_val,
    carry_idx,
    base: Int32,
    count: Int32,
    tx: Int32,
    hist,
    out_slots,
    scalars,
    threads: cutlass.Constexpr[int] = 512,
):
    """Trim an SMEM BF16 carry buffer in-place to top-512 and return (new_count, cutoff)."""
    selected_count, cutoff_key = _radix_select_u16_to_slots(
        carry_val,
        Int64(base),
        count,
        512,
        tx,
        hist,
        out_slots,
        scalars,
        threads=threads,
    )
    rv = Uint16(0xFF80)
    ri = Int32(-1)
    if tx < selected_count:
        src = Int32(out_slots[tx])
        rv = Uint16(carry_val[base + src])
        ri = Int32(carry_idx[base + src])
    cute.arch.sync_threads()
    if tx < selected_count:
        carry_val[base + tx] = rv
        carry_idx[base + tx] = ri
    cute.arch.sync_threads()
    return selected_count, cutoff_key


@cute.jit
def _bitonic_sort_512_u16_to_out(
    out_indices,
    out_values,
    row: Int32,
    ids,
    vals_u16,
    base: Int32,
    count: Int32,
    tx: Int32,
):
    """Sort up to 512 (int32 pos, uint16 bf16) pairs ascending by pos and write outputs."""
    if tx < Int32(512):
        pos = Int32(2147483647)
        val = Uint32(0xFF80)
        if tx < count:
            raw_pos = Int32(ids[base + tx])
            raw_val = Uint32(vals_u16[base + tx])
            if (raw_pos >= Int32(0)) & (raw_val != Uint32(0xFF80)):
                pos = raw_pos
                val = raw_val
        cute.arch.barrier(barrier_id=1, number_of_threads=512)
        for level in cutlass.range_constexpr(1, 10):
            for stage in cutlass.range_constexpr(level):
                stride = 1 << (level - 1 - stage)
                other_pos = Int32(2147483647)
                other_val = Uint32(0xFF80)
                if cutlass.const_expr(stride < 32):
                    other_pos = cute.arch.shuffle_sync_bfly(pos, offset=stride)
                    other_val = cute.arch.shuffle_sync_bfly(val, offset=stride)
                else:
                    ids[base + tx] = pos
                    vals_u16[base + tx] = Uint16(val)
                    cute.arch.barrier(barrier_id=1, number_of_threads=512)
                    partner = tx ^ Int32(stride)
                    other_pos = Int32(ids[base + partner])
                    other_val = Uint32(vals_u16[base + partner])
                    cute.arch.barrier(barrier_id=1, number_of_threads=512)
                ascending = (tx & Int32(1 << level)) == Int32(0)
                lower = (tx & Int32(stride)) == Int32(0)
                take_min = ascending == lower
                if ((pos > other_pos) & take_min) | (
                    (pos < other_pos) & (not take_min)
                ):
                    pos = other_pos
                    val = other_val
        valid = pos != Int32(2147483647)
        out_off = Int64(row) * Int64(512) + Int64(tx)
        out_indices[out_off] = pos if valid else Int32(-1)
        out_values[out_off] = (
            u32_as_f32(val << Uint32(16)) if valid else Float32(-float("inf"))
        )


def qstart_max_groups_host(rows: int, num_requests: int, q_tile: int) -> int:
    """Pure-Python mirror of `_qstart_max_groups` for CPU contract verification."""
    n_req = max(int(num_requests), 0)
    return (int(rows) + (n_req + 2) * (int(q_tile) - 1)) // int(q_tile)


def resolve_qstart_group_host(
    group: int, rows: int, query_start_loc: tuple[int, ...] | list[int], q_tile: int
) -> tuple[int, int, int]:
    """Pure-Python reference for `_resolve_qstart_group_warp` partitioning math."""
    rows = int(rows)
    q_tile = int(q_tile)
    n_req = max(len(query_start_loc) - 1, 0)
    s0 = min(max(int(query_start_loc[0]), 0), rows) if n_req > 0 else 0
    lead_tiles = (s0 + q_tile - 1) // q_tile
    if group < lead_tiles:
        rb = group * q_tile
        return rb, min(rb + q_tile, s0), -1
    acc = lead_tiles
    cur = s0
    for req in range(n_req):
        if cur >= rows:
            break
        nxt = min(max(int(query_start_loc[req + 1]), cur), rows)
        seg_len = nxt - cur
        n_tiles = (seg_len + q_tile - 1) // q_tile
        if group < acc + n_tiles:
            local_tile = group - acc
            rb = cur + local_tile * q_tile
            return rb, min(rb + q_tile, nxt), req
        acc += n_tiles
        cur = nxt
    tail_len = rows - cur
    tail_tiles = (tail_len + q_tile - 1) // q_tile
    if group < acc + tail_tiles:
        local_tile = group - acc
        rb = cur + local_tile * q_tile
        return rb, min(rb + q_tile, rows), -1
    return rows, rows, -1


@cute.jit
def _qstart_max_groups(
    rows: Int32, num_requests: Int32, q_tile: cutlass.Constexpr[int]
) -> Int64:
    """Tight static upper bound on request-aligned q_tile groups covering [0, rows)."""
    n_req = cutlass.max(num_requests, Int32(0))
    return (Int64(rows) + Int64(n_req + Int32(2)) * Int64(q_tile - 1)) // Int64(q_tile)


@cute.jit
def _resolve_qstart_group_warp(
    group: Int32,
    rows: Int32,
    query_start_loc,
    num_requests: Int32,
    q_tile: cutlass.Constexpr[int],
    lane: Int32,
    group_meta,
):
    """Warp-0 coalesced scan mapping CTA group index to `(row_base, row_limit, req_id)`.

    Partitions `[0, rows)` into disjoint contiguous segments:
    1. leading uncovered `[0, s0)` with `req_id = -1`,
    2. each CSR request `r in [0, num_requests)` span `[cur, nxt)` with `req_id = r`,
    3. trailing uncovered/padding `[cur_end, rows)` with `req_id = -1`.
    Excess groups write `(rows, rows, -1)` so callers skip all work cleanly.
    All 32 lanes of warp 0 must execute this function together.
    """
    n_req = cutlass.max(num_requests, Int32(0))
    s0 = Int32(0)
    if n_req > Int32(0):
        raw_s0 = Int32(query_start_loc[0])
        s0 = cutlass.min(cutlass.max(raw_s0, Int32(0)), rows)
    lead_tiles = (s0 + Int32(q_tile - 1)) // Int32(q_tile)
    if group < lead_tiles:
        if lane == Int32(0):
            rb = group * Int32(q_tile)
            group_meta[0] = rb
            group_meta[1] = cutlass.min(rb + Int32(q_tile), s0)
            group_meta[2] = Int32(-1)
    else:
        acc_base = lead_tiles
        cur_base = s0
        found = Int32(0)
        chunk_start = Int32(0)
        while (found == Int32(0)) & (chunk_start < n_req) & (cur_base < rows):
            r = chunk_start + lane
            in_range = r < n_req
            raw_e = Int32(query_start_loc[r + Int32(1)]) if in_range else cur_base
            nxt = cutlass.min(cutlass.max(raw_e, cur_base), rows)
            for delta in cutlass.range_constexpr(5):
                off = 1 << delta
                prev = cute.arch.shuffle_sync_up(nxt, offset=off)
                if lane >= Int32(off):
                    nxt = cutlass.max(nxt, prev)
            prev_nxt = cute.arch.shuffle_sync_up(nxt, offset=1)
            seg_start = cur_base if lane == Int32(0) else prev_nxt
            seg_len = (nxt - seg_start) if in_range else Int32(0)
            n_tiles = (seg_len + Int32(q_tile - 1)) // Int32(q_tile)
            tile_end = n_tiles
            for delta in cutlass.range_constexpr(5):
                off = 1 << delta
                prev_t = cute.arch.shuffle_sync_up(tile_end, offset=off)
                if lane >= Int32(off):
                    tile_end = tile_end + prev_t
            tile_start = tile_end - n_tiles
            chunk_total = cute.arch.shuffle_sync(tile_end, Int32(31))
            if group < acc_base + chunk_total:
                if (
                    in_range
                    & (n_tiles > Int32(0))
                    & (group >= acc_base + tile_start)
                    & (group < acc_base + tile_end)
                ):
                    local_tile = group - (acc_base + tile_start)
                    rb = seg_start + local_tile * Int32(q_tile)
                    group_meta[0] = rb
                    group_meta[1] = cutlass.min(rb + Int32(q_tile), nxt)
                    group_meta[2] = r
                found = Int32(1)
            else:
                acc_base = acc_base + chunk_total
                cur_base = cute.arch.shuffle_sync(nxt, Int32(31))
                chunk_start = chunk_start + Int32(32)
        if (found == Int32(0)) & (lane == Int32(0)):
            tail_len = rows - cur_base
            tail_tiles = (tail_len + Int32(q_tile - 1)) // Int32(q_tile)
            if group < acc_base + tail_tiles:
                local_tile = group - acc_base
                rb = cur_base + local_tile * Int32(q_tile)
                group_meta[0] = rb
                group_meta[1] = cutlass.min(rb + Int32(q_tile), rows)
                group_meta[2] = Int32(-1)
            else:
                group_meta[0] = rows
                group_meta[1] = rows
                group_meta[2] = Int32(-1)


@cute.jit
def _resolve_request_row(
    row: Int32,
    request_meta,
    request_mode: Int32,
    num_requests: Int32,
    page_row_stride: Int64,
) -> Int32:
    """Map query row to a valid page-table row (0=identity, 1=request_ids, 2=query_start_loc) or -1."""
    res = Int32(0) if page_row_stride == Int64(0) else row
    if request_mode == Int32(1):
        raw = Int32(request_meta[row])
        res = raw if (raw >= Int32(0)) & (raw < num_requests) else Int32(-1)
    elif request_mode == Int32(2):
        start0 = Int32(request_meta[0])
        end_total = Int32(request_meta[num_requests])
        if (row < start0) | (row >= end_total):
            res = Int32(-1)
        else:
            lo = Int32(0)
            hi = num_requests
            while lo + Int32(1) < hi:
                mid = (lo + hi) // Int32(2)
                if Int32(request_meta[mid]) <= row:
                    lo = mid
                else:
                    hi = mid
            res = lo
    return res


@dsl_user_op
def _ld_global_cg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cg.s32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_cg_u16(addr: Int64, *, loc=None, ip=None) -> Uint16:
    return Uint16(
        llvm.inline_asm(
            T.i16(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cg.u16 $0, [$1];",
            "=h,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    norm = raw.strip().lower()
    if norm in ("1", "true", "on", "yes"):
        return True
    if norm in ("0", "false", "off", "no"):
        return False
    raise ValueError(f"unrecognized {name} value: {raw!r}")


def dsa_hier_prefilter_enabled() -> bool:
    """Return True when MultiQuery merge filters partitions against cutoff before trimming.

    Guarded by ``B12X_DSA_HIER_PREFILTER`` (default ``"1"``). Filtering
    candidates against ``cutoff`` in registers before checking the 2048-slot
    carry overflow avoids redundant serial ``_trim_smem_u16_512`` calls.
    """
    return _parse_bool_env("B12X_DSA_HIER_PREFILTER", True)


def dsa_mq_merge_split_enabled() -> bool:
    """Return True when MultiQueryFusedMXFP4 uses parallel split-merge for rows <= 64.

    Guarded by ``B12X_DSA_MQ_MERGE_SPLIT`` (default ``"1"``). Splits each row's
    partition merge across ``2..4`` CTAs (``grid=(rows, merge_splits, 1)``) so
    mid-batch decode fills SM120 and cuts merge latency.
    """
    return _parse_bool_env("B12X_DSA_MQ_MERGE_SPLIT", True)


def multiquery_merge_splits(rows: int, ctas: int, sms: int) -> int:
    """Return parallel split-merge CTA count per row in ``{1, 2, 4}`` for dense MultiQuery."""
    rows = int(rows)
    ctas = int(ctas)
    sms = max(1, int(sms))
    if not dsa_mq_merge_split_enabled() or rows < 1 or rows > 64 or ctas < 16:
        return 1
    if rows * 4 <= sms:
        return 4
    if rows * 2 <= sms:
        return 2
    return 1


def multiquery_scratch_shapes(rows: int, ctas: int, *, merge_splits: int = 1) -> dict:
    """Return dtype/shape pairs for bounded multi-query dense MXFP4 scratch."""
    if rows < 1 or ctas < 1:
        raise ValueError("multiquery rows and CTA count must be positive")
    ms = int(merge_splits)
    if ms not in (1, 2, 4):
        raise ValueError(f"multiquery merge_splits must be in (1, 2, 4), got {ms}")
    eff_ms = ms if (ctas > 1 and ms > 1) else 1
    partial_stride = ctas + (eff_ms if eff_ms > 1 else 0)
    count_stride = ctas + (eff_ms + 1 if eff_ms > 1 else 0)
    partial_shape = (rows, partial_stride, 512) if ctas > 1 else (1,)
    count_shape = (rows, count_stride) if ctas > 1 else (1,)
    return {
        "selected_values": (torch.float32, (rows, 512)),
        "partial_indices": (torch.int32, partial_shape),
        "partial_values": (torch.int16, partial_shape),
        "partial_counts": (torch.int32, count_shape),
        "merge_state": (torch.int32, (2,)),
    }


class MultiQueryFusedMXFP4:
    """Request-grouped multi-query MXFP4 dense scorer and exact top-512 selector.

    Groups up to ``q_tile`` queries in one 1024-thread CTA so queries sharing
    physical pages load each 68-byte MXFP4 key once into registers and multiply
    against all grouped queries' staged SMEM heads via ``m16n8k64``.
    """

    def __init__(
        self,
        heads: int,
        page_size: int,
        ctas: int = 1,
        q_tile: int = 8,
        use_pdl: bool = False,
        *,
        prefilter: bool | None = None,
        merge_splits: int = 1,
    ):
        if heads < 1 or heads > 64 or 64 % heads:
            raise ValueError("MXFP4 heads must divide 64")
        if page_size < 8 or page_size % 8:
            raise ValueError("MXFP4 page_size must be a positive multiple of eight")
        if not 1 <= ctas < 2**31:
            raise ValueError("invalid multiquery CTA count")
        if q_tile not in (2, 4, 8):
            raise ValueError("multiquery q_tile must be 2, 4, or 8")
        if int(merge_splits) not in (1, 2, 4):
            raise ValueError(
                f"multiquery merge_splits must be in (1, 2, 4), got {merge_splits}"
            )
        self.heads = int(heads)
        self.page_size = int(page_size)
        self.ctas = int(ctas)
        self.q_tile = int(q_tile)
        self.prefilter = (
            dsa_hier_prefilter_enabled() if prefilter is None else bool(prefilter)
        )
        self.merge_splits_active = (
            int(merge_splits) if (int(merge_splits) > 1 and self.ctas > 1) else 1
        )
        self.partial_stride = self.ctas + (
            self.merge_splits_active if self.merge_splits_active > 1 else 0
        )
        self.count_stride = self.ctas + (
            self.merge_splits_active + 1 if self.merge_splits_active > 1 else 0
        )
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def local(
        self,
        q: cute.Pointer,
        qs: cute.Pointer,
        weights: cute.Pointer,
        pool: cute.Pointer,
        pages: cute.Pointer,
        request_meta: cute.Pointer,
        lengths: cute.Pointer,
        active: cute.Pointer,
        out_indices: cute.Pointer,
        out_values: cute.Pointer,
        partial_indices: cute.Pointer,
        partial_values: cute.Pointer,
        partial_counts: cute.Pointer,
        merge_state: cute.Pointer,
        rows: Int32,
        width: Int32,
        page_width: Int32,
        page_row_stride: Int64,
        pool_stride: Int64,
        pool_pages: Int64,
        request_mode: Int32,
        num_requests: Int32,
        stream: cuda.CUstream,
    ):
        num_groups = (
            _qstart_max_groups(rows, num_requests, self.q_tile)
            if request_mode == Int32(2)
            else (Int64(rows) + Int64(self.q_tile - 1)) // Int64(self.q_tile)
        )
        self.local_kernel(
            _flat(q),
            _flat(qs),
            _flat(weights),
            _flat(pool),
            _flat(pages),
            _flat(request_meta),
            _flat(lengths),
            _flat(active),
            _flat(out_indices),
            _flat(out_values),
            _flat(partial_indices),
            _flat(partial_values),
            _flat(partial_counts),
            _flat(merge_state),
            rows,
            width,
            page_width,
            page_row_stride,
            pool_stride,
            pool_pages,
            request_mode,
            num_requests,
        ).launch(
            grid=(num_groups * Int64(self.ctas), 1, 1),
            block=(1024, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def merge(
        self,
        out_indices: cute.Pointer,
        out_values: cute.Pointer,
        partial_indices: cute.Pointer,
        partial_values: cute.Pointer,
        partial_counts: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.merge_kernel(
            _flat(out_indices),
            _flat(out_values),
            _flat(partial_indices),
            _flat(partial_values),
            _flat(partial_counts),
            rows,
        ).launch(
            grid=(Int64(rows), Int64(self.merge_splits_active), 1),
            block=(1024, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def local_kernel(
        self,
        q,
        qs,
        weights,
        pool,
        pages,
        request_meta,
        lengths,
        active,
        out_indices,
        out_values,
        partial_indices,
        partial_values,
        partial_counts,
        merge_state,
        rows: Int32,
        width: Int32,
        page_width: Int32,
        page_row_stride: Int64,
        pool_stride: Int64,
        pool_pages: Int64,
        request_mode: Int32,
        num_requests: Int32,
    ):
        tx_u, _, _ = cute.arch.thread_idx()
        bx_u, _, _ = cute.arch.block_idx()
        tx = Int32(tx_u)
        block = Int32(bx_u)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        warp = tx // Int32(32)
        lane = tx % Int32(32)
        group = block // Int32(self.ctas)
        partition = block % Int32(self.ctas)

        if (block == Int32(0)) & (tx < Int32(2)):
            merge_state[tx] = Int32(0)
        if cutlass.const_expr(self.merge_splits_active > 1):
            if block == Int32(0):
                z = tx
                while z < rows:
                    partial_counts[
                        Int64(z) * Int64(self.count_stride)
                        + Int64(self.ctas + self.merge_splits_active)
                    ] = Int32(0)
                    z += Int32(1024)

        smem = cutlass.utils.SmemAllocator()
        num_ht = (self.heads + 7) // 8
        weight_pairs_per_row = (self.heads + 1) // 2
        carry_cap = 1152 if (self.q_tile == 8 and self.heads > 32) else 1280
        # Vectorized 128-bit Q layout: [q_tile, num_ht, 32_lanes, 4_kchunks].
        q_smem = smem.allocate_tensor(
            Uint32, cute.make_layout((self.q_tile * num_ht * 128,)), byte_alignment=16
        )
        qs_smem = smem.allocate_tensor(
            Uint32, cute.make_layout((self.q_tile * num_ht * 8,)), byte_alignment=16
        )
        w_smem = smem.allocate_tensor(
            Uint32,
            cute.make_layout((self.q_tile * weight_pairs_per_row,)),
            byte_alignment=16,
        )
        carry_val = smem.allocate_tensor(
            Uint16, cute.make_layout((self.q_tile * carry_cap,)), byte_alignment=16
        )
        carry_idx = smem.allocate_tensor(
            Int32, cute.make_layout((self.q_tile * carry_cap,)), byte_alignment=16
        )
        hist = smem.allocate_tensor(Int32, cute.make_layout((1025,)), byte_alignment=16)
        out_slots = smem.allocate_tensor(
            Int32, cute.make_layout((512,)), byte_alignment=16
        )
        scalars = smem.allocate_tensor(
            Int32, cute.make_layout((4 + 2 * self.q_tile,)), byte_alignment=16
        )
        group_meta = smem.allocate_tensor(
            Int32, cute.make_layout((4,)), byte_alignment=16
        )
        q_extents = smem.allocate_tensor(
            Int32, cute.make_layout((self.q_tile,)), byte_alignment=16
        )
        q_page_rows = smem.allocate_tensor(
            Int32, cute.make_layout((self.q_tile,)), byte_alignment=16
        )
        scalars_addr = shared_ptr_to_u32(scalars.iterator)
        q_smem_addr = shared_ptr_to_u32(q_smem.iterator)

        if warp == Int32(0):
            if request_mode == Int32(2):
                _resolve_qstart_group_warp(
                    group,
                    rows,
                    request_meta,
                    num_requests,
                    self.q_tile,
                    lane,
                    group_meta,
                )
            elif lane == Int32(0):
                r_base = group * Int32(self.q_tile)
                group_meta[0] = r_base
                group_meta[1] = cutlass.min(r_base + Int32(self.q_tile), rows)
                group_meta[2] = Int32(-2)
        cute.arch.sync_threads()
        row_base = Int32(group_meta[0])
        row_limit = Int32(group_meta[1])
        group_prow = Int32(group_meta[2])

        if row_base < row_limit:
            group_rows = row_limit - row_base
            active_val = cutlass.max(Int32(active[0]), Int32(0))
            if tx < Int32(self.q_tile):
                r = row_base + tx
                ext = Int32(0)
                prow = Int32(-1)
                if r < row_limit:
                    vis = cutlass.min(
                        cutlass.max(Int32(lengths[r]), Int32(0)), active_val
                    )
                    ext = cutlass.min(vis, width)
                    prow = (
                        group_prow
                        if request_mode == Int32(2)
                        else _resolve_request_row(
                            r, request_meta, request_mode, num_requests, page_row_stride
                        )
                    )
                q_extents[tx] = ext
                q_page_rows[tx] = prow
                _smem_st_i32(scalars_addr, Int32(4) + tx, Int32(0))
                _smem_st_i32(scalars_addr, Int32(4 + self.q_tile) + tx, Int32(0x007F))

            q_base_aligned = (get_ptr_as_int64(q, Int64(0)) & Int64(3)) == Int64(0)
            total_q_words = group_rows * Int32(num_ht * 128)
            idx = tx
            while idx < total_q_words:
                ql = idx // Int32(num_ht * 128)
                rem = idx - ql * Int32(num_ht * 128)
                ht = rem // Int32(128)
                rem2 = rem - ht * Int32(128)
                l_idx = rem2 // Int32(4)
                kchunk = rem2 - l_idx * Int32(4)
                h = ht * Int32(8) + (l_idx // Int32(4))
                w_in_h = kchunk * Int32(4) + (l_idx % Int32(4))
                r = row_base + ql
                word = Uint32(0)
                if (r < row_limit) & (h < Int32(self.heads)):
                    bbase = (Int64(r) * Int64(self.heads) + Int64(h)) * Int64(
                        64
                    ) + Int64(w_in_h) * Int64(4)
                    if q_base_aligned:
                        word = _packed_word(q, bbase, coherent_loads=self.use_pdl)
                    else:
                        word = (
                            Uint32(q[bbase])
                            | (Uint32(q[bbase + Int64(1)]) << Uint32(8))
                            | (Uint32(q[bbase + Int64(2)]) << Uint32(16))
                            | (Uint32(q[bbase + Int64(3)]) << Uint32(24))
                        )
                q_smem[idx] = word
                idx += Int32(1024)

            qs_base_aligned = (get_ptr_as_int64(qs, Int64(0)) & Int64(3)) == Int64(0)
            total_qs_words = group_rows * Int32(num_ht * 8)
            idx = tx
            while idx < total_qs_words:
                ql = idx // Int32(num_ht * 8)
                h = idx - ql * Int32(num_ht * 8)
                r = row_base + ql
                word = Uint32(0x7F7F7F7F)
                if (r < row_limit) & (h < Int32(self.heads)):
                    sbase = (Int64(r) * Int64(self.heads) + Int64(h)) * Int64(4)
                    if qs_base_aligned:
                        word = _packed_word(qs, sbase, coherent_loads=self.use_pdl)
                    else:
                        word = (
                            Uint32(qs[sbase])
                            | (Uint32(qs[sbase + Int64(1)]) << Uint32(8))
                            | (Uint32(qs[sbase + Int64(2)]) << Uint32(16))
                            | (Uint32(qs[sbase + Int64(3)]) << Uint32(24))
                        )
                qs_smem[idx] = word
                idx += Int32(1024)

            total_w_words = group_rows * Int32(weight_pairs_per_row)
            idx = tx
            while idx < total_w_words:
                ql = idx // Int32(weight_pairs_per_row)
                pair = idx - ql * Int32(weight_pairs_per_row)
                r = row_base + ql
                word = Uint32(0)
                if r < row_limit:
                    w0 = weights[Int64(r) * Int64(self.heads) + Int64(pair * Int32(2))]
                    w1 = BFloat16(0)
                    if cutlass.const_expr(self.heads != 1):
                        w1 = weights[
                            Int64(r) * Int64(self.heads)
                            + Int64(pair * Int32(2) + Int32(1))
                        ]
                    word = _fused_bf16_pack_weights(w0, w1)
                w_smem[idx] = word
                idx += Int32(1024)

            cute.arch.sync_threads()

            max_extent = Int32(0)
            for ql in cutlass.range_constexpr(self.q_tile):
                max_extent = cutlass.max(max_extent, Int32(q_extents[ql]))
            total_tiles16 = (max_extent + Int32(15)) // Int32(16)
            begin = Int32(
                (Int64(total_tiles16) * Int64(partition) // Int64(self.ctas))
                * Int64(16)
            )
            end = Int32(
                cutlass.min(
                    Int64(max_extent),
                    (
                        Int64(total_tiles16)
                        * Int64(partition + Int32(1))
                        // Int64(self.ctas)
                    )
                    * Int64(16),
                )
            )

            byte_off = Int64(lane & Int32(3)) * Int64(4)
            lt_mask = (Uint32(1) << Uint32(lane)) - Uint32(1)
            lane_is_out = (lane & Int32(3)) == Int32(0)
            lane_is_even = (lane & Int32(1)) == Int32(0)
            lane_row = lane >> Int32(2)
            lane_w_off = lane & Int32(3)

            tile = begin
            while tile < end:
                base_col = tile + (warp << Int32(4))
                col0 = base_col + lane_row
                col1 = col0 + Int32(8)
                in_tile0 = col0 < end
                in_tile1 = col1 < end
                pcol0 = base_col // Int32(self.page_size)
                tok0 = col0 % Int32(self.page_size)
                pcol1 = (base_col + Int32(8)) // Int32(self.page_size)
                tok1 = col1 % Int32(self.page_size)

                loaded_p0 = Int32(-2)
                loaded_p1 = Int32(-2)
                last_prow = Int32(-2)
                p0 = Int32(-1)
                p1 = Int32(-1)
                a0_0 = Uint32(0)
                a2_0 = Uint32(0)
                a0_1 = Uint32(0)
                a2_1 = Uint32(0)
                a1_0 = Uint32(0)
                a3_0 = Uint32(0)
                a1_1 = Uint32(0)
                a3_1 = Uint32(0)
                sfa = Uint32(0x7F7F7F7F)

                ql = Int32(0)
                while ql < group_rows:
                    ext_q = Int32(q_extents[ql])
                    if (base_col < ext_q) & (base_col < end):
                        prow_idx = Int32(q_page_rows[ql])
                        if (last_prow == Int32(-2)) | (prow_idx != last_prow):
                            p0 = Int32(-1)
                            p1 = Int32(-1)
                            if prow_idx >= Int32(0):
                                prow = Int64(prow_idx) * page_row_stride
                                if pcol0 < page_width:
                                    raw_p0 = Int32(pages[prow + Int64(pcol0)])
                                    if (raw_p0 >= Int32(0)) & (
                                        Int64(raw_p0) < pool_pages
                                    ):
                                        p0 = raw_p0
                                if cutlass.const_expr(self.page_size % 16 != 0):
                                    p1 = p0
                                    if cutlass.const_expr(self.page_size == 8):
                                        p1 = Int32(-1)
                                        if pcol1 < page_width:
                                            raw_p1 = Int32(pages[prow + Int64(pcol1)])
                                            if (raw_p1 >= Int32(0)) & (
                                                Int64(raw_p1) < pool_pages
                                            ):
                                                p1 = raw_p1
                                    elif pcol1 != pcol0:
                                        p1 = Int32(-1)
                                        if pcol1 < page_width:
                                            raw_p1 = Int32(pages[prow + Int64(pcol1)])
                                            if (raw_p1 >= Int32(0)) & (
                                                Int64(raw_p1) < pool_pages
                                            ):
                                                p1 = raw_p1
                            last_prow = prow_idx

                        if cutlass.const_expr(self.page_size % 16 == 0):
                            p0_valid = p0 >= Int32(0)
                            p1_valid = p0_valid
                            if p0 != loaded_p0:
                                if p0_valid:
                                    k_evict = (
                                        create_l2_evict_first_policy()
                                        if cutlass.const_expr(self.ctas > 1)
                                        else None
                                    )
                                    p0_base = Int64(p0) * pool_stride
                                    kb0 = p0_base + Int64(tok0) * Int64(64) + byte_off
                                    a0_0 = _packed_word(
                                        pool,
                                        kb0,
                                        coherent_loads=self.use_pdl,
                                        evict_policy=k_evict,
                                    )
                                    a2_0 = _packed_word(
                                        pool,
                                        kb0 + Int64(16),
                                        coherent_loads=self.use_pdl,
                                        evict_policy=k_evict,
                                    )
                                    a0_1 = _packed_word(
                                        pool,
                                        kb0 + Int64(32),
                                        coherent_loads=self.use_pdl,
                                        evict_policy=k_evict,
                                    )
                                    a2_1 = _packed_word(
                                        pool,
                                        kb0 + Int64(48),
                                        coherent_loads=self.use_pdl,
                                        evict_policy=k_evict,
                                    )
                                    a1_0 = _packed_word(
                                        pool,
                                        kb0 + Int64(512),
                                        coherent_loads=self.use_pdl,
                                        evict_policy=k_evict,
                                    )
                                    a3_0 = _packed_word(
                                        pool,
                                        kb0 + Int64(528),
                                        coherent_loads=self.use_pdl,
                                        evict_policy=k_evict,
                                    )
                                    a1_1 = _packed_word(
                                        pool,
                                        kb0 + Int64(544),
                                        coherent_loads=self.use_pdl,
                                        evict_policy=k_evict,
                                    )
                                    a3_1 = _packed_word(
                                        pool,
                                        kb0 + Int64(560),
                                        coherent_loads=self.use_pdl,
                                        evict_policy=k_evict,
                                    )
                                    s_tok = tok0 + ((lane & Int32(1)) << Int32(3))
                                    sfa = _packed_word(
                                        pool,
                                        p0_base
                                        + Int64(self.page_size * 64)
                                        + Int64(s_tok) * Int64(4),
                                        coherent_loads=self.use_pdl,
                                        evict_policy=k_evict,
                                    )
                                else:
                                    a0_0 = Uint32(0)
                                    a2_0 = Uint32(0)
                                    a0_1 = Uint32(0)
                                    a2_1 = Uint32(0)
                                    a1_0 = Uint32(0)
                                    a3_0 = Uint32(0)
                                    a1_1 = Uint32(0)
                                    a3_1 = Uint32(0)
                                    sfa = Uint32(0x7F7F7F7F)
                                loaded_p0 = p0
                        else:
                            p0_valid = p0 >= Int32(0)
                            p1_valid = p1 >= Int32(0)
                            if p0 != loaded_p0:
                                if p0_valid:
                                    k_evict = (
                                        create_l2_evict_first_policy()
                                        if cutlass.const_expr(self.ctas > 1)
                                        else None
                                    )
                                    p0_base = Int64(p0) * pool_stride
                                    kb0 = p0_base + Int64(tok0) * Int64(64) + byte_off
                                    a0_0 = _packed_word(
                                        pool,
                                        kb0,
                                        coherent_loads=self.use_pdl,
                                        evict_policy=k_evict,
                                    )
                                    a2_0 = _packed_word(
                                        pool,
                                        kb0 + Int64(16),
                                        coherent_loads=self.use_pdl,
                                        evict_policy=k_evict,
                                    )
                                    a0_1 = _packed_word(
                                        pool,
                                        kb0 + Int64(32),
                                        coherent_loads=self.use_pdl,
                                        evict_policy=k_evict,
                                    )
                                    a2_1 = _packed_word(
                                        pool,
                                        kb0 + Int64(48),
                                        coherent_loads=self.use_pdl,
                                        evict_policy=k_evict,
                                    )
                                    if lane_is_even:
                                        sfa = _packed_word(
                                            pool,
                                            p0_base
                                            + Int64(self.page_size * 64)
                                            + Int64(tok0) * Int64(4),
                                            coherent_loads=self.use_pdl,
                                            evict_policy=k_evict,
                                        )
                                else:
                                    a0_0 = Uint32(0)
                                    a2_0 = Uint32(0)
                                    a0_1 = Uint32(0)
                                    a2_1 = Uint32(0)
                                    if lane_is_even:
                                        sfa = Uint32(0x7F7F7F7F)
                                loaded_p0 = p0
                            if p1 != loaded_p1:
                                if p1_valid:
                                    k_evict1 = (
                                        create_l2_evict_first_policy()
                                        if cutlass.const_expr(self.ctas > 1)
                                        else None
                                    )
                                    p1_base = Int64(p1) * pool_stride
                                    kb1 = p1_base + Int64(tok1) * Int64(64) + byte_off
                                    a1_0 = _packed_word(
                                        pool,
                                        kb1,
                                        coherent_loads=self.use_pdl,
                                        evict_policy=k_evict1,
                                    )
                                    a3_0 = _packed_word(
                                        pool,
                                        kb1 + Int64(16),
                                        coherent_loads=self.use_pdl,
                                        evict_policy=k_evict1,
                                    )
                                    a1_1 = _packed_word(
                                        pool,
                                        kb1 + Int64(32),
                                        coherent_loads=self.use_pdl,
                                        evict_policy=k_evict1,
                                    )
                                    a3_1 = _packed_word(
                                        pool,
                                        kb1 + Int64(48),
                                        coherent_loads=self.use_pdl,
                                        evict_policy=k_evict1,
                                    )
                                    if not lane_is_even:
                                        sfa = _packed_word(
                                            pool,
                                            p1_base
                                            + Int64(self.page_size * 64)
                                            + Int64(tok1) * Int64(4),
                                            coherent_loads=self.use_pdl,
                                            evict_policy=k_evict1,
                                        )
                                else:
                                    a1_0 = Uint32(0)
                                    a3_0 = Uint32(0)
                                    a1_1 = Uint32(0)
                                    a3_1 = Uint32(0)
                                    if not lane_is_even:
                                        sfa = Uint32(0x7F7F7F7F)
                                loaded_p1 = p1

                        tot0 = Float32(0.0)
                        tot1 = Float32(0.0)
                        q_row_ht = ql * Int32(num_ht)
                        for head_tile in cutlass.range(num_ht, unroll=1):
                            ht_idx = q_row_ht + head_tile
                            q_addr = q_smem_addr + Uint32(
                                ((ht_idx << Int32(5)) + lane) << Int32(4)
                            )
                            b0_0, b1_0, b0_1, b1_1 = ld_shared_v4_u32(q_addr)
                            sfb = Uint32(qs_smem[(ht_idx << Int32(3)) + lane_row])
                            d0, d1, d2, d3 = _mxfp4_mma(
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                a0_0,
                                a1_0,
                                a2_0,
                                a3_0,
                                b0_0,
                                b1_0,
                                sfa,
                                sfb,
                                scale_byte_id=0,
                            )
                            d0, d1, d2, d3 = _mxfp4_mma(
                                d0,
                                d1,
                                d2,
                                d3,
                                a0_1,
                                a1_1,
                                a2_1,
                                a3_1,
                                b0_1,
                                b1_1,
                                sfa,
                                sfb,
                                scale_byte_id=2,
                            )
                            w_idx = (head_tile << Int32(2)) + lane_w_off
                            w_word = Uint32(0)
                            if cutlass.const_expr(self.heads >= 8):
                                w_word = Uint32(
                                    w_smem[ql * Int32(weight_pairs_per_row) + w_idx]
                                )
                            elif w_idx < Int32(weight_pairs_per_row):
                                w_word = Uint32(
                                    w_smem[ql * Int32(weight_pairs_per_row) + w_idx]
                                )
                            p_lo = _fused_bf16_products_word(
                                d0, d1, w_word, fused_relu=True
                            )
                            p_hi = _fused_bf16_products_word(
                                d2, d3, w_word, fused_relu=True
                            )
                            for hp in cutlass.range_constexpr(
                                min(4, weight_pairs_per_row)
                            ):
                                if cutlass.const_expr(hp == 0):
                                    pk0, pk1 = p_lo, p_hi
                                else:
                                    pk0 = cute.arch.shuffle_sync_down(p_lo, offset=hp)
                                    pk1 = cute.arch.shuffle_sync_down(p_hi, offset=hp)
                                if cutlass.const_expr(self.heads == 1):
                                    tot0 += u32_as_f32(pk0 << Uint32(16))
                                    tot1 += u32_as_f32(pk1 << Uint32(16))
                                else:
                                    tot0 = _fused_bf16_pair_accumulate(tot0, pk0)
                                    tot1 = _fused_bf16_pair_accumulate(tot1, pk1)

                        v0_ok = lane_is_out & p0_valid & (col0 < ext_q) & in_tile0
                        v1_ok = lane_is_out & p1_valid & (col1 < ext_q) & in_tile1
                        f0 = (
                            Float32(BFloat16(tot0)) if v0_ok else Float32(-float("inf"))
                        )
                        f1 = (
                            Float32(BFloat16(tot1)) if v1_ok else Float32(-float("inf"))
                        )
                        u0 = f32_to_raw_bits(f0) >> Uint32(16)
                        u1 = f32_to_raw_bits(f1) >> Uint32(16)
                        k0 = _bf16_bits_to_ordered(u0)
                        k1 = _bf16_bits_to_ordered(u1)
                        cut_q = Uint32(
                            _smem_ld_i32(scalars_addr, Int32(4 + self.q_tile) + ql)
                        )
                        acc0 = v0_ok & (k0 > cut_q)
                        acc1 = v1_ok & (k1 > cut_q)
                        m0 = cute.arch.vote_ballot_sync(acc0)
                        m1 = cute.arch.vote_ballot_sync(acc1)
                        n0 = Int32(cute.arch.popc(m0))
                        n1 = Int32(cute.arch.popc(m1))
                        wn = n0 + n1
                        if wn > Int32(0):
                            wbase = Int32(0)
                            if lane == Int32(0):
                                wbase = _smem_xadd_i32(scalars_addr, Int32(4) + ql, wn)
                            wbase = cute.arch.shuffle_sync(wbase, Int32(0))
                            cbase = ql * Int32(carry_cap)
                            if acc0:
                                slot = wbase + Int32(cute.arch.popc(m0 & lt_mask))
                                carry_val[cbase + slot] = Uint16(u0)
                                carry_idx[cbase + slot] = col0
                            if acc1:
                                slot = wbase + n0 + Int32(cute.arch.popc(m1 & lt_mask))
                                carry_val[cbase + slot] = Uint16(u1)
                                carry_idx[cbase + slot] = col1
                    ql = ql + Int32(1)

                cute.arch.sync_threads()
                ql = Int32(0)
                while ql < group_rows:
                    cnt = _smem_ld_i32(scalars_addr, Int32(4) + ql)
                    if cnt > Int32(carry_cap - 512):
                        new_cnt, new_cut = _trim_smem_u16_512(
                            carry_val,
                            carry_idx,
                            ql * Int32(carry_cap),
                            cnt,
                            tx,
                            hist,
                            out_slots,
                            scalars,
                            threads=1024,
                        )
                        if tx == Int32(0):
                            _smem_st_i32(scalars_addr, Int32(4) + ql, new_cnt)
                            _smem_st_i32(
                                scalars_addr,
                                Int32(4 + self.q_tile) + ql,
                                Int32(new_cut),
                            )
                        cute.arch.sync_threads()
                    ql = ql + Int32(1)
                cute.arch.sync_threads()
                tile += Int32(512)

            ql = Int32(0)
            while ql < group_rows:
                r = row_base + ql
                if r < row_limit:
                    cnt = _smem_ld_i32(scalars_addr, Int32(4) + ql)
                    if cnt > Int32(512):
                        cnt, _ = _trim_smem_u16_512(
                            carry_val,
                            carry_idx,
                            ql * Int32(carry_cap),
                            cnt,
                            tx,
                            hist,
                            out_slots,
                            scalars,
                            threads=1024,
                        )
                    if cutlass.const_expr(self.ctas > 1):
                        pbase = (
                            Int64(r) * Int64(self.partial_stride) + Int64(partition)
                        ) * Int64(512)
                        if tx < cnt:
                            partial_values[pbase + Int64(tx)] = Uint16(
                                carry_val[ql * Int32(carry_cap) + tx]
                            )
                            partial_indices[pbase + Int64(tx)] = Int32(
                                carry_idx[ql * Int32(carry_cap) + tx]
                            )
                        if tx == Int32(0):
                            partial_counts[
                                Int64(r) * Int64(self.count_stride) + Int64(partition)
                            ] = cnt
                    else:
                        _bitonic_sort_512_u16_to_out(
                            out_indices,
                            out_values,
                            r,
                            carry_idx,
                            carry_val,
                            ql * Int32(carry_cap),
                            cnt,
                            tx,
                        )
                        cute.arch.sync_threads()
                ql = ql + Int32(1)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _merge_partition_range(
        self,
        partial_indices,
        partial_values,
        partial_counts,
        carry_val,
        carry_idx,
        hist,
        out_slots,
        scalars,
        scalars_addr: Uint32,
        row: Int32,
        p_start: Int32,
        p_end: Int32,
        tx: Int32,
        lane: Int32,
        lt_mask: Uint32,
    ) -> Int32:
        if tx == Int32(0):
            _smem_st_i32(scalars_addr, Int32(4), Int32(0))
            if cutlass.const_expr(self.prefilter):
                _smem_st_i32(scalars_addr, Int32(5), Int32(0))
                _smem_st_i32(scalars_addr, Int32(6), Int32(0))
                _smem_st_i32(scalars_addr, Int32(7), Int32(0))
        cute.arch.sync_threads()

        cutoff = Uint32(0x007F)
        half = tx >> Int32(9)
        t512 = tx & Int32(511)
        on = Int32(0)
        acc_slot = Int32(5)
        n_parts = cutlass.max(Int32(0), p_end - p_start)
        num_pairs = (n_parts + Int32(1)) // Int32(2)
        pair = Int32(0)
        while pair < num_pairs:
            part0 = p_start + pair * Int32(2)
            part1 = part0 + Int32(1)
            cnt0 = Int32(
                partial_counts[Int64(row) * Int64(self.count_stride) + Int64(part0)]
            )
            cnt1 = Int32(0)
            if part1 < p_end:
                cnt1 = Int32(
                    partial_counts[Int64(row) * Int64(self.count_stride) + Int64(part1)]
                )
            if cnt0 + cnt1 > Int32(0):
                if cutlass.const_expr(self.prefilter):
                    next_acc_slot = (
                        acc_slot + Int32(1) if acc_slot < Int32(7) else Int32(5)
                    )
                    my_part = part0 + half
                    my_cnt = cnt0 if half == Int32(0) else cnt1
                    u = Uint32(0xFF80)
                    idx_v = Int32(-1)
                    acc = cutlass.Boolean(False)
                    if t512 < my_cnt:
                        pbase = (
                            Int64(row) * Int64(self.partial_stride) + Int64(my_part)
                        ) * Int64(512)
                        u = Uint32(partial_values[pbase + Int64(t512)])
                        idx_v = Int32(partial_indices[pbase + Int64(t512)])
                        acc = _bf16_bits_to_ordered(u) > cutoff
                    mask = cute.arch.vote_ballot_sync(acc)
                    wn = Int32(cute.arch.popc(mask))
                    rel_base = Int32(0)
                    if (lane == Int32(0)) & (wn > Int32(0)):
                        rel_base = _smem_xadd_i32(scalars_addr, acc_slot, wn)
                    rel_base = cute.arch.shuffle_sync(rel_base, Int32(0))
                    if tx == Int32(0):
                        _smem_st_i32(scalars_addr, next_acc_slot, Int32(0))
                    cute.arch.sync_threads()
                    accepted = _smem_ld_i32(scalars_addr, acc_slot)
                    acc_slot = next_acc_slot
                    if accepted > Int32(0):
                        if on + accepted > Int32(2048):
                            on, cutoff = _trim_smem_u16_512(
                                carry_val,
                                carry_idx,
                                Int32(0),
                                on,
                                tx,
                                hist,
                                out_slots,
                                scalars,
                                threads=1024,
                            )
                            if tx == Int32(0):
                                _smem_st_i32(scalars_addr, Int32(4), on)
                            cute.arch.sync_threads()
                            acc2 = acc & (_bf16_bits_to_ordered(u) > cutoff)
                            mask2 = cute.arch.vote_ballot_sync(acc2)
                            wn2 = Int32(cute.arch.popc(mask2))
                            if wn2 > Int32(0):
                                wbase = Int32(0)
                                if lane == Int32(0):
                                    wbase = _smem_xadd_i32(scalars_addr, Int32(4), wn2)
                                wbase = cute.arch.shuffle_sync(wbase, Int32(0))
                                if acc2:
                                    slot = wbase + Int32(
                                        cute.arch.popc(mask2 & lt_mask)
                                    )
                                    carry_val[slot] = Uint16(u)
                                    carry_idx[slot] = idx_v
                            cute.arch.sync_threads()
                            on = _smem_ld_i32(scalars_addr, Int32(4))
                        else:
                            if acc:
                                slot = (
                                    on
                                    + rel_base
                                    + Int32(cute.arch.popc(mask & lt_mask))
                                )
                                carry_val[slot] = Uint16(u)
                                carry_idx[slot] = idx_v
                            on = on + accepted
                else:
                    on = _smem_ld_i32(scalars_addr, Int32(4))
                    if on + cnt0 + cnt1 > Int32(2048):
                        on, cutoff = _trim_smem_u16_512(
                            carry_val,
                            carry_idx,
                            Int32(0),
                            on,
                            tx,
                            hist,
                            out_slots,
                            scalars,
                            threads=1024,
                        )
                        if tx == Int32(0):
                            _smem_st_i32(scalars_addr, Int32(4), on)
                    cute.arch.sync_threads()
                    my_part = part0 + half
                    my_cnt = cnt0 if half == Int32(0) else cnt1
                    u = Uint32(0xFF80)
                    idx_v = Int32(-1)
                    acc = False
                    if t512 < my_cnt:
                        pbase = (
                            Int64(row) * Int64(self.partial_stride) + Int64(my_part)
                        ) * Int64(512)
                        u = Uint32(partial_values[pbase + Int64(t512)])
                        idx_v = Int32(partial_indices[pbase + Int64(t512)])
                        acc = _bf16_bits_to_ordered(u) > cutoff
                    mask = cute.arch.vote_ballot_sync(acc)
                    wn = Int32(cute.arch.popc(mask))
                    if wn > Int32(0):
                        wbase = Int32(0)
                        if lane == Int32(0):
                            wbase = _smem_xadd_i32(scalars_addr, Int32(4), wn)
                        wbase = cute.arch.shuffle_sync(wbase, Int32(0))
                        if acc:
                            slot = wbase + Int32(cute.arch.popc(mask & lt_mask))
                            carry_val[slot] = Uint16(u)
                            carry_idx[slot] = idx_v
                    cute.arch.sync_threads()
            pair += Int32(1)

        if cutlass.const_expr(self.prefilter):
            cute.arch.sync_threads()
        else:
            on = _smem_ld_i32(scalars_addr, Int32(4))
        if on > Int32(512):
            on, _ = _trim_smem_u16_512(
                carry_val,
                carry_idx,
                Int32(0),
                on,
                tx,
                hist,
                out_slots,
                scalars,
                threads=1024,
            )
        return on

    @cute.kernel
    def merge_kernel(
        self,
        out_indices,
        out_values,
        partial_indices,
        partial_values,
        partial_counts,
        rows: Int32,
    ):
        tx_u, _, _ = cute.arch.thread_idx()
        bx_u, by_u, _ = cute.arch.block_idx()
        tx = Int32(tx_u)
        row = Int32(bx_u)
        by = Int32(by_u)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        lane = tx % Int32(32)
        lt_mask = (Uint32(1) << Uint32(lane)) - Uint32(1)

        smem = cutlass.utils.SmemAllocator()
        carry_val = smem.allocate_tensor(
            Uint16, cute.make_layout((2048,)), byte_alignment=16
        )
        carry_idx = smem.allocate_tensor(
            Int32, cute.make_layout((2048,)), byte_alignment=16
        )
        hist = smem.allocate_tensor(Int32, cute.make_layout((1025,)), byte_alignment=16)
        out_slots = smem.allocate_tensor(
            Int32, cute.make_layout((512,)), byte_alignment=16
        )
        scalars = smem.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)
        scalars_addr = shared_ptr_to_u32(scalars.iterator)

        eff_ctas = Int32(self.ctas)
        if cutlass.const_expr(self.merge_splits_active == 1):
            on = self._merge_partition_range(
                partial_indices,
                partial_values,
                partial_counts,
                carry_val,
                carry_idx,
                hist,
                out_slots,
                scalars,
                scalars_addr,
                row,
                Int32(0),
                eff_ctas,
                tx,
                lane,
                lt_mask,
            )
            _bitonic_sort_512_u16_to_out(
                out_indices, out_values, row, carry_idx, carry_val, Int32(0), on, tx
            )
        else:
            p_start = (eff_ctas * by) // Int32(self.merge_splits_active)
            p_end = (eff_ctas * (by + Int32(1))) // Int32(self.merge_splits_active)
            sub_n = self._merge_partition_range(
                partial_indices,
                partial_values,
                partial_counts,
                carry_val,
                carry_idx,
                hist,
                out_slots,
                scalars,
                scalars_addr,
                row,
                p_start,
                p_end,
                tx,
                lane,
                lt_mask,
            )
            dst_slot = Int32(self.ctas) + by
            pbase = (Int64(row) * Int64(self.partial_stride) + Int64(dst_slot)) * Int64(
                512
            )
            if tx < sub_n:
                partial_values[pbase + Int64(tx)] = Uint16(carry_val[tx])
                partial_indices[pbase + Int64(tx)] = Int32(carry_idx[tx])
            if tx == Int32(0):
                partial_counts[
                    Int64(row) * Int64(self.count_stride) + Int64(dst_slot)
                ] = sub_n
            threadfence()
            cute.arch.sync_threads()
            counter_idx = Int64(row) * Int64(self.count_stride) + Int64(
                self.ctas + self.merge_splits_active
            )
            if tx == Int32(0):
                counter_addr = get_ptr_as_int64(partial_counts, counter_idx)
                arrived = atomic_add_global_i32(counter_addr, Int32(1)) + Int32(1)
                _smem_st_i32(scalars_addr, Int32(0), arrived)
            cute.arch.sync_threads()
            if _smem_ld_i32(scalars_addr, Int32(0)) == Int32(self.merge_splits_active):
                threadfence()
                if tx == Int32(0):
                    partial_counts[counter_idx] = Int32(0)
                # Direct L2-coherent (.cg) gather of 2 or 4 sub-merger outputs
                # (total <= 4 * 512 = 2048 = carry_val capacity).
                c_row_base = Int64(row) * Int64(self.count_stride) + Int64(self.ctas)
                total_n = Int32(0)
                for sp in cutlass.range_constexpr(self.merge_splits_active):
                    c_addr = get_ptr_as_int64(partial_counts, c_row_base + Int64(sp))
                    c_sp = _ld_global_cg_i32(c_addr)
                    if tx < c_sp:
                        src_off = (
                            Int64(row) * Int64(self.partial_stride)
                            + Int64(self.ctas + sp)
                        ) * Int64(512) + Int64(tx)
                        v_addr = get_ptr_as_int64(partial_values, src_off)
                        i_addr = get_ptr_as_int64(partial_indices, src_off)
                        carry_val[total_n + tx] = _ld_global_cg_u16(v_addr)
                        carry_idx[total_n + tx] = _ld_global_cg_i32(i_addr)
                    total_n += c_sp
                cute.arch.sync_threads()
                if total_n > Int32(512):
                    total_n, _ = _trim_smem_u16_512(
                        carry_val,
                        carry_idx,
                        Int32(0),
                        total_n,
                        tx,
                        hist,
                        out_slots,
                        scalars,
                        threads=1024,
                    )
                _bitonic_sort_512_u16_to_out(
                    out_indices,
                    out_values,
                    row,
                    carry_idx,
                    carry_val,
                    Int32(0),
                    total_n,
                    tx,
                )
