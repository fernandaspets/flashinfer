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
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.intrinsics.conversion import (
    cvt_e2m1x8_f32,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.packed import f32_to_raw_bits
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_cs_v4_u32,
    ld_global_nc_u32,
    ld_global_nc_v4_u32,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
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
        self.kernel(
            _flat(x),
            _flat(q),
            _flat(scales),
            _flat(slots),
            rows,
            pool_pages,
            page_stride,
        ).launch(
            grid=((rows + 15) // 16, 1, 1),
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
        tx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        # 4 lanes per 32-element MXFP4 group -> 16 lanes (4 groups) per row,
        # 2 rows per warp, 16 rows per 256-thread CTA.
        group = Int32(bx) * Int32(64) + Int32(tx) // Int32(4)
        row = group // Int32(4)
        g_in_row = group % Int32(4)
        sublane = Int32(tx) % Int32(4)
        lane = Int32(tx) % Int32(32)
        in_bounds = row < rows

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        v0 = Float32(0.0)
        v1 = Float32(0.0)
        v2 = Float32(0.0)
        v3 = Float32(0.0)
        v4 = Float32(0.0)
        v5 = Float32(0.0)
        v6 = Float32(0.0)
        v7 = Float32(0.0)
        if in_bounds:
            w0, w1, w2, w3 = ld_global_nc_v4_u32(
                get_ptr_as_int64(
                    x, Int64(group) * Int64(32) + Int64(sublane) * Int64(8)
                )
            )
            v0 = u32_as_f32(w0 << Uint32(16))
            v1 = u32_as_f32(w0 & Uint32(0xFFFF0000))
            v2 = u32_as_f32(w1 << Uint32(16))
            v3 = u32_as_f32(w1 & Uint32(0xFFFF0000))
            v4 = u32_as_f32(w2 << Uint32(16))
            v5 = u32_as_f32(w2 & Uint32(0xFFFF0000))
            v6 = u32_as_f32(w3 << Uint32(16))
            v7 = u32_as_f32(w3 & Uint32(0xFFFF0000))

        # Keep all warp shuffles outside `if in_bounds:` so odd row counts stay
        # warp-uniform and deadlock-free under full-mask shfl.sync.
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
        inv_sf = ue8m0_to_output_scale(sf)
        packed = cvt_e2m1x8_f32(
            v0 * inv_sf,
            v1 * inv_sf,
            v2 * inv_sf,
            v3 * inv_sf,
            v4 * inv_sf,
            v5 * inv_sf,
            v6 * inv_sf,
            v7 * inv_sf,
        )

        row_base_lane = (lane // Int32(16)) * Int32(16)
        sf1 = cute.arch.shuffle_sync(sf, row_base_lane + Int32(4))
        sf2 = cute.arch.shuffle_sync(sf, row_base_lane + Int32(8))
        sf3 = cute.arch.shuffle_sync(sf, row_base_lane + Int32(12))

        if in_bounds:
            data_base = Int64(row) * Int64(64)
            scale_base = Int64(row) * Int64(4)
            valid = True
            if cutlass.const_expr(self.paged):
                slot = Int64(slots[row])
                page = slot // Int64(self.page_size)
                token = slot % Int64(self.page_size)
                valid = slot >= Int64(0) and page < pool_pages
                data_base = page * page_stride + token * Int64(64)
                scale_base = (
                    page * page_stride + Int64(self.page_size * 64) + token * Int64(4)
                )
            if valid:
                st_global_u32(
                    get_ptr_as_int64(
                        q,
                        data_base
                        + Int64(g_in_row) * Int64(16)
                        + Int64(sublane) * Int64(4),
                    ),
                    packed,
                )
                if lane % Int32(16) == Int32(0):
                    sf_word = (
                        (sf & Uint32(0xFF))
                        | ((sf1 & Uint32(0xFF)) << Uint32(8))
                        | ((sf2 & Uint32(0xFF)) << Uint32(16))
                        | ((sf3 & Uint32(0xFF)) << Uint32(24))
                    )
                    st_global_u32(get_ptr_as_int64(scales, scale_base), sf_word)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class _QuantizeWithRope:
    """Fused tail-64 interleaved Q-RoPE + MXFP4 (E2M1 + UE8M0) query quantizer.

    For groups 2 and 3 (dimensions 64..127), applies interleaved-pair RoPE using
    ``angles`` packed as ``[cos(:32), sin(:32)]`` per token, rounds rotated
    elements to BF16, then quantizes all 4 groups (32 elems each) to MXFP4.
    """

    def __init__(self, use_pdl: bool = False):
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        q: cute.Pointer,
        scales: cute.Pointer,
        angles: cute.Pointer,
        rows: Int32,
        heads: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            _flat(x),
            _flat(q),
            _flat(scales),
            _flat(angles),
            rows,
            heads,
        ).launch(
            grid=((rows + 15) // 16, 1, 1),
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
        angles: cute.Tensor,
        rows: Int32,
        heads: Int32,
    ):
        tx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        group = Int32(bx) * Int32(64) + Int32(tx) // Int32(4)
        row = group // Int32(4)
        g_in_row = group % Int32(4)
        sublane = Int32(tx) % Int32(4)
        lane = Int32(tx) % Int32(32)
        in_bounds = row < rows

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        v0 = Float32(0.0)
        v1 = Float32(0.0)
        v2 = Float32(0.0)
        v3 = Float32(0.0)
        v4 = Float32(0.0)
        v5 = Float32(0.0)
        v6 = Float32(0.0)
        v7 = Float32(0.0)
        if in_bounds:
            w0, w1, w2, w3 = ld_global_nc_v4_u32(
                get_ptr_as_int64(
                    x, Int64(group) * Int64(32) + Int64(sublane) * Int64(8)
                )
            )
            v0 = u32_as_f32(w0 << Uint32(16))
            v1 = u32_as_f32(w0 & Uint32(0xFFFF0000))
            v2 = u32_as_f32(w1 << Uint32(16))
            v3 = u32_as_f32(w1 & Uint32(0xFFFF0000))
            v4 = u32_as_f32(w2 << Uint32(16))
            v5 = u32_as_f32(w2 & Uint32(0xFFFF0000))
            v6 = u32_as_f32(w3 << Uint32(16))
            v7 = u32_as_f32(w3 & Uint32(0xFFFF0000))
            if g_in_row >= Int32(2):
                tok = row // heads
                pair_off = (g_in_row - Int32(2)) * Int32(16) + sublane * Int32(4)
                cos_base = Int64(tok) * Int64(64) + Int64(pair_off)
                sin_base = cos_base + Int64(32)
                cw0, cw1, cw2, cw3 = ld_global_nc_v4_u32(
                    get_ptr_as_int64(angles, cos_base)
                )
                sw0, sw1, sw2, sw3 = ld_global_nc_v4_u32(
                    get_ptr_as_int64(angles, sin_base)
                )
                c0, c1, c2, c3 = (
                    u32_as_f32(cw0),
                    u32_as_f32(cw1),
                    u32_as_f32(cw2),
                    u32_as_f32(cw3),
                )
                s0, s1, s2, s3 = (
                    u32_as_f32(sw0),
                    u32_as_f32(sw1),
                    u32_as_f32(sw2),
                    u32_as_f32(sw3),
                )
                r0 = Float32(BFloat16(v0 * c0 - v1 * s0))
                r1 = Float32(BFloat16(v0 * s0 + v1 * c0))
                r2 = Float32(BFloat16(v2 * c1 - v3 * s1))
                r3 = Float32(BFloat16(v2 * s1 + v3 * c1))
                r4 = Float32(BFloat16(v4 * c2 - v5 * s2))
                r5 = Float32(BFloat16(v4 * s2 + v5 * c2))
                r6 = Float32(BFloat16(v6 * c3 - v7 * s3))
                r7 = Float32(BFloat16(v6 * s3 + v7 * c3))
                v0, v1, v2, v3, v4, v5, v6, v7 = r0, r1, r2, r3, r4, r5, r6, r7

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
        inv_sf = ue8m0_to_output_scale(sf)
        packed = cvt_e2m1x8_f32(
            v0 * inv_sf,
            v1 * inv_sf,
            v2 * inv_sf,
            v3 * inv_sf,
            v4 * inv_sf,
            v5 * inv_sf,
            v6 * inv_sf,
            v7 * inv_sf,
        )

        row_base_lane = (lane // Int32(16)) * Int32(16)
        sf1 = cute.arch.shuffle_sync(sf, row_base_lane + Int32(4))
        sf2 = cute.arch.shuffle_sync(sf, row_base_lane + Int32(8))
        sf3 = cute.arch.shuffle_sync(sf, row_base_lane + Int32(12))

        if in_bounds:
            data_base = Int64(row) * Int64(64)
            scale_base = Int64(row) * Int64(4)
            st_global_u32(
                get_ptr_as_int64(
                    q,
                    data_base + Int64(g_in_row) * Int64(16) + Int64(sublane) * Int64(4),
                ),
                packed,
            )
            if lane % Int32(16) == Int32(0):
                sf_word = (
                    (sf & Uint32(0xFF))
                    | ((sf1 & Uint32(0xFF)) << Uint32(8))
                    | ((sf2 & Uint32(0xFF)) << Uint32(16))
                    | ((sf3 & Uint32(0xFF)) << Uint32(24))
                )
                st_global_u32(get_ptr_as_int64(scales, scale_base), sf_word)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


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
def _packed_word(data: cute.Tensor, offset: Int64):
    return ld_global_nc_u32(get_ptr_as_int64(data, offset))


@cute.jit
def _ld_k_token_v4_raw(
    tok_ptr: Int64,
    lane: Int32,
    evict_first=False,
):
    """Issue a single coalesced 128-bit v4.u32 K-token load without warp shuffle."""
    addr = tok_ptr + Int64((lane & Int32(3)) << Int32(4))
    if cutlass.const_expr(isinstance(evict_first, bool)):
        if cutlass.const_expr(evict_first):
            return ld_global_cs_v4_u32(addr)
        return ld_global_nc_v4_u32(addr)
    r0 = Uint32(0)
    r1 = Uint32(0)
    r2 = Uint32(0)
    r3 = Uint32(0)
    if evict_first:
        r0, r1, r2, r3 = ld_global_cs_v4_u32(addr)
    else:
        r0, r1, r2, r3 = ld_global_nc_v4_u32(addr)
    return r0, r1, r2, r3


@cute.jit
def _transpose_k_token_v4(
    r0: Uint32,
    r1: Uint32,
    r2: Uint32,
    r3: Uint32,
    lane: Int32,
):
    """Warp-uniform 4-lane butterfly transpose of a 64-byte MXFP4 K-token."""
    k1 = (lane & Int32(1)) != Int32(0)
    t0 = r0 if k1 else r1
    t1 = r2 if k1 else r3
    p0 = cute.arch.shuffle_sync_bfly(t0, offset=1)
    p1 = cute.arch.shuffle_sync_bfly(t1, offset=1)
    u0 = p0 if k1 else r0
    u1 = r1 if k1 else p0
    u2 = p1 if k1 else r2
    u3 = r3 if k1 else p1
    k2 = (lane & Int32(2)) != Int32(0)
    s0 = u0 if k2 else u2
    s1 = u1 if k2 else u3
    q0 = cute.arch.shuffle_sync_bfly(s0, offset=2)
    q1 = cute.arch.shuffle_sync_bfly(s1, offset=2)
    a0 = q0 if k2 else u0
    a2 = q1 if k2 else u1
    a1 = u2 if k2 else q0
    a3 = u3 if k2 else q1
    return a0, a2, a1, a3


@cute.jit
def _load_k_token_v4(
    tok_ptr: Int64,
    lane: Int32,
    evict_first=False,
):
    """Load 64-byte MXFP4 token via coalesced 128-bit v4.u32 + 4-lane transpose.

    When ``evict_first`` is True (runtime extent > 16384), uses streaming
    ``ld.global.cs.v4.u32`` to avoid thrashing L2 during long-context scans.
    """
    r0, r1, r2, r3 = _ld_k_token_v4_raw(tok_ptr, lane, evict_first)
    return _transpose_k_token_v4(r0, r1, r2, r3, lane)


@cute.jit
def _load_k_token_v4_predicated(
    tok_ptr: Int64,
    valid,
    lane: Int32,
    evict_first=False,
):
    """Predicated 128-bit v4.u32 K-token load with warp-uniform 4-lane transpose.

    Unlike ``_load_k_token_v4``, guards only the global load on ``valid`` while
    all 32 lanes unconditionally participate in the butterfly shuffles so partial
    tail tiles and mixed-validity candidate tiles stay 100% warp-uniform.
    """
    r0, r1, r2, r3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
    if valid:
        addr = tok_ptr + Int64((lane & Int32(3)) << Int32(4))
        if cutlass.const_expr(isinstance(evict_first, bool)):
            if cutlass.const_expr(evict_first):
                r0, r1, r2, r3 = ld_global_cs_v4_u32(addr)
            else:
                r0, r1, r2, r3 = ld_global_nc_v4_u32(addr)
        else:
            if evict_first:
                r0, r1, r2, r3 = ld_global_cs_v4_u32(addr)
            else:
                r0, r1, r2, r3 = ld_global_nc_v4_u32(addr)
    k1 = (lane & Int32(1)) != Int32(0)
    t0 = r0 if k1 else r1
    t1 = r2 if k1 else r3
    p0 = cute.arch.shuffle_sync_bfly(t0, offset=1)
    p1 = cute.arch.shuffle_sync_bfly(t1, offset=1)
    u0 = p0 if k1 else r0
    u1 = r1 if k1 else p0
    u2 = p1 if k1 else r2
    u3 = r3 if k1 else p1
    k2 = (lane & Int32(2)) != Int32(0)
    s0 = u0 if k2 else u2
    s1 = u1 if k2 else u3
    q0 = cute.arch.shuffle_sync_bfly(s0, offset=2)
    q1 = cute.arch.shuffle_sync_bfly(s1, offset=2)
    a0 = q0 if k2 else u0
    a2 = q1 if k2 else u1
    a1 = u2 if k2 else q0
    a3 = u3 if k2 else q1
    return a0, a2, a1, a3


@cute.jit
def _scale_pair(data: cute.Tensor, offset: Int64):
    return Uint32(data[offset]) | (Uint32(data[offset + Int64(1)]) << Uint32(8))


@cute.jit
def _fused_qword(data: cute.Tensor, offset: Int64, aligned_q: cutlass.Constexpr[bool]):
    if cutlass.const_expr(aligned_q):
        return _packed_word(data, offset)
    return _scale_pair(data, offset) | (
        _scale_pair(data, offset + Int64(2)) << Uint32(16)
    )


def dsa_cand_fast_lookup_enabled() -> bool:
    """SM120 default ON: warp-uniform page-table dedup + overlapped scale shuffle in candidate scoring."""
    return True


class _TensorCorePagedScore:
    """Packed MXFP4 tile arithmetic with distinct BF16 rounding boundaries."""

    def __init__(
        self,
        heads: int,
        candidates: bool,
        page_size: int,
        *,
        cand_fast_lookup: bool | None = None,
    ):
        self.heads = heads
        self.candidates = candidates
        self.page_size = page_size
        self.cand_fast_lookup = bool(
            candidates
            and (
                dsa_cand_fast_lookup_enabled()
                if cand_fast_lookup is None
                else cand_fast_lookup
            )
        )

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
        visible_limit: Int32 | None = None,
        q_smem_addr: Uint32 | None = None,
        qs_smem: cute.Tensor | None = None,
        w_smem: cute.Tensor | None = None,
        specialize_pool_vec_aligned: cutlass.Constexpr[bool] = False,
        aligned_tile_start: cutlass.Constexpr[bool] = False,
    ):
        tx, _, _ = cute.arch.thread_idx()
        _, row, _ = cute.arch.block_idx()
        if cutlass.const_expr(row_index is not None):
            row = row_index
        lane = Int32(tx) % Int32(32)
        quad_base = (lane // Int32(4)) * Int32(4)
        store_width = Int32(output_width) if output_width > 0 else width
        col = Int64(tile_start) + Int64(tx // 32) * Int64(16) + Int64(lane // 4)
        sfa_word = Uint32(0x7F7F7F7F)
        evict_k = cutlass.Boolean(False)
        kb0 = Int64(0)
        kb1 = Int64(0)
        valid0 = cutlass.Boolean(False)
        valid1 = cutlass.Boolean(False)
        tot0 = Float32(0.0)
        tot1 = Float32(0.0)
        if cutlass.const_expr(self.candidates):
            selected_key_base = Int64(0)
            valid = cutlass.Boolean(False)
            if cutlass.const_expr(self.cand_fast_lookup):
                # Wave 32.3 3B: warp-uniform 8-token block page-table deduplication
                # (2 page_table LDGs instead of 16 on 8-token candidate blocks, lossless
                # fallback for arbitrary candidate lists) + defer sfa_word shuffle
                # until after K data LDG.128 issue so scale and K loads overlap.
                is_lookup_lane = (lane & Int32(2)) == Int32(0)
                candidate_pos = Int32(-1)
                candidate_page = Int32(-1)
                column = col + Int64(lane & Int32(1)) * Int64(8)
                page_is_pow2 = cutlass.const_expr(
                    self.page_size > 0 and (self.page_size & (self.page_size - 1)) == 0
                )
                page_shift = cutlass.const_expr(
                    (self.page_size.bit_length() - 1) if page_is_pow2 else 0
                )
                page_mask = cutlass.const_expr(self.page_size - 1)
                if is_lookup_lane:
                    valid = column < width
                    valid = valid and column < candidate_lengths[row]
                    if valid:
                        cand_ptr = get_ptr_as_int64(
                            candidates, Int64(row) * Int64(width) + column
                        )
                        candidate_pos = Int32(ld_global_nc_u32(cand_ptr))
                    valid = (
                        valid
                        and candidate_pos >= Int32(0)
                        and candidate_pos < lengths[row]
                        and candidate_pos < active[0]
                    )
                    if cutlass.const_expr(page_is_pow2):
                        candidate_page = candidate_pos >> Int32(page_shift)
                    else:
                        candidate_page = Int32(
                            Uint32(candidate_pos) // Uint32(self.page_size)
                        )
                    valid = valid and candidate_page < page_width
                p_even = cute.arch.shuffle_sync(candidate_page, Int32(0))
                p_odd = cute.arch.shuffle_sync(candidate_page, Int32(1))
                v_even = cute.arch.shuffle_sync(Int32(valid), Int32(0)) != Int32(0)
                v_odd = cute.arch.shuffle_sync(Int32(valid), Int32(1)) != Int32(0)
                is_odd = (lane & Int32(1)) != Int32(0)
                expected_p = p_odd if is_odd else p_even
                expected_v = v_odd if is_odd else v_even
                uniform_lane = (
                    (not is_lookup_lane)
                    or (not valid)
                    or (expected_v and (candidate_page == expected_p))
                )
                all_uniform = cute.arch.vote_ballot_sync(uniform_lane) == Uint32(
                    0xFFFFFFFF
                )
                page_i32 = Int32(-1)
                pages_row_base = Int64(row) * page_row_stride
                if all_uniform:
                    if (lane < Int32(2)) and valid:
                        page_ptr = get_ptr_as_int64(
                            pages, pages_row_base + Int64(candidate_page)
                        )
                        page_i32 = Int32(ld_global_nc_u32(page_ptr))
                    page_i32 = cute.arch.shuffle_sync(page_i32, lane & Int32(1))
                else:
                    if is_lookup_lane and valid:
                        page_ptr = get_ptr_as_int64(
                            pages, pages_row_base + Int64(candidate_page)
                        )
                        page_i32 = Int32(ld_global_nc_u32(page_ptr))
                page = Int64(page_i32)
                selected_scale_base = Int64(0)
                if is_lookup_lane:
                    valid = valid and page >= Int64(0) and page < pool_pages
                    if cutlass.const_expr(page_is_pow2):
                        token = Int64(candidate_pos & Int32(page_mask))
                    else:
                        token = Int64(Uint32(candidate_pos) % Uint32(self.page_size))
                    selected_key_base = page * pool_stride + token * Int64(64)
                    selected_scale_base = (
                        page * pool_stride
                        + Int64(self.page_size * 64)
                        + token * Int64(4)
                    )
                    if cutlass.const_expr(logical_indices is not None):
                        if column < width:
                            index_offset = Int64(row) * Int64(store_width) + column
                            if cutlass.const_expr(local_output):
                                index_offset = (
                                    Int64(output_base) + column - Int64(tile_start)
                                )
                            logical_indices[index_offset] = (
                                Int32(candidate_pos) if valid else Int32(-1)
                            )
                kb0 = cute.arch.shuffle_sync(selected_key_base, quad_base)
                kb1 = cute.arch.shuffle_sync(selected_key_base, quad_base + Int32(1))
                valid0 = cute.arch.shuffle_sync(Int32(valid), quad_base) != Int32(0)
                valid1 = cute.arch.shuffle_sync(
                    Int32(valid), quad_base + Int32(1)
                ) != Int32(0)
                # Issue K-scale load now, deferring sfa_word shuffle until after K data LDG.128.
                if is_lookup_lane and valid:
                    sfa_word = _packed_word(pool, selected_scale_base)
            else:
                # Only the 16 lanes with (lane & 2) == 0 perform candidate/page/scale
                # lookup; lanes with (lane & 2) != 0 receive them via warp shuffle,
                # halving candidate, page-table, and K-scale global transactions.
                if (lane & Int32(2)) == Int32(0):
                    column = col + Int64(lane & Int32(1)) * Int64(8)
                    # Candidate IDs are signed 32-bit; storage offsets remain 64-bit.
                    candidate_pos = Int32(-1)
                    valid = column < width
                    valid = valid and column < candidate_lengths[row]
                    if valid:
                        candidate_pos = Int32(
                            candidates[Int64(row) * Int64(width) + column]
                        )
                    valid = (
                        valid
                        and candidate_pos >= Int32(0)
                        and candidate_pos < lengths[row]
                        and candidate_pos < active[0]
                    )
                    if cutlass.const_expr(unsigned_candidate_pages):
                        candidate_page = Uint32(candidate_pos) // Uint32(self.page_size)
                        valid = valid and candidate_page < Uint32(page_width)
                    else:
                        valid = (
                            valid
                            and candidate_pos // Int32(self.page_size) < page_width
                        )
                    page = Int64(-1)
                    if valid:
                        if cutlass.const_expr(unsigned_candidate_pages):
                            page = Int64(
                                pages[
                                    Int64(row) * page_row_stride + Int64(candidate_page)
                                ]
                            )
                        else:
                            page = Int64(
                                pages[
                                    Int64(row) * page_row_stride
                                    + Int64(candidate_pos // Int32(self.page_size))
                                ]
                            )
                    valid = valid and page >= Int64(0) and page < pool_pages
                    if cutlass.const_expr(unsigned_candidate_pages):
                        token = Int64(Uint32(candidate_pos) % Uint32(self.page_size))
                    else:
                        token = Int64(candidate_pos % Int32(self.page_size))
                    selected_key_base = page * pool_stride + token * Int64(64)
                    selected_scale_base = (
                        page * pool_stride
                        + Int64(self.page_size * 64)
                        + token * Int64(4)
                    )
                    if valid:
                        sfa_word = _packed_word(pool, selected_scale_base)
                    # Selection starts after a CTA barrier, so IDs can precede their scores.
                    if cutlass.const_expr(logical_indices is not None):
                        if column < width:
                            index_offset = Int64(row) * Int64(store_width) + column
                            if cutlass.const_expr(local_output):
                                index_offset = (
                                    Int64(output_base) + column - Int64(tile_start)
                                )
                            logical_indices[index_offset] = (
                                Int32(candidate_pos) if valid else Int32(-1)
                            )
                # Broadcast both key bases, valid flags, and K-scale words across the 4-lane quad.
                kb0 = cute.arch.shuffle_sync(selected_key_base, quad_base)
                kb1 = cute.arch.shuffle_sync(selected_key_base, quad_base + Int32(1))
                valid0 = cute.arch.shuffle_sync(Int32(valid), quad_base) != Int32(0)
                valid1 = cute.arch.shuffle_sync(
                    Int32(valid), quad_base + Int32(1)
                ) != Int32(0)
                sfa_word = cute.arch.shuffle_sync(
                    sfa_word, quad_base + (lane & Int32(1))
                )
        else:
            vis = (
                visible_limit
                if cutlass.const_expr(visible_limit is not None)
                else cutlass.min(Int32(lengths[row]), Int32(active[0]))
            )
            limit = cutlass.min(Int64(width), Int64(vis))
            evict_k = (rows == Int32(1)) & (limit > Int64(16384))
            warp_col0 = Int64(tile_start) + Int64(tx // 32) * Int64(16)
            tok0 = warp_col0 % Int64(self.page_size)
            selected_scale_base = Int64(0)
            selected_scale_valid = cutlass.Boolean(False)
            if cutlass.const_expr(
                aligned_tile_start and self.page_size >= 16 and self.page_size % 16 == 0
            ):
                # DN29-1: When tile_start >= 0 is 16-aligned and page_size is a
                # multiple of 16 (e.g. 64), every warp's 16 keys lie in a single
                # page, so the cross-page fallback is unreachable and DCE'd.
                page0 = warp_col0 // Int64(self.page_size)
                page_valid = (warp_col0 < limit) and (page0 < Int64(page_width))
                page = Int64(-1)
                if page_valid:
                    page = Int64(pages[Int64(row) * page_row_stride + page0])
                page_ok = page_valid and page >= Int64(0) and page < pool_pages
                page_base = page * pool_stride
                t0 = tok0 + Int64(lane // Int32(4))
                kb0 = page_base + t0 * Int64(64)
                kb1 = kb0 + Int64(512)
                valid0 = page_ok and col < limit
                valid1 = page_ok and (col + Int64(8)) < limit
                selected_scale_base = (
                    page_base
                    + Int64(self.page_size * 64)
                    + (t0 + Int64((lane & Int32(1)) << Int32(3))) * Int64(4)
                )
                selected_scale_valid = (
                    valid1 if (lane & Int32(1)) != Int32(0) else valid0
                )
                if cutlass.const_expr(logical_indices is not None):
                    if lane % Int32(4) == Int32(0):
                        if col < Int64(width):
                            index_offset = Int64(row) * Int64(store_width) + col
                            if cutlass.const_expr(local_output):
                                index_offset = (
                                    Int64(output_base) + col - Int64(tile_start)
                                )
                            logical_indices[index_offset] = (
                                Int32(col) if valid0 else Int32(-1)
                            )
                        li_col1 = col + Int64(8)
                        if li_col1 < Int64(width):
                            index_offset = Int64(row) * Int64(store_width) + li_col1
                            if cutlass.const_expr(local_output):
                                index_offset = (
                                    Int64(output_base) + li_col1 - Int64(tile_start)
                                )
                            logical_indices[index_offset] = (
                                Int32(li_col1) if valid1 else Int32(-1)
                            )
            else:
                sb0 = Int64(0)
                sb1 = Int64(0)
                if (
                    cutlass.const_expr(self.page_size >= 16)
                    and (warp_col0 >= Int64(0))
                    and (tok0 <= Int64(self.page_size - 16))
                ):
                    page0 = warp_col0 // Int64(self.page_size)
                    page_valid = (warp_col0 < limit) and (page0 < Int64(page_width))
                    page = Int64(-1)
                    if page_valid:
                        page = Int64(pages[Int64(row) * page_row_stride + page0])
                    page_ok = page_valid and page >= Int64(0) and page < pool_pages
                    page_base = page * pool_stride
                    t0 = tok0 + Int64(lane // Int32(4))
                    kb0 = page_base + t0 * Int64(64)
                    kb1 = kb0 + Int64(512)
                    sb0 = page_base + Int64(self.page_size * 64) + t0 * Int64(4)
                    sb1 = sb0 + Int64(32)
                    valid0 = page_ok and col < limit
                    valid1 = page_ok and (col + Int64(8)) < limit
                    if cutlass.const_expr(logical_indices is not None):
                        if lane % Int32(4) == Int32(0):
                            if col < Int64(width):
                                index_offset = Int64(row) * Int64(store_width) + col
                                if cutlass.const_expr(local_output):
                                    index_offset = (
                                        Int64(output_base) + col - Int64(tile_start)
                                    )
                                logical_indices[index_offset] = (
                                    Int32(col) if valid0 else Int32(-1)
                                )
                            li_col1 = col + Int64(8)
                            if li_col1 < Int64(width):
                                index_offset = Int64(row) * Int64(store_width) + li_col1
                                if cutlass.const_expr(local_output):
                                    index_offset = (
                                        Int64(output_base) + li_col1 - Int64(tile_start)
                                    )
                                logical_indices[index_offset] = (
                                    Int32(li_col1) if valid1 else Int32(-1)
                                )
                else:
                    for part in cutlass.range_constexpr(2):
                        fb_col = col + Int32(part * 8)
                        pos = fb_col
                        valid = (
                            fb_col < width
                            and pos >= Int32(0)
                            and pos < vis
                            and pos // Int32(self.page_size) < page_width
                        )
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
                        key_off = page * pool_stride + token * Int64(64)
                        scale_off = (
                            page * pool_stride
                            + Int64(self.page_size * 64)
                            + token * Int64(4)
                        )
                        if cutlass.const_expr(part == 0):
                            valid0 = valid
                            kb0 = key_off
                            sb0 = scale_off
                        else:
                            valid1 = valid
                            kb1 = key_off
                            sb1 = scale_off
                        # Selection starts after a CTA barrier, so IDs can precede their scores.
                        if cutlass.const_expr(logical_indices is not None):
                            if lane % Int32(4) == Int32(0) and fb_col < width:
                                index_offset = Int64(row) * Int64(store_width) + Int64(
                                    fb_col
                                )
                                if cutlass.const_expr(local_output):
                                    index_offset = Int64(output_base) + Int64(
                                        fb_col - tile_start
                                    )
                                logical_indices[index_offset] = (
                                    Int32(pos) if valid else Int32(-1)
                                )
                selected_scale_base = sb1 if (lane & Int32(1)) != Int32(0) else sb0
                selected_scale_valid = (
                    valid1 if (lane & Int32(1)) != Int32(0) else valid0
                )
            # 16-lane K-scale load + quad shuffle halves scale global transactions.
            if ((lane & Int32(2)) == Int32(0)) and selected_scale_valid:
                sfa_word = _packed_word(pool, selected_scale_base)
            sfa_word = cute.arch.shuffle_sync(sfa_word, quad_base + (lane & Int32(1)))

        # Pre-resolve 64-bit K pointers and hoist vectorized 128-bit K loads above
        # the head_tile loop: 2 x LDG.128 replaces 8 x scalar LDG.32 per key pair.
        pool_base = get_ptr_as_int64(pool, Int64(0))
        lane_col_bytes = Int64(lane % Int32(4)) * Int64(4)
        k0_a0, k0_a2, k1_a0, k1_a2 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
        k0_a1, k0_a3, k1_a1, k1_a3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
        if cutlass.const_expr(specialize_pool_vec_aligned):
            k0_a0, k0_a2, k1_a0, k1_a2 = _load_k_token_v4_predicated(
                pool_base + kb0, valid0, lane, evict_k
            )
            k0_a1, k0_a3, k1_a1, k1_a3 = _load_k_token_v4_predicated(
                pool_base + kb1, valid1, lane, evict_k
            )
        else:
            pool_vec_aligned = ((pool_base & Int64(15)) == Int64(0)) & (
                (pool_stride & Int64(15)) == Int64(0)
            )
            if pool_vec_aligned:
                k0_a0, k0_a2, k1_a0, k1_a2 = _load_k_token_v4_predicated(
                    pool_base + kb0, valid0, lane, evict_k
                )
                k0_a1, k0_a3, k1_a1, k1_a3 = _load_k_token_v4_predicated(
                    pool_base + kb1, valid1, lane, evict_k
                )
            else:
                kb0_ptr = pool_base + kb0 + lane_col_bytes
                kb1_ptr = pool_base + kb1 + lane_col_bytes
                if valid0:
                    k0_a0 = ld_global_nc_u32(kb0_ptr)
                    k0_a2 = ld_global_nc_u32(kb0_ptr + Int64(16))
                    k1_a0 = ld_global_nc_u32(kb0_ptr + Int64(32))
                    k1_a2 = ld_global_nc_u32(kb0_ptr + Int64(48))
                if valid1:
                    k0_a1 = ld_global_nc_u32(kb1_ptr)
                    k0_a3 = ld_global_nc_u32(kb1_ptr + Int64(16))
                    k1_a1 = ld_global_nc_u32(kb1_ptr + Int64(32))
                    k1_a3 = ld_global_nc_u32(kb1_ptr + Int64(48))

        if cutlass.const_expr(self.cand_fast_lookup):
            sfa_word = cute.arch.shuffle_sync(sfa_word, quad_base + (lane & Int32(1)))

        if cutlass.const_expr(q_smem_addr is not None):
            q_smem_lane_addr = q_smem_addr + Uint32(lane << Int32(4))
        else:
            query_head_index = Int64(row) * Int64(self.heads) + Int64(lane // Int32(4))
            qb = query_head_index * Int64(64)
            qsb = query_head_index * Int64(4)
            qb_ptr = get_ptr_as_int64(q, qb + lane_col_bytes)
            qsb_ptr = get_ptr_as_int64(qs, qsb)
        num_weight_pairs = (self.heads + 1) // 2
        for head_tile in cutlass.range_constexpr((self.heads + 7) // 8):
            head = Int32(head_tile * 8) + lane // Int32(4)
            if cutlass.const_expr(q_smem_addr is not None):
                b0_0, b1_0, b0_1, b1_1 = ld_shared_v4_u32(
                    q_smem_lane_addr + Uint32(head_tile * 512)
                )
                sfb_word = Uint32(
                    qs_smem[(Int32(head_tile) << Int32(3)) + (lane >> Int32(2))]
                )
            else:
                if cutlass.const_expr(not carry_query_offsets):
                    qb = (Int64(row) * Int64(self.heads) + Int64(head)) * Int64(64)
                    qsb = (Int64(row) * Int64(self.heads) + Int64(head)) * Int64(4)
                elif cutlass.const_expr(logical_query_index):
                    qb = query_head_index * Int64(64)
                    qsb = query_head_index * Int64(4)
                # Hoist Q-scale load above the 2-iteration kstep loop.
                sfb_word = Uint32(0x7F7F7F7F)
                if cutlass.const_expr(self.heads % 8 == 0):
                    if cutlass.const_expr(
                        aligned_q and carry_query_offsets and not logical_query_index
                    ):
                        sfb_word = ld_global_nc_u32(qsb_ptr)
                    else:
                        sfb_word = _fused_qword(qs, qsb, aligned_q)
                else:
                    if head < Int32(self.heads):
                        if cutlass.const_expr(
                            aligned_q
                            and carry_query_offsets
                            and not logical_query_index
                        ):
                            sfb_word = ld_global_nc_u32(qsb_ptr)
                        else:
                            sfb_word = _fused_qword(qs, qsb, aligned_q)
            d0, d1, d2, d3 = Float32(0), Float32(0), Float32(0), Float32(0)
            for kstep in cutlass.range_constexpr(2):
                if cutlass.const_expr(kstep == 0):
                    a0, a1, a2, a3 = k0_a0, k0_a1, k0_a2, k0_a3
                else:
                    a0, a1, a2, a3 = k1_a0, k1_a1, k1_a2, k1_a3
                if cutlass.const_expr(q_smem_addr is not None):
                    if cutlass.const_expr(kstep == 0):
                        b0, b1 = b0_0, b1_0
                    else:
                        b0, b1 = b0_1, b1_1
                else:
                    b0, b1 = Uint32(0), Uint32(0)
                    if cutlass.const_expr(self.heads % 8 == 0):
                        if cutlass.const_expr(
                            aligned_q
                            and carry_query_offsets
                            and not logical_query_index
                        ):
                            b0 = ld_global_nc_u32(qb_ptr + Int64(kstep * 32))
                            b1 = ld_global_nc_u32(qb_ptr + Int64(kstep * 32 + 16))
                        else:
                            byte_col = Int64(kstep * 32) + lane_col_bytes
                            b0 = _fused_qword(q, qb + byte_col, aligned_q)
                            b1 = _fused_qword(q, qb + byte_col + Int64(16), aligned_q)
                    else:
                        if head < Int32(self.heads):
                            if cutlass.const_expr(
                                aligned_q
                                and carry_query_offsets
                                and not logical_query_index
                            ):
                                b0 = ld_global_nc_u32(qb_ptr + Int64(kstep * 32))
                                b1 = ld_global_nc_u32(qb_ptr + Int64(kstep * 32 + 16))
                            else:
                                byte_col = Int64(kstep * 32) + lane_col_bytes
                                b0 = _fused_qword(q, qb + byte_col, aligned_q)
                                b1 = _fused_qword(
                                    q, qb + byte_col + Int64(16), aligned_q
                                )
                if cutlass.const_expr(hardware_scale_select):
                    sfa = sfa_word
                    sfb = sfb_word
                else:
                    sfa = (sfa_word >> Uint32(kstep * 16)) & Uint32(65535)
                    sfb = (sfb_word >> Uint32(kstep * 16)) & Uint32(65535)
                d0, d1, d2, d3 = _mxfp4_mma(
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
                    scale_byte_id=kstep * 2 if hardware_scale_select else 0,
                )
            if cutlass.const_expr(weight_pairs is not None):
                weight_word = cute.arch.shuffle_sync(
                    weight_pairs, Int32(head_tile * 4) + lane % Int32(4)
                )
                pp0 = _fused_bf16_products_word(d0, d1, weight_word, fused_relu=True)
                pp1 = _fused_bf16_products_word(d2, d3, weight_word, fused_relu=True)
            elif cutlass.const_expr(w_smem is not None):
                w_idx = Int32(head_tile * 4) + (lane & Int32(3))
                weight_word = Uint32(0)
                if cutlass.const_expr(self.heads >= 8):
                    weight_word = Uint32(w_smem[w_idx])
                elif w_idx < Int32(num_weight_pairs):
                    weight_word = Uint32(w_smem[w_idx])
                pp0 = _fused_bf16_products_word(d0, d1, weight_word, fused_relu=True)
                pp1 = _fused_bf16_products_word(d2, d3, weight_word, fused_relu=True)
            else:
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
                pp0 = _fused_bf16_products_packed(d0, d1, w0, w1, fused_relu=True)
                pp1 = _fused_bf16_products_packed(d2, d3, w0, w1, fused_relu=True)
            # Accumulate per-lane across head_tiles, then run ONE 4-lane tree
            # reduction after the loop (-83% shuffles for 32-head DS4.1).
            if cutlass.const_expr(self.heads == 1):
                tot0 += u32_as_f32(pp0 << Uint32(16))
                tot1 += u32_as_f32(pp1 << Uint32(16))
            else:
                tot0 = _fused_bf16_pair_accumulate(tot0, pp0)
                tot1 = _fused_bf16_pair_accumulate(tot1, pp1)
            if cutlass.const_expr(q_smem_addr is None and carry_query_offsets):
                if cutlass.const_expr(not logical_query_index):
                    if cutlass.const_expr(aligned_q):
                        qb_ptr += Int64(8 * 64)
                        qsb_ptr += Int64(8 * 4)
                    else:
                        qb += Int64(8 * 64)
                        qsb += Int64(8 * 4)
                else:
                    query_head_index += Int64(8)
        if cutlass.const_expr(min(4, num_weight_pairs) >= 2):
            tot0 += cute.arch.shuffle_sync_down(tot0, offset=1)
            tot1 += cute.arch.shuffle_sync_down(tot1, offset=1)
        if cutlass.const_expr(min(4, num_weight_pairs) >= 3):
            tot0 += cute.arch.shuffle_sync_down(tot0, offset=2)
            tot1 += cute.arch.shuffle_sync_down(tot1, offset=2)
        if lane % Int32(4) == Int32(0):
            if col < width:
                value0 = BFloat16(tot0) if valid0 else BFloat16(-float("inf"))
                offset0 = Int64(row) * Int64(store_width) + Int64(col)
                if cutlass.const_expr(local_output):
                    offset0 = Int64(output_base) + Int64(col - tile_start)
                scores[offset0] = value0
            out_col1 = col + Int32(8)
            if out_col1 < width:
                value1 = BFloat16(tot1) if valid1 else BFloat16(-float("inf"))
                offset1 = Int64(row) * Int64(store_width) + Int64(out_col1)
                if cutlass.const_expr(local_output):
                    offset1 = Int64(output_base) + Int64(out_col1 - tile_start)
                scores[offset1] = value1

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
        for head_tile in cutlass.range((self.heads + 7) // 8):
            head = Int32(head_tile * 8) + lane // Int32(4)
            qb = (Int64(row) * Int64(self.heads) + Int64(head)) * Int64(64)
            qsb = (Int64(row) * Int64(self.heads) + Int64(head)) * Int64(4)
            dots = cute.make_rmem_tensor((8,), Float32)
            dots.fill(0.0)
            for kstep in cutlass.range_constexpr(2):
                byte_col = Int64(kstep * 32) + Int64(lane % Int32(4)) * Int64(4)
                b0, b1 = Uint32(0), Uint32(0)
                sfb = Uint32(0x7F7F)
                if head < Int32(self.heads):
                    b0 = _fused_qword(q, qb + byte_col, aligned_q)
                    b1 = _fused_qword(q, qb + byte_col + Int64(16), aligned_q)
                    sfb = (
                        _fused_qword(qs, qsb, aligned_q) >> Uint32(kstep * 16)
                    ) & Uint32(65535)
                for tile in cutlass.range_constexpr(2):
                    pair = tile * 2
                    a0, a1, a2, a3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    if valid_key[pair]:
                        a0 = _packed_word(pool, kb[pair] + byte_col)
                        a2 = _packed_word(pool, kb[pair] + byte_col + Int64(16))
                    if valid_key[pair + 1]:
                        a1 = _packed_word(pool, kb[pair + 1] + byte_col)
                        a3 = _packed_word(pool, kb[pair + 1] + byte_col + Int64(16))
                    scale_first = lane % Int32(2) == Int32(0)
                    scale_valid = (
                        valid_key[pair] if scale_first else valid_key[pair + 1]
                    )
                    scale_offset = sb[pair] if scale_first else sb[pair + 1]
                    sfa = Uint32(0x7F7F)
                    if scale_valid:
                        sfa = (
                            _packed_word(pool, scale_offset) >> Uint32(kstep * 16)
                        ) & Uint32(65535)
                    dbase = tile * 4
                    dots[dbase], dots[dbase + 1], dots[dbase + 2], dots[dbase + 3] = (
                        _mxfp4_mma(
                            dots[dbase],
                            dots[dbase + 1],
                            dots[dbase + 2],
                            dots[dbase + 3],
                            a0,
                            a1,
                            a2,
                            a3,
                            b0,
                            b1,
                            sfa,
                            sfb,
                        )
                    )
            contributions = cute.make_rmem_tensor((8,), Float32)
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
                for tile in cutlass.range_constexpr(2):
                    dot = fmax_f32(Float32(BFloat16(dots[tile * 4 + part])), Float32(0))
                    contributions[tile * 4 + part] = Float32(BFloat16(dot * weight))
            packed_products = cute.make_rmem_tensor((4,), Uint32)
            for pair in cutlass.range_constexpr(4):
                packed_products[pair] = _fused_pack_bf16_pair(
                    BFloat16(contributions[pair * 2]),
                    BFloat16(contributions[pair * 2 + 1]),
                )
            for head_pair in cutlass.range_constexpr(min(4, (self.heads + 1) // 2)):
                source_lane = lane // Int32(4) * Int32(4) + Int32(head_pair)
                for pair in cutlass.range_constexpr(4):
                    packed = cute.arch.shuffle_sync(packed_products[pair], source_lane)
                    if cutlass.const_expr(self.heads == 1):
                        totals[pair] += u32_as_f32(packed << Uint32(16))
                    else:
                        totals[pair] = _fused_bf16_pair_accumulate(totals[pair], packed)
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


@program_cache
def _compile(kind: str, recipe: tuple, device_index: int):
    if kind == "sort":
        from ._position_sort import _sort_positions

        topk, expand = recipe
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
        obj = _Quantize(*recipe)
        dtypes = (BFloat16, Uint8, Uint8, Int64)
        scalars = (Int32(1), Int64(1), Int64(4352))
    elif kind == "quantize_rope":
        obj = _QuantizeWithRope(*recipe)
        dtypes = (BFloat16, Uint8, Uint8, Float32)
        scalars = (Int32(1), Int32(32))
    else:
        raise ValueError(f"unknown MXFP4 indexer kernel {kind}")
    key = (kind, recipe)
    raise_if_kernel_resolution_frozen("cute.compile", target=obj, cache_key=key)
    pointers = tuple(
        make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=1) for t in dtypes
    )
    raw = b12x_compile(
        obj,
        *pointers,
        *scalars,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key("attention.indexer.mxfp4", 12, key),
    )
    return _CompiledLauncher(raw, dtypes)


def _launch(kind, recipe, tensors, scalars, *, launcher=None):
    if tensors[0].device.type != "cuda":
        raise ValueError("native MXFP4 indexer requires CUDA tensors")
    with torch.cuda.device(tensors[0].device):
        if launcher is None:
            launcher = _compile(kind, recipe, tensors[0].device.index)
        if kind == "sort":
            launcher.raw[(scalars[0], 1, 1)](*tensors, *recipe)
            return
        launcher.raw(
            *(
                _ptr(t, dtype)
                for t, dtype in zip(tensors, launcher.dtypes, strict=True)
            ),
            *scalars,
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
    persistent_merge_state: torch.Tensor | None = None,
):
    """Prepare streaming top-512 selection with complete per-rank head scores.

    Queries and keys use packed E2M1 with four UE8M0 scales per head. Query
    data and scale tensors require four-byte-aligned pointers. Inputs
    remain mutable at fixed addresses. The returned callable resets its fixed
    merge arena, scores and selects without a context-sized score tensor, and
    sorts selected logical positions. Hierarchical block production is separate.

    When ``persistent_merge_state`` is supplied, the kernel compiles with
    in-kernel ``self_reset=True`` and omits ``_FusedStateReset``. The caller
    must zero-initialize ``persistent_merge_state`` before first execution; each
    launch restores its state words back to zero before returning.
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
    self_reset = persistent_merge_state is not None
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
        state_reset_pdl=(ctas_per_row > 1 and not self_reset),
        vector_output_pairs=vector_output_pairs,
        self_reset=self_reset,
    )
    pack_elements, state_elements = kernel.merge_scratch_elements(rows)
    pack_v = torch.empty(pack_elements, dtype=torch.float32, device=device)
    pack_i = torch.empty(pack_elements, dtype=torch.int32, device=device)
    if persistent_merge_state is not None:
        if not isinstance(persistent_merge_state, torch.Tensor):
            raise TypeError("persistent_merge_state must be a torch.Tensor")
        if (
            persistent_merge_state.dtype != torch.int32
            or persistent_merge_state.device != device
            or not persistent_merge_state.is_contiguous()
            or persistent_merge_state.data_ptr() % 16 != 0
            or persistent_merge_state.numel() < state_elements
        ):
            raise ValueError(
                f"persistent_merge_state must be contiguous 16B-aligned int32 with "
                f">= {state_elements} elements on {device}"
            )
        state = persistent_merge_state.view(-1).narrow(0, 0, state_elements)
    else:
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
                "attention.indexer.fused_indexer", 19, key
            ),
        )
        _check_mxfp4_cooperative_residency(kernel, launcher, num_rows=rows, num_sms=sms)
        reset_launcher = None
        reset_args = ()
        if kernel.merge_in_kernel and not kernel.self_reset:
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
                    6,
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


def _check(tensor, name, shape, dtype, device, *, align: int = 1):
    if tensor is None or tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {shape}")
    if tensor.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}")
    if tensor.device != device or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous on {device}")
    if align > 1 and not hasattr(tensor, "fake_mode") and tensor.data_ptr() % align:
        raise ValueError(f"{name} requires {align}-byte alignment")


def _quantize_q_mxfp4(
    query: torch.Tensor,
    *,
    q_mxfp4: torch.Tensor,
    q_scales: torch.Tensor,
    angles: torch.Tensor | None = None,
    launcher,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the prepared query-quantizer launcher into caller-owned buffers.

    When ``angles`` (shape ``(tokens, 64)`` float32, packed ``[cos(:32), sin(:32)]``)
    is provided, fuses tail-64 interleaved Q-RoPE (rounded to BF16) into the CuTe
    quantizer. ``query`` and ``angles`` require 16-byte alignment; ``q_mxfp4`` and
    ``q_scales`` require 4-byte alignment.
    """
    if query.ndim < 2 or query.shape[-1] != 128:
        raise ValueError("query must have shape (...,128)")
    _check(query, "query", query.shape, torch.bfloat16, query.device, align=16)
    _check(
        q_mxfp4, "q_mxfp4", (*query.shape[:-1], 64), torch.uint8, query.device, align=4
    )
    _check(
        q_scales, "q_scales", (*query.shape[:-1], 4), torch.uint8, query.device, align=4
    )
    if angles is not None:
        _check(
            angles,
            "angles",
            (query.shape[0], 64),
            torch.float32,
            query.device,
            align=16,
        )
    rows = query.numel() // 128
    if rows:
        use_pdl = (
            sm120_consumer_pdl_enabled(query.device, env_var="B12X_DSA_INDEXER_PDL")
            if launcher is None
            else False
        )
        if angles is not None:
            tokens = int(query.shape[0])
            heads = rows // tokens if tokens else 1
            _launch(
                "quantize_rope",
                (use_pdl,),
                (query, q_mxfp4, q_scales, angles),
                (rows, heads),
                launcher=launcher,
            )
        else:
            _launch(
                "quantize",
                (False, 64, use_pdl),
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
    _check(keys, "keys", keys.shape, torch.bfloat16, keys.device, align=16)
    _check(
        slot_mapping,
        "slot_mapping",
        (keys.shape[0],),
        torch.int64,
        keys.device,
        align=8,
    )
    _check_pool(index_k_cache, page_bytes, keys.device)
    if keys.shape[0]:
        use_pdl = (
            sm120_consumer_pdl_enabled(keys.device, env_var="B12X_DSA_INDEXER_PDL")
            if launcher is None
            else False
        )
        _launch(
            "quantize",
            (True, page_size, use_pdl),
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
    persistent_merge_state: torch.Tensor | None = None,
    self_reset: bool | None = None,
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
        or page_table.stride(0) < 0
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
        persistent_merge_state=persistent_merge_state,
        self_reset=self_reset,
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


@dsl_user_op
def _pack_bf16_pair(tot0, tot1, *, loc=None, ip=None):
    """Round (tot0, tot1) to raw uint16 BF16 bits (u0, u1) via one cvt.rn.bf16x2.f32."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Float32(tot0).ir_value(loc=loc, ip=ip),
            Float32(tot1).ir_value(loc=loc, ip=ip),
        ],
        """{
        .reg .b32 pair;
        cvt.rn.bf16x2.f32 pair, $3, $2;
        and.b32 $0, pair, 0xffff;
        shr.u32 $1, pair, 16;
        }""",
        "=r,=r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _f32_gt_exact(a, b, *, loc=None, ip=None) -> cutlass.Boolean:
    """Exact non-FTZ IEEE-754 FP32 strict greater-than (preserves subnormal cut_f32 thresholds)."""
    res = llvm.inline_asm(
        T.i32(),
        [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
        """{
        .reg .pred p;
        setp.gt.f32 p, $1, $2;
        selp.u32 $0, 1, 0, p;
        }""",
        "=r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(res) != Uint32(0)


@cute.jit
def _ordered_cut_to_f32_bits(cut_q: Uint32) -> Uint32:
    """Compute exact FP32 bit pattern ``cut_f32`` matching ``_bf16_bits_to_ordered(rn_bf16(x)) > cut_q``.

    Exact for all 65,282 valid non-NaN BF16 cutoffs (``0x007F..0xFF80``), with the
    single ``cut_q == 0x7FFF`` (``-0.0``) case uniquely identified by ``0x80000001``
    so callers filter ``u != 0x8000`` on the rare accept path.
    """
    res = Uint32(0x7F800000)
    if cut_q < Uint32(0xFF80):
        if cut_q == Uint32(0x7FFF):
            res = Uint32(0x80000001)
        elif cut_q >= Uint32(0x8000):
            b = cut_q ^ Uint32(0x8000)
            res = (b << Uint32(16)) + Uint32(0x00008000) - (b & Uint32(1))
        else:
            b = cut_q ^ Uint32(0xFFFF)
            res = ((b - Uint32(1)) << Uint32(16)) + Uint32(0x00008000) + (b & Uint32(1))
    return res


@dsl_user_op
def _st_shared_u32(addr: Uint32, val: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Uint32(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.shared.u32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _smem_st_u32(base: Uint32, idx: Int32, val: Uint32):
    _st_shared_u32(base + Uint32(idx << Int32(2)), val)


@cute.jit
def _smem_ld_u32(base: Uint32, idx: Int32) -> Uint32:
    return ld_shared_u32(base + Uint32(idx << Int32(2)))


@dsl_user_op
def _pack_and_order_bf16_pair(tot0, tot1, *, loc=None, ip=None):
    """Round (tot0, tot1) to raw uint16 BF16 bits (u0, u1) and ordered uint16 keys (k0, k1)
    in a single cvt.rn.bf16x2.f32 (0-ULP bit-exact with Float32(BFloat16(x)) + _bf16_bits_to_ordered)."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [
            Float32(tot0).ir_value(loc=loc, ip=ip),
            Float32(tot1).ir_value(loc=loc, ip=ip),
        ],
        """{
        .reg .b32 pair, lo, hi, m0, m1;
        .reg .pred p0, p1;
        cvt.rn.bf16x2.f32 pair, $5, $4;
        and.b32 lo, pair, 0xffff;
        shr.u32 hi, pair, 16;
        setp.ge.u32 p0, lo, 0x8000;
        setp.ge.u32 p1, hi, 0x8000;
        selp.b32 m0, 0xffff, 0x8000, p0;
        selp.b32 m1, 0xffff, 0x8000, p1;
        xor.b32 $2, lo, m0;
        xor.b32 $3, hi, m1;
        mov.b32 $0, lo;
        mov.b32 $1, hi;
        }""",
        "=r,=r,=r,=r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def _ld_shared_v2_u32_offset(smem_addr: Uint32, offset: int, *, loc=None, ip=None):
    """Load 64 bits (2 x uint32) from shared memory with a compile-time immediate byte offset."""
    off = int(offset)
    asm = (
        f"ld.shared.v2.u32 {{$0, $1}}, [$2+{off}];"
        if off
        else "ld.shared.v2.u32 {$0, $1}, [$2];"
    )
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(smem_addr).ir_value(loc=loc, ip=ip)],
        asm,
        "=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@cute.jit
def _smem_red_i32(base: Int32, idx: Int32, val: Int32):
    red_add_shared_i32(base + idx * Int32(4), val)


@cute.jit
def _smem_red_u16(base: Int32, idx: Int32):
    """Increment one uint16 histogram bin by 1 via packed 2x16-bit red.shared.add.s32."""
    red_add_shared_i32(
        base + ((idx >> Int32(1)) << Int32(2)),
        Int32(1) << ((idx & Int32(1)) << Int32(4)),
    )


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
    hist_u16: cutlass.Constexpr[bool] = False,
):
    """Single-warp suffix sum over 256 histogram bins (int32 or uint16) to locate pivot & remainder."""
    if tx < Int32(32):
        if cutlass.const_expr(hist_u16):
            base = hist_addr + tx * Int32(16)
            w0, w1, w2, w3 = ld_shared_v4_u32(base)
            c0 = w0 & Uint32(0xFFFF)
            c1 = w0 >> Uint32(16)
            c2 = w1 & Uint32(0xFFFF)
            c3 = w1 >> Uint32(16)
            c4 = w2 & Uint32(0xFFFF)
            c5 = w2 >> Uint32(16)
            c6 = w3 & Uint32(0xFFFF)
            c7 = w3 >> Uint32(16)
        else:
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
    hist_u16: cutlass.Constexpr[bool] = False,
    slots_u16: cutlass.Constexpr[bool] = False,
    packed_u32: cutlass.Constexpr[bool] = False,
):
    """Select exact top-k valid (> -inf) slots from BF16 raw uint16 values.

    Uses a 4-bank replicated 256-bin histogram (``hist`` needs 1025 int32s or
    uint16s when ``n_total < 65536``) and warp-aggregated emits to eliminate
    SMEM atomic serialization. Returns ``(selected_count, cutoff_ordered_u16)``.
    """
    hist_addr = shared_ptr_to_u32(hist.iterator)
    scalars_addr = shared_ptr_to_u32(scalars.iterator)
    lane = tx % Int32(32)
    bank = (tx // Int32(32)) & Int32(3)
    bank_addr = hist_addr + bank * Int32(512 if hist_u16 else 1024)
    lt_mask = (Uint32(1) << Uint32(lane)) - Uint32(1)

    for z in cutlass.range_constexpr(1024 // threads):
        if cutlass.const_expr(hist_u16):
            hist[tx + Int32(z * threads)] = Uint16(0)
        else:
            hist[tx + Int32(z * threads)] = Int32(0)
    if tx == Int32(0):
        if cutlass.const_expr(hist_u16):
            hist[Int32(1024)] = Uint16(0)
        else:
            hist[Int32(1024)] = Int32(0)
        _smem_st_i32(scalars_addr, Int32(0), Int32(0))
        _smem_st_i32(scalars_addr, Int32(3), Int32(0))
    cute.arch.sync_threads()

    # Round 1: 4-bank histogram on high byte of valid ordered keys (> 0x007F).
    base = Int32(0)
    while base < n_total:
        i = base + tx
        if i < n_total:
            raw_v = Uint32(vals_u16[base_offset + Int64(i)])
            if cutlass.const_expr(packed_u32):
                raw_v = raw_v & Uint32(0xFFFF)
            key = _bf16_bits_to_ordered(raw_v)
            if cutlass.const_expr(priority_index is not None):
                if cutlass.const_expr(ids_for_priority is not None):
                    if Int32(ids_for_priority[ids_base + Int64(i)]) == priority_index:
                        key = Uint32(0xFFFF)
                elif i == priority_index:
                    key = Uint32(0xFFFF)
            if key > Uint32(0x007F):
                if cutlass.const_expr(hist_u16):
                    _smem_red_u16(bank_addr, Int32(key >> Uint32(8)))
                else:
                    _smem_red_i32(bank_addr, Int32(key >> Uint32(8)), Int32(1))
        base += Int32(threads)
    cute.arch.sync_threads()

    if tx < Int32(256):
        merged = (
            Int32(hist[tx])
            + Int32(hist[Int32(256) + tx])
            + Int32(hist[Int32(512) + tx])
            + Int32(hist[Int32(768) + tx])
        )
        if cutlass.const_expr(hist_u16):
            hist[tx] = Uint16(merged)
        else:
            hist[tx] = merged
    cute.arch.sync_threads()

    _warp_suffix_pivot_256(
        hist_addr,
        tx,
        Int32(topk),
        scalars_addr,
        record_total=True,
        hist_u16=hist_u16,
    )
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
                raw_v = Uint32(vals_u16[base_offset + Int64(i)])
                if cutlass.const_expr(packed_u32):
                    raw_v = raw_v & Uint32(0xFFFF)
                key = _bf16_bits_to_ordered(raw_v)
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
                    if cutlass.const_expr(slots_u16):
                        out_slots[pos] = Uint16(i)
                    else:
                        out_slots[pos] = i
            base += Int32(threads)
        cute.arch.sync_threads()
        out_count = valid_total
    else:
        pivot_hi = _smem_ld_i32(scalars_addr, Int32(1))
        rem_hi = _smem_ld_i32(scalars_addr, Int32(2))
        for z in cutlass.range_constexpr(1024 // threads):
            if cutlass.const_expr(hist_u16):
                hist[tx + Int32(z * threads)] = Uint16(0)
            else:
                hist[tx + Int32(z * threads)] = Int32(0)
        cute.arch.sync_threads()

        # Fused Round 1 warp-aggregated emit (hi > pivot_hi) + Round 2 4-bank hist.
        base = Int32(0)
        while base < n_total:
            i = base + tx
            acc_gt = False
            if i < n_total:
                raw_v = Uint32(vals_u16[base_offset + Int64(i)])
                if cutlass.const_expr(packed_u32):
                    raw_v = raw_v & Uint32(0xFFFF)
                key = _bf16_bits_to_ordered(raw_v)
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
                        if cutlass.const_expr(hist_u16):
                            _smem_red_u16(bank_addr, Int32(key & Uint32(0xFF)))
                        else:
                            _smem_red_i32(
                                bank_addr, Int32(key & Uint32(0xFF)), Int32(1)
                            )
            mask = cute.arch.vote_ballot_sync(acc_gt)
            wn = Int32(cute.arch.popc(mask))
            wbase = Int32(0)
            if (lane == Int32(0)) & (wn > Int32(0)):
                wbase = _smem_xadd_i32(scalars_addr, Int32(0), wn)
            wbase = cute.arch.shuffle_sync(wbase, Int32(0))
            if acc_gt:
                pos = wbase + Int32(cute.arch.popc(mask & lt_mask))
                if pos < Int32(topk):
                    if cutlass.const_expr(slots_u16):
                        out_slots[pos] = Uint16(i)
                    else:
                        out_slots[pos] = i
            base += Int32(threads)
        cute.arch.sync_threads()

        if tx < Int32(256):
            merged = (
                Int32(hist[tx])
                + Int32(hist[Int32(256) + tx])
                + Int32(hist[Int32(512) + tx])
                + Int32(hist[Int32(768) + tx])
            )
            if cutlass.const_expr(hist_u16):
                hist[tx] = Uint16(merged)
            else:
                hist[tx] = merged
        cute.arch.sync_threads()

        _warp_suffix_pivot_256(
            hist_addr,
            tx,
            rem_hi,
            scalars_addr,
            record_total=False,
            hist_u16=hist_u16,
        )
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
                raw_v = Uint32(vals_u16[base_offset + Int64(i)])
                if cutlass.const_expr(packed_u32):
                    raw_v = raw_v & Uint32(0xFFFF)
                key = _bf16_bits_to_ordered(raw_v)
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
                    if cutlass.const_expr(slots_u16):
                        out_slots[pos] = Uint16(i)
                    else:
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
                    if cutlass.const_expr(slots_u16):
                        out_slots[Int32(topk) - rem_slot] = Uint16(i)
                    else:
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
    hist_u16: cutlass.Constexpr[bool] = False,
    slots_u16: cutlass.Constexpr[bool] = False,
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
        hist_u16=hist_u16,
        slots_u16=slots_u16,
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
def _trim_smem_packed_u32_512(
    carry_packed,
    base: Int32,
    count: Int32,
    tx: Int32,
    hist,
    out_slots,
    scalars,
    threads: cutlass.Constexpr[int] = 512,
    hist_u16: cutlass.Constexpr[bool] = False,
    slots_u16: cutlass.Constexpr[bool] = False,
):
    """Trim a 4B packed ``(rel_idx_u16 << 16) | bf16_u16`` carry buffer in-place to top-512."""
    selected_count, cutoff_key = _radix_select_u16_to_slots(
        carry_packed,
        Int64(base),
        count,
        512,
        tx,
        hist,
        out_slots,
        scalars,
        threads=threads,
        hist_u16=hist_u16,
        slots_u16=slots_u16,
        packed_u32=True,
    )
    rp = Uint32(0x0000FF80)
    if tx < selected_count:
        src = Int32(out_slots[tx])
        rp = Uint32(carry_packed[base + src])
    cute.arch.sync_threads()
    if tx < selected_count:
        carry_packed[base + tx] = rp
    cute.arch.sync_threads()
    return selected_count, cutoff_key


@cute.jit
def _trim_smem_5b_512(
    carry_lo,
    carry_hi,
    base: Int32,
    count: Int32,
    tx: Int32,
    hist,
    out_slots,
    scalars,
    threads: cutlass.Constexpr[int] = 512,
    hist_u16: cutlass.Constexpr[bool] = False,
    slots_u16: cutlass.Constexpr[bool] = False,
):
    """Trim a 5B split carry buffer (u32 ``(rel_lo16 << 16) | bf16`` + u8 ``rel_hi8``) in-place to top-512."""
    selected_count, cutoff_key = _radix_select_u16_to_slots(
        carry_lo,
        Int64(base),
        count,
        512,
        tx,
        hist,
        out_slots,
        scalars,
        threads=threads,
        hist_u16=hist_u16,
        slots_u16=slots_u16,
        packed_u32=True,
    )
    rlo = Uint32(0x0000FF80)
    rhi = Uint8(0)
    if tx < selected_count:
        src = Int32(out_slots[tx])
        rlo = Uint32(carry_lo[base + src])
        rhi = Uint8(carry_hi[base + src])
    cute.arch.sync_threads()
    if tx < selected_count:
        carry_lo[base + tx] = rlo
        carry_hi[base + tx] = rhi
    cute.arch.sync_threads()
    return selected_count, cutoff_key


@cute.jit
def _bitonic_sort_512_5b_to_out(
    out_indices,
    out_values,
    row: Int32,
    carry_lo,
    carry_hi,
    base: Int32,
    count: Int32,
    begin: Int32,
    tx: Int32,
):
    """Sort up to 512 5B split-carry slots (24-bit rel idx + 16-bit bf16) ascending by pos."""
    if tx < Int32(512):
        pos = Int32(2147483647)
        val = Uint32(0xFF80)
        if tx < count:
            pk = Uint32(carry_lo[base + tx])
            hi8 = Uint32(carry_hi[base + tx])
            raw_val = pk & Uint32(0xFFFF)
            if raw_val != Uint32(0xFF80):
                pos = begin + Int32((pk >> Uint32(16)) | (hi8 << Uint32(16)))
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
                    rel = Uint32(pos - begin) if (val != Uint32(0xFF80)) else Uint32(0)
                    carry_lo[base + tx] = (
                        ((rel & Uint32(0xFFFF)) << Uint32(16)) | val
                        if (val != Uint32(0xFF80))
                        else Uint32(0x0000FF80)
                    )
                    carry_hi[base + tx] = Uint8((rel >> Uint32(16)) & Uint32(0xFF))
                    cute.arch.barrier(barrier_id=1, number_of_threads=512)
                    partner = tx ^ Int32(stride)
                    other_pk = Uint32(carry_lo[base + partner])
                    other_hi = Uint32(carry_hi[base + partner])
                    other_val = other_pk & Uint32(0xFFFF)
                    other_pos = (
                        (
                            begin
                            + Int32((other_pk >> Uint32(16)) | (other_hi << Uint32(16)))
                        )
                        if (other_val != Uint32(0xFF80))
                        else Int32(2147483647)
                    )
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


@cute.jit
def _bitonic_sort_512_packed_u32_to_out(
    out_indices,
    out_values,
    row: Int32,
    carry_packed,
    base: Int32,
    count: Int32,
    begin: Int32,
    tx: Int32,
):
    """Sort up to 512 packed ``(rel_idx_u16 << 16) | bf16_u16`` slots ascending by pos."""
    if tx < Int32(512):
        pos = Int32(2147483647)
        val = Uint32(0xFF80)
        if tx < count:
            pk = Uint32(carry_packed[base + tx])
            raw_val = pk & Uint32(0xFFFF)
            if raw_val != Uint32(0xFF80):
                pos = begin + Int32(pk >> Uint32(16))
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
                    store_pk = (
                        ((Uint32(pos - begin) << Uint32(16)) | val)
                        if (val != Uint32(0xFF80))
                        else Uint32(0x0000FF80)
                    )
                    carry_packed[base + tx] = store_pk
                    cute.arch.barrier(barrier_id=1, number_of_threads=512)
                    partner = tx ^ Int32(stride)
                    other_pk = Uint32(carry_packed[base + partner])
                    other_val = other_pk & Uint32(0xFFFF)
                    other_pos = (
                        (begin + Int32(other_pk >> Uint32(16)))
                        if (other_val != Uint32(0xFF80))
                        else Int32(2147483647)
                    )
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


@cute.jit
def _bitonic_sort_512_regs_pingpong_to_out(
    out_indices,
    out_values,
    row: Int32,
    ids,
    vals_u16,
    pos: Int32,
    val: Uint32,
    tx: Int32,
):
    """Sort 512 register-held (pos, val) pairs using ping-pong [0..511]/[512..1023] SMEM (1 BAR/stage)."""
    smem_stage = 0
    for level in cutlass.range_constexpr(1, 10):
        for stage in cutlass.range_constexpr(level):
            stride = 1 << (level - 1 - stage)
            other_pos = Int32(2147483647)
            other_val = Uint32(0xFF80)
            if cutlass.const_expr(stride < 32):
                other_pos = cute.arch.shuffle_sync_bfly(pos, offset=stride)
                other_val = cute.arch.shuffle_sync_bfly(val, offset=stride)
            else:
                buf_base = Int32((smem_stage & 1) * 512)
                ids[buf_base + tx] = pos
                vals_u16[buf_base + tx] = Uint16(val)
                cute.arch.sync_threads()
                partner = tx ^ Int32(stride)
                other_pos = Int32(ids[buf_base + partner])
                other_val = Uint32(vals_u16[buf_base + partner])
                smem_stage += 1
            ascending = (tx & Int32(1 << level)) == Int32(0)
            lower = (tx & Int32(stride)) == Int32(0)
            take_min = ascending == lower
            if ((pos > other_pos) & take_min) | ((pos < other_pos) & (not take_min)):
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
) -> Int32:
    """Map query row to a valid page-table row (0=identity, 1=request_ids, 2=query_start_loc) or -1."""
    res = row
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
        "state": (torch.int32, (2,)),
    }


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    norm = raw.strip().lower()
    if norm in ("1", "true", "on", "yes"):
        return True
    if norm in ("0", "false", "off", "no"):
        return False
    raise ValueError(f"{name} must be a boolean value, got {raw!r}")


def dsa_decode_port_w309_enabled() -> bool:
    """SM120 default ON: port W30.9 cut_f32/carry5b/pf_vec_w/fast_end speedups to decode."""
    return True


def dsa_mq_merge_split_enabled() -> bool:
    """Return True when MultiQueryFusedMXFP4 uses parallel split-merge for rows <= 64.

    Guarded by ``B12X_DSA_MQ_MERGE_SPLIT`` (default ``"1"``). Splits each row's
    partition merge across ``2..4`` CTAs (``grid=(rows, merge_splits, 1)``) so
    ``M=41..47`` fills SM120 (``47*4=188`` CTAs) and cuts merge latency.
    """
    return _parse_bool_env("B12X_DSA_MQ_MERGE_SPLIT", True)


def dsa_mq_specialize_enabled() -> bool:
    """SM120 default ON: compile-time specialize pool_vec_aligned in MultiQuery."""
    return True


def dsa_mq_hoist_qs_enabled() -> bool:
    """SM120 default ON: hoist vectorized qs_smem scale loads per ql."""
    return True


def dsa_mq_pack4b_enabled() -> bool:
    """SM120 default ON: 4B packed carry fallback when carry5b is disabled."""
    return True


def dsa_mq_cut_f32_enabled() -> bool:
    """SM120 default ON: exact FP32 cut_f32 + vote_any_sync fast-path."""
    return True


def dsa_mq_carry5b_enabled() -> bool:
    """SM120 default ON: lossless 5B split carry + dynamic 2-tile BAR.SYNC skip."""
    return True


def dsa_mq_exact_2wave_enabled() -> bool:
    """SM120 default ON: exact 2-wave variable-q_tile CTA balancing."""
    return True


def dsa_mq_exact_nwave_enabled() -> bool:
    """SM120 default ON: generalized exact-N-wave variable-q_tile CTA balancing."""
    return True


def dsa_mq_reverse_scan_enabled() -> bool:
    """Default OFF: seed-first reverse scan order for prefill fast tiles."""
    return False


def dsa_mq_kload_opt_enabled() -> bool:
    """SM120 default ON: batched K-loads, warp-uniform p0, and cross-tile K prefetch."""
    return True


def dsa_mq_kload_batch_enabled() -> bool:
    """Default OFF: zero-extra-reg K-load batching + Q/cut prefetch."""
    return False


def dsa_mq_fast_merge2_enabled() -> bool:
    """SM120 default ON: specialized 512t merge_kernel for prefill ctas=2."""
    return True


def dsa_mq_prune_dead_batch2_enabled() -> bool:
    """SM120 default ON: prune dead 2-tile BAR-skip tracking when safe_2tile < 512."""
    return True


def dsa_mq_const_evict_enabled() -> bool:
    """SM120 default ON: compile-time evict_k=False specialization for prefill."""
    return True


def dsa_mq_nat_align_enabled() -> bool:
    """SM120 default ON: natural element alignment for prefill MultiQuery pointers."""
    return True


def dsa_mq_fast_index_enabled() -> bool:
    """SM120 default ON: hoist loop-invariant tok0 and use additive pcol0 in K loop."""
    return True


def _dsa_mq_default_sm_count() -> int:
    if torch.cuda.is_available():
        from b12x._lib.utils.device import get_active_sm_count

        return int(get_active_sm_count(torch.device("cuda")))
    return 188


def multiquery_merge_splits(rows: int, ctas: int, sms: int) -> int:
    """Return parallel split-merge CTA count per row in ``{1, 2, 4}`` for dense MultiQuery."""
    rows = int(rows)
    ctas = int(ctas)
    sms = max(1, int(sms))
    if not dsa_mq_merge_split_enabled() or rows < 1 or rows > 64 or ctas < 4:
        return 1
    if rows * 4 <= sms and ctas >= 8:
        return 4
    # Wave 30.10 S3.3: For ctas <= 16 (e.g. M=55 with ctas=13, only 39 KB/row),
    # 1-pass merge avoids the 2nd global .cg roundtrip completely.
    if rows * 2 <= sms and ctas > 16:
        return 2
    return 1


def compute_discrete_waterfill_alloc(
    actual_qs: list[int] | tuple[int, ...],
    tiles512_list: list[int] | tuple[int, ...],
    caps: list[int] | tuple[int, ...],
    total_ctas: int,
) -> list[int]:
    """Reference exact discrete-tile minimax water-filling model.

    The live kernel prologue (``_assign_weighted_req_partition``) uses a fast
    division-free proportional + greedy ``w_g / a_g`` approximation to avoid
    ~9,000 serial integer divisions per CTA.

    Each active group ``g`` starts at ``a_g = 1`` CTA with cost
    ``qmul_g * ceil(T_g / a_g)`` where ``qmul_g = min(aq_g * 5 + 1, 63)``.
    Extra CTAs are granted ONLY in minimal jumps ``a_g -> ceil(T_g / (cur_t - 1))``
    where ``ceil(T_g / a_g)`` strictly decreases (eliminating wasted plateau
    allocations and excess merge partitions).
    """
    n = len(actual_qs)
    alloc = [1 if int(aq) > 0 else 0 for aq in actual_qs]
    qmuls = [
        min(int(aq) * 5 + 1, 63) if (int(aq) > 0 and int(t) > 0) else 0
        for aq, t in zip(actual_qs, tiles512_list, strict=True)
    ]
    eff_caps = [
        max(1, min(int(c), max(1, int(t)))) if int(aq) > 0 else 0
        for aq, t, c in zip(actual_qs, tiles512_list, caps, strict=True)
    ]
    rem = int(total_ctas) - sum(alloc)
    while rem > 0:
        best_g = -1
        best_cost = -1
        best_gain = -1
        best_need = 1
        best_next_a = 0
        for g in range(n):
            a_g = alloc[g]
            c_g = eff_caps[g]
            t_g = int(tiles512_list[g])
            q_g = qmuls[g]
            if a_g <= 0 or a_g >= c_g or q_g <= 0 or t_g <= 1:
                continue
            cur_t = (t_g + a_g - 1) // a_g
            if cur_t <= 1:
                continue
            target_t = cur_t - 1
            next_a = (t_g + target_t - 1) // target_t
            need = next_a - a_g
            if next_a <= c_g and need <= rem:
                cur_cost = q_g * cur_t
                new_t = (t_g + next_a - 1) // next_a
                gain = q_g * (cur_t - new_t)
                if (
                    best_g < 0
                    or cur_cost > best_cost
                    or (cur_cost == best_cost and gain * best_need > best_gain * need)
                ):
                    best_g = g
                    best_cost = cur_cost
                    best_gain = gain
                    best_need = need
                    best_next_a = next_a
        if best_g < 0:
            break
        alloc[best_g] = best_next_a
        rem -= best_need
    return alloc


_MULTIQUERY_MAX_SMEM_BYTES = 101_376
_MULTIQUERY_VALID_Q_TILES = (2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
_DEFAULT_DSA_INDEXER_MIN_KEYS_PER_CTA = 512
_DSA_INDEXER_SMALL_GROUP_EFF_CTA_CAP = 64
_DSA_INDEXER_SMALL_GROUP_LONG_CTX_MIN_EXTENT = 16384
_DSA_INDEXER_SMALL_GROUP_LONG_CTX_CTA_CAP = 188
_MAX_WEIGHTED_REQS = 64
_WEIGHTED_REQ_SMEM_BYTES = 1040  # 3*64*4 + 68*4


def dsa_straggler_balance_enabled() -> bool:
    """SM120 default ON: exact discrete waterfill straggler balancing for MultiQuery decode."""
    return True


def weighted_multiquery_grid(
    rows: int,
    width: int,
    sms: int,
    q_tile: int,
    num_requests: int,
    base_ctas: int,
) -> tuple[bool, int, int]:
    """Return ``(weighted_split, max_req_ctas, launch_ctas)`` for request-aligned decode."""
    if (
        not dsa_straggler_balance_enabled()
        or int(q_tile) > 6
        or int(base_ctas) <= 1
        or int(num_requests) < 2
        or int(num_requests) > _MAX_WEIGHTED_REQS
        or int(sms) < int(num_requests) * 2
        or int(rows) <= int(num_requests)
        or int(rows) > int(num_requests) * int(q_tile)
    ):
        return False, int(base_ctas), 0
    tiles512 = max(1, (int(width) + 511) // 512)
    launch_ctas = min(int(sms), int(num_requests) * tiles512)
    if launch_ctas < int(num_requests):
        return False, int(base_ctas), 0
    cap_ceiling = 48 if int(rows) <= 64 else 32
    max_req_ctas = min(
        tiles512,
        max(int(base_ctas), min(cap_ceiling, launch_ctas - int(num_requests) + 1)),
    )
    if max_req_ctas <= int(base_ctas):
        # Still allow weighted split if launch_ctas > num_requests * base_ctas
        # or if requests have heterogeneous actual_q / KV lengths.
        max_req_ctas = max(int(base_ctas), max_req_ctas)
    return True, int(max_req_ctas), int(launch_ctas)


@cute.jit
def _assign_weighted_req_partition(
    block: Int32,
    total_ctas: Int32,
    tx: Int32,
    request_meta,
    lengths,
    rows: Int32,
    active_val: Int32,
    width: Int32,
    num_requests: Int32,
    req_weight,
    req_cap,
    req_alloc,
    req_prefix,
    *,
    max_req_ctas: cutlass.Constexpr[int],
    min_keys_per_cta: cutlass.Constexpr[int],
) -> tuple[Int32, Int32, Int32]:
    """Deterministic minimax-optimal CTA assignment weighted by (actual_q, extent)."""
    if tx < num_requests:
        gs = Int32(request_meta[tx])
        ge = cutlass.min(Int32(request_meta[tx + Int32(1)]), rows)
        aq = cutlass.max(Int32(0), ge - gs)
        max_ext = Int32(0)
        r = gs
        while r < ge:
            vis = cutlass.min(cutlass.max(Int32(lengths[r]), Int32(0)), active_val)
            ext = cutlass.min(vis, width)
            max_ext = cutlass.max(max_ext, ext)
            r += Int32(1)
        tiles512 = (max_ext + Int32(511)) // Int32(512)
        w = (
            (aq * Int32(5) + Int32(1)) * tiles512
            if (aq > Int32(0)) & (max_ext > Int32(0))
            else Int32(0)
        )
        cap = Int32(0)
        alloc0 = Int32(0)
        if aq > Int32(0):
            c_ext = (max_ext + Int32(min_keys_per_cta - 1)) // Int32(min_keys_per_cta)
            cap = cutlass.max(Int32(1), cutlass.min(Int32(max_req_ctas), c_ext))
            alloc0 = Int32(1)
        req_weight[tx] = w
        req_cap[tx] = cap
        req_alloc[tx] = alloc0
    cute.arch.sync_threads()

    if tx == Int32(0):
        # Wave 27 v2: Keep O(N) proportional pass + division-free remainder pass.
        # Iterative discrete water-filling executed ~9,000 serial integer divisions
        # in the CTA prologue at C=16 (+290..310 us/layer in MultiQuery & Hier local).
        active_reqs = Int32(0)
        total_w = Int64(0)
        g = Int32(0)
        while g < num_requests:
            active_reqs += Int32(req_alloc[g])
            total_w += Int64(req_weight[g])
            g += Int32(1)
        rem = total_ctas - active_reqs
        if (rem > Int32(0)) & (total_w > Int64(0)):
            g = Int32(0)
            while g < num_requests:
                a_g = Int32(req_alloc[g])
                c_g = Int32(req_cap[g])
                w_g = Int64(req_weight[g])
                if (a_g > Int32(0)) & (a_g < c_g) & (w_g > Int64(0)):
                    share = Int32((Int64(rem) * w_g) // total_w)
                    add = cutlass.min(c_g - a_g, share)
                    req_alloc[g] = a_g + add
                g += Int32(1)
            used = Int32(0)
            g = Int32(0)
            while g < num_requests:
                used += Int32(req_alloc[g])
                g += Int32(1)
            rem = total_ctas - used
            while rem > Int32(0):
                best_g = Int32(-1)
                best_w = Int64(0)
                best_a = Int64(1)
                g = Int32(0)
                while g < num_requests:
                    a_g = Int32(req_alloc[g])
                    c_g = Int32(req_cap[g])
                    if (a_g > Int32(0)) & (a_g < c_g):
                        w_g = Int64(req_weight[g])
                        if (best_g < Int32(0)) | (w_g * best_a > best_w * Int64(a_g)):
                            best_g = g
                            best_w = w_g
                            best_a = Int64(a_g)
                    g += Int32(1)
                if best_g < Int32(0):
                    rem = Int32(0)
                else:
                    req_alloc[best_g] = Int32(req_alloc[best_g]) + Int32(1)
                    rem -= Int32(1)
        acc = Int32(0)
        g = Int32(0)
        while g < num_requests:
            req_prefix[g] = acc
            acc += Int32(req_alloc[g])
            g += Int32(1)
        req_prefix[num_requests] = acc
    cute.arch.sync_threads()

    total_used = Int32(req_prefix[num_requests])
    group = Int32(-1)
    partition = Int32(0)
    assigned_ctas = Int32(0)
    if block < total_used:
        lo = Int32(0)
        hi = num_requests
        while lo + Int32(1) < hi:
            mid = (lo + hi) >> Int32(1)
            if Int32(req_prefix[mid]) <= block:
                lo = mid
            else:
                hi = mid
        group = lo
        partition = block - Int32(req_prefix[lo])
        assigned_ctas = Int32(req_alloc[lo])
    return group, partition, assigned_ctas


def dsa_indexer_min_keys_per_cta() -> int:
    """SM120 default: 512 min keys per active K-split CTA."""
    return _DEFAULT_DSA_INDEXER_MIN_KEYS_PER_CTA


def dsa_hier_prefilter_enabled() -> bool:
    """Return True when MultiQuery merge filters part0/part1 against cutoff before trimming.

    Guarded by ``B12X_DSA_HIER_PREFILTER`` (default ``"1"``). Filtering
    candidates against ``cutoff`` in registers before checking the 2048-slot
    carry overflow avoids 10-15x redundant serial ``_trim_smem_u16_512`` calls.
    """
    return _parse_bool_env("B12X_DSA_HIER_PREFILTER", True)


def dsa_small_group_long_ctx_uncap_enabled() -> bool:
    """SM120 default ON: relax C=1/2 CTA cap from 64 to 188 for contexts >= 16384 keys."""
    return True


def compute_multiquery_eff_ctas(
    ctas: int,
    max_extent: int,
    num_groups: int,
    min_keys_per_cta: int = _DEFAULT_DSA_INDEXER_MIN_KEYS_PER_CTA,
    *,
    long_ctx_uncap: bool | None = None,
) -> int:
    """Compute active K-split CTAs matching MultiQuery local_kernel's eff_ctas formula."""
    if int(ctas) <= 1:
        return 1
    eff_cap = int(ctas)
    if int(min_keys_per_cta) < 2048 and int(num_groups) <= 2:
        use_uncap = (
            dsa_small_group_long_ctx_uncap_enabled()
            if long_ctx_uncap is None
            else bool(long_ctx_uncap)
        )
        small_cap = (
            _DSA_INDEXER_SMALL_GROUP_LONG_CTX_CTA_CAP
            if (
                use_uncap
                and int(max_extent) >= _DSA_INDEXER_SMALL_GROUP_LONG_CTX_MIN_EXTENT
            )
            else _DSA_INDEXER_SMALL_GROUP_EFF_CTA_CAP
        )
        eff_cap = min(eff_cap, small_cap)
    return max(
        1,
        min(
            eff_cap,
            (int(max_extent) + int(min_keys_per_cta) - 1) // int(min_keys_per_cta),
        ),
    )


def _multiquery_dense_threads(q_tile: int, threads: int | None = None) -> int:
    if threads is None:
        return 512 if int(q_tile) >= 12 else 1024
    if int(threads) not in (512, 1024):
        raise ValueError(f"multiquery threads must be 512 or 1024, got {threads}")
    return int(threads)


def _multiquery_dense_carry_cap_6b_alias(carry_cap_4b: int) -> int:
    """Max 8-aligned 6 B/slot carry_cap fitting inside a ``carry_cap_4b * 4`` B slab."""
    return ((int(carry_cap_4b) * 4) // 6) // 8 * 8


def _multiquery_dense_carry_cap(
    heads: int,
    q_tile: int,
    threads: int | None = None,
    *,
    pack4b: bool = False,
    carry5b: bool = False,
) -> int:
    eff_threads = _multiquery_dense_threads(q_tile, threads)
    if carry5b and int(q_tile) <= 6:
        # W30.10 S3.1: Decode q_tile <= 6 5B split carry fits carry_cap=2048 for
        # all heads <= 64 (<= 92,608 B <= 101,376 B), giving 1024 headroom slots
        # (safe_2tile=1024 > 512 -> dynamic 2-tile BAR.SYNC skip) and power-of-2 shift.
        return 2048
    if carry5b and int(q_tile) >= 8:
        if eff_threads == 512:
            if int(heads) <= 32:
                if int(q_tile) == 12:
                    return 1184
                if int(q_tile) == 13:
                    return 1056
                if int(q_tile) == 14:
                    return 952
                if int(q_tile) == 15:
                    return 856
                if int(q_tile) >= 16:
                    return 776
            return 952 if int(q_tile) >= 12 else 1280
        if int(heads) <= 32:
            if int(q_tile) >= 11:
                return 1328
            if int(q_tile) == 10:
                return 1512
            if int(q_tile) == 9:
                # q_tile=9, heads<=32, 5 B/slot: carry_cap=1728 uses 101,232 B <= 101,376 B
                # (trim_thresh=1216, safe_2tile=704 -> dynamic 2-tile BAR.SYNC skip).
                return 1728
            return 2000
        if int(q_tile) == 8:
            return 1552
        if int(q_tile) == 9:
            return 1280
    if pack4b and int(q_tile) >= 8:
        if eff_threads == 512:
            if int(heads) <= 32:
                if int(q_tile) == 12:
                    return 1480
                if int(q_tile) == 13:
                    return 1320
                if int(q_tile) == 14:
                    return 1184
                if int(q_tile) == 15:
                    return 1072
                if int(q_tile) >= 16:
                    return 968
            return 1152 if int(q_tile) >= 12 else 1536
        if int(heads) <= 32:
            if int(q_tile) >= 11:
                # q_tile=11, heads<=32, 4 B/slot: carry_cap=1664 uses 101,168 B <= 101,376 B
                # (640 headroom slots, 2-tile BAR.SYNC batching, 6B alias=1104 >= 1024).
                return 1664
            if int(q_tile) == 10:
                return 1888
            if int(q_tile) == 9:
                return 2160
            return 2504
        if int(q_tile) == 8:
            return 1944
        if int(q_tile) == 9:
            return 1600
    if eff_threads == 512:
        # 16 warps score 256 keys/tile:
        #   q_tile=12, heads<=32: carry_cap=960 (192 headroom slots, 99,312 B <= 101,376 B)
        #   q_tile=13, heads<=32: carry_cap=864 ( 96 headroom slots, 99,840 B <= 101,376 B)
        #   q_tile>=14, heads<=32: carry_cap=784 (16 headroom slots, 100,544 B <= 101,376 B)
        if int(heads) <= 32:
            if int(q_tile) == 12:
                return 960
            if int(q_tile) == 13:
                return 864
            if int(q_tile) >= 14:
                return 784
        return 768 if int(q_tile) >= 12 else 1024
    if int(q_tile) >= 11:
        # q_tile=11, heads<=32: carry_cap=1112 reclaims 3,680 B SMEM -> 101,344 B <= 101,376 B
        # (88 headroom slots vs 32 -> 2.75x fewer trims).
        return 1112 if int(heads) <= 32 else 1056
    if int(q_tile) == 10:
        return 1248 if int(heads) <= 32 else 1152
    if int(q_tile) == 9 and int(heads) <= 32:
        # q_tile=9, heads<=32: carry_cap=1440 uses 101,200 B <= 101,376 B
        # (416 headroom slots -> 4.7x fewer trims than q_tile=11).
        return 1440
    if int(q_tile) == 8 and int(heads) > 32:
        return 1152
    return 1280


def _multiquery_dense_smem_bytes(
    heads: int,
    q_tile: int,
    threads: int | None = None,
    *,
    weighted_split: bool = False,
    pack4b: bool = False,
    carry5b: bool = False,
) -> int:
    def _align16(nbytes: int) -> int:
        return ((int(nbytes) + 15) // 16) * 16

    num_ht = (int(heads) + 7) // 8
    weight_pairs_per_row = (int(heads) + 1) // 2
    use_carry5b = bool(carry5b and (int(q_tile) >= 8 or int(q_tile) <= 6))
    use_pack4b = bool((not use_carry5b) and pack4b and int(q_tile) >= 8)
    carry_cap = _multiquery_dense_carry_cap(
        heads, q_tile, threads, pack4b=use_pack4b, carry5b=use_carry5b
    )
    if use_carry5b:
        carry_bytes = _align16(int(q_tile) * carry_cap * 4) + _align16(
            int(q_tile) * carry_cap
        )
    elif use_pack4b:
        carry_bytes = _align16(int(q_tile) * carry_cap * 4)
    else:
        carry_bytes = _align16(int(q_tile) * carry_cap * 2) + _align16(
            int(q_tile) * carry_cap * 4
        )
    scalars_words = (11 + 2 * int(q_tile)) if use_carry5b else (7 + 2 * int(q_tile))
    return (
        _align16(int(q_tile) * num_ht * 128 * 4)
        + _align16(int(q_tile) * num_ht * 8 * 4)
        + _align16(int(q_tile) * weight_pairs_per_row * 4)
        + carry_bytes
        + _align16(1025 * 2)
        + _align16(512 * 2)
        + _align16(scalars_words * 4)
        + _align16(4 * 4)
        + _align16(int(q_tile) * 4)
        + _align16(int(q_tile) * 4)
        + (_WEIGHTED_REQ_SMEM_BYTES if weighted_split else 0)
    )


class MultiQueryFusedMXFP4:
    """Request-grouped multi-query MXFP4 dense scorer and exact top-512 selector.

    Groups up to ``q_tile`` queries in one 1024-thread (or 512-thread for
    ``q_tile >= 12``) CTA so queries sharing physical pages load each 68-byte
    MXFP4 key once into registers and multiply against all grouped queries'
    staged SMEM heads via ``m16n8k64``.
    """

    def __init__(
        self,
        heads: int,
        page_size: int,
        ctas: int = 1,
        q_tile: int = 8,
        use_pdl: bool = False,
        threads: int | None = None,
        min_keys_per_cta: int | None = None,
        prefilter: bool | None = None,
        weighted_split: bool = False,
        launch_ctas: int = 0,
        merge_splits: int = 1,
        specialize_shared_page_table: bool = False,
        specialize_pool_vec_aligned: bool = False,
        hoist_qs_scales: bool | None = None,
        long_ctx_uncap: bool | None = None,
        pack4b: bool | None = None,
        cut_f32: bool | None = None,
        carry5b: bool | None = None,
        exact_2wave: bool | None = None,
        exact_nwave: bool | None = None,
        reverse_scan: bool | None = None,
        kload_opt: bool | None = None,
        kload_batch: bool | None = None,
        const_evict_false: bool | None = None,
        fast_index: bool | None = None,
        fast_merge2: bool | None = None,
        prune_dead_batch2: bool | None = None,
        sm_count: int | None = None,
        decode_port_w309: bool | None = None,
    ):
        if heads < 1 or heads > 64 or 64 % heads:
            raise ValueError("MXFP4 heads must divide 64")
        if page_size < 8 or page_size % 8:
            raise ValueError("MXFP4 page_size must be a positive multiple of eight")
        if not 1 <= ctas < 2**31:
            raise ValueError("invalid multiquery CTA count")
        if q_tile not in _MULTIQUERY_VALID_Q_TILES:
            raise ValueError(
                f"multiquery q_tile must be in {_MULTIQUERY_VALID_Q_TILES}"
            )
        if int(merge_splits) not in (1, 2, 4):
            raise ValueError(
                f"multiquery merge_splits must be in (1, 2, 4), got {merge_splits}"
            )
        eff_min_keys = (
            dsa_indexer_min_keys_per_cta()
            if min_keys_per_cta is None
            else int(min_keys_per_cta)
        )
        if eff_min_keys < 1:
            raise ValueError("min_keys_per_cta must be positive")
        use_weighted = bool(weighted_split and q_tile <= 6 and ctas > 1)
        eff_launch_ctas = (
            int(launch_ctas)
            if (use_weighted and int(launch_ctas) >= 2)
            else (int(ctas) if use_weighted else 0)
        )
        eff_threads = _multiquery_dense_threads(q_tile, threads)
        decode_w309 = bool(
            int(q_tile) <= 6
            and (
                dsa_decode_port_w309_enabled()
                if decode_port_w309 is None
                else bool(decode_port_w309)
            )
        )
        # Wave 30.9 PF30.9-3A(ii) + Wave 30.10 S3.1: lossless 5B split carry
        # (single compile-time path, 24-bit rel idx = 16.7M keys) supersedes
        # dual-path pack4b for prefill (q_tile >= 8) and decode (q_tile <= 6
        # when decode_port_w309=True) unless pack4b=True was explicitly passed.
        eff_carry5b = bool(
            (
                (dsa_mq_carry5b_enabled() and not bool(pack4b))
                if carry5b is None
                else bool(carry5b)
            )
            and (
                (int(q_tile) >= 8 and (int(heads) <= 32 or int(q_tile) <= 9))
                or decode_w309
            )
        )
        # Allow pack4b for all prefill q_tile >= 8 whenever carry5b is disabled
        # or pack4b was explicitly requested.
        eff_pack4b = bool(
            (not eff_carry5b)
            and (dsa_mq_pack4b_enabled() if pack4b is None else bool(pack4b))
            and int(q_tile) >= 8
            and (int(heads) <= 32 or int(q_tile) <= 9)
        )
        smem_bytes = _multiquery_dense_smem_bytes(
            heads,
            q_tile,
            eff_threads,
            weighted_split=use_weighted,
            pack4b=eff_pack4b,
            carry5b=eff_carry5b,
        )
        if smem_bytes > _MULTIQUERY_MAX_SMEM_BYTES:
            raise ValueError(
                f"MultiQueryFusedMXFP4 SMEM ({smem_bytes} B) exceeds "
                f"{_MULTIQUERY_MAX_SMEM_BYTES} B limit for heads={heads}, "
                f"q_tile={q_tile}, threads={eff_threads}"
            )
        self.heads = int(heads)
        self.page_size = int(page_size)
        self.ctas = int(ctas)
        self.q_tile = int(q_tile)
        self.use_pdl = bool(use_pdl)
        self.threads = eff_threads
        self.tile_keys = (eff_threads // 32) * 16
        self.min_keys_per_cta = eff_min_keys
        self.prefilter = (
            dsa_hier_prefilter_enabled() if prefilter is None else bool(prefilter)
        )
        self.weighted_split = use_weighted
        self.launch_ctas = eff_launch_ctas
        self.decode_port_w309 = decode_w309
        self.merge_splits_active = (
            int(merge_splits) if (int(merge_splits) > 1 and self.ctas > 1) else 1
        )
        self.partial_stride = self.ctas + (
            self.merge_splits_active if self.merge_splits_active > 1 else 0
        )
        self.count_stride = self.ctas + (
            self.merge_splits_active + 1 if self.merge_splits_active > 1 else 0
        )
        self.specialize_shared_page_table = bool(specialize_shared_page_table)
        self.specialize_pool_vec_aligned = bool(specialize_pool_vec_aligned)
        self.hoist_qs_scales = (
            dsa_mq_hoist_qs_enabled()
            if hoist_qs_scales is None
            else bool(hoist_qs_scales)
        )
        self.long_ctx_uncap = (
            dsa_small_group_long_ctx_uncap_enabled()
            if long_ctx_uncap is None
            else bool(long_ctx_uncap)
        )
        self.pack4b = eff_pack4b
        self.carry5b = eff_carry5b
        self.cut_f32 = bool(
            (dsa_mq_cut_f32_enabled() and (self.q_tile >= 8 or decode_w309))
            if cut_f32 is None
            else bool(cut_f32)
        )
        self.sm_count = (
            _dsa_mq_default_sm_count() if sm_count is None else max(1, int(sm_count))
        )
        self.exact_2wave = bool(
            (dsa_mq_exact_2wave_enabled() if exact_2wave is None else bool(exact_2wave))
            and self.q_tile >= 8
        )
        self.exact_nwave = bool(
            (dsa_mq_exact_nwave_enabled() if exact_nwave is None else bool(exact_nwave))
            and self.q_tile >= 8
        )
        self.reverse_scan = bool(
            (
                dsa_mq_reverse_scan_enabled()
                if reverse_scan is None
                else bool(reverse_scan)
            )
            and self.q_tile >= 8
        )
        # Wave 32 (#849): gate cross-tile k_prefetch to q_tile >= 10 or non-PDL
        # ctas == 1 at q_tile 8/9 so ELF64 local stack stays <= 32 B on SM120.
        self.k_prefetch = bool(
            (dsa_mq_kload_opt_enabled() if kload_opt is None else bool(kload_opt))
            and (
                self.q_tile >= 10
                or (self.q_tile >= 8 and self.ctas == 1 and not self.use_pdl)
            )
        )
        self.kload_opt = self.k_prefetch
        self.kload_batch = bool(
            (dsa_mq_kload_batch_enabled() if kload_batch is None else bool(kload_batch))
            and self.q_tile >= 8
        )
        self.const_evict_false = bool(
            (
                dsa_mq_const_evict_enabled()
                if const_evict_false is None
                else bool(const_evict_false)
            )
            and self.q_tile >= 8
        )
        self.fast_index = bool(
            (dsa_mq_fast_index_enabled() if fast_index is None else bool(fast_index))
            and self.q_tile >= 8
        )
        self.fast_merge2 = bool(
            (dsa_mq_fast_merge2_enabled() if fast_merge2 is None else bool(fast_merge2))
            and self.q_tile >= 8
            and self.ctas == 2
            and self.merge_splits_active == 1
        )
        self.prune_dead_batch2 = bool(
            (
                dsa_mq_prune_dead_batch2_enabled()
                if prune_dead_batch2 is None
                else bool(prune_dead_batch2)
            )
            and self.q_tile >= 8
        )

    def local_compile_key(self) -> tuple:
        """Return complete compile cache key including Wave 30.8/30.9 prefill toggles."""
        return (
            self.heads,
            self.page_size,
            self.ctas,
            self.q_tile,
            bool(self.use_pdl),
            int(self.min_keys_per_cta),
            bool(self.weighted_split),
            int(self.launch_ctas),
            int(self.merge_splits_active),
            bool(self.specialize_shared_page_table),
            bool(self.specialize_pool_vec_aligned),
            bool(self.hoist_qs_scales),
            bool(self.long_ctx_uncap),
            bool(self.pack4b),
            bool(self.carry5b),
            bool(self.cut_f32),
            bool(self.exact_2wave),
            bool(self.const_evict_false),
            int(self.sm_count) if (self.exact_2wave or self.exact_nwave) else 0,
            *(("fast_index",) if self.fast_index else ()),
            *(("prune_dead_b2",) if self.prune_dead_batch2 else ()),
            *(("decode_port_w309",) if self.decode_port_w309 else ()),
            *(("exact_nwave",) if self.exact_nwave else ()),
            *(("reverse_scan",) if self.reverse_scan else ()),
            *(("kload_opt",) if self.k_prefetch else ()),
            *(("kload_batch",) if self.kload_batch else ()),
        )

    @cute.jit
    def _load_k_token_words(
        self,
        pool,
        pool_base_ptr: Int64,
        p_base: Int64,
        tok: Int32,
        byte_off: Int64,
        lane: Int32,
        evict_k,
        pool_vec_aligned,
    ):
        if cutlass.const_expr(self.specialize_pool_vec_aligned):
            if cutlass.const_expr(self.const_evict_false):
                return _load_k_token_v4(
                    pool_base_ptr + p_base + Int64(tok) * Int64(64), lane, False
                )
            return _load_k_token_v4(
                pool_base_ptr + p_base + Int64(tok) * Int64(64), lane, evict_k
            )
        else:
            a0 = Uint32(0)
            a2 = Uint32(0)
            a1 = Uint32(0)
            a3 = Uint32(0)
            if pool_vec_aligned:
                if cutlass.const_expr(self.const_evict_false):
                    a0, a2, a1, a3 = _load_k_token_v4(
                        pool_base_ptr + p_base + Int64(tok) * Int64(64), lane, False
                    )
                else:
                    a0, a2, a1, a3 = _load_k_token_v4(
                        pool_base_ptr + p_base + Int64(tok) * Int64(64), lane, evict_k
                    )
            else:
                kb = p_base + Int64(tok) * Int64(64) + byte_off
                a0 = _packed_word(pool, kb)
                a2 = _packed_word(pool, kb + Int64(16))
                a1 = _packed_word(pool, kb + Int64(32))
                a3 = _packed_word(pool, kb + Int64(48))
            return a0, a2, a1, a3

    @cute.jit
    def _prefetch_shared_k_tile_raw(
        self,
        pages,
        pool_base_ptr: Int64,
        pool_stride: Int64,
        pool_pages: Int64,
        page_width: Int32,
        pcol0: Int32,
        tok0: Int32,
        lane: Int32,
        evict_k,
        prow_base: Int64 | None = None,
    ):
        """Issue warp-uniform page lookup + batched LDG.128(tok0, tok0+8) + LDG.32(sfa).

        Contains ZERO warp-collective shuffles inside the ``p0_valid`` branch so
        ``ptxas`` never emits ``BRA.DIV``/``BSYNC`` or spills to local stack.
        """
        p0 = Int32(-1)
        pcol0_u = cute.arch.make_warp_uniform(pcol0)
        if pcol0_u < page_width:
            p_off0 = (
                prow_base + Int64(pcol0_u)
                if cutlass.const_expr(prow_base is not None)
                else Int64(pcol0_u)
            )
            raw_p0 = Int32(pages[p_off0])
            if (raw_p0 >= Int32(0)) & (Int64(raw_p0) < pool_pages):
                p0 = raw_p0
        p0 = cute.arch.make_warp_uniform(p0)
        p0_valid = p0 >= Int32(0)
        r0_0 = Uint32(0)
        r0_1 = Uint32(0)
        r0_2 = Uint32(0)
        r0_3 = Uint32(0)
        r1_0 = Uint32(0)
        r1_1 = Uint32(0)
        r1_2 = Uint32(0)
        r1_3 = Uint32(0)
        sfa = Uint32(0x7F7F7F7F)
        if p0_valid:
            p0_base = Int64(p0) * pool_stride
            tok0_ptr = pool_base_ptr + p0_base + Int64(tok0) * Int64(64)
            tok1_ptr = tok0_ptr + Int64(512)
            s_tok = tok0 + ((lane & Int32(1)) << Int32(3))
            sfa_ptr = (
                pool_base_ptr
                + p0_base
                + Int64(self.page_size * 64)
                + Int64(s_tok) * Int64(4)
            )
            if cutlass.const_expr(self.const_evict_false):
                r0_0, r0_1, r0_2, r0_3 = _ld_k_token_v4_raw(tok0_ptr, lane, False)
                r1_0, r1_1, r1_2, r1_3 = _ld_k_token_v4_raw(tok1_ptr, lane, False)
            else:
                r0_0, r0_1, r0_2, r0_3 = _ld_k_token_v4_raw(tok0_ptr, lane, evict_k)
                r1_0, r1_1, r1_2, r1_3 = _ld_k_token_v4_raw(tok1_ptr, lane, evict_k)
            sfa = ld_global_nc_u32(sfa_ptr)
        return (
            p0_valid,
            r0_0,
            r0_1,
            r0_2,
            r0_3,
            r1_0,
            r1_1,
            r1_2,
            r1_3,
            sfa,
        )

    @cute.jit
    def _load_shared_k_tile(
        self,
        pages,
        pool,
        pool_base_ptr: Int64,
        pool_stride: Int64,
        pool_pages: Int64,
        page_width: Int32,
        base_col: Int32,
        end: Int32,
        pcol0: Int32,
        pcol1: Int32,
        tok0: Int32,
        tok1: Int32,
        byte_off: Int64,
        lane: Int32,
        lane_is_even,
        evict_k,
        pool_vec_aligned,
        prow_base: Int64 | None = None,
        skip_end_check: cutlass.Constexpr[bool] = False,
    ):
        if cutlass.const_expr(
            (self.kload_batch or self.k_prefetch)
            and self.page_size % 16 == 0
            and self.specialize_pool_vec_aligned
        ):
            in_bounds = (
                cutlass.Boolean(True)
                if cutlass.const_expr(skip_end_check)
                else (cute.arch.make_warp_uniform(base_col) < end)
            )
            p0_valid = cutlass.Boolean(False)
            r0_0 = Uint32(0)
            r0_1 = Uint32(0)
            r0_2 = Uint32(0)
            r0_3 = Uint32(0)
            r1_0 = Uint32(0)
            r1_1 = Uint32(0)
            r1_2 = Uint32(0)
            r1_3 = Uint32(0)
            sfa = Uint32(0x7F7F7F7F)
            if in_bounds:
                (
                    p0_valid,
                    r0_0,
                    r0_1,
                    r0_2,
                    r0_3,
                    r1_0,
                    r1_1,
                    r1_2,
                    r1_3,
                    sfa,
                ) = self._prefetch_shared_k_tile_raw(
                    pages,
                    pool_base_ptr,
                    pool_stride,
                    pool_pages,
                    page_width,
                    pcol0,
                    tok0,
                    lane,
                    evict_k,
                    prow_base=prow_base,
                )
            a0_0, a2_0, a0_1, a2_1 = _transpose_k_token_v4(r0_0, r0_1, r0_2, r0_3, lane)
            a1_0, a3_0, a1_1, a3_1 = _transpose_k_token_v4(r1_0, r1_1, r1_2, r1_3, lane)
            return (
                p0_valid,
                p0_valid,
                a0_0,
                a2_0,
                a0_1,
                a2_1,
                a1_0,
                a3_0,
                a1_1,
                a3_1,
                sfa,
            )
        p0 = Int32(-1)
        p1 = Int32(-1)
        p0_valid = cutlass.Boolean(False)
        p1_valid = cutlass.Boolean(False)
        a0_0 = Uint32(0)
        a2_0 = Uint32(0)
        a0_1 = Uint32(0)
        a2_1 = Uint32(0)
        a1_0 = Uint32(0)
        a3_0 = Uint32(0)
        a1_1 = Uint32(0)
        a3_1 = Uint32(0)
        sfa = Uint32(0x7F7F7F7F)
        in_bounds = (
            cutlass.Boolean(True)
            if cutlass.const_expr(skip_end_check)
            else (base_col < end)
        )
        if in_bounds:
            if pcol0 < page_width:
                p_off0 = (
                    prow_base + Int64(pcol0)
                    if cutlass.const_expr(prow_base is not None)
                    else Int64(pcol0)
                )
                raw_p0 = Int32(pages[p_off0])
                if (raw_p0 >= Int32(0)) & (Int64(raw_p0) < pool_pages):
                    p0 = raw_p0
            if cutlass.const_expr(self.page_size % 16 == 0):
                p0_valid = p0 >= Int32(0)
                p1_valid = p0_valid
                if p0_valid:
                    p0_base = Int64(p0) * pool_stride
                    a0_0, a2_0, a0_1, a2_1 = self._load_k_token_words(
                        pool,
                        pool_base_ptr,
                        p0_base,
                        tok0,
                        byte_off,
                        lane,
                        evict_k,
                        pool_vec_aligned,
                    )
                    a1_0, a3_0, a1_1, a3_1 = self._load_k_token_words(
                        pool,
                        pool_base_ptr,
                        p0_base,
                        tok0 + Int32(8),
                        byte_off,
                        lane,
                        evict_k,
                        pool_vec_aligned,
                    )
                    s_tok = tok0 + ((lane & Int32(1)) << Int32(3))
                    sfa = _packed_word(
                        pool,
                        p0_base + Int64(self.page_size * 64) + Int64(s_tok) * Int64(4),
                    )
            else:
                p1 = p0
                if cutlass.const_expr(self.page_size == 8):
                    p1 = Int32(-1)
                    if pcol1 < page_width:
                        p_off1 = (
                            prow_base + Int64(pcol1)
                            if cutlass.const_expr(prow_base is not None)
                            else Int64(pcol1)
                        )
                        raw_p1 = Int32(pages[p_off1])
                        if (raw_p1 >= Int32(0)) & (Int64(raw_p1) < pool_pages):
                            p1 = raw_p1
                elif pcol1 != pcol0:
                    p1 = Int32(-1)
                    if pcol1 < page_width:
                        p_off1 = (
                            prow_base + Int64(pcol1)
                            if cutlass.const_expr(prow_base is not None)
                            else Int64(pcol1)
                        )
                        raw_p1 = Int32(pages[p_off1])
                        if (raw_p1 >= Int32(0)) & (Int64(raw_p1) < pool_pages):
                            p1 = raw_p1
                p0_valid = p0 >= Int32(0)
                p1_valid = p1 >= Int32(0)
                if p0_valid:
                    p0_base = Int64(p0) * pool_stride
                    a0_0, a2_0, a0_1, a2_1 = self._load_k_token_words(
                        pool,
                        pool_base_ptr,
                        p0_base,
                        tok0,
                        byte_off,
                        lane,
                        evict_k,
                        pool_vec_aligned,
                    )
                    if lane_is_even:
                        sfa = _packed_word(
                            pool,
                            p0_base
                            + Int64(self.page_size * 64)
                            + Int64(tok0) * Int64(4),
                        )
                if p1_valid:
                    p1_base = Int64(p1) * pool_stride
                    a1_0, a3_0, a1_1, a3_1 = self._load_k_token_words(
                        pool,
                        pool_base_ptr,
                        p1_base,
                        tok1,
                        byte_off,
                        lane,
                        evict_k,
                        pool_vec_aligned,
                    )
                    if not lane_is_even:
                        sfa = _packed_word(
                            pool,
                            p1_base
                            + Int64(self.page_size * 64)
                            + Int64(tok1) * Int64(4),
                        )
        return (
            p0_valid,
            p1_valid,
            a0_0,
            a2_0,
            a0_1,
            a2_1,
            a1_0,
            a3_0,
            a1_1,
            a3_1,
            sfa,
        )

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
        grid_groups = Int64(0)
        if request_mode == Int32(2):
            grid_groups = _qstart_max_groups(rows, num_requests, self.q_tile)
        else:
            base_groups = (Int64(rows) + Int64(self.q_tile - 1)) // Int64(self.q_tile)
            grid_groups = base_groups
            if cutlass.const_expr(self.exact_nwave and self.q_tile >= 8):
                base_ctas = base_groups * Int64(self.ctas)
                n_waves = (base_ctas + Int64(self.sm_count - 1)) // Int64(self.sm_count)
                target_groups = (n_waves * Int64(self.sm_count)) // Int64(self.ctas)
                if (
                    (target_groups > Int64(0))
                    & (Int64(rows) >= target_groups * Int64(self.q_tile - 1))
                    & (Int64(rows) < target_groups * Int64(self.q_tile))
                ):
                    grid_groups = target_groups
            elif cutlass.const_expr(self.exact_2wave and self.q_tile >= 8):
                target_groups = Int64((2 * self.sm_count) // self.ctas)
                if (
                    (target_groups > Int64(0))
                    & (Int64(rows) >= target_groups * Int64(self.q_tile - 1))
                    & (Int64(rows) < target_groups * Int64(self.q_tile))
                ):
                    grid_groups = target_groups
        grid_x = grid_groups * Int64(self.ctas)
        if cutlass.const_expr(self.q_tile <= 6):
            use_req_aligned = (
                (request_mode == Int32(2))
                & (num_requests > Int32(0))
                & (rows > num_requests)
                & (Int64(rows) <= Int64(num_requests) * Int64(self.q_tile))
            )
            num_groups = (
                Int64(num_requests)
                if use_req_aligned
                else (
                    _qstart_max_groups(rows, num_requests, self.q_tile)
                    if request_mode == Int32(2)
                    else (Int64(rows) + Int64(self.q_tile - 1)) // Int64(self.q_tile)
                )
            )
            grid_x = num_groups * Int64(self.ctas)
            if cutlass.const_expr(self.weighted_split):
                use_weighted = (
                    use_req_aligned
                    & (num_requests >= Int32(2))
                    & (num_requests <= Int32(_MAX_WEIGHTED_REQS))
                    & (Int32(self.launch_ctas) >= num_requests)
                )
                if use_weighted:
                    grid_x = Int64(self.launch_ctas)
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
            grid=(grid_x, 1, 1),
            block=(self.threads, 1, 1),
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
            block=(512 if self.fast_merge2 else 1024, 1, 1),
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
        gx_u, _, _ = cute.arch.grid_dim()
        tx = Int32(tx_u)
        block = Int32(bx_u)
        warp = (
            cute.arch.make_warp_uniform(tx // Int32(32))
            if cutlass.const_expr(self.kload_batch or self.k_prefetch)
            else (tx // Int32(32))
        )
        lane = tx % Int32(32)
        # Reverse LPT group dispatch schedules longest causal-triangle groups first.
        num_groups = Int32(gx_u) // Int32(self.ctas)
        group = num_groups - Int32(1) - (block // Int32(self.ctas))
        partition = block % Int32(self.ctas)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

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
                    z += Int32(self.threads)

        smem = cutlass.utils.SmemAllocator()
        num_ht = (self.heads + 7) // 8
        weight_pairs_per_row = (self.heads + 1) // 2
        carry_cap = _multiquery_dense_carry_cap(
            self.heads,
            self.q_tile,
            self.threads,
            pack4b=self.pack4b,
            carry5b=self.carry5b,
        )
        carry_cap_6b = (
            _multiquery_dense_carry_cap_6b_alias(carry_cap)
            if self.pack4b
            else carry_cap
        )
        trim_flag_off = Int32(4 + 2 * self.q_tile)
        high_flag_off = Int32(7 + 2 * self.q_tile)
        skip_sync_off = Int32(10 + 2 * self.q_tile)
        scalars_words = (
            (11 + 2 * self.q_tile) if self.carry5b else (7 + 2 * self.q_tile)
        )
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
        if cutlass.const_expr(self.carry5b):
            carry_lo = smem.allocate_tensor(
                Uint32, cute.make_layout((self.q_tile * carry_cap,)), byte_alignment=16
            )
            carry_hi = smem.allocate_tensor(
                Uint8, cute.make_layout((self.q_tile * carry_cap,)), byte_alignment=16
            )
            carry_packed = None
            carry_val = None
            carry_idx = None
        elif cutlass.const_expr(self.pack4b):
            carry_lo = None
            carry_hi = None
            carry_packed = smem.allocate_tensor(
                Uint32, cute.make_layout((self.q_tile * carry_cap,)), byte_alignment=16
            )
            # Zero-extra-SMEM 6 B/slot fallback views inside the same slab for cta_span > 65536.
            carry_val = cute.make_tensor(
                cute.recast_ptr(carry_packed.iterator, dtype=Uint16),
                cute.make_layout((self.q_tile * carry_cap_6b,)),
            )
            carry_idx = cute.make_tensor(
                cute.recast_ptr(
                    carry_packed.iterator + Int32((self.q_tile * carry_cap_6b) // 2),
                    dtype=Int32,
                ),
                cute.make_layout((self.q_tile * carry_cap_6b,)),
            )
        else:
            carry_lo = None
            carry_hi = None
            carry_packed = None
            carry_val = smem.allocate_tensor(
                Uint16, cute.make_layout((self.q_tile * carry_cap,)), byte_alignment=16
            )
            carry_idx = smem.allocate_tensor(
                Int32, cute.make_layout((self.q_tile * carry_cap,)), byte_alignment=16
            )
        hist = smem.allocate_tensor(
            Uint16, cute.make_layout((1025,)), byte_alignment=16
        )
        out_slots = smem.allocate_tensor(
            Uint16, cute.make_layout((512,)), byte_alignment=16
        )
        scalars = smem.allocate_tensor(
            Int32, cute.make_layout((scalars_words,)), byte_alignment=16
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
        if cutlass.const_expr(self.weighted_split):
            req_weight = smem.allocate_tensor(
                Int32, cute.make_layout((_MAX_WEIGHTED_REQS,)), byte_alignment=16
            )
            req_cap = smem.allocate_tensor(
                Int32, cute.make_layout((_MAX_WEIGHTED_REQS,)), byte_alignment=16
            )
            req_alloc = smem.allocate_tensor(
                Int32, cute.make_layout((_MAX_WEIGHTED_REQS,)), byte_alignment=16
            )
            req_prefix = smem.allocate_tensor(
                Int32, cute.make_layout((_MAX_WEIGHTED_REQS + 4,)), byte_alignment=16
            )
        scalars_addr = shared_ptr_to_u32(scalars.iterator)
        q_smem_addr = shared_ptr_to_u32(q_smem.iterator)
        qs_smem_addr = shared_ptr_to_u32(qs_smem.iterator)
        w_smem_addr = shared_ptr_to_u32(w_smem.iterator)
        pf_vec_w = (
            (self.q_tile >= 8 or self.decode_port_w309)
            and self.heads == 32
            and num_ht == 4
        )

        active_val = cutlass.max(Int32(active[0]), Int32(0))
        q_base_ptr = get_ptr_as_int64(q, Int64(0))
        qs_base_ptr = get_ptr_as_int64(qs, Int64(0))
        pool_base_ptr = get_ptr_as_int64(pool, Int64(0))
        q_aligned4 = (q_base_ptr & Int64(3)) == Int64(0)
        qs_aligned4 = (qs_base_ptr & Int64(3)) == Int64(0)
        pool_vec_aligned = ((pool_base_ptr & Int64(15)) == Int64(0)) & (
            (pool_stride & Int64(15)) == Int64(0)
        )

        use_weighted = cutlass.Boolean(False)
        use_weighted_fallback = cutlass.Boolean(False)
        use_qstart_warp = cutlass.Boolean(False)
        assigned_ctas = Int32(0)
        group_start = Int32(0)
        group_end = Int32(0)
        group_prow = Int32(-2)
        if cutlass.const_expr(self.q_tile <= 6):
            host_use_req_aligned = (
                (request_mode == Int32(2))
                & (num_requests > Int32(0))
                & (rows > num_requests)
                & (Int64(rows) <= Int64(num_requests) * Int64(self.q_tile))
            )
            use_req_aligned = host_use_req_aligned
            if use_req_aligned:
                use_req_aligned = (Int32(request_meta[0]) == Int32(0)) & (
                    Int32(request_meta[num_requests]) >= rows
                )
            if (request_mode == Int32(2)) & (not host_use_req_aligned):
                use_qstart_warp = cutlass.Boolean(True)
                if warp == Int32(0):
                    _resolve_qstart_group_warp(
                        group,
                        rows,
                        request_meta,
                        num_requests,
                        self.q_tile,
                        lane,
                        group_meta,
                    )
                cute.arch.sync_threads()
                group_start = Int32(group_meta[0])
                group_end = Int32(group_meta[1])
                group_prow = Int32(group_meta[2])
            elif cutlass.const_expr(self.weighted_split):
                host_use_weighted = (
                    host_use_req_aligned
                    & (num_requests >= Int32(2))
                    & (num_requests <= Int32(_MAX_WEIGHTED_REQS))
                    & (Int32(self.launch_ctas) >= num_requests)
                )
                use_weighted = host_use_weighted & use_req_aligned
                if use_weighted:
                    num_groups = num_requests
                    group, partition, assigned_ctas = _assign_weighted_req_partition(
                        block,
                        Int32(gx_u),
                        tx,
                        request_meta,
                        lengths,
                        rows,
                        active_val,
                        width,
                        num_requests,
                        req_weight,
                        req_cap,
                        req_alloc,
                        req_prefix,
                        max_req_ctas=self.ctas,
                        min_keys_per_cta=self.min_keys_per_cta,
                    )
                    if group >= Int32(0):
                        group_start = Int32(request_meta[group])
                        group_end = cutlass.min(
                            Int32(request_meta[group + Int32(1)]), rows
                        )
                    else:
                        group_start = Int32(0)
                        group_end = Int32(0)
                elif host_use_weighted:
                    # Host launched grid_x = self.launch_ctas, but device validation
                    # rejected request-aligned mode (e.g., padded query_start_loc).
                    # Uniformly partition [0, ceil(rows / q_tile)) across gx_u CTAs
                    # so all rows are covered and remainder CTAs stay idle.
                    use_weighted_fallback = cutlass.Boolean(True)
                    base_groups = (rows + Int32(self.q_tile - 1)) // Int32(self.q_tile)
                    if base_groups > Int32(0):
                        ctas_per_group = cutlass.max(
                            Int32(1),
                            cutlass.min(Int32(self.ctas), Int32(gx_u) // base_groups),
                        )
                        active_ctas = base_groups * ctas_per_group
                        if block < active_ctas:
                            num_groups = base_groups
                            group = base_groups - Int32(1) - (block // ctas_per_group)
                            partition = block % ctas_per_group
                            assigned_ctas = ctas_per_group
                            group_start = group * Int32(self.q_tile)
                            group_end = cutlass.min(
                                group_start + Int32(self.q_tile), rows
                            )
                        else:
                            group = Int32(-1)
                            partition = Int32(0)
                            assigned_ctas = Int32(0)
                            group_start = Int32(0)
                            group_end = Int32(0)
                    else:
                        group = Int32(-1)
                        partition = Int32(0)
                        assigned_ctas = Int32(0)
                        group_start = Int32(0)
                        group_end = Int32(0)
                else:
                    if group >= Int32(0):
                        group_start = (
                            Int32(request_meta[group])
                            if use_req_aligned
                            else group * Int32(self.q_tile)
                        )
                        group_end = (
                            cutlass.min(Int32(request_meta[group + Int32(1)]), rows)
                            if use_req_aligned
                            else cutlass.min(group_start + Int32(self.q_tile), rows)
                        )
                    else:
                        group_start = Int32(0)
                        group_end = Int32(0)
            else:
                if group >= Int32(0):
                    group_start = (
                        Int32(request_meta[group])
                        if use_req_aligned
                        else group * Int32(self.q_tile)
                    )
                    group_end = (
                        cutlass.min(Int32(request_meta[group + Int32(1)]), rows)
                        if use_req_aligned
                        else cutlass.min(group_start + Int32(self.q_tile), rows)
                    )
                else:
                    group_start = Int32(0)
                    group_end = Int32(0)
        else:
            use_req_aligned = False
            if request_mode == Int32(2):
                use_qstart_warp = cutlass.Boolean(True)
                if warp == Int32(0):
                    _resolve_qstart_group_warp(
                        group,
                        rows,
                        request_meta,
                        num_requests,
                        self.q_tile,
                        lane,
                        group_meta,
                    )
                cute.arch.sync_threads()
                group_start = Int32(group_meta[0])
                group_end = Int32(group_meta[1])
                group_prow = Int32(group_meta[2])
            elif cutlass.const_expr(self.exact_nwave):
                base_groups_d = (rows + Int32(self.q_tile - 1)) // Int32(self.q_tile)
                base_ctas_d = base_groups_d * Int32(self.ctas)
                n_waves_d = (base_ctas_d + Int32(self.sm_count - 1)) // Int32(
                    self.sm_count
                )
                target_groups = (n_waves_d * Int32(self.sm_count)) // Int32(self.ctas)
                if (
                    (target_groups > Int32(0))
                    & (rows >= target_groups * Int32(self.q_tile - 1))
                    & (rows < target_groups * Int32(self.q_tile))
                ):
                    g_rank = block // Int32(self.ctas)
                    heavy_groups = rows - target_groups * Int32(self.q_tile - 1)
                    light_groups = target_groups - heavy_groups
                    # Place light (q_tile-1) groups on the longest causal extents
                    # (highest row indices, launched first at g_rank=0) and heavy
                    # (q_tile) groups on the shorter causal extents to cut wave tail.
                    if g_rank < light_groups:
                        group_end = rows - g_rank * Int32(self.q_tile - 1)
                        group_start = group_end - Int32(self.q_tile - 1)
                    else:
                        rem_rank = g_rank - light_groups
                        group_end = (heavy_groups - rem_rank) * Int32(self.q_tile)
                        group_start = group_end - Int32(self.q_tile)
                else:
                    group_start = group * Int32(self.q_tile)
                    group_end = cutlass.min(group_start + Int32(self.q_tile), rows)
            elif cutlass.const_expr(self.exact_2wave):
                target_groups = Int32((2 * self.sm_count) // self.ctas)
                if (
                    (target_groups > Int32(0))
                    & (rows >= target_groups * Int32(self.q_tile - 1))
                    & (rows < target_groups * Int32(self.q_tile))
                ):
                    g_rank = block // Int32(self.ctas)
                    heavy_groups = rows - target_groups * Int32(self.q_tile - 1)
                    if g_rank < heavy_groups:
                        group_end = rows - g_rank * Int32(self.q_tile)
                        group_start = group_end - Int32(self.q_tile)
                    else:
                        light_groups = target_groups - heavy_groups
                        rem_rank = g_rank - heavy_groups
                        group_end = (light_groups - rem_rank) * Int32(self.q_tile - 1)
                        group_start = group_end - Int32(self.q_tile - 1)
                else:
                    group_start = group * Int32(self.q_tile)
                    group_end = cutlass.min(group_start + Int32(self.q_tile), rows)
            else:
                group_start = group * Int32(self.q_tile)
                group_end = cutlass.min(group_start + Int32(self.q_tile), rows)

        byte_off = Int64(lane & Int32(3)) * Int64(4)
        lt_mask = (Uint32(1) << Uint32(lane)) - Uint32(1)
        lane_is_out = (lane & Int32(3)) == Int32(0)
        lane_is_even = (lane & Int32(1)) == Int32(0)
        lane_row = lane >> Int32(2)
        lane_w_off = lane & Int32(3)
        q_smem_lane_addr = q_smem_addr + Uint32(lane << Int32(4))
        qs_smem_lane_addr = qs_smem_addr + Uint32(
            (lane_row * Int32(num_ht)) << Int32(2)
        )
        w_smem_lane_addr = w_smem_addr + Uint32(lane_w_off << Int32(4))

        row_base = group_start
        while row_base < group_end:
            row_end = cutlass.min(row_base + Int32(self.q_tile), group_end)
            actual_q = row_end - row_base
            if tx < actual_q:
                r = row_base + tx
                vis = cutlass.min(cutlass.max(Int32(lengths[r]), Int32(0)), active_val)
                ext = cutlass.min(vis, width)
                prow = Int32(-1)
                if use_qstart_warp:
                    prow = group_prow
                elif cutlass.const_expr(self.q_tile <= 6):
                    prow = (
                        group
                        if use_req_aligned
                        else _resolve_request_row(
                            r, request_meta, request_mode, num_requests
                        )
                    )
                else:
                    prow = _resolve_request_row(
                        r, request_meta, request_mode, num_requests
                    )
                q_extents[tx] = ext
                q_page_rows[tx] = prow
                _smem_st_i32(scalars_addr, Int32(4) + tx, Int32(0))
                if cutlass.const_expr(self.cut_f32):
                    _smem_st_u32(
                        scalars_addr, Int32(4 + self.q_tile) + tx, Uint32(0xFF7F8000)
                    )
                else:
                    _smem_st_i32(
                        scalars_addr, Int32(4 + self.q_tile) + tx, Int32(0x007F)
                    )
            if tx < Int32(3):
                _smem_st_i32(scalars_addr, trim_flag_off + tx, Int32(0))
                if cutlass.const_expr(self.carry5b):
                    _smem_st_i32(scalars_addr, high_flag_off + tx, Int32(0))
            cute.arch.sync_threads()

            max_extent = Int32(0)
            min_extent = Int32(0x7FFFFFFF)
            prow0_chk = (
                Int32(q_page_rows[Int32(0)]) if actual_q > Int32(0) else Int32(0)
            )
            uniform_prow = cutlass.Boolean(True)
            for ql in cutlass.range(actual_q, unroll=1):
                eq_init = Int32(q_extents[ql])
                max_extent = cutlass.max(max_extent, eq_init)
                min_extent = cutlass.min(min_extent, eq_init)
                if cutlass.const_expr(pf_vec_w):
                    if Int32(q_page_rows[ql]) != prow0_chk:
                        uniform_prow = cutlass.Boolean(False)
            eff_ctas = Int32(1)
            if cutlass.const_expr(self.ctas > 1):
                if cutlass.const_expr(self.weighted_split):
                    if use_weighted:
                        eff_ctas = assigned_ctas
                    else:
                        eff_cap = (
                            assigned_ctas if use_weighted_fallback else Int32(self.ctas)
                        )
                        if cutlass.const_expr(self.min_keys_per_cta < 2048):
                            if num_groups <= Int32(2):
                                small_cap = Int32(_DSA_INDEXER_SMALL_GROUP_EFF_CTA_CAP)
                                if cutlass.const_expr(self.long_ctx_uncap):
                                    if max_extent >= Int32(
                                        _DSA_INDEXER_SMALL_GROUP_LONG_CTX_MIN_EXTENT
                                    ):
                                        small_cap = Int32(
                                            _DSA_INDEXER_SMALL_GROUP_LONG_CTX_CTA_CAP
                                        )
                                eff_cap = cutlass.min(eff_cap, small_cap)
                        eff_ctas = cutlass.max(
                            Int32(1),
                            cutlass.min(
                                eff_cap,
                                (max_extent + Int32(self.min_keys_per_cta - 1))
                                // Int32(self.min_keys_per_cta),
                            ),
                        )
                else:
                    eff_cap = Int32(self.ctas)
                    if cutlass.const_expr(self.min_keys_per_cta < 2048):
                        if num_groups <= Int32(2):
                            small_cap = Int32(_DSA_INDEXER_SMALL_GROUP_EFF_CTA_CAP)
                            if cutlass.const_expr(self.long_ctx_uncap):
                                if max_extent >= Int32(
                                    _DSA_INDEXER_SMALL_GROUP_LONG_CTX_MIN_EXTENT
                                ):
                                    small_cap = Int32(
                                        _DSA_INDEXER_SMALL_GROUP_LONG_CTX_CTA_CAP
                                    )
                            eff_cap = cutlass.min(eff_cap, small_cap)
                    eff_ctas = cutlass.max(
                        Int32(1),
                        cutlass.min(
                            eff_cap,
                            (max_extent + Int32(self.min_keys_per_cta - 1))
                            // Int32(self.min_keys_per_cta),
                        ),
                    )

            if partition >= eff_ctas:
                if cutlass.const_expr(self.ctas > 1):
                    if tx < actual_q:
                        partial_counts[
                            Int64(row_base + tx) * Int64(self.count_stride)
                            + Int64(partition)
                        ] = Int32(0)
            else:
                total_q_words = actual_q * Int32(num_ht * 128)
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
                    if h < Int32(self.heads):
                        bbase = (Int64(r) * Int64(self.heads) + Int64(h)) * Int64(
                            64
                        ) + Int64(w_in_h) * Int64(4)
                        if q_aligned4:
                            word = ld_global_nc_u32(q_base_ptr + bbase)
                        else:
                            word = (
                                Uint32(q[bbase])
                                | (Uint32(q[bbase + Int64(1)]) << Uint32(8))
                                | (Uint32(q[bbase + Int64(2)]) << Uint32(16))
                                | (Uint32(q[bbase + Int64(3)]) << Uint32(24))
                            )
                    q_smem[idx] = word
                    idx += Int32(self.threads)

                total_qs_words = actual_q * Int32(num_ht * 8)
                idx = tx
                while idx < total_qs_words:
                    ql = idx // Int32(num_ht * 8)
                    h = idx - ql * Int32(num_ht * 8)
                    r = row_base + ql
                    word = Uint32(0x7F7F7F7F)
                    if h < Int32(self.heads):
                        sbase = (Int64(r) * Int64(self.heads) + Int64(h)) * Int64(4)
                        if qs_aligned4:
                            word = ld_global_nc_u32(qs_base_ptr + sbase)
                        else:
                            word = (
                                Uint32(qs[sbase])
                                | (Uint32(qs[sbase + Int64(1)]) << Uint32(8))
                                | (Uint32(qs[sbase + Int64(2)]) << Uint32(16))
                                | (Uint32(qs[sbase + Int64(3)]) << Uint32(24))
                            )
                    if cutlass.const_expr(self.hoist_qs_scales):
                        ht_s = h >> Int32(3)
                        lr_s = h & Int32(7)
                        qs_smem[
                            ql * Int32(num_ht * 8) + lr_s * Int32(num_ht) + ht_s
                        ] = word
                    else:
                        qs_smem[idx] = word
                    idx += Int32(self.threads)

                total_w_words = actual_q * Int32(weight_pairs_per_row)
                idx = tx
                while idx < total_w_words:
                    ql = idx // Int32(weight_pairs_per_row)
                    pair = idx - ql * Int32(weight_pairs_per_row)
                    r = row_base + ql
                    w0 = weights[Int64(r) * Int64(self.heads) + Int64(pair * Int32(2))]
                    w1 = BFloat16(0)
                    if cutlass.const_expr(self.heads != 1):
                        w1 = weights[
                            Int64(r) * Int64(self.heads)
                            + Int64(pair * Int32(2) + Int32(1))
                        ]
                    if cutlass.const_expr(pf_vec_w):
                        ht_w = pair >> Int32(2)
                        lw_w = pair & Int32(3)
                        w_smem[ql * Int32(16) + lw_w * Int32(4) + ht_w] = (
                            _fused_bf16_pack_weights(w0, w1)
                        )
                    else:
                        w_smem[idx] = _fused_bf16_pack_weights(w0, w1)
                    idx += Int32(self.threads)

                cute.arch.sync_threads()

                # P1 / DN29-4: Stream-evict K (.cs) when there is no cross-group
                # L2 reuse (num_groups <= 2) OR the aggregate distinct-request K
                # footprint exceeds ~96 MiB of SM120's 128 MiB L2 cache
                # (e.g. C=16 128K = 16 * 8.9 MiB = 142.6 MiB > 96 MiB, while
                # shared-page-table prefill keeps k_pool_groups=1 for L2 reuse).
                shared_page_table = (page_row_stride == Int64(0)) & (
                    request_mode == Int32(0)
                )
                if cutlass.const_expr(self.const_evict_false):
                    evict_k = False
                else:
                    k_pool_groups = (
                        Int64(1)
                        if shared_page_table
                        else Int64(cutlass.max(num_requests, Int32(1)))
                    )
                    evict_k = (
                        (num_groups <= Int32(2)) & (max_extent > Int32(16384))
                    ) | (
                        k_pool_groups * Int64(max_extent) * Int64(68)
                        > Int64(96 * 1024 * 1024)
                    )
                total_tiles16 = (max_extent + Int32(15)) // Int32(16)
                begin = Int32(
                    (Int64(total_tiles16) * Int64(partition) // Int64(eff_ctas))
                    * Int64(16)
                )
                end = Int32(
                    cutlass.min(
                        Int64(max_extent),
                        (
                            Int64(total_tiles16)
                            * Int64(partition + Int32(1))
                            // Int64(eff_ctas)
                        )
                        * Int64(16),
                    )
                )
                cta_span = end - begin
                can_batch2_5b = (
                    (carry_cap >= 512 + 2 * self.tile_keys)
                    if self.prune_dead_batch2
                    else (carry_cap >= 2 * self.tile_keys)
                )
                track_batch2_5b = bool(
                    self.carry5b and (can_batch2_5b or not self.prune_dead_batch2)
                )
                safe_2tile = Int32(carry_cap - 2 * self.tile_keys)
                if cutlass.const_expr(self.carry5b):
                    use_pack4b = cutlass.Boolean(False)
                    eff_carry_cap = Int32(carry_cap)
                    batch2 = cutlass.Boolean(False)
                    trim_thresh = Int32(carry_cap - self.tile_keys)
                elif cutlass.const_expr(self.pack4b):
                    if cutlass.const_expr(carry_cap_6b < 512 + self.tile_keys):
                        # q_tile=15..16 pack4b (carry_cap=1072/968): 4B path is strictly
                        # for cta_span <= 65536 (use carry5b=True for cta_span > 65536).
                        use_pack4b = cutlass.Boolean(True)
                        eff_carry_cap = Int32(carry_cap)
                    else:
                        use_pack4b = cta_span <= Int32(65536)
                        eff_carry_cap = (
                            Int32(carry_cap) if use_pack4b else Int32(carry_cap_6b)
                        )
                    batch2 = (
                        use_pack4b
                        if cutlass.const_expr(carry_cap >= 512 + 2 * self.tile_keys)
                        else cutlass.Boolean(False)
                    )
                    trim_thresh = (
                        eff_carry_cap - Int32(2 * self.tile_keys)
                        if batch2
                        else eff_carry_cap - Int32(self.tile_keys)
                    )
                else:
                    use_pack4b = cutlass.Boolean(False)
                    eff_carry_cap = Int32(carry_cap)
                    batch2 = cutlass.Boolean(False)
                    trim_thresh = Int32(carry_cap - self.tile_keys)

                trim_slot = Int32(0)
                tile = begin
                if cutlass.const_expr(pf_vec_w and self.page_size % 16 == 0):
                    fast_end = cutlass.min(min_extent, end)
                    fast_prow_valid = (request_mode == Int32(0)) | (
                        (prow0_chk >= Int32(0)) & (prow0_chk < num_requests)
                    )
                    can_fast = shared_page_table | (uniform_prow & fast_prow_valid)
                    if can_fast:
                        fast_prow_base = (
                            Int64(0)
                            if shared_page_table
                            else Int64(prow0_chk) * page_row_stride
                        )
                        pair_phase = Int32(0)
                        prev_high = cutlass.Boolean(False)
                        base_pcol0 = Int32(0)
                        tok0_fast = Int32(0)
                        if cutlass.const_expr(
                            self.fast_index and (self.tile_keys % self.page_size == 0)
                        ):
                            init_base_col = begin + (warp << Int32(4))
                            base_pcol0 = init_base_col // Int32(self.page_size)
                            tok0_fast = (init_base_col + lane_row) % Int32(
                                self.page_size
                            )
                        n_fast = (
                            (fast_end - begin) // Int32(self.tile_keys)
                            if fast_end >= begin + Int32(self.tile_keys)
                            else Int32(0)
                        )
                        use_k_prefetch = bool(
                            self.k_prefetch
                            and self.specialize_pool_vec_aligned
                            and (self.page_size % 16 == 0)
                        )
                        pf_valid = cutlass.Boolean(False)
                        pf_r0_0 = Uint32(0)
                        pf_r0_1 = Uint32(0)
                        pf_r0_2 = Uint32(0)
                        pf_r0_3 = Uint32(0)
                        pf_r1_0 = Uint32(0)
                        pf_r1_1 = Uint32(0)
                        pf_r1_2 = Uint32(0)
                        pf_r1_3 = Uint32(0)
                        pf_sfa = Uint32(0x7F7F7F7F)
                        if cutlass.const_expr(use_k_prefetch):
                            if n_fast > Int32(0):
                                t0 = (
                                    n_fast - Int32(1)
                                    if cutlass.const_expr(self.reverse_scan)
                                    else Int32(0)
                                )
                                if cutlass.const_expr(
                                    self.fast_index
                                    and (self.tile_keys % self.page_size == 0)
                                ):
                                    pcol0_0 = base_pcol0 + t0 * Int32(
                                        self.tile_keys // self.page_size
                                    )
                                    tok0_0 = tok0_fast
                                else:
                                    bc0 = (
                                        begin
                                        + t0 * Int32(self.tile_keys)
                                        + (warp << Int32(4))
                                    )
                                    pcol0_0 = bc0 // Int32(self.page_size)
                                    tok0_0 = (bc0 + lane_row) % Int32(self.page_size)
                                (
                                    pf_valid,
                                    pf_r0_0,
                                    pf_r0_1,
                                    pf_r0_2,
                                    pf_r0_3,
                                    pf_r1_0,
                                    pf_r1_1,
                                    pf_r1_2,
                                    pf_r1_3,
                                    pf_sfa,
                                ) = self._prefetch_shared_k_tile_raw(
                                    pages,
                                    pool_base_ptr,
                                    pool_stride,
                                    pool_pages,
                                    page_width,
                                    pcol0_0,
                                    tok0_0,
                                    lane,
                                    evict_k,
                                    prow_base=fast_prow_base,
                                )
                        step = Int32(0)
                        while step < n_fast:
                            next_trim_slot = (
                                trim_slot + Int32(1)
                                if trim_slot < Int32(2)
                                else Int32(0)
                            )
                            if (tx == Int32(0)) & (pair_phase == Int32(0)):
                                _smem_st_i32(
                                    scalars_addr,
                                    trim_flag_off + next_trim_slot,
                                    Int32(0),
                                )
                                if cutlass.const_expr(track_batch2_5b):
                                    _smem_st_i32(
                                        scalars_addr,
                                        high_flag_off + next_trim_slot,
                                        Int32(0),
                                    )
                            if cutlass.const_expr(self.reverse_scan):
                                t_idx = (
                                    Int32(0)
                                    if (step == Int32(1))
                                    else (
                                        n_fast - Int32(1)
                                        if (step == Int32(0))
                                        else (n_fast - step)
                                    )
                                )
                            else:
                                t_idx = step
                            tile_cur = begin + t_idx * Int32(self.tile_keys)
                            base_col = tile_cur + (warp << Int32(4))
                            col0 = base_col + lane_row
                            col1 = col0 + Int32(8)
                            if cutlass.const_expr(use_k_prefetch):
                                p0_valid = pf_valid
                                p1_valid = pf_valid
                                a0_0, a2_0, a0_1, a2_1 = _transpose_k_token_v4(
                                    pf_r0_0, pf_r0_1, pf_r0_2, pf_r0_3, lane
                                )
                                a1_0, a3_0, a1_1, a3_1 = _transpose_k_token_v4(
                                    pf_r1_0, pf_r1_1, pf_r1_2, pf_r1_3, lane
                                )
                                sfa = pf_sfa
                            else:
                                if cutlass.const_expr(
                                    self.fast_index
                                    and (self.tile_keys % self.page_size == 0)
                                ):
                                    pcol0 = base_pcol0 + t_idx * Int32(
                                        self.tile_keys // self.page_size
                                    )
                                    tok0 = tok0_fast
                                    pcol1 = Int32(0)
                                    tok1 = Int32(0)
                                elif cutlass.const_expr(self.fast_index):
                                    pcol0 = base_col // Int32(self.page_size)
                                    tok0 = col0 % Int32(self.page_size)
                                    pcol1 = Int32(0)
                                    tok1 = Int32(0)
                                else:
                                    pcol0 = base_col // Int32(self.page_size)
                                    tok0 = col0 % Int32(self.page_size)
                                    pcol1 = (base_col + Int32(8)) // Int32(
                                        self.page_size
                                    )
                                    tok1 = col1 % Int32(self.page_size)
                                (
                                    p0_valid,
                                    p1_valid,
                                    a0_0,
                                    a2_0,
                                    a0_1,
                                    a2_1,
                                    a1_0,
                                    a3_0,
                                    a1_1,
                                    a3_1,
                                    sfa,
                                ) = self._load_shared_k_tile(
                                    pages,
                                    pool,
                                    pool_base_ptr,
                                    pool_stride,
                                    pool_pages,
                                    page_width,
                                    base_col,
                                    end,
                                    pcol0,
                                    pcol1,
                                    tok0,
                                    tok1,
                                    byte_off,
                                    lane,
                                    lane_is_even,
                                    evict_k,
                                    pool_vec_aligned,
                                    prow_base=fast_prow_base,
                                    skip_end_check=self.fast_index,
                                )
                            v0_ok = lane_is_out & p0_valid
                            v1_ok = lane_is_out & p1_valid
                            for ql in cutlass.range(actual_q, unroll=1):
                                tot0 = Float32(0.0)
                                tot1 = Float32(0.0)
                                q_row_ht = ql * Int32(num_ht)
                                w_row_addr = w_smem_lane_addr + Uint32(ql << Int32(6))
                                w_v0, w_v1, w_v2, w_v3 = ld_shared_v4_u32(w_row_addr)
                                w_vals = (w_v0, w_v1, w_v2, w_v3)
                                sfb_vals = None
                                if cutlass.const_expr(self.hoist_qs_scales):
                                    qs_row_addr = qs_smem_lane_addr + Uint32(
                                        ql << Int32(7)
                                    )
                                    sfb0, sfb1, sfb2, sfb3 = ld_shared_v4_u32(
                                        qs_row_addr
                                    )
                                    sfb_vals = (sfb0, sfb1, sfb2, sfb3)
                                cut_bits_hoisted = Uint32(0)
                                if cutlass.const_expr(
                                    self.kload_batch and self.cut_f32
                                ):
                                    cut_bits_hoisted = _smem_ld_u32(
                                        scalars_addr, Int32(4 + self.q_tile) + ql
                                    )
                                if cutlass.const_expr(self.kload_batch):
                                    q_row_addr = q_smem_lane_addr + Uint32(
                                        q_row_ht << Int32(9)
                                    )
                                    b0_0, b1_0, b0_1, b1_1 = ld_shared_v4_u32(
                                        q_row_addr
                                    )
                                    for head_tile in cutlass.range_constexpr(num_ht):
                                        if cutlass.const_expr(self.hoist_qs_scales):
                                            sfb = sfb_vals[head_tile]
                                        else:
                                            ht_idx = q_row_ht + Int32(head_tile)
                                            sfb = Uint32(
                                                qs_smem[(ht_idx << Int32(3)) + lane_row]
                                            )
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
                                        if cutlass.const_expr(head_tile + 1 < num_ht):
                                            (
                                                nb0_0,
                                                nb1_0,
                                                nb0_1,
                                                nb1_1,
                                            ) = ld_shared_v4_u32(
                                                q_row_addr
                                                + Uint32((head_tile + 1) << 9)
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
                                        w_word = w_vals[head_tile]
                                        p_lo = _fused_bf16_products_word(
                                            d0, d1, w_word, fused_relu=True
                                        )
                                        p_hi = _fused_bf16_products_word(
                                            d2, d3, w_word, fused_relu=True
                                        )
                                        tot0 = _fused_bf16_pair_accumulate(tot0, p_lo)
                                        tot1 = _fused_bf16_pair_accumulate(tot1, p_hi)
                                        if cutlass.const_expr(head_tile + 1 < num_ht):
                                            b0_0, b1_0, b0_1, b1_1 = (
                                                nb0_0,
                                                nb1_0,
                                                nb0_1,
                                                nb1_1,
                                            )
                                else:
                                    for head_tile in cutlass.range_constexpr(num_ht):
                                        ht_idx = q_row_ht + Int32(head_tile)
                                        q_addr = q_smem_lane_addr + Uint32(
                                            ht_idx << Int32(9)
                                        )
                                        b0_0, b1_0, b0_1, b1_1 = ld_shared_v4_u32(
                                            q_addr
                                        )
                                        if cutlass.const_expr(self.hoist_qs_scales):
                                            sfb = sfb_vals[head_tile]
                                        else:
                                            sfb = Uint32(
                                                qs_smem[(ht_idx << Int32(3)) + lane_row]
                                            )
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
                                        w_word = w_vals[head_tile]
                                        p_lo = _fused_bf16_products_word(
                                            d0, d1, w_word, fused_relu=True
                                        )
                                        p_hi = _fused_bf16_products_word(
                                            d2, d3, w_word, fused_relu=True
                                        )
                                        tot0 = _fused_bf16_pair_accumulate(tot0, p_lo)
                                        tot1 = _fused_bf16_pair_accumulate(tot1, p_hi)
                                if cutlass.const_expr(self.cut_f32):
                                    cut_bits = (
                                        cut_bits_hoisted
                                        if cutlass.const_expr(self.kload_batch)
                                        else _smem_ld_u32(
                                            scalars_addr, Int32(4 + self.q_tile) + ql
                                        )
                                    )
                                    cut_f32 = u32_as_f32(cut_bits)
                                    tot0 += cute.arch.shuffle_sync_down(tot0, offset=1)
                                    tot1 += cute.arch.shuffle_sync_down(tot1, offset=1)
                                    tot0 += cute.arch.shuffle_sync_down(tot0, offset=2)
                                    tot1 += cute.arch.shuffle_sync_down(tot1, offset=2)
                                    acc0 = v0_ok & _f32_gt_exact(tot0, cut_f32)
                                    acc1 = v1_ok & _f32_gt_exact(tot1, cut_f32)
                                    if cute.arch.vote_any_sync(acc0 | acc1):
                                        u0, u1 = _pack_bf16_pair(tot0, tot1)
                                        if cut_bits == Uint32(0x80000001):
                                            acc0 = acc0 & (u0 != Uint32(0x8000))
                                            acc1 = acc1 & (u1 != Uint32(0x8000))
                                        m0 = cute.arch.vote_ballot_sync(acc0)
                                        m1 = cute.arch.vote_ballot_sync(acc1)
                                        n0 = Int32(cute.arch.popc(m0))
                                        n1 = Int32(cute.arch.popc(m1))
                                        wn = n0 + n1
                                        if wn > Int32(0):
                                            wbase = Int32(0)
                                            if lane == Int32(0):
                                                wbase = _smem_xadd_i32(
                                                    scalars_addr, Int32(4) + ql, wn
                                                )
                                                if wbase + wn > trim_thresh:
                                                    _smem_st_i32(
                                                        scalars_addr,
                                                        trim_flag_off + trim_slot,
                                                        Int32(1),
                                                    )
                                                if cutlass.const_expr(track_batch2_5b):
                                                    if wbase + wn > safe_2tile:
                                                        _smem_st_i32(
                                                            scalars_addr,
                                                            high_flag_off + trim_slot,
                                                            Int32(1),
                                                        )
                                            wbase = cute.arch.shuffle_sync(
                                                wbase, Int32(0)
                                            )
                                            cbase = ql * eff_carry_cap
                                            if cutlass.const_expr(self.carry5b):
                                                if acc0:
                                                    slot = wbase + Int32(
                                                        cute.arch.popc(m0 & lt_mask)
                                                    )
                                                    rel0 = Uint32(col0 - begin)
                                                    carry_lo[cbase + slot] = (
                                                        (rel0 & Uint32(0xFFFF))
                                                        << Uint32(16)
                                                    ) | u0
                                                    carry_hi[cbase + slot] = Uint8(
                                                        (rel0 >> Uint32(16))
                                                        & Uint32(0xFF)
                                                    )
                                                if acc1:
                                                    slot = (
                                                        wbase
                                                        + n0
                                                        + Int32(
                                                            cute.arch.popc(m1 & lt_mask)
                                                        )
                                                    )
                                                    rel1 = Uint32(col1 - begin)
                                                    carry_lo[cbase + slot] = (
                                                        (rel1 & Uint32(0xFFFF))
                                                        << Uint32(16)
                                                    ) | u1
                                                    carry_hi[cbase + slot] = Uint8(
                                                        (rel1 >> Uint32(16))
                                                        & Uint32(0xFF)
                                                    )
                                            elif cutlass.const_expr(self.pack4b):
                                                if use_pack4b:
                                                    if acc0:
                                                        slot = wbase + Int32(
                                                            cute.arch.popc(m0 & lt_mask)
                                                        )
                                                        carry_packed[cbase + slot] = (
                                                            Uint32(col0 - begin)
                                                            << Uint32(16)
                                                        ) | u0
                                                    if acc1:
                                                        slot = (
                                                            wbase
                                                            + n0
                                                            + Int32(
                                                                cute.arch.popc(
                                                                    m1 & lt_mask
                                                                )
                                                            )
                                                        )
                                                        carry_packed[cbase + slot] = (
                                                            Uint32(col1 - begin)
                                                            << Uint32(16)
                                                        ) | u1
                                                else:
                                                    if acc0:
                                                        slot = wbase + Int32(
                                                            cute.arch.popc(m0 & lt_mask)
                                                        )
                                                        carry_val[cbase + slot] = (
                                                            Uint16(u0)
                                                        )
                                                        carry_idx[cbase + slot] = col0
                                                    if acc1:
                                                        slot = (
                                                            wbase
                                                            + n0
                                                            + Int32(
                                                                cute.arch.popc(
                                                                    m1 & lt_mask
                                                                )
                                                            )
                                                        )
                                                        carry_val[cbase + slot] = (
                                                            Uint16(u1)
                                                        )
                                                        carry_idx[cbase + slot] = col1
                                            else:
                                                if acc0:
                                                    slot = wbase + Int32(
                                                        cute.arch.popc(m0 & lt_mask)
                                                    )
                                                    carry_val[cbase + slot] = Uint16(u0)
                                                    carry_idx[cbase + slot] = col0
                                                if acc1:
                                                    slot = (
                                                        wbase
                                                        + n0
                                                        + Int32(
                                                            cute.arch.popc(m1 & lt_mask)
                                                        )
                                                    )
                                                    carry_val[cbase + slot] = Uint16(u1)
                                                    carry_idx[cbase + slot] = col1
                                else:
                                    cut_q = Uint32(
                                        _smem_ld_i32(
                                            scalars_addr, Int32(4 + self.q_tile) + ql
                                        )
                                    )
                                    tot0 += cute.arch.shuffle_sync_down(tot0, offset=1)
                                    tot1 += cute.arch.shuffle_sync_down(tot1, offset=1)
                                    tot0 += cute.arch.shuffle_sync_down(tot0, offset=2)
                                    tot1 += cute.arch.shuffle_sync_down(tot1, offset=2)
                                    u0, u1, k0, k1 = _pack_and_order_bf16_pair(
                                        tot0, tot1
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
                                            wbase = _smem_xadd_i32(
                                                scalars_addr, Int32(4) + ql, wn
                                            )
                                            if wbase + wn > trim_thresh:
                                                _smem_st_i32(
                                                    scalars_addr,
                                                    trim_flag_off + trim_slot,
                                                    Int32(1),
                                                )
                                            if cutlass.const_expr(track_batch2_5b):
                                                if wbase + wn > safe_2tile:
                                                    _smem_st_i32(
                                                        scalars_addr,
                                                        high_flag_off + trim_slot,
                                                        Int32(1),
                                                    )
                                        wbase = cute.arch.shuffle_sync(wbase, Int32(0))
                                        cbase = ql * eff_carry_cap
                                        if cutlass.const_expr(self.carry5b):
                                            if acc0:
                                                slot = wbase + Int32(
                                                    cute.arch.popc(m0 & lt_mask)
                                                )
                                                rel0 = Uint32(col0 - begin)
                                                carry_lo[cbase + slot] = (
                                                    (rel0 & Uint32(0xFFFF))
                                                    << Uint32(16)
                                                ) | u0
                                                carry_hi[cbase + slot] = Uint8(
                                                    (rel0 >> Uint32(16)) & Uint32(0xFF)
                                                )
                                            if acc1:
                                                slot = (
                                                    wbase
                                                    + n0
                                                    + Int32(
                                                        cute.arch.popc(m1 & lt_mask)
                                                    )
                                                )
                                                rel1 = Uint32(col1 - begin)
                                                carry_lo[cbase + slot] = (
                                                    (rel1 & Uint32(0xFFFF))
                                                    << Uint32(16)
                                                ) | u1
                                                carry_hi[cbase + slot] = Uint8(
                                                    (rel1 >> Uint32(16)) & Uint32(0xFF)
                                                )
                                        elif cutlass.const_expr(self.pack4b):
                                            if use_pack4b:
                                                if acc0:
                                                    slot = wbase + Int32(
                                                        cute.arch.popc(m0 & lt_mask)
                                                    )
                                                    carry_packed[cbase + slot] = (
                                                        Uint32(col0 - begin)
                                                        << Uint32(16)
                                                    ) | u0
                                                if acc1:
                                                    slot = (
                                                        wbase
                                                        + n0
                                                        + Int32(
                                                            cute.arch.popc(m1 & lt_mask)
                                                        )
                                                    )
                                                    carry_packed[cbase + slot] = (
                                                        Uint32(col1 - begin)
                                                        << Uint32(16)
                                                    ) | u1
                                            else:
                                                if acc0:
                                                    slot = wbase + Int32(
                                                        cute.arch.popc(m0 & lt_mask)
                                                    )
                                                    carry_val[cbase + slot] = Uint16(u0)
                                                    carry_idx[cbase + slot] = col0
                                                if acc1:
                                                    slot = (
                                                        wbase
                                                        + n0
                                                        + Int32(
                                                            cute.arch.popc(m1 & lt_mask)
                                                        )
                                                    )
                                                    carry_val[cbase + slot] = Uint16(u1)
                                                    carry_idx[cbase + slot] = col1
                                        else:
                                            if acc0:
                                                slot = wbase + Int32(
                                                    cute.arch.popc(m0 & lt_mask)
                                                )
                                                carry_val[cbase + slot] = Uint16(u0)
                                                carry_idx[cbase + slot] = col0
                                            if acc1:
                                                slot = (
                                                    wbase
                                                    + n0
                                                    + Int32(
                                                        cute.arch.popc(m1 & lt_mask)
                                                    )
                                                )
                                                carry_val[cbase + slot] = Uint16(u1)
                                                carry_idx[cbase + slot] = col1
                            has_next = (step + Int32(1)) < n_fast
                            if cutlass.const_expr(use_k_prefetch):
                                if has_next:
                                    if cutlass.const_expr(self.reverse_scan):
                                        next_t_idx = (
                                            Int32(0)
                                            if (step == Int32(0))
                                            else (n_fast - Int32(1) - step)
                                        )
                                    else:
                                        next_t_idx = step + Int32(1)
                                    if cutlass.const_expr(
                                        self.fast_index
                                        and (self.tile_keys % self.page_size == 0)
                                    ):
                                        next_pcol0 = base_pcol0 + next_t_idx * Int32(
                                            self.tile_keys // self.page_size
                                        )
                                        next_tok0 = tok0_fast
                                    else:
                                        next_bc = (
                                            begin
                                            + next_t_idx * Int32(self.tile_keys)
                                            + (warp << Int32(4))
                                        )
                                        next_pcol0 = next_bc // Int32(self.page_size)
                                        next_tok0 = (next_bc + lane_row) % Int32(
                                            self.page_size
                                        )
                                    (
                                        pf_valid,
                                        pf_r0_0,
                                        pf_r0_1,
                                        pf_r0_2,
                                        pf_r0_3,
                                        pf_r1_0,
                                        pf_r1_1,
                                        pf_r1_2,
                                        pf_r1_3,
                                        pf_sfa,
                                    ) = self._prefetch_shared_k_tile_raw(
                                        pages,
                                        pool_base_ptr,
                                        pool_stride,
                                        pool_pages,
                                        page_width,
                                        next_pcol0,
                                        next_tok0,
                                        lane,
                                        evict_k,
                                        prow_base=fast_prow_base,
                                    )
                            if cutlass.const_expr(self.carry5b):
                                if cutlass.const_expr(can_batch2_5b):
                                    skip_sync = (
                                        (not prev_high)
                                        & (pair_phase == Int32(0))
                                        & has_next
                                    )
                                else:
                                    skip_sync = cutlass.Boolean(False)
                            else:
                                skip_sync = batch2 & (pair_phase == Int32(0)) & has_next
                            if skip_sync:
                                pair_phase = Int32(1)
                            else:
                                cute.arch.sync_threads()
                                tf = _smem_ld_i32(
                                    scalars_addr, trim_flag_off + trim_slot
                                )
                                hf = Int32(0)
                                if cutlass.const_expr(track_batch2_5b):
                                    hf = _smem_ld_i32(
                                        scalars_addr, high_flag_off + trim_slot
                                    )
                                if tf != Int32(0):
                                    for ql in cutlass.range(actual_q, unroll=1):
                                        cnt = _smem_ld_i32(scalars_addr, Int32(4) + ql)
                                        if cnt > trim_thresh:
                                            new_cnt = Int32(0)
                                            new_cut = Uint32(0)
                                            if cutlass.const_expr(self.carry5b):
                                                new_cnt, new_cut = _trim_smem_5b_512(
                                                    carry_lo,
                                                    carry_hi,
                                                    ql * Int32(carry_cap),
                                                    cnt,
                                                    tx,
                                                    hist,
                                                    out_slots,
                                                    scalars,
                                                    threads=self.threads,
                                                    hist_u16=True,
                                                    slots_u16=True,
                                                )
                                            elif cutlass.const_expr(self.pack4b):
                                                if use_pack4b:
                                                    new_cnt, new_cut = (
                                                        _trim_smem_packed_u32_512(
                                                            carry_packed,
                                                            ql * eff_carry_cap,
                                                            cnt,
                                                            tx,
                                                            hist,
                                                            out_slots,
                                                            scalars,
                                                            threads=self.threads,
                                                            hist_u16=True,
                                                            slots_u16=True,
                                                        )
                                                    )
                                                else:
                                                    new_cnt, new_cut = (
                                                        _trim_smem_u16_512(
                                                            carry_val,
                                                            carry_idx,
                                                            ql * eff_carry_cap,
                                                            cnt,
                                                            tx,
                                                            hist,
                                                            out_slots,
                                                            scalars,
                                                            threads=self.threads,
                                                            hist_u16=True,
                                                            slots_u16=True,
                                                        )
                                                    )
                                            else:
                                                new_cnt, new_cut = _trim_smem_u16_512(
                                                    carry_val,
                                                    carry_idx,
                                                    ql * Int32(carry_cap),
                                                    cnt,
                                                    tx,
                                                    hist,
                                                    out_slots,
                                                    scalars,
                                                    threads=self.threads,
                                                    hist_u16=True,
                                                    slots_u16=True,
                                                )
                                            if tx == Int32(0):
                                                _smem_st_i32(
                                                    scalars_addr,
                                                    Int32(4) + ql,
                                                    new_cnt,
                                                )
                                                if cutlass.const_expr(self.cut_f32):
                                                    _smem_st_u32(
                                                        scalars_addr,
                                                        Int32(4 + self.q_tile) + ql,
                                                        _ordered_cut_to_f32_bits(
                                                            new_cut
                                                        ),
                                                    )
                                                else:
                                                    _smem_st_i32(
                                                        scalars_addr,
                                                        Int32(4 + self.q_tile) + ql,
                                                        Int32(new_cut),
                                                    )
                                            cute.arch.sync_threads()
                                    if cutlass.const_expr(track_batch2_5b):
                                        if tx == Int32(0):
                                            any_hi = Int32(0)
                                            for ql_h in cutlass.range(
                                                actual_q, unroll=1
                                            ):
                                                if (
                                                    _smem_ld_i32(
                                                        scalars_addr, Int32(4) + ql_h
                                                    )
                                                    > safe_2tile
                                                ):
                                                    any_hi = Int32(1)
                                            _smem_st_i32(
                                                scalars_addr, skip_sync_off, any_hi
                                            )
                                        cute.arch.sync_threads()
                                        prev_high = _smem_ld_i32(
                                            scalars_addr, skip_sync_off
                                        ) != Int32(0)
                                else:
                                    if cutlass.const_expr(track_batch2_5b):
                                        prev_high = prev_high | (hf != Int32(0))
                                trim_slot = next_trim_slot
                                pair_phase = Int32(0)
                            step += Int32(1)
                        tile = begin + n_fast * Int32(self.tile_keys)
                while tile < end:
                    next_trim_slot = (
                        trim_slot + Int32(1) if trim_slot < Int32(2) else Int32(0)
                    )
                    if tx == Int32(0):
                        _smem_st_i32(
                            scalars_addr, trim_flag_off + next_trim_slot, Int32(0)
                        )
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
                    last_prow = Int32(-1)
                    p0 = Int32(-1)
                    p1 = Int32(-1)
                    p0_valid = cutlass.Boolean(False)
                    p1_valid = cutlass.Boolean(False)
                    a0_0 = Uint32(0)
                    a2_0 = Uint32(0)
                    a0_1 = Uint32(0)
                    a2_1 = Uint32(0)
                    a1_0 = Uint32(0)
                    a3_0 = Uint32(0)
                    a1_1 = Uint32(0)
                    a3_1 = Uint32(0)
                    sfa = Uint32(0x7F7F7F7F)

                    # P2c / PF28-8: When all queries share row 0 of page_table
                    # (100% of prefill and single-request decode), hoist page
                    # lookup and K-data/scale load completely outside the per-ql
                    # loop. Compile-time specialize shared_page_table &
                    # pool_vec_aligned when prepared query metadata proves them.
                    if cutlass.const_expr(self.specialize_shared_page_table):
                        (
                            p0_valid,
                            p1_valid,
                            a0_0,
                            a2_0,
                            a0_1,
                            a2_1,
                            a1_0,
                            a3_0,
                            a1_1,
                            a3_1,
                            sfa,
                        ) = self._load_shared_k_tile(
                            pages,
                            pool,
                            pool_base_ptr,
                            pool_stride,
                            pool_pages,
                            page_width,
                            base_col,
                            end,
                            pcol0,
                            pcol1,
                            tok0,
                            tok1,
                            byte_off,
                            lane,
                            lane_is_even,
                            evict_k,
                            pool_vec_aligned,
                        )
                    elif shared_page_table:
                        (
                            p0_valid,
                            p1_valid,
                            a0_0,
                            a2_0,
                            a0_1,
                            a2_1,
                            a1_0,
                            a3_0,
                            a1_1,
                            a3_1,
                            sfa,
                        ) = self._load_shared_k_tile(
                            pages,
                            pool,
                            pool_base_ptr,
                            pool_stride,
                            pool_pages,
                            page_width,
                            base_col,
                            end,
                            pcol0,
                            pcol1,
                            tok0,
                            tok1,
                            byte_off,
                            lane,
                            lane_is_even,
                            evict_k,
                            pool_vec_aligned,
                        )

                    for ql in cutlass.range(actual_q, unroll=1):
                        ext_q = Int32(q_extents[ql])
                        if (base_col < ext_q) & (base_col < end):
                            if cutlass.const_expr(
                                not self.specialize_shared_page_table
                            ):
                                if not shared_page_table:
                                    prow_idx = Int32(q_page_rows[ql])
                                    if (last_prow < Int32(0)) | (
                                        (prow_idx != last_prow)
                                        & (
                                            (page_row_stride != Int64(0))
                                            | (request_mode != Int32(0))
                                        )
                                    ):
                                        prow_valid = (request_mode == Int32(0)) | (
                                            (prow_idx >= Int32(0))
                                            & (prow_idx < num_requests)
                                        )
                                        prow = Int64(prow_idx) * page_row_stride
                                        p0 = Int32(-1)
                                        if prow_valid & (pcol0 < page_width):
                                            raw_p0 = Int32(pages[prow + Int64(pcol0)])
                                            if (raw_p0 >= Int32(0)) & (
                                                Int64(raw_p0) < pool_pages
                                            ):
                                                p0 = raw_p0
                                        if cutlass.const_expr(self.page_size % 16 != 0):
                                            p1 = p0
                                            if cutlass.const_expr(self.page_size == 8):
                                                p1 = Int32(-1)
                                                if prow_valid & (pcol1 < page_width):
                                                    raw_p1 = Int32(
                                                        pages[prow + Int64(pcol1)]
                                                    )
                                                    if (raw_p1 >= Int32(0)) & (
                                                        Int64(raw_p1) < pool_pages
                                                    ):
                                                        p1 = raw_p1
                                            elif pcol1 != pcol0:
                                                p1 = Int32(-1)
                                                if prow_valid & (pcol1 < page_width):
                                                    raw_p1 = Int32(
                                                        pages[prow + Int64(pcol1)]
                                                    )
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
                                                p0_base = Int64(p0) * pool_stride
                                                a0_0, a2_0, a0_1, a2_1 = (
                                                    self._load_k_token_words(
                                                        pool,
                                                        pool_base_ptr,
                                                        p0_base,
                                                        tok0,
                                                        byte_off,
                                                        lane,
                                                        evict_k,
                                                        pool_vec_aligned,
                                                    )
                                                )
                                                a1_0, a3_0, a1_1, a3_1 = (
                                                    self._load_k_token_words(
                                                        pool,
                                                        pool_base_ptr,
                                                        p0_base,
                                                        tok0 + Int32(8),
                                                        byte_off,
                                                        lane,
                                                        evict_k,
                                                        pool_vec_aligned,
                                                    )
                                                )
                                                s_tok = tok0 + (
                                                    (lane & Int32(1)) << Int32(3)
                                                )
                                                sfa = _packed_word(
                                                    pool,
                                                    p0_base
                                                    + Int64(self.page_size * 64)
                                                    + Int64(s_tok) * Int64(4),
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
                                                p0_base = Int64(p0) * pool_stride
                                                a0_0, a2_0, a0_1, a2_1 = (
                                                    self._load_k_token_words(
                                                        pool,
                                                        pool_base_ptr,
                                                        p0_base,
                                                        tok0,
                                                        byte_off,
                                                        lane,
                                                        evict_k,
                                                        pool_vec_aligned,
                                                    )
                                                )
                                                if lane_is_even:
                                                    sfa = _packed_word(
                                                        pool,
                                                        p0_base
                                                        + Int64(self.page_size * 64)
                                                        + Int64(tok0) * Int64(4),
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
                                                p1_base = Int64(p1) * pool_stride
                                                a1_0, a3_0, a1_1, a3_1 = (
                                                    self._load_k_token_words(
                                                        pool,
                                                        pool_base_ptr,
                                                        p1_base,
                                                        tok1,
                                                        byte_off,
                                                        lane,
                                                        evict_k,
                                                        pool_vec_aligned,
                                                    )
                                                )
                                                if not lane_is_even:
                                                    sfa = _packed_word(
                                                        pool,
                                                        p1_base
                                                        + Int64(self.page_size * 64)
                                                        + Int64(tok1) * Int64(4),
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
                            w_vals = None
                            if cutlass.const_expr(pf_vec_w):
                                w_row_addr = w_smem_lane_addr + Uint32(ql << Int32(6))
                                w_v0, w_v1, w_v2, w_v3 = ld_shared_v4_u32(w_row_addr)
                                w_vals = (w_v0, w_v1, w_v2, w_v3)
                            sfb_vals = None
                            if cutlass.const_expr(self.hoist_qs_scales):
                                qs_row_addr = qs_smem_lane_addr + Uint32(
                                    ql * Int32(num_ht * 32)
                                )
                                if cutlass.const_expr(num_ht == 1):
                                    sfb_vals = (ld_shared_u32(qs_row_addr),)
                                elif cutlass.const_expr(num_ht == 2):
                                    sfb0, sfb1 = ld_shared_v2_u32(qs_row_addr)
                                    sfb_vals = (sfb0, sfb1)
                                elif cutlass.const_expr(num_ht == 4):
                                    sfb0, sfb1, sfb2, sfb3 = ld_shared_v4_u32(
                                        qs_row_addr
                                    )
                                    sfb_vals = (sfb0, sfb1, sfb2, sfb3)
                                else:
                                    sfb0, sfb1, sfb2, sfb3 = ld_shared_v4_u32(
                                        qs_row_addr
                                    )
                                    sfb4, sfb5, sfb6, sfb7 = ld_shared_v4_u32(
                                        qs_row_addr + Uint32(16)
                                    )
                                    sfb_vals = (
                                        sfb0,
                                        sfb1,
                                        sfb2,
                                        sfb3,
                                        sfb4,
                                        sfb5,
                                        sfb6,
                                        sfb7,
                                    )
                            for head_tile in cutlass.range_constexpr(num_ht):
                                ht_idx = q_row_ht + Int32(head_tile)
                                q_addr = q_smem_lane_addr + Uint32(ht_idx << Int32(9))
                                b0_0, b1_0, b0_1, b1_1 = ld_shared_v4_u32(q_addr)
                                if cutlass.const_expr(self.hoist_qs_scales):
                                    sfb = sfb_vals[head_tile]
                                else:
                                    sfb = Uint32(
                                        qs_smem[(ht_idx << Int32(3)) + lane_row]
                                    )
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
                                if cutlass.const_expr(pf_vec_w):
                                    w_word = w_vals[head_tile]
                                else:
                                    w_idx = Int32(head_tile * 4) + lane_w_off
                                    w_word = Uint32(0)
                                    if cutlass.const_expr(self.heads >= 8):
                                        w_word = Uint32(
                                            w_smem[
                                                ql * Int32(weight_pairs_per_row) + w_idx
                                            ]
                                        )
                                    elif w_idx < Int32(weight_pairs_per_row):
                                        w_word = Uint32(
                                            w_smem[
                                                ql * Int32(weight_pairs_per_row) + w_idx
                                            ]
                                        )
                                p_lo = _fused_bf16_products_word(
                                    d0, d1, w_word, fused_relu=True
                                )
                                p_hi = _fused_bf16_products_word(
                                    d2, d3, w_word, fused_relu=True
                                )
                                # P2a: Accumulate per-lane across head_tiles, then
                                # run a single 2-step quad tree reduction after the
                                # loop (-83% shuffles for 32-head DS4.1).
                                if cutlass.const_expr(self.heads == 1):
                                    tot0 += u32_as_f32(p_lo << Uint32(16))
                                    tot1 += u32_as_f32(p_hi << Uint32(16))
                                else:
                                    tot0 = _fused_bf16_pair_accumulate(tot0, p_lo)
                                    tot1 = _fused_bf16_pair_accumulate(tot1, p_hi)
                            if cutlass.const_expr(min(4, weight_pairs_per_row) >= 2):
                                tot0 += cute.arch.shuffle_sync_down(tot0, offset=1)
                                tot1 += cute.arch.shuffle_sync_down(tot1, offset=1)
                            if cutlass.const_expr(min(4, weight_pairs_per_row) >= 3):
                                tot0 += cute.arch.shuffle_sync_down(tot0, offset=2)
                                tot1 += cute.arch.shuffle_sync_down(tot1, offset=2)

                            v0_ok = lane_is_out & p0_valid & (col0 < ext_q) & in_tile0
                            v1_ok = lane_is_out & p1_valid & (col1 < ext_q) & in_tile1
                            if cutlass.const_expr(self.cut_f32):
                                cut_bits = _smem_ld_u32(
                                    scalars_addr, Int32(4 + self.q_tile) + ql
                                )
                                cut_f32 = u32_as_f32(cut_bits)
                                acc0 = v0_ok & _f32_gt_exact(tot0, cut_f32)
                                acc1 = v1_ok & _f32_gt_exact(tot1, cut_f32)
                                if cute.arch.vote_any_sync(acc0 | acc1):
                                    u0, u1 = _pack_bf16_pair(tot0, tot1)
                                    if cut_bits == Uint32(0x80000001):
                                        acc0 = acc0 & (u0 != Uint32(0x8000))
                                        acc1 = acc1 & (u1 != Uint32(0x8000))
                                    m0 = cute.arch.vote_ballot_sync(acc0)
                                    m1 = cute.arch.vote_ballot_sync(acc1)
                                    n0 = Int32(cute.arch.popc(m0))
                                    n1 = Int32(cute.arch.popc(m1))
                                    wn = n0 + n1
                                    if wn > Int32(0):
                                        wbase = Int32(0)
                                        if lane == Int32(0):
                                            wbase = _smem_xadd_i32(
                                                scalars_addr, Int32(4) + ql, wn
                                            )
                                            if wbase + wn > trim_thresh:
                                                _smem_st_i32(
                                                    scalars_addr,
                                                    trim_flag_off + trim_slot,
                                                    Int32(1),
                                                )
                                        wbase = cute.arch.shuffle_sync(wbase, Int32(0))
                                        cbase = ql * eff_carry_cap
                                        if cutlass.const_expr(self.carry5b):
                                            if acc0:
                                                slot = wbase + Int32(
                                                    cute.arch.popc(m0 & lt_mask)
                                                )
                                                rel0 = Uint32(col0 - begin)
                                                carry_lo[cbase + slot] = (
                                                    (rel0 & Uint32(0xFFFF))
                                                    << Uint32(16)
                                                ) | u0
                                                carry_hi[cbase + slot] = Uint8(
                                                    (rel0 >> Uint32(16)) & Uint32(0xFF)
                                                )
                                            if acc1:
                                                slot = (
                                                    wbase
                                                    + n0
                                                    + Int32(
                                                        cute.arch.popc(m1 & lt_mask)
                                                    )
                                                )
                                                rel1 = Uint32(col1 - begin)
                                                carry_lo[cbase + slot] = (
                                                    (rel1 & Uint32(0xFFFF))
                                                    << Uint32(16)
                                                ) | u1
                                                carry_hi[cbase + slot] = Uint8(
                                                    (rel1 >> Uint32(16)) & Uint32(0xFF)
                                                )
                                        elif cutlass.const_expr(self.pack4b):
                                            if use_pack4b:
                                                if acc0:
                                                    slot = wbase + Int32(
                                                        cute.arch.popc(m0 & lt_mask)
                                                    )
                                                    carry_packed[cbase + slot] = (
                                                        Uint32(col0 - begin)
                                                        << Uint32(16)
                                                    ) | u0
                                                if acc1:
                                                    slot = (
                                                        wbase
                                                        + n0
                                                        + Int32(
                                                            cute.arch.popc(m1 & lt_mask)
                                                        )
                                                    )
                                                    carry_packed[cbase + slot] = (
                                                        Uint32(col1 - begin)
                                                        << Uint32(16)
                                                    ) | u1
                                            else:
                                                if acc0:
                                                    slot = wbase + Int32(
                                                        cute.arch.popc(m0 & lt_mask)
                                                    )
                                                    carry_val[cbase + slot] = Uint16(u0)
                                                    carry_idx[cbase + slot] = col0
                                                if acc1:
                                                    slot = (
                                                        wbase
                                                        + n0
                                                        + Int32(
                                                            cute.arch.popc(m1 & lt_mask)
                                                        )
                                                    )
                                                    carry_val[cbase + slot] = Uint16(u1)
                                                    carry_idx[cbase + slot] = col1
                                        else:
                                            if acc0:
                                                slot = wbase + Int32(
                                                    cute.arch.popc(m0 & lt_mask)
                                                )
                                                carry_val[cbase + slot] = Uint16(u0)
                                                carry_idx[cbase + slot] = col0
                                            if acc1:
                                                slot = (
                                                    wbase
                                                    + n0
                                                    + Int32(
                                                        cute.arch.popc(m1 & lt_mask)
                                                    )
                                                )
                                                carry_val[cbase + slot] = Uint16(u1)
                                                carry_idx[cbase + slot] = col1
                            else:
                                f0 = (
                                    Float32(BFloat16(tot0))
                                    if v0_ok
                                    else Float32(-float("inf"))
                                )
                                f1 = (
                                    Float32(BFloat16(tot1))
                                    if v1_ok
                                    else Float32(-float("inf"))
                                )
                                u0 = f32_to_raw_bits(f0) >> Uint32(16)
                                u1 = f32_to_raw_bits(f1) >> Uint32(16)
                                k0 = _bf16_bits_to_ordered(u0)
                                k1 = _bf16_bits_to_ordered(u1)
                                cut_q = Uint32(
                                    _smem_ld_i32(
                                        scalars_addr, Int32(4 + self.q_tile) + ql
                                    )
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
                                        wbase = _smem_xadd_i32(
                                            scalars_addr, Int32(4) + ql, wn
                                        )
                                        if wbase + wn > trim_thresh:
                                            _smem_st_i32(
                                                scalars_addr,
                                                trim_flag_off + trim_slot,
                                                Int32(1),
                                            )
                                    wbase = cute.arch.shuffle_sync(wbase, Int32(0))
                                    cbase = ql * eff_carry_cap
                                    if cutlass.const_expr(self.carry5b):
                                        if acc0:
                                            slot = wbase + Int32(
                                                cute.arch.popc(m0 & lt_mask)
                                            )
                                            rel0 = Uint32(col0 - begin)
                                            carry_lo[cbase + slot] = (
                                                (rel0 & Uint32(0xFFFF)) << Uint32(16)
                                            ) | u0
                                            carry_hi[cbase + slot] = Uint8(
                                                (rel0 >> Uint32(16)) & Uint32(0xFF)
                                            )
                                        if acc1:
                                            slot = (
                                                wbase
                                                + n0
                                                + Int32(cute.arch.popc(m1 & lt_mask))
                                            )
                                            rel1 = Uint32(col1 - begin)
                                            carry_lo[cbase + slot] = (
                                                (rel1 & Uint32(0xFFFF)) << Uint32(16)
                                            ) | u1
                                            carry_hi[cbase + slot] = Uint8(
                                                (rel1 >> Uint32(16)) & Uint32(0xFF)
                                            )
                                    elif cutlass.const_expr(self.pack4b):
                                        if use_pack4b:
                                            if acc0:
                                                slot = wbase + Int32(
                                                    cute.arch.popc(m0 & lt_mask)
                                                )
                                                carry_packed[cbase + slot] = (
                                                    Uint32(col0 - begin) << Uint32(16)
                                                ) | u0
                                            if acc1:
                                                slot = (
                                                    wbase
                                                    + n0
                                                    + Int32(
                                                        cute.arch.popc(m1 & lt_mask)
                                                    )
                                                )
                                                carry_packed[cbase + slot] = (
                                                    Uint32(col1 - begin) << Uint32(16)
                                                ) | u1
                                        else:
                                            if acc0:
                                                slot = wbase + Int32(
                                                    cute.arch.popc(m0 & lt_mask)
                                                )
                                                carry_val[cbase + slot] = Uint16(u0)
                                                carry_idx[cbase + slot] = col0
                                            if acc1:
                                                slot = (
                                                    wbase
                                                    + n0
                                                    + Int32(
                                                        cute.arch.popc(m1 & lt_mask)
                                                    )
                                                )
                                                carry_val[cbase + slot] = Uint16(u1)
                                                carry_idx[cbase + slot] = col1
                                    else:
                                        if acc0:
                                            slot = wbase + Int32(
                                                cute.arch.popc(m0 & lt_mask)
                                            )
                                            carry_val[cbase + slot] = Uint16(u0)
                                            carry_idx[cbase + slot] = col0
                                        if acc1:
                                            slot = (
                                                wbase
                                                + n0
                                                + Int32(cute.arch.popc(m1 & lt_mask))
                                            )
                                            carry_val[cbase + slot] = Uint16(u1)
                                            carry_idx[cbase + slot] = col1

                    cute.arch.sync_threads()
                    # Fast path: when no query exceeded trim_thresh on this tile,
                    # skip reading per-query counts and proceed directly to the next
                    # tile with a single barrier (3-slot trim_flag prevents WAR races).
                    if _smem_ld_i32(scalars_addr, trim_flag_off + trim_slot) != Int32(
                        0
                    ):
                        for ql in cutlass.range(actual_q, unroll=1):
                            cnt = _smem_ld_i32(scalars_addr, Int32(4) + ql)
                            if cnt > trim_thresh:
                                new_cnt = Int32(0)
                                new_cut = Uint32(0)
                                if cutlass.const_expr(self.carry5b):
                                    new_cnt, new_cut = _trim_smem_5b_512(
                                        carry_lo,
                                        carry_hi,
                                        ql * Int32(carry_cap),
                                        cnt,
                                        tx,
                                        hist,
                                        out_slots,
                                        scalars,
                                        threads=self.threads,
                                        hist_u16=True,
                                        slots_u16=True,
                                    )
                                elif cutlass.const_expr(self.pack4b):
                                    if use_pack4b:
                                        new_cnt, new_cut = _trim_smem_packed_u32_512(
                                            carry_packed,
                                            ql * eff_carry_cap,
                                            cnt,
                                            tx,
                                            hist,
                                            out_slots,
                                            scalars,
                                            threads=self.threads,
                                            hist_u16=True,
                                            slots_u16=True,
                                        )
                                    else:
                                        new_cnt, new_cut = _trim_smem_u16_512(
                                            carry_val,
                                            carry_idx,
                                            ql * eff_carry_cap,
                                            cnt,
                                            tx,
                                            hist,
                                            out_slots,
                                            scalars,
                                            threads=self.threads,
                                            hist_u16=True,
                                            slots_u16=True,
                                        )
                                else:
                                    new_cnt, new_cut = _trim_smem_u16_512(
                                        carry_val,
                                        carry_idx,
                                        ql * Int32(carry_cap),
                                        cnt,
                                        tx,
                                        hist,
                                        out_slots,
                                        scalars,
                                        threads=self.threads,
                                        hist_u16=True,
                                        slots_u16=True,
                                    )
                                if tx == Int32(0):
                                    _smem_st_i32(scalars_addr, Int32(4) + ql, new_cnt)
                                    if cutlass.const_expr(self.cut_f32):
                                        _smem_st_u32(
                                            scalars_addr,
                                            Int32(4 + self.q_tile) + ql,
                                            _ordered_cut_to_f32_bits(new_cut),
                                        )
                                    else:
                                        _smem_st_i32(
                                            scalars_addr,
                                            Int32(4 + self.q_tile) + ql,
                                            Int32(new_cut),
                                        )
                                cute.arch.sync_threads()
                        cute.arch.sync_threads()
                    trim_slot = next_trim_slot
                    tile += Int32(self.tile_keys)

                for ql in cutlass.range(actual_q, unroll=1):
                    r = row_base + ql
                    cnt = _smem_ld_i32(scalars_addr, Int32(4) + ql)
                    if cnt > Int32(512):
                        if cutlass.const_expr(self.carry5b):
                            cnt, _ = _trim_smem_5b_512(
                                carry_lo,
                                carry_hi,
                                ql * Int32(carry_cap),
                                cnt,
                                tx,
                                hist,
                                out_slots,
                                scalars,
                                threads=self.threads,
                                hist_u16=True,
                                slots_u16=True,
                            )
                        elif cutlass.const_expr(self.pack4b):
                            if use_pack4b:
                                cnt, _ = _trim_smem_packed_u32_512(
                                    carry_packed,
                                    ql * eff_carry_cap,
                                    cnt,
                                    tx,
                                    hist,
                                    out_slots,
                                    scalars,
                                    threads=self.threads,
                                    hist_u16=True,
                                    slots_u16=True,
                                )
                            else:
                                cnt, _ = _trim_smem_u16_512(
                                    carry_val,
                                    carry_idx,
                                    ql * eff_carry_cap,
                                    cnt,
                                    tx,
                                    hist,
                                    out_slots,
                                    scalars,
                                    threads=self.threads,
                                    hist_u16=True,
                                    slots_u16=True,
                                )
                        else:
                            cnt, _ = _trim_smem_u16_512(
                                carry_val,
                                carry_idx,
                                ql * Int32(carry_cap),
                                cnt,
                                tx,
                                hist,
                                out_slots,
                                scalars,
                                threads=self.threads,
                                hist_u16=True,
                                slots_u16=True,
                            )
                    if cutlass.const_expr(self.ctas > 1):
                        pbase = (
                            Int64(r) * Int64(self.partial_stride) + Int64(partition)
                        ) * Int64(512)
                        if tx < cnt:
                            if cutlass.const_expr(self.carry5b):
                                pk = Uint32(carry_lo[ql * Int32(carry_cap) + tx])
                                hi8 = Uint32(carry_hi[ql * Int32(carry_cap) + tx])
                                partial_values[pbase + Int64(tx)] = Uint16(
                                    pk & Uint32(0xFFFF)
                                )
                                partial_indices[pbase + Int64(tx)] = begin + Int32(
                                    (pk >> Uint32(16)) | (hi8 << Uint32(16))
                                )
                            elif cutlass.const_expr(self.pack4b):
                                if use_pack4b:
                                    pk = Uint32(carry_packed[ql * eff_carry_cap + tx])
                                    partial_values[pbase + Int64(tx)] = Uint16(
                                        pk & Uint32(0xFFFF)
                                    )
                                    partial_indices[pbase + Int64(tx)] = begin + Int32(
                                        pk >> Uint32(16)
                                    )
                                else:
                                    partial_values[pbase + Int64(tx)] = Uint16(
                                        carry_val[ql * eff_carry_cap + tx]
                                    )
                                    partial_indices[pbase + Int64(tx)] = Int32(
                                        carry_idx[ql * eff_carry_cap + tx]
                                    )
                            else:
                                partial_values[pbase + Int64(tx)] = Uint16(
                                    carry_val[ql * Int32(carry_cap) + tx]
                                )
                                partial_indices[pbase + Int64(tx)] = Int32(
                                    carry_idx[ql * Int32(carry_cap) + tx]
                                )
                        if tx == Int32(0):
                            packed_cnt = (
                                (cnt & Int32(0xFFFF)) | (eff_ctas << Int32(16))
                                if partition == Int32(0)
                                else cnt
                            )
                            partial_counts[
                                Int64(r) * Int64(self.count_stride) + Int64(partition)
                            ] = packed_cnt
                    else:
                        if cutlass.const_expr(self.carry5b):
                            _bitonic_sort_512_5b_to_out(
                                out_indices,
                                out_values,
                                r,
                                carry_lo,
                                carry_hi,
                                ql * Int32(carry_cap),
                                cnt,
                                begin,
                                tx,
                            )
                        elif cutlass.const_expr(self.pack4b):
                            if use_pack4b:
                                _bitonic_sort_512_packed_u32_to_out(
                                    out_indices,
                                    out_values,
                                    r,
                                    carry_packed,
                                    ql * eff_carry_cap,
                                    cnt,
                                    begin,
                                    tx,
                                )
                            else:
                                _bitonic_sort_512_u16_to_out(
                                    out_indices,
                                    out_values,
                                    r,
                                    carry_idx,
                                    carry_val,
                                    ql * eff_carry_cap,
                                    cnt,
                                    tx,
                                )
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

            row_base += Int32(self.q_tile)
            if cutlass.const_expr(self.q_tile <= 6):
                if row_base < group_end:
                    cute.arch.sync_threads()

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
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
        *,
        use_cg: cutlass.Constexpr[bool] = False,
        mask_part0: cutlass.Constexpr[bool] = True,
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
            c0_idx = Int64(row) * Int64(self.count_stride) + Int64(part0)
            if cutlass.const_expr(use_cg):
                raw_c0 = _ld_global_cg_i32(get_ptr_as_int64(partial_counts, c0_idx))
            else:
                raw_c0 = Int32(partial_counts[c0_idx])
            if cutlass.const_expr(mask_part0):
                cnt0 = raw_c0 & Int32(0xFFFF) if part0 == Int32(0) else raw_c0
            else:
                cnt0 = raw_c0
            cnt1 = Int32(0)
            if part1 < p_end:
                c1_idx = Int64(row) * Int64(self.count_stride) + Int64(part1)
                if cutlass.const_expr(use_cg):
                    cnt1 = _ld_global_cg_i32(get_ptr_as_int64(partial_counts, c1_idx))
                else:
                    cnt1 = Int32(partial_counts[c1_idx])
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
                        p_off = pbase + Int64(t512)
                        if cutlass.const_expr(use_cg):
                            u = Uint32(
                                _ld_global_cg_u16(
                                    get_ptr_as_int64(partial_values, p_off)
                                )
                            )
                            idx_v = _ld_global_cg_i32(
                                get_ptr_as_int64(partial_indices, p_off)
                            )
                        else:
                            u = Uint32(partial_values[p_off])
                            idx_v = Int32(partial_indices[p_off])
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
                                hist_u16=True,
                                slots_u16=True,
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
                            hist_u16=True,
                            slots_u16=True,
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
                        p_off = pbase + Int64(t512)
                        if cutlass.const_expr(use_cg):
                            u = Uint32(
                                _ld_global_cg_u16(
                                    get_ptr_as_int64(partial_values, p_off)
                                )
                            )
                            idx_v = _ld_global_cg_i32(
                                get_ptr_as_int64(partial_indices, p_off)
                            )
                        else:
                            u = Uint32(partial_values[p_off])
                            idx_v = Int32(partial_indices[p_off])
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
                hist_u16=True,
                slots_u16=True,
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
        lane = tx % Int32(32)
        lt_mask = (Uint32(1) << Uint32(lane)) - Uint32(1)

        smem = cutlass.utils.SmemAllocator()
        if cutlass.const_expr(self.fast_merge2):
            carry_val = smem.allocate_tensor(
                Uint16, cute.make_layout((1024,)), byte_alignment=16
            )
            carry_idx = smem.allocate_tensor(
                Int32, cute.make_layout((1024,)), byte_alignment=16
            )
            hist = smem.allocate_tensor(
                Uint16, cute.make_layout((1025,)), byte_alignment=16
            )
            out_slots = smem.allocate_tensor(
                Uint16, cute.make_layout((512,)), byte_alignment=16
            )
            scalars = smem.allocate_tensor(
                Int32, cute.make_layout((8,)), byte_alignment=16
            )
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

            c_base = Int64(row) * Int64(self.count_stride)
            raw0 = Int32(partial_counts[c_base])
            cnt0 = raw0 & Int32(0xFFFF)
            eff_raw = Int32(Uint32(raw0) >> Uint32(16))
            eff_ctas = (
                eff_raw if (eff_raw > Int32(0)) & (eff_raw <= Int32(2)) else Int32(2)
            )
            cnt1 = Int32(0)
            if eff_ctas > Int32(1):
                cnt1 = Int32(partial_counts[c_base + Int64(1)])
            pbase0 = Int64(row) * Int64(self.partial_stride) * Int64(512)
            has0 = tx < cnt0
            has1 = tx < cnt1
            v0 = Uint32(0xFF80)
            i0 = Int32(-1)
            v1 = Uint32(0xFF80)
            i1 = Int32(-1)
            if has0:
                v0 = Uint32(partial_values[pbase0 + Int64(tx)])
                i0 = Int32(partial_indices[pbase0 + Int64(tx)])
            if has1:
                pbase1 = pbase0 + Int64(512)
                v1 = Uint32(partial_values[pbase1 + Int64(tx)])
                i1 = Int32(partial_indices[pbase1 + Int64(tx)])
            on = cnt0 + cnt1
            pos = Int32(2147483647)
            val = Uint32(0xFF80)
            if on > Int32(512):
                hist_addr = shared_ptr_to_u32(hist.iterator)
                scalars_addr = shared_ptr_to_u32(scalars.iterator)
                bank = (tx // Int32(32)) & Int32(3)
                bank_addr = hist_addr + bank * Int32(512)
                hist[tx] = Uint16(0)
                hist[tx + Int32(512)] = Uint16(0)
                if tx == Int32(0):
                    hist[Int32(1024)] = Uint16(0)
                    _smem_st_i32(scalars_addr, Int32(0), Int32(0))
                    _smem_st_i32(scalars_addr, Int32(3), Int32(0))
                k0 = Uint32(0x007F)
                k1 = Uint32(0x007F)
                if has0:
                    carry_val[tx] = Uint16(v0)
                    carry_idx[tx] = i0
                    k0 = _bf16_bits_to_ordered(v0)
                if has1:
                    carry_val[cnt0 + tx] = Uint16(v1)
                    carry_idx[cnt0 + tx] = i1
                    k1 = _bf16_bits_to_ordered(v1)
                cute.arch.sync_threads()

                if k0 > Uint32(0x007F):
                    _smem_red_u16(bank_addr, Int32(k0 >> Uint32(8)))
                if k1 > Uint32(0x007F):
                    _smem_red_u16(bank_addr, Int32(k1 >> Uint32(8)))
                cute.arch.sync_threads()

                if tx < Int32(256):
                    hist[tx] = Uint16(
                        Int32(hist[tx])
                        + Int32(hist[Int32(256) + tx])
                        + Int32(hist[Int32(512) + tx])
                        + Int32(hist[Int32(768) + tx])
                    )
                cute.arch.sync_threads()
                _warp_suffix_pivot_256(
                    hist_addr,
                    tx,
                    Int32(512),
                    scalars_addr,
                    record_total=True,
                    hist_u16=True,
                )
                cute.arch.sync_threads()

                valid_total = _smem_ld_i32(scalars_addr, Int32(3))
                sel_cnt = Int32(512)
                if valid_total <= Int32(512):
                    acc0 = k0 > Uint32(0x007F)
                    acc1 = k1 > Uint32(0x007F)
                    m0 = cute.arch.vote_ballot_sync(acc0)
                    m1 = cute.arch.vote_ballot_sync(acc1)
                    n0 = Int32(cute.arch.popc(m0))
                    n1 = Int32(cute.arch.popc(m1))
                    wn = n0 + n1
                    wbase = Int32(0)
                    if (lane == Int32(0)) & (wn > Int32(0)):
                        wbase = _smem_xadd_i32(scalars_addr, Int32(0), wn)
                    wbase = cute.arch.shuffle_sync(wbase, Int32(0))
                    if acc0:
                        p0 = wbase + Int32(cute.arch.popc(m0 & lt_mask))
                        if p0 < Int32(512):
                            out_slots[p0] = Uint16(tx)
                    if acc1:
                        p1 = wbase + n0 + Int32(cute.arch.popc(m1 & lt_mask))
                        if p1 < Int32(512):
                            out_slots[p1] = Uint16(cnt0 + tx)
                    cute.arch.sync_threads()
                    sel_cnt = valid_total
                else:
                    pivot_hi = _smem_ld_i32(scalars_addr, Int32(1))
                    rem_hi = _smem_ld_i32(scalars_addr, Int32(2))
                    hist[tx] = Uint16(0)
                    hist[tx + Int32(512)] = Uint16(0)
                    cute.arch.sync_threads()

                    hi0 = Int32(k0 >> Uint32(8))
                    hi1 = Int32(k1 >> Uint32(8))
                    gt0 = (k0 > Uint32(0x007F)) & (hi0 > pivot_hi)
                    gt1 = (k1 > Uint32(0x007F)) & (hi1 > pivot_hi)
                    eq_hi0 = (k0 > Uint32(0x007F)) & (hi0 == pivot_hi)
                    eq_hi1 = (k1 > Uint32(0x007F)) & (hi1 == pivot_hi)
                    if eq_hi0:
                        _smem_red_u16(bank_addr, Int32(k0 & Uint32(0xFF)))
                    if eq_hi1:
                        _smem_red_u16(bank_addr, Int32(k1 & Uint32(0xFF)))
                    m0 = cute.arch.vote_ballot_sync(gt0)
                    m1 = cute.arch.vote_ballot_sync(gt1)
                    n0 = Int32(cute.arch.popc(m0))
                    n1 = Int32(cute.arch.popc(m1))
                    wn = n0 + n1
                    wbase = Int32(0)
                    if (lane == Int32(0)) & (wn > Int32(0)):
                        wbase = _smem_xadd_i32(scalars_addr, Int32(0), wn)
                    wbase = cute.arch.shuffle_sync(wbase, Int32(0))
                    if gt0:
                        p0 = wbase + Int32(cute.arch.popc(m0 & lt_mask))
                        if p0 < Int32(512):
                            out_slots[p0] = Uint16(tx)
                    if gt1:
                        p1 = wbase + n0 + Int32(cute.arch.popc(m1 & lt_mask))
                        if p1 < Int32(512):
                            out_slots[p1] = Uint16(cnt0 + tx)
                    cute.arch.sync_threads()

                    if tx < Int32(256):
                        hist[tx] = Uint16(
                            Int32(hist[tx])
                            + Int32(hist[Int32(256) + tx])
                            + Int32(hist[Int32(512) + tx])
                            + Int32(hist[Int32(768) + tx])
                        )
                    cute.arch.sync_threads()
                    _warp_suffix_pivot_256(
                        hist_addr,
                        tx,
                        rem_hi,
                        scalars_addr,
                        record_total=False,
                        hist_u16=True,
                    )
                    cute.arch.sync_threads()

                    pivot_lo = _smem_ld_i32(scalars_addr, Int32(1))
                    lo0 = Int32(k0 & Uint32(0xFF))
                    lo1 = Int32(k1 & Uint32(0xFF))
                    lgt0 = eq_hi0 & (lo0 > pivot_lo)
                    lgt1 = eq_hi1 & (lo1 > pivot_lo)
                    leq0 = eq_hi0 & (lo0 == pivot_lo)
                    leq1 = eq_hi1 & (lo1 == pivot_lo)
                    mg0 = cute.arch.vote_ballot_sync(lgt0)
                    mg1 = cute.arch.vote_ballot_sync(lgt1)
                    ng0 = Int32(cute.arch.popc(mg0))
                    ng1 = Int32(cute.arch.popc(mg1))
                    wng = ng0 + ng1
                    bg = Int32(0)
                    if (lane == Int32(0)) & (wng > Int32(0)):
                        bg = _smem_xadd_i32(scalars_addr, Int32(0), wng)
                    bg = cute.arch.shuffle_sync(bg, Int32(0))
                    if lgt0:
                        p0 = bg + Int32(cute.arch.popc(mg0 & lt_mask))
                        if p0 < Int32(512):
                            out_slots[p0] = Uint16(tx)
                    if lgt1:
                        p1 = bg + ng0 + Int32(cute.arch.popc(mg1 & lt_mask))
                        if p1 < Int32(512):
                            out_slots[p1] = Uint16(cnt0 + tx)
                    me0 = cute.arch.vote_ballot_sync(leq0)
                    me1 = cute.arch.vote_ballot_sync(leq1)
                    ne0 = Int32(cute.arch.popc(me0))
                    ne1 = Int32(cute.arch.popc(me1))
                    wne = ne0 + ne1
                    old_rem = Int32(0)
                    if (lane == Int32(0)) & (wne > Int32(0)):
                        old_rem = _smem_xadd_i32(scalars_addr, Int32(2), -wne)
                    old_rem = cute.arch.shuffle_sync(old_rem, Int32(0))
                    if leq0:
                        rs0 = old_rem - Int32(cute.arch.popc(me0 & lt_mask))
                        if rs0 > Int32(0):
                            out_slots[Int32(512) - rs0] = Uint16(tx)
                    if leq1:
                        rs1 = old_rem - ne0 - Int32(cute.arch.popc(me1 & lt_mask))
                        if rs1 > Int32(0):
                            out_slots[Int32(512) - rs1] = Uint16(cnt0 + tx)
                    cute.arch.sync_threads()

                if tx < sel_cnt:
                    src = Int32(out_slots[tx])
                    raw_pos = Int32(carry_idx[src])
                    raw_val = Uint32(carry_val[src])
                    if (raw_pos >= Int32(0)) & (raw_val != Uint32(0xFF80)):
                        pos = raw_pos
                        val = raw_val
            else:
                if has0:
                    carry_val[tx] = Uint16(v0)
                    carry_idx[tx] = i0
                if has1:
                    carry_val[cnt0 + tx] = Uint16(v1)
                    carry_idx[cnt0 + tx] = i1
                cute.arch.sync_threads()
                if tx < on:
                    raw_pos = Int32(carry_idx[tx])
                    raw_val = Uint32(carry_val[tx])
                    if (raw_pos >= Int32(0)) & (raw_val != Uint32(0xFF80)):
                        pos = raw_pos
                        val = raw_val
            cute.arch.sync_threads()
            _bitonic_sort_512_regs_pingpong_to_out(
                out_indices, out_values, row, carry_idx, carry_val, pos, val, tx
            )
            if cutlass.const_expr(self.use_pdl):
                cute.arch.sync_threads()
                cute.arch.griddepcontrol_launch_dependents()
        else:
            carry_val = smem.allocate_tensor(
                Uint16, cute.make_layout((2048,)), byte_alignment=16
            )
            carry_idx = smem.allocate_tensor(
                Int32, cute.make_layout((2048,)), byte_alignment=16
            )
            hist = smem.allocate_tensor(
                Uint16, cute.make_layout((1025,)), byte_alignment=16
            )
            out_slots = smem.allocate_tensor(
                Uint16, cute.make_layout((512,)), byte_alignment=16
            )
            scalars = smem.allocate_tensor(
                Int32, cute.make_layout((8,)), byte_alignment=16
            )
            scalars_addr = shared_ptr_to_u32(scalars.iterator)

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

            # Decode dynamic active partition count packed into partial_counts[row, 0]
            # so short-extent decode rows skip inactive partitions >= eff_ctas.
            raw0 = Int32(partial_counts[Int64(row) * Int64(self.count_stride)])
            eff_raw = Int32(Uint32(raw0) >> Uint32(16))
            eff_ctas = (
                eff_raw
                if (eff_raw > Int32(0)) & (eff_raw <= Int32(self.ctas))
                else Int32(self.ctas)
            )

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
                # W30.10 S3.3: For merge_splits==2 with runtime eff_ctas <= 16 (e.g.
                # weighted_split decode with M=55, eff_ctas=13 -> 39 KB/row), run
                # 1-pass directly on by==0 to eliminate the 2nd global .cg roundtrip.
                fast_1pass = (
                    eff_ctas <= Int32(16)
                    if cutlass.const_expr(self.merge_splits_active == 2)
                    else cutlass.Boolean(False)
                )
                p_start = Int32(0)
                p_end = eff_ctas
                if not fast_1pass:
                    p_start = (eff_ctas * by) // Int32(self.merge_splits_active)
                    p_end = (eff_ctas * (by + Int32(1))) // Int32(
                        self.merge_splits_active
                    )
                if (not fast_1pass) | (by == Int32(0)):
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
                    if fast_1pass:
                        _bitonic_sort_512_u16_to_out(
                            out_indices,
                            out_values,
                            row,
                            carry_idx,
                            carry_val,
                            Int32(0),
                            sub_n,
                            tx,
                        )
                    else:
                        dst_slot = Int32(self.ctas) + by
                        pbase = (
                            Int64(row) * Int64(self.partial_stride) + Int64(dst_slot)
                        ) * Int64(512)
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
                            arrived = atomic_add_global_i32(
                                counter_addr, Int32(1)
                            ) + Int32(1)
                            _smem_st_i32(scalars_addr, Int32(0), arrived)
                        cute.arch.sync_threads()
                        if _smem_ld_i32(scalars_addr, Int32(0)) == Int32(
                            self.merge_splits_active
                        ):
                            threadfence()
                            if tx == Int32(0):
                                partial_counts[counter_idx] = Int32(0)
                            # Direct L2-coherent (.cg) gather of 2 or 4 sub-merger outputs
                            # (total <= 4 * 512 = 2048 = carry_val capacity; zero extra loop
                            # inlining -> guaranteed <= 24 B stack).
                            c_row_base = Int64(row) * Int64(self.count_stride) + Int64(
                                self.ctas
                            )
                            total_n = Int32(0)
                            for sp in cutlass.range_constexpr(self.merge_splits_active):
                                c_addr = get_ptr_as_int64(
                                    partial_counts, c_row_base + Int64(sp)
                                )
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
                                    hist_u16=True,
                                    slots_u16=True,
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

            if cutlass.const_expr(self.use_pdl):
                cute.arch.sync_threads()
                cute.arch.griddepcontrol_launch_dependents()
