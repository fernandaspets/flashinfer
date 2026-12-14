"""Bounded fused token selection and hierarchical block candidate publication.

Each partition retains token top-512 and block-max top-2048 independently.
Only those bounded carries cross CTA boundaries; no context-sized scores are
materialized. Block maxima consume the scorer's final BF16-rounded values.
"""

from __future__ import annotations

import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint16, Uint32

from b12x._lib.intrinsics.atomics import atomic_add_global_i32, ld_shared_u32
from b12x._lib.intrinsics.math import fmax_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_nc_u32,
    ld_global_nc_v4_u32,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_global_v4_u32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.packed import f32_to_raw_bits
from b12x._lib.intrinsics.sync import threadfence
from .fused_indexer import _mxfp4_order_small_output, _mxfp4_radix_select
from .mxfp4 import (
    _DSA_INDEXER_SMALL_GROUP_EFF_CTA_CAP,
    _DSA_INDEXER_SMALL_GROUP_LONG_CTX_CTA_CAP,
    _DSA_INDEXER_SMALL_GROUP_LONG_CTX_MIN_EXTENT,
    _MAX_WEIGHTED_REQS,
    _WEIGHTED_REQ_SMEM_BYTES,
    _assign_weighted_req_partition,
    _bf16_bits_to_ordered,
    _bitonic_sort_512_u16_to_out,
    _f32_gt_exact,
    _flat,
    _fused_bf16_pack_weights,
    _fused_bf16_pair_accumulate,
    _fused_bf16_products_word,
    _ld_global_cg_i32,
    _ld_global_cg_u16,
    _load_k_token_v4,
    _mxfp4_mma,
    _ordered_cut_to_f32_bits,
    _pack_bf16_pair,
    _packed_word,
    _qstart_max_groups,
    _radix_select_u16_to_slots,
    _resolve_qstart_group_warp,
    _resolve_request_row,
    _smem_ld_i32,
    _smem_ld_u32,
    _smem_red_i32,
    _smem_st_i32,
    _smem_st_u32,
    _smem_xadd_i32,
    _TensorCorePagedScore,
    _trim_smem_u16_512,
    _warp_suffix_pivot_256,
    dsa_hier_prefilter_enabled,
    dsa_indexer_min_keys_per_cta,
    dsa_mq_cut_f32_enabled,
    dsa_mq_hoist_qs_enabled,
    dsa_small_group_long_ctx_uncap_enabled,
)


def hierarchical_scratch_shapes(rows: int, ctas: int) -> dict:
    """Return dtype/shape pairs for bounded, caller-owned producer scratch."""
    if rows < 1 or ctas < 1:
        raise ValueError("hierarchical rows and CTA count must be positive")
    if rows * ctas > 2**31 - 1:
        raise ValueError("hierarchical rows times CTA count exceeds CUDA grid x limit")
    partial = (rows, ctas, 2560) if ctas > 1 else (1,)
    return {
        "partial_indices": (torch.int32, partial),
        "partial_values": (torch.float32, partial),
        "partial_counts": (torch.int32, (rows, ctas, 2) if ctas > 1 else (1,)),
        "block_indices": (torch.int32, (rows, 2048)),
        "block_values": (torch.float32, (rows, 2048)),
        "selected_values": (torch.float32, (rows, 512)),
        "state": (torch.int32, (2,)),
    }


@cute.jit
def _trim(
    values,
    ids,
    count,
    topk: cutlass.Constexpr[int],
    capacity: cutlass.Constexpr[int],
    tx,
    hist,
    selected,
    scalars,
    priority_id: Int32 | None = None,
):
    if count > Int32(topk):
        _mxfp4_radix_select(
            values,
            ids,
            values,
            ids,
            count,
            Int32(topk),
            tx,
            hist,
            hist,
            selected,
            shared_ptr_to_u32(hist.iterator),
            shared_ptr_to_u32(scalars.iterator),
            shared_ptr_to_u32(scalars.iterator) + Int32(4),
            shared_ptr_to_u32(scalars.iterator) + Int32(8),
            max_items=capacity,
            indices_only=True,
            priority_id=priority_id,
        )
        rv = cute.make_rmem_tensor(((topk + 1023) // 1024,), Float32)
        ri = cute.make_rmem_tensor(((topk + 1023) // 1024,), Int32)
        for slot in cutlass.range_constexpr((topk + 1023) // 1024):
            i = tx + Int32(slot * 1024)
            if i < Int32(topk):
                source = Int32(selected[i])
                rv[slot] = Float32(values[source])
                ri[slot] = Int32(ids[source])
        cute.arch.sync_threads()
        for slot in cutlass.range_constexpr((topk + 1023) // 1024):
            i = tx + Int32(slot * 1024)
            if i < Int32(topk):
                values[i] = rv[slot]
                ids[i] = ri[slot]
        cute.arch.sync_threads()
        count = Int32(topk)
    return count


@cute.jit
def _row_output(ptr):
    return cute.make_tensor(
        ptr,
        cute.make_layout(
            (Int64(1) << Int64(30), Int64(512)), stride=(Int64(512), Int64(1))
        ),
    )


class HierarchicalFusedMXFP4:
    """Pointer-only local/merge programs with runtime rows, widths and strides.

    ``scorer`` may supply the production scorer's eligible byte-load policy.
    The scorer must provide the exact ``_score_tile_fused`` helper and dense
    logical indexing. Compilation and scratch ownership belong to the caller.
    """

    def __init__(self, heads: int, page_size: int, ctas: int = 1, scorer=None):
        if heads < 1 or heads > 64 or 64 % heads:
            raise ValueError("MXFP4 heads must divide 64")
        if page_size < 8 or page_size % 8 or not 1 <= ctas < 2**31:
            raise ValueError("invalid hierarchical page size or CTA count")
        self.ctas = int(ctas)
        self.heads = int(heads)
        self.page_size = int(page_size)
        self._use_fast_scorer = scorer is None
        self.scorer = (
            scorer
            if scorer is not None
            else _TensorCorePagedScore(heads, False, page_size)
        )

    @cute.jit
    def local(
        self,
        q: cute.Pointer,
        qs: cute.Pointer,
        weights: cute.Pointer,
        pool: cute.Pointer,
        pages: cute.Pointer,
        lengths: cute.Pointer,
        active: cute.Pointer,
        out_indices: cute.Pointer,
        out_values: cute.Pointer,
        block_indices: cute.Pointer,
        block_values: cute.Pointer,
        partial_indices: cute.Pointer,
        partial_values: cute.Pointer,
        partial_counts: cute.Pointer,
        state: cute.Pointer,
        rows: Int32,
        width: Int32,
        page_width: Int32,
        page_row_stride: Int64,
        pool_stride: Int64,
        pool_pages: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            _flat(q),
            _flat(qs),
            _flat(weights),
            _flat(pool),
            _flat(pages),
            _flat(lengths),
            _flat(active),
            _row_output(out_indices),
            _row_output(out_values),
            _flat(block_indices),
            _flat(block_values),
            _flat(partial_indices),
            _flat(partial_values),
            _flat(partial_counts),
            _flat(state),
            rows,
            width,
            page_width,
            page_row_stride,
            pool_stride,
            pool_pages,
            False,
        ).launch(
            grid=(Int64(rows) * Int64(self.ctas), 1, 1),
            block=(1024, 1, 1),
            stream=stream,
        )

    @cute.jit
    def merge(
        self,
        lengths: cute.Pointer,
        active: cute.Pointer,
        out_indices: cute.Pointer,
        out_values: cute.Pointer,
        block_indices: cute.Pointer,
        block_values: cute.Pointer,
        partial_indices: cute.Pointer,
        partial_values: cute.Pointer,
        partial_counts: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            None,
            None,
            None,
            None,
            None,
            _flat(lengths),
            _flat(active),
            _row_output(out_indices),
            _row_output(out_values),
            _flat(block_indices),
            _flat(block_values),
            _flat(partial_indices),
            _flat(partial_values),
            _flat(partial_counts),
            None,
            rows,
            Int32(0),
            Int32(0),
            Int64(0),
            Int64(0),
            Int64(0),
            True,
        ).launch(grid=(rows, 1, 1), block=(1024, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        q,
        qs,
        weights,
        pool,
        pages,
        lengths,
        active,
        out_indices,
        out_values,
        block_indices,
        block_values,
        partial_indices,
        partial_values,
        partial_counts,
        state,
        rows: Int32,
        width: Int32,
        page_width: Int32,
        page_row_stride: Int64,
        pool_stride: Int64,
        pool_pages: Int64,
        merge: cutlass.Constexpr[bool],
    ):
        tx, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        tx = Int32(tx)
        if cutlass.const_expr(merge):
            row, partition = Int32(block), Int32(0)
        else:
            row = Int32(block) // Int32(self.ctas)
            partition = Int32(block) % Int32(self.ctas)
        smem = cutlass.utils.SmemAllocator()
        ov = smem.allocate_tensor(Float32, cute.make_layout((2048,)), byte_alignment=16)
        oi = smem.allocate_tensor(Int32, cute.make_layout((2048,)), byte_alignment=16)
        bv = smem.allocate_tensor(Float32, cute.make_layout((4096,)), byte_alignment=16)
        bi = smem.allocate_tensor(Int32, cute.make_layout((4096,)), byte_alignment=16)
        hist = smem.allocate_tensor(Int32, cute.make_layout((264,)), byte_alignment=16)
        selected = smem.allocate_tensor(
            Int32, cute.make_layout((2048,)), byte_alignment=16
        )
        scalars = smem.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)
        weight_pairs_per_row = (self.heads + 1) // 2
        if cutlass.const_expr(not merge and self._use_fast_scorer):
            q_smem = smem.allocate_tensor(
                Uint32, cute.make_layout((self.heads * 16,)), byte_alignment=16
            )
            qs_smem = smem.allocate_tensor(
                Uint32, cute.make_layout((self.heads,)), byte_alignment=16
            )
            w_smem = smem.allocate_tensor(
                Uint32, cute.make_layout((weight_pairs_per_row,)), byte_alignment=16
            )
        on, bn = Int32(0), Int32(0)
        visible = cutlass.min(
            cutlass.max(Int32(lengths[row]), Int32(0)),
            cutlass.max(Int32(active[0]), Int32(0)),
        )
        newest = (visible - Int32(1)) // Int32(8) if visible > Int32(0) else Int32(-1)
        if cutlass.const_expr(not merge):
            if (row == Int32(0)) & (partition == Int32(0)) & (tx < Int32(2)):
                state[tx] = Int32(0)
            visible = cutlass.min(
                cutlass.max(Int32(lengths[row]), Int32(0)),
                cutlass.max(Int32(active[0]), Int32(0)),
            )
            extent = cutlass.min(visible, width)
            blocks = (extent + Int32(7)) // Int32(8)
            begin = (Int64(blocks) * Int64(partition) // Int64(self.ctas)) * Int64(8)
            end = cutlass.min(
                Int64(extent),
                (Int64(blocks) * Int64(partition + Int32(1)) // Int64(self.ctas))
                * Int64(8),
            )
            if cutlass.const_expr(self._use_fast_scorer):
                # Stage Q, Q scales, and packed BF16 weights into SMEM once per CTA.
                total_q_words = Int32(self.heads * 16)
                idx = tx
                while idx < total_q_words:
                    bbase = Int64(row) * Int64(self.heads * 64) + Int64(idx) * Int64(4)
                    q_smem[idx] = (
                        Uint32(q[bbase])
                        | (Uint32(q[bbase + Int64(1)]) << Uint32(8))
                        | (Uint32(q[bbase + Int64(2)]) << Uint32(16))
                        | (Uint32(q[bbase + Int64(3)]) << Uint32(24))
                    )
                    idx += Int32(1024)
                if tx < Int32(self.heads):
                    sbase = Int64(row) * Int64(self.heads * 4) + Int64(tx) * Int64(4)
                    qs_smem[tx] = (
                        Uint32(qs[sbase])
                        | (Uint32(qs[sbase + Int64(1)]) << Uint32(8))
                        | (Uint32(qs[sbase + Int64(2)]) << Uint32(16))
                        | (Uint32(qs[sbase + Int64(3)]) << Uint32(24))
                    )
                if tx < Int32(weight_pairs_per_row):
                    w0 = weights[Int64(row) * Int64(self.heads) + Int64(tx * Int32(2))]
                    w1 = BFloat16(0)
                    if cutlass.const_expr(self.heads != 1):
                        w1 = weights[
                            Int64(row) * Int64(self.heads)
                            + Int64(tx * Int32(2) + Int32(1))
                        ]
                    w_smem[tx] = _fused_bf16_pack_weights(w0, w1)
                scalars_addr = shared_ptr_to_u32(scalars.iterator)
                if tx == Int32(0):
                    _smem_st_i32(scalars_addr, Int32(4), Int32(0))
                    _smem_st_i32(scalars_addr, Int32(5), Int32(0))
                cute.arch.sync_threads()

                warp = tx // Int32(32)
                lane = tx % Int32(32)
                byte_off = Int64(lane % Int32(4)) * Int64(4)
                lt_mask = (Uint32(1) << Uint32(lane)) - Uint32(1)
                lane_is_out = (lane % Int32(4)) == Int32(0)
                lane_is_even = (lane % Int32(2)) == Int32(0)
                prow = Int64(row) * page_row_stride
                tok_cutoff = Uint32(0x007F)
                blk_cutoff = Uint32(0x007F)

                tile = begin
                while tile < end:
                    if on + Int32(512) > Int32(2048):
                        on = _trim(ov, oi, on, 512, 2048, tx, hist, selected, scalars)
                        # Compute exact token cutoff from surviving 512 items.
                        min_k = Uint32(0xFFFF)
                        if tx < on:
                            min_k = _bf16_bits_to_ordered(
                                f32_to_raw_bits(Float32(ov[tx])) >> Uint32(16)
                            )
                        for delta in cutlass.range_constexpr(5):
                            min_k = cutlass.min(
                                min_k,
                                cute.arch.shuffle_sync_bfly(min_k, offset=1 << delta),
                            )
                        if lane == Int32(0):
                            hist[warp] = Int32(min_k)
                        cute.arch.sync_threads()
                        if warp == Int32(0):
                            mk = Uint32(hist[lane])
                            for delta in cutlass.range_constexpr(5):
                                mk = cutlass.min(
                                    mk,
                                    cute.arch.shuffle_sync_bfly(mk, offset=1 << delta),
                                )
                            if lane == Int32(0):
                                _smem_st_i32(scalars_addr, Int32(6), Int32(mk))
                                _smem_st_i32(scalars_addr, Int32(4), on)
                        cute.arch.sync_threads()
                        tok_cutoff = Uint32(_smem_ld_i32(scalars_addr, Int32(6)))
                    if bn + Int32(64) > Int32(4096):
                        bn = _trim(
                            bv,
                            bi,
                            bn,
                            2048,
                            4096,
                            tx,
                            hist,
                            selected,
                            scalars,
                            priority_id=newest,
                        )
                        min_bk = Uint32(0xFFFF)
                        for slot in cutlass.range_constexpr(2):
                            idx_b = tx + Int32(slot * 1024)
                            if idx_b < bn:
                                bk = _bf16_bits_to_ordered(
                                    f32_to_raw_bits(Float32(bv[idx_b])) >> Uint32(16)
                                )
                                min_bk = cutlass.min(min_bk, bk)
                        for delta in cutlass.range_constexpr(5):
                            min_bk = cutlass.min(
                                min_bk,
                                cute.arch.shuffle_sync_bfly(min_bk, offset=1 << delta),
                            )
                        if lane == Int32(0):
                            hist[warp] = Int32(min_bk)
                        cute.arch.sync_threads()
                        if warp == Int32(0):
                            mk = Uint32(hist[lane])
                            for delta in cutlass.range_constexpr(5):
                                mk = cutlass.min(
                                    mk,
                                    cute.arch.shuffle_sync_bfly(mk, offset=1 << delta),
                                )
                            if lane == Int32(0):
                                _smem_st_i32(scalars_addr, Int32(7), Int32(mk))
                                _smem_st_i32(scalars_addr, Int32(5), bn)
                        cute.arch.sync_threads()
                        blk_cutoff = Uint32(_smem_ld_i32(scalars_addr, Int32(7)))

                    base_col = tile + Int64(warp) * Int64(16)
                    if base_col < end:
                        col0 = base_col + Int64(lane // Int32(4))
                        col1 = col0 + Int64(8)
                        pcol0 = base_col // Int64(self.page_size)
                        pcol1 = (base_col + Int64(8)) // Int64(self.page_size)
                        tok0 = col0 % Int64(self.page_size)
                        tok1 = col1 % Int64(self.page_size)

                        p0 = Int64(-1)
                        if pcol0 < Int64(page_width):
                            p0 = Int64(pages[prow + pcol0])
                        p0_valid = (p0 >= Int64(0)) & (p0 < pool_pages)
                        p1 = p0
                        if cutlass.const_expr(self.page_size == 8):
                            p1 = Int64(-1)
                            if pcol1 < Int64(page_width):
                                p1 = Int64(pages[prow + pcol1])
                        elif pcol1 != pcol0:
                            p1 = Int64(-1)
                            if pcol1 < Int64(page_width):
                                p1 = Int64(pages[prow + pcol1])
                        p1_valid = (p1 >= Int64(0)) & (p1 < pool_pages)

                        a0_0 = Uint32(0)
                        a2_0 = Uint32(0)
                        a0_1 = Uint32(0)
                        a2_1 = Uint32(0)
                        sfa0 = Uint32(0x7F7F7F7F)
                        if p0_valid:
                            kb0 = p0 * pool_stride + tok0 * Int64(64)
                            sb0 = (
                                p0 * pool_stride
                                + Int64(self.page_size * 64)
                                + tok0 * Int64(4)
                            )
                            a0_0 = _packed_word(pool, kb0 + byte_off)
                            a2_0 = _packed_word(pool, kb0 + byte_off + Int64(16))
                            a0_1 = _packed_word(pool, kb0 + byte_off + Int64(32))
                            a2_1 = _packed_word(pool, kb0 + byte_off + Int64(48))
                            if lane_is_even:
                                sfa0 = _packed_word(pool, sb0)

                        a1_0 = Uint32(0)
                        a3_0 = Uint32(0)
                        a1_1 = Uint32(0)
                        a3_1 = Uint32(0)
                        sfa1 = Uint32(0x7F7F7F7F)
                        if p1_valid:
                            kb1 = p1 * pool_stride + tok1 * Int64(64)
                            sb1 = (
                                p1 * pool_stride
                                + Int64(self.page_size * 64)
                                + tok1 * Int64(4)
                            )
                            a1_0 = _packed_word(pool, kb1 + byte_off)
                            a3_0 = _packed_word(pool, kb1 + byte_off + Int64(16))
                            a1_1 = _packed_word(pool, kb1 + byte_off + Int64(32))
                            a3_1 = _packed_word(pool, kb1 + byte_off + Int64(48))
                            if not lane_is_even:
                                sfa1 = _packed_word(pool, sb1)

                        sfa_full = sfa0 if lane_is_even else sfa1
                        sfa_k0 = sfa_full & Uint32(0xFFFF)
                        sfa_k1 = (sfa_full >> Uint32(16)) & Uint32(0xFFFF)

                        tot0 = Float32(0.0)
                        tot1 = Float32(0.0)
                        for head_tile in cutlass.range_constexpr((self.heads + 7) // 8):
                            head = Int32(head_tile * 8) + lane // Int32(4)
                            b0_0 = Uint32(0)
                            b1_0 = Uint32(0)
                            b0_1 = Uint32(0)
                            b1_1 = Uint32(0)
                            sfb_full = Uint32(0x7F7F7F7F)
                            if head < Int32(self.heads):
                                qwb = head * Int32(16) + (lane % Int32(4))
                                b0_0 = Uint32(q_smem[qwb])
                                b1_0 = Uint32(q_smem[qwb + Int32(4)])
                                b0_1 = Uint32(q_smem[qwb + Int32(8)])
                                b1_1 = Uint32(q_smem[qwb + Int32(12)])
                                sfb_full = Uint32(qs_smem[head])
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
                                sfa_k0,
                                sfb_full & Uint32(0xFFFF),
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
                                sfa_k1,
                                (sfb_full >> Uint32(16)) & Uint32(0xFFFF),
                            )
                            w_idx = Int32(head_tile * 4) + (lane % Int32(4))
                            w_word = Uint32(0)
                            if w_idx < Int32(weight_pairs_per_row):
                                w_word = Uint32(w_smem[w_idx])
                            p_lo = _fused_bf16_products_word(
                                d0, d1, w_word, fused_relu=True
                            )
                            p_hi = _fused_bf16_products_word(
                                d2, d3, w_word, fused_relu=True
                            )
                            for hp in cutlass.range_constexpr(
                                min(4, weight_pairs_per_row)
                            ):
                                src_lane = (lane // Int32(4)) * Int32(4) + Int32(hp)
                                pk0 = cute.arch.shuffle_sync(p_lo, src_lane)
                                pk1 = cute.arch.shuffle_sync(p_hi, src_lane)
                                if cutlass.const_expr(self.heads == 1):
                                    tot0 += u32_as_f32(pk0 << Uint32(16))
                                    tot1 += u32_as_f32(pk1 << Uint32(16))
                                else:
                                    tot0 = _fused_bf16_pair_accumulate(tot0, pk0)
                                    tot1 = _fused_bf16_pair_accumulate(tot1, pk1)

                        v0_ok = lane_is_out & p0_valid & (col0 < end)
                        v1_ok = lane_is_out & p1_valid & (col1 < end)
                        f0 = (
                            Float32(BFloat16(tot0)) if v0_ok else Float32(-float("inf"))
                        )
                        f1 = (
                            Float32(BFloat16(tot1)) if v1_ok else Float32(-float("inf"))
                        )
                        k0 = _bf16_bits_to_ordered(f32_to_raw_bits(f0) >> Uint32(16))
                        k1 = _bf16_bits_to_ordered(f32_to_raw_bits(f1) >> Uint32(16))
                        acc0 = v0_ok & (k0 > tok_cutoff)
                        acc1 = v1_ok & (k1 > tok_cutoff)
                        m0 = cute.arch.vote_ballot_sync(acc0)
                        m1 = cute.arch.vote_ballot_sync(acc1)
                        n0 = Int32(cute.arch.popc(m0))
                        n1 = Int32(cute.arch.popc(m1))
                        wn = n0 + n1
                        wbase = Int32(0)
                        if (lane == Int32(0)) & (wn > Int32(0)):
                            wbase = _smem_xadd_i32(scalars_addr, Int32(4), wn)
                        wbase = cute.arch.shuffle_sync(wbase, Int32(0))
                        if acc0:
                            slot = wbase + Int32(cute.arch.popc(m0 & lt_mask))
                            ov[slot] = f0
                            oi[slot] = Int32(col0)
                        if acc1:
                            slot = wbase + n0 + Int32(cute.arch.popc(m1 & lt_mask))
                            ov[slot] = f1
                            oi[slot] = Int32(col1)

                        # On-the-fly in-register 8-key block-max via 3 butterfly shuffles.
                        bm0 = f0
                        bm1 = f1
                        bm0 = fmax_f32(bm0, cute.arch.shuffle_sync_bfly(bm0, offset=4))
                        bm0 = fmax_f32(bm0, cute.arch.shuffle_sync_bfly(bm0, offset=8))
                        bm0 = fmax_f32(bm0, cute.arch.shuffle_sync_bfly(bm0, offset=16))
                        bm1 = fmax_f32(bm1, cute.arch.shuffle_sync_bfly(bm1, offset=4))
                        bm1 = fmax_f32(bm1, cute.arch.shuffle_sync_bfly(bm1, offset=8))
                        bm1 = fmax_f32(bm1, cute.arch.shuffle_sync_bfly(bm1, offset=16))
                        if lane == Int32(0):
                            blk0 = Int32(base_col // Int64(8))
                            is_new0 = (visible > Int32(0)) & (blk0 == newest)
                            if is_new0:
                                bm0 = Float32(float("inf"))
                            bk0 = (
                                Uint32(0xFFFF)
                                if is_new0
                                else _bf16_bits_to_ordered(
                                    f32_to_raw_bits(bm0) >> Uint32(16)
                                )
                            )
                            if bk0 > blk_cutoff:
                                bslot = _smem_xadd_i32(scalars_addr, Int32(5), Int32(1))
                                bv[bslot] = bm0
                                bi[bslot] = blk0
                            if base_col + Int64(8) < end:
                                blk1 = blk0 + Int32(1)
                                is_new1 = (visible > Int32(0)) & (blk1 == newest)
                                if is_new1:
                                    bm1 = Float32(float("inf"))
                                bk1 = (
                                    Uint32(0xFFFF)
                                    if is_new1
                                    else _bf16_bits_to_ordered(
                                        f32_to_raw_bits(bm1) >> Uint32(16)
                                    )
                                )
                                if bk1 > blk_cutoff:
                                    bslot = _smem_xadd_i32(
                                        scalars_addr, Int32(5), Int32(1)
                                    )
                                    bv[bslot] = bm1
                                    bi[bslot] = blk1
                    cute.arch.sync_threads()
                    on = _smem_ld_i32(scalars_addr, Int32(4))
                    bn = _smem_ld_i32(scalars_addr, Int32(5))
                    cute.arch.sync_threads()
                    tile += Int64(512)
            else:
                tile = Int32(begin)
                while Int64(tile) < end:
                    n = cutlass.min(Int32(512), Int32(end - Int64(tile)))
                    nb = (n + Int32(7)) // Int32(8)
                    if on + n > Int32(2048):
                        on = _trim(ov, oi, on, 512, 2048, tx, hist, selected, scalars)
                    if bn + nb > Int32(4096):
                        bn = _trim(
                            bv,
                            bi,
                            bn,
                            2048,
                            4096,
                            tx,
                            hist,
                            selected,
                            scalars,
                            priority_id=newest,
                        )
                    if tx < n:
                        ov[on + tx] = Float32(-float("inf"))
                        oi[on + tx] = Int32(-1)
                    cute.arch.sync_threads()
                    self.scorer._score_tile_fused(
                        q,
                        qs,
                        weights,
                        pool,
                        pages,
                        lengths,
                        active,
                        partial_indices,
                        partial_counts,
                        ov,
                        rows,
                        Int32(end),
                        page_width,
                        page_row_stride,
                        pool_stride,
                        pool_pages,
                        tile,
                        row_index=row,
                        local_output=True,
                        output_base=on,
                        logical_indices=oi,
                    )
                    cute.arch.sync_threads()
                    if tx < nb:
                        value = Float32(-float("inf"))
                        for offset in cutlass.range_constexpr(8):
                            index = tx * Int32(8) + Int32(offset)
                            if index < n:
                                value = fmax_f32(value, Float32(ov[on + index]))
                        block = tile // Int32(8) + tx
                        if (visible > Int32(0)) & (
                            block == (visible - Int32(1)) // Int32(8)
                        ):
                            value = Float32(float("inf"))
                        bv[bn + tx] = value
                        bi[bn + tx] = block
                    cute.arch.sync_threads()
                    on += n
                    bn += nb
                    tile += n
        else:
            for part in cutlass.range(self.ctas):
                base = (Int64(row) * Int64(self.ctas) + Int64(part)) * Int64(2560)
                counts = (Int64(row) * Int64(self.ctas) + Int64(part)) * Int64(2)
                no = Int32(partial_counts[counts])
                if on + no > Int32(2048):
                    on = _trim(ov, oi, on, 512, 2048, tx, hist, selected, scalars)
                if tx < no:
                    ov[on + tx] = Float32(partial_values[base + Int64(tx)])
                    oi[on + tx] = Int32(partial_indices[base + Int64(tx)])
                on += no
                block_count = Int32(partial_counts[counts + Int64(1)])
                offset = Int32(0)
                while offset < block_count:
                    n = cutlass.min(Int32(512), block_count - offset)
                    if bn + n > Int32(4096):
                        bn = _trim(
                            bv,
                            bi,
                            bn,
                            2048,
                            4096,
                            tx,
                            hist,
                            selected,
                            scalars,
                            priority_id=newest,
                        )
                    if tx < n:
                        source = base + Int64(512) + Int64(offset) + Int64(tx)
                        bv[bn + tx] = Float32(partial_values[source])
                        bi[bn + tx] = Int32(partial_indices[source])
                    bn += n
                    offset += n
                    cute.arch.sync_threads()
                cute.arch.sync_threads()
        on = _trim(ov, oi, on, 512, 2048, tx, hist, selected, scalars)
        bn = _trim(
            bv, bi, bn, 2048, 4096, tx, hist, selected, scalars, priority_id=newest
        )
        if cutlass.const_expr(not merge and self.ctas > 1):
            base = (Int64(row) * Int64(self.ctas) + Int64(partition)) * Int64(2560)
            if tx < on:
                partial_values[base + Int64(tx)] = Float32(ov[tx])
                partial_indices[base + Int64(tx)] = Int32(oi[tx])
            for slot in cutlass.range_constexpr(2):
                i = tx + Int32(slot * 1024)
                if i < bn:
                    partial_values[base + Int64(512) + Int64(i)] = Float32(bv[i])
                    partial_indices[base + Int64(512) + Int64(i)] = Int32(bi[i])
            if tx == Int32(0):
                count_base = (Int64(row) * Int64(self.ctas) + Int64(partition)) * Int64(
                    2
                )
                partial_counts[count_base] = on
                partial_counts[count_base + Int64(1)] = bn
        else:
            for slot in cutlass.range_constexpr(2):
                i = tx + Int32(slot * 1024)
                valid = i < bn
                value, index = Float32(-float("inf")), Int32(-1)
                if valid:
                    value, index = Float32(bv[i]), Int32(bi[i])
                base = Int64(row) * Int64(2048) + Int64(i)
                block_values[base] = value
                block_indices[base] = index
            _mxfp4_order_small_output(out_indices, out_values, row, oi, ov, tx, on)


def multiquery_hierarchical_scratch_shapes(
    rows: int, ctas: int, max_blocks: int, *, p1_splits: int = 1
) -> dict:
    """Return dtype/shape pairs for bounded multi-query hierarchical scratch."""
    if rows < 1 or ctas < 1 or max_blocks < 1:
        raise ValueError(
            "multiquery hierarchical rows, CTAs, and blocks must be positive"
        )
    extra_p1 = int(p1_splits) if (int(p1_splits) > 1 and int(ctas) >= 16) else 0
    partial_stride = int(ctas) + extra_p1
    count_stride = int(ctas) + (extra_p1 + 1 if extra_p1 > 0 else 0)
    partial_shape = (rows, partial_stride, 512) if ctas > 1 else (1,)
    count_shape = (rows, count_stride) if ctas > 1 else (1,)
    aligned_blocks = ((max_blocks + 7) // 8) * 8
    return {
        "selected_values": (torch.float32, (rows, 512)),
        "partial_indices": (torch.int32, partial_shape),
        "partial_values": (torch.int16, partial_shape),
        "partial_counts": (torch.int32, count_shape),
        "block_values_u16": (torch.int16, (rows, aligned_blocks)),
        "state": (torch.int32, (2,)),
    }


@cute.jit
def _bitonic_sort_2048_and_expand(
    out_blocks,
    sel_count: Int32,
    visible: Int32,
    row: Int32,
    candidate_output,
    candidate_output_lengths,
    hist,
    tx: Int32,
    direct_valid: cutlass.Constexpr[bool] = False,
):
    """Sort up to 2048 selected block IDs ascending and expand 8x coalesced."""
    p0 = Int32(2147483647)
    p1 = Int32(2147483647)
    i0 = tx * Int32(2)
    i1 = i0 + Int32(1)
    if cutlass.const_expr(direct_valid):
        p0 = Int32(out_blocks[i0])
        p1 = Int32(out_blocks[i1])
    else:
        if i0 < sel_count:
            p0 = Int32(out_blocks[i0])
        if i1 < sel_count:
            p1 = Int32(out_blocks[i1])
    cute.arch.sync_threads()

    for level in cutlass.range_constexpr(1, 12):
        for stage in cutlass.range_constexpr(level):
            stride = 1 << (level - 1 - stage)
            o0 = Int32(2147483647)
            o1 = Int32(2147483647)
            if cutlass.const_expr(stride == 1):
                o0 = p1
                o1 = p0
            elif cutlass.const_expr(stride < 64):
                o0 = cute.arch.shuffle_sync_bfly(p0, offset=stride // 2)
                o1 = cute.arch.shuffle_sync_bfly(p1, offset=stride // 2)
            else:
                out_blocks[i0] = p0
                out_blocks[i1] = p1
                cute.arch.sync_threads()
                partner = tx ^ Int32(stride // 2)
                o0 = Int32(out_blocks[partner * Int32(2)])
                o1 = Int32(out_blocks[partner * Int32(2) + Int32(1)])
                cute.arch.sync_threads()
            asc0 = (i0 & Int32(1 << level)) == Int32(0)
            low0 = (i0 & Int32(stride)) == Int32(0)
            tmin0 = asc0 == low0
            if ((p0 > o0) & tmin0) | ((p0 < o0) & (not tmin0)):
                p0 = o0
            asc1 = (i1 & Int32(1 << level)) == Int32(0)
            low1 = (i1 & Int32(stride)) == Int32(0)
            tmin1 = asc1 == low1
            if ((p1 > o1) & tmin1) | ((p1 < o1) & (not tmin1)):
                p1 = o1

    # Stage sorted 2048 block IDs back to SMEM for 100% coalesced 16384-int32 writes.
    out_blocks[i0] = p0
    out_blocks[i1] = p1
    local_count = Int32(0)
    vis64 = Int64(visible)
    if p0 != Int32(2147483647):
        rem0 = vis64 - Int64(p0) * Int64(8)
        if rem0 > Int64(0):
            local_count += Int32(cutlass.min(Int64(8), rem0))
    if p1 != Int32(2147483647):
        rem1 = vis64 - Int64(p1) * Int64(8)
        if rem1 > Int64(0):
            local_count += Int32(cutlass.min(Int64(8), rem1))
    for delta in cutlass.range_constexpr(5):
        local_count += cute.arch.shuffle_sync_bfly(local_count, offset=1 << delta)
    warp = tx // Int32(32)
    lane = tx % Int32(32)
    if lane == Int32(0):
        hist[warp] = local_count
    cute.arch.sync_threads()

    if warp == Int32(0):
        total = Int32(hist[lane])
        for delta in cutlass.range_constexpr(5):
            total += cute.arch.shuffle_sync_bfly(total, offset=1 << delta)
        if lane == Int32(0):
            candidate_output_lengths[row] = total

    # Coalesced expansion: consecutive threads write consecutive int32 addresses.
    row_base = Int64(row) * Int64(16384)
    for k in cutlass.range_constexpr(16):
        s = tx + Int32(k * 1024)
        blk = Int32(out_blocks[s >> Int32(3)])
        val = Int32(-1)
        if blk != Int32(2147483647):
            tok = Int64(blk) * Int64(8) + Int64(s & Int32(7))
            if tok < vis64:
                val = Int32(tok)
        candidate_output[row_base + Int64(s)] = val


@cute.jit
def _radix_select_u16_sorted_slots(
    vals_u16,
    base_offset: Int64,
    n_total: Int32,
    topk: cutlass.Constexpr[int],
    tx: Int32,
    hist,
    out_slots,
    scalars,
    threads: cutlass.Constexpr[int] = 1024,
    priority_index: Int32 | None = None,
):
    """Select exact top-k valid (> -inf) slots sorted ascending via 1-pass warp-ballot emit.

    Uses 4-bank replicated 256-bin histograms for high/low bytes to find the exact
    16-bit cutoff and tie quota, then sweeps ``0..n_total-1`` once in ascending
    order with warp-ballot prefix sums so emitted indices are sorted ascending by
    construction (eliminating the 66-stage / 30-barrier bitonic sort).
    """
    hist_addr = shared_ptr_to_u32(hist.iterator)
    scalars_addr = shared_ptr_to_u32(scalars.iterator)
    warp = tx >> Int32(5)
    lane = tx & Int32(31)
    num_warps = threads // 32
    bank = warp & Int32(3)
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
                if i == priority_index:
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

    _warp_suffix_pivot_256(
        hist_addr,
        tx,
        Int32(topk),
        scalars_addr,
        record_total=True,
        hist_u16=False,
    )
    cute.arch.sync_threads()

    valid_total = _smem_ld_i32(scalars_addr, Int32(3))
    out_count = Int32(topk)
    cutoff_key = Uint32(0x007F)
    if valid_total <= Int32(topk):
        buf = Int32(0)
        base = Int32(0)
        while base < n_total:
            i = base + tx
            sel = False
            if i < n_total:
                key = _bf16_bits_to_ordered(Uint32(vals_u16[base_offset + Int64(i)]))
                if cutlass.const_expr(priority_index is not None):
                    if i == priority_index:
                        key = Uint32(0xFFFF)
                sel = key > Uint32(0x007F)
            m = cute.arch.vote_ballot_sync(sel)
            w_cnt = Int32(cute.arch.popc(m))
            h_base = buf * Int32(num_warps)
            if lane == Int32(0):
                hist[h_base + warp] = w_cnt
            cute.arch.sync_threads()
            if tx == Int32(0):
                acc = _smem_ld_i32(scalars_addr, Int32(0))
                for w in cutlass.range_constexpr(num_warps):
                    wc = Int32(hist[h_base + Int32(w)])
                    hist[h_base + Int32(w)] = acc
                    acc += wc
                _smem_st_i32(scalars_addr, Int32(0), acc)
            cute.arch.sync_threads()
            w_base = Int32(hist[h_base + warp])
            if sel:
                pos = w_base + Int32(cute.arch.popc(m & lt_mask))
                if pos < Int32(topk):
                    out_slots[pos] = i
            buf = Int32(1) - buf
            base += Int32(threads)
        cute.arch.sync_threads()
        out_count = valid_total
    else:
        pivot_hi = _smem_ld_i32(scalars_addr, Int32(1))
        rem_hi = _smem_ld_i32(scalars_addr, Int32(2))
        for z in cutlass.range_constexpr(1024 // threads):
            hist[tx + Int32(z * threads)] = Int32(0)
        cute.arch.sync_threads()

        # Round 2: 4-bank histogram on low byte for hi == pivot_hi.
        base = Int32(0)
        while base < n_total:
            i = base + tx
            if i < n_total:
                key = _bf16_bits_to_ordered(Uint32(vals_u16[base_offset + Int64(i)]))
                if cutlass.const_expr(priority_index is not None):
                    if i == priority_index:
                        key = Uint32(0xFFFF)
                if (key > Uint32(0x007F)) & (Int32(key >> Uint32(8)) == pivot_hi):
                    _smem_red_i32(bank_addr, Int32(key & Uint32(0xFF)), Int32(1))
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

        _warp_suffix_pivot_256(
            hist_addr,
            tx,
            rem_hi,
            scalars_addr,
            record_total=False,
            hist_u16=False,
        )
        cute.arch.sync_threads()

        pivot_lo = _smem_ld_i32(scalars_addr, Int32(1))
        cutoff_key = (Uint32(pivot_hi) << Uint32(8)) | Uint32(pivot_lo)
        # Single ascending pass emits exact top-k (all > cutoff + first eq_quota ties)
        # strictly sorted by index via warp-ballot prefix sums.
        buf = Int32(0)
        base = Int32(0)
        while base < n_total:
            i = base + tx
            is_gt = False
            is_eq = False
            if i < n_total:
                key = _bf16_bits_to_ordered(Uint32(vals_u16[base_offset + Int64(i)]))
                if cutlass.const_expr(priority_index is not None):
                    if i == priority_index:
                        key = Uint32(0xFFFF)
                if key > cutoff_key:
                    is_gt = True
                elif key == cutoff_key:
                    is_eq = True
            m_gt = cute.arch.vote_ballot_sync(is_gt)
            m_eq = cute.arch.vote_ballot_sync(is_eq)
            w_gt = Int32(cute.arch.popc(m_gt))
            w_eq = Int32(cute.arch.popc(m_eq))
            h_base = buf * Int32(2 * num_warps)
            if lane == Int32(0):
                hist[h_base + warp] = w_gt
                hist[h_base + Int32(num_warps) + warp] = w_eq
            cute.arch.sync_threads()
            if tx == Int32(0):
                acc = _smem_ld_i32(scalars_addr, Int32(0))
                eq_rem = _smem_ld_i32(scalars_addr, Int32(2))
                for w in cutlass.range_constexpr(num_warps):
                    wg = Int32(hist[h_base + Int32(w)])
                    we = Int32(hist[h_base + Int32(num_warps) + Int32(w)])
                    we_take = cutlass.min(we, eq_rem)
                    hist[h_base + Int32(w)] = acc
                    hist[h_base + Int32(num_warps) + Int32(w)] = we_take
                    acc += wg + we_take
                    eq_rem -= we_take
                _smem_st_i32(scalars_addr, Int32(0), acc)
                _smem_st_i32(scalars_addr, Int32(2), eq_rem)
            cute.arch.sync_threads()
            w_base = Int32(hist[h_base + warp])
            w_eq_take = Int32(hist[h_base + Int32(num_warps) + warp])
            take_eq = is_eq & (Int32(cute.arch.popc(m_eq & lt_mask)) < w_eq_take)
            sel = is_gt | take_eq
            m_sel = cute.arch.vote_ballot_sync(sel)
            if sel:
                pos = w_base + Int32(cute.arch.popc(m_sel & lt_mask))
                if pos < Int32(topk):
                    out_slots[pos] = i
            if _smem_ld_i32(scalars_addr, Int32(0)) >= Int32(topk):
                base = n_total
            else:
                buf = Int32(1) - buf
                base += Int32(threads)
        cute.arch.sync_threads()
    return out_count, cutoff_key


@cute.jit
def _expand_sorted_2048(
    out_blocks,
    sel_count: Int32,
    visible: Int32,
    row: Int32,
    candidate_output,
    candidate_output_lengths,
    hist,
    tx: Int32,
):
    """Expand up to 2048 already-ascending block IDs 8x coalesced (1 barrier)."""
    i0 = tx * Int32(2)
    i1 = i0 + Int32(1)
    p0 = Int32(out_blocks[i0]) if i0 < sel_count else Int32(2147483647)
    p1 = Int32(out_blocks[i1]) if i1 < sel_count else Int32(2147483647)
    if i0 >= sel_count:
        out_blocks[i0] = Int32(2147483647)
    if i1 >= sel_count:
        out_blocks[i1] = Int32(2147483647)
    local_count = Int32(0)
    vis64 = Int64(visible)
    if p0 != Int32(2147483647):
        rem0 = vis64 - Int64(p0) * Int64(8)
        if rem0 > Int64(0):
            local_count += Int32(cutlass.min(Int64(8), rem0))
    if p1 != Int32(2147483647):
        rem1 = vis64 - Int64(p1) * Int64(8)
        if rem1 > Int64(0):
            local_count += Int32(cutlass.min(Int64(8), rem1))
    for delta in cutlass.range_constexpr(5):
        local_count += cute.arch.shuffle_sync_bfly(local_count, offset=1 << delta)
    warp = tx >> Int32(5)
    lane = tx & Int32(31)
    if lane == Int32(0):
        hist[warp] = local_count
    cute.arch.sync_threads()

    if warp == Int32(0):
        total = Int32(hist[lane])
        for delta in cutlass.range_constexpr(5):
            total += cute.arch.shuffle_sync_bfly(total, offset=1 << delta)
        if lane == Int32(0):
            candidate_output_lengths[row] = total

    row_base = Int64(row) * Int64(16384)
    for k in cutlass.range_constexpr(16):
        s = tx + Int32(k * 1024)
        blk = Int32(out_blocks[s >> Int32(3)])
        val = Int32(-1)
        if blk != Int32(2147483647):
            tok = Int64(blk) * Int64(8) + Int64(s & Int32(7))
            if tok < vis64:
                val = Int32(tok)
        candidate_output[row_base + Int64(s)] = val


def dsa_hier_merge_split2_enabled() -> bool:
    """SM120 default ON: split hierarchical merge_expand Phase 1/2 across grid.y=2."""
    return True


def dsa_hier_merge_ballot_emit_enabled() -> bool:
    """SM120 default ON: replace Phase-2 bitonic sort with 1-pass ascending warp-ballot emit."""
    return True


def dsa_hier_merge_p1_splits() -> int:
    """SM120 default: 4 parallel Phase-1 sub-merger CTAs per row."""
    return 4


def dsa_hier_merge_p1_splits_m8() -> int:
    """SM120 default: 16 parallel Phase-1 sub-merger CTAs per row for M <= 8."""
    return 16


def dsa_hier_port_w309_enabled() -> bool:
    """SM120 default ON: port W30.9 cut_f32/pf_vec_w/hoisted-K speedups to hierarchical decode."""
    return True


_MULTIQUERY_MAX_SMEM_BYTES = 101_376
_MULTIQUERY_VALID_Q_TILES = (2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)


def _multiquery_hierarchical_threads(q_tile: int, threads: int | None = None) -> int:
    if threads is None:
        return 512 if int(q_tile) >= 12 else 1024
    if int(threads) not in (512, 1024):
        raise ValueError(f"multiquery threads must be 512 or 1024, got {threads}")
    return int(threads)


def _multiquery_hierarchical_carry_cap(
    heads: int,
    q_tile: int,
    threads: int | None = None,
    *,
    hier_port_w309: bool = False,
) -> int:
    eff_threads = _multiquery_hierarchical_threads(q_tile, threads)
    if hier_port_w309 and int(q_tile) <= 6:
        # W30.10 S3.1: Decode q_tile <= 6 with 4-buffer blk_smem fits carry_cap=2048
        # for heads<=32 (94,560 B <= 101,376 B) and 1792 for heads>32 (98,784 B <=
        # 101,376 B), giving safe_2tile = 1024/768 > 512 for 2-tile BAR.SYNC skip.
        return 2048 if int(heads) <= 32 else 1792
    if eff_threads == 512:
        if int(heads) <= 32:
            if int(q_tile) == 12:
                return 928
            if int(q_tile) == 13:
                return 832
        return 768 if int(q_tile) >= 12 else 1024
    if int(q_tile) >= 11:
        # With double-buffered blk_smem (2,816 B), carry_cap=1064 fits in 101,040 B
        # <= 101,376 B and provides 40 headroom slots (vs 0 at 1024).
        return 1064 if int(heads) <= 32 else 1024
    if int(q_tile) == 10:
        return 1152
    if int(q_tile) == 8 and int(heads) > 32:
        return 1152
    return 1280


def _multiquery_hierarchical_smem_bytes(
    heads: int,
    q_tile: int,
    threads: int | None = None,
    *,
    weighted_split: bool = False,
    hier_port_w309: bool = False,
) -> int:
    def _align16(nbytes: int) -> int:
        return ((int(nbytes) + 15) // 16) * 16

    eff_threads = _multiquery_hierarchical_threads(q_tile, threads)
    tile_blocks = (eff_threads // 32) * 2
    num_ht = (int(heads) + 7) // 8
    weight_pairs_per_row = (int(heads) + 1) // 2
    use_w309 = bool(hier_port_w309 and int(q_tile) <= 6)
    carry_cap = _multiquery_hierarchical_carry_cap(
        heads, q_tile, eff_threads, hier_port_w309=use_w309
    )
    blk_bufs = 4 if use_w309 else 2
    scalars_words = (11 + 2 * int(q_tile)) if use_w309 else (7 + 2 * int(q_tile))
    return (
        _align16(int(q_tile) * num_ht * 128 * 4)
        + _align16(int(q_tile) * num_ht * 8 * 4)
        + _align16(int(q_tile) * weight_pairs_per_row * 4)
        + _align16(int(q_tile) * carry_cap * 2)
        + _align16(int(q_tile) * carry_cap * 4)
        + _align16(blk_bufs * int(q_tile) * tile_blocks * 2)
        + _align16(1025 * 2)
        + _align16(512 * 2)
        + _align16(scalars_words * 4)
        + _align16(int(q_tile) * 4)
        + _align16(int(q_tile) * 4)
        + _align16(int(q_tile) * 4)
        + (_WEIGHTED_REQ_SMEM_BYTES if weighted_split else 0)
    )


class MultiQueryHierarchicalMXFP4:
    """Request-grouped multi-query Layer-20 hierarchical MXFP4 indexer.

    Combines shared K-page loading across up to ``q_tile`` queries with
    on-the-fly in-register 8-key block-max computation, compact BF16 uint16
    block-max streaming, and fused merge + 2048-block sort + 8x expansion.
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
        split2: bool | None = None,
        ballot_emit: bool | None = None,
        prefilter: bool | None = None,
        weighted_split: bool = False,
        launch_ctas: int = 0,
        p1_splits: int = 1,
        long_ctx_uncap: bool | None = None,
        specialize_pool_vec_aligned: bool = False,
        hoist_qs_scales: bool | None = None,
        hier_port_w309: bool | None = None,
        cut_f32: bool | None = None,
    ):
        if heads < 1 or heads > 64 or 64 % heads:
            raise ValueError("MXFP4 heads must divide 64")
        if page_size < 8 or page_size % 8:
            raise ValueError("MXFP4 page_size must be a positive multiple of eight")
        if not 1 <= ctas < 2**31:
            raise ValueError("invalid multiquery hierarchical CTA count")
        if q_tile not in _MULTIQUERY_VALID_Q_TILES:
            raise ValueError(
                f"multiquery q_tile must be in {_MULTIQUERY_VALID_Q_TILES}"
            )
        if int(p1_splits) not in (1, 2, 4, 8, 16, 32):
            raise ValueError(
                f"multiquery hierarchical p1_splits must be in (1, 2, 4, 8, 16, 32), got {p1_splits}"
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
        eff_threads = _multiquery_hierarchical_threads(q_tile, threads)
        eff_hier_w309 = bool(
            5 <= int(q_tile) <= 6
            and (
                dsa_hier_port_w309_enabled()
                if hier_port_w309 is None
                else bool(hier_port_w309)
            )
        )
        smem_bytes = _multiquery_hierarchical_smem_bytes(
            heads,
            q_tile,
            eff_threads,
            weighted_split=use_weighted,
            hier_port_w309=eff_hier_w309,
        )
        if smem_bytes > _MULTIQUERY_MAX_SMEM_BYTES:
            raise ValueError(
                f"MultiQueryHierarchicalMXFP4 SMEM ({smem_bytes} B) exceeds "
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
        self.tile_blocks = self.tile_keys // 8
        self.min_keys_per_cta = eff_min_keys
        self.split2 = (
            dsa_hier_merge_split2_enabled() if split2 is None else bool(split2)
        )
        self.ballot_emit = (
            dsa_hier_merge_ballot_emit_enabled()
            if ballot_emit is None
            else bool(ballot_emit)
        )
        self.prefilter = (
            dsa_hier_prefilter_enabled() if prefilter is None else bool(prefilter)
        )
        self.long_ctx_uncap = (
            dsa_small_group_long_ctx_uncap_enabled()
            if long_ctx_uncap is None
            else bool(long_ctx_uncap)
        )
        self.specialize_pool_vec_aligned = bool(specialize_pool_vec_aligned)
        self.hoist_qs_scales = (
            dsa_mq_hoist_qs_enabled()
            if hoist_qs_scales is None
            else bool(hoist_qs_scales)
        )
        self.hier_port_w309 = eff_hier_w309
        self.cut_f32 = bool(
            (dsa_mq_cut_f32_enabled() and eff_hier_w309)
            if cut_f32 is None
            else (bool(cut_f32) and self.q_tile <= 6)
        )
        self.split2_active = bool(self.split2 and self.ctas > 1)
        self.weighted_split = use_weighted
        self.launch_ctas = eff_launch_ctas
        self.p1_splits_active = (
            int(p1_splits)
            if (self.split2_active and int(p1_splits) > 1 and self.ctas >= 16)
            else 1
        )
        self.partial_stride = self.ctas + (
            self.p1_splits_active if self.p1_splits_active > 1 else 0
        )
        self.count_stride = self.ctas + (
            self.p1_splits_active + 1 if self.p1_splits_active > 1 else 0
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
            return _load_k_token_v4(
                pool_base_ptr + p_base + Int64(tok) * Int64(64), lane, evict_k
            )
        else:
            a0 = Uint32(0)
            a2 = Uint32(0)
            a1 = Uint32(0)
            a3 = Uint32(0)
            if pool_vec_aligned:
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
        block_values_u16: cute.Pointer,
        state: cute.Pointer,
        rows: Int32,
        width: Int32,
        page_width: Int32,
        page_row_stride: Int64,
        pool_stride: Int64,
        pool_pages: Int64,
        block_row_stride: Int64,
        request_mode: Int32,
        num_requests: Int32,
        stream: cuda.CUstream,
    ):
        use_qstart_warp_host = (
            (request_mode == Int32(2))
            & (num_requests > Int32(1))
            & (rows > num_requests)
        )
        grid_x = (
            _qstart_max_groups(rows, num_requests, self.q_tile)
            if use_qstart_warp_host
            else (Int64(rows) + Int64(self.q_tile - 1)) // Int64(self.q_tile)
        ) * Int64(self.ctas)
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
                    if use_qstart_warp_host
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
            _flat(block_values_u16),
            _flat(state),
            rows,
            width,
            page_width,
            page_row_stride,
            pool_stride,
            pool_pages,
            block_row_stride,
            request_mode,
            num_requests,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def merge_expand(
        self,
        lengths: cute.Pointer,
        active: cute.Pointer,
        out_indices: cute.Pointer,
        out_values: cute.Pointer,
        partial_indices: cute.Pointer,
        partial_values: cute.Pointer,
        partial_counts: cute.Pointer,
        block_values_u16: cute.Pointer,
        candidate_output: cute.Pointer,
        candidate_output_lengths: cute.Pointer,
        rows: Int32,
        width: Int32,
        block_row_stride: Int64,
        stream: cuda.CUstream,
    ):
        self.merge_expand_kernel(
            _flat(lengths),
            _flat(active),
            _flat(out_indices),
            _flat(out_values),
            _flat(partial_indices),
            _flat(partial_values),
            _flat(partial_counts),
            _flat(block_values_u16),
            _flat(candidate_output),
            _flat(candidate_output_lengths),
            rows,
            width,
            block_row_stride,
        ).launch(
            grid=(
                Int64(rows),
                (self.p1_splits_active + 1) if self.split2_active else 1,
                1,
            ),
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
        block_values_u16,
        state,
        rows: Int32,
        width: Int32,
        page_width: Int32,
        page_row_stride: Int64,
        pool_stride: Int64,
        pool_pages: Int64,
        block_row_stride: Int64,
        request_mode: Int32,
        num_requests: Int32,
    ):
        tx_u, _, _ = cute.arch.thread_idx()
        bx_u, _, _ = cute.arch.block_idx()
        gx_u, _, _ = cute.arch.grid_dim()
        tx = Int32(tx_u)
        block = Int32(bx_u)
        warp = tx // Int32(32)
        lane = tx % Int32(32)
        # Reverse LPT group dispatch schedules longest causal-triangle groups first.
        num_groups = Int32(gx_u) // Int32(self.ctas)
        group = num_groups - Int32(1) - (block // Int32(self.ctas))
        partition = block % Int32(self.ctas)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if (block == Int32(0)) & (tx < Int32(2)):
            state[tx] = Int32(0)
        if cutlass.const_expr(self.p1_splits_active > 1):
            if block == Int32(0):
                z = tx
                while z < rows:
                    partial_counts[
                        Int64(z) * Int64(self.count_stride)
                        + Int64(self.ctas + self.p1_splits_active)
                    ] = Int32(0)
                    z += Int32(self.threads)

        smem = cutlass.utils.SmemAllocator()
        num_ht = (self.heads + 7) // 8
        weight_pairs_per_row = (self.heads + 1) // 2
        carry_cap = _multiquery_hierarchical_carry_cap(
            self.heads, self.q_tile, self.threads, hier_port_w309=self.hier_port_w309
        )
        trim_flag_off = Int32(4 + 2 * self.q_tile)
        high_flag_off = Int32(7 + 2 * self.q_tile)
        skip_sync_off = Int32(10 + 2 * self.q_tile)
        scalars_words = (
            (11 + 2 * self.q_tile) if self.hier_port_w309 else (7 + 2 * self.q_tile)
        )
        blk_bufs = 4 if self.hier_port_w309 else 2
        blk_buf_stride = self.q_tile * self.tile_blocks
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
        # Double-buffered (or 4-buffered for 2-tile BAR.SYNC skip) block-max staging
        # eliminates the trailing per-tile sync without WAR races.
        blk_smem = smem.allocate_tensor(
            Uint16,
            cute.make_layout((blk_bufs * blk_buf_stride,)),
            byte_alignment=16,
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
        q_extents = smem.allocate_tensor(
            Int32, cute.make_layout((self.q_tile,)), byte_alignment=16
        )
        q_newest = smem.allocate_tensor(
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
        blk_smem_addr = shared_ptr_to_u32(blk_smem.iterator)
        pf_vec_w = self.hier_port_w309 and self.heads == 32 and num_ht == 4

        active_val = cutlass.max(Int32(active[0]), Int32(0))
        q_base_ptr = get_ptr_as_int64(q, Int64(0))
        qs_base_ptr = get_ptr_as_int64(qs, Int64(0))
        pool_base_ptr = get_ptr_as_int64(pool, Int64(0))
        blk_out_base = get_ptr_as_int64(block_values_u16, Int64(0))
        q_aligned4 = (q_base_ptr & Int64(3)) == Int64(0)
        qs_aligned4 = (qs_base_ptr & Int64(3)) == Int64(0)
        pool_vec_aligned = ((pool_base_ptr & Int64(15)) == Int64(0)) & (
            (pool_stride & Int64(15)) == Int64(0)
        )
        blk_vec_aligned = ((blk_out_base & Int64(15)) == Int64(0)) & (
            (block_row_stride & Int64(7)) == Int64(0)
        )

        use_weighted = cutlass.Boolean(False)
        use_weighted_fallback = cutlass.Boolean(False)
        use_qstart_warp = cutlass.Boolean(False)
        assigned_ctas = Int32(0)
        group_start = Int32(0)
        group_end = Int32(0)
        group_prow = Int32(-2)
        qstart_warp_eligible = (
            (request_mode == Int32(2))
            & (num_requests > Int32(1))
            & (rows > num_requests)
        )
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
            if qstart_warp_eligible & (not host_use_req_aligned):
                use_qstart_warp = cutlass.Boolean(True)
                if warp == Int32(0):
                    _resolve_qstart_group_warp(
                        group,
                        rows,
                        request_meta,
                        num_requests,
                        self.q_tile,
                        lane,
                        scalars,
                    )
                cute.arch.sync_threads()
                group_start = Int32(scalars[0])
                group_end = Int32(scalars[1])
                group_prow = Int32(scalars[2])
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
            if qstart_warp_eligible:
                use_qstart_warp = cutlass.Boolean(True)
                if warp == Int32(0):
                    _resolve_qstart_group_warp(
                        group,
                        rows,
                        request_meta,
                        num_requests,
                        self.q_tile,
                        lane,
                        scalars,
                    )
                cute.arch.sync_threads()
                group_start = Int32(scalars[0])
                group_end = Int32(scalars[1])
                group_prow = Int32(scalars[2])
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
        qs_smem_lane_addr = qs_smem_addr + Uint32(lane_row * Int32(num_ht * 4))
        w_smem_lane_addr = w_smem_addr + Uint32(lane_w_off << Int32(4))
        tb_shift = 5 if self.tile_blocks == 32 else 6
        tb_mask = self.tile_blocks - 1
        vecs_per_row = self.tile_blocks // 8
        tv_shift = 2 if self.tile_blocks == 32 else 3
        tv_mask = vecs_per_row - 1

        eff_num_groups = (
            (rows + Int32(self.q_tile - 1)) // Int32(self.q_tile)
            if use_qstart_warp
            else num_groups
        )
        row_base = group_start
        while row_base < group_end:
            row_end = cutlass.min(row_base + Int32(self.q_tile), group_end)
            actual_q = row_end - row_base
            if tx < actual_q:
                r = row_base + tx
                vis = cutlass.min(cutlass.max(Int32(lengths[r]), Int32(0)), active_val)
                ext = cutlass.min(vis, width)
                newest = (vis - Int32(1)) // Int32(8) if vis > Int32(0) else Int32(-1)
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
                q_newest[tx] = newest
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
                if cutlass.const_expr(self.hier_port_w309):
                    _smem_st_i32(scalars_addr, high_flag_off + tx, Int32(0))
            cute.arch.sync_threads()

            max_extent = Int32(0)
            prow0_chk = (
                Int32(q_page_rows[Int32(0)]) if actual_q > Int32(0) else Int32(0)
            )
            uniform_prow = cutlass.Boolean(True)
            for ql in cutlass.range(actual_q, unroll=1):
                max_extent = cutlass.max(max_extent, Int32(q_extents[ql]))
                if cutlass.const_expr(self.hier_port_w309):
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
                            if eff_num_groups <= Int32(2):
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
                        if eff_num_groups <= Int32(2):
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
                # footprint exceeds ~96 MiB (e.g. C=16 128K = 142.6 MiB > 96 MiB).
                shared_page_table = (page_row_stride == Int64(0)) & (
                    request_mode == Int32(0)
                )
                k_pool_groups = (
                    Int64(1)
                    if shared_page_table
                    else Int64(
                        cutlass.max(num_requests, Int32(1))
                        if use_qstart_warp
                        else eff_num_groups
                    )
                )
                evict_k = (
                    (eff_num_groups <= Int32(2)) & (max_extent > Int32(16384))
                ) | (
                    k_pool_groups * Int64(max_extent) * Int64(68)
                    > Int64(96 * 1024 * 1024)
                )
                # Align K-split boundaries to 64 keys (8 blocks = 128-bit store)
                # whenever each partition covers >= 64 keys so all dynamic splits
                # stay on the vectorized st_global_v4_u32 block-max store path.
                begin = Int32(0)
                end = Int32(0)
                if max_extent >= eff_ctas * Int32(64):
                    total_tiles64 = (max_extent + Int32(63)) // Int32(64)
                    begin = Int32(
                        (Int64(total_tiles64) * Int64(partition) // Int64(eff_ctas))
                        * Int64(64)
                    )
                    end = Int32(
                        cutlass.min(
                            Int64(max_extent),
                            (
                                Int64(total_tiles64)
                                * Int64(partition + Int32(1))
                                // Int64(eff_ctas)
                            )
                            * Int64(64),
                        )
                    )
                else:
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

                trim_slot = Int32(0)
                blk_buf = Int32(0)
                blk_pair = Int32(0)
                pair_phase = Int32(0)
                prev_high = cutlass.Boolean(False)
                can_batch2_hier = (
                    self.hier_port_w309 and carry_cap >= 2 * self.tile_keys
                )
                safe_2tile = Int32(carry_cap - 2 * self.tile_keys)
                trim_thresh = Int32(carry_cap - self.tile_keys)
                fast_prow_valid = (request_mode == Int32(0)) | (
                    (prow0_chk >= Int32(0)) & (prow0_chk < num_requests)
                )
                can_hoist_k = (
                    shared_page_table | (uniform_prow & fast_prow_valid)
                    if cutlass.const_expr(self.hier_port_w309)
                    else shared_page_table
                )
                hoist_prow_base = (
                    Int64(0)
                    if shared_page_table
                    else Int64(prow0_chk) * page_row_stride
                )
                tile_blk_vec_aligned = blk_vec_aligned & (
                    (begin & Int32(63)) == Int32(0)
                )
                tile = begin
                while tile < end:
                    next_trim_slot = (
                        trim_slot + Int32(1) if trim_slot < Int32(2) else Int32(0)
                    )
                    if cutlass.const_expr(self.hier_port_w309):
                        if (tx == Int32(0)) & (pair_phase == Int32(0)):
                            _smem_st_i32(
                                scalars_addr, trim_flag_off + next_trim_slot, Int32(0)
                            )
                            _smem_st_i32(
                                scalars_addr, high_flag_off + next_trim_slot, Int32(0)
                            )
                        blk_buf_off = ((blk_pair << Int32(1)) + pair_phase) * Int32(
                            blk_buf_stride
                        )
                    else:
                        if tx == Int32(0):
                            _smem_st_i32(
                                scalars_addr, trim_flag_off + next_trim_slot, Int32(0)
                            )
                        blk_buf_off = blk_buf * Int32(blk_buf_stride)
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

                    if can_hoist_k:
                        if base_col < end:
                            if pcol0 < page_width:
                                p_off0 = (
                                    hoist_prow_base + Int64(pcol0)
                                    if cutlass.const_expr(self.hier_port_w309)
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
                                        p0_base
                                        + Int64(self.page_size * 64)
                                        + Int64(s_tok) * Int64(4),
                                    )
                            else:
                                p1 = p0
                                if cutlass.const_expr(self.page_size == 8):
                                    p1 = Int32(-1)
                                    if pcol1 < page_width:
                                        p_off1 = (
                                            hoist_prow_base + Int64(pcol1)
                                            if cutlass.const_expr(self.hier_port_w309)
                                            else Int64(pcol1)
                                        )
                                        raw_p1 = Int32(pages[p_off1])
                                        if (raw_p1 >= Int32(0)) & (
                                            Int64(raw_p1) < pool_pages
                                        ):
                                            p1 = raw_p1
                                elif pcol1 != pcol0:
                                    p1 = Int32(-1)
                                    if pcol1 < page_width:
                                        p_off1 = (
                                            hoist_prow_base + Int64(pcol1)
                                            if cutlass.const_expr(self.hier_port_w309)
                                            else Int64(pcol1)
                                        )
                                        raw_p1 = Int32(pages[p_off1])
                                        if (raw_p1 >= Int32(0)) & (
                                            Int64(raw_p1) < pool_pages
                                        ):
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

                    for ql in cutlass.range(actual_q, unroll=1):
                        ext_q = Int32(q_extents[ql])
                        if (base_col < ext_q) & (base_col < end):
                            if not can_hoist_k:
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
                            w_vals = None
                            if cutlass.const_expr(pf_vec_w):
                                w_row_addr = w_smem_lane_addr + Uint32(ql << Int32(6))
                                w_v0, w_v1, w_v2, w_v3 = ld_shared_v4_u32(w_row_addr)
                                w_vals = (w_v0, w_v1, w_v2, w_v3)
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
                                            if cutlass.const_expr(self.hier_port_w309):
                                                if wbase + wn > safe_2tile:
                                                    _smem_st_i32(
                                                        scalars_addr,
                                                        high_flag_off + trim_slot,
                                                        Int32(1),
                                                    )
                                        wbase = cute.arch.shuffle_sync(wbase, Int32(0))
                                        cbase = ql * Int32(carry_cap)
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
                                # Monotonicity of RN-BF16 guarantees RN(max_i x_i) == max_i RN(x_i)
                                # bit-for-bit (including signed zero and -inf) with 1 cvt/warp.
                                bm0 = tot0 if v0_ok else Float32(-float("inf"))
                                bm1 = tot1 if v1_ok else Float32(-float("inf"))
                                bm0 = fmax_f32(
                                    bm0, cute.arch.shuffle_sync_bfly(bm0, offset=4)
                                )
                                bm0 = fmax_f32(
                                    bm0, cute.arch.shuffle_sync_bfly(bm0, offset=8)
                                )
                                bm0 = fmax_f32(
                                    bm0, cute.arch.shuffle_sync_bfly(bm0, offset=16)
                                )
                                bm1 = fmax_f32(
                                    bm1, cute.arch.shuffle_sync_bfly(bm1, offset=4)
                                )
                                bm1 = fmax_f32(
                                    bm1, cute.arch.shuffle_sync_bfly(bm1, offset=8)
                                )
                                bm1 = fmax_f32(
                                    bm1, cute.arch.shuffle_sync_bfly(bm1, offset=16)
                                )
                                if lane == Int32(0):
                                    blk0 = base_col >> Int32(3)
                                    newest_q = Int32(q_newest[ql])
                                    if blk0 == newest_q:
                                        bm0 = Float32(float("inf"))
                                    if blk0 + Int32(1) == newest_q:
                                        bm1 = Float32(float("inf"))
                                    bu0, bu1 = _pack_bf16_pair(bm0, bm1)
                                    blk_smem[
                                        blk_buf_off
                                        + (ql << Int32(tb_shift))
                                        + (warp << Int32(1))
                                    ] = Uint16(bu0)
                                    if (base_col + Int32(8) < ext_q) & (
                                        base_col + Int32(8) < end
                                    ):
                                        blk_smem[
                                            blk_buf_off
                                            + (ql << Int32(tb_shift))
                                            + (warp << Int32(1))
                                            + Int32(1)
                                        ] = Uint16(bu1)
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
                                        if cutlass.const_expr(self.hier_port_w309):
                                            if wbase + wn > safe_2tile:
                                                _smem_st_i32(
                                                    scalars_addr,
                                                    high_flag_off + trim_slot,
                                                    Int32(1),
                                                )
                                    wbase = cute.arch.shuffle_sync(wbase, Int32(0))
                                    cbase = ql * Int32(carry_cap)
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

                                # On-the-fly in-register 8-key block-max staged for coalesced write.
                                bm0 = f0
                                bm1 = f1
                                bm0 = fmax_f32(
                                    bm0, cute.arch.shuffle_sync_bfly(bm0, offset=4)
                                )
                                bm0 = fmax_f32(
                                    bm0, cute.arch.shuffle_sync_bfly(bm0, offset=8)
                                )
                                bm0 = fmax_f32(
                                    bm0, cute.arch.shuffle_sync_bfly(bm0, offset=16)
                                )
                                bm1 = fmax_f32(
                                    bm1, cute.arch.shuffle_sync_bfly(bm1, offset=4)
                                )
                                bm1 = fmax_f32(
                                    bm1, cute.arch.shuffle_sync_bfly(bm1, offset=8)
                                )
                                bm1 = fmax_f32(
                                    bm1, cute.arch.shuffle_sync_bfly(bm1, offset=16)
                                )
                                if lane == Int32(0):
                                    blk0 = base_col >> Int32(3)
                                    newest_q = Int32(q_newest[ql])
                                    if blk0 == newest_q:
                                        bm0 = Float32(float("inf"))
                                    blk_smem[
                                        blk_buf_off
                                        + (ql << Int32(tb_shift))
                                        + (warp << Int32(1))
                                    ] = Uint16(f32_to_raw_bits(bm0) >> Uint32(16))
                                    if (base_col + Int32(8) < ext_q) & (
                                        base_col + Int32(8) < end
                                    ):
                                        if blk0 + Int32(1) == newest_q:
                                            bm1 = Float32(float("inf"))
                                        blk_smem[
                                            blk_buf_off
                                            + (ql << Int32(tb_shift))
                                            + (warp << Int32(1))
                                            + Int32(1)
                                        ] = Uint16(f32_to_raw_bits(bm1) >> Uint32(16))

                    if cutlass.const_expr(self.hier_port_w309):
                        if cutlass.const_expr(can_batch2_hier):
                            skip_sync = (
                                (not prev_high)
                                & (pair_phase == Int32(0))
                                & (tile + Int32(2 * self.tile_keys) <= end)
                            )
                        else:
                            skip_sync = cutlass.Boolean(False)
                        if skip_sync:
                            pair_phase = Int32(1)
                        else:
                            cute.arch.sync_threads()
                            n_flush = Int32(2) if pair_phase != Int32(0) else Int32(1)
                            for f_i in cutlass.range(n_flush, unroll=1):
                                f_buf_off = ((blk_pair << Int32(1)) + f_i) * Int32(
                                    blk_buf_stride
                                )
                                f_tile = tile - (n_flush - Int32(1) - f_i) * Int32(
                                    self.tile_keys
                                )
                                if tile_blk_vec_aligned:
                                    if tx < actual_q * Int32(vecs_per_row):
                                        ql_b = tx >> Int32(tv_shift)
                                        v_off = tx & Int32(tv_mask)
                                        b_off = v_off << Int32(3)
                                        blk_id = (f_tile >> Int32(3)) + b_off
                                        ext_b = Int32(q_extents[ql_b])
                                        limit_b = cutlass.min(ext_b, end)
                                        r_b = row_base + ql_b
                                        if ((blk_id + Int32(7)) << Int32(3)) < limit_b:
                                            w0, w1, w2, w3 = ld_shared_v4_u32(
                                                blk_smem_addr
                                                + Uint32(
                                                    (
                                                        f_buf_off
                                                        + (ql_b << Int32(tb_shift))
                                                        + b_off
                                                    )
                                                    << Int32(1)
                                                )
                                            )
                                            st_global_v4_u32(
                                                blk_out_base
                                                + (
                                                    Int64(r_b) * block_row_stride
                                                    + Int64(blk_id)
                                                )
                                                * Int64(2),
                                                w0,
                                                w1,
                                                w2,
                                                w3,
                                            )
                                        elif (blk_id << Int32(3)) < limit_b:
                                            for k_b in cutlass.range_constexpr(8):
                                                blk_k = blk_id + Int32(k_b)
                                                if (blk_k << Int32(3)) < limit_b:
                                                    block_values_u16[
                                                        Int64(r_b) * block_row_stride
                                                        + Int64(blk_k)
                                                    ] = Uint16(
                                                        blk_smem[
                                                            f_buf_off
                                                            + (ql_b << Int32(tb_shift))
                                                            + b_off
                                                            + Int32(k_b)
                                                        ]
                                                    )
                                else:
                                    if tx < actual_q * Int32(self.tile_blocks):
                                        ql_b = tx >> Int32(tb_shift)
                                        b_off = tx & Int32(tb_mask)
                                        blk_id = (f_tile >> Int32(3)) + b_off
                                        ext_b = Int32(q_extents[ql_b])
                                        if ((blk_id << Int32(3)) < ext_b) & (
                                            (blk_id << Int32(3)) < end
                                        ):
                                            r_b = row_base + ql_b
                                            block_values_u16[
                                                Int64(r_b) * block_row_stride
                                                + Int64(blk_id)
                                            ] = Uint16(blk_smem[f_buf_off + tx])
                            tf = _smem_ld_i32(scalars_addr, trim_flag_off + trim_slot)
                            hf = _smem_ld_i32(scalars_addr, high_flag_off + trim_slot)
                            if tf != Int32(0):
                                for ql in cutlass.range(actual_q, unroll=1):
                                    cnt = _smem_ld_i32(scalars_addr, Int32(4) + ql)
                                    if cnt > trim_thresh:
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
                                                scalars_addr, Int32(4) + ql, new_cnt
                                            )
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
                                if tx == Int32(0):
                                    any_hi = Int32(0)
                                    for ql_h in cutlass.range(actual_q, unroll=1):
                                        if (
                                            _smem_ld_i32(scalars_addr, Int32(4) + ql_h)
                                            > safe_2tile
                                        ):
                                            any_hi = Int32(1)
                                    _smem_st_i32(scalars_addr, skip_sync_off, any_hi)
                                cute.arch.sync_threads()
                                prev_high = _smem_ld_i32(
                                    scalars_addr, skip_sync_off
                                ) != Int32(0)
                            else:
                                prev_high = prev_high | (hf != Int32(0))
                            trim_slot = next_trim_slot
                            blk_pair = Int32(1) - blk_pair
                            pair_phase = Int32(0)
                        tile += Int32(self.tile_keys)
                    else:
                        cute.arch.sync_threads()
                        # IX2: Vectorized 128-bit (8 x Uint16) block-max flush from
                        # double-buffered blk_smem with safe scalar tail/unaligned fallback.
                        if tile_blk_vec_aligned:
                            if tx < actual_q * Int32(vecs_per_row):
                                ql_b = tx >> Int32(tv_shift)
                                v_off = tx & Int32(tv_mask)
                                b_off = v_off << Int32(3)
                                blk_id = (tile >> Int32(3)) + b_off
                                ext_b = Int32(q_extents[ql_b])
                                limit_b = cutlass.min(ext_b, end)
                                r_b = row_base + ql_b
                                if ((blk_id + Int32(7)) << Int32(3)) < limit_b:
                                    w0, w1, w2, w3 = ld_shared_v4_u32(
                                        blk_smem_addr
                                        + Uint32(
                                            (
                                                blk_buf_off
                                                + (ql_b << Int32(tb_shift))
                                                + b_off
                                            )
                                            << Int32(1)
                                        )
                                    )
                                    st_global_v4_u32(
                                        blk_out_base
                                        + (
                                            Int64(r_b) * block_row_stride
                                            + Int64(blk_id)
                                        )
                                        * Int64(2),
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                    )
                                elif (blk_id << Int32(3)) < limit_b:
                                    for k_b in cutlass.range_constexpr(8):
                                        blk_k = blk_id + Int32(k_b)
                                        if (blk_k << Int32(3)) < limit_b:
                                            block_values_u16[
                                                Int64(r_b) * block_row_stride
                                                + Int64(blk_k)
                                            ] = Uint16(
                                                blk_smem[
                                                    blk_buf_off
                                                    + (ql_b << Int32(tb_shift))
                                                    + b_off
                                                    + Int32(k_b)
                                                ]
                                            )
                        else:
                            if tx < actual_q * Int32(self.tile_blocks):
                                ql_b = tx >> Int32(tb_shift)
                                b_off = tx & Int32(tb_mask)
                                blk_id = (tile >> Int32(3)) + b_off
                                ext_b = Int32(q_extents[ql_b])
                                if ((blk_id << Int32(3)) < ext_b) & (
                                    (blk_id << Int32(3)) < end
                                ):
                                    r_b = row_base + ql_b
                                    block_values_u16[
                                        Int64(r_b) * block_row_stride + Int64(blk_id)
                                    ] = Uint16(blk_smem[blk_buf_off + tx])
                        # IX2: 3-slot trim_flag fast path skips per-query count scan and
                        # trailing CTA barrier on non-trimming tiles (double-buffered
                        # blk_smem prevents WAR races with the next tile).
                        if _smem_ld_i32(
                            scalars_addr, trim_flag_off + trim_slot
                        ) != Int32(0):
                            for ql in cutlass.range(actual_q, unroll=1):
                                cnt = _smem_ld_i32(scalars_addr, Int32(4) + ql)
                                if cnt > Int32(carry_cap - self.tile_keys):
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
                                            scalars_addr, Int32(4) + ql, new_cnt
                                        )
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
                        blk_buf = Int32(1) - blk_buf
                        tile += Int32(self.tile_keys)

                for ql in cutlass.range(actual_q, unroll=1):
                    r = row_base + ql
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
                            threads=self.threads,
                            hist_u16=True,
                            slots_u16=True,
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
                            packed_cnt = (
                                (cnt & Int32(0xFFFF)) | (eff_ctas << Int32(16))
                                if partition == Int32(0)
                                else cnt
                            )
                            partial_counts[
                                Int64(r) * Int64(self.count_stride) + Int64(partition)
                            ] = packed_cnt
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
        scalars_addr: Int32,
        row: Int32,
        p_start: Int32,
        p_end: Int32,
        tx: Int32,
        lane: Int32,
        lt_mask: Uint32,
        *,
        mask_part0: cutlass.Constexpr[bool],
        use_cg: cutlass.Constexpr[bool] = False,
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
        num_parts = p_end - p_start
        if num_parts > Int32(0):
            num_pairs = (num_parts + Int32(1)) // Int32(2)
            pair = Int32(0)
            while pair < num_pairs:
                part0 = p_start + pair * Int32(2)
                part1 = part0 + Int32(1)
                c0_idx = Int64(row) * Int64(self.count_stride) + Int64(part0)
                if cutlass.const_expr(use_cg):
                    cnt0 = _ld_global_cg_i32(get_ptr_as_int64(partial_counts, c0_idx))
                else:
                    cnt0 = Int32(partial_counts[c0_idx])
                if cutlass.const_expr(mask_part0):
                    if part0 == Int32(0):
                        cnt0 = cnt0 & Int32(0xFFFF)
                cnt1 = Int32(0)
                if part1 < p_end:
                    c1_idx = Int64(row) * Int64(self.count_stride) + Int64(part1)
                    if cutlass.const_expr(use_cg):
                        cnt1 = _ld_global_cg_i32(
                            get_ptr_as_int64(partial_counts, c1_idx)
                        )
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
                                        wbase = _smem_xadd_i32(
                                            scalars_addr, Int32(4), wn2
                                        )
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
            )
        return on

    @cute.jit
    def _merge_expand_phase1(
        self,
        out_indices,
        out_values,
        partial_indices,
        partial_values,
        partial_counts,
        carry_val,
        carry_idx,
        hist,
        out_slots,
        scalars,
        scalars_addr: Int32,
        row: Int32,
        extent: Int32,
        tx: Int32,
        lane: Int32,
        lt_mask: Uint32,
    ):
        p_end = Int32(0)
        if extent > Int32(0):
            raw0 = Int32(partial_counts[Int64(row) * Int64(self.count_stride)])
            eff_raw = Int32(Uint32(raw0) >> Uint32(16))
            p_end = (
                eff_raw
                if (eff_raw > Int32(0)) & (eff_raw <= Int32(self.ctas))
                else Int32(self.ctas)
            )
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
            p_end,
            tx,
            lane,
            lt_mask,
            mask_part0=True,
        )
        _bitonic_sort_512_u16_to_out(
            out_indices, out_values, row, carry_idx, carry_val, Int32(0), on, tx
        )

    @cute.jit
    def _merge_expand_phase1_parallel(
        self,
        out_indices,
        out_values,
        partial_indices,
        partial_values,
        partial_counts,
        carry_val,
        carry_idx,
        hist,
        out_slots,
        scalars,
        scalars_addr: Int32,
        row: Int32,
        extent: Int32,
        by: Int32,
        tx: Int32,
        lane: Int32,
        lt_mask: Uint32,
    ):
        p_start = Int32(0)
        p_end = Int32(0)
        if extent > Int32(0):
            raw0 = Int32(partial_counts[Int64(row) * Int64(self.count_stride)])
            eff_raw = Int32(Uint32(raw0) >> Uint32(16))
            eff_ctas = (
                eff_raw
                if (eff_raw > Int32(0)) & (eff_raw <= Int32(self.ctas))
                else Int32(self.ctas)
            )
            p_start = (eff_ctas * by) // Int32(self.p1_splits_active)
            p_end = (eff_ctas * (by + Int32(1))) // Int32(self.p1_splits_active)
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
            mask_part0=True,
        )
        dst_slot = Int32(self.ctas) + by
        pbase = (Int64(row) * Int64(self.partial_stride) + Int64(dst_slot)) * Int64(512)
        if tx < sub_n:
            partial_values[pbase + Int64(tx)] = Uint16(carry_val[tx])
            partial_indices[pbase + Int64(tx)] = Int32(carry_idx[tx])
        if tx == Int32(0):
            partial_counts[Int64(row) * Int64(self.count_stride) + Int64(dst_slot)] = (
                sub_n
            )
        threadfence()
        cute.arch.sync_threads()
        counter_idx = Int64(row) * Int64(self.count_stride) + Int64(
            self.ctas + self.p1_splits_active
        )
        if tx == Int32(0):
            counter_addr = get_ptr_as_int64(partial_counts, counter_idx)
            arrived = atomic_add_global_i32(counter_addr, Int32(1)) + Int32(1)
            _smem_st_i32(scalars_addr, Int32(0), arrived)
        cute.arch.sync_threads()
        if _smem_ld_i32(scalars_addr, Int32(0)) == Int32(self.p1_splits_active):
            threadfence()
            if tx == Int32(0):
                partial_counts[counter_idx] = Int32(0)
            final_n = self._merge_partition_range(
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
                Int32(self.ctas),
                Int32(self.ctas + self.p1_splits_active),
                tx,
                lane,
                lt_mask,
                mask_part0=False,
                use_cg=True,
            )
            _bitonic_sort_512_u16_to_out(
                out_indices,
                out_values,
                row,
                carry_idx,
                carry_val,
                Int32(0),
                final_n,
                tx,
            )

    @cute.jit
    def _merge_expand_phase2(
        self,
        block_values_u16,
        candidate_output,
        candidate_output_lengths,
        bvals_smem,
        hist,
        out_slots,
        scalars,
        row: Int32,
        visible: Int32,
        extent: Int32,
        block_row_stride: Int64,
        tx: Int32,
        lane: Int32,
        lt_mask: Uint32,
    ):
        num_blocks = (extent + Int32(7)) // Int32(8)
        newest = (visible - Int32(1)) // Int32(8) if visible > Int32(0) else Int32(-1)
        if num_blocks <= Int32(0):
            row_base = Int64(row) * Int64(16384)
            for slot in cutlass.range_constexpr(16):
                candidate_output[row_base + Int64(tx + Int32(slot * 1024))] = Int32(-1)
            if tx == Int32(0):
                candidate_output_lengths[row] = Int32(0)
        elif num_blocks <= Int32(2048):
            # All valid blocks fit in top-2048 and are already in ascending order:
            # compact directly via warp ballot prefix sum (bypassing radix + bitonic sort).
            brow = Int64(row) * block_row_stride
            b0 = tx * Int32(2)
            b1 = b0 + Int32(1)
            ok0 = False
            ok1 = False
            if b0 < num_blocks:
                u0 = Uint32(block_values_u16[brow + Int64(b0)])
                ok0 = (u0 != Uint32(0xFF80)) | (b0 == newest)
            if b1 < num_blocks:
                u1 = Uint32(block_values_u16[brow + Int64(b1)])
                ok1 = (u1 != Uint32(0xFF80)) | (b1 == newest)
            m0 = cute.arch.vote_ballot_sync(ok0)
            m1 = cute.arch.vote_ballot_sync(ok1)
            warp = tx >> Int32(5)
            w_tot = Int32(cute.arch.popc(m0)) + Int32(cute.arch.popc(m1))
            vis64 = Int64(visible)
            local_tok = Int32(0)
            if ok0:
                rem0 = vis64 - Int64(b0) * Int64(8)
                if rem0 > Int64(0):
                    local_tok += Int32(cutlass.min(Int64(8), rem0))
            if ok1:
                rem1 = vis64 - Int64(b1) * Int64(8)
                if rem1 > Int64(0):
                    local_tok += Int32(cutlass.min(Int64(8), rem1))
            for delta in cutlass.range_constexpr(5):
                local_tok += cute.arch.shuffle_sync_bfly(local_tok, offset=1 << delta)
            if lane == Int32(0):
                hist[warp] = w_tot
                hist[Int32(32) + warp] = local_tok
            out_slots[b0] = Int32(2147483647)
            out_slots[b1] = Int32(2147483647)
            cute.arch.sync_threads()
            if tx == Int32(0):
                acc_b = Int32(0)
                acc_t = Int32(0)
                for w in cutlass.range_constexpr(32):
                    wb = Int32(hist[w])
                    hist[w] = acc_b
                    acc_b += wb
                    acc_t += Int32(hist[Int32(32) + w])
                candidate_output_lengths[row] = acc_t
            cute.arch.sync_threads()
            dst = (
                Int32(hist[warp])
                + Int32(cute.arch.popc(m0 & lt_mask))
                + Int32(cute.arch.popc(m1 & lt_mask))
            )
            if ok0:
                out_slots[dst] = b0
                dst += Int32(1)
            if ok1:
                out_slots[dst] = b1
            cute.arch.sync_threads()
            row_base = Int64(row) * Int64(16384)
            for k in cutlass.range_constexpr(16):
                s = tx + Int32(k * 1024)
                blk = Int32(out_slots[s >> Int32(3)])
                val = Int32(-1)
                if blk != Int32(2147483647):
                    tok = Int64(blk) * Int64(8) + Int64(s & Int32(7))
                    if tok < vis64:
                        val = Int32(tok)
                candidate_output[row_base + Int64(s)] = val
        elif num_blocks <= Int32(32768):
            # Stage compact uint16 block scores once into SMEM (<= 64 KiB, up to 256K ctx).
            brow = Int64(row) * block_row_stride
            bvals_addr = shared_ptr_to_u32(bvals_smem.iterator)
            row_ptr = get_ptr_as_int64(block_values_u16, brow)
            if (row_ptr & Int64(15)) == Int64(0):
                vec_blocks = num_blocks >> Int32(3)
                v = tx
                while v < vec_blocks:
                    w0, w1, w2, w3 = ld_global_nc_v4_u32(row_ptr + Int64(v) * Int64(16))
                    st_shared_v4_u32(bvals_addr + (v << Int32(4)), w0, w1, w2, w3)
                    v += Int32(1024)
                rem_start = vec_blocks << Int32(3)
                if rem_start + tx < num_blocks:
                    bvals_smem[rem_start + tx] = Uint16(
                        block_values_u16[brow + Int64(rem_start + tx)]
                    )
            else:
                b = tx
                while b < num_blocks:
                    bvals_smem[b] = Uint16(block_values_u16[brow + Int64(b)])
                    b += Int32(1024)
            cute.arch.sync_threads()
            if cutlass.const_expr(self.ballot_emit):
                sel_count, _ = _radix_select_u16_sorted_slots(
                    bvals_smem,
                    Int64(0),
                    num_blocks,
                    2048,
                    tx,
                    hist,
                    out_slots,
                    scalars,
                    threads=1024,
                    priority_index=newest,
                )
                _expand_sorted_2048(
                    out_slots,
                    sel_count,
                    visible,
                    row,
                    candidate_output,
                    candidate_output_lengths,
                    hist,
                    tx,
                )
            else:
                sel_count, _ = _radix_select_u16_to_slots(
                    bvals_smem,
                    Int64(0),
                    num_blocks,
                    2048,
                    tx,
                    hist,
                    out_slots,
                    scalars,
                    threads=1024,
                    priority_index=newest,
                )
                _bitonic_sort_2048_and_expand(
                    out_slots,
                    sel_count,
                    visible,
                    row,
                    candidate_output,
                    candidate_output_lengths,
                    hist,
                    tx,
                )
        else:
            if cutlass.const_expr(self.ballot_emit):
                sel_count, _ = _radix_select_u16_sorted_slots(
                    block_values_u16,
                    Int64(row) * block_row_stride,
                    num_blocks,
                    2048,
                    tx,
                    hist,
                    out_slots,
                    scalars,
                    threads=1024,
                    priority_index=newest,
                )
                _expand_sorted_2048(
                    out_slots,
                    sel_count,
                    visible,
                    row,
                    candidate_output,
                    candidate_output_lengths,
                    hist,
                    tx,
                )
            else:
                sel_count, _ = _radix_select_u16_to_slots(
                    block_values_u16,
                    Int64(row) * block_row_stride,
                    num_blocks,
                    2048,
                    tx,
                    hist,
                    out_slots,
                    scalars,
                    threads=1024,
                    priority_index=newest,
                )
                _bitonic_sort_2048_and_expand(
                    out_slots,
                    sel_count,
                    visible,
                    row,
                    candidate_output,
                    candidate_output_lengths,
                    hist,
                    tx,
                )

    @cute.kernel
    def merge_expand_kernel(
        self,
        lengths,
        active,
        out_indices,
        out_values,
        partial_indices,
        partial_values,
        partial_counts,
        block_values_u16,
        candidate_output,
        candidate_output_lengths,
        rows: Int32,
        width: Int32,
        block_row_stride: Int64,
    ):
        tx_u, _, _ = cute.arch.thread_idx()
        bx_u, by_u, _ = cute.arch.block_idx()
        tx = Int32(tx_u)
        row = Int32(bx_u)
        by = Int32(by_u)
        lane = tx % Int32(32)
        lt_mask = (Uint32(1) << Uint32(lane)) - Uint32(1)

        smem = cutlass.utils.SmemAllocator()
        # Phase 1 (carry_val/carry_idx, 12 KiB) and Phase 2 (bvals_smem, 64 KiB)
        # are barrier-separated (or run on disjoint CTAs when split2_active=True);
        # alias Phase 1 carries inside bvals_smem so total SMEM stays at 76 KiB
        # (<= 78 KiB) while staging up to 256K tokens.
        bvals_smem = smem.allocate_tensor(
            Uint16, cute.make_layout((32768,)), byte_alignment=16
        )
        carry_val = cute.make_tensor(bvals_smem.iterator, cute.make_layout((2048,)))
        carry_idx = cute.make_tensor(
            cute.recast_ptr(bvals_smem.iterator + Int32(2048), dtype=Int32),
            cute.make_layout((2048,)),
        )
        hist = smem.allocate_tensor(Int32, cute.make_layout((1025,)), byte_alignment=16)
        out_slots = smem.allocate_tensor(
            Int32, cute.make_layout((2048,)), byte_alignment=16
        )
        scalars = smem.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)
        scalars_addr = shared_ptr_to_u32(scalars.iterator)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        visible = cutlass.min(
            cutlass.max(Int32(lengths[row]), Int32(0)),
            cutlass.max(Int32(active[0]), Int32(0)),
        )
        extent = cutlass.min(visible, width)

        if cutlass.const_expr(self.split2_active):
            if cutlass.const_expr(self.p1_splits_active > 1):
                if by < Int32(self.p1_splits_active):
                    self._merge_expand_phase1_parallel(
                        out_indices,
                        out_values,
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
                        extent,
                        by,
                        tx,
                        lane,
                        lt_mask,
                    )
                else:
                    self._merge_expand_phase2(
                        block_values_u16,
                        candidate_output,
                        candidate_output_lengths,
                        bvals_smem,
                        hist,
                        out_slots,
                        scalars,
                        row,
                        visible,
                        extent,
                        block_row_stride,
                        tx,
                        lane,
                        lt_mask,
                    )
            elif by == Int32(0):
                self._merge_expand_phase1(
                    out_indices,
                    out_values,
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
                    extent,
                    tx,
                    lane,
                    lt_mask,
                )
            else:
                self._merge_expand_phase2(
                    block_values_u16,
                    candidate_output,
                    candidate_output_lengths,
                    bvals_smem,
                    hist,
                    out_slots,
                    scalars,
                    row,
                    visible,
                    extent,
                    block_row_stride,
                    tx,
                    lane,
                    lt_mask,
                )
        else:
            if cutlass.const_expr(self.ctas > 1):
                self._merge_expand_phase1(
                    out_indices,
                    out_values,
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
                    extent,
                    tx,
                    lane,
                    lt_mask,
                )
                cute.arch.sync_threads()
            self._merge_expand_phase2(
                block_values_u16,
                candidate_output,
                candidate_output_lengths,
                bvals_smem,
                hist,
                out_slots,
                scalars,
                row,
                visible,
                extent,
                block_row_stride,
                tx,
                lane,
                lt_mask,
            )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()
