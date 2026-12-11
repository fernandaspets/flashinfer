"""DSV4 MG prefill IO helper.

FlashInfer DSV4 prefill bulk-stages only the 448-byte NoPE FP8 payload into
shared memory. The 64-dim RoPE component is consumed from global/L2 by the math
warps, while the 8-byte UE8M0 footer is scalar-gathered into a contiguous smem
scale buffer.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32

from b12x._lib.intrinsics.memory import (
    cp_async_bulk_g2s_mbar,
    get_ptr_as_int64,
    ld_global_nc_v2_u32,
    shared_ptr_to_u32,
)
from b12x._lib.intrinsics.atomics import st_shared_u32
from .io import stage_dsv41_fp8_scales

_DSV4_IO_STRIDE = 576
_DSV4_NOPE_BYTES = 448
_DSV4_FOOTER_BYTES = 8
_IO_THREADS = 128

# GLM (ARBITRARY_FP32) KV gmem layout: per-token 656B contiguous record
# (512 e4m3 nope + 16 inline fp32 scales + 128 bf16 rope). NO grouped footer --
# the inline fp32 scales travel WITH the nope (bulk #1, 528B -> kv_fp8 row). The
# MG path reads rope from global/L2 (no smem staging), so only the 528B bulk is
# issued here.
_GLM_IO_STRIDE = 656
_GLM_NOPE_SCALE_BYTES = 528
_GLM_NEXT_IO_STRIDE = 528
# NVFP4 MLA latent record: 256B E2M1 NoPE + 32B E4M3 group-16 scales + 16B pad
# + 128B BF16 RoPE. The 288B NoPE+scales+pad region bulk-copies into the kv_fp8
# row; RoPE is read from global/L2 by the math exactly like GLM.
_NVFP4_IO_STRIDE = 432
_GLM_NEXT_NVFP4_IO_STRIDE = 304
_NVFP4_NOPE_SCALE_BYTES = 288
_NVFP4_FP8_ROPE_IO_STRIDE = 368


def _validate_prefill_io_geometry(bi: int, io_threads: int) -> tuple[int, int, int]:
    """Validate 32-aligned producer-warp geometry and return (active_lanes, active_warps, entries_per_warp)."""
    bi_i = int(bi)
    io_threads_i = int(io_threads)
    active_lanes = min(bi_i, io_threads_i)
    if (
        bi_i % 32 != 0
        or io_threads_i % 32 != 0
        or active_lanes == 0
        or bi_i % active_lanes != 0
    ):
        raise ValueError(
            f"prefill IO gather requires 32-aligned bi={bi_i} divisible by "
            f"min(bi, io_threads={io_threads_i})"
        )
    active_warps = active_lanes // 32
    entries_per_warp = bi_i // active_warps
    return active_lanes, active_warps, entries_per_warp


def prefill_full_mbar_arrive_count(
    bi: int, io_threads: int, *, dsv41_bf16: bool
) -> int:
    """Return the expected arrival count on a prefill full mbarrier."""
    active_lanes, active_warps, _ = _validate_prefill_io_geometry(bi, io_threads)
    return active_lanes if dsv41_bf16 else active_warps


@cute.jit
def io_issue_gather_dsv4_nope(
    kv_cache_u8: cute.Tensor,
    topk_indices: cute.Tensor,
    kv_fp8_dst_addr: Int32,
    kv_sc_dst_addr: Int32,
    full_mbar_ptr,
    g_start: Int32,
    g_end: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
    io_lane: Int32,
    *,
    bi: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,
    io_threads: cutlass.Constexpr = _IO_THREADS,
    dsv41_swa: cutlass.Constexpr = True,
):
    """Gather one BI=64 DSV4 prefill tile into MG smem.

    This is the DSV4-only equivalent of FlashInfer
    ``io_gather_scales`` + ``io_bulk_gather_tile`` with
    ``KV_SMEM_COPY_BYTES == D_NOPE``.
    """
    if cutlass.const_expr(kv_smem_stride == 544):
        io_issue_gather_glm_mg(
            kv_cache_u8,
            topk_indices,
            kv_fp8_dst_addr,
            full_mbar_ptr,
            g_start,
            g_end,
            page_block_size,
            stride_kv_block,
            io_lane,
            bi=bi,
            kv_smem_stride=kv_smem_stride,
            io_threads=io_threads,
            scale_format=2,
            has_rope=False,
            dsv41=True,
            dsv41_swa=dsv41_swa,
        )
        return
    _ios = Int64(_DSV4_IO_STRIDE)
    _nope = Int32(_DSV4_NOPE_BYTES)
    _foot = Int32(_DSV4_FOOTER_BYTES)
    active_lanes, active_warps, entries_per_warp = _validate_prefill_io_geometry(
        int(bi), int(io_threads)
    )

    eo = Int32(0)
    for _ in cutlass.range_constexpr((bi + io_threads - 1) // io_threads):
        entry = eo + io_lane
        if entry < Int32(bi):
            cand_pos = g_start + entry
            idx_raw = Int32(-1)
            if cand_pos < g_end:
                idx_raw = Int32(topk_indices[cand_pos])

            f0 = Uint32(0)
            f1 = Uint32(0)
            if idx_raw >= Int32(0):
                block_idx = idx_raw // page_block_size
                local_idx = idx_raw - block_idx * page_block_size
                scale_base_off = (
                    Int64(block_idx) * stride_kv_block
                    + Int64(page_block_size) * _ios
                    + Int64(local_idx) * Int64(_foot)
                )
                f0, f1 = ld_global_nc_v2_u32(
                    get_ptr_as_int64(kv_cache_u8, scale_base_off)
                )
            s_byte = entry * _foot
            st_shared_u32(kv_sc_dst_addr + s_byte, f0)
            st_shared_u32(kv_sc_dst_addr + s_byte + Int32(4), f1)
        eo += Int32(io_threads)

    cute.arch.fence_acq_rel_cta()

    # Each active producer warp (32 lanes) syncs its own SMEM footer stores,
    # registers its own transaction-byte share + arrival on full_mbar_ptr, and
    # syncs again before issuing cp.async.bulk so no lane outruns expect_tx.
    if io_lane < Int32(active_lanes):
        cute.arch.sync_warp()
        if (io_lane & Int32(31)) == Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(
                full_mbar_ptr, Int32(entries_per_warp * _DSV4_NOPE_BYTES)
            )
        cute.arch.sync_warp()

    full_mbar_u32 = shared_ptr_to_u32(full_mbar_ptr)
    eo = Int32(0)
    for _ in cutlass.range_constexpr((bi + io_threads - 1) // io_threads):
        entry = eo + io_lane
        if entry < Int32(bi):
            cand_pos = g_start + entry
            idx_raw = Int32(-1)
            if cand_pos < g_end:
                idx_raw = Int32(topk_indices[cand_pos])
            idx = idx_raw
            if idx < Int32(0):
                idx = Int32(0)
            block_idx = idx // page_block_size
            local_idx = idx - block_idx * page_block_size
            data_base_off = Int64(block_idx) * stride_kv_block + Int64(local_idx) * _ios
            cp_async_bulk_g2s_mbar(
                kv_fp8_dst_addr + entry * Int32(kv_smem_stride),
                get_ptr_as_int64(kv_cache_u8, data_base_off),
                _nope,
                full_mbar_u32,
            )
        eo += Int32(io_threads)


@cute.jit
def io_issue_gather_glm_mg(
    kv_cache_u8: cute.Tensor,
    topk_indices: cute.Tensor,
    kv_fp8_dst_addr: Int32,
    full_mbar_ptr,
    g_start: Int32,
    g_end: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
    io_lane: Int32,
    *,
    bi: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,  # 528 GLM / 288 NVFP4 (smem nope row stride)
    io_threads: cutlass.Constexpr = _IO_THREADS,
    scale_format: cutlass.Constexpr = 1,
    fp8_rope: cutlass.Constexpr = False,
    has_rope: cutlass.Constexpr = True,
    per_token_latent_scale: cutlass.Constexpr = False,
    kv_sc_dst_addr: Int32 = Int32(0),
    dsv41: cutlass.Constexpr = False,
    dsv41_swa: cutlass.Constexpr = True,
    dsv41_fp8: cutlass.Constexpr = False,
    ratio_dst_addr: Int32 = Int32(0),
    ratio_stride: cutlass.Constexpr = 0,
):
    """Gather one BI=64 GLM prefill tile into MG smem.

    GLM analogue of ``io_issue_gather_dsv4_nope``: the per-token 656B record's
    NoPE+inline-fp32-scales (528B) bulk-copies into the kv_fp8 row (the inline
    fp32 scales travel WITH the nope and are read post-MMA by the math). There is
    NO grouped UE8M0 footer (so NO scalar scale gather) and -- like the DSV4 MG
    path -- RoPE is read from global/L2 by the math (NOT staged to smem), so the
    528-stride GLM KV fits the carveout for mg_n_hg==2. Single full mbarrier (the
    MG convention): the leader arrives + expect_tx over the BI 528B bulks.

    ``scale_format`` (const_expr): ARBITRARY_FP32 (1, GLM 656B/528B) or
    NVFP4_E4M3 (2, NVFP4 432B/288B) record geometry."""
    active_lanes, active_warps, entries_per_warp = _validate_prefill_io_geometry(
        int(bi), int(io_threads)
    )
    if cutlass.const_expr(dsv41 and not dsv41_fp8):
        _ios = Int64(528 if dsv41_swa else 288)
        _nope = Int32(528 if dsv41_swa else 288)
        _tag_off = Int32(528 if (dsv41_swa or kv_smem_stride >= 544) else 288)
        tile_valid = g_end - g_start
        if tile_valid < Int32(0):
            tile_valid = Int32(0)
        if tile_valid > Int32(bi):
            tile_valid = Int32(bi)
        # Single-pass DSV4.1 BF16 gather: resolve each index once, write source_tag,
        # publish via CTA fence + per-lane mbarrier arrive (with each active warp's
        # lane 0 registering that warp's exact valid copy bytes and syncing the warp
        # before any lane issues cp.async.bulk), then reuse the register index.
        pbs_is_128 = page_block_size == Int32(128)
        pbs_is_64 = page_block_size == Int32(64)
        arrive_lanes = active_lanes
        n_iters = int(bi) // active_lanes
        full_mbar_u32 = shared_ptr_to_u32(full_mbar_ptr)
        if cutlass.const_expr(n_iters == 1):
            bf16_entry = io_lane
            bf16_idx_raw = Int32(-1)
            if bf16_entry < Int32(bi):
                if bf16_entry < tile_valid:
                    bf16_idx_raw = Int32(topk_indices[g_start + bf16_entry])
                bf16_tag = Uint32(2)
                if bf16_idx_raw >= Int32(0):
                    bf16_tag = Uint32(1 if dsv41_swa else 0)
                st_shared_u32(
                    kv_fp8_dst_addr + bf16_entry * Int32(kv_smem_stride) + _tag_off,
                    bf16_tag,
                )
            cute.arch.fence_acq_rel_cta()
            if io_lane < Int32(arrive_lanes):
                cute.arch.sync_warp()
                if cutlass.const_expr(active_warps == 1):
                    warp_valid = tile_valid
                else:
                    warp_base = io_lane - (io_lane & Int32(31))
                    warp_valid = tile_valid - warp_base
                    if warp_valid < Int32(0):
                        warp_valid = Int32(0)
                    if warp_valid > Int32(32):
                        warp_valid = Int32(32)
                if (io_lane & Int32(31)) == Int32(0):
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        full_mbar_ptr, warp_valid * _nope
                    )
                else:
                    cute.arch.mbarrier_arrive(full_mbar_ptr)
                cute.arch.sync_warp()
            if bf16_entry < tile_valid:
                bf16_idx = bf16_idx_raw
                if bf16_idx < Int32(0):
                    bf16_idx = Int32(0)
                bf16_blk = Int32(0)
                bf16_loc = Int32(0)
                if pbs_is_128:
                    bf16_blk = bf16_idx >> Int32(7)
                    bf16_loc = bf16_idx & Int32(127)
                elif pbs_is_64:
                    bf16_blk = bf16_idx >> Int32(6)
                    bf16_loc = bf16_idx & Int32(63)
                else:
                    bf16_blk = bf16_idx // page_block_size
                    bf16_loc = bf16_idx - bf16_blk * page_block_size
                bf16_off = Int64(bf16_blk) * stride_kv_block + Int64(bf16_loc) * _ios
                cp_async_bulk_g2s_mbar(
                    kv_fp8_dst_addr + bf16_entry * Int32(kv_smem_stride),
                    get_ptr_as_int64(kv_cache_u8, bf16_off),
                    _nope,
                    full_mbar_u32,
                )
            return
        bf16_eo = Int32(0)
        for _ in cutlass.range_constexpr(n_iters):
            bf16_e = bf16_eo + io_lane
            if bf16_e < Int32(bi):
                bf16_ir = Int32(-1)
                if bf16_e < tile_valid:
                    bf16_ir = Int32(topk_indices[g_start + bf16_e])
                bf16_tg = Uint32(2)
                if bf16_ir >= Int32(0):
                    bf16_tg = Uint32(1 if dsv41_swa else 0)
                st_shared_u32(
                    kv_fp8_dst_addr + bf16_e * Int32(kv_smem_stride) + _tag_off,
                    bf16_tg,
                )
            bf16_eo += Int32(io_threads)
        cute.arch.fence_acq_rel_cta()
        if io_lane < Int32(arrive_lanes):
            cute.arch.sync_warp()
            if cutlass.const_expr(active_warps == 1):
                warp_valid = tile_valid
            else:
                warp_base = io_lane - (io_lane & Int32(31))
                warp_valid = Int32(0)
                for pass_idx in cutlass.range_constexpr(n_iters):
                    pass_valid = tile_valid - (
                        Int32(pass_idx * int(io_threads)) + warp_base
                    )
                    if pass_valid < Int32(0):
                        pass_valid = Int32(0)
                    if pass_valid > Int32(32):
                        pass_valid = Int32(32)
                    warp_valid = warp_valid + pass_valid
            if (io_lane & Int32(31)) == Int32(0):
                cute.arch.mbarrier_arrive_and_expect_tx(
                    full_mbar_ptr, warp_valid * _nope
                )
            else:
                cute.arch.mbarrier_arrive(full_mbar_ptr)
            cute.arch.sync_warp()
        bf16_eo = Int32(0)
        for _ in cutlass.range_constexpr(n_iters):
            bf16_e = bf16_eo + io_lane
            if bf16_e < tile_valid:
                bf16_i = Int32(topk_indices[g_start + bf16_e])
                if bf16_i < Int32(0):
                    bf16_i = Int32(0)
                bf16_b = Int32(0)
                bf16_l = Int32(0)
                if pbs_is_128:
                    bf16_b = bf16_i >> Int32(7)
                    bf16_l = bf16_i & Int32(127)
                elif pbs_is_64:
                    bf16_b = bf16_i >> Int32(6)
                    bf16_l = bf16_i & Int32(63)
                else:
                    bf16_b = bf16_i // page_block_size
                    bf16_l = bf16_i - bf16_b * page_block_size
                bf16_o = Int64(bf16_b) * stride_kv_block + Int64(bf16_l) * _ios
                cp_async_bulk_g2s_mbar(
                    kv_fp8_dst_addr + bf16_e * Int32(kv_smem_stride),
                    get_ptr_as_int64(kv_cache_u8, bf16_o),
                    _nope,
                    full_mbar_u32,
                )
            bf16_eo += Int32(io_threads)
        return

    elif cutlass.const_expr(dsv41):
        _ios = Int64(528 if dsv41_swa else 288)
        _nope = Int32(528 if dsv41_swa else 288)
        _tag_off = Int32(528 if (dsv41_swa or kv_smem_stride >= 544) else 288)
        eo = Int32(0)
        for _ in cutlass.range_constexpr((bi + io_threads - 1) // io_threads):
            entry = eo + io_lane
            if entry < Int32(bi):
                idx_raw = Int32(-1)
                if g_start + entry < g_end:
                    idx_raw = Int32(topk_indices[g_start + entry])
                source_tag = Uint32(2)
                if idx_raw >= Int32(0):
                    source_tag = Uint32(1 if dsv41_swa else 0)
                st_shared_u32(
                    kv_fp8_dst_addr + entry * Int32(kv_smem_stride) + _tag_off,
                    source_tag,
                )
                if cutlass.const_expr(dsv41_fp8):
                    metadata_idx = idx_raw
                    if metadata_idx < Int32(0):
                        metadata_idx = Int32(0)
                    metadata_block = metadata_idx // page_block_size
                    metadata_local = metadata_idx - metadata_block * page_block_size
                    stage_dsv41_fp8_scales(
                        kv_cache_u8,
                        Int64(metadata_block) * stride_kv_block
                        + Int64(metadata_local) * _ios,
                        ratio_dst_addr + entry * Int32(ratio_stride),
                        kv_sc_dst_addr + entry * Int32(8),
                        idx_raw >= Int32(0),
                        swa=dsv41_swa,
                    )
            eo += Int32(io_threads)
        cute.arch.fence_acq_rel_cta()
        cute.arch.sync_warp()
    elif cutlass.const_expr(scale_format == 2):
        if cutlass.const_expr(fp8_rope):
            _ios = Int64(_NVFP4_FP8_ROPE_IO_STRIDE)
        elif cutlass.const_expr(has_rope):
            _ios = Int64(_NVFP4_IO_STRIDE)
        else:
            _ios = Int64(_GLM_NEXT_NVFP4_IO_STRIDE)
        _nope = Int32(_NVFP4_NOPE_SCALE_BYTES)
    else:
        _ios = Int64(_GLM_IO_STRIDE if has_rope else _GLM_NEXT_IO_STRIDE)
        _nope = Int32(_GLM_NOPE_SCALE_BYTES)

    if cutlass.const_expr(scale_format == 2 and per_token_latent_scale):
        # NVFP4 two-level record: scalar-gather the per-token fp32 latent
        # scale ([292, 296); loaded as the second word of the 8-aligned pair
        # at [288, 296)) into the contiguous smem kv_sc buffer -- the MG
        # analogue of the DSV4 footer gather above.  The fence orders these
        # stores before the leader's arrive, exactly like the DSV4 path.
        eo = Int32(0)
        for _ in cutlass.range_constexpr((bi + io_threads - 1) // io_threads):
            entry = eo + io_lane
            if entry < Int32(bi):
                cand_pos = g_start + entry
                idx_raw = Int32(-1)
                if cand_pos < g_end:
                    idx_raw = Int32(topk_indices[cand_pos])
                f1 = Uint32(0)
                if idx_raw >= Int32(0):
                    block_idx = idx_raw // page_block_size
                    local_idx = idx_raw - block_idx * page_block_size
                    scale_base_off = (
                        Int64(block_idx) * stride_kv_block
                        + Int64(local_idx) * _ios
                        + Int64(288)
                    )
                    _, f1 = ld_global_nc_v2_u32(
                        get_ptr_as_int64(kv_cache_u8, scale_base_off)
                    )
                st_shared_u32(kv_sc_dst_addr + entry * Int32(4), f1)
            eo += Int32(io_threads)
        cute.arch.fence_acq_rel_cta()
        cute.arch.sync_warp()

    if io_lane < Int32(active_lanes):
        if (io_lane & Int32(31)) == Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(
                full_mbar_ptr, Int32(entries_per_warp) * _nope
            )
        cute.arch.sync_warp()

    full_mbar_u32 = shared_ptr_to_u32(full_mbar_ptr)
    eo = Int32(0)
    for _ in cutlass.range_constexpr((bi + io_threads - 1) // io_threads):
        entry = eo + io_lane
        if entry < Int32(bi):
            cand_pos = g_start + entry
            idx_raw = Int32(-1)
            if cand_pos < g_end:
                idx_raw = Int32(topk_indices[cand_pos])
            idx = idx_raw
            if idx < Int32(0):
                idx = Int32(0)
            block_idx = idx // page_block_size
            local_idx = idx - block_idx * page_block_size
            data_base_off = Int64(block_idx) * stride_kv_block + Int64(local_idx) * _ios
            # NoPE + inline fp32 scales (528B) -> kv_fp8 row.
            cp_async_bulk_g2s_mbar(
                kv_fp8_dst_addr + entry * Int32(kv_smem_stride),
                get_ptr_as_int64(kv_cache_u8, data_base_off),
                _nope,
                full_mbar_u32,
            )
        eo += Int32(io_threads)
