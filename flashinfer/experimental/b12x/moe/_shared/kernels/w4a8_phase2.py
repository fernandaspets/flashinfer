"""Standalone materialized-W4A8 FC2 kernel for dense prefill regimes.

The dynamic front-end and phase 1 publish an expert-major M64 or M128 source
domain in MXFP8 form. Keeping FC2 in the routing kernel would union phase-A
and phase-B shared-memory/register requirements. This kernel consumes
materialized source tiles as compact M16 or M64 compute chunks over N128.
The launch is fixed-capacity and stream ordered, so it remains safe for CUDA
graph capture and replay without host reads or allocations.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from b12x.moe._shared.kernels.routing_ids import local_expert_id

from cutlass.cutlass_dsl import Int32, Int64, Uint8, Uint32

from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    cp_async4_shared_global_zfill,
    cp_async_bulk_g2s_mbar,
    cp_async_bulk_g2s_mbar_l2hint,
    cp_async_u32_shared_global,
    cp_async_u32_shared_global_zfill,
    create_l2_evict_first_policy,
    create_l2_evict_normal_policy,
    get_ptr_as_int64,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x4_b16,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v4_u32,
)
from b12x._lib.intrinsics.mma import (
    e2m1x8_to_qmma_e2m1x8,
    mxfp8_mma_m16n8k32_f32_e2m1,
)
from b12x.moe._shared.kernels._w4a8_mma import (
    mxfp8_mma_m16n32k32_e2m1,
    mxfp8_mma_m16n32k32_e2m1_with_ldsm,
    w4a8_warp_sched_fence,
)
from b12x._lib.intrinsics.atomics import (
    atomic_add_global_i32,
    ld_shared_u32,
    red_add_global_bf16x2,
    red_add_global_v4_bf16x2,
    scatter_add_bf16x2,
)
from b12x._lib.intrinsics.packed import byte_perm, pack_f32x2_to_bfloat2
from b12x._lib.intrinsics.mma import mxfp8_mma_m16n8k32_f32_e4m3
from b12x._lib.intrinsics.mma import mxfp8_mma_m16n8k32_f32_e2m1_e4m3
from b12x._lib.intrinsics.atomics import st_shared_u32
from b12x._lib.quant.csf_inline import COMPACT_1BIT_SLOT_BYTES
from b12x.moe._shared.kernels.w4a8_trellis_decode import (
    _w4a8_stage_trellis_b_tile,
    _w4a8_stage_trellis_b_tile_per_expert,
    _w4a8_stage_trellis_b_tile_rate,
    _w4a8_trellis_lane_geom,
    _w4a8_trellis_pair_words_both,
)
from b12x.moe._shared.kernels.trellis_ring import (
    TRELLIS_RATE_P25,
    TrellisRateDescriptor,
    trellis128_pair_lane_geom,
)
from b12x.moe._shared.trellis_codebooks import (
    LUT_E4M3,
    PROCEDURAL_NPK,
    normalize_w4a8_arm_codebook,
)


_W4A8_P2_VALID_GROUP_N = (4, 8, 10, 16, 20, 40)
_W4A8_P2_DEFAULT_GROUP_N = 8
_W4A8_K128_BID_VALID_MIN_M = (16, 32, 48, 64, 80, 96, 112, 128)
_W4A8_K128_BID_DEFAULT_MIN_M = 16


class W4A8MaterializedPhase2Kernel:
    """Consume materialized source tiles through compact FC2 CTAs."""

    tile_m = 64
    source_tile_m = 128
    tile_n = 128
    tile_k = 128
    num_warps = 4
    threads_per_cta = num_warps * 32
    stages = 2

    # Per stage: tile_m x K128 E4M3 A, tile_m packed A-scale words, tile_n x
    # K128 FP4 B, and tile_n/8 x 8 packed B-scale words. Keep the large
    # regions 1 KiB aligned.
    a_payload_bytes = tile_m * tile_k
    a_scale_bytes = tile_m * 4
    a_stage_bytes = a_payload_bytes + a_scale_bytes
    a_storage_bytes = stages * a_stage_bytes
    b_storage_offset = ((a_storage_bytes + 1023) // 1024) * 1024
    b_stage_bytes = tile_n * tile_k // 2
    b_storage_bytes = stages * b_stage_bytes
    sfb_storage_offset = b_storage_offset + b_storage_bytes
    sfb_stage_bytes = (tile_n // 8) * 8 * 4
    shared_bytes = sfb_storage_offset + stages * sfb_stage_bytes
    shared_words = (shared_bytes + 3) // 4
    mbar_offset = 0
    epi_meta_offset = 0

    # Specializations that set their geometry as class attributes instead of
    # calling __init__ (the P8 arms do) inherit these option defaults.
    n64_repacked = False
    n64_tail = False
    direct_routes = False
    fused_topk = 0
    fused_groups = 1
    _route_buffer_slots = 1
    csf_inline = False
    transpose_direct = False
    fast_k64_path = False
    n256_tma_b = False
    use_tma_b = False
    p2_group_n = _W4A8_P2_DEFAULT_GROUP_N
    ldmatrix_fused_mma = False
    mma_side_effects = True
    ldsm_warp_fence = False
    tma_intermediate = False
    k128_bid = False
    k128_bid_min_m = _W4A8_K128_BID_DEFAULT_MIN_M
    ldsm_pingpong = False
    fine_m_ladder = False
    icache_opt = False
    csf_inline_branchless = True
    fused_ldsm_mma4x = False
    icache_v2 = False
    p2_prune_k1_sync = False
    _tma_csf_codes_req = False
    l2_fix = False
    p2_compact_patch = False
    p2_prologue_overlap = False
    _p2_tma_sfb_req = False
    use_pdl = False
    trellis_codebook = LUT_E4M3
    trellis_scaled = False
    trellis_identity_boundary = False
    w4a8_trellis_lut = False

    def __init__(
        self,
        *,
        source_tile_m: int = 128,
        deterministic_output: bool = False,
        trellis_bits: int | TrellisRateDescriptor | None = None,
        trellis_direct_lut: bool = False,
        trellis_codebook: str = LUT_E4M3,
        trellis_scaled: bool = False,
        trellis_identity_boundary: bool = False,
        n64_repacked: bool = False,
        n64_tail: bool = False,
        n256_tma_b: bool = True,
        p2_group_n: int = _W4A8_P2_DEFAULT_GROUP_N,
        ldmatrix_fused_mma: bool = True,
        mma_side_effects: bool = True,
        ldsm_warp_fence: bool = True,
        tma_intermediate: bool = True,
        k128_bid: bool = True,
        k128_bid_min_m: int = _W4A8_K128_BID_DEFAULT_MIN_M,
        ldsm_pingpong: bool = True,
        fine_m_ladder: bool = True,
        icache_opt: bool = True,
        csf_inline_branchless: bool = True,
        fused_ldsm_mma4x: bool = True,
        icache_v2: bool = False,
        p2_prune_k1_sync: bool = True,
        tma_csf_codes: bool = False,
        l2_fix: bool = True,
        p2_compact_patch: bool = False,
        p2_prologue_overlap: bool | None = None,
        p2_tma_sfb: bool | None = None,
        direct_routes: bool = False,
        fused_topk: int = 0,
        use_pdl: bool = False,
    ):
        self.n64_repacked = bool(n64_repacked)
        self.n64_tail = bool(n64_tail)
        self.direct_routes = bool(direct_routes)
        self.fused_topk = int(fused_topk)
        self.use_pdl = bool(use_pdl)
        self.mma_side_effects = bool(mma_side_effects)
        self.fused_groups = 2 if self.fused_topk else 1
        self._route_buffer_slots = self.fused_groups
        if self.direct_routes and self.fused_topk <= 0:
            raise ValueError("direct materialized phase 2 requires positive fused_topk")
        if self.fused_topk and not (self.direct_routes and deterministic_output):
            raise ValueError(
                "fused route reduction requires deterministic direct routes"
            )
        self.csf_inline = False
        if self.direct_routes:
            if source_tile_m != 1:
                raise ValueError("direct materialized phase 2 requires source_tile_m=1")
        elif source_tile_m not in (16, 32, 64, 128):
            raise ValueError(
                "materialized phase 2 source_tile_m must be 16, 32, 64, or 128, "
                f"got {source_tile_m}"
            )
        self.fast_k64_path = bool(
            source_tile_m in (32, 128)
            and trellis_bits is None
            and not self.direct_routes
        )
        if source_tile_m in (1, 16):
            self.tile_m = 16
            self.tile_k = type(self).tile_k
            self.num_warps = 4
            self.stages = 2
            self.launch_cta_budget = 2
        elif self.fast_k64_path:
            self.tile_m = 32 if source_tile_m == 32 else 128
            self.tile_k = 64
            self.num_warps = 4
            self.stages = 3
            self.launch_cta_budget = 4 if source_tile_m == 32 else 2
            assert self.fused_groups == 1, (
                "M32/M128 fast K64 phase 2 work stealing requires single-group CTAs"
            )
        else:
            self.tile_m = type(self).tile_m
            self.tile_k = type(self).tile_k
            self.num_warps = 4
            self.stages = 2
            self.launch_cta_budget = 2
        self.threads_per_cta = self.num_warps * 32
        self.tile_n = type(self).tile_n
        self.a_row_stride = 64 if self.fast_k64_path else self.tile_k
        self.a_payload_bytes = (
            self.tile_k if self.direct_routes else self.tile_m * self.a_row_stride
        )
        self.a_scale_bytes = 128 if self.direct_routes else self.tile_m * 4
        self.a_stage_bytes = self.a_payload_bytes + self.a_scale_bytes
        self.a_storage_bytes = self.stages * self.a_stage_bytes
        self.b_storage_offset = ((self.a_storage_bytes + 1023) // 1024) * 1024
        if isinstance(trellis_bits, TrellisRateDescriptor):
            rate = trellis_bits
        else:
            rate = (
                TrellisRateDescriptor.scalar(trellis_bits)
                if trellis_bits is not None
                else None
            )
        if (
            rate is not None
            and rate != TRELLIS_RATE_P25
            and rate.symbol_bits
            not in (
                2,
                3,
                4,
            )
        ):
            raise ValueError(
                f"materialized FC2 trellis rate must be K2, K3, K4 or p25; got {rate}"
            )
        self.trellis_rate = rate
        self.trellis_symbol_bits = 0 if rate is None else rate.symbol_bits
        self.trellis_operands_per_symbol = (
            1 if rate is None else rate.operands_per_symbol
        )
        self.trellis_tile_u32 = 0 if rate is None else rate.tile_u32
        self.b_stage_bytes = (
            self.tile_n * self.tile_k // 2 if rate is None else 256 * rate.tile_u32
        )
        self.b_storage_bytes = self.stages * self.b_stage_bytes
        self.n256_tma_b = bool(n256_tma_b)
        self.use_tma_b = (
            self.tile_m in (32, 128)
            and (self.n64_repacked or self.n256_tma_b)
            and trellis_bits is None
            and not self.direct_routes
        )
        self.ldmatrix_fused_mma = bool(ldmatrix_fused_mma and self.fast_k64_path)
        self.ldsm_warp_fence = bool(ldsm_warp_fence and self.ldmatrix_fused_mma)
        self.tma_intermediate = bool(
            tma_intermediate
            and source_tile_m in (32, 128)
            and not deterministic_output
            and trellis_bits is None
            and not self.direct_routes
            and self.use_tma_b
        )
        self.k128_bid = bool(
            k128_bid
            and source_tile_m in (32, 128)
            and trellis_bits is None
            and not self.direct_routes
            and self.fast_k64_path
        )
        eff_k128_bid_min_m = int(k128_bid_min_m)
        if eff_k128_bid_min_m not in _W4A8_K128_BID_VALID_MIN_M:
            raise ValueError(
                f"W4A8 Phase 2 k128_bid_min_m must be in {_W4A8_K128_BID_VALID_MIN_M}, "
                f"got {eff_k128_bid_min_m}"
            )
        self.k128_bid_min_m = eff_k128_bid_min_m
        self.ldsm_pingpong = bool(ldsm_pingpong and self.ldmatrix_fused_mma)
        self.fine_m_ladder = bool(fine_m_ladder and self.fast_k64_path)
        self.icache_opt = bool(icache_opt and self.fast_k64_path)
        self.csf_inline_branchless = bool(
            csf_inline_branchless and source_tile_m in (32, 128)
        )
        self.fused_ldsm_mma4x = bool(
            fused_ldsm_mma4x and source_tile_m in (32, 128) and self.ldmatrix_fused_mma
        )
        self.icache_v2 = bool(icache_v2 and self.fast_k64_path)
        self.p2_prune_k1_sync = bool(
            p2_prune_k1_sync
            and self.fast_k64_path
            and self.tma_intermediate
            and self.icache_opt
            and self.use_tma_b
            and self.stages == 3
        )
        self._tma_csf_codes_req = bool(
            tma_csf_codes
            and self.fast_k64_path
            and self.use_tma_b
            and trellis_bits is None
        )
        self.l2_fix = bool(l2_fix and self.fast_k64_path and self.use_tma_b)
        self.p2_compact_patch = bool(p2_compact_patch and self.fast_k64_path)
        eff_p2_prologue_overlap = (
            source_tile_m == 32
            if p2_prologue_overlap is None
            else bool(p2_prologue_overlap)
        )
        eff_p2_tma_sfb = source_tile_m == 32 if p2_tma_sfb is None else bool(p2_tma_sfb)
        self.p2_prologue_overlap = bool(
            eff_p2_prologue_overlap
            and self.fast_k64_path
            and self.use_tma_b
            and self.tma_intermediate
            and self.icache_opt
        )
        self._p2_tma_sfb_req = bool(
            eff_p2_tma_sfb
            and self.fast_k64_path
            and self.use_tma_b
            and not (self.n64_repacked and self.n64_tail)
        )
        eff_p2_group_n = int(p2_group_n)
        if eff_p2_group_n not in _W4A8_P2_VALID_GROUP_N:
            raise ValueError(
                f"W4A8 Phase 2 p2_group_n must be in {_W4A8_P2_VALID_GROUP_N}, "
                f"got {eff_p2_group_n}"
            )
        self.p2_group_n = eff_p2_group_n
        self.sfb_storage_offset = self.b_storage_offset + self.b_storage_bytes
        self.sfb_stage_bytes = (self.tile_n // 8) * 8 * 4
        self.shared_bytes = self.sfb_storage_offset + self.stages * self.sfb_stage_bytes
        self.mbar_offset = ((self.shared_bytes + 7) // 8) * 8
        if self.use_tma_b:
            self.shared_bytes = self.mbar_offset + self.stages * 8
        self.epi_meta_offset = ((self.shared_bytes + 15) // 16) * 16
        if self.fast_k64_path and not self.direct_routes:
            # Dedicated SMEM for token_map (tile_m * 4 B) and token_weights
            # (tile_m * 4 B) preloaded via cp.async during the final K64 slice,
            # disjoint from stages, mbarriers, and epilogue staging.
            self.shared_bytes = self.epi_meta_offset + self.tile_m * 8
        self.shared_words = (self.shared_bytes + 3) // 4
        self.source_tile_m = int(source_tile_m)
        self.source_halves = (
            1 if self.direct_routes else self.source_tile_m // self.tile_m
        )
        self.deterministic_output = bool(deterministic_output)
        self.w4a8_trellis = trellis_bits is not None
        self.transpose_direct = self.direct_routes and not self.w4a8_trellis
        self.trellis_bits = 0 if rate is None else rate.symbol_bits
        # Direct-LUT decode gathers each byte from the rate-indexed 192 KiB
        # global table instead of reading a 4 KiB shared value table; the
        # shared region is then not allocated.
        self.trellis_direct_lut = bool(trellis_direct_lut) and self.w4a8_trellis
        self.trellis_codebook = normalize_w4a8_arm_codebook(trellis_codebook)
        if self.trellis_codebook != LUT_E4M3 and not self.w4a8_trellis:
            raise ValueError(
                f"trellis_codebook={self.trellis_codebook!r} requires a trellis payload"
            )
        if self.trellis_codebook == PROCEDURAL_NPK and self.trellis_direct_lut:
            raise ValueError(
                "trellis_direct_lut precomposes the lut_e4m3 value table; it "
                "does not apply to trellis_codebook='procedural_npk'"
            )
        if (
            self.trellis_codebook == PROCEDURAL_NPK
            and type(self)._trellis_pair_words
            is W4A8MaterializedPhase2Kernel._trellis_pair_words
        ):
            raise ValueError(
                "trellis_codebook='procedural_npk' is decoded by the P8 phase "
                "kernels (b12x.moe._shared.p8.kernels), which override "
                "_trellis_pair_words"
            )
        # A scaled trellis arm reads the released UE8M0/K32 weight-scale plane
        # instead of the identity scale word. Only ``procedural_npk`` carries
        # that plane; ``lut_e4m3`` decodes to a fully-scaled E4M3 alphabet.
        self.trellis_scaled = bool(trellis_scaled)
        if self.trellis_scaled and not self.w4a8_trellis:
            raise ValueError("trellis_scaled requires a trellis payload")
        self.trellis_identity_boundary = bool(trellis_identity_boundary)
        if self.trellis_identity_boundary and not self.w4a8_trellis:
            raise ValueError("trellis_identity_boundary requires a trellis payload")
        # Only the lut_e4m3 arm reads the 4 KiB value table; procedural_npk
        # decodes in registers, so its specialization neither stages the table
        # nor reserves the shared-memory region for it.
        self.w4a8_trellis_lut = (
            self.w4a8_trellis
            and self.trellis_codebook == LUT_E4M3
            and not self.trellis_direct_lut
        )
        if self.w4a8_trellis:
            self.trellis_lut_offset = self.shared_bytes
            if self.w4a8_trellis_lut:
                self.shared_words = (self.shared_bytes + 4096 + 3) // 4

    @cute.jit
    def _trellis_pair_words(self, smem_base, lane, base0, base1, ia, ib, s2, lut_addr):
        """Decode the two N16 windows of one K32 step from the staged B ring.

        This is the value-table law. A codebook with its own decoder overrides
        the hook (``procedural_npk`` decodes in registers and lives in the P8
        package); ``__init__`` refuses that id here.
        """
        if cutlass.const_expr(self.trellis_operands_per_symbol == 2):
            from b12x.moe._shared.p8.kernels.npk_decode import (
                w4a8_trellis_pair_words_rate_dispatch,
            )

            return w4a8_trellis_pair_words_rate_dispatch(
                smem_base,
                lane,
                base0,
                base1,
                ia,
                ib,
                s2,
                self.trellis_symbol_bits,
                self.trellis_operands_per_symbol,
            )
        return _w4a8_trellis_pair_words_both(
            smem_base,
            lane,
            base0,
            base1,
            ia,
            ib,
            s2,
            self.trellis_bits,
            lut_addr,
            not self.trellis_direct_lut,
            self.trellis_direct_lut,
        )

    @property
    def __cache_key__(self):
        return (
            self.source_tile_m,
            self.tile_m,
            self.tile_n,
            self.tile_k,
            self.launch_cta_budget,
            self.deterministic_output,
            self.trellis_bits,
            self.trellis_rate,
            self.trellis_codebook,
            self.trellis_scaled,
            self.trellis_identity_boundary,
            self.trellis_direct_lut,
            self.n64_repacked,
            self.n64_tail,
            self.use_tma_b,
            self.p2_group_n,
            self.ldmatrix_fused_mma,
            self.mma_side_effects,
            self.ldsm_warp_fence,
            self.tma_intermediate,
            self.k128_bid,
            self.k128_bid_min_m,
            self.ldsm_pingpong,
            self.fine_m_ladder,
            self.icache_opt,
            self.csf_inline_branchless if self.csf_inline else False,
            self.fused_ldsm_mma4x,
            self.icache_v2,
            self.p2_prune_k1_sync,
            self._use_tma_csf_codes,
            self.l2_fix,
            self.p2_compact_patch,
            self.p2_prologue_overlap,
            self._use_p2_tma_sfb,
            self.direct_routes,
            self.fused_topk,
            self.use_pdl,
            self.csf_inline,
        )

    @property
    def _use_p2_tma_sfb(self) -> bool:
        return bool(
            self._p2_tma_sfb_req
            and self.use_tma_b
            and (not self.csf_inline)
            and not (self.n64_repacked and self.n64_tail)
        )

    @property
    def _use_tma_csf_codes(self) -> bool:
        return bool(
            self._tma_csf_codes_req
            and self.csf_inline
            and self.use_tma_b
            and not (self.n64_repacked and self.n64_tail)
            and self.csf_reader.can_tma_compact_1bit_codes
        )

    @property
    def _csf_sfb_stage_bytes(self) -> int:
        return COMPACT_1BIT_SLOT_BYTES if self.csf_inline else self.sfb_stage_bytes

    @property
    def _csf_bounds_in_sfb(self) -> bool:
        return (
            self.csf_inline
            and self.csf_reader.compact_1bit_bounds_bytes
            <= self.stages * (self.sfb_stage_bytes - COMPACT_1BIT_SLOT_BYTES)
        )

    @property
    def _csf_bounds_offset(self) -> int:
        if self._csf_bounds_in_sfb:
            return self.sfb_storage_offset + self.stages * COMPACT_1BIT_SLOT_BYTES
        return ((self.shared_words * 4 + 15) // 16) * 16

    @property
    def _region_words(self):
        # Pack column exception bounds inside the unused half of the SFB region
        # whenever they fit (zero extra SMEM, exact 1024B multi-group alignment).
        if self.csf_inline and not self._csf_bounds_in_sfb:
            end_bytes = (
                self._csf_bounds_offset + self.csf_reader.compact_1bit_bounds_bytes
            )
            if self.fused_groups > 1:
                end_bytes = ((end_bytes + 1023) // 1024) * 1024
            return (end_bytes + 3) // 4
        return self.shared_words

    @cute.jit
    def __call__(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        scatter_output: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        down_alpha: cute.Tensor,
        global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        intermediate_tiles: cutlass.Int32,
        packed_output_tiles: cutlass.Int32,
        max_active_clusters: cutlass.Int32,
        num_pairs: cutlass.Int32,
        stream: cuda.CUstream,
        task_head: cute.Tensor | None = None,
        p1_task_head: cute.Tensor | None = None,
    ):
        # Fused route groups own disjoint CSF slots and decoded-row scratch.
        assert (
            not self.csf_inline
            or self.fused_topk == 0
            or (self.direct_routes and self.fused_groups == 2 and self.num_warps == 4)
        )
        assert not (self.fast_k64_path and self.fused_groups > 1)
        grid_z = max_active_clusters * Int32(self.launch_cta_budget)
        if cutlass.const_expr(self.direct_routes):
            grid_z = num_pairs * packed_output_tiles * Int32(256 // self.tile_n)
            grid_z = grid_z // Int32(self.fused_topk)
            if max_active_clusters > Int32(0):
                grid_z = cutlass.min(grid_z, max_active_clusters * Int32(2))
        self.kernel(
            intermediate_u32,
            down_rp,
            down_sfb_rp,
            scatter_output,
            token_map,
            token_weights,
            task_expert,
            task_valid_rows,
            expert_tile_base,
            down_alpha,
            global_scale,
            trellis_lut,
            intermediate_tiles,
            packed_output_tiles,
            num_pairs,
            task_head,
            p1_task_head,
        ).launch(
            grid=(1, 1, grid_z),
            block=[self.threads_per_cta * self.fused_groups, 1, 1],
            min_blocks_per_mp=self.launch_cta_budget,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _stage_n64_b(
        self,
        weights: cute.Tensor,
        dst_base: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        k128_slice: Int32,
        total_output_tiles: Int32,
        total_k32: cutlass.Constexpr,
        tid: Int32,
    ):
        transfers = 4 * 4 * 32
        total_output_n = total_output_tiles * Int32(128)
        expert_words = total_output_n * Int32(total_k32 * 4)
        output_base = output_tile * Int32(128 * total_k32 * 4)
        k32_count = Int32(4)
        if cutlass.const_expr(self.n64_tail):
            if k128_slice == Int32(total_k32 // 4):
                k32_count = Int32(2)
        for i in cutlass.range_constexpr(
            (transfers + self.threads_per_cta - 1) // self.threads_per_cta
        ):
            idx = tid + Int32(i * self.threads_per_cta)
            if idx < Int32(transfers):
                lane = idx & Int32(31)
                tmp = idx >> Int32(5)
                n32 = tmp & Int32(3)
                kb = tmp >> Int32(2)
                dst_transfer = (kb * Int32(4) + n32) * Int32(32) + lane
                dst_addr = dst_base + (dst_transfer << Int32(4))
                if kb < k32_count:
                    source_word = (
                        Int64(expert_idx) * Int64(expert_words)
                        + Int64(output_base)
                        + Int64(k128_slice * Int32(2048))
                        + Int64(kb * Int32(512))
                        + Int64(n32 * Int32(128))
                        + Int64(lane * Int32(4))
                    )
                    cp_async4_shared_global(
                        dst_addr,
                        get_ptr_as_int64(weights, source_word),
                    )
                else:
                    # Zero-fill uses an aligned address inside the valid tail.
                    valid_source = (
                        Int64(expert_idx) * Int64(expert_words)
                        + Int64(output_base)
                        + Int64(k128_slice) * Int64(2048)
                    )
                    cp_async4_shared_global_zfill(
                        dst_addr,
                        get_ptr_as_int64(weights, valid_source),
                        Int32(0),
                    )

    @cute.jit
    def _stage_n64_sfb(
        self,
        scales: cute.Tensor,
        dst_base: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        k128_slice: Int32,
        total_output_tiles: Int32,
        total_k32: cutlass.Constexpr,
        tid: Int32,
        bounds_smem=None,
        codes_base=None,
        exceptions_only: cutlass.Constexpr = False,
    ):
        scales_u8 = cute.recast_tensor(scales, Uint8)
        total_output_n = total_output_tiles * Int32(128)
        expert_bytes = total_output_n * Int32(total_k32)
        output_base = output_tile * Int32(128 * total_k32)
        tile_cols = Int32(4)
        if cutlass.const_expr(self.n64_tail):
            if k128_slice == Int32(total_k32 // 4):
                tile_cols = Int32(2)
        if cutlass.const_expr(self.csf_inline):
            if tid < Int32(32):
                if cutlass.const_expr(exceptions_only):
                    self.csf_reader.stage_compact_1bit_exceptions(
                        scales.iterator,
                        dst_base,
                        tid,
                        k128_slice,
                        bounds_smem=bounds_smem,
                    )
                else:
                    self.csf_reader.stage_compact_1bit(
                        scales.iterator,
                        expert_idx,
                        dst_base,
                        tid,
                        (Int32(0), output_tile, k128_slice),
                        bounds_smem=bounds_smem,
                        codes_base=codes_base,
                    )
        if cutlass.const_expr(not self.csf_inline):
            source_base = (
                Int64(expert_idx) * Int64(expert_bytes)
                + Int64(output_base)
                + Int64(k128_slice * Int32(512))
            )
            if tile_cols == Int32(4):
                if tid < Int32(128):
                    cp_async_u32_shared_global(
                        dst_base + tid * Int32(4),
                        get_ptr_as_int64(scales_u8, source_base + Int64(tid * 4)),
                    )
            else:
                if tid < Int32(128):
                    scales_u16 = cute.recast_tensor(scales, cutlass.Uint16)
                    value = scales_u16[source_base // Int64(2) + Int64(tid)].to(Uint32)
                    st_shared_u32(dst_base + tid * Int32(4), value)

    @cute.jit
    def _stage_slice(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        source_m_tile: Int32,
        m_half: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        intermediate_slice: Int32,
        rows_capacity: Int32,
        intermediate_tiles: Int32,
        packed_output_tiles: Int32,
        valid_rows: Int32,
        expert_rate: cute.Tensor | None = None,
        expert_base: cute.Tensor | None = None,
    ):
        stage_enabled = cutlass.Boolean(True)
        if cutlass.const_expr(self.fused_groups > 1):
            stage_enabled = valid_rows > Int32(0)
            if not stage_enabled:
                word = tid
                while word < Int32(self._region_words):
                    st_shared_u32(smem_base + word * Int32(4), Uint32(0))
                    word += Int32(self.threads_per_cta)
        if stage_enabled:
            stage = intermediate_slice & Int32(self.stages - 1)
            a_base = smem_base + stage * Int32(self.a_stage_bytes)
            sfa_base = a_base + Int32(self.a_payload_bytes)
            b_base = (
                smem_base
                + Int32(self.b_storage_offset)
                + stage * Int32(self.b_stage_bytes)
            )
            sfb_base = (
                smem_base
                + Int32(self.sfb_storage_offset)
                + stage * Int32(self._csf_sfb_stage_bytes)
            )

            words_per_row = intermediate_tiles * Int32(32)
            physical_row_base = source_m_tile * Int32(
                self.source_tile_m
            ) + m_half * Int32(self.tile_m)

            if cutlass.const_expr(self.direct_routes):
                # Broadcast one compact route row into the logical M16 operand.
                if tid < Int32(8):
                    src_word = (
                        Int64(physical_row_base) * Int64(words_per_row)
                        + Int64(intermediate_slice) * Int64(32)
                        + Int64(tid * 4)
                    )
                    cp_async4_shared_global(
                        a_base + tid * Int32(16),
                        get_ptr_as_int64(intermediate_u32, src_word),
                    )
                if tid == Int32(0):
                    sf_src = (
                        Int64(rows_capacity) * Int64(words_per_row)
                        + Int64(intermediate_slice) * Int64(rows_capacity)
                        + Int64(physical_row_base)
                    )
                    cp_async_u32_shared_global(
                        sfa_base,
                        get_ptr_as_int64(intermediate_u32, sf_src),
                    )
            else:
                # Grouped source tiles retain the XOR row layout.
                for i in cutlass.range_constexpr(
                    (self.tile_m * 8 + self.threads_per_cta - 1) // self.threads_per_cta
                ):
                    idx = tid + Int32(i * self.threads_per_cta)
                    if idx < Int32(self.tile_m * 8):
                        row = idx >> Int32(3)
                        vec = idx & Int32(7)
                        physical_vec = vec ^ (row & Int32(7))
                        src_word = (
                            (physical_row_base + row) * words_per_row
                            + intermediate_slice * Int32(32)
                            + (vec << Int32(2))
                        )
                        if cutlass.const_expr(
                            self.tile_m == 16 and not self.w4a8_trellis
                        ):
                            cp_async4_shared_global_zfill(
                                a_base
                                + row * Int32(self.tile_k)
                                + (physical_vec << Int32(4)),
                                get_ptr_as_int64(intermediate_u32, src_word),
                                Int32(row < valid_rows),
                            )
                        else:
                            cp_async4_shared_global(
                                a_base
                                + row * Int32(self.tile_k)
                                + (physical_vec << Int32(4)),
                                get_ptr_as_int64(intermediate_u32, src_word),
                            )
                if tid < Int32(self.tile_m):
                    sf_src = (
                        rows_capacity * words_per_row
                        + intermediate_slice * rows_capacity
                        + physical_row_base
                        + tid
                    )
                    if cutlass.const_expr(self.tile_m == 16 and not self.w4a8_trellis):
                        cp_async_u32_shared_global_zfill(
                            sfa_base + (tid << Int32(2)),
                            get_ptr_as_int64(intermediate_u32, sf_src),
                            Int32(tid < valid_rows),
                        )
                    else:
                        cp_async_u32_shared_global(
                            sfa_base + (tid << Int32(2)),
                            get_ptr_as_int64(intermediate_u32, sf_src),
                        )

            if cutlass.const_expr(getattr(self, "p8_down_remainder", False)):
                # D-x2: stage the lo plane (hi layout, offset by the whole hi
                # region) so the FC2 owner can issue the residual MMA.
                dx2_off = rows_capacity * (words_per_row + intermediate_tiles)
                dx2_a_base = (
                    smem_base
                    + Int32(self.dx2_a_offset)
                    + stage * Int32(self.a_stage_bytes)
                )
                dx2_sfa_base = dx2_a_base + Int32(self.a_payload_bytes)
                for i in cutlass.range_constexpr(
                    (self.tile_m * 8 + self.threads_per_cta - 1) // self.threads_per_cta
                ):
                    idx = tid + Int32(i * self.threads_per_cta)
                    if idx < Int32(self.tile_m * 8):
                        row = idx >> Int32(3)
                        vec = idx & Int32(7)
                        physical_vec = vec ^ (row & Int32(7))
                        src_word = (
                            dx2_off
                            + (physical_row_base + row) * words_per_row
                            + intermediate_slice * Int32(32)
                            + (vec << Int32(2))
                        )
                        cp_async4_shared_global(
                            dx2_a_base
                            + row * Int32(self.tile_k)
                            + (physical_vec << Int32(4)),
                            get_ptr_as_int64(intermediate_u32, src_word),
                        )
                if tid < Int32(self.tile_m):
                    dx2_sf_src = (
                        dx2_off
                        + rows_capacity * words_per_row
                        + intermediate_slice * rows_capacity
                        + physical_row_base
                        + tid
                    )
                    cp_async_u32_shared_global(
                        dx2_sfa_base + (tid << Int32(2)),
                        get_ptr_as_int64(intermediate_u32, dx2_sf_src),
                    )

            if cutlass.const_expr(self.w4a8_trellis):
                # Expert-major [E][K16][N16] trellis windows over the down
                # projection (K = intermediate, N = hidden); stage the slice's
                # eight K16 rows for this N128 output tile. SFB stays unstaged
                # unless the arm reads the released scale plane.
                tr_n16_cnt = packed_output_tiles * Int32(16)
                tile_u32 = Int32(self.trellis_tile_u32)
                if cutlass.const_expr(getattr(self, "per_expert_rates", False)):
                    rate_code = expert_rate[expert_idx].to(Int32)
                    tile_u32 = Int32(24)
                    if rate_code == Int32(0):
                        tile_u32 = Int32(16)
                    elif rate_code == Int32(1):
                        tile_u32 = Int32(20)
                    elif rate_code == Int32(3):
                        tile_u32 = Int32(32)
                    tr_k16_stride = tr_n16_cnt * tile_u32
                    tr_base = (
                        Int64(expert_base[expert_idx])
                        + Int64(intermediate_slice * Int32(8)) * Int64(tr_k16_stride)
                        + Int64(output_tile * Int32(8)) * Int64(tile_u32)
                    )
                    _w4a8_stage_trellis_b_tile_per_expert(
                        down_rp,
                        b_base,
                        tr_base,
                        tr_k16_stride,
                        self.trellis_tile_u32,
                        tile_u32,
                        tid,
                        self.threads_per_cta,
                        8,
                    )
                else:
                    tile_u32 = Int32(self.trellis_tile_u32)
                    tr_k16_stride = tr_n16_cnt * tile_u32
                    tr_eu = Int64(intermediate_tiles * Int32(8)) * Int64(tr_k16_stride)
                    tr_base = (
                        Int64(expert_idx) * tr_eu
                        + Int64(intermediate_slice * Int32(8)) * Int64(tr_k16_stride)
                        + Int64(output_tile * Int32(8)) * Int64(tile_u32)
                    )
                    if cutlass.const_expr(self.trellis_operands_per_symbol == 1):
                        _w4a8_stage_trellis_b_tile(
                            down_rp,
                            b_base,
                            tr_base,
                            tr_k16_stride,
                            self.trellis_bits,
                            tid,
                            self.threads_per_cta,
                            8,
                        )
                    else:
                        _w4a8_stage_trellis_b_tile_rate(
                            down_rp,
                            b_base,
                            tr_base,
                            tr_k16_stride,
                            self.trellis_symbol_bits,
                            self.trellis_operands_per_symbol,
                            tid,
                            self.threads_per_cta,
                            8,
                        )
                if cutlass.const_expr(self.trellis_scaled):
                    # The released payload carries one UE8M0 word per K32 of
                    # each N16 window; stage this N128 tile's 16 windows.
                    packed_tile = output_tile >> Int32(1)
                    packed_half = output_tile & Int32(1)
                    b_tile = (
                        expert_idx * packed_output_tiles + packed_tile
                    ) * intermediate_tiles + intermediate_slice
                    sfb_word_base = Int64(b_tile) * Int64(256)
                    for i in cutlass.range_constexpr(
                        ((16 * 8) // 4 + self.threads_per_cta - 1)
                        // self.threads_per_cta
                    ):
                        idx = tid + Int32(i * self.threads_per_cta)
                        if idx < Int32((16 * 8) // 4):
                            src_word = sfb_word_base + Int64(
                                packed_half * Int32(16 * 8) + idx * 4
                            )
                            cp_async4_shared_global(
                                sfb_base + (idx << Int32(4)),
                                get_ptr_as_int64(down_sfb_rp, src_word),
                            )
            elif cutlass.const_expr(self.n64_repacked):
                total_output_tiles = packed_output_tiles * Int32(2)
                total_k32 = intermediate_tiles * Int32(4)
                if cutlass.const_expr(self.n64_tail):
                    total_k32 -= Int32(2)
                self._stage_n64_b(
                    down_rp,
                    b_base,
                    expert_idx,
                    output_tile,
                    intermediate_slice,
                    total_output_tiles,
                    total_k32,
                    tid,
                )
                self._stage_n64_sfb(
                    down_sfb_rp,
                    sfb_base,
                    expert_idx,
                    output_tile,
                    intermediate_slice,
                    total_output_tiles,
                    total_k32,
                    tid,
                    bounds_smem=smem_base + Int32(self._csf_bounds_offset)
                    if cutlass.const_expr(self.csf_inline)
                    else None,
                )

            else:
                # Prepared weights remain N256 tile-major. Compact this CTA's
                # consecutive N32 chunks into its shared tile.
                n32_chunks = self.tile_n // 32
                packed_tile = output_tile // Int32(256 // self.tile_n)
                packed_n32 = (output_tile % Int32(256 // self.tile_n)) * Int32(
                    n32_chunks
                )
                b_tile = (
                    expert_idx * packed_output_tiles + packed_tile
                ) * intermediate_tiles + intermediate_slice
                b_word_base = Int64(b_tile) * Int64(4096)
                for i in cutlass.range_constexpr(
                    (4 * n32_chunks * 32 + self.threads_per_cta - 1)
                    // self.threads_per_cta
                ):
                    idx = tid + Int32(i * self.threads_per_cta)
                    if idx < Int32(4 * n32_chunks * 32):
                        lane = idx & Int32(31)
                        kc = idx >> Int32(5)
                        chunk = kc % Int32(n32_chunks)
                        kb = kc // Int32(n32_chunks)
                        src_word = (
                            b_word_base
                            + Int64(kb * 8 * 32 * 4)
                            + Int64((packed_n32 + chunk) * Int32(32 * 4))
                            + Int64(lane * Int32(4))
                        )
                        cp_async4_shared_global(
                            b_base + (idx << Int32(4)),
                            get_ptr_as_int64(down_rp, src_word),
                        )

                if cutlass.const_expr(self.csf_inline):
                    self._stage_n64_sfb(
                        down_sfb_rp,
                        sfb_base,
                        expert_idx,
                        output_tile,
                        intermediate_slice,
                        packed_output_tiles * Int32(2),
                        intermediate_tiles * Int32(4),
                        tid,
                        bounds_smem=smem_base + Int32(self._csf_bounds_offset),
                    )
                else:
                    # An N32 chunk has four N8 scale rows, each with eight K16 words.
                    sfb_word_base = Int64(b_tile) * Int64(256)
                    for i in cutlass.range_constexpr(
                        (((self.tile_n // 8) * 8) // 4 + self.threads_per_cta - 1)
                        // self.threads_per_cta
                    ):
                        idx = tid + Int32(i * self.threads_per_cta)
                        if idx < Int32(((self.tile_n // 8) * 8) // 4):
                            src_word = sfb_word_base + Int64(
                                packed_n32 * Int32(4 * 8) + idx * 4
                            )
                            cp_async4_shared_global(
                                sfb_base + (idx << Int32(4)),
                                get_ptr_as_int64(down_sfb_rp, src_word),
                            )

    @cute.jit
    def _run_task(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        scatter_output: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        down_alpha: cute.Tensor,
        global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        source_m_tile: Int32,
        m_half: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        valid_rows: Int32,
        rows_capacity: Int32,
        intermediate_tiles: Int32,
        packed_output_tiles: Int32,
        route_sum: cute.Tensor,
        transpose_grouped: cutlass.Constexpr = False,
    ):
        lane = tid & Int32(31)
        q = lane >> Int32(2)
        c = lane & Int32(3)
        if cutlass.const_expr(self.w4a8_trellis):
            if cutlass.const_expr(self.trellis_operands_per_symbol == 2):
                tr_ia, tr_ib, tr_s2 = trellis128_pair_lane_geom(lane, 0, 4)
            else:
                tr_ia, tr_ib, tr_s2 = _w4a8_trellis_lane_geom(lane, self.trellis_bits)
            trellis_lut_addr = Int64(smem_base + Int32(self.trellis_lut_offset))
            if cutlass.const_expr(self.trellis_direct_lut):
                trellis_lut_addr = trellis_lut.iterator.toint()

        m_blocks = self.tile_m // 16
        n_fragments = self.tile_n // 32
        is_transposed = self.transpose_direct or transpose_grouped
        if cutlass.const_expr(is_transposed):
            n_fragments = self.tile_n // 64

        csf_active = (
            valid_rows > Int32(0)
            if cutlass.const_expr(self.fused_groups > 1)
            else cutlass.Boolean(True)
        )
        if cutlass.const_expr(self.csf_inline):
            if csf_active:
                self.csf_reader.prefetch_column_bounds_smem(
                    down_sfb_rp.iterator,
                    expert_idx,
                    output_tile,
                    smem_base + Int32(self._csf_bounds_offset),
                    tid,
                    num_threads=32,
                    sync_warp_after=True,
                )

        for preload_slice in cutlass.range_constexpr(self.stages - 1):
            if Int32(preload_slice) < intermediate_tiles:
                self._stage_slice(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    smem_base,
                    tid,
                    source_m_tile,
                    m_half,
                    expert_idx,
                    output_tile,
                    Int32(preload_slice),
                    rows_capacity,
                    intermediate_tiles,
                    packed_output_tiles,
                    valid_rows,
                )
            cute.arch.cp_async_commit_group()

        csf_bases_packed = None
        if cutlass.const_expr(self.csf_inline):
            csf_r0_init = (
                (warp_idx * Int32(4) + (lane & Int32(1))) * Int32(8) + q
                if cutlass.const_expr(is_transposed)
                else warp_idx * Int32(32) + q
            )
            csf_bases_packed = Uint32(0)
            if csf_active:
                csf_bases_packed = self.csf_reader.load_lane_bases_packed(
                    down_sfb_rp.iterator,
                    expert_idx,
                    output_tile,
                    csf_r0_init,
                    row_stride=16 if is_transposed else 8,
                    n_fragments=n_fragments,
                )

        # Each warp owns tile_m x tile_n/4 and its tile_n/32 N8 fragments.
        facc = tuple(
            tuple(
                cute.make_rmem_tensor((4,), cutlass.Float32)
                for _nt in range(n_fragments)
            )
            for _blk in range(m_blocks)
        )
        for blk in cutlass.range_constexpr(m_blocks):
            for nt in cutlass.range_constexpr(n_fragments):
                facc[blk][nt].fill(0.0)
        sfb_reg = cute.make_rmem_tensor((n_fragments,), Uint32)
        sfb_reg.fill(Uint32(0))

        intermediate_slice = Int32(0)
        while intermediate_slice < intermediate_tiles:
            stage = intermediate_slice & Int32(self.stages - 1)
            a_base = smem_base + stage * Int32(self.a_stage_bytes)
            sfa_base = a_base + Int32(self.a_payload_bytes)
            b_base = (
                smem_base
                + Int32(self.b_storage_offset)
                + stage * Int32(self.b_stage_bytes)
            )
            sfb_base = (
                smem_base
                + Int32(self.sfb_storage_offset)
                + stage * Int32(self._csf_sfb_stage_bytes)
            )

            next_slice = intermediate_slice + Int32(self.stages - 1)
            if next_slice < intermediate_tiles:
                self._stage_slice(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    smem_base,
                    tid,
                    source_m_tile,
                    m_half,
                    expert_idx,
                    output_tile,
                    next_slice,
                    rows_capacity,
                    intermediate_tiles,
                    packed_output_tiles,
                    valid_rows,
                )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(self.stages - 1)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()
            if cutlass.const_expr(self.csf_inline):
                assert self.tile_n == 128 and self.num_warps == 4
                csf_r0_loop = (
                    (warp_idx * Int32(4) + (lane & Int32(1))) * Int32(8) + q
                    if cutlass.const_expr(is_transposed)
                    else warp_idx * Int32(32) + q
                )
                self.csf_reader.decode_compact_1bit_words(
                    down_sfb_rp.iterator,
                    sfb_base,
                    smem_base + Int32(self._csf_bounds_offset),
                    intermediate_slice,
                    csf_bases_packed,
                    csf_r0_loop,
                    sfb_reg,
                    row_stride=16 if is_transposed else 8,
                    n_fragments=n_fragments,
                    aligned_v4_codes=not is_transposed,
                    hoist_bounds=False,
                    warp_row_lo=warp_idx << Int32(5),
                    warp_rows=32,
                )
            elif cutlass.const_expr(not self.w4a8_trellis or self.trellis_scaled):
                for nt in cutlass.range_constexpr(n_fragments):
                    n8 = warp_idx * Int32(n_fragments) + Int32(nt)
                    if cutlass.const_expr(is_transposed):
                        n8 = warp_idx * Int32(4) + Int32(nt * 2) + (lane & Int32(1))
                    sfb_reg[nt] = ld_shared_u32(
                        sfb_base + ((n8 * Int32(8) + q) << Int32(2))
                    )
            asc = cute.make_rmem_tensor((m_blocks,), Uint32)
            for blk in cutlass.range_constexpr(m_blocks):
                if cutlass.const_expr(self.direct_routes):
                    asc[blk] = ld_shared_u32(sfa_base)
                elif cutlass.const_expr(transpose_grouped):
                    asc[blk] = ld_shared_u32(sfa_base + (q << Int32(2)))
                else:
                    sf_row = Int32(blk * 16) + q + ((lane & Int32(1)) << Int32(3))
                    asc[blk] = ld_shared_u32(sfa_base + (sf_row << Int32(2)))

            for kb in cutlass.range_constexpr(4):
                active_k = Int32(1)
                if cutlass.const_expr(
                    self.n64_repacked
                    and self.n64_tail
                    and not self.w4a8_trellis
                    and self.tile_m == 64
                    and kb >= 2
                ):
                    active_k = (intermediate_slice < intermediate_tiles - Int32(1)).to(
                        Int32
                    )
                if active_k != Int32(0):
                    u_phys = (Int32(kb * 2) + (c >> Int32(1))) ^ q
                    a_frag = cute.make_rmem_tensor((m_blocks, 4), Uint32)
                    for blk in cutlass.range_constexpr(m_blocks):
                        if cutlass.const_expr(self.direct_routes):
                            a0, a2 = ld_shared_v2_u32(
                                a_base + Int32(kb * 32) + c * Int32(8)
                            )
                            a1, a3 = a0, a2
                        else:
                            a_lo = (
                                a_base
                                + Int32(blk * 16 * self.tile_k)
                                + (q << Int32(7))
                                + (u_phys << Int32(4))
                                + ((c & Int32(1)) << Int32(3))
                            )
                            a0, a2 = ld_shared_v2_u32(a_lo)
                            if cutlass.const_expr(transpose_grouped):
                                a1, a3 = a0, a2
                            else:
                                a1, a3 = ld_shared_v2_u32(a_lo + Int32(8 * self.tile_k))
                        a_frag[blk, 0] = a0
                        a_frag[blk, 1] = a1
                        a_frag[blk, 2] = a2
                        a_frag[blk, 3] = a3

                    dn_b0 = cute.make_rmem_tensor((self.tile_n // 32,), Uint32)
                    dn_b1 = cute.make_rmem_tensor((self.tile_n // 32,), Uint32)
                    if cutlass.const_expr(self.w4a8_trellis):
                        for th in cutlass.range_constexpr(2):
                            tr_n16 = warp_idx * Int32(2) + Int32(th)
                            tr_b0 = (Int32(kb * 16) + tr_n16) * Int32(
                                self.trellis_tile_u32
                            )
                            d_lo0, d_lo1, d_hi0, d_hi1 = self._trellis_pair_words(
                                b_base,
                                lane,
                                tr_b0,
                                tr_b0 + Int32(8 * self.trellis_tile_u32),
                                tr_ia,
                                tr_ib,
                                tr_s2,
                                trellis_lut_addr,
                            )
                            dn_b0[th * 2] = d_lo0
                            dn_b1[th * 2] = d_lo1
                            dn_b0[th * 2 + 1] = d_hi0
                            dn_b1[th * 2 + 1] = d_hi1
                    else:
                        w0, w1, w2, w3 = ld_shared_v4_u32(
                            b_base
                            + (
                                ((Int32(kb * 4) + warp_idx) * Int32(32) + lane)
                                << Int32(4)
                            )
                        )
                        words = cute.make_rmem_tensor((4,), Uint32)
                        words[0] = w0
                        words[1] = w1
                        words[2] = w2
                        words[3] = w3
                        for nt in cutlass.range_constexpr(4):
                            wb0, wb1 = e2m1x8_to_qmma_e2m1x8(words[nt])
                            dn_b0[nt] = wb0
                            dn_b1[nt] = wb1
                    for nt in cutlass.range_constexpr(n_fragments):
                        b0 = dn_b0[nt]
                        b1 = dn_b1[nt]
                        if cutlass.const_expr(
                            self.transpose_direct or transpose_grouped
                        ):
                            b0 = dn_b0[nt * 2]
                            b1 = dn_b0[nt * 2 + 1]
                            b2 = dn_b1[nt * 2]
                            b3 = dn_b1[nt * 2 + 1]
                        sfb_word = Uint32(0x7F7F7F7F)
                        if cutlass.const_expr(
                            not self.w4a8_trellis or self.trellis_scaled
                        ):
                            sfb_word = sfb_reg[nt]
                        for blk in cutlass.range_constexpr(m_blocks):
                            fragment = facc[blk][nt]
                            if cutlass.const_expr(
                                self.transpose_direct or transpose_grouped
                            ):
                                d0, d1, d2, d3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                    fragment[0],
                                    fragment[1],
                                    fragment[2],
                                    fragment[3],
                                    b0,
                                    b1,
                                    b2,
                                    b3,
                                    a_frag[blk, 0],
                                    a_frag[blk, 2],
                                    sfb_word,
                                    asc[blk],
                                    bid_a=kb,
                                    bid_b=kb,
                                )
                            elif cutlass.const_expr(self.w4a8_trellis):
                                d0, d1, d2, d3 = mxfp8_mma_m16n8k32_f32_e4m3(
                                    fragment[0],
                                    fragment[1],
                                    fragment[2],
                                    fragment[3],
                                    a_frag[blk, 0],
                                    a_frag[blk, 1],
                                    a_frag[blk, 2],
                                    a_frag[blk, 3],
                                    b0,
                                    b1,
                                    asc[blk],
                                    sfb_word,
                                    bid_a=kb,
                                    bid_b=kb,
                                )
                            else:
                                d0, d1, d2, d3 = mxfp8_mma_m16n8k32_f32_e2m1(
                                    fragment[0],
                                    fragment[1],
                                    fragment[2],
                                    fragment[3],
                                    a_frag[blk, 0],
                                    a_frag[blk, 1],
                                    a_frag[blk, 2],
                                    a_frag[blk, 3],
                                    b0,
                                    b1,
                                    asc[blk],
                                    sfb_word,
                                    bid_a=kb,
                                    bid_b=kb,
                                )
                            fragment[0] = d0
                            fragment[1] = d1
                            fragment[2] = d2
                            fragment[3] = d3

            # No thread can recycle this parity until all four compute warps
            # have consumed it.
            cute.arch.sync_threads()
            intermediate_slice += Int32(1)

        scatter_n = Int32(scatter_output.shape[1])
        physical_row_base = source_m_tile * Int32(self.source_tile_m) + m_half * Int32(
            self.tile_m
        )
        down_scale = down_alpha[expert_idx].to(cutlass.Float32) * global_scale[
            0 if cutlass.const_expr(global_scale.shape[0] == 1) else expert_idx
        ].to(cutlass.Float32)
        if cutlass.const_expr(transpose_grouped):
            for nt in cutlass.range_constexpr(n_fragments):
                grouped_fragment = facc[0][nt]
                grouped_peer = (
                    cute.arch.shuffle_sync_bfly(grouped_fragment[0], offset=4),
                    cute.arch.shuffle_sync_bfly(grouped_fragment[1], offset=4),
                    cute.arch.shuffle_sync_bfly(grouped_fragment[2], offset=4),
                    cute.arch.shuffle_sync_bfly(grouped_fragment[3], offset=4),
                )
                if (q & Int32(1)) == Int32(0):
                    for row_part in cutlass.range_constexpr(2):
                        grouped_row = c * Int32(2) + Int32(row_part)
                        if grouped_row < valid_rows:
                            grouped_physical_row = physical_row_base + grouped_row
                            grouped_tok = token_map[grouped_physical_row].to(Int32)
                            grouped_scale = down_scale * token_weights[
                                grouped_physical_row
                            ].to(cutlass.Float32)
                            for half in cutlass.range_constexpr(2):
                                grouped_col = (
                                    output_tile * Int32(self.tile_n)
                                    + warp_idx * Int32(32)
                                    + Int32(nt * 16 + half * 8)
                                    + q
                                )
                                grouped_address = get_ptr_as_int64(
                                    scatter_output,
                                    Int64(grouped_tok) * Int64(scatter_n)
                                    + Int64(grouped_col),
                                )
                                grouped_first = (
                                    grouped_scale
                                    * grouped_fragment[half * 2 + row_part]
                                )
                                grouped_second = (
                                    grouped_scale * grouped_peer[half * 2 + row_part]
                                )
                                if cutlass.const_expr(self.deterministic_output):
                                    st_global_u32(
                                        grouped_address,
                                        pack_f32x2_to_bfloat2(
                                            grouped_first, grouped_second
                                        ),
                                    )
                                else:
                                    scatter_add_bf16x2(
                                        grouped_address, grouped_first, grouped_second
                                    )
            cute.arch.cp_async_wait_group(0)
            return
        if cutlass.const_expr(self.transpose_direct):
            # Preserve the per-route BF16 seam consumed by the fixed-order sum.
            if valid_rows > Int32(0) and c == Int32(0):
                scale = down_scale * token_weights[physical_row_base].to(
                    cutlass.Float32
                )
                for nt in cutlass.range_constexpr(n_fragments):
                    col = warp_idx * Int32(32) + Int32(nt * 16) + q
                    fragment = facc[0][nt]
                    route_sum[col] = cutlass.BFloat16(scale * fragment[0])
                    route_sum[col + Int32(8)] = cutlass.BFloat16(scale * fragment[2])
            cute.arch.cp_async_wait_group(0)
            return
        col_base = (
            output_tile * Int32(self.tile_n)
            + warp_idx * Int32(self.tile_n // 4)
            + (c << Int32(1))
        )
        for nt in cutlass.range_constexpr(n_fragments):
            col = col_base + Int32(nt * 8)
            for blk in cutlass.range_constexpr(m_blocks):
                fragment = facc[blk][nt]
                row_lo = Int32(blk * 16) + q
                row_hi = row_lo + Int32(8)
                if row_lo < valid_rows:
                    physical_row = physical_row_base + row_lo
                    tok = (
                        source_m_tile
                        if cutlass.const_expr(self.direct_routes)
                        else token_map[physical_row].to(Int32)
                    )
                    scale = down_scale * token_weights[physical_row].to(cutlass.Float32)
                    if cutlass.const_expr(self.fused_topk > 0):
                        local_col = (
                            warp_idx * Int32(self.tile_n // 4)
                            + (c << Int32(1))
                            + Int32(nt * 8)
                        )
                        route_sum[local_col] = cutlass.BFloat16(scale * fragment[0])
                        route_sum[local_col + Int32(1)] = cutlass.BFloat16(
                            scale * fragment[1]
                        )
                    elif cutlass.const_expr(self.deterministic_output):
                        # The routing front-end stores the token-major pair
                        # index in token_map for deterministic specializations.
                        # Each pair/output-column location has one producer, so
                        # phase 2 can write it exactly once; the caller then
                        # reduces routes in fixed top-k order.
                        st_global_u32(
                            get_ptr_as_int64(
                                scatter_output,
                                Int64(tok) * Int64(scatter_n) + Int64(col),
                            ),
                            pack_f32x2_to_bfloat2(
                                scale * fragment[0], scale * fragment[1]
                            ),
                        )
                    else:
                        scatter_add_bf16x2(
                            get_ptr_as_int64(
                                scatter_output,
                                Int64(tok) * Int64(scatter_n) + Int64(col),
                            ),
                            scale * fragment[0],
                            scale * fragment[1],
                        )
                if row_hi < valid_rows:
                    physical_row = physical_row_base + row_hi
                    tok = (
                        source_m_tile
                        if cutlass.const_expr(self.direct_routes)
                        else token_map[physical_row].to(Int32)
                    )
                    scale = down_scale * token_weights[physical_row].to(cutlass.Float32)
                    if cutlass.const_expr(self.deterministic_output):
                        st_global_u32(
                            get_ptr_as_int64(
                                scatter_output,
                                Int64(tok) * Int64(scatter_n) + Int64(col),
                            ),
                            pack_f32x2_to_bfloat2(
                                scale * fragment[2], scale * fragment[3]
                            ),
                        )
                    else:
                        scatter_add_bf16x2(
                            get_ptr_as_int64(
                                scatter_output,
                                Int64(tok) * Int64(scatter_n) + Int64(col),
                            ),
                            scale * fragment[2],
                            scale * fragment[3],
                        )

        # Drain guarded-empty tail groups before this persistent CTA reuses
        # shared staging storage for its next task.
        cute.arch.cp_async_wait_group(0)

    @cute.jit
    def _stage_slice_m128_tma(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        smem_base: Int32,
        a_base: Int32,
        sfa_base: Int32,
        b_base: Int32,
        sfb_base: Int32,
        tid: Int32,
        source_m_tile: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        k64_slice: Int32,
        k128_slice: Int32,
        k_half: Int32,
        stage: Int32,
        rows_capacity: Int32,
        words_per_row: Int32,
        physical_row_base: Int64,
        intermediate_tiles: Int32,
        packed_output_tiles: Int32,
        stage_m: cutlass.Constexpr[int],
        mbar_base=None,
        l2_policy=None,
        bounds_smem=None,
        k_half_const: cutlass.Constexpr = None,
        hoisted_down_b_ptr=None,
        hoisted_inter_a_ptr=None,
        hoisted_inter_sfa_ptr=None,
        hoisted_down_sfb_ptr=None,
        hoisted_csf_codes_base=None,
        tma_only: cutlass.Constexpr = False,
        sfb_only: cutlass.Constexpr = False,
        epi_tok_base=None,
        epi_wt_base=None,
        token_map=None,
        token_weights=None,
        epi_meta_tma: cutlass.Constexpr = False,
    ):
        sfb_tma_bytes = (
            64
            if self._use_tma_csf_codes
            else (self.sfb_stage_bytes if self._use_p2_tma_sfb else 0)
        )
        epi_tma_bytes = stage_m * 8 if epi_meta_tma else 0
        if cutlass.const_expr(not sfb_only) and tid == Int32(0):
            mbar_u32 = smem_base + Int32(self.mbar_offset) + stage * Int32(8)
            if cutlass.const_expr(k_half_const == 0):
                tx_bytes = Int32(
                    4096 + stage_m * 64 + stage_m * 4 + sfb_tma_bytes + epi_tma_bytes
                )
            elif cutlass.const_expr(k_half_const == 1):
                tx_bytes = Int32(4096 + stage_m * 64 + epi_tma_bytes)
            else:
                tx_bytes = (
                    Int32(
                        4096
                        + stage_m * 64
                        + stage_m * 4
                        + sfb_tma_bytes
                        + epi_tma_bytes
                    )
                    if k_half == Int32(0)
                    else Int32(4096 + stage_m * 64 + epi_tma_bytes)
                )
            cute.arch.mbarrier_arrive_and_expect_tx(mbar_base + stage, tx_bytes)
            if cutlass.const_expr(hoisted_inter_a_ptr is not None):
                a_src_ptr = hoisted_inter_a_ptr + (
                    Int64(k64_slice)
                    << Int64(11 if cutlass.const_expr(self.source_tile_m == 32) else 13)
                )
            else:
                tile_word_base = (
                    Int64(source_m_tile) * Int64(intermediate_tiles * Int32(2))
                    + Int64(k64_slice)
                ) * Int64(self.source_tile_m * 16)
                a_src_ptr = get_ptr_as_int64(intermediate_u32, tile_word_base)
            cp_async_bulk_g2s_mbar(
                a_base,
                a_src_ptr,
                Int32(stage_m * 64),
                mbar_u32,
            )
            if cutlass.const_expr(k_half_const != 1):
                if cutlass.const_expr(k_half_const == 0) or k_half == Int32(0):
                    if cutlass.const_expr(hoisted_inter_sfa_ptr is not None):
                        sfa_src_ptr = hoisted_inter_sfa_ptr + (
                            (Int64(k128_slice) * Int64(rows_capacity)) << Int64(2)
                        )
                    else:
                        sf_src = (
                            Int64(rows_capacity) * Int64(words_per_row)
                            + Int64(k128_slice) * Int64(rows_capacity)
                            + physical_row_base
                        )
                        sfa_src_ptr = get_ptr_as_int64(intermediate_u32, sf_src)
                    cp_async_bulk_g2s_mbar(
                        sfa_base,
                        sfa_src_ptr,
                        Int32(stage_m * 4),
                        mbar_u32,
                    )
            if cutlass.const_expr(self.n64_repacked):
                if cutlass.const_expr(hoisted_down_b_ptr is not None):
                    b_src_ptr = hoisted_down_b_ptr + (Int64(k64_slice) << Int64(12))
                else:
                    total_output_tiles = packed_output_tiles * Int32(2)
                    total_k32 = intermediate_tiles * Int32(4)
                    if cutlass.const_expr(self.n64_tail):
                        total_k32 -= Int32(2)
                    total_output_n = total_output_tiles * Int32(128)
                    expert_words = total_output_n * Int32(total_k32 * 4)
                    output_base = output_tile * Int32(128 * total_k32 * 4)
                    source_word = (
                        Int64(expert_idx) * Int64(expert_words)
                        + Int64(output_base)
                        + Int64(k128_slice * Int32(2048))
                        + Int64(k_half * Int32(1024))
                    )
                    b_src_ptr = get_ptr_as_int64(down_rp, source_word)
                cp_async_bulk_g2s_mbar_l2hint(
                    b_base,
                    b_src_ptr,
                    Int32(4096),
                    mbar_u32,
                    l2_policy,
                )
            else:
                if cutlass.const_expr(hoisted_down_b_ptr is not None):
                    b_src_ptr = hoisted_down_b_ptr + (Int64(k64_slice) << Int64(13))
                    cp_async_bulk_g2s_mbar_l2hint(
                        b_base,
                        b_src_ptr,
                        Int32(2048),
                        mbar_u32,
                        l2_policy,
                    )
                    cp_async_bulk_g2s_mbar_l2hint(
                        b_base + Int32(2048),
                        b_src_ptr + Int64(4096),
                        Int32(2048),
                        mbar_u32,
                        l2_policy,
                    )
                else:
                    n32_chunks = self.tile_n // 32
                    packed_tile = output_tile // Int32(256 // self.tile_n)
                    packed_n32 = (output_tile % Int32(256 // self.tile_n)) * Int32(
                        n32_chunks
                    )
                    b_tile = (
                        expert_idx * packed_output_tiles + packed_tile
                    ) * intermediate_tiles + k128_slice
                    b_word_base = Int64(b_tile) * Int64(4096)
                    src_word_k0 = (
                        b_word_base
                        + Int64(k_half * Int32(2048))
                        + Int64(packed_n32 * Int32(128))
                    )
                    cp_async_bulk_g2s_mbar_l2hint(
                        b_base,
                        get_ptr_as_int64(down_rp, src_word_k0),
                        Int32(2048),
                        mbar_u32,
                        l2_policy,
                    )
                    cp_async_bulk_g2s_mbar_l2hint(
                        b_base + Int32(2048),
                        get_ptr_as_int64(down_rp, src_word_k0 + Int64(1024)),
                        Int32(2048),
                        mbar_u32,
                        l2_policy,
                    )
            if cutlass.const_expr(self._use_tma_csf_codes and k_half_const != 1):
                if cutlass.const_expr(k_half_const == 0) or k_half == Int32(0):
                    self.csf_reader.stage_compact_1bit_codes_tma(
                        down_sfb_rp.iterator,
                        expert_idx,
                        sfb_base,
                        (Int32(0), output_tile, k128_slice),
                        mbar_u32,
                        half_idx=None,
                        l2_policy=l2_policy,
                        codes_base=hoisted_csf_codes_base,
                    )
            elif cutlass.const_expr(self._use_p2_tma_sfb and k_half_const != 1):
                if cutlass.const_expr(k_half_const == 0) or k_half == Int32(0):
                    if cutlass.const_expr(self.n64_repacked):
                        if cutlass.const_expr(hoisted_down_sfb_ptr is not None):
                            sfb_src_ptr = hoisted_down_sfb_ptr + (
                                Int64(k128_slice) << Int64(9)
                            )
                        else:
                            total_output_tiles = packed_output_tiles * Int32(2)
                            sfb_expert_words = (
                                total_output_tiles * Int32(128) * intermediate_tiles
                            )
                            sfb_output_words = (
                                output_tile * Int32(128) * intermediate_tiles
                            )
                            sfb_src_word = (
                                Int64(expert_idx) * Int64(sfb_expert_words)
                                + Int64(sfb_output_words)
                                + Int64(k128_slice * Int32(128))
                            )
                            sfb_src_ptr = get_ptr_as_int64(down_sfb_rp, sfb_src_word)
                    elif cutlass.const_expr(hoisted_down_sfb_ptr is not None):
                        sfb_src_ptr = hoisted_down_sfb_ptr + (
                            Int64(k128_slice) << Int64(10)
                        )
                    else:
                        n32_chunks = self.tile_n // 32
                        packed_tile = output_tile // Int32(256 // self.tile_n)
                        packed_n32 = (output_tile % Int32(256 // self.tile_n)) * Int32(
                            n32_chunks
                        )
                        b_tile = (
                            expert_idx * packed_output_tiles + packed_tile
                        ) * intermediate_tiles + k128_slice
                        sfb_src_word = Int64(b_tile) * Int64(256) + Int64(
                            packed_n32 * Int32(4 * 8)
                        )
                        sfb_src_ptr = get_ptr_as_int64(down_sfb_rp, sfb_src_word)
                    cp_async_bulk_g2s_mbar_l2hint(
                        sfb_base,
                        sfb_src_ptr,
                        Int32(self.sfb_stage_bytes),
                        mbar_u32,
                        l2_policy,
                    )
            if cutlass.const_expr(epi_meta_tma):
                cp_async_bulk_g2s_mbar(
                    epi_tok_base,
                    get_ptr_as_int64(token_map, physical_row_base),
                    Int32(stage_m * 4),
                    mbar_u32,
                )
                cp_async_bulk_g2s_mbar(
                    epi_wt_base,
                    get_ptr_as_int64(token_weights, physical_row_base),
                    Int32(stage_m * 4),
                    mbar_u32,
                )
        if cutlass.const_expr(
            not tma_only and not self._use_p2_tma_sfb and k_half_const != 1
        ):
            if cutlass.const_expr(k_half_const == 0) or k_half == Int32(0):
                if cutlass.const_expr(self.n64_repacked):
                    total_output_tiles = packed_output_tiles * Int32(2)
                    total_k32 = intermediate_tiles * Int32(4)
                    if cutlass.const_expr(self.n64_tail):
                        total_k32 -= Int32(2)
                    self._stage_n64_sfb(
                        down_sfb_rp,
                        sfb_base,
                        expert_idx,
                        output_tile,
                        k128_slice,
                        total_output_tiles,
                        total_k32,
                        tid,
                        bounds_smem=bounds_smem,
                        codes_base=hoisted_csf_codes_base,
                        exceptions_only=self._use_tma_csf_codes,
                    )
                elif cutlass.const_expr(self.csf_inline):
                    self._stage_n64_sfb(
                        down_sfb_rp,
                        sfb_base,
                        expert_idx,
                        output_tile,
                        k128_slice,
                        packed_output_tiles * Int32(2),
                        intermediate_tiles * Int32(4),
                        tid,
                        bounds_smem=bounds_smem,
                        codes_base=hoisted_csf_codes_base,
                        exceptions_only=self._use_tma_csf_codes,
                    )
                elif cutlass.const_expr(hoisted_down_sfb_ptr is not None):
                    if tid < Int32(((self.tile_n // 8) * 8) // 4):
                        cp_async4_shared_global(
                            sfb_base + (tid << Int32(4)),
                            hoisted_down_sfb_ptr
                            + (Int64(k128_slice) << Int64(10))
                            + Int64(tid << Int32(4)),
                        )
                else:
                    n32_chunks = self.tile_n // 32
                    packed_tile = output_tile // Int32(256 // self.tile_n)
                    packed_n32 = (output_tile % Int32(256 // self.tile_n)) * Int32(
                        n32_chunks
                    )
                    b_tile = (
                        expert_idx * packed_output_tiles + packed_tile
                    ) * intermediate_tiles + k128_slice
                    sfb_word_base = Int64(b_tile) * Int64(256)
                    if tid < Int32(((self.tile_n // 8) * 8) // 4):
                        src_word = sfb_word_base + Int64(
                            packed_n32 * Int32(4 * 8) + tid * 4
                        )
                        cp_async4_shared_global(
                            sfb_base + (tid << Int32(4)),
                            get_ptr_as_int64(down_sfb_rp, src_word),
                        )

    @cute.jit
    def _stage_slice_m128(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        source_m_tile: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        k64_slice: Int32,
        stage: Int32,
        rows_capacity: Int32,
        intermediate_tiles: Int32,
        packed_output_tiles: Int32,
        stage_m: cutlass.Constexpr[int],
        mbar_base=None,
        l2_policy=None,
        bounds_smem=None,
        k_half_const: cutlass.Constexpr = None,
        hoisted_down_b_ptr=None,
        hoisted_inter_a_ptr=None,
        hoisted_inter_sfa_ptr=None,
        hoisted_down_sfb_ptr=None,
        hoisted_csf_codes_base=None,
        tma_only: cutlass.Constexpr = False,
        sfb_only: cutlass.Constexpr = False,
        epi_tok_base=None,
        epi_wt_base=None,
        token_map=None,
        token_weights=None,
        epi_meta_tma: cutlass.Constexpr = False,
    ):
        a_base = smem_base + stage * Int32(self.a_stage_bytes)
        sfa_base = a_base + Int32(self.a_payload_bytes)
        b_base = (
            smem_base + Int32(self.b_storage_offset) + stage * Int32(self.b_stage_bytes)
        )
        sfb_base = (
            smem_base
            + Int32(self.sfb_storage_offset)
            + stage * Int32(self._csf_sfb_stage_bytes)
        )
        words_per_row = intermediate_tiles * Int32(32)
        physical_row_base = Int64(source_m_tile) * Int64(self.source_tile_m)
        k128_slice = k64_slice >> Int32(1)
        k_half = (
            Int32(k_half_const)
            if cutlass.const_expr(k_half_const is not None)
            else (k64_slice & Int32(1))
        )

        if cutlass.const_expr(self.tma_intermediate):
            # PF30.9-2B + W32-1B: Fold 1D TMA bulk copies for pre-swizzled
            # K64-tile-major A and contiguous sfa into B's mbarrier. Under
            # icache_opt, rows_capacity % 128 == 0 is compile-time const_expr,
            # pruning the 14x duplicated dead LDGSTS fallback (~45 KiB).
            if cutlass.const_expr(self.icache_opt):
                self._stage_slice_m128_tma(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    smem_base,
                    a_base,
                    sfa_base,
                    b_base,
                    sfb_base,
                    tid,
                    source_m_tile,
                    expert_idx,
                    output_tile,
                    k64_slice,
                    k128_slice,
                    k_half,
                    stage,
                    rows_capacity,
                    words_per_row,
                    physical_row_base,
                    intermediate_tiles,
                    packed_output_tiles,
                    stage_m,
                    mbar_base=mbar_base,
                    l2_policy=l2_policy,
                    bounds_smem=bounds_smem,
                    k_half_const=k_half_const,
                    hoisted_down_b_ptr=hoisted_down_b_ptr,
                    hoisted_inter_a_ptr=hoisted_inter_a_ptr,
                    hoisted_inter_sfa_ptr=hoisted_inter_sfa_ptr,
                    hoisted_down_sfb_ptr=hoisted_down_sfb_ptr,
                    hoisted_csf_codes_base=hoisted_csf_codes_base,
                    tma_only=tma_only,
                    sfb_only=sfb_only,
                    epi_tok_base=epi_tok_base,
                    epi_wt_base=epi_wt_base,
                    token_map=token_map,
                    token_weights=token_weights,
                    epi_meta_tma=epi_meta_tma,
                )
            elif (rows_capacity & Int32(self.source_tile_m - 1)) == Int32(0):
                self._stage_slice_m128_tma(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    smem_base,
                    a_base,
                    sfa_base,
                    b_base,
                    sfb_base,
                    tid,
                    source_m_tile,
                    expert_idx,
                    output_tile,
                    k64_slice,
                    k128_slice,
                    k_half,
                    stage,
                    rows_capacity,
                    words_per_row,
                    physical_row_base,
                    intermediate_tiles,
                    packed_output_tiles,
                    stage_m,
                    mbar_base=mbar_base,
                    l2_policy=l2_policy,
                    bounds_smem=bounds_smem,
                    k_half_const=k_half_const,
                    hoisted_down_b_ptr=hoisted_down_b_ptr,
                    hoisted_inter_a_ptr=hoisted_inter_a_ptr,
                    hoisted_inter_sfa_ptr=hoisted_inter_sfa_ptr,
                    hoisted_down_sfb_ptr=hoisted_down_sfb_ptr,
                    hoisted_csf_codes_base=hoisted_csf_codes_base,
                    tma_only=tma_only,
                    sfb_only=sfb_only,
                    epi_tok_base=epi_tok_base,
                    epi_wt_base=epi_wt_base,
                    token_map=token_map,
                    token_weights=token_weights,
                    epi_meta_tma=epi_meta_tma,
                )
            else:
                for i in cutlass.range_constexpr(
                    (stage_m * 4 + self.threads_per_cta - 1) // self.threads_per_cta
                ):
                    idx = tid + Int32(i * self.threads_per_cta)
                    if idx < Int32(stage_m * 4):
                        row = idx >> Int32(2)
                        vec = idx & Int32(3)
                        physical_vec = vec ^ ((row >> Int32(1)) & Int32(3))
                        src_word = (
                            (physical_row_base + Int64(row)) * Int64(words_per_row)
                            + Int64(k64_slice * Int32(16))
                            + Int64(vec << Int32(2))
                        )
                        cp_async4_shared_global(
                            a_base + row * Int32(64) + (physical_vec << Int32(4)),
                            get_ptr_as_int64(intermediate_u32, src_word),
                        )
                if cutlass.const_expr(k_half_const != 1):
                    if (
                        cutlass.const_expr(k_half_const == 0) or k_half == Int32(0)
                    ) and tid < Int32(stage_m):
                        sf_src = (
                            Int64(rows_capacity) * Int64(words_per_row)
                            + Int64(k128_slice) * Int64(rows_capacity)
                            + physical_row_base
                            + Int64(tid)
                        )
                        cp_async_u32_shared_global(
                            sfa_base + (tid << Int32(2)),
                            get_ptr_as_int64(intermediate_u32, sf_src),
                        )
                if cutlass.const_expr(self.n64_repacked):
                    total_output_tiles = packed_output_tiles * Int32(2)
                    total_k32 = intermediate_tiles * Int32(4)
                    if cutlass.const_expr(self.n64_tail):
                        total_k32 -= Int32(2)
                    total_output_n = total_output_tiles * Int32(128)
                    expert_words = total_output_n * Int32(total_k32 * 4)
                    output_base = output_tile * Int32(128 * total_k32 * 4)
                    if tid == Int32(0):
                        source_word = (
                            Int64(expert_idx) * Int64(expert_words)
                            + Int64(output_base)
                            + Int64(k128_slice * Int32(2048))
                            + Int64(k_half * Int32(1024))
                        )
                        mbar_u32 = (
                            smem_base + Int32(self.mbar_offset) + stage * Int32(8)
                        )
                        sfb_tx_b = self.sfb_stage_bytes if self._use_p2_tma_sfb else 0
                        if cutlass.const_expr(sfb_tx_b > 0 and k_half_const == 0):
                            tx_b_fb = Int32(4096 + sfb_tx_b)
                        elif cutlass.const_expr(sfb_tx_b == 0 or k_half_const == 1):
                            tx_b_fb = Int32(4096)
                        else:
                            tx_b_fb = (
                                Int32(4096 + sfb_tx_b)
                                if k_half == Int32(0)
                                else Int32(4096)
                            )
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            mbar_base + stage, tx_b_fb
                        )
                        cp_async_bulk_g2s_mbar_l2hint(
                            b_base,
                            get_ptr_as_int64(down_rp, source_word),
                            Int32(4096),
                            mbar_u32,
                            l2_policy,
                        )
                        if cutlass.const_expr(
                            self._use_p2_tma_sfb and k_half_const != 1
                        ):
                            if cutlass.const_expr(k_half_const == 0) or k_half == Int32(
                                0
                            ):
                                sfb_expert_words = total_output_n * intermediate_tiles
                                sfb_output_words = (
                                    output_tile * Int32(128) * intermediate_tiles
                                )
                                sfb_src_word = (
                                    Int64(expert_idx) * Int64(sfb_expert_words)
                                    + Int64(sfb_output_words)
                                    + Int64(k128_slice * Int32(128))
                                )
                                cp_async_bulk_g2s_mbar_l2hint(
                                    sfb_base,
                                    get_ptr_as_int64(down_sfb_rp, sfb_src_word),
                                    Int32(self.sfb_stage_bytes),
                                    mbar_u32,
                                    l2_policy,
                                )
                    if cutlass.const_expr(
                        not self._use_p2_tma_sfb and k_half_const != 1
                    ):
                        if cutlass.const_expr(k_half_const == 0) or k_half == Int32(0):
                            self._stage_n64_sfb(
                                down_sfb_rp,
                                sfb_base,
                                expert_idx,
                                output_tile,
                                k128_slice,
                                total_output_tiles,
                                total_k32,
                                tid,
                                bounds_smem=bounds_smem,
                            )
                else:
                    n32_chunks = self.tile_n // 32
                    packed_tile = output_tile // Int32(256 // self.tile_n)
                    packed_n32 = (output_tile % Int32(256 // self.tile_n)) * Int32(
                        n32_chunks
                    )
                    b_tile = (
                        expert_idx * packed_output_tiles + packed_tile
                    ) * intermediate_tiles + k128_slice
                    b_word_base = Int64(b_tile) * Int64(4096)
                    if tid == Int32(0):
                        src_word_k0 = (
                            b_word_base
                            + Int64(k_half * Int32(2048))
                            + Int64(packed_n32 * Int32(128))
                        )
                        mbar_u32 = (
                            smem_base + Int32(self.mbar_offset) + stage * Int32(8)
                        )
                        sfb_tx_b = self.sfb_stage_bytes if self._use_p2_tma_sfb else 0
                        if cutlass.const_expr(sfb_tx_b > 0 and k_half_const == 0):
                            tx_b_fb = Int32(4096 + sfb_tx_b)
                        elif cutlass.const_expr(sfb_tx_b == 0 or k_half_const == 1):
                            tx_b_fb = Int32(4096)
                        else:
                            tx_b_fb = (
                                Int32(4096 + sfb_tx_b)
                                if k_half == Int32(0)
                                else Int32(4096)
                            )
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            mbar_base + stage, tx_b_fb
                        )
                        cp_async_bulk_g2s_mbar_l2hint(
                            b_base,
                            get_ptr_as_int64(down_rp, src_word_k0),
                            Int32(2048),
                            mbar_u32,
                            l2_policy,
                        )
                        cp_async_bulk_g2s_mbar_l2hint(
                            b_base + Int32(2048),
                            get_ptr_as_int64(down_rp, src_word_k0 + Int64(1024)),
                            Int32(2048),
                            mbar_u32,
                            l2_policy,
                        )
                        if cutlass.const_expr(
                            self._use_p2_tma_sfb and k_half_const != 1
                        ):
                            if cutlass.const_expr(k_half_const == 0) or k_half == Int32(
                                0
                            ):
                                sfb_src_word = Int64(b_tile) * Int64(256) + Int64(
                                    packed_n32 * Int32(4 * 8)
                                )
                                cp_async_bulk_g2s_mbar_l2hint(
                                    sfb_base,
                                    get_ptr_as_int64(down_sfb_rp, sfb_src_word),
                                    Int32(self.sfb_stage_bytes),
                                    mbar_u32,
                                    l2_policy,
                                )
                    if cutlass.const_expr(
                        not self._use_p2_tma_sfb and k_half_const != 1
                    ):
                        if cutlass.const_expr(k_half_const == 0) or k_half == Int32(0):
                            if cutlass.const_expr(self.csf_inline):
                                self._stage_n64_sfb(
                                    down_sfb_rp,
                                    sfb_base,
                                    expert_idx,
                                    output_tile,
                                    k128_slice,
                                    packed_output_tiles * Int32(2),
                                    intermediate_tiles * Int32(4),
                                    tid,
                                    bounds_smem=bounds_smem,
                                )
                            else:
                                sfb_word_base = Int64(b_tile) * Int64(256)
                                if tid < Int32(((self.tile_n // 8) * 8) // 4):
                                    src_word = sfb_word_base + Int64(
                                        packed_n32 * Int32(4 * 8) + tid * 4
                                    )
                                    cp_async4_shared_global(
                                        sfb_base + (tid << Int32(4)),
                                        get_ptr_as_int64(down_sfb_rp, src_word),
                                    )
        else:
            for i in cutlass.range_constexpr(
                (stage_m * 4 + self.threads_per_cta - 1) // self.threads_per_cta
            ):
                idx = tid + Int32(i * self.threads_per_cta)
                if idx < Int32(stage_m * 4):
                    row = idx >> Int32(2)
                    vec = idx & Int32(3)
                    physical_vec = vec ^ ((row >> Int32(1)) & Int32(3))
                    src_word = (
                        (physical_row_base + Int64(row)) * Int64(words_per_row)
                        + Int64(k64_slice * Int32(16))
                        + Int64(vec << Int32(2))
                    )
                    cp_async4_shared_global(
                        a_base + row * Int32(64) + (physical_vec << Int32(4)),
                        get_ptr_as_int64(intermediate_u32, src_word),
                    )

            if cutlass.const_expr(k_half_const != 1):
                if (
                    cutlass.const_expr(k_half_const == 0) or k_half == Int32(0)
                ) and tid < Int32(stage_m):
                    sf_src = (
                        Int64(rows_capacity) * Int64(words_per_row)
                        + Int64(k128_slice) * Int64(rows_capacity)
                        + physical_row_base
                        + Int64(tid)
                    )
                    cp_async_u32_shared_global(
                        sfa_base + (tid << Int32(2)),
                        get_ptr_as_int64(intermediate_u32, sf_src),
                    )

            if cutlass.const_expr(self.n64_repacked):
                total_output_tiles = packed_output_tiles * Int32(2)
                total_k32 = intermediate_tiles * Int32(4)
                if cutlass.const_expr(self.n64_tail):
                    total_k32 -= Int32(2)
                total_output_n = total_output_tiles * Int32(128)
                expert_words = total_output_n * Int32(total_k32 * 4)
                output_base = output_tile * Int32(128 * total_k32 * 4)
                if cutlass.const_expr(self.use_tma_b):
                    sfb_tma_b = (
                        64
                        if self._use_tma_csf_codes
                        else (self.sfb_stage_bytes if self._use_p2_tma_sfb else 0)
                    )
                    if tid == Int32(0):
                        if cutlass.const_expr(hoisted_down_b_ptr is not None):
                            b_src_ptr = hoisted_down_b_ptr + (
                                Int64(k64_slice) << Int64(12)
                            )
                        else:
                            source_word = (
                                Int64(expert_idx) * Int64(expert_words)
                                + Int64(output_base)
                                + Int64(k128_slice * Int32(2048))
                                + Int64(k_half * Int32(1024))
                            )
                            b_src_ptr = get_ptr_as_int64(down_rp, source_word)
                        mbar_u32 = (
                            smem_base + Int32(self.mbar_offset) + stage * Int32(8)
                        )
                        if cutlass.const_expr(sfb_tma_b > 0 and k_half_const == 0):
                            tx_b = Int32(4096 + sfb_tma_b)
                        elif cutlass.const_expr(sfb_tma_b == 0 or k_half_const == 1):
                            tx_b = Int32(4096)
                        else:
                            tx_b = (
                                Int32(4096 + sfb_tma_b)
                                if k_half == Int32(0)
                                else Int32(4096)
                            )
                        cute.arch.mbarrier_arrive_and_expect_tx(mbar_base + stage, tx_b)
                        cp_async_bulk_g2s_mbar_l2hint(
                            b_base,
                            b_src_ptr,
                            Int32(4096),
                            mbar_u32,
                            l2_policy,
                        )
                        if cutlass.const_expr(
                            self._use_tma_csf_codes and k_half_const != 1
                        ):
                            if cutlass.const_expr(k_half_const == 0) or k_half == Int32(
                                0
                            ):
                                self.csf_reader.stage_compact_1bit_codes_tma(
                                    down_sfb_rp.iterator,
                                    expert_idx,
                                    sfb_base,
                                    (Int32(0), output_tile, k128_slice),
                                    mbar_u32,
                                    half_idx=None,
                                    l2_policy=l2_policy,
                                    codes_base=hoisted_csf_codes_base,
                                )
                        elif cutlass.const_expr(
                            self._use_p2_tma_sfb and k_half_const != 1
                        ):
                            if cutlass.const_expr(k_half_const == 0) or k_half == Int32(
                                0
                            ):
                                if cutlass.const_expr(hoisted_down_sfb_ptr is not None):
                                    sfb_src_ptr = hoisted_down_sfb_ptr + (
                                        Int64(k128_slice) << Int64(9)
                                    )
                                else:
                                    sfb_expert_words = (
                                        total_output_n * intermediate_tiles
                                    )
                                    sfb_output_words = (
                                        output_tile * Int32(128) * intermediate_tiles
                                    )
                                    sfb_src_word = (
                                        Int64(expert_idx) * Int64(sfb_expert_words)
                                        + Int64(sfb_output_words)
                                        + Int64(k128_slice * Int32(128))
                                    )
                                    sfb_src_ptr = get_ptr_as_int64(
                                        down_sfb_rp, sfb_src_word
                                    )
                                cp_async_bulk_g2s_mbar_l2hint(
                                    sfb_base,
                                    sfb_src_ptr,
                                    Int32(self.sfb_stage_bytes),
                                    mbar_u32,
                                    l2_policy,
                                )
                else:
                    for i in cutlass.range_constexpr(
                        (2 * 4 * 32 + self.threads_per_cta - 1) // self.threads_per_cta
                    ):
                        idx = tid + Int32(i * self.threads_per_cta)
                        if idx < Int32(2 * 4 * 32):
                            lane = idx & Int32(31)
                            tmp = idx >> Int32(5)
                            n32 = tmp & Int32(3)
                            kb = tmp >> Int32(2)
                            source_kb = k_half * Int32(2) + kb
                            dst_addr = b_base + (idx << Int32(4))
                            source_word = (
                                Int64(expert_idx) * Int64(expert_words)
                                + Int64(output_base)
                                + Int64(k128_slice * Int32(2048))
                                + Int64(source_kb * Int32(512))
                                + Int64(n32 * Int32(128))
                                + Int64(lane * Int32(4))
                            )
                            cp_async4_shared_global(
                                dst_addr,
                                get_ptr_as_int64(down_rp, source_word),
                            )
                if cutlass.const_expr(not self._use_p2_tma_sfb and k_half_const != 1):
                    if cutlass.const_expr(k_half_const == 0) or k_half == Int32(0):
                        self._stage_n64_sfb(
                            down_sfb_rp,
                            sfb_base,
                            expert_idx,
                            output_tile,
                            k128_slice,
                            total_output_tiles,
                            total_k32,
                            tid,
                            bounds_smem=bounds_smem,
                            codes_base=hoisted_csf_codes_base,
                            exceptions_only=self._use_tma_csf_codes,
                        )
            else:
                n32_chunks = self.tile_n // 32
                packed_tile = output_tile // Int32(256 // self.tile_n)
                packed_n32 = (output_tile % Int32(256 // self.tile_n)) * Int32(
                    n32_chunks
                )
                b_tile = (
                    expert_idx * packed_output_tiles + packed_tile
                ) * intermediate_tiles + k128_slice
                b_word_base = Int64(b_tile) * Int64(4096)
                if cutlass.const_expr(self.use_tma_b):
                    # tile_n == 128 (4 adjacent N32 chunks): each kb in {0, 1} spans
                    # 4 * 32 * 16 B == 2048 B contiguously in both gmem and smem,
                    # with a 1024-word (4096 B) stride between kb=0 and kb=1.
                    assert self.tile_n == 128
                    sfb_tma_b = (
                        64
                        if self._use_tma_csf_codes
                        else (self.sfb_stage_bytes if self._use_p2_tma_sfb else 0)
                    )
                    if tid == Int32(0):
                        mbar_u32 = (
                            smem_base + Int32(self.mbar_offset) + stage * Int32(8)
                        )
                        if cutlass.const_expr(sfb_tma_b > 0 and k_half_const == 0):
                            tx_b = Int32(4096 + sfb_tma_b)
                        elif cutlass.const_expr(sfb_tma_b == 0 or k_half_const == 1):
                            tx_b = Int32(4096)
                        else:
                            tx_b = (
                                Int32(4096 + sfb_tma_b)
                                if k_half == Int32(0)
                                else Int32(4096)
                            )
                        cute.arch.mbarrier_arrive_and_expect_tx(mbar_base + stage, tx_b)
                        if cutlass.const_expr(hoisted_down_b_ptr is not None):
                            b_src_ptr = hoisted_down_b_ptr + (
                                Int64(k64_slice) << Int64(13)
                            )
                            cp_async_bulk_g2s_mbar_l2hint(
                                b_base,
                                b_src_ptr,
                                Int32(2048),
                                mbar_u32,
                                l2_policy,
                            )
                            cp_async_bulk_g2s_mbar_l2hint(
                                b_base + Int32(2048),
                                b_src_ptr + Int64(4096),
                                Int32(2048),
                                mbar_u32,
                                l2_policy,
                            )
                        else:
                            src_word_k0 = (
                                b_word_base
                                + Int64(k_half * Int32(2048))
                                + Int64(packed_n32 * Int32(128))
                            )
                            cp_async_bulk_g2s_mbar_l2hint(
                                b_base,
                                get_ptr_as_int64(down_rp, src_word_k0),
                                Int32(2048),
                                mbar_u32,
                                l2_policy,
                            )
                            cp_async_bulk_g2s_mbar_l2hint(
                                b_base + Int32(2048),
                                get_ptr_as_int64(down_rp, src_word_k0 + Int64(1024)),
                                Int32(2048),
                                mbar_u32,
                                l2_policy,
                            )
                        if cutlass.const_expr(
                            self._use_tma_csf_codes and k_half_const != 1
                        ):
                            if cutlass.const_expr(k_half_const == 0) or k_half == Int32(
                                0
                            ):
                                self.csf_reader.stage_compact_1bit_codes_tma(
                                    down_sfb_rp.iterator,
                                    expert_idx,
                                    sfb_base,
                                    (Int32(0), output_tile, k128_slice),
                                    mbar_u32,
                                    half_idx=None,
                                    l2_policy=l2_policy,
                                    codes_base=hoisted_csf_codes_base,
                                )
                        elif cutlass.const_expr(
                            self._use_p2_tma_sfb and k_half_const != 1
                        ):
                            if cutlass.const_expr(k_half_const == 0) or k_half == Int32(
                                0
                            ):
                                if cutlass.const_expr(hoisted_down_sfb_ptr is not None):
                                    sfb_src_ptr = hoisted_down_sfb_ptr + (
                                        Int64(k128_slice) << Int64(10)
                                    )
                                else:
                                    sfb_src_word = Int64(b_tile) * Int64(256) + Int64(
                                        packed_n32 * Int32(4 * 8)
                                    )
                                    sfb_src_ptr = get_ptr_as_int64(
                                        down_sfb_rp, sfb_src_word
                                    )
                                cp_async_bulk_g2s_mbar_l2hint(
                                    sfb_base,
                                    sfb_src_ptr,
                                    Int32(self.sfb_stage_bytes),
                                    mbar_u32,
                                    l2_policy,
                                )
                else:
                    for i in cutlass.range_constexpr(
                        (2 * n32_chunks * 32 + self.threads_per_cta - 1)
                        // self.threads_per_cta
                    ):
                        idx = tid + Int32(i * self.threads_per_cta)
                        if idx < Int32(2 * n32_chunks * 32):
                            lane = idx & Int32(31)
                            kc = idx >> Int32(5)
                            chunk = kc % Int32(n32_chunks)
                            kb = kc // Int32(n32_chunks)
                            source_kb = k_half * Int32(2) + kb
                            src_word = (
                                b_word_base
                                + Int64(source_kb * 8 * 32 * 4)
                                + Int64((packed_n32 + chunk) * Int32(32 * 4))
                                + Int64(lane * Int32(4))
                            )
                            cp_async4_shared_global(
                                b_base + (idx << Int32(4)),
                                get_ptr_as_int64(down_rp, src_word),
                            )
                if cutlass.const_expr(not self._use_p2_tma_sfb and k_half_const != 1):
                    if cutlass.const_expr(k_half_const == 0) or k_half == Int32(0):
                        if cutlass.const_expr(self.csf_inline):
                            self._stage_n64_sfb(
                                down_sfb_rp,
                                sfb_base,
                                expert_idx,
                                output_tile,
                                k128_slice,
                                packed_output_tiles * Int32(2),
                                intermediate_tiles * Int32(4),
                                tid,
                                bounds_smem=bounds_smem,
                                codes_base=hoisted_csf_codes_base,
                                exceptions_only=self._use_tma_csf_codes,
                            )
                        else:
                            sfb_word_base = Int64(b_tile) * Int64(256)
                            if tid < Int32(((self.tile_n // 8) * 8) // 4):
                                src_word = sfb_word_base + Int64(
                                    packed_n32 * Int32(4 * 8) + tid * 4
                                )
                                cp_async4_shared_global(
                                    sfb_base + (tid << Int32(4)),
                                    get_ptr_as_int64(down_sfb_rp, src_word),
                                )

    @cute.jit
    def _run_task_m128(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        scatter_output: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        down_alpha: cute.Tensor,
        global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        source_m_tile: Int32,
        m_half: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        valid_rows: Int32,
        rows_capacity: Int32,
        intermediate_tiles: Int32,
        packed_output_tiles: Int32,
        route_sum: cute.Tensor,
        compute_m: cutlass.Constexpr[int],
        mbar_base=None,
        l2_policy=None,
        mbar_stage: Int32 = Int32(0),
        mbar_phase: Int32 = Int32(0),
        skip_global_epilogue: cutlass.Constexpr = False,
        preloaded_sfb_bases=None,
        preloaded_down_scale=None,
    ):
        del m_half, trellis_lut, route_sum
        lane = tid & Int32(31)
        q = lane >> Int32(2)
        c = lane & Int32(3)
        ldm_off_k0 = Int32(0)
        b_src_lane_lo = Int32(0)
        b_prmt_sel = Int32(0)
        if cutlass.const_expr(self.ldmatrix_fused_mma):
            # Bank-conflict-free ldmatrix.m8n8.x4 offset for A (64B row stride,
            # phys_vec = vec ^ ((row >> 1) & 3)); kb=1 flips bit 5 (^ 32).
            # B words are realigned from [8c..8c+3, 8c+4..8c+7] to canonical
            # [4c..4c+3, 16+4c..16+4c+3] via two broadcast LDS.128 + byte_perm.
            ldm_mat = lane >> Int32(3)
            ldm_row = (lane & Int32(7)) + ((ldm_mat & Int32(1)) << Int32(3))
            ldm_vec_k0 = (ldm_mat >> Int32(1)) ^ ((ldm_row >> Int32(1)) & Int32(3))
            ldm_off_k0 = (ldm_row << Int32(6)) + (ldm_vec_k0 << Int32(4))
            b_src_lane_lo = (q << Int32(2)) | (c >> Int32(1))
            b_prmt_sel = Int32(0x5410) + ((c & Int32(1)) * Int32(0x2222))

        total_k64 = intermediate_tiles * Int32(2)
        if cutlass.const_expr(self.n64_repacked and self.n64_tail):
            total_k64 -= Int32(1)

        physical_row_base = source_m_tile * Int32(self.source_tile_m)
        preload_epi_meta = cutlass.const_expr(
            token_map.element_type == cutlass.Int32
            and token_weights.element_type == cutlass.Float32
        )
        epi_tok_base = (
            smem_base + Int32(self.epi_meta_offset)
            if cutlass.const_expr(preload_epi_meta)
            else smem_base
            + Int32((self.tile_m if self.icache_opt else compute_m) * 272)
        )
        epi_wt_base = epi_tok_base + Int32(
            self.tile_m * 4
            if cutlass.const_expr(preload_epi_meta or self.icache_opt)
            else compute_m * 4
        )

        sfb_bounds_smem = (
            smem_base + Int32(self._csf_bounds_offset)
            if cutlass.const_expr(self.csf_inline)
            else None
        )
        if cutlass.const_expr(
            not self.p2_prologue_overlap
            and self.csf_inline
            and preloaded_sfb_bases is None
        ):
            self.csf_reader.prefetch_column_bounds_smem(
                down_sfb_rp.iterator,
                expert_idx,
                output_tile,
                sfb_bounds_smem,
                tid,
                num_threads=32,
                sync_warp_after=True,
            )

        hoisted_down_b_ptr = None
        hoisted_inter_a_ptr = None
        hoisted_inter_sfa_ptr = None
        hoisted_down_sfb_ptr = None
        if cutlass.const_expr(self.icache_v2 and self.use_tma_b):
            if cutlass.const_expr(self.tma_intermediate):
                hoisted_inter_a_ptr = get_ptr_as_int64(
                    intermediate_u32,
                    Int64(source_m_tile)
                    * Int64(intermediate_tiles * Int32(2))
                    * Int64(self.source_tile_m * 16),
                )
                hoisted_inter_sfa_ptr = get_ptr_as_int64(
                    intermediate_u32,
                    Int64(rows_capacity) * Int64(intermediate_tiles * Int32(32))
                    + Int64(physical_row_base),
                )
            if cutlass.const_expr(self.n64_repacked):
                tot_out_h = packed_output_tiles * Int32(2)
                tot_k32_h = intermediate_tiles * Int32(4)
                if cutlass.const_expr(self.n64_tail):
                    tot_k32_h -= Int32(2)
                exp_w_h = tot_out_h * Int32(128) * Int32(tot_k32_h * 4)
                out_b_h = output_tile * Int32(128 * tot_k32_h * 4)
                hoisted_down_b_ptr = get_ptr_as_int64(
                    down_rp, Int64(expert_idx) * Int64(exp_w_h) + Int64(out_b_h)
                )
                if cutlass.const_expr(self._use_p2_tma_sfb):
                    sfb_exp_w_h = tot_out_h * Int32(128) * intermediate_tiles
                    sfb_out_b_h = output_tile * Int32(128) * intermediate_tiles
                    hoisted_down_sfb_ptr = get_ptr_as_int64(
                        down_sfb_rp,
                        Int64(expert_idx) * Int64(sfb_exp_w_h) + Int64(sfb_out_b_h),
                    )
            else:
                n32_ch_h = self.tile_n // 32
                pt_h = output_tile // Int32(256 // self.tile_n)
                pn32_h = (output_tile % Int32(256 // self.tile_n)) * Int32(n32_ch_h)
                b_t0_h = (expert_idx * packed_output_tiles + pt_h) * intermediate_tiles
                hoisted_down_b_ptr = get_ptr_as_int64(
                    down_rp,
                    Int64(b_t0_h) * Int64(4096) + Int64(pn32_h * Int32(128)),
                )
                if cutlass.const_expr(not self.csf_inline):
                    hoisted_down_sfb_ptr = get_ptr_as_int64(
                        down_sfb_rp,
                        Int64(b_t0_h) * Int64(256) + Int64(pn32_h * Int32(32)),
                    )
        hoisted_csf_codes_base = None
        if cutlass.const_expr(
            self.csf_inline and (self.icache_v2 or self._use_tma_csf_codes)
        ):
            hoisted_csf_codes_base = self.csf_reader.compact_1bit_codes_base(
                down_sfb_rp.iterator, expert_idx, output_tile
            )

        preload_slices = (
            2
            if cutlass.const_expr(self.source_tile_m == 32 and self.stages == 3)
            else (self.stages - 2 if self.stages >= 3 else self.stages - 1)
        )
        no_tail_barrier = (self.stages - preload_slices) >= 2
        use_k128_bid = (
            self.k128_bid
            and compute_m >= self.k128_bid_min_m
            and not (self.n64_repacked and self.n64_tail)
        )
        prune_k1_sync = bool(
            self.p2_prune_k1_sync and use_k128_bid and preload_slices == 1
        )
        tma_all_inputs = bool(
            self._use_p2_tma_sfb and self.tma_intermediate and self.icache_opt
        )
        tma_epi_meta = bool(tma_all_inputs and preload_epi_meta)
        stage = mbar_stage
        stage_phase = mbar_phase
        preload_stage = stage
        prolog_down_scale = None
        if cutlass.const_expr(self.p2_prologue_overlap):
            # Issue preload_slice=0 TMA (A[0]+SFA[0]+B[0]+optional SFB[0]/epi_meta)
            # before column bounds prefetch, SFB LDGSTS, and down_scale loads.
            if Int32(0) < total_k64:
                self._stage_slice_m128(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    smem_base,
                    tid,
                    source_m_tile,
                    expert_idx,
                    output_tile,
                    Int32(0),
                    preload_stage,
                    rows_capacity,
                    intermediate_tiles,
                    packed_output_tiles,
                    compute_m,
                    mbar_base=mbar_base,
                    l2_policy=l2_policy,
                    bounds_smem=sfb_bounds_smem,
                    k_half_const=0,
                    hoisted_down_b_ptr=hoisted_down_b_ptr,
                    hoisted_inter_a_ptr=hoisted_inter_a_ptr,
                    hoisted_inter_sfa_ptr=hoisted_inter_sfa_ptr,
                    hoisted_down_sfb_ptr=hoisted_down_sfb_ptr,
                    hoisted_csf_codes_base=hoisted_csf_codes_base,
                    tma_only=True,
                    epi_tok_base=epi_tok_base,
                    epi_wt_base=epi_wt_base,
                    token_map=token_map,
                    token_weights=token_weights,
                    epi_meta_tma=tma_epi_meta,
                )
            if cutlass.const_expr(self.csf_inline and preloaded_sfb_bases is None):
                self.csf_reader.prefetch_column_bounds_smem(
                    down_sfb_rp.iterator,
                    expert_idx,
                    output_tile,
                    sfb_bounds_smem,
                    tid,
                    num_threads=32,
                    sync_warp_after=True,
                )
            if cutlass.const_expr(not tma_all_inputs):
                if Int32(0) < total_k64:
                    self._stage_slice_m128(
                        intermediate_u32,
                        down_rp,
                        down_sfb_rp,
                        smem_base,
                        tid,
                        source_m_tile,
                        expert_idx,
                        output_tile,
                        Int32(0),
                        preload_stage,
                        rows_capacity,
                        intermediate_tiles,
                        packed_output_tiles,
                        compute_m,
                        mbar_base=mbar_base,
                        l2_policy=l2_policy,
                        bounds_smem=sfb_bounds_smem,
                        k_half_const=0,
                        hoisted_down_b_ptr=hoisted_down_b_ptr,
                        hoisted_inter_a_ptr=hoisted_inter_a_ptr,
                        hoisted_inter_sfa_ptr=hoisted_inter_sfa_ptr,
                        hoisted_down_sfb_ptr=hoisted_down_sfb_ptr,
                        hoisted_csf_codes_base=hoisted_csf_codes_base,
                        sfb_only=True,
                    )
            if cutlass.const_expr(preload_epi_meta and not tma_epi_meta):
                if tid < Int32(compute_m) and tid < valid_rows:
                    phys = Int64(physical_row_base + tid)
                    cp_async_u32_shared_global(
                        epi_tok_base + (tid << Int32(2)),
                        get_ptr_as_int64(token_map, phys),
                    )
                    cp_async_u32_shared_global(
                        epi_wt_base + (tid << Int32(2)),
                        get_ptr_as_int64(token_weights, phys),
                    )
            if cutlass.const_expr(not tma_all_inputs):
                cute.arch.cp_async_commit_group()
            preload_stage += Int32(1)
            if preload_stage == Int32(self.stages):
                preload_stage = Int32(0)
            for preload_slice in cutlass.range_constexpr(1, preload_slices):
                if Int32(preload_slice) < total_k64:
                    self._stage_slice_m128(
                        intermediate_u32,
                        down_rp,
                        down_sfb_rp,
                        smem_base,
                        tid,
                        source_m_tile,
                        expert_idx,
                        output_tile,
                        Int32(preload_slice),
                        preload_stage,
                        rows_capacity,
                        intermediate_tiles,
                        packed_output_tiles,
                        compute_m,
                        mbar_base=mbar_base,
                        l2_policy=l2_policy,
                        bounds_smem=sfb_bounds_smem,
                        k_half_const=preload_slice & 1,
                        hoisted_down_b_ptr=hoisted_down_b_ptr,
                        hoisted_inter_a_ptr=hoisted_inter_a_ptr,
                        hoisted_inter_sfa_ptr=hoisted_inter_sfa_ptr,
                        hoisted_down_sfb_ptr=hoisted_down_sfb_ptr,
                        hoisted_csf_codes_base=hoisted_csf_codes_base,
                    )
                if cutlass.const_expr(
                    not tma_all_inputs
                    and not (prune_k1_sync and (preload_slice & 1) == 1)
                ):
                    cute.arch.cp_async_commit_group()
                preload_stage += Int32(1)
                if preload_stage == Int32(self.stages):
                    preload_stage = Int32(0)
            if cutlass.const_expr(preloaded_down_scale is None):
                prolog_down_scale = down_alpha[expert_idx].to(
                    cutlass.Float32
                ) * global_scale[
                    0 if cutlass.const_expr(global_scale.shape[0] == 1) else expert_idx
                ].to(cutlass.Float32)
        else:
            for preload_slice in cutlass.range_constexpr(preload_slices):
                if Int32(preload_slice) < total_k64:
                    self._stage_slice_m128(
                        intermediate_u32,
                        down_rp,
                        down_sfb_rp,
                        smem_base,
                        tid,
                        source_m_tile,
                        expert_idx,
                        output_tile,
                        Int32(preload_slice),
                        preload_stage,
                        rows_capacity,
                        intermediate_tiles,
                        packed_output_tiles,
                        compute_m,
                        mbar_base=mbar_base,
                        l2_policy=l2_policy,
                        bounds_smem=sfb_bounds_smem,
                        k_half_const=preload_slice & 1,
                        hoisted_down_b_ptr=hoisted_down_b_ptr,
                        hoisted_inter_a_ptr=hoisted_inter_a_ptr,
                        hoisted_inter_sfa_ptr=hoisted_inter_sfa_ptr,
                        hoisted_down_sfb_ptr=hoisted_down_sfb_ptr,
                        hoisted_csf_codes_base=hoisted_csf_codes_base,
                        epi_tok_base=epi_tok_base,
                        epi_wt_base=epi_wt_base,
                        token_map=token_map,
                        token_weights=token_weights,
                        epi_meta_tma=(tma_epi_meta and preload_slice == 0),
                    )
                if cutlass.const_expr(
                    not tma_all_inputs
                    and not (prune_k1_sync and (preload_slice & 1) == 1)
                ):
                    cute.arch.cp_async_commit_group()
                preload_stage += Int32(1)
                if preload_stage == Int32(self.stages):
                    preload_stage = Int32(0)

        sfb_bases_packed = None
        csf_r0 = warp_idx * Int32(32) + q
        if cutlass.const_expr(self.csf_inline):
            if cutlass.const_expr(preloaded_sfb_bases is not None):
                sfb_bases_packed = preloaded_sfb_bases
            else:
                sfb_bases_packed = self.csf_reader.load_lane_bases_packed(
                    down_sfb_rp.iterator,
                    expert_idx,
                    output_tile,
                    csf_r0,
                    row_stride=8,
                    n_fragments=4,
                )

        m_blocks = compute_m // 16
        n_fragments = 4
        facc = tuple(
            tuple(
                cute.make_rmem_tensor((4,), cutlass.Float32)
                for _nt in range(n_fragments)
            )
            for _blk in range(m_blocks)
        )
        for blk in cutlass.range_constexpr(m_blocks):
            for nt in cutlass.range_constexpr(n_fragments):
                facc[blk][nt].fill(0.0)
        sfb_reg = cute.make_rmem_tensor((n_fragments,), Uint32)
        sfb_reg.fill(Uint32(0))
        asc = cute.make_rmem_tensor((m_blocks,), Uint32)
        asc.fill(Uint32(0))

        mma_se = self.mma_side_effects or self.ldsm_warp_fence
        next_stage = preload_stage
        if cutlass.const_expr(use_k128_bid):
            # PF30.9-2C: Selective K128 unroll-by-2 on compute_m >= k128_bid_min_m using
            # native SM120 QMMA bid_a/bid_b in {0, 1} then {2, 3}. Eliminates
            # per-K128 scale shifts while protecting I-cache on compute_m < k128_bid_min_m.
            if cutlass.const_expr(
                not tma_all_inputs and prune_k1_sync and preload_slices == 1
            ):
                # Publish preloaded SFB[0] LDGSTS to all warps once before loop;
                # subsequent SFB[2i] are published by end-of-k_half==1 BAR.SYNC.
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
            k128_iter = Int32(0)
            while k128_iter < intermediate_tiles:
                for k_half in cutlass.range_constexpr(2):
                    cur_k64 = (k128_iter << Int32(1)) + Int32(k_half)
                    a_base = smem_base + stage * Int32(self.a_stage_bytes)
                    sfa_base = a_base + Int32(self.a_payload_bytes)
                    b_base = (
                        smem_base
                        + Int32(self.b_storage_offset)
                        + stage * Int32(self.b_stage_bytes)
                    )
                    sfb_base = (
                        smem_base
                        + Int32(self.sfb_storage_offset)
                        + stage * Int32(self._csf_sfb_stage_bytes)
                    )

                    next_slice = cur_k64 + Int32(preload_slices)
                    if next_slice < total_k64:
                        self._stage_slice_m128(
                            intermediate_u32,
                            down_rp,
                            down_sfb_rp,
                            smem_base,
                            tid,
                            source_m_tile,
                            expert_idx,
                            output_tile,
                            next_slice,
                            next_stage,
                            rows_capacity,
                            intermediate_tiles,
                            packed_output_tiles,
                            compute_m,
                            mbar_base=mbar_base,
                            l2_policy=l2_policy,
                            bounds_smem=sfb_bounds_smem,
                            k_half_const=(k_half + preload_slices) & 1,
                            hoisted_down_b_ptr=hoisted_down_b_ptr,
                            hoisted_inter_a_ptr=hoisted_inter_a_ptr,
                            hoisted_inter_sfa_ptr=hoisted_inter_sfa_ptr,
                            hoisted_down_sfb_ptr=hoisted_down_sfb_ptr,
                            hoisted_csf_codes_base=hoisted_csf_codes_base,
                        )
                    elif cutlass.const_expr(
                        preload_epi_meta
                        and not tma_epi_meta
                        and not self.p2_prologue_overlap
                        and k_half == 1
                    ):
                        if k128_iter == intermediate_tiles - Int32(1):
                            if tid < Int32(compute_m) and tid < valid_rows:
                                phys = Int64(physical_row_base + tid)
                                cp_async_u32_shared_global(
                                    epi_tok_base + (tid << Int32(2)),
                                    get_ptr_as_int64(token_map, phys),
                                )
                                cp_async_u32_shared_global(
                                    epi_wt_base + (tid << Int32(2)),
                                    get_ptr_as_int64(token_weights, phys),
                                )
                    if cutlass.const_expr(tma_all_inputs):
                        cute.arch.mbarrier_wait(mbar_base + stage, phase=stage_phase)
                    elif cutlass.const_expr(prune_k1_sync):
                        # 1 BAR.SYNC + 1 cp.async wait per K128: k_half==0 stages
                        # next_k_half==1 (TMA-only); k_half==1 stages next_k_half==0
                        # (TMA+LDGSTS SFB) and waits/fences/syncs once at tail.
                        if cutlass.const_expr(k_half == 1):
                            cute.arch.cp_async_commit_group()
                        cute.arch.mbarrier_wait(mbar_base + stage, phase=stage_phase)
                    else:
                        cute.arch.cp_async_commit_group()
                        cute.arch.cp_async_wait_group(preload_slices)
                        if cutlass.const_expr(self.use_tma_b):
                            cute.arch.mbarrier_wait(
                                mbar_base + stage, phase=stage_phase
                            )
                            # TMA WAR fence: order generic-proxy LDS reads of the
                            # previous stage before sync_threads() allows TMA to overwrite it.
                            cute.arch.fence_view_async_shared()
                        cute.arch.sync_threads()

                    if cutlass.const_expr(k_half == 0):
                        if cutlass.const_expr(self.csf_inline):
                            self.csf_reader.decode_compact_1bit_words(
                                down_sfb_rp.iterator,
                                sfb_base,
                                sfb_bounds_smem,
                                k128_iter,
                                sfb_bases_packed,
                                csf_r0,
                                sfb_reg,
                                row_stride=8,
                                n_fragments=4,
                                aligned_v4_codes=True,
                                branchless=self.csf_inline_branchless,
                                compact_patch=(self.icache_v2 or self.p2_compact_patch),
                                warp_row_lo=warp_idx << Int32(5),
                                warp_rows=32,
                            )
                        else:
                            for nt in cutlass.range_constexpr(n_fragments):
                                n8 = warp_idx * Int32(4) + Int32(nt)
                                sfb_reg[nt] = ld_shared_u32(
                                    sfb_base + ((n8 * Int32(8) + q) << Int32(2))
                                )
                        for blk in cutlass.range_constexpr(m_blocks):
                            sf_row = (
                                Int32(blk * 16) + q + ((lane & Int32(1)) << Int32(3))
                            )
                            asc[blk] = ld_shared_u32(sfa_base + (sf_row << Int32(2)))

                    for kb in cutlass.range_constexpr(2):
                        bid_val = k_half * 2 + kb
                        if cutlass.const_expr(self.ldmatrix_fused_mma):
                            b_off_lo = (
                                (Int32(kb * 4) + warp_idx) * Int32(32) + b_src_lane_lo
                            ) << Int32(4)
                            w0_lo, w1_lo, w2_lo, w3_lo = ld_shared_v4_u32(
                                b_base + b_off_lo
                            )
                            w0_hi, w1_hi, w2_hi, w3_hi = ld_shared_v4_u32(
                                b_base + b_off_lo + Int32(32)
                            )
                            w0 = byte_perm(w0_lo, w0_hi, b_prmt_sel)
                            w1 = byte_perm(w1_lo, w1_hi, b_prmt_sel)
                            w2 = byte_perm(w2_lo, w2_hi, b_prmt_sel)
                            w3 = byte_perm(w3_lo, w3_hi, b_prmt_sel)
                        else:
                            w0, w1, w2, w3 = ld_shared_v4_u32(
                                b_base
                                + (
                                    ((Int32(kb * 4) + warp_idx) * Int32(32) + lane)
                                    << Int32(4)
                                )
                            )
                        words = cute.make_rmem_tensor((4,), Uint32)
                        words[0] = w0
                        words[1] = w1
                        words[2] = w2
                        words[3] = w3
                        dn_b0 = cute.make_rmem_tensor((4,), Uint32)
                        dn_b1 = cute.make_rmem_tensor((4,), Uint32)
                        for nt in cutlass.range_constexpr(4):
                            wb0, wb1 = e2m1x8_to_qmma_e2m1x8(words[nt])
                            dn_b0[nt] = wb0
                            dn_b1[nt] = wb1

                        if cutlass.const_expr(self.ldmatrix_fused_mma):
                            ldm_off = (
                                ldm_off_k0
                                if cutlass.const_expr(kb == 0)
                                else (ldm_off_k0 ^ Int32(32))
                            )
                            a_ldm_base = a_base + ldm_off
                            if cutlass.const_expr(
                                self.fused_ldsm_mma4x
                                and self.ldsm_pingpong
                                and m_blocks >= 4
                            ):
                                # W32.1-1A: Fused LDSM(blk+1) inside 4-MMA inline asm
                                # prevents ptxas hoisting 7 LDSMs before Q0 (32 -> 8 live A regs).
                                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(a_ldm_base)
                                for blk in cutlass.range_constexpr(m_blocks):
                                    f0 = facc[blk][0]
                                    f1 = facc[blk][1]
                                    f2 = facc[blk][2]
                                    f3 = facc[blk][3]
                                    if cutlass.const_expr(blk + 1 < m_blocks):
                                        (
                                            d00,
                                            d01,
                                            d02,
                                            d03,
                                            d10,
                                            d11,
                                            d12,
                                            d13,
                                            d20,
                                            d21,
                                            d22,
                                            d23,
                                            d30,
                                            d31,
                                            d32,
                                            d33,
                                            na0,
                                            na1,
                                            na2,
                                            na3,
                                        ) = mxfp8_mma_m16n32k32_e2m1_with_ldsm(
                                            f0[0],
                                            f0[1],
                                            f0[2],
                                            f0[3],
                                            f1[0],
                                            f1[1],
                                            f1[2],
                                            f1[3],
                                            f2[0],
                                            f2[1],
                                            f2[2],
                                            f2[3],
                                            f3[0],
                                            f3[1],
                                            f3[2],
                                            f3[3],
                                            a0,
                                            a1,
                                            a2,
                                            a3,
                                            dn_b0[0],
                                            dn_b1[0],
                                            dn_b0[1],
                                            dn_b1[1],
                                            dn_b0[2],
                                            dn_b1[2],
                                            dn_b0[3],
                                            dn_b1[3],
                                            asc[blk],
                                            sfb_reg[0],
                                            sfb_reg[1],
                                            sfb_reg[2],
                                            sfb_reg[3],
                                            a_ldm_base + Int32((blk + 1) * 1024),
                                            bid_a=bid_val,
                                            bid_b=bid_val,
                                        )
                                    else:
                                        (
                                            d00,
                                            d01,
                                            d02,
                                            d03,
                                            d10,
                                            d11,
                                            d12,
                                            d13,
                                            d20,
                                            d21,
                                            d22,
                                            d23,
                                            d30,
                                            d31,
                                            d32,
                                            d33,
                                        ) = mxfp8_mma_m16n32k32_e2m1(
                                            f0[0],
                                            f0[1],
                                            f0[2],
                                            f0[3],
                                            f1[0],
                                            f1[1],
                                            f1[2],
                                            f1[3],
                                            f2[0],
                                            f2[1],
                                            f2[2],
                                            f2[3],
                                            f3[0],
                                            f3[1],
                                            f3[2],
                                            f3[3],
                                            a0,
                                            a1,
                                            a2,
                                            a3,
                                            dn_b0[0],
                                            dn_b1[0],
                                            dn_b0[1],
                                            dn_b1[1],
                                            dn_b0[2],
                                            dn_b1[2],
                                            dn_b0[3],
                                            dn_b1[3],
                                            asc[blk],
                                            sfb_reg[0],
                                            sfb_reg[1],
                                            sfb_reg[2],
                                            sfb_reg[3],
                                            bid_a=bid_val,
                                            bid_b=bid_val,
                                            side_effects=mma_se,
                                        )
                                    f0[0], f0[1], f0[2], f0[3] = d00, d01, d02, d03
                                    f1[0], f1[1], f1[2], f1[3] = d10, d11, d12, d13
                                    f2[0], f2[1], f2[2], f2[3] = d20, d21, d22, d23
                                    f3[0], f3[1], f3[2], f3[3] = d30, d31, d32, d33
                                    if cutlass.const_expr(blk + 1 < m_blocks):
                                        a0, a1, a2, a3 = na0, na1, na2, na3
                            elif cutlass.const_expr(
                                self.ldsm_pingpong and m_blocks == 8
                            ):
                                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(a_ldm_base)
                                for blk in cutlass.range_constexpr(m_blocks):
                                    if cutlass.const_expr(blk + 1 < m_blocks):
                                        na0, na1, na2, na3 = ldmatrix_m8n8x4_b16(
                                            a_ldm_base + Int32((blk + 1) * 1024)
                                        )
                                    f0 = facc[blk][0]
                                    f1 = facc[blk][1]
                                    f2 = facc[blk][2]
                                    f3 = facc[blk][3]
                                    (
                                        d00,
                                        d01,
                                        d02,
                                        d03,
                                        d10,
                                        d11,
                                        d12,
                                        d13,
                                        d20,
                                        d21,
                                        d22,
                                        d23,
                                        d30,
                                        d31,
                                        d32,
                                        d33,
                                    ) = mxfp8_mma_m16n32k32_e2m1(
                                        f0[0],
                                        f0[1],
                                        f0[2],
                                        f0[3],
                                        f1[0],
                                        f1[1],
                                        f1[2],
                                        f1[3],
                                        f2[0],
                                        f2[1],
                                        f2[2],
                                        f2[3],
                                        f3[0],
                                        f3[1],
                                        f3[2],
                                        f3[3],
                                        a0,
                                        a1,
                                        a2,
                                        a3,
                                        dn_b0[0],
                                        dn_b1[0],
                                        dn_b0[1],
                                        dn_b1[1],
                                        dn_b0[2],
                                        dn_b1[2],
                                        dn_b0[3],
                                        dn_b1[3],
                                        asc[blk],
                                        sfb_reg[0],
                                        sfb_reg[1],
                                        sfb_reg[2],
                                        sfb_reg[3],
                                        bid_a=bid_val,
                                        bid_b=bid_val,
                                        side_effects=mma_se,
                                    )
                                    f0[0], f0[1], f0[2], f0[3] = d00, d01, d02, d03
                                    f1[0], f1[1], f1[2], f1[3] = d10, d11, d12, d13
                                    f2[0], f2[1], f2[2], f2[3] = d20, d21, d22, d23
                                    f3[0], f3[1], f3[2], f3[3] = d30, d31, d32, d33
                                    if cutlass.const_expr(blk + 1 < m_blocks):
                                        a0, a1, a2, a3 = na0, na1, na2, na3
                            else:
                                for blk in cutlass.range_constexpr(m_blocks):
                                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                                        a_ldm_base + Int32(blk * 1024)
                                    )
                                    f0 = facc[blk][0]
                                    f1 = facc[blk][1]
                                    f2 = facc[blk][2]
                                    f3 = facc[blk][3]
                                    (
                                        d00,
                                        d01,
                                        d02,
                                        d03,
                                        d10,
                                        d11,
                                        d12,
                                        d13,
                                        d20,
                                        d21,
                                        d22,
                                        d23,
                                        d30,
                                        d31,
                                        d32,
                                        d33,
                                    ) = mxfp8_mma_m16n32k32_e2m1(
                                        f0[0],
                                        f0[1],
                                        f0[2],
                                        f0[3],
                                        f1[0],
                                        f1[1],
                                        f1[2],
                                        f1[3],
                                        f2[0],
                                        f2[1],
                                        f2[2],
                                        f2[3],
                                        f3[0],
                                        f3[1],
                                        f3[2],
                                        f3[3],
                                        a0,
                                        a1,
                                        a2,
                                        a3,
                                        dn_b0[0],
                                        dn_b1[0],
                                        dn_b0[1],
                                        dn_b1[1],
                                        dn_b0[2],
                                        dn_b1[2],
                                        dn_b0[3],
                                        dn_b1[3],
                                        asc[blk],
                                        sfb_reg[0],
                                        sfb_reg[1],
                                        sfb_reg[2],
                                        sfb_reg[3],
                                        bid_a=bid_val,
                                        bid_b=bid_val,
                                        side_effects=mma_se,
                                    )
                                    f0[0], f0[1], f0[2], f0[3] = d00, d01, d02, d03
                                    f1[0], f1[1], f1[2], f1[3] = d10, d11, d12, d13
                                    f2[0], f2[1], f2[2], f2[3] = d20, d21, d22, d23
                                    f3[0], f3[1], f3[2], f3[3] = d30, d31, d32, d33
                                    if cutlass.const_expr(
                                        self.ldsm_warp_fence
                                        and m_blocks >= 4
                                        and (blk & 1) == 1
                                        and (blk + 1 < m_blocks or kb == 0)
                                    ):
                                        w4a8_warp_sched_fence()
                        else:
                            u_phys = (Int32(kb * 2) + (c >> Int32(1))) ^ (q >> Int32(1))
                            for blk in cutlass.range_constexpr(m_blocks):
                                a_lo = (
                                    a_base
                                    + Int32(blk * 16 * 64)
                                    + (q << Int32(6))
                                    + (u_phys << Int32(4))
                                    + ((c & Int32(1)) << Int32(3))
                                )
                                a0, a2 = ld_shared_v2_u32(a_lo)
                                a1, a3 = ld_shared_v2_u32(a_lo + Int32(8 * 64))
                                asc_val = asc[blk]
                                for nt in cutlass.range_constexpr(n_fragments):
                                    fragment = facc[blk][nt]
                                    d0, d1, d2, d3 = mxfp8_mma_m16n8k32_f32_e2m1(
                                        fragment[0],
                                        fragment[1],
                                        fragment[2],
                                        fragment[3],
                                        a0,
                                        a1,
                                        a2,
                                        a3,
                                        dn_b0[nt],
                                        dn_b1[nt],
                                        asc_val,
                                        sfb_reg[nt],
                                        bid_a=bid_val,
                                        bid_b=bid_val,
                                    )
                                    fragment[0] = d0
                                    fragment[1] = d1
                                    fragment[2] = d2
                                    fragment[3] = d3

                    if cutlass.const_expr(
                        tma_all_inputs and preload_slices == 1 and k_half == 1
                    ):
                        # TMA WAR fence + CTA barrier once per K128.
                        cute.arch.fence_view_async_shared()
                        cute.arch.sync_threads()
                    elif cutlass.const_expr(
                        prune_k1_sync
                        and not tma_all_inputs
                        and preload_slices == 1
                        and k_half == 1
                    ):
                        # TMA WAR fence + publish SFB[next] / epi_meta once per K128.
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.fence_view_async_shared()
                        cute.arch.sync_threads()
                    elif cutlass.const_expr(not no_tail_barrier):
                        if cutlass.const_expr(self.use_tma_b):
                            cute.arch.fence_view_async_shared()
                        cute.arch.sync_threads()
                    stage += Int32(1)
                    if stage == Int32(self.stages):
                        stage = Int32(0)
                        stage_phase = stage_phase ^ Int32(1)
                    next_stage += Int32(1)
                    if next_stage == Int32(self.stages):
                        next_stage = Int32(0)
                k128_iter += Int32(1)
        else:
            k64_slice = Int32(0)
            while k64_slice < total_k64:
                a_base = smem_base + stage * Int32(self.a_stage_bytes)
                sfa_base = a_base + Int32(self.a_payload_bytes)
                b_base = (
                    smem_base
                    + Int32(self.b_storage_offset)
                    + stage * Int32(self.b_stage_bytes)
                )
                sfb_base = (
                    smem_base
                    + Int32(self.sfb_storage_offset)
                    + stage * Int32(self._csf_sfb_stage_bytes)
                )

                next_slice = k64_slice + Int32(preload_slices)
                if next_slice < total_k64:
                    self._stage_slice_m128(
                        intermediate_u32,
                        down_rp,
                        down_sfb_rp,
                        smem_base,
                        tid,
                        source_m_tile,
                        expert_idx,
                        output_tile,
                        next_slice,
                        next_stage,
                        rows_capacity,
                        intermediate_tiles,
                        packed_output_tiles,
                        compute_m,
                        mbar_base=mbar_base,
                        l2_policy=l2_policy,
                        bounds_smem=sfb_bounds_smem,
                        hoisted_down_b_ptr=hoisted_down_b_ptr,
                        hoisted_inter_a_ptr=hoisted_inter_a_ptr,
                        hoisted_inter_sfa_ptr=hoisted_inter_sfa_ptr,
                        hoisted_down_sfb_ptr=hoisted_down_sfb_ptr,
                        hoisted_csf_codes_base=hoisted_csf_codes_base,
                    )
                elif cutlass.const_expr(
                    preload_epi_meta
                    and not tma_epi_meta
                    and not self.p2_prologue_overlap
                ):
                    if k64_slice == total_k64 - Int32(1):
                        # Overlap token_map + token_weights fetch with final K64 MMAs;
                        # drained by cp_async_wait_group(0) + sync_threads after loop.
                        if tid < Int32(compute_m) and tid < valid_rows:
                            phys = Int64(physical_row_base + tid)
                            cp_async_u32_shared_global(
                                epi_tok_base + (tid << Int32(2)),
                                get_ptr_as_int64(token_map, phys),
                            )
                            cp_async_u32_shared_global(
                                epi_wt_base + (tid << Int32(2)),
                                get_ptr_as_int64(token_weights, phys),
                            )
                if cutlass.const_expr(tma_all_inputs):
                    cute.arch.mbarrier_wait(mbar_base + stage, phase=stage_phase)
                else:
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(preload_slices)
                    if cutlass.const_expr(self.use_tma_b):
                        cute.arch.mbarrier_wait(mbar_base + stage, phase=stage_phase)
                        # TMA WAR fence: order generic-proxy LDS reads of the
                        # previous stage before sync_threads() allows TMA to overwrite it.
                        cute.arch.fence_view_async_shared()
                    cute.arch.sync_threads()

                k_half = k64_slice & Int32(1)
                if k_half == Int32(0):
                    if cutlass.const_expr(self.csf_inline):
                        self.csf_reader.decode_compact_1bit_words(
                            down_sfb_rp.iterator,
                            sfb_base,
                            sfb_bounds_smem,
                            k64_slice >> Int32(1),
                            sfb_bases_packed,
                            csf_r0,
                            sfb_reg,
                            row_stride=8,
                            n_fragments=4,
                            aligned_v4_codes=True,
                            branchless=self.csf_inline_branchless,
                            compact_patch=(self.icache_v2 or self.p2_compact_patch),
                            warp_row_lo=warp_idx << Int32(5),
                            warp_rows=32,
                        )
                    else:
                        for nt in cutlass.range_constexpr(n_fragments):
                            n8 = warp_idx * Int32(4) + Int32(nt)
                            sfb_reg[nt] = ld_shared_u32(
                                sfb_base + ((n8 * Int32(8) + q) << Int32(2))
                            )
                    for blk in cutlass.range_constexpr(m_blocks):
                        sf_row = Int32(blk * 16) + q + ((lane & Int32(1)) << Int32(3))
                        asc[blk] = ld_shared_u32(sfa_base + (sf_row << Int32(2)))
                else:
                    # Hoist k_half=1 shift out of kb x m_blocks inner MMA loop (+0 regs).
                    for nt in cutlass.range_constexpr(n_fragments):
                        sfb_reg[nt] = sfb_reg[nt] >> Uint32(16)
                    for blk in cutlass.range_constexpr(m_blocks):
                        asc[blk] = asc[blk] >> Uint32(16)

                for kb in cutlass.range_constexpr(2):
                    if cutlass.const_expr(self.ldmatrix_fused_mma):
                        b_off_lo = (
                            (Int32(kb * 4) + warp_idx) * Int32(32) + b_src_lane_lo
                        ) << Int32(4)
                        w0_lo, w1_lo, w2_lo, w3_lo = ld_shared_v4_u32(b_base + b_off_lo)
                        w0_hi, w1_hi, w2_hi, w3_hi = ld_shared_v4_u32(
                            b_base + b_off_lo + Int32(32)
                        )
                        w0 = byte_perm(w0_lo, w0_hi, b_prmt_sel)
                        w1 = byte_perm(w1_lo, w1_hi, b_prmt_sel)
                        w2 = byte_perm(w2_lo, w2_hi, b_prmt_sel)
                        w3 = byte_perm(w3_lo, w3_hi, b_prmt_sel)
                    else:
                        w0, w1, w2, w3 = ld_shared_v4_u32(
                            b_base
                            + (
                                ((Int32(kb * 4) + warp_idx) * Int32(32) + lane)
                                << Int32(4)
                            )
                        )
                    words = cute.make_rmem_tensor((4,), Uint32)
                    words[0] = w0
                    words[1] = w1
                    words[2] = w2
                    words[3] = w3
                    dn_b0 = cute.make_rmem_tensor((4,), Uint32)
                    dn_b1 = cute.make_rmem_tensor((4,), Uint32)
                    for nt in cutlass.range_constexpr(4):
                        wb0, wb1 = e2m1x8_to_qmma_e2m1x8(words[nt])
                        dn_b0[nt] = wb0
                        dn_b1[nt] = wb1

                    if cutlass.const_expr(self.ldmatrix_fused_mma):
                        ldm_off = (
                            ldm_off_k0
                            if cutlass.const_expr(kb == 0)
                            else (ldm_off_k0 ^ Int32(32))
                        )
                        a_ldm_base = a_base + ldm_off
                        if cutlass.const_expr(
                            self.fused_ldsm_mma4x
                            and self.ldsm_pingpong
                            and m_blocks >= 4
                        ):
                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(a_ldm_base)
                            for blk in cutlass.range_constexpr(m_blocks):
                                f0 = facc[blk][0]
                                f1 = facc[blk][1]
                                f2 = facc[blk][2]
                                f3 = facc[blk][3]
                                if cutlass.const_expr(blk + 1 < m_blocks):
                                    (
                                        d00,
                                        d01,
                                        d02,
                                        d03,
                                        d10,
                                        d11,
                                        d12,
                                        d13,
                                        d20,
                                        d21,
                                        d22,
                                        d23,
                                        d30,
                                        d31,
                                        d32,
                                        d33,
                                        na0,
                                        na1,
                                        na2,
                                        na3,
                                    ) = mxfp8_mma_m16n32k32_e2m1_with_ldsm(
                                        f0[0],
                                        f0[1],
                                        f0[2],
                                        f0[3],
                                        f1[0],
                                        f1[1],
                                        f1[2],
                                        f1[3],
                                        f2[0],
                                        f2[1],
                                        f2[2],
                                        f2[3],
                                        f3[0],
                                        f3[1],
                                        f3[2],
                                        f3[3],
                                        a0,
                                        a1,
                                        a2,
                                        a3,
                                        dn_b0[0],
                                        dn_b1[0],
                                        dn_b0[1],
                                        dn_b1[1],
                                        dn_b0[2],
                                        dn_b1[2],
                                        dn_b0[3],
                                        dn_b1[3],
                                        asc[blk],
                                        sfb_reg[0],
                                        sfb_reg[1],
                                        sfb_reg[2],
                                        sfb_reg[3],
                                        a_ldm_base + Int32((blk + 1) * 1024),
                                        bid_a=kb,
                                        bid_b=kb,
                                    )
                                else:
                                    (
                                        d00,
                                        d01,
                                        d02,
                                        d03,
                                        d10,
                                        d11,
                                        d12,
                                        d13,
                                        d20,
                                        d21,
                                        d22,
                                        d23,
                                        d30,
                                        d31,
                                        d32,
                                        d33,
                                    ) = mxfp8_mma_m16n32k32_e2m1(
                                        f0[0],
                                        f0[1],
                                        f0[2],
                                        f0[3],
                                        f1[0],
                                        f1[1],
                                        f1[2],
                                        f1[3],
                                        f2[0],
                                        f2[1],
                                        f2[2],
                                        f2[3],
                                        f3[0],
                                        f3[1],
                                        f3[2],
                                        f3[3],
                                        a0,
                                        a1,
                                        a2,
                                        a3,
                                        dn_b0[0],
                                        dn_b1[0],
                                        dn_b0[1],
                                        dn_b1[1],
                                        dn_b0[2],
                                        dn_b1[2],
                                        dn_b0[3],
                                        dn_b1[3],
                                        asc[blk],
                                        sfb_reg[0],
                                        sfb_reg[1],
                                        sfb_reg[2],
                                        sfb_reg[3],
                                        bid_a=kb,
                                        bid_b=kb,
                                        side_effects=mma_se,
                                    )
                                f0[0], f0[1], f0[2], f0[3] = d00, d01, d02, d03
                                f1[0], f1[1], f1[2], f1[3] = d10, d11, d12, d13
                                f2[0], f2[1], f2[2], f2[3] = d20, d21, d22, d23
                                f3[0], f3[1], f3[2], f3[3] = d30, d31, d32, d33
                                if cutlass.const_expr(blk + 1 < m_blocks):
                                    a0, a1, a2, a3 = na0, na1, na2, na3
                        elif cutlass.const_expr(self.ldsm_pingpong and m_blocks == 8):
                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(a_ldm_base)
                            for blk in cutlass.range_constexpr(m_blocks):
                                if cutlass.const_expr(blk + 1 < m_blocks):
                                    na0, na1, na2, na3 = ldmatrix_m8n8x4_b16(
                                        a_ldm_base + Int32((blk + 1) * 1024)
                                    )
                                f0 = facc[blk][0]
                                f1 = facc[blk][1]
                                f2 = facc[blk][2]
                                f3 = facc[blk][3]
                                (
                                    d00,
                                    d01,
                                    d02,
                                    d03,
                                    d10,
                                    d11,
                                    d12,
                                    d13,
                                    d20,
                                    d21,
                                    d22,
                                    d23,
                                    d30,
                                    d31,
                                    d32,
                                    d33,
                                ) = mxfp8_mma_m16n32k32_e2m1(
                                    f0[0],
                                    f0[1],
                                    f0[2],
                                    f0[3],
                                    f1[0],
                                    f1[1],
                                    f1[2],
                                    f1[3],
                                    f2[0],
                                    f2[1],
                                    f2[2],
                                    f2[3],
                                    f3[0],
                                    f3[1],
                                    f3[2],
                                    f3[3],
                                    a0,
                                    a1,
                                    a2,
                                    a3,
                                    dn_b0[0],
                                    dn_b1[0],
                                    dn_b0[1],
                                    dn_b1[1],
                                    dn_b0[2],
                                    dn_b1[2],
                                    dn_b0[3],
                                    dn_b1[3],
                                    asc[blk],
                                    sfb_reg[0],
                                    sfb_reg[1],
                                    sfb_reg[2],
                                    sfb_reg[3],
                                    bid_a=kb,
                                    bid_b=kb,
                                    side_effects=mma_se,
                                )
                                f0[0], f0[1], f0[2], f0[3] = d00, d01, d02, d03
                                f1[0], f1[1], f1[2], f1[3] = d10, d11, d12, d13
                                f2[0], f2[1], f2[2], f2[3] = d20, d21, d22, d23
                                f3[0], f3[1], f3[2], f3[3] = d30, d31, d32, d33
                                if cutlass.const_expr(blk + 1 < m_blocks):
                                    a0, a1, a2, a3 = na0, na1, na2, na3
                        else:
                            for blk in cutlass.range_constexpr(m_blocks):
                                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                                    a_ldm_base + Int32(blk * 1024)
                                )
                                f0 = facc[blk][0]
                                f1 = facc[blk][1]
                                f2 = facc[blk][2]
                                f3 = facc[blk][3]
                                (
                                    d00,
                                    d01,
                                    d02,
                                    d03,
                                    d10,
                                    d11,
                                    d12,
                                    d13,
                                    d20,
                                    d21,
                                    d22,
                                    d23,
                                    d30,
                                    d31,
                                    d32,
                                    d33,
                                ) = mxfp8_mma_m16n32k32_e2m1(
                                    f0[0],
                                    f0[1],
                                    f0[2],
                                    f0[3],
                                    f1[0],
                                    f1[1],
                                    f1[2],
                                    f1[3],
                                    f2[0],
                                    f2[1],
                                    f2[2],
                                    f2[3],
                                    f3[0],
                                    f3[1],
                                    f3[2],
                                    f3[3],
                                    a0,
                                    a1,
                                    a2,
                                    a3,
                                    dn_b0[0],
                                    dn_b1[0],
                                    dn_b0[1],
                                    dn_b1[1],
                                    dn_b0[2],
                                    dn_b1[2],
                                    dn_b0[3],
                                    dn_b1[3],
                                    asc[blk],
                                    sfb_reg[0],
                                    sfb_reg[1],
                                    sfb_reg[2],
                                    sfb_reg[3],
                                    bid_a=kb,
                                    bid_b=kb,
                                    side_effects=mma_se,
                                )
                                f0[0], f0[1], f0[2], f0[3] = d00, d01, d02, d03
                                f1[0], f1[1], f1[2], f1[3] = d10, d11, d12, d13
                                f2[0], f2[1], f2[2], f2[3] = d20, d21, d22, d23
                                f3[0], f3[1], f3[2], f3[3] = d30, d31, d32, d33
                                if cutlass.const_expr(
                                    self.ldsm_warp_fence
                                    and m_blocks >= 4
                                    and (blk & 1) == 1
                                    and (blk + 1 < m_blocks or kb == 0)
                                ):
                                    w4a8_warp_sched_fence()
                    else:
                        u_phys = (Int32(kb * 2) + (c >> Int32(1))) ^ (q >> Int32(1))
                        for blk in cutlass.range_constexpr(m_blocks):
                            a_lo = (
                                a_base
                                + Int32(blk * 16 * 64)
                                + (q << Int32(6))
                                + (u_phys << Int32(4))
                                + ((c & Int32(1)) << Int32(3))
                            )
                            a0, a2 = ld_shared_v2_u32(a_lo)
                            a1, a3 = ld_shared_v2_u32(a_lo + Int32(8 * 64))
                            asc_val = asc[blk]
                            for nt in cutlass.range_constexpr(n_fragments):
                                fragment = facc[blk][nt]
                                d0, d1, d2, d3 = mxfp8_mma_m16n8k32_f32_e2m1(
                                    fragment[0],
                                    fragment[1],
                                    fragment[2],
                                    fragment[3],
                                    a0,
                                    a1,
                                    a2,
                                    a3,
                                    dn_b0[nt],
                                    dn_b1[nt],
                                    asc_val,
                                    sfb_reg[nt],
                                    bid_a=kb,
                                    bid_b=kb,
                                )
                                fragment[0] = d0
                                fragment[1] = d1
                                fragment[2] = d2
                                fragment[3] = d3

                if cutlass.const_expr(tma_all_inputs or not no_tail_barrier):
                    if cutlass.const_expr(self.use_tma_b):
                        cute.arch.fence_view_async_shared()
                    cute.arch.sync_threads()
                k64_slice += Int32(1)
                stage += Int32(1)
                if stage == Int32(self.stages):
                    stage = Int32(0)
                    stage_phase = stage_phase ^ Int32(1)
                next_stage += Int32(1)
                if next_stage == Int32(self.stages):
                    next_stage = Int32(0)

        # Drain any in-flight copies and synchronize before aliasing smem_base
        # for the coalesced BF16x2 scatter-add epilogue.
        if cutlass.const_expr(
            not tma_all_inputs and not (prune_k1_sync and preload_slices == 1)
        ):
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

        scatter_n = Int32(scatter_output.shape[1])
        if cutlass.const_expr(preloaded_down_scale is not None):
            down_scale = preloaded_down_scale
        elif cutlass.const_expr(prolog_down_scale is not None):
            down_scale = prolog_down_scale
        else:
            down_scale = down_alpha[expert_idx].to(cutlass.Float32) * global_scale[
                0 if cutlass.const_expr(global_scale.shape[0] == 1) else expert_idx
            ].to(cutlass.Float32)

        # Pad each 256-byte row to 272 bytes (68 u32s) so 8-row writes and
        # 32-lane row reads are both bank-conflict-free.
        epi_row_bytes = Int32(272)
        epi_scales = cute.make_tensor(
            cute.make_ptr(
                cutlass.Float32,
                epi_wt_base,
                cute.AddressSpace.smem,
                assumed_align=4,
            ),
            cute.make_layout(compute_m),
        )
        if cutlass.const_expr(not preload_epi_meta):
            if tid < Int32(compute_m):
                tok_e = Int32(0)
                sc_e = cutlass.Float32(0.0)
                if tid < valid_rows:
                    phys = physical_row_base + tid
                    tok_e = token_map[phys].to(Int32)
                    sc_e = down_scale * token_weights[phys].to(cutlass.Float32)
                st_shared_u32(epi_tok_base + (tid << Int32(2)), Uint32(tok_e))
                epi_scales[tid] = sc_e
            cute.arch.sync_threads()

        local_col_base = warp_idx * Int32(self.tile_n // 4) + (c << Int32(1))
        if cutlass.const_expr(compute_m == 128):
            guaranteed_full_blocks = (
                7 if (self.fine_m_ladder and self.icache_opt) else 6
            )
        elif cutlass.const_expr(compute_m == 96):
            guaranteed_full_blocks = 5 if self.fine_m_ladder else 4
        else:
            guaranteed_full_blocks = m_blocks - 1
        for blk in cutlass.range_constexpr(m_blocks):
            row_lo = Int32(blk * 16) + q
            row_hi = row_lo + Int32(8)
            if cutlass.const_expr(self.icache_v2 and blk < guaranteed_full_blocks):
                # W32.1-1B: _dispatch_m128_task ladder guarantees row_lo/hi < valid_rows.
                scale_lo = (
                    down_scale * epi_scales[row_lo]
                    if cutlass.const_expr(preload_epi_meta)
                    else epi_scales[row_lo]
                )
                row_smem_lo = (
                    smem_base + row_lo * epi_row_bytes + (local_col_base << Int32(1))
                )
                for nt in cutlass.range_constexpr(n_fragments):
                    fragment = facc[blk][nt]
                    st_shared_u32(
                        row_smem_lo + Int32(nt * 16),
                        pack_f32x2_to_bfloat2(
                            scale_lo * fragment[0], scale_lo * fragment[1]
                        ),
                    )
                scale_hi = (
                    down_scale * epi_scales[row_hi]
                    if cutlass.const_expr(preload_epi_meta)
                    else epi_scales[row_hi]
                )
                row_smem_hi = (
                    smem_base + row_hi * epi_row_bytes + (local_col_base << Int32(1))
                )
                for nt in cutlass.range_constexpr(n_fragments):
                    fragment = facc[blk][nt]
                    st_shared_u32(
                        row_smem_hi + Int32(nt * 16),
                        pack_f32x2_to_bfloat2(
                            scale_hi * fragment[2], scale_hi * fragment[3]
                        ),
                    )
            else:
                if row_lo < valid_rows:
                    scale_lo = (
                        down_scale * epi_scales[row_lo]
                        if cutlass.const_expr(preload_epi_meta)
                        else epi_scales[row_lo]
                    )
                    row_smem_lo = (
                        smem_base
                        + row_lo * epi_row_bytes
                        + (local_col_base << Int32(1))
                    )
                    for nt in cutlass.range_constexpr(n_fragments):
                        fragment = facc[blk][nt]
                        st_shared_u32(
                            row_smem_lo + Int32(nt * 16),
                            pack_f32x2_to_bfloat2(
                                scale_lo * fragment[0], scale_lo * fragment[1]
                            ),
                        )
                if row_hi < valid_rows:
                    scale_hi = (
                        down_scale * epi_scales[row_hi]
                        if cutlass.const_expr(preload_epi_meta)
                        else epi_scales[row_hi]
                    )
                    row_smem_hi = (
                        smem_base
                        + row_hi * epi_row_bytes
                        + (local_col_base << Int32(1))
                    )
                    for nt in cutlass.range_constexpr(n_fragments):
                        fragment = facc[blk][nt]
                        st_shared_u32(
                            row_smem_hi + Int32(nt * 16),
                            pack_f32x2_to_bfloat2(
                                scale_hi * fragment[2], scale_hi * fragment[3]
                            ),
                        )
        cute.arch.sync_threads()
        if cutlass.const_expr(skip_global_epilogue):
            return stage, stage_phase

        out_col_base = output_tile * Int32(self.tile_n)
        assert compute_m % 8 == 0
        rows_per_warp = compute_m // 4
        sub_lane = lane & Int32(15)
        lane_row_off = lane >> Int32(4)
        scatter_base_ptr = get_ptr_as_int64(scatter_output, Int64(0))
        vec16_aligned = (
            cutlass.const_expr(self.tile_n % 8 == 0)
            and ((scatter_base_ptr & Int64(15)) == Int64(0))
            and ((scatter_n & Int32(7)) == Int32(0))
        )
        if vec16_aligned:
            for rp in cutlass.range_constexpr(rows_per_warp // 2):
                row = warp_idx * Int32(rows_per_warp) + Int32(rp * 2) + lane_row_off
                if row < valid_rows:
                    tok = ld_shared_u32(epi_tok_base + (row << Int32(2))).to(Int32)
                    row_smem = smem_base + row * epi_row_bytes
                    v0, v1, v2, v3 = ld_shared_v4_u32(row_smem + (sub_lane << Int32(4)))
                    row_ptr_base = Int64(tok) * Int64(scatter_n) + Int64(out_col_base)
                    addr = get_ptr_as_int64(
                        scatter_output, row_ptr_base + Int64(sub_lane << Int32(3))
                    )
                    if cutlass.const_expr(self.deterministic_output):
                        st_global_v4_u32(addr, v0, v1, v2, v3)
                    else:
                        red_add_global_v4_bf16x2(addr, v0, v1, v2, v3)
        else:
            for rp in cutlass.range_constexpr(rows_per_warp // 2):
                row = warp_idx * Int32(rows_per_warp) + Int32(rp * 2) + lane_row_off
                if row < valid_rows:
                    tok = ld_shared_u32(epi_tok_base + (row << Int32(2))).to(Int32)
                    row_smem = smem_base + row * epi_row_bytes
                    v0, v1, v2, v3 = ld_shared_v4_u32(row_smem + (sub_lane << Int32(4)))
                    row_ptr_base = Int64(tok) * Int64(scatter_n) + Int64(out_col_base)
                    addr = get_ptr_as_int64(
                        scatter_output, row_ptr_base + Int64(sub_lane << Int32(3))
                    )
                    if cutlass.const_expr(self.deterministic_output):
                        st_global_u32(addr, v0)
                        st_global_u32(addr + Int64(4), v1)
                        st_global_u32(addr + Int64(8), v2)
                        st_global_u32(addr + Int64(12), v3)
                    else:
                        red_add_global_bf16x2(addr, v0)
                        red_add_global_bf16x2(addr + Int64(4), v1)
                        red_add_global_bf16x2(addr + Int64(8), v2)
                        red_add_global_bf16x2(addr + Int64(12), v3)
        if cutlass.const_expr(self.use_tma_b):
            cute.arch.fence_view_async_shared()
        cute.arch.sync_threads()
        return stage, stage_phase

    @cute.jit
    def _store_epilogue_m128(
        self,
        scatter_output: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        output_tile: Int32,
        valid_rows: Int32,
    ):
        """Shared out-of-line pipelined SMEM->Global scatter epilogue for M128 (W32-1B).

        Factored out of the compute_m dispatch tree so scatter code is emitted
        ONCE instead of 7-8x, hoists col_base_ptr out of the row loop, pipelines
        LDS(tok[r+8]) with LDS.128(smem[r]) + REDG.E.ADD.BF16x8, and specializes
        vec16_aligned as compile-time const_expr when scatter_n % 8 == 0.
        """
        epi_row_bytes = Int32(272)
        preload_epi_meta = cutlass.const_expr(
            token_map.element_type == cutlass.Int32
            and token_weights.element_type == cutlass.Float32
        )
        epi_tok_base = (
            smem_base + Int32(self.epi_meta_offset)
            if cutlass.const_expr(preload_epi_meta)
            else smem_base + Int32(self.tile_m * 272)
        )
        scatter_n = Int32(scatter_output.shape[1])
        hw = tid >> Int32(4)
        sub_lane = tid & Int32(15)
        col_base_ptr = get_ptr_as_int64(
            scatter_output,
            Int64(output_tile * Int32(self.tile_n) + (sub_lane << Int32(3))),
        )
        row_stride_bytes = Int64(scatter_n) << Int64(1)
        scatter_base_ptr = get_ptr_as_int64(scatter_output, Int64(0))
        static_n_aligned = (
            self.tile_n % 8 == 0
            and isinstance(scatter_output.shape[1], int)
            and (scatter_output.shape[1] % 8 == 0)
        )
        vec16_aligned = (
            ((scatter_base_ptr & Int64(15)) == Int64(0))
            if cutlass.const_expr(static_n_aligned)
            else (
                cutlass.const_expr(self.tile_n % 8 == 0)
                and ((scatter_base_ptr & Int64(15)) == Int64(0))
                and ((scatter_n & Int32(7)) == Int32(0))
            )
        )
        row = hw
        if row < valid_rows:
            tok = ld_shared_u32(epi_tok_base + (row << Int32(2))).to(Int32)
            row_smem = smem_base + row * epi_row_bytes + (sub_lane << Int32(4))
            if vec16_aligned:
                while row < valid_rows:
                    next_row = row + Int32(8)
                    next_tok = Int32(0)
                    if next_row < valid_rows:
                        next_tok = ld_shared_u32(
                            epi_tok_base + (next_row << Int32(2))
                        ).to(Int32)
                    v0, v1, v2, v3 = ld_shared_v4_u32(row_smem)
                    addr = col_base_ptr + Int64(tok) * row_stride_bytes
                    if cutlass.const_expr(self.deterministic_output):
                        st_global_v4_u32(addr, v0, v1, v2, v3)
                    else:
                        red_add_global_v4_bf16x2(addr, v0, v1, v2, v3)
                    row = next_row
                    tok = next_tok
                    row_smem = row_smem + Int32(8 * 272)
            else:
                while row < valid_rows:
                    next_row = row + Int32(8)
                    next_tok = Int32(0)
                    if next_row < valid_rows:
                        next_tok = ld_shared_u32(
                            epi_tok_base + (next_row << Int32(2))
                        ).to(Int32)
                    v0, v1, v2, v3 = ld_shared_v4_u32(row_smem)
                    addr = col_base_ptr + Int64(tok) * row_stride_bytes
                    if cutlass.const_expr(self.deterministic_output):
                        st_global_u32(addr, v0)
                        st_global_u32(addr + Int64(4), v1)
                        st_global_u32(addr + Int64(8), v2)
                        st_global_u32(addr + Int64(12), v3)
                    else:
                        red_add_global_bf16x2(addr, v0)
                        red_add_global_bf16x2(addr + Int64(4), v1)
                        red_add_global_bf16x2(addr + Int64(8), v2)
                        red_add_global_bf16x2(addr + Int64(12), v3)
                    row = next_row
                    tok = next_tok
                    row_smem = row_smem + Int32(8 * 272)

    @cute.jit
    def _dispatch_m128_task(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        scatter_output: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        down_alpha: cute.Tensor,
        global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        source_m_tile: Int32,
        m_half: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        valid_rows: Int32,
        rows_capacity: Int32,
        intermediate_tiles: Int32,
        packed_output_tiles: Int32,
        route_sum: cute.Tensor,
        mbar_base=None,
        l2_policy=None,
        mbar_stage: Int32 = Int32(0),
        mbar_phase: Int32 = Int32(0),
        preloaded_sfb_bases=None,
        preloaded_down_scale=None,
    ):
        task_args = (
            intermediate_u32,
            down_rp,
            down_sfb_rp,
            scatter_output,
            token_map,
            token_weights,
            down_alpha,
            global_scale,
            trellis_lut,
            smem_base,
            tid,
            warp_idx,
            source_m_tile,
            m_half,
            expert_idx,
            output_tile,
            valid_rows,
            rows_capacity,
            intermediate_tiles,
            packed_output_tiles,
            route_sum,
        )
        task_kw = dict(
            mbar_base=mbar_base,
            l2_policy=l2_policy,
            mbar_stage=mbar_stage,
            mbar_phase=mbar_phase,
            skip_global_epilogue=self.icache_opt,
            preloaded_sfb_bases=preloaded_sfb_bases,
            preloaded_down_scale=preloaded_down_scale,
        )
        if cutlass.const_expr(self.tile_m == 32):
            if valid_rows <= Int32(16):
                mbar_stage, mbar_phase = self._run_task_m128(*task_args, 16, **task_kw)
            else:
                mbar_stage, mbar_phase = self._run_task_m128(*task_args, 32, **task_kw)
        elif valid_rows <= Int32(16):
            mbar_stage, mbar_phase = self._run_task_m128(*task_args, 16, **task_kw)
        elif valid_rows <= Int32(32):
            mbar_stage, mbar_phase = self._run_task_m128(*task_args, 32, **task_kw)
        elif valid_rows <= Int32(48):
            mbar_stage, mbar_phase = self._run_task_m128(*task_args, 48, **task_kw)
        elif valid_rows <= Int32(64):
            mbar_stage, mbar_phase = self._run_task_m128(*task_args, 64, **task_kw)
        elif cutlass.const_expr(self.fine_m_ladder) and valid_rows <= Int32(80):
            mbar_stage, mbar_phase = self._run_task_m128(*task_args, 80, **task_kw)
        elif valid_rows <= Int32(96):
            mbar_stage, mbar_phase = self._run_task_m128(*task_args, 96, **task_kw)
        elif cutlass.const_expr(
            self.fine_m_ladder and self.icache_opt
        ) and valid_rows <= Int32(112):
            mbar_stage, mbar_phase = self._run_task_m128(*task_args, 112, **task_kw)
        else:
            mbar_stage, mbar_phase = self._run_task_m128(*task_args, 128, **task_kw)
        if cutlass.const_expr(self.icache_opt):
            self._store_epilogue_m128(
                scatter_output,
                token_map,
                token_weights,
                smem_base,
                tid,
                output_tile,
                valid_rows,
            )
            if cutlass.const_expr(self.use_tma_b):
                cute.arch.fence_view_async_shared()
            cute.arch.sync_threads()
        return mbar_stage, mbar_phase

    @cute.jit
    def _sum_route_partials(
        self,
        route_shared: cute.Tensor,
        route_sum: cute.Tensor,
        group: Int32,
        local_tid: Int32,
        local_warp: Int32,
        route_count: cutlass.Constexpr,
    ):
        lane = local_tid & Int32(31)
        if group == Int32(0) and lane < Int32(4):
            for route_index in cutlass.range_constexpr(route_count):
                for nt in cutlass.range_constexpr(self.tile_n // 32):
                    col = (
                        local_warp * Int32(self.tile_n // 4)
                        + lane * Int32(2)
                        + Int32(nt * 8)
                    )
                    route_sum[nt, 0] = route_sum[nt, 0] + route_shared[
                        Int32(route_index * self.tile_n) + col
                    ].to(cutlass.Float32)
                    route_sum[nt, 1] = route_sum[nt, 1] + route_shared[
                        Int32(route_index * self.tile_n) + col + Int32(1)
                    ].to(cutlass.Float32)

    @cute.kernel
    def kernel(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        scatter_output: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        down_alpha: cute.Tensor,
        global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        intermediate_tiles: cutlass.Int32,
        packed_output_tiles: cutlass.Int32,
        num_pairs: cutlass.Int32,
        task_head: cute.Tensor | None = None,
        p1_task_head: cute.Tensor | None = None,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        _, _, bidz = cute.arch.block_idx()
        _, _, gdimz = cute.arch.grid_dim()
        tid = Int32(tidx)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Uint32, self._region_words * self.fused_groups
                ],
                1024,
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        if cutlass.const_expr(self.w4a8_trellis_lut):
            trellis_lut_u32 = cute.recast_tensor(trellis_lut, cutlass.Uint32)
            lut_copy_i = Int32(tidx)
            while lut_copy_i < Int32(1024):
                st_shared_u32(
                    smem_base
                    + Int32(self.trellis_lut_offset)
                    + (lut_copy_i << Int32(2)),
                    Uint32(trellis_lut_u32[lut_copy_i]),
                )
                lut_copy_i += Int32(self.threads_per_cta)
            cute.arch.sync_threads()

        rows_capacity = Int32(token_map.shape[0])
        output_tiles = packed_output_tiles * Int32(256 // self.tile_n)
        route_sum = cute.make_rmem_tensor((self.tile_n // 32, 2), cutlass.Float32)
        if cutlass.const_expr(self.fused_topk > 0):
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(p1_task_head is not None):
                if Int32(bidz) == Int32(0) and tid == Int32(0):
                    p1_task_head[Int32(0)] = Int32(0)
            route_shared = smem.allocate_tensor(
                cutlass.BFloat16,
                cute.make_layout(self._route_buffer_slots * self.tile_n),
                byte_alignment=16,
            )
            group = tid // Int32(self.threads_per_cta)
            local_tid = tid % Int32(self.threads_per_cta)
            local_warp = warp_idx % Int32(self.num_warps)
            local_shared = cute.make_tensor(
                route_shared.iterator + group * Int32(self.tile_n),
                cute.make_layout(self.tile_n),
            )
            live_tokens = num_pairs // Int32(self.fused_topk)
            task_tail = live_tokens * output_tiles
            task_slot = Int32(bidz)
            while task_slot < task_tail:
                output_tile = task_slot // live_tokens
                token = task_slot % live_tokens
                if cutlass.const_expr(self._route_buffer_slots == self.fused_groups):
                    route_sum.fill(0.0)
                route = Int32(0)
                while route < Int32(self.fused_topk):
                    if cutlass.const_expr(self._route_buffer_slots > self.fused_groups):
                        local_shared = cute.make_tensor(
                            route_shared.iterator
                            + (route + group) * Int32(self.tile_n),
                            cute.make_layout(self.tile_n),
                        )
                    pair0 = token * Int32(self.fused_topk) + route
                    safe_pair0 = cutlass.min(pair0, num_pairs - Int32(1))
                    exp0 = local_expert_id(
                        task_expert[safe_pair0], Int32(down_alpha.shape[0])
                    )
                    valid0 = (
                        route < Int32(self.fused_topk)
                        and exp0 >= Int32(0)
                        and exp0 < Int32(down_alpha.shape[0])
                    )
                    pair1 = pair0 + Int32(1)
                    safe_pair1 = cutlass.min(pair1, num_pairs - Int32(1))
                    exp1 = local_expert_id(
                        task_expert[safe_pair1], Int32(down_alpha.shape[0])
                    )
                    valid1 = (
                        route + Int32(1) < Int32(self.fused_topk)
                        and exp1 >= Int32(0)
                        and exp1 < Int32(down_alpha.shape[0])
                    )
                    if valid0 or valid1:
                        safe_pair = safe_pair0 if group == Int32(0) else safe_pair1
                        expert_idx = exp0 if group == Int32(0) else exp1
                        is_valid = valid0 if group == Int32(0) else valid1
                        valid_rows = Int32(1)
                        if not is_valid:
                            valid_rows = Int32(0)
                            expert_idx = Int32(0)
                        if local_tid < Int32(self.tile_n):
                            local_shared[local_tid] = cutlass.BFloat16(0.0)
                        self._run_task(
                            intermediate_u32,
                            down_rp,
                            down_sfb_rp,
                            scatter_output,
                            token_map,
                            token_weights,
                            down_alpha,
                            global_scale,
                            trellis_lut,
                            smem_base + group * Int32(self._region_words * 4),
                            local_tid,
                            local_warp,
                            safe_pair,
                            Int32(0),
                            expert_idx,
                            output_tile,
                            valid_rows,
                            rows_capacity,
                            intermediate_tiles,
                            packed_output_tiles,
                            local_shared,
                        )
                        if cutlass.const_expr(
                            self._route_buffer_slots == self.fused_groups
                        ):
                            cute.arch.sync_threads()
                            lane = local_tid & Int32(31)
                            if group == Int32(0) and lane < Int32(4):
                                for route_group in cutlass.range_constexpr(
                                    self.fused_groups
                                ):
                                    for nt in cutlass.range_constexpr(
                                        self.tile_n // 32
                                    ):
                                        col = (
                                            local_warp * Int32(self.tile_n // 4)
                                            + lane * Int32(2)
                                            + Int32(nt * 8)
                                        )
                                        route_sum[nt, 0] = route_sum[
                                            nt, 0
                                        ] + route_shared[
                                            Int32(route_group * self.tile_n) + col
                                        ].to(cutlass.Float32)
                                        route_sum[nt, 1] = route_sum[
                                            nt, 1
                                        ] + route_shared[
                                            Int32(route_group * self.tile_n)
                                            + col
                                            + Int32(1)
                                        ].to(cutlass.Float32)
                            cute.arch.sync_threads()
                    elif cutlass.const_expr(
                        self._route_buffer_slots > self.fused_groups
                    ):
                        if local_tid < Int32(self.tile_n):
                            local_shared[local_tid] = cutlass.BFloat16(0.0)
                    route += Int32(self.fused_groups)
                if cutlass.const_expr(self._route_buffer_slots > self.fused_groups):
                    cute.arch.sync_threads()
                    route_sum.fill(0.0)
                    self._sum_route_partials(
                        route_shared,
                        route_sum,
                        group,
                        local_tid,
                        local_warp,
                        self.fused_topk,
                    )
                    # All route readers finish before another task initializes the buffer.
                    cute.arch.sync_threads()
                lane = local_tid & Int32(31)
                if group == Int32(0) and lane < Int32(4):
                    col_base = (
                        output_tile * Int32(self.tile_n)
                        + local_warp * Int32(self.tile_n // 4)
                        + lane * Int32(2)
                    )
                    for nt in cutlass.range_constexpr(self.tile_n // 32):
                        col = col_base + Int32(nt * 8)
                        st_global_u32(
                            get_ptr_as_int64(
                                scatter_output,
                                Int64(token) * Int64(scatter_output.shape[1])
                                + Int64(col),
                            ),
                            pack_f32x2_to_bfloat2(route_sum[nt, 0], route_sum[nt, 1]),
                        )
                task_slot += Int32(gdimz)
            return
        num_experts = Int32(expert_tile_base.shape[0] - 1)
        use_dyn = (
            self.fast_k64_path and self.fused_groups == 1 and task_head is not None
        )
        slot_shared = None
        if cutlass.const_expr(use_dyn):
            slot_shared = smem.allocate_tensor(
                cutlass.Int32,
                cute.make_layout((2,)),
                byte_alignment=16,
            )
        mbar_base = None
        l2_policy_evict_first = None
        l2_policy_normal = None
        if cutlass.const_expr(self.use_tma_b):
            mbar_base = cute.make_ptr(
                cutlass.Int64,
                smem_base + Int32(self.mbar_offset),
                cute.AddressSpace.smem,
                assumed_align=8,
            )
            l2_policy_evict_first = create_l2_evict_first_policy()
            if cutlass.const_expr(self.l2_fix):
                l2_policy_normal = create_l2_evict_normal_policy()
            if tid == Int32(0):
                for s in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(mbar_base + Int32(s), Int32(1))
            cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(p1_task_head is not None):
            if Int32(bidz) == Int32(0) and tid == Int32(0):
                p1_task_head[Int32(0)] = Int32(0)
        source_m_tiles = expert_tile_base[num_experts].to(Int32)
        total_source_halves = source_m_tiles * Int32(self.source_halves)
        task_tail = total_source_halves * output_tiles
        task_slot = Int32(bidz)
        slot_buf = Int32(0)
        claim_tid = Int32(self.threads_per_cta - 1)
        if cutlass.const_expr(use_dyn):
            if task_tail > Int32(0):
                if tid == claim_tid:
                    slot_shared[Int32(0)] = atomic_add_global_i32(
                        get_ptr_as_int64(task_head, Int32(0)), Int32(1)
                    )
                cute.arch.sync_threads()
                task_slot = slot_shared[Int32(0)]
            else:
                if cutlass.const_expr(self.use_tma_b):
                    cute.arch.sync_threads()
                task_slot = task_tail
        elif cutlass.const_expr(self.use_tma_b):
            cute.arch.sync_threads()
        mbar_stage = Int32(0)
        mbar_phase = Int32(0)
        while task_slot < task_tail:
            next_slot_buf = Int32(1) - slot_buf
            if cutlass.const_expr(use_dyn):
                # Overlap next task's global atomicAdd with current task compute
                # using 2-slot ping-pong SMEM on the last thread (never stalling
                # warp 0's TMA issue). _run_task_m128's trailing sync_threads
                # publishes slot_shared[next_slot_buf] with zero extra barriers.
                if tid == claim_tid:
                    next_slot_val = (
                        atomic_add_global_i32(
                            get_ptr_as_int64(task_head, Int32(0)), Int32(1)
                        )
                        if task_slot + Int32(1) < task_tail
                        else task_tail
                    )
                    slot_shared[next_slot_buf] = next_slot_val
            output_tile = Int32(0)
            source_half = Int32(0)
            if cutlass.const_expr(self.fast_k64_path):
                # Strip output_tiles in even groups (default p2_group_n=8 -> 1024 BF16 cols;
                # valid values {4, 8, 10, 20, 40}) so the active
                # scatter_output slice stays L2-resident across all expert
                # scatter-adds while w2 weights remain 1x streamed.
                group_n = Int32(self.p2_group_n)
                full_strips = output_tiles // group_n
                strip_tasks = total_source_halves * group_n
                full_strip_tasks = full_strips * strip_tasks
                if task_slot < full_strip_tasks:
                    strip_idx = task_slot // strip_tasks
                    rem = task_slot % strip_tasks
                    output_tile = strip_idx * group_n + (rem % group_n)
                    source_half = rem // group_n
                else:
                    rem_n = cutlass.max(output_tiles - full_strips * group_n, Int32(1))
                    rem = task_slot - full_strip_tasks
                    output_tile = full_strips * group_n + (rem % rem_n)
                    source_half = rem // rem_n
            else:
                output_tile = task_slot % output_tiles
                source_half = task_slot // output_tiles
            m_half = source_half % Int32(self.source_halves)
            source_m_tile = source_half // Int32(self.source_halves)
            phase1_meta = source_m_tile * intermediate_tiles
            expert_idx = task_expert[phase1_meta].to(Int32)
            l2_policy = l2_policy_evict_first
            valid_rows = task_valid_rows[phase1_meta].to(Int32) - m_half * Int32(
                self.tile_m
            )
            valid_rows = cutlass.min(valid_rows, Int32(self.tile_m))
            valid_rows = cutlass.max(valid_rows, Int32(0))
            if cutlass.const_expr(
                self.use_tma_b and self.l2_fix and self.fast_k64_path
            ):
                # Lockstep-only L2_MULTITILE on P2: enable evict_normal strictly
                # when has_next and both current and next tile have
                # valid_rows == tile_m, avoiding scatter_output L2 eviction.
                next_meta = phase1_meta + intermediate_tiles
                has_lockstep_next = (
                    valid_rows == Int32(self.tile_m)
                    and source_m_tile + Int32(1) < source_m_tiles
                    and task_expert[next_meta].to(Int32) == expert_idx
                    and task_valid_rows[next_meta].to(Int32) >= Int32(self.tile_m)
                )
                l2_policy = (
                    l2_policy_normal if has_lockstep_next else l2_policy_evict_first
                )
            if valid_rows > Int32(0):
                if cutlass.const_expr(self.fast_k64_path):
                    hoisted_down_scale = None
                    hoisted_sfb_bases = None
                    if cutlass.const_expr(
                        self.icache_opt and not self.p2_prologue_overlap
                    ):
                        hoisted_down_scale = down_alpha[expert_idx].to(
                            cutlass.Float32
                        ) * global_scale[
                            0
                            if cutlass.const_expr(global_scale.shape[0] == 1)
                            else expert_idx
                        ].to(cutlass.Float32)
                        if cutlass.const_expr(self.csf_inline):
                            sfb_bounds_smem = smem_base + Int32(self._csf_bounds_offset)
                            self.csf_reader.prefetch_column_bounds_smem(
                                down_sfb_rp.iterator,
                                expert_idx,
                                output_tile,
                                sfb_bounds_smem,
                                tid,
                                num_threads=32,
                                sync_warp_after=True,
                            )
                            csf_r0 = warp_idx * Int32(32) + (
                                (tid & Int32(31)) >> Int32(2)
                            )
                            hoisted_sfb_bases = self.csf_reader.load_lane_bases_packed(
                                down_sfb_rp.iterator,
                                expert_idx,
                                output_tile,
                                csf_r0,
                                row_stride=8,
                                n_fragments=4,
                            )
                    mbar_stage, mbar_phase = self._dispatch_m128_task(
                        intermediate_u32,
                        down_rp,
                        down_sfb_rp,
                        scatter_output,
                        token_map,
                        token_weights,
                        down_alpha,
                        global_scale,
                        trellis_lut,
                        smem_base,
                        tid,
                        warp_idx,
                        source_m_tile,
                        m_half,
                        expert_idx,
                        output_tile,
                        valid_rows,
                        rows_capacity,
                        intermediate_tiles,
                        packed_output_tiles,
                        route_sum,
                        mbar_base=mbar_base,
                        l2_policy=l2_policy,
                        mbar_stage=mbar_stage,
                        mbar_phase=mbar_phase,
                        preloaded_sfb_bases=hoisted_sfb_bases,
                        preloaded_down_scale=hoisted_down_scale,
                    )
                else:
                    task_args = (
                        intermediate_u32,
                        down_rp,
                        down_sfb_rp,
                        scatter_output,
                        token_map,
                        token_weights,
                        down_alpha,
                        global_scale,
                        trellis_lut,
                        smem_base,
                        tid,
                        warp_idx,
                        source_m_tile,
                        m_half,
                        expert_idx,
                        output_tile,
                        valid_rows,
                        rows_capacity,
                        intermediate_tiles,
                        packed_output_tiles,
                        route_sum,
                    )
                    if cutlass.const_expr(
                        self.n64_repacked
                        and self.source_tile_m == 16
                        and not self.w4a8_trellis
                    ):
                        if valid_rows <= Int32(8):
                            self._run_task(*task_args, transpose_grouped=True)
                        else:
                            self._run_task(*task_args)
                    else:
                        self._run_task(*task_args)
            elif cutlass.const_expr(use_dyn):
                cute.arch.sync_threads()
            if cutlass.const_expr(use_dyn):
                task_slot = slot_shared[next_slot_buf]
                slot_buf = next_slot_buf
            else:
                task_slot += Int32(gdimz)


__all__ = ["W4A8MaterializedPhase2Kernel"]
