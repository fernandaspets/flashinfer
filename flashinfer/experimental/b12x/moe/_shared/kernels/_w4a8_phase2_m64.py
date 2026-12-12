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
from b12x.moe._shared.kernels._w4a8_phase1_m64 import (
    _create_l2_policy_for_tile_count,
)

from cutlass.cutlass_dsl import Int32, Int64, Uint8, Uint32

from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    cp_async4_shared_global_l2hint,
    cp_async4_shared_global_zfill,
    cp_async_bulk_g2s_mbar_l2hint,
    cp_async_u32_shared_global,
    cp_async_u32_shared_global_l2hint,
    cp_async_u32_shared_global_zfill,
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v4_u32,
)
from b12x._lib.intrinsics.mma import e2m1x8_to_qmma_e2m1x8, mxfp8_mma_m16n8k32_f32_e2m1
from b12x._lib.intrinsics.atomics import (
    atomic_add_global_i32,
    ld_shared_u32,
    red_add_global_bf16x2,
    red_add_global_v4_bf16x2,
    scatter_add_bf16x2,
)
from b12x._lib.intrinsics.packed import pack_f32x2_to_bfloat2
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


class W4A8MaterializedPhase2M64Kernel:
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
        direct_routes: bool = False,
        fused_topk: int = 0,
        use_pdl: bool = False,
    ):
        self.n64_repacked = bool(n64_repacked)
        self.n64_tail = bool(n64_tail)
        self.direct_routes = bool(direct_routes)
        self.fused_topk = int(fused_topk)
        self.use_pdl = bool(use_pdl)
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
        elif source_tile_m not in (16, 64, 128):
            raise ValueError(
                "materialized phase 2 source_tile_m must be 16, 64, or 128, "
                f"got {source_tile_m}"
            )
        self.fast_k64_src = (
            source_tile_m in (64, 128)
            and self.n64_repacked
            and trellis_bits is None
            and not self.direct_routes
        )
        if source_tile_m in (1, 16):
            self.tile_m = 16
            self.tile_k = type(self).tile_k
            self.num_warps = 4
            self.stages = 2
            self.launch_cta_budget = 2
        elif self.fast_k64_src or (
            source_tile_m == 128 and trellis_bits is None and not self.direct_routes
        ):
            self.tile_m = int(source_tile_m)
            self.tile_k = 64
            self.num_warps = 4
            self.stages = 3
            self.launch_cta_budget = 2
            assert self.fused_groups == 1, (
                "K64 phase 2 work stealing requires single-group CTAs"
            )
        else:
            self.tile_m = type(self).tile_m
            self.tile_k = type(self).tile_k
            self.num_warps = 4
            self.stages = 2
            self.launch_cta_budget = 2
        self.threads_per_cta = self.num_warps * 32
        self.tile_n = type(self).tile_n
        self.use_k64_path = self.fast_k64_src or (
            source_tile_m == 128 and trellis_bits is None and not self.direct_routes
        )
        self.a_row_stride = 64 if self.use_k64_path else self.tile_k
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
        self.use_tma_b = (
            self.use_k64_path
            and self.n64_repacked
            and trellis_bits is None
            and not self.direct_routes
        )
        self.sfb_storage_offset = self.b_storage_offset + self.b_storage_bytes
        self.sfb_stage_bytes = (self.tile_n // 8) * 8 * 4
        self.shared_bytes = self.sfb_storage_offset + self.stages * self.sfb_stage_bytes
        self.mbar_offset = ((self.shared_bytes + 7) // 8) * 8
        if self.use_tma_b:
            self.shared_bytes = self.mbar_offset + self.stages * 8
        self.shared_words = (self.shared_bytes + 3) // 4
        self.source_tile_m = int(source_tile_m)
        self.source_halves = (
            1
            if (self.direct_routes or (self.fast_k64_src and source_tile_m == 64))
            else self.source_tile_m // self.tile_m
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
            is W4A8MaterializedPhase2M64Kernel._trellis_pair_words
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
        assert not (self.use_k64_path and self.fused_groups > 1)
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
        l2_policy=None,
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
                self.csf_reader.stage_compact_1bit(
                    scales.iterator,
                    expert_idx,
                    dst_base,
                    tid,
                    (Int32(0), output_tile, k128_slice),
                    bounds_smem=bounds_smem,
                    l2_policy=l2_policy,
                )
        if cutlass.const_expr(not self.csf_inline):
            source_base = (
                Int64(expert_idx) * Int64(expert_bytes)
                + Int64(output_base)
                + Int64(k128_slice * Int32(512))
            )
            if tile_cols == Int32(4):
                if tid < Int32(128):
                    if cutlass.const_expr(l2_policy is not None):
                        cp_async_u32_shared_global_l2hint(
                            dst_base + tid * Int32(4),
                            get_ptr_as_int64(scales_u8, source_base + Int64(tid * 4)),
                            l2_policy,
                        )
                    else:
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
        # Hoist per-row token_map/token_weights loads outside the nt loop (4x fewer loads/muls).
        for blk in cutlass.range_constexpr(m_blocks):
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
                for nt in cutlass.range_constexpr(n_fragments):
                    col = col_base + Int32(nt * 8)
                    fragment = facc[blk][nt]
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
                for nt in cutlass.range_constexpr(n_fragments):
                    col = col_base + Int32(nt * 8)
                    fragment = facc[blk][nt]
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
        valid_rows: Int32 | None = None,
        row_offset: cutlass.Constexpr[int] = 0,
        mbar_base=None,
        l2_policy=None,
        bounds_smem=None,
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
        physical_row_base = (
            Int64(source_m_tile) * Int64(self.source_tile_m) + Int64(row_offset)
            if cutlass.const_expr(row_offset != 0)
            else Int64(source_m_tile) * Int64(self.source_tile_m)
        )
        k128_slice = k64_slice >> Int32(1)
        k_half = k64_slice & Int32(1)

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
                if cutlass.const_expr(stage_m == 16 and valid_rows is not None):
                    cp_async4_shared_global_zfill(
                        a_base + row * Int32(64) + (physical_vec << Int32(4)),
                        get_ptr_as_int64(intermediate_u32, src_word),
                        Int32(row < valid_rows),
                    )
                else:
                    cp_async4_shared_global(
                        a_base + row * Int32(64) + (physical_vec << Int32(4)),
                        get_ptr_as_int64(intermediate_u32, src_word),
                    )

        if k_half == Int32(0) and tid < Int32(stage_m):
            sf_src = (
                Int64(rows_capacity) * Int64(words_per_row)
                + Int64(k128_slice) * Int64(rows_capacity)
                + physical_row_base
                + Int64(tid)
            )
            if cutlass.const_expr(stage_m == 16 and valid_rows is not None):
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

        if cutlass.const_expr(self.n64_repacked):
            total_output_tiles = packed_output_tiles * Int32(2)
            total_k32 = intermediate_tiles * Int32(4)
            if cutlass.const_expr(self.n64_tail):
                total_k32 -= Int32(2)
            total_output_n = total_output_tiles * Int32(128)
            expert_words = total_output_n * Int32(total_k32 * 4)
            output_base = output_tile * Int32(128 * total_k32 * 4)
            if cutlass.const_expr(self.use_tma_b):
                if tid == Int32(0):
                    source_word = (
                        Int64(expert_idx) * Int64(expert_words)
                        + Int64(output_base)
                        + Int64(k128_slice * Int32(2048))
                        + Int64(k_half * Int32(1024))
                    )
                    mbar_u32 = smem_base + Int32(self.mbar_offset) + stage * Int32(8)
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        mbar_base + stage, Int32(4096)
                    )
                    cp_async_bulk_g2s_mbar_l2hint(
                        b_base,
                        get_ptr_as_int64(down_rp, source_word),
                        Int32(4096),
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
                        if cutlass.const_expr(l2_policy is not None):
                            cp_async4_shared_global_l2hint(
                                dst_addr,
                                get_ptr_as_int64(down_rp, source_word),
                                l2_policy,
                            )
                        else:
                            cp_async4_shared_global(
                                dst_addr,
                                get_ptr_as_int64(down_rp, source_word),
                            )
            if k_half == Int32(0):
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
                    l2_policy=l2_policy,
                )
        else:
            n32_chunks = self.tile_n // 32
            packed_tile = output_tile // Int32(256 // self.tile_n)
            packed_n32 = (output_tile % Int32(256 // self.tile_n)) * Int32(n32_chunks)
            b_tile = (
                expert_idx * packed_output_tiles + packed_tile
            ) * intermediate_tiles + k128_slice
            b_word_base = Int64(b_tile) * Int64(4096)
            for i in cutlass.range_constexpr(
                (2 * n32_chunks * 32 + self.threads_per_cta - 1) // self.threads_per_cta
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
            if k_half == Int32(0):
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
        transpose_grouped: cutlass.Constexpr = False,
        row_offset: cutlass.Constexpr[int] = 0,
        multi_tile_expert: Int32 | None = None,
    ):
        del m_half, trellis_lut, route_sum
        lane = tid & Int32(31)
        q = lane >> Int32(2)
        c = lane & Int32(3)

        total_k64 = intermediate_tiles * Int32(2)
        if cutlass.const_expr(self.n64_repacked and self.n64_tail):
            total_k64 -= Int32(1)

        sfb_bounds_smem = (
            smem_base + Int32(self._csf_bounds_offset)
            if cutlass.const_expr(self.csf_inline and self.n64_repacked)
            else None
        )
        if cutlass.const_expr(self.csf_inline and self.n64_repacked):
            self.csf_reader.prefetch_column_bounds_smem(
                down_sfb_rp.iterator,
                expert_idx,
                output_tile,
                sfb_bounds_smem,
                tid,
                num_threads=32,
                sync_warp_after=not self.use_tma_b,
            )

        mbar_base = None
        if cutlass.const_expr(multi_tile_expert is not None):
            l2_policy = _create_l2_policy_for_tile_count(multi_tile_expert)
        else:
            l2_policy = create_l2_evict_first_policy()
        if cutlass.const_expr(self.use_tma_b):
            mbar_base = cute.make_ptr(
                cutlass.Int64,
                smem_base + Int32(self.mbar_offset),
                cute.AddressSpace.smem,
                assumed_align=8,
            )
            if tid == Int32(0):
                for s in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(mbar_base + Int32(s), Int32(1))
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()

        no_tail_barrier = self.stages >= 3
        preload_slices = self.stages - 2 if no_tail_barrier else self.stages - 1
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
                    Int32(preload_slice),
                    rows_capacity,
                    intermediate_tiles,
                    packed_output_tiles,
                    compute_m,
                    valid_rows=valid_rows,
                    row_offset=row_offset,
                    mbar_base=mbar_base,
                    l2_policy=l2_policy,
                    bounds_smem=sfb_bounds_smem,
                )
            cute.arch.cp_async_commit_group()

        sfb_bases_packed = None
        csf_r0 = (
            (warp_idx * Int32(4) + (lane & Int32(1))) * Int32(8) + q
            if cutlass.const_expr(transpose_grouped)
            else warp_idx * Int32(32) + q
        )
        if cutlass.const_expr(self.csf_inline and self.n64_repacked):
            sfb_bases_packed = self.csf_reader.load_lane_bases_packed(
                down_sfb_rp.iterator,
                expert_idx,
                output_tile,
                csf_r0,
                row_stride=16 if cutlass.const_expr(transpose_grouped) else 8,
                n_fragments=2 if cutlass.const_expr(transpose_grouped) else 4,
            )

        m_blocks = compute_m // 16
        n_fragments = 2 if cutlass.const_expr(transpose_grouped) else 4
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

        k64_slice = Int32(0)
        stage = Int32(0)
        next_stage = Int32(preload_slices)
        stage_phase = Int32(0)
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
                    valid_rows=valid_rows,
                    row_offset=row_offset,
                    mbar_base=mbar_base,
                    l2_policy=l2_policy,
                    bounds_smem=sfb_bounds_smem,
                )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(preload_slices)
            if cutlass.const_expr(self.use_tma_b):
                cute.arch.mbarrier_wait(mbar_base + stage, phase=stage_phase)
            cute.arch.sync_threads()

            k_half = k64_slice & Int32(1)
            scale_shift = Uint32(k_half) * Uint32(16)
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
                        row_stride=16 if cutlass.const_expr(transpose_grouped) else 8,
                        n_fragments=2 if cutlass.const_expr(transpose_grouped) else 4,
                        aligned_v4_codes=not transpose_grouped,
                        hoist_bounds=not transpose_grouped,
                        warp_row_lo=warp_idx << Int32(5),
                        warp_rows=32,
                    )
                else:
                    for nt in cutlass.range_constexpr(n_fragments):
                        n8 = (
                            warp_idx * Int32(4) + Int32(nt * 2) + (lane & Int32(1))
                            if cutlass.const_expr(transpose_grouped)
                            else warp_idx * Int32(4) + Int32(nt)
                        )
                        sfb_reg[nt] = ld_shared_u32(
                            sfb_base + ((n8 * Int32(8) + q) << Int32(2))
                        )
                for blk in cutlass.range_constexpr(m_blocks):
                    sf_row = (
                        q
                        if cutlass.const_expr(transpose_grouped)
                        else Int32(blk * 16) + q + ((lane & Int32(1)) << Int32(3))
                    )
                    asc[blk] = ld_shared_u32(sfa_base + (sf_row << Int32(2)))

            for kb in cutlass.range_constexpr(2):
                w0, w1, w2, w3 = ld_shared_v4_u32(
                    b_base
                    + (((Int32(kb * 4) + warp_idx) * Int32(32) + lane) << Int32(4))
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

                u_phys = (Int32(kb * 2) + (c >> Int32(1))) ^ (q >> Int32(1))
                a_kb_base = (
                    a_base
                    + (q << Int32(6))
                    + (u_phys << Int32(4))
                    + ((c & Int32(1)) << Int32(3))
                )
                if cutlass.const_expr(transpose_grouped):
                    a0, a2 = ld_shared_v2_u32(a_kb_base)
                    asc_val = asc[0] >> scale_shift
                    for nt in cutlass.range_constexpr(n_fragments):
                        fragment = facc[0][nt]
                        d0, d1, d2, d3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                            fragment[0],
                            fragment[1],
                            fragment[2],
                            fragment[3],
                            dn_b0[nt * 2],
                            dn_b0[nt * 2 + 1],
                            dn_b1[nt * 2],
                            dn_b1[nt * 2 + 1],
                            a0,
                            a2,
                            sfb_reg[nt] >> scale_shift,
                            asc_val,
                            bid_a=kb,
                            bid_b=kb,
                        )
                        fragment[0] = d0
                        fragment[1] = d1
                        fragment[2] = d2
                        fragment[3] = d3
                else:
                    a0, a2 = ld_shared_v2_u32(a_kb_base)
                    a1, a3 = ld_shared_v2_u32(a_kb_base + Int32(8 * 64))
                    sfb_sh = (
                        sfb_reg[0] >> scale_shift,
                        sfb_reg[1] >> scale_shift,
                        sfb_reg[2] >> scale_shift,
                        sfb_reg[3] >> scale_shift,
                    )
                    for blk in cutlass.range_constexpr(m_blocks):
                        if cutlass.const_expr(blk + 1 < m_blocks):
                            next_a_lo = a_kb_base + Int32((blk + 1) * 16 * 64)
                            na0, na2 = ld_shared_v2_u32(next_a_lo)
                            na1, na3 = ld_shared_v2_u32(next_a_lo + Int32(8 * 64))
                        asc_val = asc[blk] >> scale_shift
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
                                sfb_sh[nt],
                                bid_a=kb,
                                bid_b=kb,
                            )
                            fragment[0] = d0
                            fragment[1] = d1
                            fragment[2] = d2
                            fragment[3] = d3
                        if cutlass.const_expr(blk + 1 < m_blocks):
                            a0, a1, a2, a3 = na0, na1, na2, na3

            if cutlass.const_expr(self.use_tma_b):
                cute.arch.fence_view_async_shared()
            if cutlass.const_expr(not no_tail_barrier):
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
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        scatter_n = Int32(scatter_output.shape[1])
        physical_row_base = (
            source_m_tile * Int32(self.source_tile_m) + Int32(row_offset)
            if cutlass.const_expr(row_offset != 0)
            else source_m_tile * Int32(self.source_tile_m)
        )
        down_scale = down_alpha[expert_idx].to(cutlass.Float32) * global_scale[
            0 if cutlass.const_expr(global_scale.shape[0] == 1) else expert_idx
        ].to(cutlass.Float32)

        # Pad each 256-byte row to 272 bytes (68 u32s) so 8-row writes and
        # 32-lane row reads are both bank-conflict-free.
        epi_row_bytes = Int32(272)
        epi_tok_base = smem_base + Int32(compute_m * 272)
        epi_scale_base = epi_tok_base + Int32(compute_m * 4)
        epi_scales = cute.make_tensor(
            cute.make_ptr(
                cutlass.Float32,
                epi_scale_base,
                cute.AddressSpace.smem,
                assumed_align=4,
            ),
            cute.make_layout(compute_m),
        )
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

        if cutlass.const_expr(transpose_grouped):
            for nt in cutlass.range_constexpr(n_fragments):
                frag = facc[0][nt]
                p0 = cute.arch.shuffle_sync_bfly(frag[0], offset=4)
                p1 = cute.arch.shuffle_sync_bfly(frag[1], offset=4)
                p2 = cute.arch.shuffle_sync_bfly(frag[2], offset=4)
                p3 = cute.arch.shuffle_sync_bfly(frag[3], offset=4)
                peer = (p0, p1, p2, p3)
                if (q & Int32(1)) == Int32(0):
                    for row_part in cutlass.range_constexpr(2):
                        row = c * Int32(2) + Int32(row_part)
                        if row < valid_rows:
                            sc = epi_scales[row]
                            for half in cutlass.range_constexpr(2):
                                local_col = (
                                    warp_idx * Int32(32) + Int32(nt * 16 + half * 8) + q
                                )
                                idx = half * 2 + row_part
                                st_shared_u32(
                                    smem_base
                                    + row * epi_row_bytes
                                    + (local_col << Int32(1)),
                                    pack_f32x2_to_bfloat2(
                                        sc * frag[idx], sc * peer[idx]
                                    ),
                                )
        else:
            local_col_base = warp_idx * Int32(self.tile_n // 4) + (c << Int32(1))
            for blk in cutlass.range_constexpr(m_blocks):
                row_lo = Int32(blk * 16) + q
                row_hi = row_lo + Int32(8)
                if row_lo < valid_rows:
                    scale_lo = epi_scales[row_lo]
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
                    scale_hi = epi_scales[row_hi]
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
        cute.arch.sync_threads()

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
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(p1_task_head is not None):
            if Int32(bidz) == Int32(0) and tid == Int32(0):
                p1_task_head[Int32(0)] = Int32(0)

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
        source_m_tiles = expert_tile_base[num_experts].to(Int32)
        total_source_halves = source_m_tiles * Int32(self.source_halves)
        task_tail = total_source_halves * output_tiles
        use_dyn = self.use_k64_path and self.fused_groups == 1 and task_head is not None
        slot_shared = None
        if cutlass.const_expr(use_dyn):
            slot_shared = smem.allocate_tensor(
                cutlass.Int32,
                cute.make_layout((1,)),
                byte_alignment=16,
            )
        task_slot = Int32(bidz)
        if cutlass.const_expr(use_dyn):
            if task_tail > Int32(0):
                if tid == Int32(0):
                    slot_shared[Int32(0)] = atomic_add_global_i32(
                        get_ptr_as_int64(task_head, Int32(0)), Int32(1)
                    )
                cute.arch.sync_threads()
                task_slot = slot_shared[Int32(0)]
            else:
                task_slot = task_tail
        while task_slot < task_tail:
            output_tile = Int32(0)
            source_half = Int32(0)
            if cutlass.const_expr(self.use_k64_path):
                # Strip output_tiles in groups of 8 (1024 BF16 cols) so the
                # active scatter_output slice stays L2-resident across all
                # expert scatter-adds while w2 weights remain 1x streamed.
                full_strips_n = output_tiles & Int32(-8)
                strip_tasks = total_source_halves << Int32(3)
                full_strip_tasks = full_strips_n * total_source_halves
                if task_slot < full_strip_tasks:
                    strip_idx = task_slot // strip_tasks
                    rem = task_slot - strip_idx * strip_tasks
                    output_tile = (strip_idx << Int32(3)) + (rem & Int32(7))
                    source_half = rem >> Int32(3)
                else:
                    rem_n = cutlass.max(output_tiles - full_strips_n, Int32(1))
                    rem = task_slot - full_strip_tasks
                    output_tile = full_strips_n + (rem % rem_n)
                    source_half = rem // rem_n
            else:
                output_tile = task_slot % output_tiles
                source_half = task_slot // output_tiles
            m_half = source_half % Int32(self.source_halves)
            source_m_tile = source_half // Int32(self.source_halves)
            phase1_meta = source_m_tile * intermediate_tiles
            expert_idx = task_expert[phase1_meta].to(Int32)
            max_task_rows = (
                self.source_tile_m
                if (self.fast_k64_src and self.source_tile_m == 64)
                else self.tile_m
            )
            valid_rows = task_valid_rows[phase1_meta].to(Int32) - m_half * Int32(
                self.tile_m
            )
            valid_rows = cutlass.min(valid_rows, Int32(max_task_rows))
            valid_rows = cutlass.max(valid_rows, Int32(0))
            if valid_rows > Int32(0):
                multi_tile_expert = Int32(0)
                if expert_idx >= Int32(0) and expert_idx < num_experts:
                    multi_tile_expert = Int32(
                        (
                            expert_tile_base[expert_idx + Int32(1)].to(Int32)
                            - expert_tile_base[expert_idx].to(Int32)
                        )
                        > Int32(1)
                    )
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
                elif cutlass.const_expr(self.use_k64_path and self.source_tile_m == 64):
                    if valid_rows <= Int32(8):
                        self._run_task_m128(
                            *task_args,
                            16,
                            transpose_grouped=True,
                            multi_tile_expert=multi_tile_expert,
                        )
                    elif valid_rows <= Int32(16):
                        self._run_task_m128(
                            *task_args, 16, multi_tile_expert=multi_tile_expert
                        )
                    elif valid_rows <= Int32(32):
                        self._run_task_m128(
                            *task_args, 32, multi_tile_expert=multi_tile_expert
                        )
                    elif valid_rows <= Int32(48):
                        self._run_task_m128(
                            *task_args, 48, multi_tile_expert=multi_tile_expert
                        )
                    else:
                        self._run_task_m128(
                            *task_args, 64, multi_tile_expert=multi_tile_expert
                        )
                elif cutlass.const_expr(self.tile_m == 128):
                    if cutlass.const_expr(self.n64_repacked and not self.w4a8_trellis):
                        if valid_rows <= Int32(8):
                            self._run_task_m128(
                                *task_args,
                                16,
                                transpose_grouped=True,
                                multi_tile_expert=multi_tile_expert,
                            )
                        elif valid_rows <= Int32(16):
                            self._run_task_m128(
                                *task_args, 16, multi_tile_expert=multi_tile_expert
                            )
                        elif valid_rows <= Int32(32):
                            self._run_task_m128(
                                *task_args, 32, multi_tile_expert=multi_tile_expert
                            )
                        elif valid_rows <= Int32(48):
                            self._run_task_m128(
                                *task_args, 48, multi_tile_expert=multi_tile_expert
                            )
                        elif valid_rows <= Int32(64):
                            self._run_task_m128(
                                *task_args, 64, multi_tile_expert=multi_tile_expert
                            )
                        elif valid_rows <= Int32(80):
                            self._run_task_m128(
                                *task_args, 80, multi_tile_expert=multi_tile_expert
                            )
                        elif valid_rows <= Int32(96):
                            self._run_task_m128(
                                *task_args, 96, multi_tile_expert=multi_tile_expert
                            )
                        else:
                            self._run_task_m128(
                                *task_args, 128, multi_tile_expert=multi_tile_expert
                            )
                    else:
                        if valid_rows <= Int32(16):
                            self._run_task_m128(
                                *task_args, 16, multi_tile_expert=multi_tile_expert
                            )
                        elif valid_rows <= Int32(32):
                            self._run_task_m128(
                                *task_args, 32, multi_tile_expert=multi_tile_expert
                            )
                        elif valid_rows <= Int32(48):
                            self._run_task_m128(
                                *task_args, 48, multi_tile_expert=multi_tile_expert
                            )
                        elif valid_rows <= Int32(64):
                            self._run_task_m128(
                                *task_args, 64, multi_tile_expert=multi_tile_expert
                            )
                        elif valid_rows <= Int32(80):
                            self._run_task_m128(
                                *task_args, 80, multi_tile_expert=multi_tile_expert
                            )
                        elif valid_rows <= Int32(96):
                            self._run_task_m128(
                                *task_args, 96, multi_tile_expert=multi_tile_expert
                            )
                        else:
                            self._run_task_m128(
                                *task_args, 128, multi_tile_expert=multi_tile_expert
                            )
                else:
                    self._run_task(*task_args)
            if cutlass.const_expr(use_dyn):
                if cutlass.const_expr(self.use_k64_path):
                    # _run_task_m128 already ends with sync_threads() when valid_rows > 0.
                    if valid_rows <= Int32(0):
                        cute.arch.sync_threads()
                else:
                    cute.arch.sync_threads()
                if tid == Int32(0):
                    slot_shared[Int32(0)] = atomic_add_global_i32(
                        get_ptr_as_int64(task_head, Int32(0)), Int32(1)
                    )
                cute.arch.sync_threads()
                task_slot = slot_shared[Int32(0)]
            else:
                task_slot += Int32(gdimz)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


__all__ = ["W4A8MaterializedPhase2M64Kernel"]
