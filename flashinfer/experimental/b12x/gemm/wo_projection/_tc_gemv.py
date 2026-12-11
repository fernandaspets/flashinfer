"""Single-launch SM120a Grouped MXFP8 A16 Tensor-Core GEMV for WO-A (+ optional fused inv-RoPE).

Streams grouped MXFP8 WO-A weights [groups, rank, group_width] + F8_128x4 UE8M0
block scales directly from global memory, optionally inverse-rotates the trailing
``rope_dim`` elements of each head in registers via 128-bit coalesced cos/sin loads,
contracts against up to 32 BF16 token rows via ``bf16_mma_m16n8k16_f32``, and writes
contiguous ``[tokens, groups * rank]`` BF16 intermediate activations directly for
``MXFP8MultiRowTCGemvKernel`` (WO-B).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.dsmem import ld_dsm_v4_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_v4_f32,
    shared_ptr_to_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import (
    cuda_stream_from_int_or_current,
    current_cuda_stream,
    zero_u32_async,
)
from b12x._lib.utils.dsmem import (
    SM120_DSMEM_CLUSTER_SIZES,
    dsmem_partials_smem_bytes,
    sm120_dsmem_auto_enabled,
    sm120_dsmem_auto_requires_single_wave,
    sm120_dsmem_cluster_feasible,
    validate_launcher_dsmem_cluster,
)
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled, sm120_decode_pdl_default
from b12x._lib.utils.pointers import make_ptr
from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
    _atomic_add_gpu_u32,
    _e4m3x4_scaled_to_bf16x2x2_sm120,
    _f8_128x4_offset,
    _ld_global_cg_v4_f32,
    _load_u8,
    _load_v4_u32,
    _load_w_v8_u32,
    _load_x_v8_u32,
    _permute_v8_to_k64_pair,
    _st_global_release_u32,
    _st_global_wb_v4_f32,
    _ue8m0_to_bf16x2_sm120,
    effective_mxfp8_tc_gemv_warps,
)

_LANES = 32


def _align_up(value: int, alignment: int = 256) -> int:
    return ((int(value) + alignment - 1) // alignment) * alignment


def wo_a16_tc_gemv_tmp_bytes(max_tokens: int, groups: int, rank: int) -> int:
    return _align_up(int(max_tokens) * int(groups) * int(rank) * 2, 256)


def wo_a16_tc_gemv_splitk_bytes(
    max_tokens: int, groups: int, rank: int, split_k: int
) -> int:
    if int(split_k) <= 1:
        return 0
    n_blocks = int(groups) * ((int(rank) + 15) // 16)
    m_tiles = (int(max_tokens) + 7) // 8
    return _align_up(n_blocks * int(split_k) * m_tiles * 128 * 4, 256)


def wo_a16_tc_gemv_flags_bytes(groups: int, rank: int, split_k: int) -> int:
    if int(split_k) <= 1:
        return 0
    return int(groups) * ((int(rank) + 15) // 16) * 4


def wo_a16_tc_gemv_scratch_bytes(
    max_tokens: int, groups: int, rank: int, split_k: int = 1
) -> int:
    """Return total caller-owned scratch bytes (tmp + aligned split-K partials + flags)."""
    return (
        wo_a16_tc_gemv_tmp_bytes(max_tokens, groups, rank)
        + wo_a16_tc_gemv_splitk_bytes(max_tokens, groups, rank, split_k)
        + _align_up(wo_a16_tc_gemv_flags_bytes(groups, rank, split_k), 256)
    )


@dsl_user_op
def _ld_global_nc_v4_f32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _inv_rotate_bf16x2(
    packed: Uint32, cos_v: Float32, sin_v: Float32, *, loc=None, ip=None
) -> Uint32:
    """Inverse-rotate one interleaved BF16 pair (a, b) with FP32 (cos, sin) -> BF16x2."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(packed).ir_value(loc=loc, ip=ip),
                Float32(cos_v).ir_value(loc=loc, ip=ip),
                Float32(sin_v).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .b32 lo_bits, hi_bits;
                .reg .f32 a, b, ra, rb;
                shl.b32 lo_bits, $1, 16;
                and.b32 hi_bits, $1, 0xffff0000;
                mov.b32 a, lo_bits;
                mov.b32 b, hi_bits;
                mul.f32 ra, a, $2;
                fma.rn.f32 ra, b, $3, ra;
                mul.f32 rb, b, $2;
                neg.f32 a, a;
                fma.rn.f32 rb, a, $3, rb;
                cvt.rn.bf16x2.f32 $0, rb, ra;
            }""",
            "=r,r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class GroupedWoaTCGemvKernel:
    """Single-launch grouped MXFP8 A16 TC-GEMV for WO-A with optional fused inverse RoPE."""

    def __init__(
        self,
        groups: int,
        rank: int,
        group_width: int,
        max_m_tiles: int,
        split_k: int = 1,
        warps: int = 8,
        fuse_inv_rope: bool = False,
        head_dim: int = 512,
        nope_dim: int = 448,
        rope_dim: int = 64,
        positions_dtype: str = "int64",
        use_pdl: bool = False,
        use_dsmem: bool = False,
    ):
        self.groups = int(groups)
        self.rank = int(rank)
        self.k = int(group_width)
        self.max_m_tiles = int(max_m_tiles)
        self.split_k = int(split_k)
        self.fuse_inv_rope = bool(fuse_inv_rope)
        self.use_pdl = bool(use_pdl)
        self.use_dsmem = bool(use_dsmem)
        if self.use_dsmem and self.split_k not in SM120_DSMEM_CLUSTER_SIZES:
            raise ValueError(
                f"DSMEM cluster split-K requires split_k in {SM120_DSMEM_CLUSTER_SIZES}, got {self.split_k}"
            )
        self.head_dim = int(head_dim)
        self.nope_dim = int(nope_dim)
        self.rope_dim = int(rope_dim)
        self.half_rope = self.rope_dim // 2
        self.positions_is_i64 = positions_dtype == "int64"
        self.n_blocks_per_group = (self.rank + 15) // 16
        self.total_n_blocks = self.groups * self.n_blocks_per_group
        self.total_out_cols = self.groups * self.rank
        self.k_blocks4 = (self.k // 32 + 3) // 4
        self.s_group_bytes = ((self.rank + 127) // 128) * self.k_blocks4 * 512
        self.w_group_bytes = self.rank * self.k
        self.chunks_per_split = (self.k // 64) // self.split_k
        self.warps = effective_mxfp8_tc_gemv_warps(self.k, self.split_k, warps)
        self.chunks_per_warp = self.chunks_per_split // self.warps

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "partials": cute.struct.Align[
                cute.struct.MemRange[
                    Float32, self.warps * _LANES * 4 * self.max_m_tiles
                ],
                16,
            ],
            "last": cute.struct.Align[cute.struct.MemRange[Uint32, 1], 4],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        positions: cute.Pointer,
        cos_sin: cute.Pointer,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        cos_sin_stride: Int64,
        stream: cuda.CUstream,
    ):
        launch_call = self.kernel(
            x,
            cute.make_tensor(positions, cute.make_layout((Int64(1) << Int64(30),))),
            cos_sin,
            w_u8,
            s_u8,
            cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(50),))),
            scratch,
            flags,
            rows,
            cos_sin_stride,
        )
        if cutlass.const_expr(self.use_dsmem):
            launch_call.launch(
                grid=(self.total_n_blocks, self.split_k, 1),
                block=(self.warps * _LANES, 1, 1),
                cluster=(1, self.split_k, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )
        else:
            launch_call.launch(
                grid=(self.total_n_blocks, self.split_k, 1),
                block=(self.warps * _LANES, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        positions: cute.Tensor,
        cos_sin: cute.Pointer,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Tensor,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        cos_sin_stride: Int64,
    ):
        tid, _, _ = cute.arch.thread_idx()
        gn_tile, k_split, _ = cute.arch.block_idx()
        warp = Int32(tid) // _LANES
        lane = Int32(tid) % _LANES
        group = lane // 4
        quad = lane % 4

        g_idx = Int32(gn_tile) // Int32(self.n_blocks_per_group)
        n_local = Int32(gn_tile) - g_idx * Int32(self.n_blocks_per_group)
        first_n = n_local * Int32(16)
        row_a = cutlass.min(first_n + group, Int32(self.rank - 1))
        row_b = cutlass.min(first_n + group + 8, Int32(self.rank - 1))

        w_base = Int64(w_u8.toint()) + Int64(g_idx) * Int64(self.w_group_bytes)
        s_base = Int64(s_u8.toint()) + Int64(g_idx) * Int64(self.s_group_bytes)
        x_base = Int64(x.toint()) + Int64(g_idx) * Int64(self.k * 2)
        x_row_bytes = Int64(self.groups * self.k * 2)
        cs_base = Int64(cos_sin.toint())

        wa_row_base = w_base + Int64(row_a) * Int64(self.k)
        wb_row_base = w_base + Int64(row_b) * Int64(self.k)
        x_bases = [
            x_base + Int64(cutlass.min(Int32(mt * 8) + group, rows - 1)) * x_row_bytes
            for mt in range(self.max_m_tiles)
        ]

        acc = cute.make_rmem_tensor((self.max_m_tiles, 4), Float32)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            for e in cutlass.range_constexpr(4):
                acc[mt, e] = Float32(0.0)

        split_chunk_base = Int32(k_split) * self.chunks_per_split
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        # Hoist per-row cos/sin base pointers strictly AFTER griddepcontrol_wait()
        # so PDL ACQBULK precedes all global loads.
        row_cs_bases = []
        if cutlass.const_expr(self.fuse_inv_rope):
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                token = cutlass.min(Int32(mt * 8) + group, rows - 1)
                pos = Int64(positions[token])
                row_cs_bases.append(cs_base + pos * cos_sin_stride * Int64(4))

        head_dim_pow2 = self.fuse_inv_rope and (
            (self.head_dim & (self.head_dim - 1)) == 0
        )
        use_v8_exact_pipe = (
            self.chunks_per_warp >= 4 and (self.chunks_per_warp % 2) == 0
        )
        aligned_32b = (
            (wa_row_base | wb_row_base | x_base | x_row_bytes) & Int64(31)
        ) == Int64(0)

        if cutlass.const_expr(use_v8_exact_pipe) and aligned_32b:
            pair_count = self.chunks_per_warp // 2
            g_lane_base = group * Int32(4)
            src1 = g_lane_base + (
                Int32(2)
                if quad == Int32(0)
                else (
                    Int32(0)
                    if quad == Int32(1)
                    else (Int32(1) if quad == Int32(2) else Int32(2))
                )
            )
            src2 = g_lane_base + (
                Int32(0)
                if quad == Int32(0)
                else (
                    Int32(2)
                    if quad == Int32(1)
                    else (Int32(3) if quad == Int32(2) else Int32(1))
                )
            )
            p_chunk0 = split_chunk_base + warp * self.chunks_per_warp
            p_k_base = p_chunk0 * Int32(64)
            p_w_off = Int64(p_k_base + quad * Int32(32))
            p_sf0 = p_chunk0 * Int32(2) + (quad >> Int32(1))
            p_sf1 = (p_chunk0 + Int32(1)) * Int32(2) + (quad >> Int32(1))

            wa_cur = _load_w_v8_u32(wa_row_base + p_w_off, self.use_pdl)
            wb_cur = _load_w_v8_u32(wb_row_base + p_w_off, self.use_pdl)
            sa0_cur = _ue8m0_to_bf16x2_sm120(
                _load_u8(
                    s_base + _f8_128x4_offset(row_a, p_sf0, self.k_blocks4),
                    self.use_pdl,
                )
            )
            sb0_cur = _ue8m0_to_bf16x2_sm120(
                _load_u8(
                    s_base + _f8_128x4_offset(row_b, p_sf0, self.k_blocks4),
                    self.use_pdl,
                )
            )
            sa1_cur = _ue8m0_to_bf16x2_sm120(
                _load_u8(
                    s_base + _f8_128x4_offset(row_a, p_sf1, self.k_blocks4),
                    self.use_pdl,
                )
            )
            sb1_cur = _ue8m0_to_bf16x2_sm120(
                _load_u8(
                    s_base + _f8_128x4_offset(row_b, p_sf1, self.k_blocks4),
                    self.use_pdl,
                )
            )

            for pair_idx in cutlass.range_constexpr(pair_count):
                chunk0 = (
                    split_chunk_base + warp * self.chunks_per_warp + Int32(pair_idx * 2)
                )
                pa_c0, pa_c1 = _permute_v8_to_k64_pair(wa_cur, quad, src1, src2)
                pb_c0, pb_c1 = _permute_v8_to_k64_pair(wb_cur, quad, src1, src2)
                sa_c0, sb_c0 = sa0_cur, sb0_cur
                sa_c1, sb_c1 = sa1_cur, sb1_cur

                if cutlass.const_expr(pair_idx + 1 < pair_count):
                    n_chunk0 = (
                        split_chunk_base
                        + warp * self.chunks_per_warp
                        + Int32((pair_idx + 1) * 2)
                    )
                    n_w_off = Int64(n_chunk0 * Int32(64) + quad * Int32(32))
                    n_sf0 = n_chunk0 * Int32(2) + (quad >> Int32(1))
                    n_sf1 = (n_chunk0 + Int32(1)) * Int32(2) + (quad >> Int32(1))
                    wa_cur = _load_w_v8_u32(wa_row_base + n_w_off, self.use_pdl)
                    wb_cur = _load_w_v8_u32(wb_row_base + n_w_off, self.use_pdl)
                    sa0_cur = _ue8m0_to_bf16x2_sm120(
                        _load_u8(
                            s_base + _f8_128x4_offset(row_a, n_sf0, self.k_blocks4),
                            self.use_pdl,
                        )
                    )
                    sb0_cur = _ue8m0_to_bf16x2_sm120(
                        _load_u8(
                            s_base + _f8_128x4_offset(row_b, n_sf0, self.k_blocks4),
                            self.use_pdl,
                        )
                    )
                    sa1_cur = _ue8m0_to_bf16x2_sm120(
                        _load_u8(
                            s_base + _f8_128x4_offset(row_a, n_sf1, self.k_blocks4),
                            self.use_pdl,
                        )
                    )
                    sb1_cur = _ue8m0_to_bf16x2_sm120(
                        _load_u8(
                            s_base + _f8_128x4_offset(row_b, n_sf1, self.k_blocks4),
                            self.use_pdl,
                        )
                    )

                for c_sub in cutlass.range_constexpr(2):
                    pa = pa_c0 if cutlass.const_expr(c_sub == 0) else pa_c1
                    pb = pb_c0 if cutlass.const_expr(c_sub == 0) else pb_c1
                    sa = sa_c0 if cutlass.const_expr(c_sub == 0) else sa_c1
                    sb = sb_c0 if cutlass.const_expr(c_sub == 0) else sb_c1
                    k_col = (chunk0 + Int32(c_sub)) * Int32(64) + quad * Int32(16)
                    x_off = Int64(k_col) * Int64(2)

                    wa0_h0, wa1_h0 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa[0], sa)
                    wa2_h0, wa3_h0 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa[1], sa)
                    wb0_h0, wb1_h0 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb[0], sb)
                    wb2_h0, wb3_h0 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb[1], sb)
                    wa0_h1, wa1_h1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa[2], sa)
                    wa2_h1, wa3_h1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa[3], sa)
                    wb0_h1, wb1_h1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb[2], sb)
                    wb2_h1, wb3_h1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb[3], sb)

                    if cutlass.const_expr(head_dim_pow2):
                        hd0 = k_col & Int32(self.head_dim - 1)
                        hd1 = (k_col + Int32(8)) & Int32(self.head_dim - 1)
                    else:
                        hd0 = k_col % Int32(self.head_dim)
                        hd1 = (k_col + Int32(8)) % Int32(self.head_dim)

                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        xv = _load_x_v8_u32(x_bases[mt] + x_off, self.use_pdl)
                        x0, x1, x2, x3 = xv[0], xv[1], xv[2], xv[3]
                        x4, x5, x6, x7 = xv[4], xv[5], xv[6], xv[7]
                        if cutlass.const_expr(self.fuse_inv_rope):
                            if hd0 >= Int32(self.nope_dim):
                                pair0 = (hd0 - Int32(self.nope_dim)) >> Int32(1)
                                row_cs = row_cs_bases[mt]
                                if cutlass.const_expr(self.use_pdl):
                                    c0, c1, c2, c3 = ld_global_v4_f32(
                                        row_cs + Int64(pair0) * Int64(4)
                                    )
                                    s0, s1, s2, s3 = ld_global_v4_f32(
                                        row_cs
                                        + Int64(self.half_rope + pair0) * Int64(4)
                                    )
                                else:
                                    c0, c1, c2, c3 = _ld_global_nc_v4_f32(
                                        row_cs + Int64(pair0) * Int64(4)
                                    )
                                    s0, s1, s2, s3 = _ld_global_nc_v4_f32(
                                        row_cs
                                        + Int64(self.half_rope + pair0) * Int64(4)
                                    )
                                x0 = _inv_rotate_bf16x2(x0, c0, s0)
                                x1 = _inv_rotate_bf16x2(x1, c1, s1)
                                x2 = _inv_rotate_bf16x2(x2, c2, s2)
                                x3 = _inv_rotate_bf16x2(x3, c3, s3)
                            if hd1 >= Int32(self.nope_dim):
                                pair1 = (hd1 - Int32(self.nope_dim)) >> Int32(1)
                                row_cs = row_cs_bases[mt]
                                if cutlass.const_expr(self.use_pdl):
                                    c0, c1, c2, c3 = ld_global_v4_f32(
                                        row_cs + Int64(pair1) * Int64(4)
                                    )
                                    s0, s1, s2, s3 = ld_global_v4_f32(
                                        row_cs
                                        + Int64(self.half_rope + pair1) * Int64(4)
                                    )
                                else:
                                    c0, c1, c2, c3 = _ld_global_nc_v4_f32(
                                        row_cs + Int64(pair1) * Int64(4)
                                    )
                                    s0, s1, s2, s3 = _ld_global_nc_v4_f32(
                                        row_cs
                                        + Int64(self.half_rope + pair1) * Int64(4)
                                    )
                                x4 = _inv_rotate_bf16x2(x4, c0, s0)
                                x5 = _inv_rotate_bf16x2(x5, c1, s1)
                                x6 = _inv_rotate_bf16x2(x6, c2, s2)
                                x7 = _inv_rotate_bf16x2(x7, c3, s3)
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            acc[mt, 0],
                            acc[mt, 1],
                            acc[mt, 2],
                            acc[mt, 3],
                            wa0_h0,
                            wb0_h0,
                            wa1_h0,
                            wb1_h0,
                            x0,
                            x1,
                        )
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            a0,
                            a1,
                            a2,
                            a3,
                            wa2_h0,
                            wb2_h0,
                            wa3_h0,
                            wb3_h0,
                            x2,
                            x3,
                        )
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            a0,
                            a1,
                            a2,
                            a3,
                            wa0_h1,
                            wb0_h1,
                            wa1_h1,
                            wb1_h1,
                            x4,
                            x5,
                        )
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            a0,
                            a1,
                            a2,
                            a3,
                            wa2_h1,
                            wb2_h1,
                            wa3_h1,
                            wb3_h1,
                            x6,
                            x7,
                        )
                        acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = a0, a1, a2, a3
                if cutlass.const_expr(pair_idx + 1 < pair_count):
                    cute.arch.sync_warp()
        else:
            for step in cutlass.range_constexpr(self.chunks_per_warp):
                chunk = split_chunk_base + warp * self.chunks_per_warp + step
                k_col = chunk * Int32(64) + quad * Int32(16)
                sf_g = chunk * Int32(2) + (quad >> Int32(1))
                w_off = Int64(k_col)
                x_off = Int64(k_col) * Int64(2)

                pa0, pa1, pa2, pa3 = _load_v4_u32(wa_row_base + w_off, self.use_pdl)
                pb0, pb1, pb2, pb3 = _load_v4_u32(wb_row_base + w_off, self.use_pdl)
                sa = _ue8m0_to_bf16x2_sm120(
                    _load_u8(
                        s_base + _f8_128x4_offset(row_a, sf_g, self.k_blocks4),
                        self.use_pdl,
                    )
                )
                sb = _ue8m0_to_bf16x2_sm120(
                    _load_u8(
                        s_base + _f8_128x4_offset(row_b, sf_g, self.k_blocks4),
                        self.use_pdl,
                    )
                )

                for half in cutlass.range_constexpr(2):
                    wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pa0 if cutlass.const_expr(half == 0) else pa2, sa
                    )
                    wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pa1 if cutlass.const_expr(half == 0) else pa3, sa
                    )
                    wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pb0 if cutlass.const_expr(half == 0) else pb2, sb
                    )
                    wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pb1 if cutlass.const_expr(half == 0) else pb3, sb
                    )
                    h_off = x_off + Int64(half * 16)
                    if cutlass.const_expr(head_dim_pow2):
                        head_d = (k_col + Int32(half * 8)) & Int32(self.head_dim - 1)
                    else:
                        head_d = (k_col + Int32(half * 8)) % Int32(self.head_dim)
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        px = x_bases[mt] + h_off
                        x0, x1, x2, x3 = _load_v4_u32(px, self.use_pdl)
                        if cutlass.const_expr(self.fuse_inv_rope):
                            if head_d >= Int32(self.nope_dim):
                                pair0 = (head_d - Int32(self.nope_dim)) >> Int32(1)
                                row_cs = row_cs_bases[mt]
                                if cutlass.const_expr(self.use_pdl):
                                    c0, c1, c2, c3 = ld_global_v4_f32(
                                        row_cs + Int64(pair0) * Int64(4)
                                    )
                                    s0, s1, s2, s3 = ld_global_v4_f32(
                                        row_cs
                                        + Int64(self.half_rope + pair0) * Int64(4)
                                    )
                                else:
                                    c0, c1, c2, c3 = _ld_global_nc_v4_f32(
                                        row_cs + Int64(pair0) * Int64(4)
                                    )
                                    s0, s1, s2, s3 = _ld_global_nc_v4_f32(
                                        row_cs
                                        + Int64(self.half_rope + pair0) * Int64(4)
                                    )
                                x0 = _inv_rotate_bf16x2(x0, c0, s0)
                                x1 = _inv_rotate_bf16x2(x1, c1, s1)
                                x2 = _inv_rotate_bf16x2(x2, c2, s2)
                                x3 = _inv_rotate_bf16x2(x3, c3, s3)
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            acc[mt, 0],
                            acc[mt, 1],
                            acc[mt, 2],
                            acc[mt, 3],
                            wa0,
                            wb0,
                            wa1,
                            wb1,
                            x0,
                            x1,
                        )
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            a0,
                            a1,
                            a2,
                            a3,
                            wa2,
                            wb2,
                            wa3,
                            wb3,
                            x2,
                            x3,
                        )
                        acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = a0, a1, a2, a3

        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        partials = storage.partials.get_tensor(
            cute.make_layout((self.warps * _LANES * 4 * self.max_m_tiles,))
        )
        if cutlass.const_expr(self.warps > 1):
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                base = ((mt * self.warps + warp) * _LANES + lane) * 4
                for e in cutlass.range_constexpr(4):
                    partials[base + e] = acc[mt, e]
            cute.arch.sync_threads()

        g_col_base = g_idx * Int32(self.rank)
        if cutlass.const_expr(self.split_k == 1):
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                if warp == Int32(mt % self.warps):
                    t0 = (
                        acc[mt, 0]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t1 = (
                        acc[mt, 1]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t2 = (
                        acc[mt, 2]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t3 = (
                        acc[mt, 3]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    if cutlass.const_expr(self.warps > 1):
                        for w_i in cutlass.range_constexpr(self.warps):
                            pbase = ((mt * self.warps + w_i) * _LANES + lane) * 4
                            t0 = t0 + partials[pbase + 0]
                            t1 = t1 + partials[pbase + 1]
                            t2 = t2 + partials[pbase + 2]
                            t3 = t3 + partials[pbase + 3]
                    f_lo = first_n + group
                    f_hi = first_n + group + 8
                    r0 = Int32(mt * 8) + quad * 2
                    r1 = r0 + 1
                    if f_lo < self.rank:
                        if r0 < rows:
                            out[
                                Int64(r0) * Int64(self.total_out_cols)
                                + Int64(g_col_base + f_lo)
                            ] = t0.to(BFloat16)
                        if r1 < rows:
                            out[
                                Int64(r1) * Int64(self.total_out_cols)
                                + Int64(g_col_base + f_lo)
                            ] = t1.to(BFloat16)
                    if f_hi < self.rank:
                        if r0 < rows:
                            out[
                                Int64(r0) * Int64(self.total_out_cols)
                                + Int64(g_col_base + f_hi)
                            ] = t2.to(BFloat16)
                        if r1 < rows:
                            out[
                                Int64(r1) * Int64(self.total_out_cols)
                                + Int64(g_col_base + f_hi)
                            ] = t3.to(BFloat16)
        elif cutlass.const_expr(self.use_dsmem):
            partials_addr = shared_ptr_to_u32(storage.partials.data_ptr())
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                if warp == Int32(mt % self.warps):
                    t0 = (
                        acc[mt, 0]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t1 = (
                        acc[mt, 1]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t2 = (
                        acc[mt, 2]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t3 = (
                        acc[mt, 3]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    if cutlass.const_expr(self.warps > 1):
                        for w_i in cutlass.range_constexpr(self.warps):
                            pbase = ((mt * self.warps + w_i) * _LANES + lane) * 4
                            t0 = t0 + partials[pbase + 0]
                            t1 = t1 + partials[pbase + 1]
                            t2 = t2 + partials[pbase + 2]
                            t3 = t3 + partials[pbase + 3]
                    p_out = (mt * self.warps * _LANES + lane) * 4
                    partials[p_out + 0] = t0
                    partials[p_out + 1] = t1
                    partials[p_out + 2] = t2
                    partials[p_out + 3] = t3
            cute.arch.sync_threads()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if Int32(k_split) == Int32(0):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    if warp == Int32(mt % self.warps):
                        s0 = Float32(0.0)
                        s1 = Float32(0.0)
                        s2 = Float32(0.0)
                        s3 = Float32(0.0)
                        dsm_off = partials_addr + Int32(
                            (mt * self.warps * _LANES + lane) * 16
                        )
                        for sp in cutlass.range_constexpr(self.split_k):
                            v0, v1, v2, v3 = ld_dsm_v4_f32(dsm_off, Int32(sp))
                            s0 = s0 + v0
                            s1 = s1 + v1
                            s2 = s2 + v2
                            s3 = s3 + v3
                        f_lo = first_n + group
                        f_hi = first_n + group + 8
                        r0 = Int32(mt * 8) + quad * 2
                        r1 = r0 + 1
                        if f_lo < self.rank:
                            if r0 < rows:
                                out[
                                    Int64(r0) * Int64(self.total_out_cols)
                                    + Int64(g_col_base + f_lo)
                                ] = s0.to(BFloat16)
                            if r1 < rows:
                                out[
                                    Int64(r1) * Int64(self.total_out_cols)
                                    + Int64(g_col_base + f_lo)
                                ] = s1.to(BFloat16)
                        if f_hi < self.rank:
                            if r0 < rows:
                                out[
                                    Int64(r0) * Int64(self.total_out_cols)
                                    + Int64(g_col_base + f_hi)
                                ] = s2.to(BFloat16)
                            if r1 < rows:
                                out[
                                    Int64(r1) * Int64(self.total_out_cols)
                                    + Int64(g_col_base + f_hi)
                                ] = s3.to(BFloat16)
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        else:
            tile_elems = self.max_m_tiles * 128
            scratch_base = Int64(scratch.toint())
            sbase = (Int64(gn_tile) * self.split_k + Int64(k_split)) * tile_elems
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                if warp == Int32(mt % self.warps):
                    t0 = (
                        acc[mt, 0]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t1 = (
                        acc[mt, 1]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t2 = (
                        acc[mt, 2]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t3 = (
                        acc[mt, 3]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    if cutlass.const_expr(self.warps > 1):
                        for w_i in cutlass.range_constexpr(self.warps):
                            pbase = ((mt * self.warps + w_i) * _LANES + lane) * 4
                            t0 = t0 + partials[pbase + 0]
                            t1 = t1 + partials[pbase + 1]
                            t2 = t2 + partials[pbase + 2]
                            t3 = t3 + partials[pbase + 3]
                    vaddr = scratch_base + (
                        sbase + Int64((mt * _LANES + lane) * 4)
                    ) * Int64(4)
                    _st_global_wb_v4_f32(vaddr, t0, t1, t2, t3)
            cute.arch.sync_threads()
            last_flag = storage.last.get_tensor(cute.make_layout((1,)))
            flag_addr = Int64(flags.toint()) + Int64(gn_tile) * Int64(4)
            if Int32(tid) == 0:
                old = _atomic_add_gpu_u32(flag_addr, Uint32(1))
                last_flag[Int32(0)] = (
                    Uint32(1) if old == Uint32(self.split_k - 1) else Uint32(0)
                )
            cute.arch.sync_threads()
            if last_flag[Int32(0)] == Uint32(1):
                tbase = Int64(gn_tile) * self.split_k * tile_elems
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    if warp == Int32(mt % self.warps):
                        s0 = Float32(0.0)
                        s1 = Float32(0.0)
                        s2 = Float32(0.0)
                        s3 = Float32(0.0)
                        lane_off = Int64((mt * _LANES + lane) * 4)
                        for sp in cutlass.range_constexpr(self.split_k):
                            raddr = scratch_base + (
                                tbase + Int64(sp) * tile_elems + lane_off
                            ) * Int64(4)
                            v0, v1, v2, v3 = _ld_global_cg_v4_f32(raddr)
                            s0 = s0 + v0
                            s1 = s1 + v1
                            s2 = s2 + v2
                            s3 = s3 + v3
                        f_lo = first_n + group
                        f_hi = first_n + group + 8
                        r0 = Int32(mt * 8) + quad * 2
                        r1 = r0 + 1
                        if f_lo < self.rank:
                            if r0 < rows:
                                out[
                                    Int64(r0) * Int64(self.total_out_cols)
                                    + Int64(g_col_base + f_lo)
                                ] = s0.to(BFloat16)
                            if r1 < rows:
                                out[
                                    Int64(r1) * Int64(self.total_out_cols)
                                    + Int64(g_col_base + f_lo)
                                ] = s1.to(BFloat16)
                        if f_hi < self.rank:
                            if r0 < rows:
                                out[
                                    Int64(r0) * Int64(self.total_out_cols)
                                    + Int64(g_col_base + f_hi)
                                ] = s2.to(BFloat16)
                            if r1 < rows:
                                out[
                                    Int64(r1) * Int64(self.total_out_cols)
                                    + Int64(g_col_base + f_hi)
                                ] = s3.to(BFloat16)
                cute.arch.sync_threads()
                if Int32(tid) == 0:
                    _st_global_release_u32(flag_addr, Uint32(0))
        if cutlass.const_expr(self.use_pdl and self.split_k > 1):
            if cutlass.const_expr(not self.use_dsmem):
                cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@program_cache
def _compile_grouped_woa_tc_gemv_cached(
    ordinal: int,
    groups: int,
    rank: int,
    group_width: int,
    max_rows: int,
    split_k: int,
    warps: int,
    fuse_inv_rope: bool,
    head_dim: int,
    nope_dim: int,
    rope_dim: int,
    positions_dtype: str,
    use_pdl: bool,
    use_dsmem: bool,
):
    max_m_tiles = (int(max_rows) + 7) // 8
    eff_warps = effective_mxfp8_tc_gemv_warps(group_width, split_k, warps)
    fuse_inv_rope = bool(fuse_inv_rope)
    use_pdl = bool(use_pdl)
    use_dsmem = bool(use_dsmem)
    pos_ct = Int64 if positions_dtype == "int64" else Int32
    kernel = GroupedWoaTCGemvKernel(
        groups=groups,
        rank=rank,
        group_width=group_width,
        max_m_tiles=max_m_tiles,
        split_k=split_k,
        warps=eff_warps,
        fuse_inv_rope=fuse_inv_rope,
        head_dim=head_dim,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        positions_dtype=positions_dtype,
        use_pdl=use_pdl,
        use_dsmem=use_dsmem,
    )
    key = (
        int(groups),
        int(rank),
        int(group_width),
        max_m_tiles,
        int(split_k),
        eff_warps,
        fuse_inv_rope,
        int(head_dim) if fuse_inv_rope else 0,
        int(nope_dim) if fuse_inv_rope else 0,
        int(rope_dim) if fuse_inv_rope else 0,
        positions_dtype if fuse_inv_rope else "",
        use_pdl,
        use_dsmem,
    )
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(
            pos_ct,
            16,
            cute.AddressSpace.gmem,
            assumed_align=8 if positions_dtype == "int64" else 4,
        ),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            Int64(rope_dim),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.wo_projection.grouped_woa_tc_gemv", 11, key
            ),
        )

    splitk_bytes = wo_a16_tc_gemv_splitk_bytes(max_m_tiles * 8, groups, rank, split_k)
    flags_bytes = wo_a16_tc_gemv_flags_bytes(groups, rank, split_k)
    required_splitk = splitk_bytes + _align_up(flags_bytes, 256)

    def run(
        source,
        positions,
        cos_sin,
        w_values,
        w_scale_mma,
        tmp_out,
        scratch,
        flags,
        stream,
    ):
        cu_stream = cuda_stream_from_int_or_current(stream)
        if split_k > 1 and not use_dsmem:
            if scratch is None:
                raise ValueError(
                    "split_k > 1 without DSMEM requires scratch and flags buffers "
                    "(or a combined workspace)"
                )
            if flags is None:
                scratch_u8 = scratch.view(-1).view(torch.uint8)
                if scratch_u8.numel() < required_splitk:
                    raise ValueError(
                        "split_k > 1 without DSMEM requires scratch and flags buffers "
                        f"(or a combined workspace of {required_splitk} bytes, got {scratch_u8.numel()})"
                    )
                flags = scratch_u8[splitk_bytes : splitk_bytes + flags_bytes].view(
                    torch.uint32
                )
                zero_u32_async(flags, cu_stream)
        pos_ptr = (
            make_ptr(
                pos_ct,
                positions.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=8 if positions_dtype == "int64" else 4,
            )
            if positions is not None
            else make_ptr(
                pos_ct, tmp_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=8
            )
        )
        cs_ptr = (
            make_ptr(
                Float32, cos_sin.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            )
            if cos_sin is not None
            else make_ptr(
                Float32, tmp_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        cs_stride = Int64(cos_sin.stride(0)) if cos_sin is not None else Int64(rope_dim)
        sc_ptr = (
            make_ptr(
                Float32, scratch.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            )
            if scratch is not None
            else make_ptr(
                Float32, source.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        fl_ptr = (
            make_ptr(Uint32, flags.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
            if flags is not None
            else make_ptr(
                Uint32, source.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        run_compiled(
            raw,
            (
                make_ptr(
                    BFloat16,
                    source.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                pos_ptr,
                cs_ptr,
                make_ptr(
                    Uint8, w_values.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    Uint8,
                    w_scale_mma.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    BFloat16,
                    tmp_out.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                sc_ptr,
                fl_ptr,
                Int32(source.shape[0]),
                cs_stride,
                cu_stream,
            ),
        )

    run.use_dsmem = use_dsmem
    return attach_programs(run, raw)


def grouped_woa_auto_dsmem(
    ordinal: int,
    groups: int,
    rank: int,
    group_width: int,
    max_rows: int,
    split_k: int,
    warps: int,
) -> bool:
    eff_warps = effective_mxfp8_tc_gemv_warps(group_width, split_k, warps)
    total_n_blocks = int(groups) * ((int(rank) + 15) // 16)
    max_m_tiles = (int(max_rows) + 7) // 8
    return sm120_dsmem_auto_enabled(
        ordinal,
        n_blocks=total_n_blocks,
        split_k=split_k,
        warps=eff_warps,
        max_rows=max_rows,
        n_tiles=1,
        estimated_regs_per_thread=48 + 10 * max_m_tiles,
        max_rows_for_split4=None,
        env_var="B12X_TC_GEMV_DSMEM_SPLIT",
    )


def compile_grouped_woa_tc_gemv(
    ordinal: int,
    groups: int,
    rank: int,
    group_width: int,
    max_rows: int,
    split_k: int,
    warps: int,
    fuse_inv_rope: bool = False,
    head_dim: int = 512,
    nope_dim: int = 448,
    rope_dim: int = 64,
    positions_dtype: str = "int64",
    *,
    use_pdl: bool | None = None,
    use_dsmem: bool | None = None,
):
    resolved_pdl = (
        sm120_consumer_pdl_enabled(
            ordinal,
            env_var="B12X_WO_TC_GEMV_PDL",
            default=sm120_decode_pdl_default(ordinal),
        )
        if use_pdl is None
        else bool(use_pdl)
    )
    auto_dsmem = use_dsmem is None
    if auto_dsmem:
        resolved_dsmem = grouped_woa_auto_dsmem(
            ordinal, groups, rank, group_width, max_rows, split_k, warps
        )
    else:
        resolved_dsmem = bool(use_dsmem)
        if resolved_dsmem and not sm120_dsmem_cluster_feasible(
            ordinal, num_splits=split_k
        ):
            raise ValueError(
                f"DSMEM cluster split-K (split_k={split_k}) is not supported on device {ordinal} / active stream context"
            )
    launcher = _compile_grouped_woa_tc_gemv_cached(
        ordinal,
        groups,
        rank,
        group_width,
        max_rows,
        split_k,
        warps,
        fuse_inv_rope,
        head_dim,
        nope_dim,
        rope_dim,
        positions_dtype,
        resolved_pdl,
        resolved_dsmem,
    )
    if resolved_dsmem:
        eff_warps = effective_mxfp8_tc_gemv_warps(group_width, split_k, warps)
        total_n_blocks = int(groups) * ((int(rank) + 15) // 16)
        if not validate_launcher_dsmem_cluster(
            launcher,
            grid_x=total_n_blocks,
            cluster_size=split_k,
            threads_per_block=eff_warps * _LANES,
            dynamic_smem_bytes=dsmem_partials_smem_bytes(eff_warps, max_rows, 1),
            require_single_wave=auto_dsmem
            and sm120_dsmem_auto_requires_single_wave(ordinal),
            ordinal=ordinal,
        ):
            if auto_dsmem:
                return _compile_grouped_woa_tc_gemv_cached(
                    ordinal,
                    groups,
                    rank,
                    group_width,
                    max_rows,
                    split_k,
                    warps,
                    fuse_inv_rope,
                    head_dim,
                    nope_dim,
                    rope_dim,
                    positions_dtype,
                    resolved_pdl,
                    False,
                )
            raise RuntimeError(
                f"Compiled GroupedWoaTCGemvKernel cannot launch cluster_size={split_k} on device {ordinal}"
            )
    return launcher


compile_grouped_woa_tc_gemv.cache_clear = (
    _compile_grouped_woa_tc_gemv_cached.cache_clear
)
compile_grouped_woa_tc_gemv.cache_info = _compile_grouped_woa_tc_gemv_cached.cache_info
