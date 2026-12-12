"""Single-launch SM120a MXFP8 A16 Tensor-Core GEMV for up to 64 BF16 rows.

Streams packed E4M3 weights + F8_128x4 UE8M0 block scales directly from global
memory, dequantizes 8 weights per half-step on-the-fly with native SM120a PTX
(``cvt.rn.bf16x2.e4m3x2`` + ``cvt.rn.bf16x2.ue8m0x2`` + ``mul.bf16x2`` —
lossless in BF16 and sharing 1 scale byte across all 16 weights), and contracts
against up to 8×8 = 64 contiguous BF16 activation rows (up to 32 for strided
inputs) via ``bf16_mma_m16n8k16_f32``.

When ``split_k > 1``, partials are written to caller-provided workspace scratch
with coalesced 128-bit L2-coherent vector stores/loads and reduced inside the
same launch by the last arriving CTA per 16-row N-tile, eliminating a separate
SplitKReduce kernel.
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
    ld_global_nc_v4_u32,
    ld_global_v4_u32,
    shared_ptr_to_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up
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

MXFP8_TC_GEMV_MAX_ROWS = 64
_LANES = 32


def mxfp8_tc_gemv_partials_bytes(
    num_tokens: int, out_features: int, split_k: int, n_per_cta: int = 16
) -> int:
    if int(split_k) <= 1:
        return 0
    n_per_cta = int(n_per_cta)
    n_tiles = n_per_cta // 16
    n_blocks = (int(out_features) + n_per_cta - 1) // n_per_cta
    m_tiles = (int(num_tokens) + 7) // 8
    return align_up(
        n_blocks * int(split_k) * n_tiles * m_tiles * 128 * 4,
        SCRATCH_ALIGN_BYTES,
    )


def mxfp8_tc_gemv_flags_bytes(
    out_features: int, split_k: int, n_per_cta: int = 16
) -> int:
    if int(split_k) <= 1:
        return 0
    n_per_cta = int(n_per_cta)
    return ((int(out_features) + n_per_cta - 1) // n_per_cta) * 4


def mxfp8_tc_gemv_workspace_bytes(
    num_tokens: int, out_features: int, split_k: int, n_per_cta: int = 16
) -> int:
    """Return total caller-owned scratch bytes (256B-aligned partials + flags)."""
    if int(split_k) <= 1:
        return 0
    return mxfp8_tc_gemv_partials_bytes(
        num_tokens, out_features, split_k, n_per_cta
    ) + align_up(
        mxfp8_tc_gemv_flags_bytes(out_features, split_k, n_per_cta),
        SCRATCH_ALIGN_BYTES,
    )


def mxfp8_tc_gemv_active_k(in_features: int, padded_k: int) -> int:
    """Return the 64-aligned active K width needed by MXFP8 TC-GEMV.

    Physical weights stay padded to K128 for CUTLASS TMA DenseGemm callers,
    but TC-GEMV only needs 64-element K chunks covering ``in_features``.
    """
    return min(int(padded_k), ((int(in_features) + 63) // 64) * 64)


def effective_mxfp8_tc_gemv_warps(padded_k: int, split_k: int, mma_warps: int) -> int:
    chunks_per_split = (int(padded_k) // 64) // int(split_k)
    w = min(int(mma_warps), chunks_per_split)
    while chunks_per_split % w != 0:
        w -= 1
    return w


@dsl_user_op
def _ue8m0_to_bf16x2_sm120(scale_byte: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(scale_byte).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b16 sf;
                .reg .b32 sf_pair;
                shl.b32 sf_pair, $1, 8;
                or.b32 sf_pair, $1, sf_pair;
                cvt.u16.u32 sf, sf_pair;
                cvt.rn.bf16x2.ue8m0x2 $0, sf;
            }""",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _e4m3x4_scaled_to_bf16x2x2_sm120(
    packed4: Uint32, factors_bf16x2: Uint32, *, loc=None, ip=None
):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(packed4).ir_value(loc=loc, ip=ip),
            Uint32(factors_bf16x2).ir_value(loc=loc, ip=ip),
        ],
        """{
            .reg .b16 e01, e23;
            .reg .b32 v0, v1;
            mov.b32 {e01, e23}, $2;
            cvt.rn.bf16x2.e4m3x2 v0, e01;
            cvt.rn.bf16x2.e4m3x2 v1, e23;
            mul.bf16x2 $0, v0, $3;
            mul.bf16x2 $1, v1, $3;
        }""",
        "=r,=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_nc_u8(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u8 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_u8(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.u8 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_ef_v8_u32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::evict_first.L2::evict_first.v8.b32 "
        "{$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _ld_global_ef_v8_u32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.L1::evict_first.L2::evict_first.v8.b32 "
        "{$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _ld_global_nc_v8_u32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _ld_global_v8_u32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _ld_global_nc_v4_u32_ro(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_evict_v8_u32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.L2::evict_first.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _ld_global_nc_evict_v8_u32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L2::evict_first.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@cute.jit
def _load_weight_v8_u32(
    w_base: Int64, addr: Int64, coherent: cutlass.Constexpr[bool] = False
):
    p0 = Uint32(0)
    p1 = Uint32(0)
    p2 = Uint32(0)
    p3 = Uint32(0)
    p4 = Uint32(0)
    p5 = Uint32(0)
    p6 = Uint32(0)
    p7 = Uint32(0)
    if (w_base & Int64(31)) == Int64(0):
        if cutlass.const_expr(coherent):
            p0, p1, p2, p3, p4, p5, p6, p7 = _ld_global_evict_v8_u32(addr)
        else:
            p0, p1, p2, p3, p4, p5, p6, p7 = _ld_global_nc_evict_v8_u32(addr)
    else:
        p0, p1, p2, p3 = _load_v4_u32(addr, coherent)
        p4, p5, p6, p7 = _load_v4_u32(addr + Int64(16), coherent)
    return (p0, p1, p2, p3, p4, p5, p6, p7)


@cute.jit
def _load_v4_u32(addr: Int64, coherent: cutlass.Constexpr[bool]):
    if cutlass.const_expr(coherent):
        return ld_global_v4_u32(addr)
    return _ld_global_nc_v4_u32_ro(addr)


@cute.jit
def _load_x_v8_u32(addr: Int64, coherent: cutlass.Constexpr[bool]):
    if cutlass.const_expr(coherent):
        return _ld_global_v8_u32(addr)
    return _ld_global_nc_v8_u32(addr)


@cute.jit
def _load_w_v8_u32(addr: Int64, coherent: cutlass.Constexpr[bool]):
    if cutlass.const_expr(coherent):
        return _ld_global_ef_v8_u32(addr)
    return _ld_global_nc_ef_v8_u32(addr)


@cute.jit
def _permute_v8_to_k64_pair(p, quad: Int32, src1: Int32, src2: Int32):
    """Exact 0-ULP quad-permutation from 256-bit v8 (32B/quad) to two K=64 chunks (16B/quad)."""
    c0 = []
    c1 = []
    q_is_0 = quad == Int32(0)
    q_is_3 = quad == Int32(3)
    for w in cutlass.range_constexpr(4):
        send1 = p[w + 4] if q_is_0 else p[w]
        r1 = cute.arch.shuffle_sync(send1, src1)
        send2 = p[w] if q_is_3 else p[w + 4]
        r2 = cute.arch.shuffle_sync(send2, src2)
        c0_w = p[w] if q_is_0 else (r2 if q_is_3 else r1)
        c1_w = r1 if q_is_0 else (p[w + 4] if q_is_3 else r2)
        c0.append(c0_w)
        c1.append(c1_w)
    return (c0[0], c0[1], c0[2], c0[3]), (c1[0], c1[1], c1[2], c1[3])


@cute.jit
def _load_u8(addr: Int64, coherent: cutlass.Constexpr[bool]) -> Uint32:
    if cutlass.const_expr(coherent):
        return _ld_global_u8(addr)
    return _ld_global_nc_u8(addr)


@dsl_user_op
def _st_global_wb_v4_f32(
    addr: Int64,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.wb.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_cg_v4_f32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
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
def _atomic_add_gpu_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_release_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.global.release.gpu.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _f8_128x4_offset(row: Int32, g: Int32, k_blocks4: cutlass.Constexpr[int]) -> Int64:
    tile_r = row >> Int32(7)
    tile_k = g >> Int32(2)
    r_in = row & Int32(127)
    return (
        (Int64(tile_r) * Int64(k_blocks4) + Int64(tile_k)) * Int64(32)
        + Int64(r_in & Int32(31))
    ) * Int64(16) + Int64((r_in >> Int32(5)) * Int32(4) + (g & Int32(3)))


class MXFP8MultiRowTCGemvKernel:
    """Single-launch SM120a MXFP8 A16 Tensor-Core GEMV for up to 64 contiguous / 32 strided rows (N=16 or N=32 per CTA)."""

    def __init__(
        self,
        n: int,
        in_features: int,
        padded_k: int,
        max_m_tiles: int,
        split_k: int = 1,
        warps: int = 8,
        n_per_cta: int = 16,
        rope_head_dim: int = 0,
        rope_dim: int = 64,
        use_pdl: bool = False,
        use_dsmem: bool = False,
        output_dtype: str = "bfloat16",
    ):
        self.n = int(n)
        self.in_features = int(in_features)
        self.k = int(padded_k)
        self.max_m_tiles = int(max_m_tiles)
        self.split_k = int(split_k)
        self.n_per_cta = int(n_per_cta)
        self.use_pdl = bool(use_pdl)
        self.use_dsmem = bool(use_dsmem)
        self.output_dtype = str(output_dtype)
        if self.output_dtype not in ("bfloat16", "float32"):
            raise ValueError(
                f"MXFP8 TC-GEMV supports output_dtype in ('bfloat16', 'float32'), got {self.output_dtype!r}"
            )
        if self.use_dsmem and self.split_k not in SM120_DSMEM_CLUSTER_SIZES:
            raise ValueError(
                f"DSMEM cluster split-K requires split_k in {SM120_DSMEM_CLUSTER_SIZES}, got {self.split_k}"
            )
        if self.n_per_cta not in (16, 32):
            raise ValueError(
                f"MXFP8 TC-GEMV requires n_per_cta in (16, 32), got {self.n_per_cta}"
            )
        self.rope_head_dim = int(rope_head_dim)
        self.rope_dim = int(rope_dim)
        if self.rope_head_dim != 0:
            if self.output_dtype != "bfloat16":
                raise ValueError(
                    "MXFP8 TC-GEMV fused RoPE supports output_dtype='bfloat16' only"
                )
            if (
                self.rope_head_dim < 128
                or (self.rope_head_dim & (self.rope_head_dim - 1)) != 0
                or self.rope_dim != 64
            ):
                raise ValueError(
                    f"MXFP8 TC-GEMV fused RoPE requires power-of-two head_dim >= 128 and rope_dim == 64, "
                    f"got head_dim={self.rope_head_dim}, rope_dim={self.rope_dim}"
                )
            if self.n <= 0 or self.n % 2 != 0:
                raise ValueError(
                    f"MXFP8 TC-GEMV fused RoPE requires positive even n so rotary pairs are complete, got n={self.n}"
                )
        self.nope_dim = self.rope_head_dim - self.rope_dim
        self.n_tiles = self.n_per_cta // 16
        self.k_blocks4 = (self.k // 32 + 3) // 4
        if self.in_features % 16 != 0 or self.in_features > self.k:
            raise ValueError(
                "MXFP8 TC-GEMV requires 16-aligned in_features <= padded_k"
            )
        self.active_k = mxfp8_tc_gemv_active_k(self.in_features, self.k)
        if self.active_k % (64 * self.split_k) != 0:
            raise ValueError(
                f"MXFP8 TC-GEMV requires active_k={self.active_k} divisible by 64*split_k"
            )
        self.chunks_per_split = (self.active_k // 64) // self.split_k
        self.warps = effective_mxfp8_tc_gemv_warps(self.active_k, self.split_k, warps)
        self.chunks_per_warp = self.chunks_per_split // self.warps
        # Keep stock K=64 MMA accumulation order for 0-ULP parity with stock.
        # Gate 256-bit v8 exact register pipelining on SM occupancy: at M<=16,
        # high-CTA wide-N (N>=2560, e.g. wo_b) or high-warp medium-N (qkv_a w*sk>=8)
        # or M<=8 8-warp single-split already saturate latency hiding with .cs v4
        # loads at half the register footprint; keep v8(d2) for low-CTA narrow-N
        # (w=4, sk=1) and M>=17 where v8 cuts load issue pressure. Cap ring depth
        # to 1 when wide-N M>=17 or M>=49 split-K would push REG near 200.
        n_blocks = (self.n + self.n_per_cta - 1) // self.n_per_cta
        high_small_m_concurrency = (
            (self.max_m_tiles <= 2 and n_blocks >= 160)
            or (
                self.max_m_tiles <= 2
                and n_blocks >= 96
                and self.warps * self.split_k >= 8
            )
            or (self.max_m_tiles == 1 and self.warps >= 8 and self.split_k == 1)
        )
        # Wide-N odd-chunks shapes (notably DP4 64H q_b 32768x1280 with w=4 ->
        # chunks_per_warp=5, and TP4 16H q_b 8192x1280 at M>=17) benefit from
        # 256-bit v8 exact register pipelining (depth=1) via the existing
        # has_tail path while preserving exact K=64 0-ULP MMA accumulation order.
        wide_odd_v8 = (
            self.n_tiles == 1
            and self.chunks_per_warp >= 5
            and (self.chunks_per_warp % 2) == 1
            and self.max_m_tiles <= 4
            and (n_blocks >= 1024 or (n_blocks >= 512 and self.max_m_tiles >= 3))
        )
        self.use_v8_k128 = False
        self.use_v8_exact_pipe = (
            self.n_tiles == 1
            and self.chunks_per_warp >= 4
            and (self.chunks_per_warp % 2) == 0
            and not high_small_m_concurrency
        ) or wide_odd_v8
        depth2_ok = (
            self.chunks_per_warp >= 8
            and not wide_odd_v8
            and not (self.max_m_tiles >= 3 and n_blocks >= 160)
            and not (self.max_m_tiles >= 7 and self.split_k >= 2)
        )
        target_depth = 2 if depth2_ok else 1
        self.exact_pipe_depth = min(max(1, self.chunks_per_warp // 2), target_depth)

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "partials": cute.struct.Align[
                cute.struct.MemRange[
                    Float32, self.warps * _LANES * 4 * self.max_m_tiles * self.n_tiles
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
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
        stream: cuda.CUstream,
    ):
        launch_call = self.kernel(
            cute.make_tensor(x, cute.make_layout((Int64(1) << Int64(50),))),
            w_u8,
            s_u8,
            cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(50),))),
            scratch,
            flags,
            rows,
            x_stride_elems,
            None,
        )
        if cutlass.const_expr(self.use_dsmem):
            launch_call.launch(
                grid=((self.n + self.n_per_cta - 1) // self.n_per_cta, self.split_k, 1),
                block=(self.warps * _LANES, 1, 1),
                cluster=(1, self.split_k, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )
        else:
            launch_call.launch(
                grid=((self.n + self.n_per_cta - 1) // self.n_per_cta, self.split_k, 1),
                block=(self.warps * _LANES, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.jit
    def launch_rope(
        self,
        x: cute.Pointer,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Pointer,
        cos_sin: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
        stream: cuda.CUstream,
    ):
        launch_call = self.kernel(
            cute.make_tensor(x, cute.make_layout((Int64(1) << Int64(50),))),
            w_u8,
            s_u8,
            cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(50),))),
            scratch,
            flags,
            rows,
            x_stride_elems,
            cute.make_tensor(cos_sin, cute.make_layout((Int64(1) << Int64(30),))),
        )
        if cutlass.const_expr(self.use_dsmem):
            launch_call.launch(
                grid=((self.n + self.n_per_cta - 1) // self.n_per_cta, self.split_k, 1),
                block=(self.warps * _LANES, 1, 1),
                cluster=(1, self.split_k, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )
        else:
            launch_call.launch(
                grid=((self.n + self.n_per_cta - 1) // self.n_per_cta, self.split_k, 1),
                block=(self.warps * _LANES, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.jit
    def _maybe_rope(
        self,
        total: Float32,
        feature: Int32,
        row: Int32,
        rows: Int32,
        is_odd,
        in_rope,
        cos_sin,
    ):
        if cutlass.const_expr(self.output_dtype == "float32"):
            return total
        bf_val = total.to(BFloat16)
        if cutlass.const_expr(self.rope_head_dim > 0):
            if in_rope:
                val_f = Float32(bf_val)
                partner_f = cute.arch.shuffle_sync_bfly(val_f, offset=4)
                pair_idx = (
                    (feature & Int32(self.rope_head_dim - 1)) - Int32(self.nope_dim)
                ) >> Int32(1)
                r_safe = cutlass.min(row, rows - 1)
                c = Float32(cos_sin[Int64(r_safe) * Int64(64) + Int64(pair_idx)])
                s = Float32(
                    cos_sin[Int64(r_safe) * Int64(64) + Int64(32) + Int64(pair_idx)]
                )
                rot = (
                    (partner_f * s + val_f * c)
                    if is_odd
                    else (val_f * c - partner_f * s)
                )
                bf_val = rot.to(BFloat16)
        return bf_val

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Tensor,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
        cos_sin,
    ):
        tid, _, _ = cute.arch.thread_idx()
        n_tile, k_split, _ = cute.arch.block_idx()
        warp = Int32(tid) // _LANES
        lane = Int32(tid) % _LANES
        group = lane // 4
        quad = lane % 4
        first_n = Int32(n_tile) * self.n_per_cta
        w_base = Int64(w_u8.toint())
        s_base = Int64(s_u8.toint())
        x_base = get_ptr_as_int64(x, Int64(0))

        acc = cute.make_rmem_tensor((self.n_tiles, self.max_m_tiles, 4), Float32)
        for nt in cutlass.range_constexpr(self.n_tiles):
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                for e in cutlass.range_constexpr(4):
                    acc[nt, mt, e] = Float32(0.0)

        split_chunk_base = Int32(k_split) * self.chunks_per_split
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.use_v8_k128):
            row_a = cutlass.min(first_n + group, Int32(self.n - 1))
            row_b = cutlass.min(first_n + group + 8, Int32(self.n - 1))
            wa_row_base = w_base + Int64(row_a) * Int64(self.k)
            wb_row_base = w_base + Int64(row_b) * Int64(self.k)
            k128_per_warp = self.chunks_per_warp // 2
            split_k128_base = Int32(k_split) * (self.chunks_per_split // 2)
            for step in cutlass.range_constexpr(k128_per_warp):
                k128_idx = split_k128_base + warp * k128_per_warp + step
                k_col = k128_idx * Int32(128) + quad * Int32(32)
                # Each quad owns 32 contiguous K elements sharing one UE8M0 scale byte.
                g = k128_idx * Int32(4) + quad
                w_off = Int64(k_col)
                x_off = Int64(k_col) * Int64(2)
                pa = _load_w_v8_u32(wa_row_base + w_off, self.use_pdl)
                pb = _load_w_v8_u32(wb_row_base + w_off, self.use_pdl)
                sa = _ue8m0_to_bf16x2_sm120(
                    _load_u8(
                        s_base + _f8_128x4_offset(row_a, g, self.k_blocks4),
                        self.use_pdl,
                    )
                )
                sb = _ue8m0_to_bf16x2_sm120(
                    _load_u8(
                        s_base + _f8_128x4_offset(row_b, g, self.k_blocks4),
                        self.use_pdl,
                    )
                )
                for q2 in cutlass.range_constexpr(2):
                    p0 = pa[q2 * 4 + 0]
                    p1 = pa[q2 * 4 + 1]
                    p2 = pa[q2 * 4 + 2]
                    p3 = pa[q2 * 4 + 3]
                    q0 = pb[q2 * 4 + 0]
                    q1 = pb[q2 * 4 + 1]
                    q2r = pb[q2 * 4 + 2]
                    q3 = pb[q2 * 4 + 3]
                    for half in cutlass.range_constexpr(2):
                        wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                            p0 if cutlass.const_expr(half == 0) else p2, sa
                        )
                        wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                            p1 if cutlass.const_expr(half == 0) else p3, sa
                        )
                        wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                            q0 if cutlass.const_expr(half == 0) else q2r, sb
                        )
                        wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                            q1 if cutlass.const_expr(half == 0) else q3, sb
                        )
                        h_off = x_off + Int64(q2 * 32 + half * 16)
                        for mt in cutlass.range_constexpr(self.max_m_tiles):
                            token = cutlass.min(Int32(mt * 8) + group, rows - 1)
                            px = (
                                x_base
                                + Int64(token) * (x_stride_elems * Int64(2))
                                + h_off
                            )
                            x0, x1, x2, x3 = _load_v4_u32(px, self.use_pdl)
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                acc[0, mt, 0],
                                acc[0, mt, 1],
                                acc[0, mt, 2],
                                acc[0, mt, 3],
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
                            (
                                acc[0, mt, 0],
                                acc[0, mt, 1],
                                acc[0, mt, 2],
                                acc[0, mt, 3],
                            ) = (a0, a1, a2, a3)
        elif cutlass.const_expr(self.use_v8_exact_pipe):
            row_a = cutlass.min(first_n + group, Int32(self.n - 1))
            row_b = cutlass.min(first_n + group + 8, Int32(self.n - 1))
            wa_row_base = w_base + Int64(row_a) * Int64(self.k)
            wb_row_base = w_base + Int64(row_b) * Int64(self.k)
            w_aligned32 = ((w_base | Int64(self.k)) & Int64(31)) == Int64(0)
            x_row_stride_bytes = x_stride_elems * Int64(2)
            x_aligned32 = ((x_base & Int64(31)) == Int64(0)) and (
                (x_row_stride_bytes & Int64(31)) == Int64(0)
            )
            x_bases = [
                x_base
                + Int64(cutlass.min(Int32(mt * 8) + group, rows - 1))
                * x_row_stride_bytes
                for mt in range(self.max_m_tiles)
            ]
            base_lane = group * Int32(4)
            src1 = base_lane + (
                Int32(2)
                if quad == Int32(0)
                else (
                    Int32(0)
                    if quad == Int32(1)
                    else (Int32(1) if quad == Int32(2) else Int32(3))
                )
            )
            src2 = base_lane + (
                Int32(0)
                if quad == Int32(0)
                else (
                    Int32(2)
                    if quad == Int32(1)
                    else (Int32(3) if quad == Int32(2) else Int32(1))
                )
            )
            src_s0 = base_lane + (quad >> Int32(1))
            src_s1 = src_s0 + Int32(2)
            base_chunk = split_chunk_base + warp * self.chunks_per_warp
            n_pairs = self.chunks_per_warp // 2
            has_tail = (self.chunks_per_warp & 1) == 1
            pipe_depth = self.exact_pipe_depth

            if w_aligned32 and x_aligned32:

                def _load_pair_fast(chunk0: Int32):
                    w_off = Int64(chunk0 * Int32(64) + quad * Int32(32))
                    g = chunk0 * Int32(2) + quad
                    pa = _load_w_v8_u32(wa_row_base + w_off, self.use_pdl)
                    pb = _load_w_v8_u32(wb_row_base + w_off, self.use_pdl)
                    sa_u8 = _load_u8(
                        s_base + _f8_128x4_offset(row_a, g, self.k_blocks4),
                        self.use_pdl,
                    )
                    sb_u8 = _load_u8(
                        s_base + _f8_128x4_offset(row_b, g, self.k_blocks4),
                        self.use_pdl,
                    )
                    return (pa, pb, sa_u8, sb_u8)

                def _load_tail_chunk(chunk_t: Int32):
                    k_col = chunk_t * Int32(64) + quad * Int32(16)
                    g = chunk_t * Int32(2) + (quad >> Int32(1))
                    w_off = Int64(k_col)
                    pa = _load_v4_u32(wa_row_base + w_off, self.use_pdl)
                    pb = _load_v4_u32(wb_row_base + w_off, self.use_pdl)
                    sa_u8 = _load_u8(
                        s_base + _f8_128x4_offset(row_a, g, self.k_blocks4),
                        self.use_pdl,
                    )
                    sb_u8 = _load_u8(
                        s_base + _f8_128x4_offset(row_b, g, self.k_blocks4),
                        self.use_pdl,
                    )
                    return (pa, pb, sa_u8, sb_u8)

                def _mma_k64_fast(
                    pa4, pb4, sa_bf: Uint32, sb_bf: Uint32, chunk_i: Int32
                ):
                    k_col = chunk_i * Int32(64) + quad * Int32(16)
                    x_off = Int64(k_col) * Int64(2)
                    x_lo = []
                    x_hi = []
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        x0 = Uint32(0)
                        x1 = Uint32(0)
                        x2 = Uint32(0)
                        x3 = Uint32(0)
                        x4 = Uint32(0)
                        x5 = Uint32(0)
                        x6 = Uint32(0)
                        x7 = Uint32(0)
                        if cutlass.const_expr(
                            self.in_features == self.active_k
                        ) or k_col < Int32(self.in_features):
                            px = x_bases[mt] + x_off
                            x0, x1, x2, x3, x4, x5, x6, x7 = _load_x_v8_u32(
                                px, self.use_pdl
                            )
                        x_lo.append((x0, x1, x2, x3))
                        x_hi.append((x4, x5, x6, x7))
                    for half in cutlass.range_constexpr(2):
                        wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                            pa4[0] if cutlass.const_expr(half == 0) else pa4[2], sa_bf
                        )
                        wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                            pa4[1] if cutlass.const_expr(half == 0) else pa4[3], sa_bf
                        )
                        wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                            pb4[0] if cutlass.const_expr(half == 0) else pb4[2], sb_bf
                        )
                        wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                            pb4[1] if cutlass.const_expr(half == 0) else pb4[3], sb_bf
                        )
                        xs = x_lo if cutlass.const_expr(half == 0) else x_hi
                        for mt in cutlass.range_constexpr(self.max_m_tiles):
                            x0, x1, x2, x3 = xs[mt]
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                acc[0, mt, 0],
                                acc[0, mt, 1],
                                acc[0, mt, 2],
                                acc[0, mt, 3],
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
                            (
                                acc[0, mt, 0],
                                acc[0, mt, 1],
                                acc[0, mt, 2],
                                acc[0, mt, 3],
                            ) = (a0, a1, a2, a3)

                def _consume_pair_fast(entry, chunk0: Int32):
                    pa_v8, pb_v8, sa_u8, sb_u8 = entry
                    sa_bf = _ue8m0_to_bf16x2_sm120(sa_u8)
                    sb_bf = _ue8m0_to_bf16x2_sm120(sb_u8)
                    sa0 = cute.arch.shuffle_sync(sa_bf, src_s0)
                    sa1 = cute.arch.shuffle_sync(sa_bf, src_s1)
                    sb0 = cute.arch.shuffle_sync(sb_bf, src_s0)
                    sb1 = cute.arch.shuffle_sync(sb_bf, src_s1)
                    pa_c0, pa_c1 = _permute_v8_to_k64_pair(pa_v8, quad, src1, src2)
                    pb_c0, pb_c1 = _permute_v8_to_k64_pair(pb_v8, quad, src1, src2)
                    _mma_k64_fast(pa_c0, pb_c0, sa0, sb0, chunk0)
                    _mma_k64_fast(pa_c1, pb_c1, sa1, sb1, chunk0 + Int32(1))

                ring = []
                for p_init in cutlass.range_constexpr(pipe_depth):
                    ring.append(_load_pair_fast(base_chunk + Int32(2 * p_init)))
                if cutlass.const_expr(pipe_depth > 1):
                    cute.arch.sync_warp()
                tail_buf = None
                for p in cutlass.range_constexpr(n_pairs):
                    slot = p % pipe_depth
                    cur = ring[slot]
                    if cutlass.const_expr(p + pipe_depth < n_pairs):
                        ring[slot] = _load_pair_fast(
                            base_chunk + Int32(2 * (p + pipe_depth))
                        )
                        if cutlass.const_expr(pipe_depth > 1):
                            cute.arch.sync_warp()
                    elif cutlass.const_expr(has_tail and p + pipe_depth == n_pairs):
                        tail_buf = _load_tail_chunk(base_chunk + Int32(2 * n_pairs))
                        cute.arch.sync_warp()
                    _consume_pair_fast(cur, base_chunk + Int32(2 * p))
                if cutlass.const_expr(has_tail):
                    pa_t, pb_t, sa_t_u8, sb_t_u8 = tail_buf
                    _mma_k64_fast(
                        pa_t,
                        pb_t,
                        _ue8m0_to_bf16x2_sm120(sa_t_u8),
                        _ue8m0_to_bf16x2_sm120(sb_t_u8),
                        base_chunk + Int32(2 * n_pairs),
                    )
            else:
                for step in cutlass.range_constexpr(self.chunks_per_warp):
                    chunk = base_chunk + Int32(step)
                    k_col = chunk * Int32(64) + quad * Int32(16)
                    g = chunk * Int32(2) + (quad >> Int32(1))
                    w_off = Int64(k_col)
                    x_off = Int64(k_col) * Int64(2)
                    pa0, pa1, pa2, pa3 = _load_v4_u32(wa_row_base + w_off, self.use_pdl)
                    pb0, pb1, pb2, pb3 = _load_v4_u32(wb_row_base + w_off, self.use_pdl)
                    sa = _ue8m0_to_bf16x2_sm120(
                        _load_u8(
                            s_base + _f8_128x4_offset(row_a, g, self.k_blocks4),
                            self.use_pdl,
                        )
                    )
                    sb = _ue8m0_to_bf16x2_sm120(
                        _load_u8(
                            s_base + _f8_128x4_offset(row_b, g, self.k_blocks4),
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
                        for mt in cutlass.range_constexpr(self.max_m_tiles):
                            px = x_bases[mt] + h_off
                            x0 = Uint32(0)
                            x1 = Uint32(0)
                            x2 = Uint32(0)
                            x3 = Uint32(0)
                            if cutlass.const_expr(
                                self.in_features == self.active_k
                            ) or k_col < Int32(self.in_features):
                                x0, x1, x2, x3 = _load_v4_u32(px, self.use_pdl)
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                acc[0, mt, 0],
                                acc[0, mt, 1],
                                acc[0, mt, 2],
                                acc[0, mt, 3],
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
                            (
                                acc[0, mt, 0],
                                acc[0, mt, 1],
                                acc[0, mt, 2],
                                acc[0, mt, 3],
                            ) = (a0, a1, a2, a3)
        elif cutlass.const_expr(self.n_tiles == 1):
            row_a = cutlass.min(first_n + group, Int32(self.n - 1))
            row_b = cutlass.min(first_n + group + 8, Int32(self.n - 1))
            for step in cutlass.range_constexpr(self.chunks_per_warp):
                chunk = split_chunk_base + warp * self.chunks_per_warp + step
                k_col = chunk * Int32(64) + quad * Int32(16)
                g = chunk * Int32(2) + (quad >> Int32(1))
                w_off = Int64(k_col)
                x_off = Int64(k_col) * Int64(2)
                pa0, pa1, pa2, pa3 = _load_v4_u32(
                    w_base + Int64(row_a) * Int64(self.k) + w_off, self.use_pdl
                )
                pb0, pb1, pb2, pb3 = _load_v4_u32(
                    w_base + Int64(row_b) * Int64(self.k) + w_off, self.use_pdl
                )
                sa = _ue8m0_to_bf16x2_sm120(
                    _load_u8(
                        s_base + _f8_128x4_offset(row_a, g, self.k_blocks4),
                        self.use_pdl,
                    )
                )
                sb = _ue8m0_to_bf16x2_sm120(
                    _load_u8(
                        s_base + _f8_128x4_offset(row_b, g, self.k_blocks4),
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
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        token = cutlass.min(Int32(mt * 8) + group, rows - 1)
                        px = x_base + Int64(token) * (x_stride_elems * Int64(2)) + h_off
                        x0 = Uint32(0)
                        x1 = Uint32(0)
                        x2 = Uint32(0)
                        x3 = Uint32(0)
                        if cutlass.const_expr(
                            self.in_features == self.active_k
                        ) or k_col < Int32(self.in_features):
                            x0, x1, x2, x3 = _load_v4_u32(px, self.use_pdl)
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            acc[0, mt, 0],
                            acc[0, mt, 1],
                            acc[0, mt, 2],
                            acc[0, mt, 3],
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
                        acc[0, mt, 0], acc[0, mt, 1], acc[0, mt, 2], acc[0, mt, 3] = (
                            a0,
                            a1,
                            a2,
                            a3,
                        )
        else:
            row_a0 = cutlass.min(first_n + group, Int32(self.n - 1))
            row_b0 = cutlass.min(first_n + group + 8, Int32(self.n - 1))
            row_a1 = cutlass.min(first_n + 16 + group, Int32(self.n - 1))
            row_b1 = cutlass.min(first_n + 16 + group + 8, Int32(self.n - 1))
            x_buf = cute.make_rmem_tensor((self.max_m_tiles, 4), Uint32)
            for step in cutlass.range_constexpr(self.chunks_per_warp):
                chunk = split_chunk_base + warp * self.chunks_per_warp + step
                k_col = chunk * Int32(64) + quad * Int32(16)
                g = chunk * Int32(2) + (quad >> Int32(1))
                w_off = Int64(k_col)
                x_off = Int64(k_col) * Int64(2)
                pa0, pa1, pa2, pa3 = _load_v4_u32(
                    w_base + Int64(row_a0) * Int64(self.k) + w_off, self.use_pdl
                )
                pb0, pb1, pb2, pb3 = _load_v4_u32(
                    w_base + Int64(row_b0) * Int64(self.k) + w_off, self.use_pdl
                )
                pc0, pc1, pc2, pc3 = _load_v4_u32(
                    w_base + Int64(row_a1) * Int64(self.k) + w_off, self.use_pdl
                )
                pd0, pd1, pd2, pd3 = _load_v4_u32(
                    w_base + Int64(row_b1) * Int64(self.k) + w_off, self.use_pdl
                )
                sa0 = _ue8m0_to_bf16x2_sm120(
                    _load_u8(
                        s_base + _f8_128x4_offset(row_a0, g, self.k_blocks4),
                        self.use_pdl,
                    )
                )
                sb0 = _ue8m0_to_bf16x2_sm120(
                    _load_u8(
                        s_base + _f8_128x4_offset(row_b0, g, self.k_blocks4),
                        self.use_pdl,
                    )
                )
                sa1 = _ue8m0_to_bf16x2_sm120(
                    _load_u8(
                        s_base + _f8_128x4_offset(row_a1, g, self.k_blocks4),
                        self.use_pdl,
                    )
                )
                sb1 = _ue8m0_to_bf16x2_sm120(
                    _load_u8(
                        s_base + _f8_128x4_offset(row_b1, g, self.k_blocks4),
                        self.use_pdl,
                    )
                )
                for half in cutlass.range_constexpr(2):
                    h_off = x_off + Int64(half * 16)
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        token = cutlass.min(Int32(mt * 8) + group, rows - 1)
                        px = x_base + Int64(token) * (x_stride_elems * Int64(2)) + h_off
                        x0 = Uint32(0)
                        x1 = Uint32(0)
                        x2 = Uint32(0)
                        x3 = Uint32(0)
                        if cutlass.const_expr(
                            self.in_features == self.active_k
                        ) or k_col < Int32(self.in_features):
                            x0, x1, x2, x3 = _load_v4_u32(px, self.use_pdl)
                        x_buf[mt, 0], x_buf[mt, 1], x_buf[mt, 2], x_buf[mt, 3] = (
                            x0,
                            x1,
                            x2,
                            x3,
                        )
                    # N-tile 0
                    wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pa0 if cutlass.const_expr(half == 0) else pa2, sa0
                    )
                    wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pa1 if cutlass.const_expr(half == 0) else pa3, sa0
                    )
                    wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pb0 if cutlass.const_expr(half == 0) else pb2, sb0
                    )
                    wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pb1 if cutlass.const_expr(half == 0) else pb3, sb0
                    )
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            acc[0, mt, 0],
                            acc[0, mt, 1],
                            acc[0, mt, 2],
                            acc[0, mt, 3],
                            wa0,
                            wb0,
                            wa1,
                            wb1,
                            x_buf[mt, 0],
                            x_buf[mt, 1],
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
                            x_buf[mt, 2],
                            x_buf[mt, 3],
                        )
                        acc[0, mt, 0], acc[0, mt, 1], acc[0, mt, 2], acc[0, mt, 3] = (
                            a0,
                            a1,
                            a2,
                            a3,
                        )
                    # N-tile 1
                    wc0, wc1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pc0 if cutlass.const_expr(half == 0) else pc2, sa1
                    )
                    wc2, wc3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pc1 if cutlass.const_expr(half == 0) else pc3, sa1
                    )
                    wd0, wd1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pd0 if cutlass.const_expr(half == 0) else pd2, sb1
                    )
                    wd2, wd3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pd1 if cutlass.const_expr(half == 0) else pd3, sb1
                    )
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            acc[1, mt, 0],
                            acc[1, mt, 1],
                            acc[1, mt, 2],
                            acc[1, mt, 3],
                            wc0,
                            wd0,
                            wc1,
                            wd1,
                            x_buf[mt, 0],
                            x_buf[mt, 1],
                        )
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            a0,
                            a1,
                            a2,
                            a3,
                            wc2,
                            wd2,
                            wc3,
                            wd3,
                            x_buf[mt, 2],
                            x_buf[mt, 3],
                        )
                        acc[1, mt, 0], acc[1, mt, 1], acc[1, mt, 2], acc[1, mt, 3] = (
                            a0,
                            a1,
                            a2,
                            a3,
                        )

        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        partials = storage.partials.get_tensor(
            cute.make_layout(
                (self.warps * _LANES * 4 * self.max_m_tiles * self.n_tiles,)
            )
        )
        if cutlass.const_expr(self.warps > 1):
            for nt in cutlass.range_constexpr(self.n_tiles):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    slot_idx = nt * self.max_m_tiles + mt
                    base = ((slot_idx * self.warps + warp) * _LANES + lane) * 4
                    for e in cutlass.range_constexpr(4):
                        partials[base + e] = acc[nt, mt, e]
            cute.arch.sync_threads()

        is_odd = (group & Int32(1)) != Int32(0)
        if cutlass.const_expr(self.split_k == 1):
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            for nt in cutlass.range_constexpr(self.n_tiles):
                in_rope = False
                if cutlass.const_expr(self.rope_head_dim > 0):
                    in_rope = (
                        (first_n + nt * 16) & Int32(self.rope_head_dim - 1)
                    ) >= Int32(self.nope_dim)
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    slot_idx = nt * self.max_m_tiles + mt
                    if warp == Int32(slot_idx % self.warps):
                        for e in cutlass.range_constexpr(4):
                            total = (
                                acc[nt, mt, e]
                                if cutlass.const_expr(self.warps == 1)
                                else Float32(0.0)
                            )
                            if cutlass.const_expr(self.warps > 1):
                                for w_i in cutlass.range_constexpr(self.warps):
                                    total = (
                                        total
                                        + partials[
                                            (
                                                (slot_idx * self.warps + w_i) * _LANES
                                                + lane
                                            )
                                            * 4
                                            + e
                                        ]
                                    )
                            feature = first_n + nt * 16 + group + (8 if e >= 2 else 0)
                            row = Int32(mt * 8) + quad * 2 + (e % 2)
                            bf_val = self._maybe_rope(
                                total, feature, row, rows, is_odd, in_rope, cos_sin
                            )
                            if feature < self.n and row < rows:
                                out[Int64(row) * Int64(self.n) + Int64(feature)] = (
                                    bf_val
                                )
        elif cutlass.const_expr(self.use_dsmem):
            partials_addr = shared_ptr_to_u32(storage.partials.data_ptr())
            for nt in cutlass.range_constexpr(self.n_tiles):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    slot_idx = nt * self.max_m_tiles + mt
                    if warp == Int32(slot_idx % self.warps):
                        t0 = (
                            acc[nt, mt, 0]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t1 = (
                            acc[nt, mt, 1]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t2 = (
                            acc[nt, mt, 2]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t3 = (
                            acc[nt, mt, 3]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        if cutlass.const_expr(self.warps > 1):
                            for w_i in cutlass.range_constexpr(self.warps):
                                pbase = (
                                    (slot_idx * self.warps + w_i) * _LANES + lane
                                ) * 4
                                t0 = t0 + partials[pbase + 0]
                                t1 = t1 + partials[pbase + 1]
                                t2 = t2 + partials[pbase + 2]
                                t3 = t3 + partials[pbase + 3]
                        p_out = (slot_idx * self.warps * _LANES + lane) * 4
                        partials[p_out + 0] = t0
                        partials[p_out + 1] = t1
                        partials[p_out + 2] = t2
                        partials[p_out + 3] = t3
            cute.arch.sync_threads()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if Int32(k_split) == Int32(0):
                for nt in cutlass.range_constexpr(self.n_tiles):
                    in_rope = False
                    if cutlass.const_expr(self.rope_head_dim > 0):
                        in_rope = (
                            (first_n + nt * 16) & Int32(self.rope_head_dim - 1)
                        ) >= Int32(self.nope_dim)
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        slot_idx = nt * self.max_m_tiles + mt
                        if warp == Int32(slot_idx % self.warps):
                            s0 = Float32(0.0)
                            s1 = Float32(0.0)
                            s2 = Float32(0.0)
                            s3 = Float32(0.0)
                            dsm_off = partials_addr + Int32(
                                (slot_idx * self.warps * _LANES + lane) * 16
                            )
                            for sp in cutlass.range_constexpr(self.split_k):
                                v0, v1, v2, v3 = ld_dsm_v4_f32(dsm_off, Int32(sp))
                                s0 = s0 + v0
                                s1 = s1 + v1
                                s2 = s2 + v2
                                s3 = s3 + v3
                            f_lo = first_n + nt * 16 + group
                            f_hi = first_n + nt * 16 + group + 8
                            r0 = Int32(mt * 8) + quad * 2
                            r1 = r0 + 1
                            b0 = self._maybe_rope(
                                s0, f_lo, r0, rows, is_odd, in_rope, cos_sin
                            )
                            b1 = self._maybe_rope(
                                s1, f_lo, r1, rows, is_odd, in_rope, cos_sin
                            )
                            b2 = self._maybe_rope(
                                s2, f_hi, r0, rows, is_odd, in_rope, cos_sin
                            )
                            b3 = self._maybe_rope(
                                s3, f_hi, r1, rows, is_odd, in_rope, cos_sin
                            )
                            if f_lo < self.n:
                                if r0 < rows:
                                    out[Int64(r0) * Int64(self.n) + Int64(f_lo)] = b0
                                if r1 < rows:
                                    out[Int64(r1) * Int64(self.n) + Int64(f_lo)] = b1
                            if f_hi < self.n:
                                if r0 < rows:
                                    out[Int64(r0) * Int64(self.n) + Int64(f_hi)] = b2
                                if r1 < rows:
                                    out[Int64(r1) * Int64(self.n) + Int64(f_hi)] = b3
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        else:
            tile_elems = self.n_tiles * self.max_m_tiles * 128
            scratch_base = Int64(scratch.toint())
            sbase = (Int64(n_tile) * self.split_k + Int64(k_split)) * tile_elems
            for nt in cutlass.range_constexpr(self.n_tiles):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    slot_idx = nt * self.max_m_tiles + mt
                    if warp == Int32(slot_idx % self.warps):
                        t0 = (
                            acc[nt, mt, 0]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t1 = (
                            acc[nt, mt, 1]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t2 = (
                            acc[nt, mt, 2]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t3 = (
                            acc[nt, mt, 3]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        if cutlass.const_expr(self.warps > 1):
                            for w_i in cutlass.range_constexpr(self.warps):
                                pbase = (
                                    (slot_idx * self.warps + w_i) * _LANES + lane
                                ) * 4
                                t0 = t0 + partials[pbase + 0]
                                t1 = t1 + partials[pbase + 1]
                                t2 = t2 + partials[pbase + 2]
                                t3 = t3 + partials[pbase + 3]
                        vaddr = scratch_base + (
                            sbase + Int64((slot_idx * _LANES + lane) * 4)
                        ) * Int64(4)
                        _st_global_wb_v4_f32(vaddr, t0, t1, t2, t3)
            cute.arch.sync_threads()
            last_flag = storage.last.get_tensor(cute.make_layout((1,)))
            flag_addr = Int64(flags.toint()) + Int64(n_tile) * Int64(4)
            if Int32(tid) == 0:
                old = _atomic_add_gpu_u32(flag_addr, Uint32(1))
                last_flag[Int32(0)] = (
                    Uint32(1) if old == Uint32(self.split_k - 1) else Uint32(0)
                )
            cute.arch.sync_threads()
            if last_flag[Int32(0)] == Uint32(1):
                tbase = Int64(n_tile) * self.split_k * tile_elems
                for nt in cutlass.range_constexpr(self.n_tiles):
                    in_rope = False
                    if cutlass.const_expr(self.rope_head_dim > 0):
                        in_rope = (
                            (first_n + nt * 16) & Int32(self.rope_head_dim - 1)
                        ) >= Int32(self.nope_dim)
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        slot_idx = nt * self.max_m_tiles + mt
                        if warp == Int32(slot_idx % self.warps):
                            s0 = Float32(0.0)
                            s1 = Float32(0.0)
                            s2 = Float32(0.0)
                            s3 = Float32(0.0)
                            lane_off = Int64((slot_idx * _LANES + lane) * 4)
                            for sp in cutlass.range_constexpr(self.split_k):
                                raddr = scratch_base + (
                                    tbase + Int64(sp) * tile_elems + lane_off
                                ) * Int64(4)
                                v0, v1, v2, v3 = _ld_global_cg_v4_f32(raddr)
                                s0 = s0 + v0
                                s1 = s1 + v1
                                s2 = s2 + v2
                                s3 = s3 + v3
                            f_lo = first_n + nt * 16 + group
                            f_hi = first_n + nt * 16 + group + 8
                            r0 = Int32(mt * 8) + quad * 2
                            r1 = r0 + 1
                            b0 = self._maybe_rope(
                                s0, f_lo, r0, rows, is_odd, in_rope, cos_sin
                            )
                            b1 = self._maybe_rope(
                                s1, f_lo, r1, rows, is_odd, in_rope, cos_sin
                            )
                            b2 = self._maybe_rope(
                                s2, f_hi, r0, rows, is_odd, in_rope, cos_sin
                            )
                            b3 = self._maybe_rope(
                                s3, f_hi, r1, rows, is_odd, in_rope, cos_sin
                            )
                            if f_lo < self.n:
                                if r0 < rows:
                                    out[Int64(r0) * Int64(self.n) + Int64(f_lo)] = b0
                                if r1 < rows:
                                    out[Int64(r1) * Int64(self.n) + Int64(f_lo)] = b1
                            if f_hi < self.n:
                                if r0 < rows:
                                    out[Int64(r0) * Int64(self.n) + Int64(f_hi)] = b2
                                if r1 < rows:
                                    out[Int64(r1) * Int64(self.n) + Int64(f_hi)] = b3
                cute.arch.sync_threads()
                if Int32(tid) == 0:
                    _st_global_release_u32(flag_addr, Uint32(0))
        if cutlass.const_expr(self.use_pdl and self.split_k > 1):
            if cutlass.const_expr(not self.use_dsmem):
                cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@program_cache
def _compile_mxfp8_tc_gemv_cached(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    max_rows: int,
    split_k: int,
    warps: int,
    n_per_cta: int,
    use_pdl: bool,
    use_dsmem: bool,
    output_dtype: str = "bfloat16",
):
    max_m_tiles = (int(max_rows) + 7) // 8
    active_k = mxfp8_tc_gemv_active_k(in_features, padded_k)
    eff_warps = effective_mxfp8_tc_gemv_warps(active_k, split_k, warps)
    n_per_cta = int(n_per_cta)
    use_pdl = bool(use_pdl)
    use_dsmem = bool(use_dsmem)
    output_dtype = str(output_dtype)
    out_cutlass_ty = Float32 if output_dtype == "float32" else BFloat16
    out_align = 4 if output_dtype == "float32" else 16
    kernel = MXFP8MultiRowTCGemvKernel(
        n,
        in_features,
        padded_k,
        max_m_tiles,
        split_k=split_k,
        warps=eff_warps,
        n_per_cta=n_per_cta,
        use_pdl=use_pdl,
        use_dsmem=use_dsmem,
        output_dtype=output_dtype,
    )
    key = (
        int(n),
        int(in_features),
        int(padded_k),
        max_m_tiles,
        int(split_k),
        eff_warps,
        n_per_cta,
        use_pdl,
        use_dsmem,
        output_dtype,
    )
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(out_cutlass_ty, 16, cute.AddressSpace.gmem, assumed_align=out_align),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            Int64(in_features),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.blockscaled.mxfp8_tc_gemv", 18, key
            ),
        )

    partials_bytes = mxfp8_tc_gemv_partials_bytes(
        max_m_tiles * 8, n, split_k, n_per_cta
    )
    flags_bytes = mxfp8_tc_gemv_flags_bytes(n, split_k, n_per_cta)
    required_workspace = mxfp8_tc_gemv_workspace_bytes(
        max_m_tiles * 8, n, split_k, n_per_cta
    )

    def run(source, values, scale_bytes, output, scratch, flags, stream):
        cu_stream = cuda_stream_from_int_or_current(stream)
        if split_k > 1 and not use_dsmem:
            if scratch is None:
                raise ValueError(
                    "split_k > 1 without DSMEM requires scratch and flags buffers "
                    "(or a combined workspace)"
                )
            if flags is None:
                scratch_u8 = scratch.view(-1).view(torch.uint8)
                if scratch_u8.numel() < required_workspace:
                    raise ValueError(
                        "split_k > 1 without DSMEM requires scratch and flags buffers "
                        f"(or a combined workspace of {required_workspace} bytes, got {scratch_u8.numel()})"
                    )
                flags = scratch_u8[partials_bytes : partials_bytes + flags_bytes].view(
                    torch.uint32
                )
                zero_u32_async(flags, cu_stream)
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
                make_ptr(
                    Uint8, values.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    Uint8,
                    scale_bytes.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    out_cutlass_ty,
                    output.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=out_align,
                ),
                sc_ptr,
                fl_ptr,
                Int32(source.shape[0]),
                Int64(source.stride(0)),
                cu_stream,
            ),
        )

    run.use_dsmem = use_dsmem
    return attach_programs(run, raw)


def _mxfp8_tc_gemv_auto_dsmem(
    ordinal: int,
    n: int,
    split_k: int,
    n_per_cta: int,
    max_rows: int = 8,
    warps: int = 4,
    in_features: int | None = None,
    padded_k: int | None = None,
) -> bool:
    n_per_cta = int(n_per_cta)
    n_tiles = max(1, n_per_cta // 16)
    n_blocks = (int(n) + n_per_cta - 1) // n_per_cta
    if in_features is not None and padded_k is not None:
        active_k = mxfp8_tc_gemv_active_k(in_features, padded_k)
        eff_warps = effective_mxfp8_tc_gemv_warps(active_k, split_k, warps)
    else:
        eff_warps = max(1, int(warps))
    max_m_tiles = (int(max_rows) + 7) // 8
    est_regs = (48 + 14 * max_m_tiles) if n_tiles == 1 else (64 + 24 * max_m_tiles)
    return sm120_dsmem_auto_enabled(
        ordinal,
        n_blocks=n_blocks,
        split_k=split_k,
        warps=eff_warps,
        max_rows=max_rows,
        n_tiles=n_tiles,
        estimated_regs_per_thread=est_regs,
        max_rows_for_split4=None,
        env_var="B12X_TC_GEMV_DSMEM_SPLIT",
    )


def compile_mxfp8_tc_gemv(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    max_rows: int,
    split_k: int,
    warps: int,
    n_per_cta: int = 16,
    *,
    use_pdl: bool | None = None,
    use_dsmem: bool | None = None,
    output_dtype: str = "bfloat16",
):
    resolved_pdl = (
        sm120_consumer_pdl_enabled(
            ordinal,
            env_var="B12X_MXFP8_TC_GEMV_PDL",
            default=sm120_decode_pdl_default(ordinal),
        )
        if use_pdl is None
        else bool(use_pdl)
    )
    auto_dsmem = use_dsmem is None
    if auto_dsmem:
        resolved_dsmem = _mxfp8_tc_gemv_auto_dsmem(
            ordinal,
            n,
            split_k,
            n_per_cta,
            max_rows=max_rows,
            warps=warps,
            in_features=in_features,
            padded_k=padded_k,
        )
    else:
        resolved_dsmem = bool(use_dsmem)
        if resolved_dsmem and not sm120_dsmem_cluster_feasible(
            ordinal, num_splits=split_k
        ):
            raise ValueError(
                f"DSMEM cluster split-K (split_k={split_k}) is not supported on device {ordinal} / active stream context"
            )
    launcher = _compile_mxfp8_tc_gemv_cached(
        ordinal,
        n,
        in_features,
        padded_k,
        max_rows,
        split_k,
        warps,
        n_per_cta,
        resolved_pdl,
        resolved_dsmem,
        output_dtype,
    )
    if resolved_dsmem:
        active_k = mxfp8_tc_gemv_active_k(in_features, padded_k)
        eff_warps = effective_mxfp8_tc_gemv_warps(active_k, split_k, warps)
        n_blocks = (int(n) + int(n_per_cta) - 1) // int(n_per_cta)
        n_tiles = int(n_per_cta) // 16
        if not validate_launcher_dsmem_cluster(
            launcher,
            grid_x=n_blocks,
            cluster_size=split_k,
            threads_per_block=eff_warps * _LANES,
            dynamic_smem_bytes=dsmem_partials_smem_bytes(eff_warps, max_rows, n_tiles),
            require_single_wave=auto_dsmem
            and sm120_dsmem_auto_requires_single_wave(ordinal),
            ordinal=ordinal,
        ):
            if auto_dsmem:
                return _compile_mxfp8_tc_gemv_cached(
                    ordinal,
                    n,
                    in_features,
                    padded_k,
                    max_rows,
                    split_k,
                    warps,
                    n_per_cta,
                    resolved_pdl,
                    False,
                    output_dtype,
                )
            raise RuntimeError(
                f"Compiled MXFP8MultiRowTCGemvKernel cannot launch cluster_size={split_k} on device {ordinal}"
            )
    return launcher


compile_mxfp8_tc_gemv.cache_clear = _compile_mxfp8_tc_gemv_cached.cache_clear
compile_mxfp8_tc_gemv.cache_info = _compile_mxfp8_tc_gemv_cached.cache_info


@program_cache
def _compile_mxfp8_tc_gemv_rope_cached(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    max_rows: int,
    split_k: int,
    warps: int,
    n_per_cta: int,
    head_dim: int,
    rope_dim: int,
    use_pdl: bool,
    use_dsmem: bool,
):
    max_m_tiles = (int(max_rows) + 7) // 8
    active_k = mxfp8_tc_gemv_active_k(in_features, padded_k)
    eff_warps = effective_mxfp8_tc_gemv_warps(active_k, split_k, warps)
    n_per_cta = int(n_per_cta)
    head_dim = int(head_dim)
    rope_dim = int(rope_dim)
    use_pdl = bool(use_pdl)
    use_dsmem = bool(use_dsmem)
    kernel = MXFP8MultiRowTCGemvKernel(
        n,
        in_features,
        padded_k,
        max_m_tiles,
        split_k=split_k,
        warps=eff_warps,
        n_per_cta=n_per_cta,
        rope_head_dim=head_dim,
        rope_dim=rope_dim,
        use_pdl=use_pdl,
        use_dsmem=use_dsmem,
    )
    key = (
        int(n),
        int(in_features),
        int(padded_k),
        max_m_tiles,
        int(split_k),
        eff_warps,
        n_per_cta,
        head_dim,
        rope_dim,
        use_pdl,
        use_dsmem,
    )
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel.launch_rope,
            *fake,
            Int32(1),
            Int64(in_features),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.blockscaled.mxfp8_tc_gemv_rope", 12, key
            ),
        )

    partials_bytes = mxfp8_tc_gemv_partials_bytes(
        max_m_tiles * 8, n, split_k, n_per_cta
    )
    flags_bytes = mxfp8_tc_gemv_flags_bytes(n, split_k, n_per_cta)
    required_workspace = mxfp8_tc_gemv_workspace_bytes(
        max_m_tiles * 8, n, split_k, n_per_cta
    )

    def run(source, values, scale_bytes, output, cos_sin, scratch, flags, stream):
        cu_stream = cuda_stream_from_int_or_current(stream)
        if split_k > 1 and not use_dsmem:
            if scratch is None:
                raise ValueError(
                    "split_k > 1 without DSMEM requires scratch and flags buffers "
                    "(or a combined workspace)"
                )
            if flags is None:
                scratch_u8 = scratch.view(-1).view(torch.uint8)
                if scratch_u8.numel() < required_workspace:
                    raise ValueError(
                        "split_k > 1 without DSMEM requires scratch and flags buffers "
                        f"(or a combined workspace of {required_workspace} bytes, got {scratch_u8.numel()})"
                    )
                flags = scratch_u8[partials_bytes : partials_bytes + flags_bytes].view(
                    torch.uint32
                )
                zero_u32_async(flags, cu_stream)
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
                make_ptr(
                    Uint8, values.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    Uint8,
                    scale_bytes.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    BFloat16,
                    output.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Float32,
                    cos_sin.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                sc_ptr,
                fl_ptr,
                Int32(source.shape[0]),
                Int64(source.stride(0)),
                cu_stream,
            ),
        )

    run.use_dsmem = use_dsmem
    return attach_programs(run, raw)


def compile_mxfp8_tc_gemv_rope(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    max_rows: int,
    split_k: int,
    warps: int,
    n_per_cta: int = 16,
    head_dim: int = 512,
    rope_dim: int = 64,
    *,
    use_pdl: bool | None = None,
    use_dsmem: bool | None = None,
):
    resolved_pdl = (
        sm120_consumer_pdl_enabled(
            ordinal,
            env_var="B12X_MXFP8_TC_GEMV_PDL",
            default=sm120_decode_pdl_default(ordinal),
        )
        if use_pdl is None
        else bool(use_pdl)
    )
    auto_dsmem = use_dsmem is None
    if auto_dsmem:
        resolved_dsmem = _mxfp8_tc_gemv_auto_dsmem(
            ordinal,
            n,
            split_k,
            n_per_cta,
            max_rows=max_rows,
            warps=warps,
            in_features=in_features,
            padded_k=padded_k,
        )
    else:
        resolved_dsmem = bool(use_dsmem)
        if resolved_dsmem and not sm120_dsmem_cluster_feasible(
            ordinal, num_splits=split_k
        ):
            raise ValueError(
                f"DSMEM cluster split-K (split_k={split_k}) is not supported on device {ordinal} / active stream context"
            )
    launcher = _compile_mxfp8_tc_gemv_rope_cached(
        ordinal,
        n,
        in_features,
        padded_k,
        max_rows,
        split_k,
        warps,
        n_per_cta,
        head_dim,
        rope_dim,
        resolved_pdl,
        resolved_dsmem,
    )
    if resolved_dsmem:
        active_k = mxfp8_tc_gemv_active_k(in_features, padded_k)
        eff_warps = effective_mxfp8_tc_gemv_warps(active_k, split_k, warps)
        n_blocks = (int(n) + int(n_per_cta) - 1) // int(n_per_cta)
        n_tiles = int(n_per_cta) // 16
        if not validate_launcher_dsmem_cluster(
            launcher,
            grid_x=n_blocks,
            cluster_size=split_k,
            threads_per_block=eff_warps * _LANES,
            dynamic_smem_bytes=dsmem_partials_smem_bytes(eff_warps, max_rows, n_tiles),
            require_single_wave=auto_dsmem
            and sm120_dsmem_auto_requires_single_wave(ordinal),
            ordinal=ordinal,
        ):
            if auto_dsmem:
                return _compile_mxfp8_tc_gemv_rope_cached(
                    ordinal,
                    n,
                    in_features,
                    padded_k,
                    max_rows,
                    split_k,
                    warps,
                    n_per_cta,
                    head_dim,
                    rope_dim,
                    resolved_pdl,
                    False,
                )
            raise RuntimeError(
                f"Compiled MXFP8MultiRowTCGemvKernel (rope) cannot launch cluster_size={split_k} on device {ordinal}"
            )
    return launcher


compile_mxfp8_tc_gemv_rope.cache_clear = _compile_mxfp8_tc_gemv_rope_cached.cache_clear
compile_mxfp8_tc_gemv_rope.cache_info = _compile_mxfp8_tc_gemv_rope_cached.cache_info
