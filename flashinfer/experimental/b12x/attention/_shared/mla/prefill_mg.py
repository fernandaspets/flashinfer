"""FlashInfer-shaped SM120 DSV4/GLM MG prefill path.

One CTA handles up to two HPB=16 head groups and reuses a single NoPE KV gather
across them. GLM TP8 uses a half-full head group and packs the accurate PV
HIGH/LOW residual pair into the lower/upper rows of one m16 MMA. The DSV4 RoPE
payload is intentionally not bulk-staged into smem; QK-RoPE and XV-RoPE read it
from global/L2.
"""

from __future__ import annotations

import math
import os
from dataclasses import replace

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import Boolean, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
import cutlass._mlir.ir as ir
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x.attention._shared.cute.ops import LOG2_E
from b12x._lib.compiler import (
    DimKey,
    KernelCompileSpec,
    key_field,
    tensor_key,
)
from b12x._lib.compiler import launch as b12x_launch, run_compiled
from b12x._lib.compile_plan import compile_only_launches_enabled
from b12x._lib.intrinsics.atomics import (
    atomic_max_shared_f32_offset,
    ld_shared_f32_offset,
    st_shared_bf16_from_f32,
    st_shared_bf16x2_from_f32,
    st_shared_f32_offset,
    st_shared_u32,
)
from b12x._lib.intrinsics.packed import (
    bfloat2_hmax2,
    byte_perm,
    fp8x4_e4m3_to_half2x2,
    mxfp8_pair_to_bf16x2_sm120,
    nvfp4_pair_to_bf16x2_sm120,
    pack_f32x2_to_bfloat2,
    pack_f32x2_to_half2,
)
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_b16,
    ld_global_cs_v4_u32,
    ld_global_nc_u32,
    ld_global_v4_f32,
    ld_shared_u16_offset,
    ld_shared_u8_offset,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x2_b16,
    ldmatrix_m8n8x4_b16,
    ldmatrix_m16n16x1_trans_b8,
    quantize_scaled_store_shared_v2_e4m3,
    shared_ptr_to_u32,
    st_global_u32,
    st_shared_u8,
    st_shared_v4_u32,
)
from b12x._lib.intrinsics.conversion import (
    cvt_e4m3_to_f32_via_f16,
    cvt_f32x4_to_e4m3x4,
    dequant_kv_e4m3_pair_to_bf16x2,
    f16x2_to_f32x2,
    fp4_decode_2,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32, fmin_f32, rcp_approx_ftz
from b12x._lib.intrinsics.constants import mma_m16n8k16_f32_bf16
from b12x._lib.intrinsics.mma import (
    f16_mma_m16n8k16_f32,
    mma_m16n8k32_f32_e4m3,
    mxfp8_mma_m16n8k32_f32_e4m3,
)

from .decode_math import (
    EPILOGUE_FINAL_BF16,
    _cvt_e4m3x2_to_f16x2,
    _cvt_f32x2_to_e4m3x2,
    _d2_load_b_fp8,
    _d2_load_b_fp8_perm,
    _exp2_approx_ftz_f32,
    _fp32_to_ue8m0_byte,
    _ld_u8_zext,
    _mixed_pairs_to_bf16x2_sm120,
    _nvfp4_pair_bfloat2,
    _u32_to_f32,
    _ue8m0_zext_byte_to_fp32,
    _w_perm_col,
    ld_shared_f32,
    ld_shared_u32,
    s0_quantize_q_to_smem,
    s0_normalize_dsv41_kv_to_fp8,
    s1_qk_nope_block_scaled,
    s6_xv_nope,
    st_shared_f32,
    s7_compute_inv_normalizers,
    s7_epilogue,
    s7_stage_bf16_smem,
    s7_write_base2_lse,
)
from .io_mg import (
    io_issue_gather_dsv4_nope,
    io_issue_gather_glm_mg,
    prefill_full_mbar_arrive_count,
)
from .smem_mg import (
    _MATH_WARPS,
    get_prefill_mg_shared_storage_cls,
    make_smem_layout_mg,
)
from .traits import (
    ComputeMode,
    ModelType,
    ScaleFormat,
    UnifiedMLATraits,
    is_glm_model_type,
    make_unified_traits,
    resolve_unplanned_traits,
)


_CAND_WINDOW = 64
_DSV4_HEAD_DIM = 512
_GLM_HEAD_DIM = 576
_GLM_NEXT_HEAD_DIM = 512
_PREFILL_BLOCK_THREADS = 384
_PREFILL_IO_THREADS = 128
_IO_REGS = 32
_MATH_REGS = 232
_H32_IO_REGS = 24
_H32_MATH_REGS = 240
_DSV4_IO_STRIDE = 576
_DSV4_ROPE_GMEM_OFFSET = 448
# GLM (ARBITRARY_FP32) per-token record: 512 e4m3 nope + 16 inline fp32 scales +
# 128 bf16 rope == 656B. RoPE byte offset within the record == 528 (D_NOPE +
# 4*4 inline-scale bytes). MG reads it from global/L2 (no smem staging).
_GLM_IO_STRIDE = 656
_GLM_ROPE_GMEM_OFFSET = 528
# NVFP4 MLA latent record: 256B packed E2M1 NoPE + 32B E4M3 group-16 scales +
# 16B pad + 128B bf16 rope == 432B. RoPE byte offset within the record == 304.
# Inside the staged 288B smem row the scale bytes sit at offset 256.
_NVFP4_IO_STRIDE = 432
_NVFP4_ROPE_GMEM_OFFSET = 304
_NVFP4_FP8_ROPE_IO_STRIDE = 368
_NVFP4_FP8_ROPE_SCALE_OFFSET = 288
_NVFP4_SCALE_OFFSET = 256
_NVFP4_SCALE_GROUP = 16


@cute.jit
def _ld_global_index_i32(index_base_ptr: Int64, entry: Int32) -> Int32:
    """Load one selected-token index directly from the tile's global row."""
    return Int32(ld_global_nc_u32(index_base_ptr + entry.to(Int64) * Int64(4)))


@cute.jit
def _ld_valid_global_index_i32(
    index_base_ptr: Int64, entry: Int32, valid_count: Int32
) -> Int32:
    index = Int32(-1)
    if entry < valid_count:
        index = _ld_global_index_i32(index_base_ptr, entry)
    return index


@cute.jit
def s3_mask_and_scale_global(
    qk,
    index_base_ptr: Int64,
    warp_first_cand: Int32,
    split_cand_start: Int32,
    split_cand_end: Int32,
    section_len: Int32,
    sm_scale_log2: Float32,
    lane: Int32,
):
    """FI-shaped S3: validate candidates from the global selected-index row."""
    tid = lane & Int32(3)
    c0 = warp_first_cand + tid * Int32(2)
    c1 = c0 + Int32(1)
    abs_c0 = c0 + split_cand_start
    abs_c1 = c1 + split_cand_start

    idx0 = Int32(-1)
    if abs_c0 < section_len:
        idx0 = _ld_global_index_i32(index_base_ptr, c0)
    idx1 = Int32(-1)
    if abs_c1 < section_len:
        idx1 = _ld_global_index_i32(index_base_ptr, c1)

    if abs_c0 >= split_cand_end or idx0 < Int32(0):
        qk[0] = Float32(-1.0e30)
        qk[2] = Float32(-1.0e30)
    if abs_c1 >= split_cand_end or idx1 < Int32(0):
        qk[1] = Float32(-1.0e30)
        qk[3] = Float32(-1.0e30)

    qk[0] = qk[0] * sm_scale_log2
    qk[1] = qk[1] * sm_scale_log2
    qk[2] = qk[2] * sm_scale_log2
    qk[3] = qk[3] * sm_scale_log2
    return qk


@cute.jit
def _wfp8_row_xor(row: Int32) -> Int32:
    """FlashInfer DSV4-dual W (A-operand) smem-bank-conflict swizzle.

    Matches ``wfp8_row_xor`` in ldmatrix_sm120.cuh:76 (``row ^ (row >> 3)``).
    A self-inverse bijection on [0, 15] (it flips bit 0 with bit 3), so applying
    it symmetrically at the W store AND the ldmatrix load is numerically identity
    -- it is a pure smem-bank-conflict swizzle. Only the DSV4 dual ``pbs_extra==2``
    XV path enables it (USE_WFP8_ROW_XOR = DUAL_CACHE && pbs_extra==2,
    prefill_kernel.cuh:624); every other caller passes ``row_xor=False`` and stays
    byte-identical (the const_expr gate elides this call so the address arithmetic
    is textually unchanged).
    """
    return row ^ (row >> Int32(3))


def _to_cute(x, dtype, align=16, dynamic_layout=False):
    if x.device.type == "meta" and compile_only_launches_enabled():
        if dynamic_layout:
            raise ValueError(
                "metadata cache descriptors require the production static layout"
            )
        from cutlass.cute.runtime import make_fake_tensor

        return make_fake_tensor(
            dtype, tuple(x.shape), tuple(x.stride()), assumed_align=align
        )
    if compile_only_launches_enabled() and hasattr(x, "fake_mode"):
        from cutlass.cute.runtime import make_fake_tensor

        leading_dim = next(
            (idx for idx, stride in enumerate(x.stride()) if stride == 1), None
        )
        if dynamic_layout and x.ndim >= 1 and leading_dim is not None:
            shape = tuple(cute.sym_int(32) for _ in x.shape)
            strides = tuple(
                1 if idx == leading_dim else cute.sym_int(64) for idx in range(x.ndim)
            )
        else:
            if x.numel() == 0:
                # Preserve empty optional arguments; CuTe fake layouts require
                # positive extents, while an empty CPU tensor owns no storage.
                from torch._subclasses.fake_tensor import unset_fake_temporarily

                with unset_fake_temporarily():
                    empty = torch.empty_strided(
                        tuple(x.shape),
                        tuple(x.stride()),
                        dtype=x.dtype,
                        device="cpu",
                    )
                converted = from_dlpack(empty, assumed_align=align)
                converted.element_type = dtype
                return converted
            shape, strides = tuple(x.shape), tuple(x.stride())
        return make_fake_tensor(dtype, shape, strides, assumed_align=align)
    c = from_dlpack(x, assumed_align=align)
    c.element_type = dtype
    if dynamic_layout and x.ndim >= 1:
        leading_dim = next(
            (idx for idx, stride in enumerate(x.stride()) if stride == 1), None
        )
        if leading_dim is not None:
            c = c.mark_layout_dynamic(leading_dim=leading_dim)
    return c


def _cache_base_tensor(cache: torch.Tensor) -> torch.Tensor:
    if cache.is_contiguous():
        return cache.reshape(-1)
    if cache.ndim < 2:
        return cache
    if not all(cache.shape):
        return torch.as_strided(cache, size=(0,), stride=(1,))

    # Packed vLLM cache views retain page subdimensions and a storage_offset
    # into a larger per-block allocation. The MG kernels do raw pointer-offset
    # indexing, so expose this layer's full physical span as a 1-D view and keep
    # the packed block stride in the explicit stride argument.
    span = 1
    for size, stride in zip(cache.shape, cache.stride(), strict=True):
        span += (int(size) - 1) * int(stride)
    return torch.as_strided(cache, size=(span,), stride=(1,))


def _cache_block_stride_bytes(
    cache: torch.Tensor,
    *,
    page_size: int,
    is_glm: bool = False,
    model_type: int | None = None,
    record_bytes: int | None = None,
    cache_kind: str | None = None,
) -> int:
    from b12x.attention._shared.mla.compressed_reference import (
        COMPRESSED_SPARSE_MLA_BYTES_PER_TOKEN,
    )
    from b12x.attention._shared.mla.kv_cache import page_nbytes as cache_page_nbytes

    is_dsv41 = model_type == ModelType.DSV41
    if is_dsv41:
        # Derive both DSV4.1 SWA (528 B/tok) and indexed (288 B/tok) page
        # payloads from kv_cache.page_nbytes unless an explicit override is
        # supplied by a caller/test.
        if record_bytes is not None:
            expected = int(page_size) * int(record_bytes)
        else:
            if cache_kind is None:
                raise ValueError(
                    "DSV41 cache block stride requires explicit cache_kind "
                    "('swa' or 'indexed') when record_bytes is omitted"
                )
            expected = cache_page_nbytes(
                int(page_size),
                cache_format="deepseek_v41",
                cache_kind=cache_kind,
            )
        if cache.ndim >= 2:
            page_width_bytes = math.prod(int(dim) for dim in cache.shape[1:]) * int(
                cache.element_size()
            )
            if page_width_bytes != expected:
                raise ValueError(
                    f"SM120 DSV41 {cache_kind or 'custom'} cache page width "
                    f"{page_width_bytes} does not match expected page payload "
                    f"{expected}"
                )
    elif is_glm:
        # GLM-family per-token contiguous record: 656B (ARBITRARY_FP32) or
        # 432B (NVFP4_E4M3). ``record_bytes`` comes from traits.kv_gmem_stride.
        rec = int(record_bytes) if record_bytes is not None else _GLM_IO_STRIDE
        expected = int(page_size) * rec
    else:
        expected = int(page_size) * COMPRESSED_SPARSE_MLA_BYTES_PER_TOKEN
    if is_glm and not is_dsv41 and cache.is_contiguous():
        return expected
    # Use the tensor's physical page stride for padded views.
    if cache.ndim >= 2:
        stride = int(cache.stride(0)) * int(cache.element_size())
        if stride < expected:
            raise ValueError(
                f"SM120 sparse MLA prefill cache block stride {stride} is "
                f"smaller than page payload {expected}"
            )
        return stride
    return expected


def _topk_bucket(topk: int) -> int:
    return 1 << (max(int(topk), 1) - 1).bit_length()


@cute.jit
def _smem_byte(base_addr: Int32, byte_off) -> Int32:
    return base_addr + Int32(byte_off)


@cute.jit
def _dsv4_record_off(
    idx: Int32, page_block_size: Int32, stride_kv_block: Int64
) -> Int64:
    block_idx = idx // page_block_size
    local_idx = idx - block_idx * page_block_size
    return Int64(block_idx) * stride_kv_block + Int64(local_idx) * Int64(
        _DSV4_IO_STRIDE
    )


@cute.jit
def _dsv4_rope_base_off(
    idx: Int32, page_block_size: Int32, stride_kv_block: Int64
) -> Int64:
    """Full DSV4 RoPE-record offset used by the QK prefetch paths."""
    if idx < Int32(0):
        idx = Int32(0)
    return _dsv4_record_off(idx, page_block_size, stride_kv_block) + Int64(
        _DSV4_ROPE_GMEM_OFFSET
    )


@cute.jit
def _ld_global_dsv4_rope_b16(
    rope_dim_ptr: Int64,
    idx: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
) -> Uint32:
    out = Uint32(0)
    if idx >= Int32(0):
        byte_off = _dsv4_record_off(idx, page_block_size, stride_kv_block)
        out = ld_global_b16(rope_dim_ptr + byte_off)
    return out


@cute.jit
def s2_qk_rope_global_dsv4(
    qk,
    q_rope_base_addr: Int32,
    kv_cache_u8: cute.Tensor,
    index_base_ptr: Int64,
    warp_first_cand: Int32,
    lane: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
    *,
    d_rope: cutlass.Constexpr,
):
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)
    entry = warp_first_cand + gid
    idx = _ld_global_index_i32(index_base_ptr, entry)
    rope_base = _dsv4_rope_base_off(idx, page_block_size, stride_kv_block)

    for ks in cutlass.range_constexpr(d_rope // 16):
        ko = Int32(ks) * Int32(16)
        a_byte = a_row * Int32(d_rope * 2) + (ko + a_col) * Int32(2)
        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(_smem_byte(q_rope_base_addr, a_byte))
        b0 = ld_global_nc_u32(
            get_ptr_as_int64(
                kv_cache_u8, rope_base + Int64(ko + tid * Int32(2)) * Int64(2)
            )
        )
        b1 = ld_global_nc_u32(
            get_ptr_as_int64(
                kv_cache_u8,
                rope_base + Int64(ko + Int32(8) + tid * Int32(2)) * Int64(2),
            )
        )
        qk[0], qk[1], qk[2], qk[3] = mma_m16n8k16_f32_bf16(
            qk[0], qk[1], qk[2], qk[3], a0, a1, a2, a3, b0, b1
        )
    return qk


@cute.jit
def s2_qk_rope_global_mg_dsv4(
    qk0,
    qk1,
    q_rope_g0_addr: Int32,
    q_rope_g1_addr: Int32,
    kv_cache_u8: cute.Tensor,
    index_base_ptr: Int64,
    warp_first_cand: Int32,
    lane: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
    base_delta: Int64,
    valid_count: Int32,
    *,
    d_rope: cutlass.Constexpr,
    q_rope_stride: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """Fused DSV4 QK-RoPE.

    The KV-RoPE B operand (b0/b1) depends only on the candidate token and the
    rope chunk -- NOT on the head group. FlashInfer's prefill prefetches it once
    per tile (``prefetch_kv_rope``) and reuses it for both groups
    (``compute_qk_rope`` x MG_N_HG). This fuses the per-group
    ``s2_qk_rope_global_dsv4`` calls so the vectorized (b16-pair = nc.u32) KV-RoPE
    gather runs ONCE per CTA tile instead of once per head group, halving the
    QK-RoPE global loads. Numerically identical: same B operands, same MMAs. When
    ``n_hg==1`` the group-1 ldmatrix+MMA const_expr-elides.
    """
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)
    entry = warp_first_cand + gid
    idx = _ld_valid_global_index_i32(index_base_ptr, entry, valid_count)
    rope_base = _dsv4_rope_base_off(idx, page_block_size, stride_kv_block) + base_delta

    for ks in cutlass.range_constexpr(d_rope // 16):
        ko = Int32(ks) * Int32(16)
        # KV-RoPE B operand: loaded once, shared across both head groups.
        b0 = ld_global_nc_u32(
            get_ptr_as_int64(
                kv_cache_u8, rope_base + Int64(ko + tid * Int32(2)) * Int64(2)
            )
        )
        b1 = ld_global_nc_u32(
            get_ptr_as_int64(
                kv_cache_u8,
                rope_base + Int64(ko + Int32(8) + tid * Int32(2)) * Int64(2),
            )
        )
        a_byte = (a_row * Int32(q_rope_stride) + (ko + a_col)) * Int32(2)
        a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(_smem_byte(q_rope_g0_addr, a_byte))
        qk0[0], qk0[1], qk0[2], qk0[3] = mma_m16n8k16_f32_bf16(
            qk0[0], qk0[1], qk0[2], qk0[3], a00, a01, a02, a03, b0, b1
        )
        if cutlass.const_expr(n_hg == 2):
            a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(_smem_byte(q_rope_g1_addr, a_byte))
            qk1[0], qk1[1], qk1[2], qk1[3] = mma_m16n8k16_f32_bf16(
                qk1[0], qk1[1], qk1[2], qk1[3], a10, a11, a12, a13, b0, b1
            )
    return qk0, qk1


# =============================================================================
# GLM (ARBITRARY_FP32) MG QK-RoPE from global/L2.
#
# Like the DSV4 MG path, GLM MG reads the KV-RoPE B operand from global/L2 (no
# smem staging), so the 528-stride GLM KV fits the carveout for mg_n_hg==2. The
# GLM record is 656B (512 nope + 16 inline fp32 scales + 128 bf16 rope), so the
# rope byte offset within a token record is 528. The numerics are identical to
# the validated GLM decode path (decode_math.s2_qk_rope_bf16): same bf16 rope
# values, same per-lane scalar packing into the bf16 m16n8k16 MMA B operand.
# =============================================================================
@cute.jit
def _glm_rope_base_off(
    idx: Int32, page_block_size: Int32, stride_kv_block: Int64
) -> Int64:
    if idx < Int32(0):
        idx = Int32(0)
    block_idx = idx // page_block_size
    local_idx = idx - block_idx * page_block_size
    return (
        Int64(block_idx) * stride_kv_block
        + Int64(local_idx) * Int64(_GLM_IO_STRIDE)
        + Int64(_GLM_ROPE_GMEM_OFFSET)
    )


@cute.jit
def _nvfp4_rope_base_off(
    idx: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
    *,
    fp8_rope: cutlass.Constexpr = False,
) -> Int64:
    if idx < Int32(0):
        idx = Int32(0)
    block_idx = idx // page_block_size
    local_idx = idx - block_idx * page_block_size
    if cutlass.const_expr(fp8_rope):
        record_stride = Int64(_NVFP4_FP8_ROPE_IO_STRIDE)
    else:
        record_stride = Int64(_NVFP4_IO_STRIDE)
    return (
        Int64(block_idx) * stride_kv_block
        + Int64(local_idx) * record_stride
        + Int64(_NVFP4_ROPE_GMEM_OFFSET)
    )


@cute.jit
def _ld_global_glm_rope_u32(
    kv_cache_u8: cute.Tensor,
    rope_base: Int64,
    elem: Int32,
) -> Uint32:
    """Load two consecutive bf16 rope elems (one u32) from global at rope_base +
    elem*2 bytes. ``elem`` is even (the lane reads bf16 pairs)."""
    return ld_global_nc_u32(
        get_ptr_as_int64(kv_cache_u8, rope_base + Int64(elem) * Int64(2))
    )


@cute.jit
def _ld_global_nvfp4_fp8_rope_bfloat2(
    kv_cache_u8: cute.Tensor,
    rope_base: Int64,
    elem_even: Int32,
    scale: Float32,
) -> Uint32:
    """Load/dequant two adjacent E4M3 post-RoPE values to packed BF16."""
    pair = ld_global_b16(get_ptr_as_int64(kv_cache_u8, rope_base + Int64(elem_even)))
    v0 = cvt_e4m3_to_f32_via_f16(pair & Uint32(0xFF)) * scale
    v1 = cvt_e4m3_to_f32_via_f16((pair >> Uint32(8)) & Uint32(0xFF)) * scale
    return pack_f32x2_to_bfloat2(v0, v1)


@cute.jit
def s2_qk_rope_regs_mg_glm(
    qk0,
    qk1,
    q_rope_regs0,
    q_rope_regs1,
    kv_cache_u8: cute.Tensor,
    index_base_ptr: Int64,
    warp_first_cand: Int32,
    lane: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
    *,
    d_rope: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
    scale_format: cutlass.Constexpr = 1,
    fp8_rope: cutlass.Constexpr = False,
):
    """GLM MG QK-RoPE. Mirrors ``s2_qk_rope_regs_mg_dsv4`` (registerized Q-rope A,
    KV-rope B from global) but with the GLM record geometry and the GLM B-operand
    packing (decode_math.s2_qk_rope_bf16): each lane's K-rope entry is
    ``warp_first_cand + gid`` (NOT the DSV4 nt/tid layout), and b0/b1 are two
    consecutive bf16 rope-pairs of THAT one entry's rope row. The B operand
    depends only on the candidate token + rope chunk, so it is gathered once and
    reused across both head groups (n_hg==2).

    ``scale_format`` (const_expr) selects the record geometry: ARBITRARY_FP32
    (1, 656B record, rope at 528) or NVFP4_E4M3 (2, 432B record, rope at 304).
    The rope payload itself is BF16 in BOTH formats -- bit-identical loads."""
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    entry = warp_first_cand + gid
    idx = _ld_global_index_i32(index_base_ptr, entry)
    if cutlass.const_expr(scale_format == 2):
        rope_base = _nvfp4_rope_base_off(
            idx,
            page_block_size,
            stride_kv_block,
            fp8_rope=fp8_rope,
        )
    else:
        rope_base = _glm_rope_base_off(idx, page_block_size, stride_kv_block)
    hi0 = cutlass.const_expr(valid_hpb > 8)

    if cutlass.const_expr(scale_format == 2 and fp8_rope):
        rope_scale, _, _, _ = ld_global_v4_f32(
            get_ptr_as_int64(
                kv_cache_u8,
                rope_base
                + Int64(_NVFP4_FP8_ROPE_SCALE_OFFSET - _NVFP4_ROPE_GMEM_OFFSET),
            )
        )
    else:
        rope_scale = Float32(1.0)

    for ks in cutlass.range_constexpr(d_rope // 16):
        ko = Int32(ks) * Int32(16)
        # decode_math.s2_qk_rope_bf16 B packing: b0 = rope[ko + tid*2 .. +1],
        # b1 = rope[ko + tid*2 + 8 .. +9] of this entry's rope row.
        if cutlass.const_expr(scale_format == 2 and fp8_rope):
            b0 = _ld_global_nvfp4_fp8_rope_bfloat2(
                kv_cache_u8, rope_base, ko + tid * Int32(2), rope_scale
            )
            b1 = _ld_global_nvfp4_fp8_rope_bfloat2(
                kv_cache_u8,
                rope_base,
                ko + tid * Int32(2) + Int32(8),
                rope_scale,
            )
        else:
            b0 = _ld_global_glm_rope_u32(kv_cache_u8, rope_base, ko + tid * Int32(2))
            b1 = _ld_global_glm_rope_u32(
                kv_cache_u8, rope_base, ko + tid * Int32(2) + Int32(8)
            )
        base = Int32(ks) * Int32(4)
        d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(
            qk0[0],
            qk0[1],
            qk0[2],
            qk0[3],
            q_rope_regs0[base + 0],
            q_rope_regs0[base + 1],
            q_rope_regs0[base + 2],
            q_rope_regs0[base + 3],
            b0,
            b1,
        )
        qk0[0] = d0
        qk0[1] = d1
        if cutlass.const_expr(hi0):
            qk0[2] = d2
            qk0[3] = d3
        if cutlass.const_expr(n_hg == 2):
            qk1[0], qk1[1], qk1[2], qk1[3] = mma_m16n8k16_f32_bf16(
                qk1[0],
                qk1[1],
                qk1[2],
                qk1[3],
                q_rope_regs1[base + 0],
                q_rope_regs1[base + 1],
                q_rope_regs1[base + 2],
                q_rope_regs1[base + 3],
                b0,
                b1,
            )
    return qk0, qk1


# =============================================================================
# BF16-QK (ComputeMode.BF16) MG specialization
#
# Mirrors FlashInfer's sparse_mla prefill BF16-QK path (prefill_kernel.cuh
# :788-931 / common/q_rope.cuh): S0 loads Q-NoPE straight to BF16 smem (NO FP8
# Q-quant prologue); S1 QK-NoPE does per-thread inline FP8->BF16 K dequant
# (cvt.rn.f16x2.e4m3x2 * UE8M0 fp32 scale -> cvt.rn.bf16x2.f32) and a bf16
# m16n8k16 MMA, fusing the two head groups so the K dequant + B operand run ONCE
# per K-step. XV (S5/S6) stays FP8 -- unchanged from the FP8 path.
# =============================================================================
@cute.jit
def _s0_load_q_vec_one(
    q_base_ptr: Int64,
    g0_addr: Int32,
    g1_addr: Int32,
    head_base: Int32,
    i: Int32,
    *,
    hpb: cutlass.Constexpr,
    vecs_dim: cutlass.Constexpr,
    dst_stride: cutlass.Constexpr,
    dim_offset: cutlass.Constexpr,
    n_hg: cutlass.Constexpr,
    valid_hpb: cutlass.Constexpr,
    q_stride_head: cutlass.Constexpr,
):
    if cutlass.const_expr(n_hg == 2):
        g = i // Int32(hpb * vecs_dim)
        rem = i - g * Int32(hpb * vecs_dim)
    else:
        g = Int32(0)
        rem = i
    h = rem // Int32(vecs_dim)
    d = (rem - h * Int32(vecs_dim)) * Int32(8)
    dst = g0_addr
    if cutlass.const_expr(n_hg == 2):
        if g != Int32(0):
            dst = g1_addr
    v0, v1, v2, v3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
    if cutlass.const_expr(valid_hpb == hpb):
        v0, v1, v2, v3 = ld_global_cs_v4_u32(
            q_base_ptr
            + (
                (head_base + g * Int32(hpb) + h).to(Int64) * Int64(q_stride_head)
                + Int64(dim_offset)
                + d.to(Int64)
            )
            * Int64(2)
        )
    else:
        if h < Int32(valid_hpb):
            v0, v1, v2, v3 = ld_global_cs_v4_u32(
                q_base_ptr
                + (
                    (head_base + g * Int32(hpb) + h).to(Int64) * Int64(q_stride_head)
                    + Int64(dim_offset)
                    + d.to(Int64)
                )
                * Int64(2)
            )
    st_shared_v4_u32(dst + (h * Int32(dst_stride) + d) * Int32(2), v0, v1, v2, v3)


@cute.jit
def s0_load_q_bf16_to_smem_mg(
    q_token: cute.Tensor,  # (NUM_HEADS, D_QK) bf16 view for this token
    q_nope_bf16_g0_addr: Int32,  # smem addr of group-0 Q-NoPE bf16 buffer
    q_nope_bf16_g1_addr: Int32,  # smem addr of group-1 Q-NoPE bf16 buffer
    q_rope_g0_addr: Int32,  # smem addr of group-0 Q-rope bf16 scratch
    q_rope_g1_addr: Int32,  # smem addr of group-1 Q-rope bf16 scratch
    head_base: Int32,  # first head index of this CTA (h_start)
    tid: Int32,
    *,
    d_nope: cutlass.Constexpr,  # 448 or 512
    d_rope: cutlass.Constexpr,  # 64 or 0
    hpb: cutlass.Constexpr,  # 16
    q_nope_bf16_stride: cutlass.Constexpr,  # D_NOPE + 8
    q_rope_stride: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,  # 256
    barrier_id: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
    vec_q: cutlass.Constexpr = False,
    q_stride_head: cutlass.Constexpr = 0,
):
    """S0 (BF16): cooperative gmem->smem BF16 copy of Q-NoPE + Q-rope for the
    ``n_hg`` head groups. Uses streaming (.cs / evict-first) 128-bit vector
    loads when Q is 16-byte aligned and contiguous along the head dimension so
    one-shot Q streams do not evict L2-resident compressed KV pages, falling
    back to the scalar path on misaligned/strided layouts."""
    bar_kw = dict(barrier_id=barrier_id, number_of_threads=num_threads)

    if cutlass.const_expr(vec_q):
        q_base_ptr = get_ptr_as_int64(q_token, Int64(0))
        if (q_base_ptr.to(Int32) & Int32(15)) == Int32(0):
            vecs_nope = d_nope // 8
            total_nope = n_hg * hpb * vecs_nope
            steps_nope = (total_nope + num_threads - 1) // num_threads
            if cutlass.const_expr(total_nope % num_threads == 0):
                loaded_nope = []
                dsts_nope = []
                for step in cutlass.range_constexpr(steps_nope):
                    i = Int32(step * num_threads) + tid
                    if cutlass.const_expr(n_hg == 2):
                        g = i // Int32(hpb * vecs_nope)
                        rem = i - g * Int32(hpb * vecs_nope)
                    else:
                        g = Int32(0)
                        rem = i
                    h = rem // Int32(vecs_nope)
                    d = (rem - h * Int32(vecs_nope)) * Int32(8)
                    dst = q_nope_bf16_g0_addr
                    if cutlass.const_expr(n_hg == 2):
                        if g != Int32(0):
                            dst = q_nope_bf16_g1_addr
                    v0, v1, v2, v3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    if cutlass.const_expr(valid_hpb == hpb):
                        v0, v1, v2, v3 = ld_global_cs_v4_u32(
                            q_base_ptr
                            + (
                                (head_base + g * Int32(hpb) + h).to(Int64)
                                * Int64(q_stride_head)
                                + d.to(Int64)
                            )
                            * Int64(2)
                        )
                    else:
                        if h < Int32(valid_hpb):
                            v0, v1, v2, v3 = ld_global_cs_v4_u32(
                                q_base_ptr
                                + (
                                    (head_base + g * Int32(hpb) + h).to(Int64)
                                    * Int64(q_stride_head)
                                    + d.to(Int64)
                                )
                                * Int64(2)
                            )
                    loaded_nope.append((v0, v1, v2, v3))
                    dsts_nope.append(
                        dst + (h * Int32(q_nope_bf16_stride) + d) * Int32(2)
                    )
                for step in cutlass.range_constexpr(steps_nope):
                    v0, v1, v2, v3 = loaded_nope[step]
                    st_shared_v4_u32(dsts_nope[step], v0, v1, v2, v3)
            else:
                for step in cutlass.range_constexpr(steps_nope):
                    i = Int32(step * num_threads) + tid
                    if i < Int32(total_nope):
                        _s0_load_q_vec_one(
                            q_base_ptr,
                            q_nope_bf16_g0_addr,
                            q_nope_bf16_g1_addr,
                            head_base,
                            i,
                            hpb=hpb,
                            vecs_dim=vecs_nope,
                            dst_stride=q_nope_bf16_stride,
                            dim_offset=0,
                            n_hg=n_hg,
                            valid_hpb=valid_hpb,
                            q_stride_head=q_stride_head,
                        )

            if cutlass.const_expr(d_rope > 0):
                vecs_rope = d_rope // 8
                total_rope = n_hg * hpb * vecs_rope
                steps_rope = (total_rope + num_threads - 1) // num_threads
                if cutlass.const_expr(total_rope % num_threads == 0):
                    for step in cutlass.range_constexpr(steps_rope):
                        i = Int32(step * num_threads) + tid
                        _s0_load_q_vec_one(
                            q_base_ptr,
                            q_rope_g0_addr,
                            q_rope_g1_addr,
                            head_base,
                            i,
                            hpb=hpb,
                            vecs_dim=vecs_rope,
                            dst_stride=q_rope_stride,
                            dim_offset=d_nope,
                            n_hg=n_hg,
                            valid_hpb=valid_hpb,
                            q_stride_head=q_stride_head,
                        )
                else:
                    for step in cutlass.range_constexpr(steps_rope):
                        i = Int32(step * num_threads) + tid
                        if i < Int32(total_rope):
                            _s0_load_q_vec_one(
                                q_base_ptr,
                                q_rope_g0_addr,
                                q_rope_g1_addr,
                                head_base,
                                i,
                                hpb=hpb,
                                vecs_dim=vecs_rope,
                                dst_stride=q_rope_stride,
                                dim_offset=d_nope,
                                n_hg=n_hg,
                                valid_hpb=valid_hpb,
                                q_stride_head=q_stride_head,
                            )
        else:
            i = tid
            while i < Int32(n_hg * hpb * d_nope):
                g = i // Int32(hpb * d_nope)
                rem = i - g * Int32(hpb * d_nope)
                h = rem // Int32(d_nope)
                d = rem - h * Int32(d_nope)
                dst = q_nope_bf16_g0_addr
                if cutlass.const_expr(n_hg == 2):
                    if g != Int32(0):
                        dst = q_nope_bf16_g1_addr
                if cutlass.const_expr(valid_hpb == hpb):
                    val = Float32(q_token[head_base + g * Int32(hpb) + h, d])
                else:
                    val = Float32(0.0)
                    if h < valid_hpb:
                        val = Float32(q_token[head_base + g * Int32(hpb) + h, d])
                st_shared_bf16_from_f32(
                    dst + (h * Int32(q_nope_bf16_stride) + d) * Int32(2), val
                )
                i += Int32(num_threads)

            if cutlass.const_expr(d_rope > 0):
                i = tid
                while i < Int32(n_hg * hpb * d_rope):
                    g = i // Int32(hpb * d_rope)
                    rem = i - g * Int32(hpb * d_rope)
                    h = rem // Int32(d_rope)
                    d = rem - h * Int32(d_rope)
                    dst = q_rope_g0_addr
                    if cutlass.const_expr(n_hg == 2):
                        if g != Int32(0):
                            dst = q_rope_g1_addr
                    if cutlass.const_expr(valid_hpb == hpb):
                        val = Float32(
                            q_token[head_base + g * Int32(hpb) + h, Int32(d_nope) + d]
                        )
                    else:
                        val = Float32(0.0)
                        if h < valid_hpb:
                            val = Float32(
                                q_token[
                                    head_base + g * Int32(hpb) + h, Int32(d_nope) + d
                                ]
                            )
                    st_shared_bf16_from_f32(
                        dst + (h * Int32(q_rope_stride) + d) * Int32(2), val
                    )
                    i += Int32(num_threads)
    else:
        # Q-NoPE -> bf16 smem (all groups). group g head h dim d.
        i = tid
        while i < Int32(n_hg * hpb * d_nope):
            g = i // Int32(hpb * d_nope)
            rem = i - g * Int32(hpb * d_nope)
            h = rem // Int32(d_nope)
            d = rem - h * Int32(d_nope)
            dst = q_nope_bf16_g0_addr
            if cutlass.const_expr(n_hg == 2):
                if g != Int32(0):
                    dst = q_nope_bf16_g1_addr
            if cutlass.const_expr(valid_hpb == hpb):
                val = Float32(q_token[head_base + g * Int32(hpb) + h, d])
            else:
                val = Float32(0.0)
                if h < valid_hpb:
                    val = Float32(q_token[head_base + g * Int32(hpb) + h, d])
            st_shared_bf16_from_f32(
                dst + (h * Int32(q_nope_bf16_stride) + d) * Int32(2), val
            )
            i += Int32(num_threads)

        # Q-rope -> bf16 smem scratch (all groups), with a bank-layout row pad.
        if cutlass.const_expr(d_rope > 0):
            i = tid
            while i < Int32(n_hg * hpb * d_rope):
                g = i // Int32(hpb * d_rope)
                rem = i - g * Int32(hpb * d_rope)
                h = rem // Int32(d_rope)
                d = rem - h * Int32(d_rope)
                dst = q_rope_g0_addr
                if cutlass.const_expr(n_hg == 2):
                    if g != Int32(0):
                        dst = q_rope_g1_addr
                if cutlass.const_expr(valid_hpb == hpb):
                    val = Float32(
                        q_token[head_base + g * Int32(hpb) + h, Int32(d_nope) + d]
                    )
                else:
                    val = Float32(0.0)
                    if h < valid_hpb:
                        val = Float32(
                            q_token[head_base + g * Int32(hpb) + h, Int32(d_nope) + d]
                        )
                st_shared_bf16_from_f32(
                    dst + (h * Int32(q_rope_stride) + d) * Int32(2), val
                )
                i += Int32(num_threads)
    cute.arch.barrier(**bar_kw)


@cute.jit
def reload_q_rope_bf16_to_smem_mg(
    q_token: cute.Tensor,
    q_rope_g0_addr: Int32,
    q_rope_g1_addr: Int32,
    head_base: Int32,
    tid: Int32,
    *,
    d_nope: cutlass.Constexpr,
    d_rope: cutlass.Constexpr,
    q_rope_stride: cutlass.Constexpr,
    hpb: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """Restore BF16 Q-RoPE into its W_FP8-aliased scratch between tiles."""
    i = tid
    while i < Int32(n_hg * hpb * d_rope):
        g = i // Int32(hpb * d_rope)
        rem = i - g * Int32(hpb * d_rope)
        h = rem // Int32(d_rope)
        d = rem - h * Int32(d_rope)
        dst = q_rope_g0_addr
        if cutlass.const_expr(n_hg == 2):
            if g != Int32(0):
                dst = q_rope_g1_addr
        if cutlass.const_expr(valid_hpb == hpb):
            val = Float32(q_token[head_base + g * Int32(hpb) + h, Int32(d_nope) + d])
        else:
            val = Float32(0.0)
            if h < valid_hpb:
                val = Float32(
                    q_token[head_base + g * Int32(hpb) + h, Int32(d_nope) + d]
                )
        st_shared_bf16_from_f32(dst + (h * Int32(q_rope_stride) + d) * Int32(2), val)
        i += Int32(num_threads)
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=num_threads)


@cute.jit
def preload_q_rope_regs_mg(
    q_rope_base_addr: Int32,
    lane: Int32,
    *,
    d_rope: cutlass.Constexpr,  # 64
    q_rope_stride: cutlass.Constexpr,
):
    """Preload one head group's Q-rope (bf16) A operands into registers, ONCE
    before the main loop (FlashInfer ``preload_q_rope_regs``).

    Keep these as sixteen independent SSA values.  Both a Python list and a
    CuTe register tensor that cross the dynamic tile loop become addressable
    local arrays in the current DSL lowering, producing sixteen STL.64 stores
    in the prologue and sixteen LDL.64 reloads per tile.  DSV4/GLM both have a
    fixed 64-d RoPE, so spelling out the four ldmatrix operations is exact and
    lets ptxas allocate the fragments as ordinary registers.
    """
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)
    a_byte = a_row * Int32(q_rope_stride * 2) + a_col * Int32(2)
    a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(_smem_byte(q_rope_base_addr, a_byte))
    a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(
        _smem_byte(q_rope_base_addr, a_byte + Int32(32))
    )
    a20, a21, a22, a23 = ldmatrix_m8n8x4_b16(
        _smem_byte(q_rope_base_addr, a_byte + Int32(64))
    )
    a30, a31, a32, a33 = ldmatrix_m8n8x4_b16(
        _smem_byte(q_rope_base_addr, a_byte + Int32(96))
    )
    return (
        a00,
        a01,
        a02,
        a03,
        a10,
        a11,
        a12,
        a13,
        a20,
        a21,
        a22,
        a23,
        a30,
        a31,
        a32,
        a33,
    )


@cute.jit
def s1_qk_nope_bf16_mg2(
    qk0,
    qk1,
    q_nope_bf16_g0_addr: Int32,
    q_nope_bf16_g1_addr: Int32,
    kv_fp8_base_addr: Int32,
    kv_sc_base_addr: Int32,
    warp_first_cand: Int32,
    lane: Int32,
    *,
    num_scales: cutlass.Constexpr,  # 7
    quant_tile: cutlass.Constexpr,  # 64
    q_nope_bf16_stride: cutlass.Constexpr,  # D_NOPE + 8
    kv_smem_stride: cutlass.Constexpr,  # 448 (BF16 layout)
    scale_bytes_per_token: cutlass.Constexpr,  # 8
    n_hg: cutlass.Constexpr = 2,
):
    """S1 (BF16): fused QK-NoPE bf16 m16n8k16 MMA with per-thread inline
    FP8->BF16 K dequant.

    Byte-for-byte mirror of FlashInfer prefill_kernel.cuh:883-932. The K B
    operand (b0/b1) and the per-(token,blk) UE8M0 scale depend only on the
    candidate token, NOT on the head group, so the dequant runs ONCE per K-step
    and feeds both groups' bf16 MMAs. NUM_SCALES blk x QUANT_TILE/16 ks = 7*4=28
    bf16 m16n8k16 MMAs per group. NO block-scaled FP8 MMA. When ``n_hg==1`` the
    group-1 ldmatrix+MMA const_expr-elides (single-group MG, heads==16).
    """
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    # ldmatrix A (Q bf16 16x16): row/col -- ldmatrix_load_A_bf16.
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)
    # The K row this lane group reads for the dequant B operand.
    kv_gid_row = warp_first_cand + gid
    kv_lane_base = (
        kv_fp8_base_addr + kv_gid_row * Int32(kv_smem_stride) + tid * Int32(2)
    )
    kv_sc_row_base = kv_sc_base_addr + kv_gid_row * Int32(scale_bytes_per_token)

    for blk in cutlass.range_constexpr(num_scales):
        # DSV4 UE8M0_BYTE: per-(token,blk) fp32 scale from the K footer scale buf.
        scale_f = _ue8m0_zext_byte_to_fp32(ld_shared_u8_offset(kv_sc_row_base, blk))
        for ks in cutlass.range_constexpr(quant_tile // 16):
            ko = Int32(blk) * Int32(quant_tile) + Int32(ks) * Int32(16)
            # K dequant B operand: two e4m3 byte-pairs (u16) -> bf16x2 b0/b1.
            # _ld_u16_zext handles the 2-byte (non-4-aligned) offsets safely.
            p0 = ld_shared_u16_offset(kv_lane_base, blk * quant_tile + ks * 16)
            p1 = ld_shared_u16_offset(kv_lane_base, blk * quant_tile + ks * 16 + 8)
            b0, b1 = dequant_kv_e4m3_pair_to_bf16x2(p0, p1, scale_f)
            # Group 0 A operand + MMA.
            a_byte = a_row * Int32(q_nope_bf16_stride * 2) + (ko + a_col) * Int32(2)
            a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(
                _smem_byte(q_nope_bf16_g0_addr, a_byte)
            )
            qk0[0], qk0[1], qk0[2], qk0[3] = mma_m16n8k16_f32_bf16(
                qk0[0], qk0[1], qk0[2], qk0[3], a00, a01, a02, a03, b0, b1
            )
            # Group 1 A operand + MMA (same b0/b1). Elided when n_hg==1.
            if cutlass.const_expr(n_hg == 2):
                a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(
                    _smem_byte(q_nope_bf16_g1_addr, a_byte)
                )
                qk1[0], qk1[1], qk1[2], qk1[3] = mma_m16n8k16_f32_bf16(
                    qk1[0], qk1[1], qk1[2], qk1[3], a10, a11, a12, a13, b0, b1
                )
    return qk0, qk1


@cute.jit
def _nvfp4_pair_bfloat2_mg(
    kv_fp4_base_addr: Int32,
    entry: Int32,
    dim_even: Int32,
    latent_scale: Float32,
    *,
    kv_smem_stride: cutlass.Constexpr,
    latent_scale_per_token: cutlass.Constexpr = False,
    kv_sc_base_addr: Int32 = Int32(0),
) -> Uint32:
    """Dequant E2M1 * inline E4M3 * outer scale to bf16x2.

    The outer scale is the per-layer launch scalar, or --
    ``latent_scale_per_token`` -- the record's own fp32 second-level scale
    ([292, 296)), staged per candidate into kv_sc by the MG IO gather.
    """
    if cutlass.const_expr(kv_smem_stride == 544):
        return _nvfp4_pair_bfloat2(
            kv_fp4_base_addr,
            entry,
            dim_even,
            Float32(1.0),
            kv_smem_stride=kv_smem_stride,
        )
    data_byte = _ld_u8_zext(
        kv_fp4_base_addr,
        entry * Int32(kv_smem_stride) + (dim_even // Int32(2)),
    )
    vals_h2 = fp4_decode_2(data_byte)
    v0, v1 = f16x2_to_f32x2(vals_h2)
    scale_group = dim_even // Int32(_NVFP4_SCALE_GROUP)
    scale_byte = _ld_u8_zext(
        kv_fp4_base_addr,
        entry * Int32(kv_smem_stride) + Int32(_NVFP4_SCALE_OFFSET) + scale_group,
    )
    scale_f = cvt_e4m3_to_f32_via_f16(scale_byte)
    outer = latent_scale
    if cutlass.const_expr(latent_scale_per_token):
        outer = ld_shared_f32(kv_sc_base_addr + entry * Int32(4))
    return pack_f32x2_to_bfloat2(
        (v0 * scale_f) * outer,
        (v1 * scale_f) * outer,
    )


@cute.jit
def s1_qk_nope_nvfp4_bf16_mg2(
    qk0,
    qk1,
    q_nope_bf16_g0_addr: Int32,
    q_nope_bf16_g1_addr: Int32,
    kv_fp4_base_addr: Int32,
    warp_first_cand: Int32,
    lane: Int32,
    latent_scale: Float32,
    *,
    num_scales: cutlass.Constexpr,
    quant_tile: cutlass.Constexpr,
    q_nope_bf16_stride: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    latent_scale_per_token: cutlass.Constexpr = False,
    kv_sc_base_addr: Int32 = Int32(0),
):
    """S1 (NVFP4): MG BF16 QK-NoPE with native E2M1/E4M3 in-register dequant.

    Same MMA packing as ``s1_qk_nope_bf16_mg2`` but the K/B operand comes from
    the packed 288-byte NVFP4 row (256B E2M1 + 32B E4M3 group-16 scales); the
    same math path as the validated NVFP4 decode ``s1_qk_nope_nvfp4_bf16``.

    ``latent_scale_per_token``: this lane's candidate row is fixed, so its
    record scale is hoisted once from kv_sc."""
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)
    kv_gid_row = warp_first_cand + gid
    if cutlass.const_expr(latent_scale_per_token):
        latent_scale = ld_shared_f32(kv_sc_base_addr + kv_gid_row * Int32(4))

    for blk in cutlass.range_constexpr(num_scales):
        for ks in cutlass.range_constexpr(quant_tile // 16):
            ko = Int32(blk) * Int32(quant_tile) + Int32(ks) * Int32(16)
            b0 = _nvfp4_pair_bfloat2_mg(
                kv_fp4_base_addr,
                kv_gid_row,
                ko + tid * Int32(2),
                latent_scale,
                kv_smem_stride=kv_smem_stride,
            )
            b1 = _nvfp4_pair_bfloat2_mg(
                kv_fp4_base_addr,
                kv_gid_row,
                ko + tid * Int32(2) + Int32(8),
                latent_scale,
                kv_smem_stride=kv_smem_stride,
            )
            a_byte = a_row * Int32(q_nope_bf16_stride * 2) + (ko + a_col) * Int32(2)
            a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(
                _smem_byte(q_nope_bf16_g0_addr, a_byte)
            )
            qk0[0], qk0[1], qk0[2], qk0[3] = mma_m16n8k16_f32_bf16(
                qk0[0], qk0[1], qk0[2], qk0[3], a00, a01, a02, a03, b0, b1
            )
            if cutlass.const_expr(n_hg == 2):
                a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(
                    _smem_byte(q_nope_bf16_g1_addr, a_byte)
                )
                qk1[0], qk1[1], qk1[2], qk1[3] = mma_m16n8k16_f32_bf16(
                    qk1[0], qk1[1], qk1[2], qk1[3], a10, a11, a12, a13, b0, b1
                )
    return qk0, qk1


@cute.jit
def s5_fill_sm_p_full_mg2_nvfp4(
    w_pre0,
    w_pre1,
    weight_smem_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    bi: cutlass.Constexpr,
    hpb: cutlass.Constexpr,
    sm_p_stride: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
):
    """Stage MG per-warp BF16 probabilities for the NVFP4 BF16 P.V.

    Reuses the dead W_FP8 region. The preceding S4 math barrier (and the
    previous tile's end-of-tile barrier / S0 prologue barrier) already order
    all prior readers of ``weight_smem_addr`` before these stores, so no
    leading barrier is needed. Packs each contiguous (c0, c1) pair into one
    32-bit BF16x2 shared store, followed by one barrier before S6 ldmatrix."""
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    warp_first_cand = warp_id * Int32(8)
    c0 = warp_first_cand + tid * Int32(2)
    group_stride = Int32(sm_p_stride * hpb * 2)
    sm_p_g0_addr = weight_smem_addr
    sm_p_g1_addr = weight_smem_addr + group_stride

    st_shared_bf16x2_from_f32(
        sm_p_g0_addr + (gid * Int32(sm_p_stride) + c0) * Int32(2),
        w_pre0[0],
        w_pre0[1],
    )
    st_shared_bf16x2_from_f32(
        sm_p_g0_addr + ((gid + Int32(8)) * Int32(sm_p_stride) + c0) * Int32(2),
        w_pre0[2],
        w_pre0[3],
    )
    if cutlass.const_expr(n_hg == 2):
        st_shared_bf16x2_from_f32(
            sm_p_g1_addr + (gid * Int32(sm_p_stride) + c0) * Int32(2),
            w_pre1[0],
            w_pre1[1],
        )
        st_shared_bf16x2_from_f32(
            sm_p_g1_addr + ((gid + Int32(8)) * Int32(sm_p_stride) + c0) * Int32(2),
            w_pre1[2],
            w_pre1[3],
        )
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=num_threads)


@dsl_user_op
def _unpack_dsv41_scales_4x_sm120(sc_word: Uint32, *, swa: bool, loc=None, ip=None):
    """Unpack 4 packed DSV4.1 scale bytes into 4 broadcast bf16x2 factors on SM120a."""
    scale_type = "ue8m0x2" if swa else "e4m3x2"
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>"),
        [Uint32(sc_word).ir_value(loc=loc, ip=ip)],
        f"""
        {{
            .reg .b16 sf_lo, sf_hi;
            .reg .b32 p01, p23;
            mov.b32 {{sf_lo, sf_hi}}, $4;
            cvt.rn.bf16x2.{scale_type} p01, sf_lo;
            cvt.rn.bf16x2.{scale_type} p23, sf_hi;
            prmt.b32 $0, p01, p01, 0x1010;
            prmt.b32 $1, p01, p01, 0x3232;
            prmt.b32 $2, p23, p23, 0x1010;
            prmt.b32 $3, p23, p23, 0x3232;
        }}
        """,
        "=r,=r,=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _mixed_pairs_to_bf16x2_prescaled_sm120(
    packed0: Uint32,
    packed1: Uint32,
    factors: Uint32,
    *,
    swa: bool,
    loc=None,
    ip=None,
):
    """Decode two packed DSV4.1 pairs and scale by a pre-unpacked bf16x2 factor."""
    value_type = "e4m3x2" if swa else "e2m1x2"
    source_bits = 16 if swa else 8
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            Uint32(packed0).ir_value(loc=loc, ip=ip),
            Uint32(packed1).ir_value(loc=loc, ip=ip),
            Uint32(factors).ir_value(loc=loc, ip=ip),
        ],
        f"""
        {{
            .reg .b{source_bits} q0, q1;
            .reg .b32 v0, v1;
            cvt.u{source_bits}.u32 q0, $2;
            cvt.u{source_bits}.u32 q1, $3;
            cvt.rn.bf16x2.{value_type} v0, q0;
            cvt.rn.bf16x2.{value_type} v1, q1;
            mul.bf16x2 $0, v0, $4;
            mul.bf16x2 $1, v1, $4;
        }}
        """,
        "=r,=r,r,r,r",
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
def _pv_pair08_to_bf16x2_sm120(
    p0: Uint32,
    sc0_word: Uint32,
    p8: Uint32,
    sc8_word: Uint32,
    sc_prmt_sel: Int32,
    *,
    swa: bool,
    loc=None,
    ip=None,
):
    """Decode row-0 and row-8 DSV4.1 V pairs using one fused pair scale conversion.

    ``sc_prmt_sel`` selects the warp's scale byte from hoisted ``LDS.128`` scale
    words ``sc0_word`` and ``sc8_word`` directly into the ``cvt.rn.bf16x2`` pair.
    """
    value_type = "e4m3x2" if swa else "e2m1x2"
    source_bits = 16 if swa else 8
    scale_type = "ue8m0x2" if swa else "e4m3x2"
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            Uint32(p0).ir_value(loc=loc, ip=ip),
            Uint32(sc0_word).ir_value(loc=loc, ip=ip),
            Uint32(p8).ir_value(loc=loc, ip=ip),
            Uint32(sc8_word).ir_value(loc=loc, ip=ip),
            Int32(sc_prmt_sel).ir_value(loc=loc, ip=ip),
        ],
        f"""
        {{
            .reg .b{source_bits} q0, q8;
            .reg .b16 sf;
            .reg .b32 v0, v8, sf_pair, f08, f0, f8;
            cvt.u{source_bits}.u32 q0, $2;
            cvt.u{source_bits}.u32 q8, $4;
            cvt.rn.bf16x2.{value_type} v0, q0;
            cvt.rn.bf16x2.{value_type} v8, q8;
            prmt.b32 sf_pair, $3, $5, $6;
            cvt.u16.u32 sf, sf_pair;
            cvt.rn.bf16x2.{scale_type} f08, sf;
            prmt.b32 f0, f08, f08, 0x1010;
            prmt.b32 f8, f08, f08, 0x3232;
            mul.bf16x2 $0, v0, f0;
            mul.bf16x2 $1, v8, f8;
        }}
        """,
        "=r,=r,r,r,r,r,r",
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


@cute.jit
def s1_qk_dsv41_source_mg2(
    qk0,
    qk1,
    q_nope_bf16_g0_addr: Int32,
    q_nope_bf16_g1_addr: Int32,
    kv_base_addr: Int32,
    warp_first_cand: Int32,
    lane: Int32,
    *,
    num_scales: cutlass.Constexpr,
    quant_tile: cutlass.Constexpr,
    q_nope_bf16_stride: cutlass.Constexpr,
    swa: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
):
    """Compile-time source-specialized BF16 QK-NoPE for DSV4.1.

    Uses batch 4-scale SM120 conversions, 1-step SMEM K-load prefetching, and a
    single warp ballot that downstream register-only S3 masking consumes without
    re-reading global indices.
    """
    kv_row_stride = cutlass.const_expr(544 if swa else 304)
    tag_off = cutlass.const_expr(528 if swa else 288)
    expected_tag = Uint32(1 if swa else 0)

    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)
    kv_gid_row = warp_first_cand + gid
    row_addr = kv_base_addr + kv_gid_row * Int32(kv_row_stride)

    valid = ld_shared_u32(row_addr + Int32(tag_off)) == expected_tag
    valid_ballot = cute.arch.vote_ballot_sync(Boolean(valid))
    all_valid = valid_ballot == Uint32(0xFFFFFFFF)
    none_valid = valid_ballot == Uint32(0)

    q00, q01, q02, q03 = qk0[0], qk0[1], qk0[2], qk0[3]
    q10, q11, q12, q13 = qk1[0], qk1[1], qk1[2], qk1[3]

    if all_valid:
        if cutlass.const_expr(swa):
            sw0, sw1, sw2, sw3 = ld_shared_v4_u32(row_addr + Int32(512))
            sc_words = (sw0, sw1, sw2, sw3)
            tid_pair = (tid & Int32(2)) != Int32(0)
            tid_hi_shift = ((tid & Int32(1)) * Int32(16)).to(Uint32)
            w0, w1, w2, w3 = ld_shared_v4_u32(row_addr)
            for sw_idx in cutlass.range_constexpr(4):
                f0, f1, f2, f3 = _unpack_dsv41_scales_4x_sm120(
                    sc_words[sw_idx], swa=True
                )
                factors_list = (f0, f0, f1, f1, f2, f2, f3, f3)
                for step in cutlass.range_constexpr(8):
                    gstep = sw_idx * 8 + step
                    ko_imm = gstep * 16
                    if cutlass.const_expr(gstep + 1 < 32):
                        w0_n, w1_n, w2_n, w3_n = ld_shared_v4_u32(
                            row_addr + Int32((gstep + 1) * 16)
                        )
                    wp0 = w0
                    wp1 = w2
                    if tid_pair:
                        wp0 = w1
                        wp1 = w3
                    p0 = wp0 >> tid_hi_shift
                    p1 = wp1 >> tid_hi_shift
                    b0, b1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                        p0, p1, factors_list[step], swa=True
                    )
                    a_byte = a_row * Int32(q_nope_bf16_stride * 2) + (
                        Int32(ko_imm) + a_col
                    ) * Int32(2)
                    a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(
                        q_nope_bf16_g0_addr + a_byte
                    )
                    q00, q01, q02, q03 = mma_m16n8k16_f32_bf16(
                        q00, q01, q02, q03, a00, a01, a02, a03, b0, b1
                    )
                    if cutlass.const_expr(n_hg == 2):
                        a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(
                            q_nope_bf16_g1_addr + a_byte
                        )
                        q10, q11, q12, q13 = mma_m16n8k16_f32_bf16(
                            q10, q11, q12, q13, a10, a11, a12, a13, b0, b1
                        )
                    if cutlass.const_expr(gstep + 1 < 32):
                        w0, w1, w2, w3 = w0_n, w1_n, w2_n, w3_n
        else:
            sw0, sw1, sw2, sw3 = ld_shared_v4_u32(row_addr + Int32(256))
            sw4, sw5, sw6, sw7 = ld_shared_v4_u32(row_addr + Int32(272))
            sc_words = (sw0, sw1, sw2, sw3, sw4, sw5, sw6, sw7)
            tid_shift = (tid * Int32(8)).to(Uint32)
            # Each bank-conflict-free LDS.128 loads 16 B (2 k-steps) broadcast
            # across the 4-lane quad, cutting QK NVFP4 LDS count 4x (64 -> 16).
            w0, w1, w2, w3 = ld_shared_v4_u32(row_addr)
            for blk in cutlass.range_constexpr(num_scales):
                f0, f1, f2, f3 = _unpack_dsv41_scales_4x_sm120(sc_words[blk], swa=False)
                factors_pair = ((f0, f1), (f2, f3))
                for half in cutlass.range_constexpr(2):
                    h_idx = blk * 2 + half
                    if cutlass.const_expr(h_idx + 1 < 16):
                        w0_n, w1_n, w2_n, w3_n = ld_shared_v4_u32(
                            row_addr + Int32((h_idx + 1) * 16)
                        )
                    fe, fo = factors_pair[half]
                    ko0 = h_idx * 32
                    b0, b1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                        w0 >> tid_shift, w1 >> tid_shift, fe, swa=False
                    )
                    a_byte0 = a_row * Int32(q_nope_bf16_stride * 2) + (
                        Int32(ko0) + a_col
                    ) * Int32(2)
                    a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(
                        q_nope_bf16_g0_addr + a_byte0
                    )
                    q00, q01, q02, q03 = mma_m16n8k16_f32_bf16(
                        q00, q01, q02, q03, a00, a01, a02, a03, b0, b1
                    )
                    if cutlass.const_expr(n_hg == 2):
                        a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(
                            q_nope_bf16_g1_addr + a_byte0
                        )
                        q10, q11, q12, q13 = mma_m16n8k16_f32_bf16(
                            q10, q11, q12, q13, a10, a11, a12, a13, b0, b1
                        )

                    ko1 = ko0 + 16
                    b0, b1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                        w2 >> tid_shift, w3 >> tid_shift, fo, swa=False
                    )
                    a_byte1 = a_row * Int32(q_nope_bf16_stride * 2) + (
                        Int32(ko1) + a_col
                    ) * Int32(2)
                    a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(
                        q_nope_bf16_g0_addr + a_byte1
                    )
                    q00, q01, q02, q03 = mma_m16n8k16_f32_bf16(
                        q00, q01, q02, q03, a00, a01, a02, a03, b0, b1
                    )
                    if cutlass.const_expr(n_hg == 2):
                        a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(
                            q_nope_bf16_g1_addr + a_byte1
                        )
                        q10, q11, q12, q13 = mma_m16n8k16_f32_bf16(
                            q10, q11, q12, q13, a10, a11, a12, a13, b0, b1
                        )

                    if cutlass.const_expr(h_idx + 1 < 16):
                        w0, w1, w2, w3 = w0_n, w1_n, w2_n, w3_n
    elif not none_valid:
        if cutlass.const_expr(swa):
            sw0, sw1, sw2, sw3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            if valid:
                sw0, sw1, sw2, sw3 = ld_shared_v4_u32(row_addr + Int32(512))
            sc_words = (sw0, sw1, sw2, sw3)
            lane_data_base = row_addr + tid * Int32(2)
            for sw_idx in cutlass.range_constexpr(4):
                f0, f1, f2, f3 = _unpack_dsv41_scales_4x_sm120(
                    sc_words[sw_idx], swa=True
                )
                factors_list = (f0, f0, f1, f1, f2, f2, f3, f3)
                for step in cutlass.range_constexpr(8):
                    ko_imm = (sw_idx * 8 + step) * 16
                    b0, b1 = Uint32(0), Uint32(0)
                    if valid:
                        p0 = ld_shared_u16_offset(lane_data_base, ko_imm)
                        p1 = ld_shared_u16_offset(lane_data_base, ko_imm + 8)
                        b0, b1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                            p0, p1, factors_list[step], swa=True
                        )
                    a_byte = a_row * Int32(q_nope_bf16_stride * 2) + (
                        Int32(ko_imm) + a_col
                    ) * Int32(2)
                    a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(
                        q_nope_bf16_g0_addr + a_byte
                    )
                    q00, q01, q02, q03 = mma_m16n8k16_f32_bf16(
                        q00, q01, q02, q03, a00, a01, a02, a03, b0, b1
                    )
                    if cutlass.const_expr(n_hg == 2):
                        a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(
                            q_nope_bf16_g1_addr + a_byte
                        )
                        q10, q11, q12, q13 = mma_m16n8k16_f32_bf16(
                            q10, q11, q12, q13, a10, a11, a12, a13, b0, b1
                        )
        else:
            sw0, sw1, sw2, sw3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            sw4, sw5, sw6, sw7 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            if valid:
                sw0, sw1, sw2, sw3 = ld_shared_v4_u32(row_addr + Int32(256))
                sw4, sw5, sw6, sw7 = ld_shared_v4_u32(row_addr + Int32(272))
            sc_words = (sw0, sw1, sw2, sw3, sw4, sw5, sw6, sw7)
            lane_data_base = row_addr + tid
            for blk in cutlass.range_constexpr(num_scales):
                f0, f1, f2, f3 = _unpack_dsv41_scales_4x_sm120(sc_words[blk], swa=False)
                factors_list = (f0, f1, f2, f3)
                for ks in cutlass.range_constexpr(quant_tile // 16):
                    ko_imm = blk * quant_tile + ks * 16
                    byte_imm = blk * 32 + ks * 8
                    b0, b1 = Uint32(0), Uint32(0)
                    if valid:
                        p0 = ld_shared_u8_offset(lane_data_base, byte_imm)
                        p1 = ld_shared_u8_offset(lane_data_base, byte_imm + 4)
                        b0, b1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                            p0, p1, factors_list[ks], swa=False
                        )
                    a_byte = a_row * Int32(q_nope_bf16_stride * 2) + (
                        Int32(ko_imm) + a_col
                    ) * Int32(2)
                    a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(
                        q_nope_bf16_g0_addr + a_byte
                    )
                    q00, q01, q02, q03 = mma_m16n8k16_f32_bf16(
                        q00, q01, q02, q03, a00, a01, a02, a03, b0, b1
                    )
                    if cutlass.const_expr(n_hg == 2):
                        a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(
                            q_nope_bf16_g1_addr + a_byte
                        )
                        q10, q11, q12, q13 = mma_m16n8k16_f32_bf16(
                            q10, q11, q12, q13, a10, a11, a12, a13, b0, b1
                        )

    qk0[0], qk0[1], qk0[2], qk0[3] = q00, q01, q02, q03
    qk1[0], qk1[1], qk1[2], qk1[3] = q10, q11, q12, q13
    return qk0, qk1, valid_ballot


@cute.jit
def s3_mask_and_scale_dsv41_mg2(
    qk0_frag: cute.Tensor,
    qk1_frag: cute.Tensor,
    valid_ballot: Uint32,
    sm_scale_log2: Float32,
    lane: Int32,
    *,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """Register-only DSV4.1 S3 masking and scaling from the QK validity ballot.

    ``valid_ballot`` carries each candidate's validity bit replicated across its
    4-lane quad (bit ``4 * k`` for warp-local candidate ``k`` in ``0..7``),
    matching the IO-written ``source_tag`` without issuing global index loads.
    """
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    q00 = qk0_frag[0]
    q01 = qk0_frag[1]
    q02 = qk0_frag[2]
    q03 = qk0_frag[3]
    q10 = qk1_frag[0]
    q11 = qk1_frag[1]
    q12 = qk1_frag[2]
    q13 = qk1_frag[3]

    if valid_ballot != Uint32(0xFFFFFFFF):
        tid = lane & Int32(3)
        c0_bit = (valid_ballot >> (tid * Int32(8)).to(Uint32)) & Uint32(1)
        c1_bit = (valid_ballot >> (tid * Int32(8) + Int32(4)).to(Uint32)) & Uint32(1)
        if c0_bit == Uint32(0):
            q00 = Float32(-1.0e30)
            if cutlass.const_expr(hi0):
                q02 = Float32(-1.0e30)
            if cutlass.const_expr(two):
                q10 = Float32(-1.0e30)
                q12 = Float32(-1.0e30)
        if c1_bit == Uint32(0):
            q01 = Float32(-1.0e30)
            if cutlass.const_expr(hi0):
                q03 = Float32(-1.0e30)
            if cutlass.const_expr(two):
                q11 = Float32(-1.0e30)
                q13 = Float32(-1.0e30)

    qk0_frag[0] = q00 * sm_scale_log2
    qk0_frag[1] = q01 * sm_scale_log2
    if cutlass.const_expr(hi0):
        qk0_frag[2] = q02 * sm_scale_log2
        qk0_frag[3] = q03 * sm_scale_log2
    else:
        qk0_frag[2] = q02
        qk0_frag[3] = q03
    if cutlass.const_expr(two):
        qk1_frag[0] = q10 * sm_scale_log2
        qk1_frag[1] = q11 * sm_scale_log2
        qk1_frag[2] = q12 * sm_scale_log2
        qk1_frag[3] = q13 * sm_scale_log2


@cute.jit
def s4_max_store_dsv41_mg2(
    qk0_frag: cute.Tensor,
    qk1_frag: cute.Tensor,
    reduce_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    hpb: cutlass.Constexpr,
    reduce_group_bytes: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """Per-warp score max reduction and SMEM publication for DSV4.1 BF16."""
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)

    lm00 = fmax_f32(qk0_frag[0], qk0_frag[1])
    if cutlass.const_expr(hi0):
        lm01 = fmax_f32(qk0_frag[2], qk0_frag[3])
    if cutlass.const_expr(two):
        lm10 = fmax_f32(qk1_frag[0], qk1_frag[1])
        lm11 = fmax_f32(qk1_frag[2], qk1_frag[3])
    lm00 = fmax_f32(lm00, cute.arch.shuffle_sync_bfly(lm00, offset=2))
    if cutlass.const_expr(hi0):
        lm01 = fmax_f32(lm01, cute.arch.shuffle_sync_bfly(lm01, offset=2))
    if cutlass.const_expr(two):
        lm10 = fmax_f32(lm10, cute.arch.shuffle_sync_bfly(lm10, offset=2))
        lm11 = fmax_f32(lm11, cute.arch.shuffle_sync_bfly(lm11, offset=2))
    lm00 = fmax_f32(lm00, cute.arch.shuffle_sync_bfly(lm00, offset=1))
    if cutlass.const_expr(hi0):
        lm01 = fmax_f32(lm01, cute.arch.shuffle_sync_bfly(lm01, offset=1))
    if cutlass.const_expr(two):
        lm10 = fmax_f32(lm10, cute.arch.shuffle_sync_bfly(lm10, offset=1))
        lm11 = fmax_f32(lm11, cute.arch.shuffle_sync_bfly(lm11, offset=1))

    reduce_warp_head_addr = reduce_addr + (warp_id * Int32(hpb) + gid) * Int32(4)
    if tid == Int32(0):
        st_shared_f32_offset(reduce_warp_head_addr, 0, lm00)
        if cutlass.const_expr(hi0):
            st_shared_f32_offset(reduce_warp_head_addr, 8 * 4, lm01)
        if cutlass.const_expr(two):
            st_shared_f32_offset(reduce_warp_head_addr, reduce_group_bytes, lm10)
            st_shared_f32_offset(
                reduce_warp_head_addr, reduce_group_bytes + 8 * 4, lm11
            )
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=num_threads)


@cute.jit
def s4_exp_rescale_pack_dsv41_mg2(
    qk0_frag: cute.Tensor,
    qk1_frag: cute.Tensor,
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    gsum0_frag: cute.Tensor,
    gsum1_frag: cute.Tensor,
    gmax0_frag: cute.Tensor,
    gmax1_frag: cute.Tensor,
    reduce_addr: Int32,
    w_fp8_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    hpb: cutlass.Constexpr,
    n_acc_tiles: cutlass.Constexpr,
    sm_p_stride: cutlass.Constexpr,
    reduce_group_bytes: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """Fused DSV4.1 online softmax update, accumulator rescale, and BF16 P pack.

    Computes ``exp2(qk - ngm)`` before accumulator rescaling so SFU latency
    overlaps with FP32 FMA rescaling, defers the 4-lane quad row-sum reduction
    to ``s4_finalize_row_sum_mg2``, and retires ``qk0_frag``/``qk1_frag`` before
    the single barrier that publishes ``sm_p`` and frees ``reduce``.
    """
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)

    half_warp_reduce_bytes = (_MATH_WARPS // 2) * hpb * 4
    reduce_lane_head_addr = reduce_addr + gid * Int32(4)
    w_addr = reduce_lane_head_addr + tid * Int32(hpb * 4)
    bmax00 = fmax_f32(
        ld_shared_f32_offset(w_addr, 0),
        ld_shared_f32_offset(w_addr, half_warp_reduce_bytes),
    )
    if cutlass.const_expr(hi0):
        bmax01 = fmax_f32(
            ld_shared_f32_offset(w_addr, 8 * 4),
            ld_shared_f32_offset(w_addr, half_warp_reduce_bytes + 8 * 4),
        )
    if cutlass.const_expr(two):
        bmax10 = fmax_f32(
            ld_shared_f32_offset(w_addr, reduce_group_bytes),
            ld_shared_f32_offset(w_addr, reduce_group_bytes + half_warp_reduce_bytes),
        )
        bmax11 = fmax_f32(
            ld_shared_f32_offset(w_addr, reduce_group_bytes + 8 * 4),
            ld_shared_f32_offset(
                w_addr, reduce_group_bytes + half_warp_reduce_bytes + 8 * 4
            ),
        )
    bmax00 = fmax_f32(bmax00, cute.arch.shuffle_sync_bfly(bmax00, offset=2))
    if cutlass.const_expr(hi0):
        bmax01 = fmax_f32(bmax01, cute.arch.shuffle_sync_bfly(bmax01, offset=2))
    if cutlass.const_expr(two):
        bmax10 = fmax_f32(bmax10, cute.arch.shuffle_sync_bfly(bmax10, offset=2))
        bmax11 = fmax_f32(bmax11, cute.arch.shuffle_sync_bfly(bmax11, offset=2))
    bmax00 = fmax_f32(bmax00, cute.arch.shuffle_sync_bfly(bmax00, offset=1))
    if cutlass.const_expr(hi0):
        bmax01 = fmax_f32(bmax01, cute.arch.shuffle_sync_bfly(bmax01, offset=1))
    if cutlass.const_expr(two):
        bmax10 = fmax_f32(bmax10, cute.arch.shuffle_sync_bfly(bmax10, offset=1))
        bmax11 = fmax_f32(bmax11, cute.arch.shuffle_sync_bfly(bmax11, offset=1))

    old_m00 = gmax0_frag[0]
    ngm00 = fmax_f32(old_m00, bmax00)
    alpha00 = _exp2_approx_ftz_f32(old_m00 - ngm00)
    gmax0_frag[0] = ngm00
    if cutlass.const_expr(hi0):
        old_m01 = gmax0_frag[1]
        ngm01 = fmax_f32(old_m01, bmax01)
        alpha01 = _exp2_approx_ftz_f32(old_m01 - ngm01)
        gmax0_frag[1] = ngm01
    if cutlass.const_expr(two):
        old_m10 = gmax1_frag[0]
        ngm10 = fmax_f32(old_m10, bmax10)
        alpha10 = _exp2_approx_ftz_f32(old_m10 - ngm10)
        gmax1_frag[0] = ngm10
        old_m11 = gmax1_frag[1]
        ngm11 = fmax_f32(old_m11, bmax11)
        alpha11 = _exp2_approx_ftz_f32(old_m11 - ngm11)
        gmax1_frag[1] = ngm11

    # Issue probability exp2 on the SFU before rescaling accumulators on FMA.
    p00 = _exp2_approx_ftz_f32(qk0_frag[0] - ngm00)
    p01 = _exp2_approx_ftz_f32(qk0_frag[1] - ngm00)
    if cutlass.const_expr(hi0):
        p02 = _exp2_approx_ftz_f32(qk0_frag[2] - ngm01)
        p03 = _exp2_approx_ftz_f32(qk0_frag[3] - ngm01)
    else:
        p02 = Float32(0.0)
        p03 = Float32(0.0)
    if cutlass.const_expr(two):
        p10 = _exp2_approx_ftz_f32(qk1_frag[0] - ngm10)
        p11 = _exp2_approx_ftz_f32(qk1_frag[1] - ngm10)
        p12 = _exp2_approx_ftz_f32(qk1_frag[2] - ngm11)
        p13 = _exp2_approx_ftz_f32(qk1_frag[3] - ngm11)

    if cutlass.const_expr(hi0):
        if fmin_f32(alpha00, alpha01) < Float32(1.0):
            for vc in cutlass.range_constexpr(n_acc_tiles):
                acc0_frag[vc * 4 + 0] = acc0_frag[vc * 4 + 0] * alpha00
                acc0_frag[vc * 4 + 1] = acc0_frag[vc * 4 + 1] * alpha00
                acc0_frag[vc * 4 + 2] = acc0_frag[vc * 4 + 2] * alpha01
                acc0_frag[vc * 4 + 3] = acc0_frag[vc * 4 + 3] * alpha01
            gsum0_frag[0] = gsum0_frag[0] * alpha00
            gsum0_frag[1] = gsum0_frag[1] * alpha01
    else:
        if alpha00 < Float32(1.0):
            for vc in cutlass.range_constexpr(n_acc_tiles):
                acc0_frag[vc * 4 + 0] = acc0_frag[vc * 4 + 0] * alpha00
                acc0_frag[vc * 4 + 1] = acc0_frag[vc * 4 + 1] * alpha00
            gsum0_frag[0] = gsum0_frag[0] * alpha00

    if cutlass.const_expr(two):
        if fmin_f32(alpha10, alpha11) < Float32(1.0):
            for vc in cutlass.range_constexpr(n_acc_tiles):
                acc1_frag[vc * 4 + 0] = acc1_frag[vc * 4 + 0] * alpha10
                acc1_frag[vc * 4 + 1] = acc1_frag[vc * 4 + 1] * alpha10
                acc1_frag[vc * 4 + 2] = acc1_frag[vc * 4 + 2] * alpha11
                acc1_frag[vc * 4 + 3] = acc1_frag[vc * 4 + 3] * alpha11
            gsum1_frag[0] = gsum1_frag[0] * alpha10
            gsum1_frag[1] = gsum1_frag[1] * alpha11

    gsum0_frag[0] = gsum0_frag[0] + (p00 + p01)
    if cutlass.const_expr(hi0):
        gsum0_frag[1] = gsum0_frag[1] + (p02 + p03)
    if cutlass.const_expr(two):
        gsum1_frag[0] = gsum1_frag[0] + (p10 + p11)
        gsum1_frag[1] = gsum1_frag[1] + (p12 + p13)

    c0 = warp_id * Int32(8) + tid * Int32(2)
    group_stride = Int32(sm_p_stride * hpb * 2)
    sm_p_g0_addr = w_fp8_addr
    sm_p_g1_addr = w_fp8_addr + group_stride

    st_shared_bf16x2_from_f32(
        sm_p_g0_addr + (gid * Int32(sm_p_stride) + c0) * Int32(2), p00, p01
    )
    st_shared_bf16x2_from_f32(
        sm_p_g0_addr + ((gid + Int32(8)) * Int32(sm_p_stride) + c0) * Int32(2), p02, p03
    )
    if cutlass.const_expr(two):
        st_shared_bf16x2_from_f32(
            sm_p_g1_addr + (gid * Int32(sm_p_stride) + c0) * Int32(2), p10, p11
        )
        st_shared_bf16x2_from_f32(
            sm_p_g1_addr + ((gid + Int32(8)) * Int32(sm_p_stride) + c0) * Int32(2),
            p12,
            p13,
        )
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=num_threads)


@cute.jit
def s6_xv_dsv41_source_mg2(
    acc0,
    acc1,
    sm_p_g0_addr: Int32,
    sm_p_g1_addr: Int32,
    kv_base_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    n_v_chunks: cutlass.Constexpr,
    v_chunk: cutlass.Constexpr,
    bi: cutlass.Constexpr,
    n_warps: cutlass.Constexpr,
    nt_per_warp_xv: cutlass.Constexpr,
    sm_p_stride: cutlass.Constexpr,
    swa: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    ks_start: cutlass.Constexpr = 0,
    ks_end: cutlass.Constexpr = 4,
):
    """Compile-time source-specialized BF16 P.V for DSV4.1.

    Uses ``ks``-outer / ``vc``-inner ordering so each ``sm_p`` A-fragment is
    loaded once via ``ldmatrix`` and reused across all ``n_v_chunks`` output
    tiles, accumulates directly into ``acc0``/``acc1`` without RAW dependency
    chains, fuses row-0/row-8 scale conversions, and prefetches V loads by one
    chunk. ``ks_start..ks_end`` allows running a half-tile before waiting on
    the next tile's KV buffer.
    """
    kv_row_stride = cutlass.const_expr(544 if swa else 304)
    tag_off = cutlass.const_expr(528 if swa else 288)
    expected_tag = Uint32(1 if swa else 0)
    p_stride = cutlass.const_expr(sm_p_stride if sm_p_stride else bi)

    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    entry_parity = gid & Int32(1)
    pair_selector = Int32(0x5410)
    if entry_parity != Int32(0):
        pair_selector = Int32(0x3276)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)

    base_ent = tid * Int32(2) + entry_parity
    row0_base = kv_base_addr + base_ent * Int32(kv_row_stride)

    valid_mask = Uint32(0)
    full_mask = Uint32(0)
    for ks_off in cutlass.range_constexpr(ks_end - ks_start):
        ks_t = ks_start + ks_off
        full_mask = full_mask | Uint32(3 << (ks_off * 2))
        t0 = ld_shared_u32(row0_base + Int32(ks_t * 16 * kv_row_stride + tag_off))
        t8 = ld_shared_u32(row0_base + Int32((ks_t * 16 + 8) * kv_row_stride + tag_off))
        if t0 == expected_tag:
            valid_mask = valid_mask | Uint32(1 << (ks_off * 2))
        if t8 == expected_tag:
            valid_mask = valid_mask | Uint32(1 << (ks_off * 2 + 1))

    all_valid = cute.arch.vote_all_sync(valid_mask == full_mask)
    none_valid = cute.arch.vote_all_sync(valid_mask == Uint32(0))

    if cutlass.const_expr(swa):
        data_row_base = row0_base + warp_id * Int32(8) + (gid & ~Int32(1))
        scale_row_base = row0_base + (warp_id >> Int32(2))
    else:
        data_row_base = row0_base + warp_id * Int32(4) + (gid >> Int32(1))
        scale_row_base = row0_base + (warp_id >> Int32(1))

    if all_valid:
        if cutlass.const_expr(swa):
            w_sc = warp_id >> Int32(2)
            sc_sel_even = w_sc | ((w_sc + Int32(4)) << Int32(4))
            sc_sel_odd = (w_sc + Int32(2)) | ((w_sc + Int32(6)) << Int32(4))
        else:
            w_sc = warp_id >> Int32(1)
            sc_sel_nv = w_sc | ((w_sc + Int32(4)) << Int32(4))

        for ks_off in cutlass.range_constexpr(ks_end - ks_start):
            ks = ks_start + ks_off
            r0_imm = ks * 16 * kv_row_stride
            r8_imm = (ks * 16 + 8) * kv_row_stride
            a_byte = (a_row * Int32(p_stride) + (Int32(ks * 16) + a_col)) * Int32(2)
            a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(sm_p_g0_addr + a_byte)
            if cutlass.const_expr(n_hg == 2):
                a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(sm_p_g1_addr + a_byte)

            if cutlass.const_expr(swa):
                # Hoist all 16 SWA UE8M0 scale bytes per row via one LDS.128.
                r0_sw0, r0_sw1, r0_sw2, r0_sw3 = ld_shared_v4_u32(
                    row0_base + Int32(r0_imm + 512)
                )
                r8_sw0, r8_sw1, r8_sw2, r8_sw3 = ld_shared_v4_u32(
                    row0_base + Int32(r8_imm + 512)
                )
                r0_sc_words = (r0_sw0, r0_sw1, r0_sw2, r0_sw3)
                r8_sc_words = (r8_sw0, r8_sw1, r8_sw2, r8_sw3)
                p0 = ld_shared_u16_offset(data_row_base, r0_imm)
                p8 = ld_shared_u16_offset(data_row_base, r8_imm)
            else:
                p0 = ld_shared_u8_offset(data_row_base, r0_imm)
                p8 = ld_shared_u8_offset(data_row_base, r8_imm)

            for vc in cutlass.range_constexpr(n_v_chunks):
                if cutlass.const_expr(not swa and (vc == 0 or vc == 4)):
                    sc_off = 256 + vc * 4
                    r0_sw0, r0_sw1, r0_sw2, r0_sw3 = ld_shared_v4_u32(
                        row0_base + Int32(r0_imm + sc_off)
                    )
                    r8_sw0, r8_sw1, r8_sw2, r8_sw3 = ld_shared_v4_u32(
                        row0_base + Int32(r8_imm + sc_off)
                    )
                    r0_sc_quad = (r0_sw0, r0_sw1, r0_sw2, r0_sw3)
                    r8_sc_quad = (r8_sw0, r8_sw1, r8_sw2, r8_sw3)
                for nt in cutlass.range_constexpr(nt_per_warp_xv):
                    at = vc * nt_per_warp_xv + nt
                    if cutlass.const_expr(at + 1 < n_v_chunks * nt_per_warp_xv):
                        n_vc = (at + 1) // nt_per_warp_xv
                        n_nt = (at + 1) % nt_per_warp_xv
                        if cutlass.const_expr(swa):
                            nd_imm = n_vc * v_chunk + n_nt * n_warps * 8
                            p0_n = ld_shared_u16_offset(data_row_base, r0_imm + nd_imm)
                            p8_n = ld_shared_u16_offset(data_row_base, r8_imm + nd_imm)
                        else:
                            nd_imm = (n_vc * v_chunk + n_nt * n_warps * 8) // 2
                            p0_n = ld_shared_u8_offset(data_row_base, r0_imm + nd_imm)
                            p8_n = ld_shared_u8_offset(data_row_base, r8_imm + nd_imm)
                    if cutlass.const_expr(swa):
                        pair0, pair8 = _pv_pair08_to_bf16x2_sm120(
                            p0,
                            r0_sc_words[vc // 2],
                            p8,
                            r8_sc_words[vc // 2],
                            sc_sel_even if (vc & 1) == 0 else sc_sel_odd,
                            swa=True,
                        )
                    else:
                        pair0, pair8 = _pv_pair08_to_bf16x2_sm120(
                            p0,
                            r0_sc_quad[vc & 3],
                            p8,
                            r8_sc_quad[vc & 3],
                            sc_sel_nv,
                            swa=False,
                        )
                    peer0 = cute.arch.shuffle_sync_bfly(pair0, offset=4)
                    peer8 = cute.arch.shuffle_sync_bfly(pair8, offset=4)
                    b0 = byte_perm(pair0, peer0, pair_selector)
                    b1 = byte_perm(pair8, peer8, pair_selector)

                    (
                        acc0[at][0],
                        acc0[at][1],
                        acc0[at][2],
                        acc0[at][3],
                    ) = mma_m16n8k16_f32_bf16(
                        acc0[at][0],
                        acc0[at][1],
                        acc0[at][2],
                        acc0[at][3],
                        a00,
                        a01,
                        a02,
                        a03,
                        b0,
                        b1,
                    )
                    if cutlass.const_expr(n_hg == 2):
                        (
                            acc1[at][0],
                            acc1[at][1],
                            acc1[at][2],
                            acc1[at][3],
                        ) = mma_m16n8k16_f32_bf16(
                            acc1[at][0],
                            acc1[at][1],
                            acc1[at][2],
                            acc1[at][3],
                            a10,
                            a11,
                            a12,
                            a13,
                            b0,
                            b1,
                        )
                    if cutlass.const_expr(at + 1 < n_v_chunks * nt_per_warp_xv):
                        p0, p8 = p0_n, p8_n
    elif not none_valid:
        for ks_off in cutlass.range_constexpr(ks_end - ks_start):
            ks = ks_start + ks_off
            r0_imm = ks * 16 * kv_row_stride
            r8_imm = (ks * 16 + 8) * kv_row_stride
            a_byte = (a_row * Int32(p_stride) + (Int32(ks * 16) + a_col)) * Int32(2)
            a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(sm_p_g0_addr + a_byte)
            if cutlass.const_expr(n_hg == 2):
                a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(sm_p_g1_addr + a_byte)
            v0_ok = (valid_mask & Uint32(1 << (ks_off * 2))) != Uint32(0)
            v8_ok = (valid_mask & Uint32(1 << (ks_off * 2 + 1))) != Uint32(0)
            for vc in cutlass.range_constexpr(n_v_chunks):
                for nt in cutlass.range_constexpr(nt_per_warp_xv):
                    at = vc * nt_per_warp_xv + nt
                    pair0 = Uint32(0)
                    pair8 = Uint32(0)
                    if cutlass.const_expr(swa):
                        d_imm = vc * v_chunk + nt * n_warps * 8
                        s_imm = 512 + d_imm // 32
                        if v0_ok:
                            p0 = ld_shared_u16_offset(data_row_base, r0_imm + d_imm)
                            sc0 = ld_shared_u8_offset(scale_row_base, r0_imm + s_imm)
                            pair0 = mxfp8_pair_to_bf16x2_sm120(p0, sc0)
                        if v8_ok:
                            p8 = ld_shared_u16_offset(data_row_base, r8_imm + d_imm)
                            sc8 = ld_shared_u8_offset(scale_row_base, r8_imm + s_imm)
                            pair8 = mxfp8_pair_to_bf16x2_sm120(p8, sc8)
                    else:
                        d_imm = (vc * v_chunk + nt * n_warps * 8) // 2
                        s_imm = 256 + (vc * v_chunk + nt * n_warps * 8) // 16
                        if v0_ok:
                            p0 = ld_shared_u8_offset(data_row_base, r0_imm + d_imm)
                            sc0 = ld_shared_u8_offset(scale_row_base, r0_imm + s_imm)
                            pair0 = nvfp4_pair_to_bf16x2_sm120(p0, sc0)
                        if v8_ok:
                            p8 = ld_shared_u8_offset(data_row_base, r8_imm + d_imm)
                            sc8 = ld_shared_u8_offset(scale_row_base, r8_imm + s_imm)
                            pair8 = nvfp4_pair_to_bf16x2_sm120(p8, sc8)
                    peer0 = cute.arch.shuffle_sync_bfly(pair0, offset=4)
                    peer8 = cute.arch.shuffle_sync_bfly(pair8, offset=4)
                    b0 = byte_perm(pair0, peer0, pair_selector)
                    b1 = byte_perm(pair8, peer8, pair_selector)

                    (
                        acc0[at][0],
                        acc0[at][1],
                        acc0[at][2],
                        acc0[at][3],
                    ) = mma_m16n8k16_f32_bf16(
                        acc0[at][0],
                        acc0[at][1],
                        acc0[at][2],
                        acc0[at][3],
                        a00,
                        a01,
                        a02,
                        a03,
                        b0,
                        b1,
                    )
                    if cutlass.const_expr(n_hg == 2):
                        (
                            acc1[at][0],
                            acc1[at][1],
                            acc1[at][2],
                            acc1[at][3],
                        ) = mma_m16n8k16_f32_bf16(
                            acc1[at][0],
                            acc1[at][1],
                            acc1[at][2],
                            acc1[at][3],
                            a10,
                            a11,
                            a12,
                            a13,
                            b0,
                            b1,
                        )
    return acc0, acc1


@cute.jit
def s6_s1_pv_qk_interleaved_indexed_mg2(
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    qk0_frag: cute.Tensor,
    qk1_frag: cute.Tensor,
    sm_p_g0_addr: Int32,
    sm_p_g1_addr: Int32,
    q_nope_bf16_g0_addr: Int32,
    q_nope_bf16_g1_addr: Int32,
    kv_cur_addr: Int32,
    kv_nxt_addr: Int32,
    nxt_full_mbar_ptr,
    nxt_phase: Int32,
    warp_first_cand: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    num_scales: cutlass.Constexpr,
    quant_tile: cutlass.Constexpr,
    n_v_chunks: cutlass.Constexpr,
    nt_per_warp_xv: cutlass.Constexpr,
    n_acc_tiles: cutlass.Constexpr,
    bi: cutlass.Constexpr,
    n_warps: cutlass.Constexpr,
    q_nope_bf16_stride: cutlass.Constexpr,
    sm_p_stride: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
):
    """Fused register-recycled PV(t) + QK(t+1) for DSV4.1 indexed NVFP4 tiles.

    Executes the first half of PV(t) (``ks_pv = 0..1``) immediately without
    waiting on tile ``t+1`` so any residual GMEM gather latency for ``t+1`` is
    hidden behind PV tensor-core work. Then waits on ``nxt_full_mbar_ptr``,
    reclaims dead ``qk0_frag``/``qk1_frag`` registers, and interleaves the
    remaining 16 PV(t) steps (``ks_pv = 2..3``, ``vc = 0..7``) 1-to-1 with 16
    bank-conflict-free ``LDS.128`` QK(t+1) pairs (32 QK k-steps total).
    """
    kv_row_stride = cutlass.const_expr(304)
    tag_off = cutlass.const_expr(288)
    expected_tag = Uint32(0)
    p_stride = cutlass.const_expr(sm_p_stride if sm_p_stride else bi)

    # Execute the first half of PV(t) (ks_pv = 0..1) before waiting on tile t+1.
    acc0_p1 = [
        [
            acc0_frag[at * 4 + 0],
            acc0_frag[at * 4 + 1],
            acc0_frag[at * 4 + 2],
            acc0_frag[at * 4 + 3],
        ]
        for at in range(n_acc_tiles)
    ]
    acc1_p1 = [
        [
            acc1_frag[at * 4 + 0],
            acc1_frag[at * 4 + 1],
            acc1_frag[at * 4 + 2],
            acc1_frag[at * 4 + 3],
        ]
        for at in range(n_acc_tiles)
    ]
    acc0_p1, acc1_p1 = s6_xv_dsv41_source_mg2(
        acc0_p1,
        acc1_p1,
        sm_p_g0_addr,
        sm_p_g1_addr,
        kv_cur_addr,
        warp_id,
        lane,
        n_v_chunks=n_v_chunks,
        v_chunk=quant_tile,
        bi=bi,
        n_warps=n_warps,
        nt_per_warp_xv=nt_per_warp_xv,
        sm_p_stride=sm_p_stride,
        swa=False,
        n_hg=n_hg,
        ks_start=0,
        ks_end=2,
    )
    for at in cutlass.range_constexpr(n_acc_tiles):
        acc0_frag[at * 4 + 0] = acc0_p1[at][0]
        acc0_frag[at * 4 + 1] = acc0_p1[at][1]
        acc0_frag[at * 4 + 2] = acc0_p1[at][2]
        acc0_frag[at * 4 + 3] = acc0_p1[at][3]
    if cutlass.const_expr(n_hg == 2):
        for at in cutlass.range_constexpr(n_acc_tiles):
            acc1_frag[at * 4 + 0] = acc1_p1[at][0]
            acc1_frag[at * 4 + 1] = acc1_p1[at][1]
            acc1_frag[at * 4 + 2] = acc1_p1[at][2]
            acc1_frag[at * 4 + 3] = acc1_p1[at][3]

    # Wait for tile t+1's async bulk gather after half of PV(t) has executed.
    cute.arch.mbarrier_wait(nxt_full_mbar_ptr, phase=nxt_phase)

    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    entry_parity = gid & Int32(1)
    pair_selector = Int32(0x5410)
    if entry_parity != Int32(0):
        pair_selector = Int32(0x3276)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)

    base_ent = tid * Int32(2) + entry_parity
    pv_row0_base = kv_cur_addr + base_ent * Int32(kv_row_stride)

    valid_mask_pv2 = Uint32(0)
    for ks_off in cutlass.range_constexpr(2):
        ks_t = 2 + ks_off
        t0 = ld_shared_u32(pv_row0_base + Int32(ks_t * 16 * kv_row_stride + tag_off))
        t8 = ld_shared_u32(
            pv_row0_base + Int32((ks_t * 16 + 8) * kv_row_stride + tag_off)
        )
        if t0 == expected_tag:
            valid_mask_pv2 = valid_mask_pv2 | Uint32(1 << (ks_off * 2))
        if t8 == expected_tag:
            valid_mask_pv2 = valid_mask_pv2 | Uint32(1 << (ks_off * 2 + 1))

    all_valid_pv2 = cute.arch.vote_all_sync(valid_mask_pv2 == Uint32(0x0F))

    qk_row_addr = kv_nxt_addr + (warp_first_cand + gid) * Int32(kv_row_stride)
    valid_qk = ld_shared_u32(qk_row_addr + Int32(tag_off)) == expected_tag
    valid_ballot_qk = cute.arch.vote_ballot_sync(Boolean(valid_qk))
    all_valid_qk = valid_ballot_qk == Uint32(0xFFFFFFFF)

    if all_valid_pv2 and all_valid_qk:
        acc0 = [
            [
                acc0_frag[at * 4 + 0],
                acc0_frag[at * 4 + 1],
                acc0_frag[at * 4 + 2],
                acc0_frag[at * 4 + 3],
            ]
            for at in range(n_acc_tiles)
        ]
        acc1 = [
            [
                acc1_frag[at * 4 + 0],
                acc1_frag[at * 4 + 1],
                acc1_frag[at * 4 + 2],
                acc1_frag[at * 4 + 3],
            ]
            for at in range(n_acc_tiles)
        ]
        q00, q01, q02, q03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        q10, q11, q12, q13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

        pv_data_base = pv_row0_base + warp_id * Int32(4) + (gid >> Int32(1))
        w_sc = warp_id >> Int32(1)
        sc_sel_nv = w_sc | ((w_sc + Int32(4)) << Int32(4))
        tid_shift = (tid * Int32(8)).to(Uint32)

        sw0, sw1, sw2, sw3 = ld_shared_v4_u32(qk_row_addr + Int32(256))
        sw4, sw5, sw6, sw7 = ld_shared_v4_u32(qk_row_addr + Int32(272))
        sc_words = (sw0, sw1, sw2, sw3, sw4, sw5, sw6, sw7)

        # Prefetch step 0: PV data (ks_pv=2, vc=0) + QK LDS.128(blk=0, half=0).
        pv_p0 = ld_shared_u8_offset(pv_data_base, 32 * kv_row_stride)
        pv_p8 = ld_shared_u8_offset(pv_data_base, 40 * kv_row_stride)
        w0, w1, w2, w3 = ld_shared_v4_u32(qk_row_addr)

        for i in cutlass.range_constexpr(16):
            ks_pv = 2 + (i >> 3)
            vc = i & 7
            blk = i >> 1
            half = i & 1

            if cutlass.const_expr(vc == 0):
                ap_byte = (
                    a_row * Int32(p_stride) + (Int32(ks_pv * 16) + a_col)
                ) * Int32(2)
                ap00, ap01, ap02, ap03 = ldmatrix_m8n8x4_b16(sm_p_g0_addr + ap_byte)
                if cutlass.const_expr(n_hg == 2):
                    ap10, ap11, ap12, ap13 = ldmatrix_m8n8x4_b16(sm_p_g1_addr + ap_byte)

            if cutlass.const_expr(vc == 0 or vc == 4):
                r0_sc_off = ks_pv * 16 * kv_row_stride + 256 + vc * 4
                r8_sc_off = (ks_pv * 16 + 8) * kv_row_stride + 256 + vc * 4
                pvs0_0, pvs0_1, pvs0_2, pvs0_3 = ld_shared_v4_u32(
                    pv_row0_base + Int32(r0_sc_off)
                )
                pvs8_0, pvs8_1, pvs8_2, pvs8_3 = ld_shared_v4_u32(
                    pv_row0_base + Int32(r8_sc_off)
                )
                pv_r0_sc = (pvs0_0, pvs0_1, pvs0_2, pvs0_3)
                pv_r8_sc = (pvs8_0, pvs8_1, pvs8_2, pvs8_3)

            if cutlass.const_expr(half == 0):
                qf0, qf1, qf2, qf3 = _unpack_dsv41_scales_4x_sm120(
                    sc_words[blk], swa=False
                )
                qk_factor_pairs = ((qf0, qf1), (qf2, qf3))

            if cutlass.const_expr(i + 1 < 16):
                n_ks_pv = 2 + ((i + 1) >> 3)
                n_vc = (i + 1) & 7
                nr0_imm = n_ks_pv * 16 * kv_row_stride
                nr8_imm = (n_ks_pv * 16 + 8) * kv_row_stride
                nd_imm = n_vc * (quant_tile // 2)
                pv_p0_n = ld_shared_u8_offset(pv_data_base, nr0_imm + nd_imm)
                pv_p8_n = ld_shared_u8_offset(pv_data_base, nr8_imm + nd_imm)
                w0_n, w1_n, w2_n, w3_n = ld_shared_v4_u32(
                    qk_row_addr + Int32((i + 1) * 16)
                )

            # PV(t) step i + first QK(t+1) k-step (2*i)
            pair0, pair8 = _pv_pair08_to_bf16x2_sm120(
                pv_p0,
                pv_r0_sc[vc & 3],
                pv_p8,
                pv_r8_sc[vc & 3],
                sc_sel_nv,
                swa=False,
            )
            peer0 = cute.arch.shuffle_sync_bfly(pair0, offset=4)
            peer8 = cute.arch.shuffle_sync_bfly(pair8, offset=4)
            bpv0 = byte_perm(pair0, peer0, pair_selector)
            bpv1 = byte_perm(pair8, peer8, pair_selector)

            qfe, qfo = qk_factor_pairs[half]
            bqk0, bqk1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                w0 >> tid_shift, w1 >> tid_shift, qfe, swa=False
            )
            aq_byte0 = a_row * Int32(q_nope_bf16_stride * 2) + (
                Int32(i * 32) + a_col
            ) * Int32(2)
            aq00, aq01, aq02, aq03 = ldmatrix_m8n8x4_b16(q_nope_bf16_g0_addr + aq_byte0)

            (
                acc0[vc][0],
                acc0[vc][1],
                acc0[vc][2],
                acc0[vc][3],
            ) = mma_m16n8k16_f32_bf16(
                acc0[vc][0],
                acc0[vc][1],
                acc0[vc][2],
                acc0[vc][3],
                ap00,
                ap01,
                ap02,
                ap03,
                bpv0,
                bpv1,
            )
            q00, q01, q02, q03 = mma_m16n8k16_f32_bf16(
                q00, q01, q02, q03, aq00, aq01, aq02, aq03, bqk0, bqk1
            )
            if cutlass.const_expr(n_hg == 2):
                aq10, aq11, aq12, aq13 = ldmatrix_m8n8x4_b16(
                    q_nope_bf16_g1_addr + aq_byte0
                )
                (
                    acc1[vc][0],
                    acc1[vc][1],
                    acc1[vc][2],
                    acc1[vc][3],
                ) = mma_m16n8k16_f32_bf16(
                    acc1[vc][0],
                    acc1[vc][1],
                    acc1[vc][2],
                    acc1[vc][3],
                    ap10,
                    ap11,
                    ap12,
                    ap13,
                    bpv0,
                    bpv1,
                )
                q10, q11, q12, q13 = mma_m16n8k16_f32_bf16(
                    q10, q11, q12, q13, aq10, aq11, aq12, aq13, bqk0, bqk1
                )

            # Second QK(t+1) k-step (2*i + 1) from the same LDS.128 quad
            bqk0, bqk1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                w2 >> tid_shift, w3 >> tid_shift, qfo, swa=False
            )
            aq_byte1 = a_row * Int32(q_nope_bf16_stride * 2) + (
                Int32(i * 32 + 16) + a_col
            ) * Int32(2)
            aq00, aq01, aq02, aq03 = ldmatrix_m8n8x4_b16(q_nope_bf16_g0_addr + aq_byte1)
            q00, q01, q02, q03 = mma_m16n8k16_f32_bf16(
                q00, q01, q02, q03, aq00, aq01, aq02, aq03, bqk0, bqk1
            )
            if cutlass.const_expr(n_hg == 2):
                aq10, aq11, aq12, aq13 = ldmatrix_m8n8x4_b16(
                    q_nope_bf16_g1_addr + aq_byte1
                )
                q10, q11, q12, q13 = mma_m16n8k16_f32_bf16(
                    q10, q11, q12, q13, aq10, aq11, aq12, aq13, bqk0, bqk1
                )

            if cutlass.const_expr(i + 1 < 16):
                pv_p0, pv_p8 = pv_p0_n, pv_p8_n
                w0, w1, w2, w3 = w0_n, w1_n, w2_n, w3_n

        for at in cutlass.range_constexpr(n_acc_tiles):
            acc0_frag[at * 4 + 0] = acc0[at][0]
            acc0_frag[at * 4 + 1] = acc0[at][1]
            acc0_frag[at * 4 + 2] = acc0[at][2]
            acc0_frag[at * 4 + 3] = acc0[at][3]
        qk0_frag[0], qk0_frag[1], qk0_frag[2], qk0_frag[3] = q00, q01, q02, q03
        if cutlass.const_expr(n_hg == 2):
            for at in cutlass.range_constexpr(n_acc_tiles):
                acc1_frag[at * 4 + 0] = acc1[at][0]
                acc1_frag[at * 4 + 1] = acc1[at][1]
                acc1_frag[at * 4 + 2] = acc1[at][2]
                acc1_frag[at * 4 + 3] = acc1[at][3]
            qk1_frag[0], qk1_frag[1], qk1_frag[2], qk1_frag[3] = q10, q11, q12, q13
    else:
        acc0_fb = [
            [
                acc0_frag[at * 4 + 0],
                acc0_frag[at * 4 + 1],
                acc0_frag[at * 4 + 2],
                acc0_frag[at * 4 + 3],
            ]
            for at in range(n_acc_tiles)
        ]
        acc1_fb = [
            [
                acc1_frag[at * 4 + 0],
                acc1_frag[at * 4 + 1],
                acc1_frag[at * 4 + 2],
                acc1_frag[at * 4 + 3],
            ]
            for at in range(n_acc_tiles)
        ]
        acc0_fb, acc1_fb = s6_xv_dsv41_source_mg2(
            acc0_fb,
            acc1_fb,
            sm_p_g0_addr,
            sm_p_g1_addr,
            kv_cur_addr,
            warp_id,
            lane,
            n_v_chunks=n_v_chunks,
            v_chunk=quant_tile,
            bi=bi,
            n_warps=n_warps,
            nt_per_warp_xv=nt_per_warp_xv,
            sm_p_stride=sm_p_stride,
            swa=False,
            n_hg=n_hg,
            ks_start=2,
            ks_end=4,
        )
        qk0_fb = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
        qk1_fb = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
        qk0_fb, qk1_fb, _ = s1_qk_dsv41_source_mg2(
            qk0_fb,
            qk1_fb,
            q_nope_bf16_g0_addr,
            q_nope_bf16_g1_addr,
            kv_nxt_addr,
            warp_first_cand,
            lane,
            num_scales=num_scales,
            quant_tile=quant_tile,
            q_nope_bf16_stride=q_nope_bf16_stride,
            swa=False,
            n_hg=n_hg,
        )
        for at in cutlass.range_constexpr(n_acc_tiles):
            acc0_frag[at * 4 + 0] = acc0_fb[at][0]
            acc0_frag[at * 4 + 1] = acc0_fb[at][1]
            acc0_frag[at * 4 + 2] = acc0_fb[at][2]
            acc0_frag[at * 4 + 3] = acc0_fb[at][3]
        qk0_frag[0] = qk0_fb[0]
        qk0_frag[1] = qk0_fb[1]
        qk0_frag[2] = qk0_fb[2]
        qk0_frag[3] = qk0_fb[3]
        if cutlass.const_expr(n_hg == 2):
            for at in cutlass.range_constexpr(n_acc_tiles):
                acc1_frag[at * 4 + 0] = acc1_fb[at][0]
                acc1_frag[at * 4 + 1] = acc1_fb[at][1]
                acc1_frag[at * 4 + 2] = acc1_fb[at][2]
                acc1_frag[at * 4 + 3] = acc1_fb[at][3]
            qk1_frag[0] = qk1_fb[0]
            qk1_frag[1] = qk1_fb[1]
            qk1_frag[2] = qk1_fb[2]
            qk1_frag[3] = qk1_fb[3]

    return valid_ballot_qk


@cute.jit
def _run_dsv41_bf16_tile(
    q_nope_bf16_g0: Int32,
    q_nope_bf16_g1: Int32,
    kv_fp8_b: Int32,
    reduce_addr: Int32,
    w_fp8_addr: Int32,
    acc0_frag,
    acc1_frag,
    qk0_frag,
    qk1_frag,
    gsum0_frag,
    gsum1_frag,
    gmax0_frag,
    gmax1_frag,
    sm_scale_log2: Float32,
    warp_first_cand: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    num_scales: cutlass.Constexpr,
    quant_tile: cutlass.Constexpr,
    n_v_chunks: cutlass.Constexpr,
    nt_per_warp_xv: cutlass.Constexpr,
    n_acc_tiles: cutlass.Constexpr,
    bi: cutlass.Constexpr,
    hpb: cutlass.Constexpr,
    valid_hpb: cutlass.Constexpr,
    q_nope_bf16_stride: cutlass.Constexpr,
    sm_p_full_stride: cutlass.Constexpr,
    reduce_group_bytes: cutlass.Constexpr,
    math_threads: cutlass.Constexpr,
    swa: cutlass.Constexpr,
    n_hg: cutlass.Constexpr,
):
    """Run one standalone DSV4.1 BF16 tile (QK -> reg-only S3 -> fused S4/S5 -> PV)."""
    qk0 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
    qk1 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
    qk0, qk1, valid_ballot = s1_qk_dsv41_source_mg2(
        qk0,
        qk1,
        q_nope_bf16_g0,
        q_nope_bf16_g1,
        kv_fp8_b,
        warp_first_cand,
        lane,
        num_scales=num_scales,
        quant_tile=quant_tile,
        q_nope_bf16_stride=q_nope_bf16_stride,
        swa=swa,
        n_hg=n_hg,
    )
    qk0_frag[0], qk0_frag[1], qk0_frag[2], qk0_frag[3] = (
        qk0[0],
        qk0[1],
        qk0[2],
        qk0[3],
    )
    if cutlass.const_expr(n_hg == 2):
        qk1_frag[0], qk1_frag[1], qk1_frag[2], qk1_frag[3] = (
            qk1[0],
            qk1[1],
            qk1[2],
            qk1[3],
        )
    s3_mask_and_scale_dsv41_mg2(
        qk0_frag,
        qk1_frag,
        valid_ballot,
        sm_scale_log2,
        lane,
        n_hg=n_hg,
        valid_hpb=valid_hpb,
    )
    s4_max_store_dsv41_mg2(
        qk0_frag,
        qk1_frag,
        reduce_addr,
        warp_id,
        lane,
        hpb=hpb,
        reduce_group_bytes=reduce_group_bytes,
        num_threads=math_threads,
        barrier_id=3,
        n_hg=n_hg,
        valid_hpb=valid_hpb,
    )
    s4_exp_rescale_pack_dsv41_mg2(
        qk0_frag,
        qk1_frag,
        acc0_frag,
        acc1_frag,
        gsum0_frag,
        gsum1_frag,
        gmax0_frag,
        gmax1_frag,
        reduce_addr,
        w_fp8_addr,
        warp_id,
        lane,
        hpb=hpb,
        n_acc_tiles=n_acc_tiles,
        sm_p_stride=sm_p_full_stride,
        reduce_group_bytes=reduce_group_bytes,
        num_threads=math_threads,
        barrier_id=3,
        n_hg=n_hg,
        valid_hpb=valid_hpb,
    )
    acc0 = [
        [
            acc0_frag[at * 4 + 0],
            acc0_frag[at * 4 + 1],
            acc0_frag[at * 4 + 2],
            acc0_frag[at * 4 + 3],
        ]
        for at in range(n_acc_tiles)
    ]
    acc1 = [
        [
            acc1_frag[at * 4 + 0],
            acc1_frag[at * 4 + 1],
            acc1_frag[at * 4 + 2],
            acc1_frag[at * 4 + 3],
        ]
        for at in range(n_acc_tiles)
    ]
    sm_p_g0 = w_fp8_addr
    sm_p_g1 = w_fp8_addr + Int32(sm_p_full_stride * hpb * 2)
    acc0, acc1 = s6_xv_dsv41_source_mg2(
        acc0,
        acc1,
        sm_p_g0,
        sm_p_g1,
        kv_fp8_b,
        warp_id,
        lane,
        n_v_chunks=n_v_chunks,
        v_chunk=quant_tile,
        bi=bi,
        n_warps=8,
        nt_per_warp_xv=nt_per_warp_xv,
        sm_p_stride=sm_p_full_stride,
        swa=swa,
        n_hg=n_hg,
    )
    for at in cutlass.range_constexpr(n_acc_tiles):
        acc0_frag[at * 4 + 0] = acc0[at][0]
        acc0_frag[at * 4 + 1] = acc0[at][1]
        acc0_frag[at * 4 + 2] = acc0[at][2]
        acc0_frag[at * 4 + 3] = acc0[at][3]
    if cutlass.const_expr(n_hg == 2):
        for at in cutlass.range_constexpr(n_acc_tiles):
            acc1_frag[at * 4 + 0] = acc1[at][0]
            acc1_frag[at * 4 + 1] = acc1[at][1]
            acc1_frag[at * 4 + 2] = acc1[at][2]
            acc1_frag[at * 4 + 3] = acc1[at][3]


@dsl_user_op
def _bf16x2_to_f32x2(packed: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .b16 h0, h1;\n"
        "  mov.b32 {h0, h1}, $2;\n"
        "  cvt.f32.bf16 $0, h0;\n"
        "  cvt.f32.bf16 $1, h1;\n"
        "}",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _mxfp8_fast_b16_scale(amax: Float32, *, loc=None, ip=None):
    """Exact bit-equivalent of wo_mxfp8.py FAST_B16_SCALE -> (scale_u8, inv_scale)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.f32()]),
        [Float32(amax).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .u32 bits, bexp, mant, inv_bits;\n"
        "  .reg .s32 sexp;\n"
        "  .reg .pred p_round, p_pos, p_max;\n"
        "  mov.b32 bits, $2;\n"
        "  shr.b32 bexp, bits, 23;\n"
        "  and.b32 bexp, bexp, 255;\n"
        "  and.b32 mant, bits, 0x7fffff;\n"
        "  sub.s32 sexp, bexp, 135;\n"
        "  setp.gt.u32 p_round, mant, 0x600000;\n"
        "  @p_round add.s32 sexp, sexp, 1;\n"
        "  max.s32 sexp, sexp, -127;\n"
        "  min.s32 sexp, sexp, 127;\n"
        "  setp.gt.f32 p_pos, $2, 0f00000000;\n"
        "  @!p_pos mov.s32 sexp, 0;\n"
        "  add.s32 $0, sexp, 127;\n"
        "  setp.eq.s32 p_max, sexp, 127;\n"
        "  sub.u32 inv_bits, 127, sexp;\n"
        "  shl.b32 inv_bits, inv_bits, 23;\n"
        "  @p_max mov.u32 inv_bits, 0x00400000;\n"
        "  mov.b32 $1, inv_bits;\n"
        "}",
        "=r,=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@cute.jit
def s7_epilogue_mxfp8_wo(
    acc_nope,
    acc_rope,
    global_max,
    global_sum,
    out_lse: cute.Tensor,
    positions: cute.Tensor,
    cos_sin_cache: cute.Tensor,
    mxfp8_values: cute.Tensor,
    mxfp8_scale_rows: cute.Tensor,
    mxfp8_scale_phys: cute.Tensor,
    token_idx: Int32,
    mxfp8_tokens: Int32,
    mxfp8_m_tiles: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    n_v_chunks: cutlass.Constexpr,
    v_chunk: cutlass.Constexpr,
    d_nope: cutlass.Constexpr,
    d_rope: cutlass.Constexpr,
    n_warps: cutlass.Constexpr,
    valid_hpb: cutlass.Constexpr,
    nt_per_warp_xv: cutlass.Constexpr,
    v_has_rope: cutlass.Constexpr,
    has_attn_sink: cutlass.Constexpr,
    attn_sink,
    head_base: Int32,
    staging_base_addr: Int32,
    cos_sin_smem_addr: Int32,
    d_v: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    heads_per_group: cutlass.Constexpr,
    cos_sin_stride: cutlass.Constexpr,
    load_cos_sin: cutlass.Constexpr = True,
    contiguous_warp_dims: cutlass.Constexpr = False,
):
    """Fused MLA epilogue: normalize -> SMEM BF16 stage -> inv-RoPE + MXFP8 WO quant.

    Matches s7_epilogue (BF16 staging) followed by wo_mxfp8._quantize_attention_inv_rope_to_tdg_kernel
    bit-for-bit on values, scale_rows, and MMA-swizzled scale_physical buffers, eliminating
    the intermediate [M, H, 512] BF16 output tensor and standalone quant launch.
    """
    gid = lane >> Int32(2)
    inv_g0, inv_g1 = s7_compute_inv_normalizers(
        global_max,
        global_sum,
        gid,
        valid_hpb=valid_hpb,
        use_attn_sink=has_attn_sink,
        attn_sink=attn_sink,
        head_base=head_base,
        fast_rcp=True,
    )

    # Stage [valid_hpb, d_v] BF16 into dead kv_fp8 SMEM (16 KiB max).
    s7_stage_bf16_smem(
        acc_nope,
        acc_rope,
        inv_g0,
        inv_g1,
        warp_id,
        lane,
        staging_base_addr,
        n_v_chunks=n_v_chunks,
        v_chunk=v_chunk,
        d_nope=d_nope,
        d_v=d_v,
        n_warps=n_warps,
        valid_hpb=valid_hpb,
        nt_per_warp_xv=nt_per_warp_xv,
        v_has_rope=v_has_rope,
        rope_tiles_per_warp=d_rope // (n_warps * 8),
        streaming_output=True,
        bf16x2_rope=True,
        contiguous_warp_dims=contiguous_warp_dims,
    )

    if cutlass.const_expr(load_cos_sin):
        tid_flat = warp_id * Int32(32) + lane
        if tid_flat < Int32(64):
            pos = Int64(positions[token_idx])
            cs_val = Float32(
                cos_sin_cache[pos * Int64(cos_sin_stride) + Int64(tid_flat)]
            )
            st_shared_f32(cos_sin_smem_addr + tid_flat * Int32(4), cs_val)

    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=num_threads)

    # 8 warps handle 2 heads/warp; 4 sub-groups of 8 lanes handle 4x32=128 cols/iter.
    tile_m = token_idx >> Int32(7)
    row4 = (token_idx >> Int32(5)) & Int32(3)
    row32 = token_idx & Int32(31)
    phys_row_off = Int64(row32 * Int32(16) + row4 * Int32(4))
    sub = lane >> Int32(3)
    sl = lane & Int32(7)
    group_width = heads_per_group * 512
    sf_cols = heads_per_group * 16
    k_tiles = heads_per_group * 4

    for hi in cutlass.range_constexpr(2):
        h_local = warp_id * Int32(2) + Int32(hi)
        if h_local < Int32(valid_hpb):
            global_head = head_base + h_local
            group = global_head // Int32(heads_per_group)
            head_in_group = global_head - group * Int32(heads_per_group)
            group_tok = group.to(Int64) * mxfp8_tokens.to(Int64) + token_idx.to(Int64)
            val_head_off = group_tok * Int64(group_width) + head_in_group.to(
                Int64
            ) * Int64(512)
            sr_head_off = group_tok * Int64(sf_cols) + head_in_group.to(Int64) * Int64(
                16
            )
            sp_head_off = (
                (group.to(Int64) * mxfp8_m_tiles.to(Int64) + tile_m.to(Int64))
                * Int64(k_tiles * 512)
                + head_in_group.to(Int64) * Int64(4 * 512)
                + phys_row_off
            )
            smem_head_addr = staging_base_addr + h_local * Int32(512 * 2)

            for block4 in cutlass.range_constexpr(4):
                blk32 = Int32(block4 * 4) + sub
                d0 = blk32 * Int32(32) + sl * Int32(4)
                w0, w1 = ld_shared_v2_u32(smem_head_addr + d0 * Int32(2))
                v0, v1 = _bf16x2_to_f32x2(w0)
                v2, v3 = _bf16x2_to_f32x2(w1)
                if cutlass.const_expr(block4 == 3):
                    if sub >= Int32(2):
                        p0 = (sub - Int32(2)) * Int32(16) + sl * Int32(2)
                        p1 = p0 + Int32(1)
                        c0 = ld_shared_f32(cos_sin_smem_addr + p0 * Int32(4))
                        s0 = ld_shared_f32(
                            cos_sin_smem_addr + (p0 + Int32(32)) * Int32(4)
                        )
                        c1 = ld_shared_f32(cos_sin_smem_addr + p1 * Int32(4))
                        s1 = ld_shared_f32(
                            cos_sin_smem_addr + (p1 + Int32(32)) * Int32(4)
                        )
                        r0 = v0 * c0 + v1 * s0
                        r1 = v1 * c0 - v0 * s0
                        r2 = v2 * c1 + v3 * s1
                        r3 = v3 * c1 - v2 * s1
                        v0, v1, v2, v3 = r0, r1, r2, r3
                amax = fmax_f32(
                    fmax_f32(fabs_f32(v0), fabs_f32(v1)),
                    fmax_f32(fabs_f32(v2), fabs_f32(v3)),
                )
                amax = fmax_f32(
                    amax,
                    cute.arch.shuffle_sync_bfly(amax, offset=4, mask_and_clamp=0x1807),
                )
                amax = fmax_f32(
                    amax,
                    cute.arch.shuffle_sync_bfly(amax, offset=2, mask_and_clamp=0x1807),
                )
                amax = fmax_f32(
                    amax,
                    cute.arch.shuffle_sync_bfly(amax, offset=1, mask_and_clamp=0x1807),
                )
                scale_u8, inv_scale = _mxfp8_fast_b16_scale(amax)
                packed_fp8 = cvt_f32x4_to_e4m3x4(
                    v0 * inv_scale, v1 * inv_scale, v2 * inv_scale, v3 * inv_scale
                )
                st_global_u32(
                    get_ptr_as_int64(mxfp8_values, val_head_off + d0.to(Int64)),
                    packed_fp8,
                )
                sf0 = cute.arch.shuffle_sync(scale_u8, Int32(0))
                sf1 = cute.arch.shuffle_sync(scale_u8, Int32(8))
                sf2 = cute.arch.shuffle_sync(scale_u8, Int32(16))
                sf3 = cute.arch.shuffle_sync(scale_u8, Int32(24))
                if lane == Int32(0):
                    packed_sf = (
                        sf0
                        | (sf1 << Uint32(8))
                        | (sf2 << Uint32(16))
                        | (sf3 << Uint32(24))
                    )
                    st_global_u32(
                        get_ptr_as_int64(
                            mxfp8_scale_rows, sr_head_off + Int64(block4 * 4)
                        ),
                        packed_sf,
                    )
                    st_global_u32(
                        get_ptr_as_int64(
                            mxfp8_scale_phys, sp_head_off + Int64(block4 * 512)
                        ),
                        packed_sf,
                    )

    # Base-2 LSE writeback (shared with s7_epilogue).
    s7_write_base2_lse(
        global_max,
        global_sum,
        out_lse,
        warp_id,
        lane,
        valid_hpb=valid_hpb,
        use_attn_sink=has_attn_sink,
        attn_sink=attn_sink,
        head_base=head_base,
    )


@cute.jit
def prefetch_kv_rope_regs_dsv4(
    rope_base_ptr: Int64,
    lane: Int32,
    *,
    d_rope: cutlass.Constexpr,
):
    """Prefetch one candidate's KV-RoPE B operands before the NoPE MMAs."""
    tid = lane & Int32(3)
    regs = cute.make_rmem_tensor((d_rope // 16 * 2,), Uint32)
    for ks in cutlass.range_constexpr(d_rope // 16):
        ko = Int32(ks) * Int32(16)
        base = ks * 2
        regs[base + 0] = ld_global_nc_u32(
            rope_base_ptr + Int64(ko + tid * Int32(2)) * Int64(2)
        )
        regs[base + 1] = ld_global_nc_u32(
            rope_base_ptr + Int64(ko + Int32(8) + tid * Int32(2)) * Int64(2)
        )
    return regs


@cute.jit
def s2_qk_rope_prefetched_mg_dsv4_scalar(
    qk0,
    qk1,
    q000: Uint32,
    q001: Uint32,
    q002: Uint32,
    q003: Uint32,
    q010: Uint32,
    q011: Uint32,
    q012: Uint32,
    q013: Uint32,
    q020: Uint32,
    q021: Uint32,
    q022: Uint32,
    q023: Uint32,
    q030: Uint32,
    q031: Uint32,
    q032: Uint32,
    q033: Uint32,
    q100: Uint32,
    q101: Uint32,
    q102: Uint32,
    q103: Uint32,
    q110: Uint32,
    q111: Uint32,
    q112: Uint32,
    q113: Uint32,
    q120: Uint32,
    q121: Uint32,
    q122: Uint32,
    q123: Uint32,
    q130: Uint32,
    q131: Uint32,
    q132: Uint32,
    q133: Uint32,
    kv_rope_regs,
    *,
    n_hg: cutlass.Constexpr = 2,
):
    """DSV4 BF16 QK-RoPE with persistent Q fragments as scalar SSA values.

    The CuTe lowering makes a Q-fragment list/tensor that crosses the dynamic
    candidate loop addressable, which generates a local-memory store in the
    prologue and a local-memory reload on every tile. Keep all 32 fragments as
    explicit operands through the four fixed DSV4 RoPE MMAs instead. The MMA
    helper is inline PTX, so this is also an explicit register-allocation
    boundary for LLVM/ptxas without adding any capture-time state.
    """
    qk0[0], qk0[1], qk0[2], qk0[3] = mma_m16n8k16_f32_bf16(
        qk0[0],
        qk0[1],
        qk0[2],
        qk0[3],
        q000,
        q001,
        q002,
        q003,
        kv_rope_regs[0],
        kv_rope_regs[1],
    )
    qk0[0], qk0[1], qk0[2], qk0[3] = mma_m16n8k16_f32_bf16(
        qk0[0],
        qk0[1],
        qk0[2],
        qk0[3],
        q010,
        q011,
        q012,
        q013,
        kv_rope_regs[2],
        kv_rope_regs[3],
    )
    qk0[0], qk0[1], qk0[2], qk0[3] = mma_m16n8k16_f32_bf16(
        qk0[0],
        qk0[1],
        qk0[2],
        qk0[3],
        q020,
        q021,
        q022,
        q023,
        kv_rope_regs[4],
        kv_rope_regs[5],
    )
    qk0[0], qk0[1], qk0[2], qk0[3] = mma_m16n8k16_f32_bf16(
        qk0[0],
        qk0[1],
        qk0[2],
        qk0[3],
        q030,
        q031,
        q032,
        q033,
        kv_rope_regs[6],
        kv_rope_regs[7],
    )
    if cutlass.const_expr(n_hg == 2):
        qk1[0], qk1[1], qk1[2], qk1[3] = mma_m16n8k16_f32_bf16(
            qk1[0],
            qk1[1],
            qk1[2],
            qk1[3],
            q100,
            q101,
            q102,
            q103,
            kv_rope_regs[0],
            kv_rope_regs[1],
        )
        qk1[0], qk1[1], qk1[2], qk1[3] = mma_m16n8k16_f32_bf16(
            qk1[0],
            qk1[1],
            qk1[2],
            qk1[3],
            q110,
            q111,
            q112,
            q113,
            kv_rope_regs[2],
            kv_rope_regs[3],
        )
        qk1[0], qk1[1], qk1[2], qk1[3] = mma_m16n8k16_f32_bf16(
            qk1[0],
            qk1[1],
            qk1[2],
            qk1[3],
            q120,
            q121,
            q122,
            q123,
            kv_rope_regs[4],
            kv_rope_regs[5],
        )
        qk1[0], qk1[1], qk1[2], qk1[3] = mma_m16n8k16_f32_bf16(
            qk1[0],
            qk1[1],
            qk1[2],
            qk1[3],
            q130,
            q131,
            q132,
            q133,
            kv_rope_regs[6],
            kv_rope_regs[7],
        )
    return qk0, qk1


@cute.jit
def s2_qk_rope_shared_prefetched_mg_dsv4(
    qk0,
    qk1,
    q_rope_g0_addr: Int32,
    q_rope_g1_addr: Int32,
    kv_rope_regs,
    lane: Int32,
    *,
    d_rope: cutlass.Constexpr,
    q_rope_stride: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
):
    """BF16 QK-RoPE with persistent shared Q and prefetched KV operands."""
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)
    for ks in cutlass.range_constexpr(d_rope // 16):
        ko = Int32(ks) * Int32(16)
        a_byte = (a_row * Int32(q_rope_stride) + (ko + a_col)) * Int32(2)
        bbase = ks * 2
        a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(q_rope_g0_addr + a_byte)
        qk0[0], qk0[1], qk0[2], qk0[3] = mma_m16n8k16_f32_bf16(
            qk0[0],
            qk0[1],
            qk0[2],
            qk0[3],
            a00,
            a01,
            a02,
            a03,
            kv_rope_regs[bbase + 0],
            kv_rope_regs[bbase + 1],
        )
        if cutlass.const_expr(n_hg == 2):
            a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(q_rope_g1_addr + a_byte)
            qk1[0], qk1[1], qk1[2], qk1[3] = mma_m16n8k16_f32_bf16(
                qk1[0],
                qk1[1],
                qk1[2],
                qk1[3],
                a10,
                a11,
                a12,
                a13,
                kv_rope_regs[bbase + 0],
                kv_rope_regs[bbase + 1],
            )
    return qk0, qk1


@cute.jit
def s2_qk_rope_regs_mg_dsv4(
    qk0,
    qk1,
    q_rope_regs0,
    q_rope_regs1,
    kv_cache_u8: cute.Tensor,
    index_base_ptr: Int64,
    warp_first_cand: Int32,
    lane: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
    *,
    d_rope: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
):
    """Fused BF16 QK-RoPE with interleaved B loads for non-dual SWA."""
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    entry = warp_first_cand + gid
    idx = _ld_global_index_i32(index_base_ptr, entry)
    rope_base = _dsv4_rope_base_off(idx, page_block_size, stride_kv_block)

    for ks in cutlass.range_constexpr(d_rope // 16):
        ko = Int32(ks) * Int32(16)
        b0 = ld_global_nc_u32(
            get_ptr_as_int64(
                kv_cache_u8,
                rope_base + Int64(ko + tid * Int32(2)) * Int64(2),
            )
        )
        b1 = ld_global_nc_u32(
            get_ptr_as_int64(
                kv_cache_u8,
                rope_base + Int64(ko + Int32(8) + tid * Int32(2)) * Int64(2),
            )
        )
        base = Int32(ks) * Int32(4)
        qk0[0], qk0[1], qk0[2], qk0[3] = mma_m16n8k16_f32_bf16(
            qk0[0],
            qk0[1],
            qk0[2],
            qk0[3],
            q_rope_regs0[base + 0],
            q_rope_regs0[base + 1],
            q_rope_regs0[base + 2],
            q_rope_regs0[base + 3],
            b0,
            b1,
        )
        if cutlass.const_expr(n_hg == 2):
            qk1[0], qk1[1], qk1[2], qk1[3] = mma_m16n8k16_f32_bf16(
                qk1[0],
                qk1[1],
                qk1[2],
                qk1[3],
                q_rope_regs1[base + 0],
                q_rope_regs1[base + 1],
                q_rope_regs1[base + 2],
                q_rope_regs1[base + 3],
                b0,
                b1,
            )
    return qk0, qk1


@cute.jit
def s6b_xv_rope_global_dsv4(
    acc_rope,
    sm_p_full_addr: Int32,
    kv_cache_u8: cute.Tensor,
    index_base_ptr: Int64,
    warp_id: Int32,
    lane: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
    *,
    bi: cutlass.Constexpr,
    d_rope: cutlass.Constexpr,
    n_warps: cutlass.Constexpr,
):
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    rope_dim_base = warp_id * Int32(d_rope // n_warps)
    dim_n = rope_dim_base + gid
    rope_dim_ptr = get_ptr_as_int64(
        kv_cache_u8,
        Int64(_DSV4_ROPE_GMEM_OFFSET) + Int64(dim_n) * Int64(2),
    )

    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)

    for ks in cutlass.range_constexpr(bi // 16):
        k_base = Int32(ks) * Int32(16)
        a_byte = (a_row * Int32(bi) + (k_base + a_col)) * Int32(2)
        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(sm_p_full_addr + a_byte)

        ent0 = k_base + tid * Int32(2)
        idx0 = _ld_global_index_i32(index_base_ptr, ent0)
        idx1 = _ld_global_index_i32(index_base_ptr, ent0 + Int32(1))
        idx8 = _ld_global_index_i32(index_base_ptr, ent0 + Int32(8))
        idx9 = _ld_global_index_i32(index_base_ptr, ent0 + Int32(9))
        v0 = _ld_global_dsv4_rope_b16(
            rope_dim_ptr, idx0, page_block_size, stride_kv_block
        )
        v1 = _ld_global_dsv4_rope_b16(
            rope_dim_ptr, idx1, page_block_size, stride_kv_block
        )
        v8 = _ld_global_dsv4_rope_b16(
            rope_dim_ptr, idx8, page_block_size, stride_kv_block
        )
        v9 = _ld_global_dsv4_rope_b16(
            rope_dim_ptr, idx9, page_block_size, stride_kv_block
        )
        b0 = v0 | (v1 << Uint32(16))
        b1 = v8 | (v9 << Uint32(16))
        acc_rope[0], acc_rope[1], acc_rope[2], acc_rope[3] = mma_m16n8k16_f32_bf16(
            acc_rope[0], acc_rope[1], acc_rope[2], acc_rope[3], a0, a1, a2, a3, b0, b1
        )
    return acc_rope


@cute.jit
def s6b_xv_rope_global_mg_dsv4(
    acc_rope0,
    acc_rope1,
    w_pre0,
    w_pre1,
    weight_smem_addr: Int32,
    kv_cache_u8: cute.Tensor,
    index_base_ptr: Int64,
    warp_id: Int32,
    lane: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
    valid_count: Int32,
    *,
    bi: cutlass.Constexpr,
    sm_p_stride: cutlass.Constexpr,
    hpb: cutlass.Constexpr,
    d_rope: cutlass.Constexpr,
    n_warps: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
):
    two = cutlass.const_expr(n_hg == 2)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    rope_dim_base = warp_id * Int32(d_rope // n_warps)
    dim_n = rope_dim_base + gid
    rope_dim_ptr = get_ptr_as_int64(
        kv_cache_u8,
        Int64(_DSV4_ROPE_GMEM_OFFSET) + Int64(dim_n) * Int64(2),
    )

    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)

    # W_FP8 is dead after XV-NoPE.  Synchronize its final readers, then stage
    # this warp's current weights into the same region for XV-RoPE.  This is the
    # native MG lifetime: no separate persistent sm_p_full allocation.
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=num_threads)
    warp_first_cand = warp_id * Int32(8)
    cand_e0 = warp_first_cand + tid * Int32(2)
    cand_e1 = cand_e0 + Int32(1)
    group_stride = Int32(sm_p_stride * hpb * 2)
    sm_p_g0_addr = weight_smem_addr
    sm_p_g1_addr = weight_smem_addr + group_stride
    st_shared_bf16_from_f32(
        sm_p_g0_addr + (gid * Int32(sm_p_stride) + cand_e0) * Int32(2), w_pre0[0]
    )
    st_shared_bf16_from_f32(
        sm_p_g0_addr + (gid * Int32(sm_p_stride) + cand_e1) * Int32(2), w_pre0[1]
    )
    st_shared_bf16_from_f32(
        sm_p_g0_addr + ((gid + Int32(8)) * Int32(sm_p_stride) + cand_e0) * Int32(2),
        w_pre0[2],
    )
    st_shared_bf16_from_f32(
        sm_p_g0_addr + ((gid + Int32(8)) * Int32(sm_p_stride) + cand_e1) * Int32(2),
        w_pre0[3],
    )
    if cutlass.const_expr(two):
        st_shared_bf16_from_f32(
            sm_p_g1_addr + (gid * Int32(sm_p_stride) + cand_e0) * Int32(2),
            w_pre1[0],
        )
        st_shared_bf16_from_f32(
            sm_p_g1_addr + (gid * Int32(sm_p_stride) + cand_e1) * Int32(2),
            w_pre1[1],
        )
        st_shared_bf16_from_f32(
            sm_p_g1_addr + ((gid + Int32(8)) * Int32(sm_p_stride) + cand_e0) * Int32(2),
            w_pre1[2],
        )
        st_shared_bf16_from_f32(
            sm_p_g1_addr + ((gid + Int32(8)) * Int32(sm_p_stride) + cand_e1) * Int32(2),
            w_pre1[3],
        )
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=num_threads)

    for ks in cutlass.range_constexpr(bi // 16):
        k_base = Int32(ks) * Int32(16)
        ent0 = k_base + tid * Int32(2)
        idx0 = _ld_valid_global_index_i32(index_base_ptr, ent0, valid_count)
        idx1 = _ld_valid_global_index_i32(index_base_ptr, ent0 + Int32(1), valid_count)
        idx8 = _ld_valid_global_index_i32(index_base_ptr, ent0 + Int32(8), valid_count)
        idx9 = _ld_valid_global_index_i32(index_base_ptr, ent0 + Int32(9), valid_count)
        v0 = _ld_global_dsv4_rope_b16(
            rope_dim_ptr, idx0, page_block_size, stride_kv_block
        )
        v1 = _ld_global_dsv4_rope_b16(
            rope_dim_ptr, idx1, page_block_size, stride_kv_block
        )
        v8 = _ld_global_dsv4_rope_b16(
            rope_dim_ptr, idx8, page_block_size, stride_kv_block
        )
        v9 = _ld_global_dsv4_rope_b16(
            rope_dim_ptr, idx9, page_block_size, stride_kv_block
        )
        b0 = v0 | (v1 << Uint32(16))
        b1 = v8 | (v9 << Uint32(16))

        a_byte = (a_row * Int32(sm_p_stride) + (k_base + a_col)) * Int32(2)
        a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(sm_p_g0_addr + a_byte)
        acc_rope0[0], acc_rope0[1], acc_rope0[2], acc_rope0[3] = mma_m16n8k16_f32_bf16(
            acc_rope0[0],
            acc_rope0[1],
            acc_rope0[2],
            acc_rope0[3],
            a00,
            a01,
            a02,
            a03,
            b0,
            b1,
        )
        if cutlass.const_expr(two):
            a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(sm_p_g1_addr + a_byte)
            acc_rope1[0], acc_rope1[1], acc_rope1[2], acc_rope1[3] = (
                mma_m16n8k16_f32_bf16(
                    acc_rope1[0],
                    acc_rope1[1],
                    acc_rope1[2],
                    acc_rope1[3],
                    a10,
                    a11,
                    a12,
                    a13,
                    b0,
                    b1,
                )
            )
    return acc_rope0, acc_rope1


@cute.jit
def s4_online_softmax_mg2(
    qk0,
    qk1,
    p0,
    p1,
    acc0,
    acc1,
    rope0,
    rope1,
    gs0,
    gs1,
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    rope0_frag: cute.Tensor,
    rope1_frag: cute.Tensor,
    gsum0_frag: cute.Tensor,
    gsum1_frag: cute.Tensor,
    gmax0_frag: cute.Tensor,
    gmax1_frag: cute.Tensor,
    reduce_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    tid_flat: Int32,
    *,
    n_v_chunks: cutlass.Constexpr,
    hpb: cutlass.Constexpr,
    n_warps: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    n_acc_tiles: cutlass.Constexpr,
    reduce_group_bytes: cutlass.Constexpr,
    reduce_sum_off: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """S4 online softmax with FlashInfer-style deferred row sums and single-barrier
    cross-warp max reduction. Every lane folds the per-warp maxes of its own
    head rows in exact ``w = 0..n_warps-1`` order directly into register-resident
    ``gmax*_frag``, eliminating the second S4 barrier and shared broadcast round
    trip while preserving bit-identical evaluation order."""
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    bar_kw = dict(barrier_id=barrier_id, number_of_threads=num_threads)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)

    lm00 = fmax_f32(qk0[0], qk0[1])
    if cutlass.const_expr(hi0):
        lm01 = fmax_f32(qk0[2], qk0[3])
    if cutlass.const_expr(two):
        lm10 = fmax_f32(qk1[0], qk1[1])
        lm11 = fmax_f32(qk1[2], qk1[3])
    lm00 = fmax_f32(lm00, cute.arch.shuffle_sync_bfly(lm00, offset=2))
    if cutlass.const_expr(hi0):
        lm01 = fmax_f32(lm01, cute.arch.shuffle_sync_bfly(lm01, offset=2))
    if cutlass.const_expr(two):
        lm10 = fmax_f32(lm10, cute.arch.shuffle_sync_bfly(lm10, offset=2))
        lm11 = fmax_f32(lm11, cute.arch.shuffle_sync_bfly(lm11, offset=2))
    lm00 = fmax_f32(lm00, cute.arch.shuffle_sync_bfly(lm00, offset=1))
    if cutlass.const_expr(hi0):
        lm01 = fmax_f32(lm01, cute.arch.shuffle_sync_bfly(lm01, offset=1))
    if cutlass.const_expr(two):
        lm10 = fmax_f32(lm10, cute.arch.shuffle_sync_bfly(lm10, offset=1))
        lm11 = fmax_f32(lm11, cute.arch.shuffle_sync_bfly(lm11, offset=1))

    reduce_warp_head_addr = reduce_addr + (warp_id * Int32(hpb) + gid) * Int32(4)
    if tid == Int32(0):
        st_shared_f32_offset(reduce_warp_head_addr, 0, lm00)
        if cutlass.const_expr(hi0):
            st_shared_f32_offset(reduce_warp_head_addr, 8 * 4, lm01)
        if cutlass.const_expr(two):
            st_shared_f32_offset(reduce_warp_head_addr, reduce_group_bytes, lm10)
            st_shared_f32_offset(
                reduce_warp_head_addr, reduce_group_bytes + 8 * 4, lm11
            )
    cute.arch.barrier(**bar_kw)

    reduce_lane_head_addr = reduce_addr + gid * Int32(4)
    if cutlass.const_expr(n_warps == _MATH_WARPS):
        # Each 4-lane quad (tid in 0..3) shares gid; split the 8 per-warp maxes
        # across the 4 lanes (2 LDS/head instead of 8) and butterfly-reduce.
        # IEEE-754 max.f32 is commutative/associative -> bit-identical bmax.
        half_warp_reduce_bytes = (_MATH_WARPS // 2) * hpb * 4
        w_addr = reduce_lane_head_addr + tid * Int32(hpb * 4)
        bmax00 = fmax_f32(
            ld_shared_f32_offset(w_addr, 0),
            ld_shared_f32_offset(w_addr, half_warp_reduce_bytes),
        )
        if cutlass.const_expr(hi0):
            bmax01 = fmax_f32(
                ld_shared_f32_offset(w_addr, 8 * 4),
                ld_shared_f32_offset(w_addr, half_warp_reduce_bytes + 8 * 4),
            )
        if cutlass.const_expr(two):
            bmax10 = fmax_f32(
                ld_shared_f32_offset(w_addr, reduce_group_bytes),
                ld_shared_f32_offset(
                    w_addr, reduce_group_bytes + half_warp_reduce_bytes
                ),
            )
            bmax11 = fmax_f32(
                ld_shared_f32_offset(w_addr, reduce_group_bytes + 8 * 4),
                ld_shared_f32_offset(
                    w_addr, reduce_group_bytes + half_warp_reduce_bytes + 8 * 4
                ),
            )
        bmax00 = fmax_f32(bmax00, cute.arch.shuffle_sync_bfly(bmax00, offset=2))
        if cutlass.const_expr(hi0):
            bmax01 = fmax_f32(bmax01, cute.arch.shuffle_sync_bfly(bmax01, offset=2))
        if cutlass.const_expr(two):
            bmax10 = fmax_f32(bmax10, cute.arch.shuffle_sync_bfly(bmax10, offset=2))
            bmax11 = fmax_f32(bmax11, cute.arch.shuffle_sync_bfly(bmax11, offset=2))
        bmax00 = fmax_f32(bmax00, cute.arch.shuffle_sync_bfly(bmax00, offset=1))
        if cutlass.const_expr(hi0):
            bmax01 = fmax_f32(bmax01, cute.arch.shuffle_sync_bfly(bmax01, offset=1))
        if cutlass.const_expr(two):
            bmax10 = fmax_f32(bmax10, cute.arch.shuffle_sync_bfly(bmax10, offset=1))
            bmax11 = fmax_f32(bmax11, cute.arch.shuffle_sync_bfly(bmax11, offset=1))
    else:
        bmax00 = Float32(-1e30)
        if cutlass.const_expr(hi0):
            bmax01 = Float32(-1e30)
        if cutlass.const_expr(two):
            bmax10 = Float32(-1e30)
            bmax11 = Float32(-1e30)
        for w in cutlass.range_constexpr(n_warps):
            w_off = w * hpb * 4
            bmax00 = fmax_f32(
                bmax00, ld_shared_f32_offset(reduce_lane_head_addr, w_off)
            )
            if cutlass.const_expr(hi0):
                bmax01 = fmax_f32(
                    bmax01, ld_shared_f32_offset(reduce_lane_head_addr, w_off + 8 * 4)
                )
            if cutlass.const_expr(two):
                bmax10 = fmax_f32(
                    bmax10,
                    ld_shared_f32_offset(
                        reduce_lane_head_addr, reduce_group_bytes + w_off
                    ),
                )
                bmax11 = fmax_f32(
                    bmax11,
                    ld_shared_f32_offset(
                        reduce_lane_head_addr, reduce_group_bytes + w_off + 8 * 4
                    ),
                )
    old_m00 = gmax0_frag[0]
    ngm00 = fmax_f32(old_m00, bmax00)
    alpha00 = _exp2_approx_ftz_f32(old_m00 - ngm00)
    gmax0_frag[0] = ngm00
    if cutlass.const_expr(hi0):
        old_m01 = gmax0_frag[1]
        ngm01 = fmax_f32(old_m01, bmax01)
        alpha01 = _exp2_approx_ftz_f32(old_m01 - ngm01)
        gmax0_frag[1] = ngm01
    if cutlass.const_expr(two):
        old_m10 = gmax1_frag[0]
        ngm10 = fmax_f32(old_m10, bmax10)
        alpha10 = _exp2_approx_ftz_f32(old_m10 - ngm10)
        gmax1_frag[0] = ngm10
        old_m11 = gmax1_frag[1]
        ngm11 = fmax_f32(old_m11, bmax11)
        alpha11 = _exp2_approx_ftz_f32(old_m11 - ngm11)
        gmax1_frag[1] = ngm11

    # Match FI's online-softmax fast path.  A row whose running maximum did
    # not change has alpha==1 exactly, so rescaling its persistent accumulators
    # is mathematically and numerically a no-op.  Write the persistent register
    # tensors inside the device branch, then rebuild the Python-list views
    # below.  Mutating a nested Python list in a dynamic CuTe branch does not
    # form loop-carried SSA results and the lowering silently dead-codes those
    # updates; register-tensor writes are represented explicitly through the
    # control-flow merge.
    if cutlass.const_expr(hi0):
        if fmin_f32(alpha00, alpha01) < Float32(1.0):
            for vc in cutlass.range_constexpr(n_acc_tiles):
                acc0_frag[vc * 4 + 0] = acc0_frag[vc * 4 + 0] * alpha00
                acc0_frag[vc * 4 + 1] = acc0_frag[vc * 4 + 1] * alpha00
                acc0_frag[vc * 4 + 2] = acc0_frag[vc * 4 + 2] * alpha01
                acc0_frag[vc * 4 + 3] = acc0_frag[vc * 4 + 3] * alpha01
            rope0_frag[0] = rope0_frag[0] * alpha00
            rope0_frag[1] = rope0_frag[1] * alpha00
            rope0_frag[2] = rope0_frag[2] * alpha01
            rope0_frag[3] = rope0_frag[3] * alpha01
            gsum0_frag[0] = gsum0_frag[0] * alpha00
            gsum0_frag[1] = gsum0_frag[1] * alpha01
    else:
        if alpha00 < Float32(1.0):
            for vc in cutlass.range_constexpr(n_acc_tiles):
                acc0_frag[vc * 4 + 0] = acc0_frag[vc * 4 + 0] * alpha00
                acc0_frag[vc * 4 + 1] = acc0_frag[vc * 4 + 1] * alpha00
            rope0_frag[0] = rope0_frag[0] * alpha00
            rope0_frag[1] = rope0_frag[1] * alpha00
            gsum0_frag[0] = gsum0_frag[0] * alpha00

    if cutlass.const_expr(two):
        if fmin_f32(alpha10, alpha11) < Float32(1.0):
            for vc in cutlass.range_constexpr(n_acc_tiles):
                acc1_frag[vc * 4 + 0] = acc1_frag[vc * 4 + 0] * alpha10
                acc1_frag[vc * 4 + 1] = acc1_frag[vc * 4 + 1] * alpha10
                acc1_frag[vc * 4 + 2] = acc1_frag[vc * 4 + 2] * alpha11
                acc1_frag[vc * 4 + 3] = acc1_frag[vc * 4 + 3] * alpha11
            rope1_frag[0] = rope1_frag[0] * alpha10
            rope1_frag[1] = rope1_frag[1] * alpha10
            rope1_frag[2] = rope1_frag[2] * alpha11
            rope1_frag[3] = rope1_frag[3] * alpha11
            gsum1_frag[0] = gsum1_frag[0] * alpha10
            gsum1_frag[1] = gsum1_frag[1] * alpha11

    if cutlass.const_expr(acc0 is not None):
        for vc in cutlass.range_constexpr(n_acc_tiles):
            acc0[vc][0] = acc0_frag[vc * 4 + 0]
            acc0[vc][1] = acc0_frag[vc * 4 + 1]
            acc0[vc][2] = acc0_frag[vc * 4 + 2]
            acc0[vc][3] = acc0_frag[vc * 4 + 3]
    rope0[0] = rope0_frag[0]
    rope0[1] = rope0_frag[1]
    rope0[2] = rope0_frag[2]
    rope0[3] = rope0_frag[3]
    gs0[0] = gsum0_frag[0]
    gs0[1] = gsum0_frag[1]
    if cutlass.const_expr(two):
        if cutlass.const_expr(acc1 is not None):
            for vc in cutlass.range_constexpr(n_acc_tiles):
                acc1[vc][0] = acc1_frag[vc * 4 + 0]
                acc1[vc][1] = acc1_frag[vc * 4 + 1]
                acc1[vc][2] = acc1_frag[vc * 4 + 2]
                acc1[vc][3] = acc1_frag[vc * 4 + 3]
        rope1[0] = rope1_frag[0]
        rope1[1] = rope1_frag[1]
        rope1[2] = rope1_frag[2]
        rope1[3] = rope1_frag[3]
        gs1[0] = gsum1_frag[0]
        gs1[1] = gsum1_frag[1]

    p0[0] = _exp2_approx_ftz_f32(qk0[0] - ngm00)
    p0[1] = _exp2_approx_ftz_f32(qk0[1] - ngm00)
    if cutlass.const_expr(hi0):
        p0[2] = _exp2_approx_ftz_f32(qk0[2] - ngm01)
        p0[3] = _exp2_approx_ftz_f32(qk0[3] - ngm01)
    else:
        p0[2] = Float32(0.0)
        p0[3] = Float32(0.0)
    if cutlass.const_expr(two):
        p1[0] = _exp2_approx_ftz_f32(qk1[0] - ngm10)
        p1[1] = _exp2_approx_ftz_f32(qk1[1] - ngm10)
        p1[2] = _exp2_approx_ftz_f32(qk1[2] - ngm11)
        p1[3] = _exp2_approx_ftz_f32(qk1[3] - ngm11)

    ls00 = p0[0] + p0[1]
    if cutlass.const_expr(hi0):
        ls01 = p0[2] + p0[3]
    if cutlass.const_expr(two):
        ls10 = p1[0] + p1[1]
        ls11 = p1[2] + p1[3]
    ls00 = ls00 + cute.arch.shuffle_sync_bfly(ls00, offset=2)
    if cutlass.const_expr(hi0):
        ls01 = ls01 + cute.arch.shuffle_sync_bfly(ls01, offset=2)
    if cutlass.const_expr(two):
        ls10 = ls10 + cute.arch.shuffle_sync_bfly(ls10, offset=2)
        ls11 = ls11 + cute.arch.shuffle_sync_bfly(ls11, offset=2)
    ls00 = ls00 + cute.arch.shuffle_sync_bfly(ls00, offset=1)
    if cutlass.const_expr(hi0):
        ls01 = ls01 + cute.arch.shuffle_sync_bfly(ls01, offset=1)
    if cutlass.const_expr(two):
        ls10 = ls10 + cute.arch.shuffle_sync_bfly(ls10, offset=1)
        ls11 = ls11 + cute.arch.shuffle_sync_bfly(ls11, offset=1)

    gs0[0] = gs0[0] + ls00
    if cutlass.const_expr(hi0):
        gs0[1] = gs0[1] + ls01
    if cutlass.const_expr(two):
        gs1[0] = gs1[0] + ls10
        gs1[1] = gs1[1] + ls11
    return (
        p0,
        p1,
        Float32(1.0),
        Float32(1.0),
        Float32(1.0),
        Float32(1.0),
    )


@cute.jit
def s4_finalize_row_sum_mg2(
    gs0,
    gs1,
    reduce0_sum_addr: Int32,
    reduce1_sum_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    tid_flat: Int32,
    *,
    hpb: cutlass.Constexpr,
    n_warps: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
    defer_quad_sum: cutlass.Constexpr = False,
):
    """Final cross-warp row-sum reduction for deferred MG softmax. Group-1
    statements gate inline behind ``const_expr(n_hg == 2)`` (n_hg==2 trace
    unchanged); n_hg==1 reduces only group 0 (tid_flat < hpb)."""
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    reduce_heads = cutlass.const_expr(n_hg * hpb if n_hg == 2 else valid_hpb)
    bar_kw = dict(barrier_id=barrier_id, number_of_threads=num_threads)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)

    if cutlass.const_expr(defer_quad_sum):
        gs0[0] = gs0[0] + cute.arch.shuffle_sync_bfly(gs0[0], offset=2)
        gs0[0] = gs0[0] + cute.arch.shuffle_sync_bfly(gs0[0], offset=1)
        if cutlass.const_expr(hi0):
            gs0[1] = gs0[1] + cute.arch.shuffle_sync_bfly(gs0[1], offset=2)
            gs0[1] = gs0[1] + cute.arch.shuffle_sync_bfly(gs0[1], offset=1)
        if cutlass.const_expr(two):
            gs1[0] = gs1[0] + cute.arch.shuffle_sync_bfly(gs1[0], offset=2)
            gs1[0] = gs1[0] + cute.arch.shuffle_sync_bfly(gs1[0], offset=1)
            gs1[1] = gs1[1] + cute.arch.shuffle_sync_bfly(gs1[1], offset=2)
            gs1[1] = gs1[1] + cute.arch.shuffle_sync_bfly(gs1[1], offset=1)

    # Persistent online-softmax max now stays in registers (gmax*_frag), so the
    # sum scratch is untouched during the tile loop and ready for direct writes.
    if tid == Int32(0):
        st_shared_f32(
            reduce0_sum_addr + (warp_id * Int32(hpb) + gid) * Int32(4), gs0[0]
        )
        if cutlass.const_expr(hi0):
            st_shared_f32(
                reduce0_sum_addr + (warp_id * Int32(hpb) + gid + Int32(8)) * Int32(4),
                gs0[1],
            )
        if cutlass.const_expr(two):
            st_shared_f32(
                reduce1_sum_addr + (warp_id * Int32(hpb) + gid) * Int32(4), gs1[0]
            )
            st_shared_f32(
                reduce1_sum_addr + (warp_id * Int32(hpb) + gid + Int32(8)) * Int32(4),
                gs1[1],
            )
    cute.arch.barrier(**bar_kw)

    if tid_flat < Int32(reduce_heads):
        if cutlass.const_expr(two):
            group = tid_flat // Int32(hpb)
            h = tid_flat - group * Int32(hpb)
        else:
            group = Int32(0)
            h = tid_flat
        rsum = reduce0_sum_addr
        if cutlass.const_expr(two):
            if group != Int32(0):
                rsum = reduce1_sum_addr
        total = Float32(0.0)
        for w in cutlass.range_constexpr(n_warps):
            total = total + ld_shared_f32(rsum + (Int32(w) * Int32(hpb) + h) * Int32(4))
        st_shared_f32(rsum + h * Int32(4), total)
    cute.arch.barrier(**bar_kw)

    gs0[0] = ld_shared_f32(reduce0_sum_addr + gid * Int32(4))
    if cutlass.const_expr(hi0):
        gs0[1] = ld_shared_f32(reduce0_sum_addr + (gid + Int32(8)) * Int32(4))
    if cutlass.const_expr(two):
        gs1[0] = ld_shared_f32(reduce1_sum_addr + gid * Int32(4))
        gs1[1] = ld_shared_f32(reduce1_sum_addr + (gid + Int32(8)) * Int32(4))
    return gs0, gs1


@cute.jit
def s6_xv_nope_mg_dsv4(
    w_pre0,
    w_pre1,
    acc0,
    acc1,
    kv_fp8_base_addr: Int32,
    kv_sc_base_addr: Int32,
    w_head_sc_view: cute.Tensor,
    w_fp8_base_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    tid_flat: Int32,
    index_base_ptr: Int64,
    tile_length: Int32,
    *,
    n_v_chunks: cutlass.Constexpr,
    v_chunk: cutlass.Constexpr,
    hpb: cutlass.Constexpr,
    bi: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,
    w_fp8_stride: cutlass.Constexpr,
    w_fp8_group_stride: cutlass.Constexpr,
    w_fp8_parity_stride: cutlass.Constexpr,
    n_warps: cutlass.Constexpr,
    scale_bytes_per_token: cutlass.Constexpr,
    nt_per_warp_xv: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    row_xor: cutlass.Constexpr = False,
):
    """FlashInfer-shaped DSV4 MG XV-NoPE for ``n_hg`` HPB head groups.

    V scales and V B operands are shared across the head groups. This fuses the
    decode-style S5/S6 calls used by the first correctness port while keeping the
    same DSV4 FP8 W-quantization math. Every group-1 statement gates inline behind
    ``const_expr(n_hg == 2)`` (n_hg==2 trace byte-identical); n_hg==1 elides the
    group-1 sm_p / W-quant stores + the second per-k XV MMA, so the per-CTA XV
    ldmatrix/mma count halves. The w_head_sc zero/scale loops span
    ``n_hg * n_v_chunks * hpb`` (one group's worth for n_hg==1).
    """
    two = cutlass.const_expr(n_hg == 2)
    bar_kw = dict(barrier_id=barrier_id, number_of_threads=num_threads)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    warp_first_cand = warp_id * Int32(8)
    cand_e0 = warp_first_cand + tid * Int32(2)
    i = tid_flat
    while i < Int32(n_hg * n_v_chunks * hpb):
        w_head_sc_view[i] = Float32(0.0)
        i += Int32(num_threads)
    # Zero masked V rows before MMA: a zero probability does not mask NaNs
    # copied from the unused page by the bulk gather.
    entry = tid_flat // Int32(4)
    if entry < Int32(bi):
        index = Int32(-1)
        if entry < tile_length:
            index = ld_global_nc_u32(index_base_ptr + Int64(entry) * Int64(4)).to(Int32)
        if index < Int32(0):
            for chunk in cutlass.range_constexpr(448 // 16):
                offset = (tid_flat % Int32(4)) * Int32(4) + Int32(chunk * 16)
                st_shared_u32(
                    kv_fp8_base_addr + entry * Int32(kv_smem_stride) + offset,
                    Uint32(0),
                )
    cute.arch.barrier(**bar_kw)

    w_head_sc_base = shared_ptr_to_u32(w_head_sc_view.iterator)
    w_head_sc_lane_base = w_head_sc_base + gid * Int32(4)
    # Match the native MG schedule: each lane owns the same two candidate
    # scales for both head groups, and those scales are reused by the absmax
    # pass and the W-quantization pass.  The dual-head-group trace keeps only
    # the four packed words live across the intervening barriers and expands
    # one scale pair at each use.  Keeping all 2*N_V_CHUNKS decoded Float32
    # values live makes CUTLASS 4.6 spill the H32 trace at the safe 232-register
    # math-warp limit.  The single-head-group trace retains the lower-work
    # decode-once schedule.
    vsc_cache0 = []
    vsc_cache1 = []
    vsc_e0_base = kv_sc_base_addr + cand_e0 * Int32(scale_bytes_per_token)
    # e0/e1 are adjacent scale rows (8 bytes each), and e0 is even, so one
    # aligned 16-byte load fetches both candidates exactly as FI's
    # ``ld.shared.v4.b32`` + ``prmt`` sequence does.
    sc0_lo, sc0_hi, sc1_lo, sc1_hi = ld_shared_v4_u32(vsc_e0_base)
    if cutlass.const_expr(n_hg == 1):
        for vc in cutlass.range_constexpr(n_v_chunks):
            if cutlass.const_expr(vc < 4):
                sc0_word = sc0_lo
                sc1_word = sc1_lo
                sc_byte = vc
            else:
                sc0_word = sc0_hi
                sc1_word = sc1_hi
                sc_byte = vc - 4
            selector = Int32(0x7770 + sc_byte)
            vsc_cache0.append(
                _ue8m0_zext_byte_to_fp32(byte_perm(sc0_word, Uint32(0), selector))
            )
            vsc_cache1.append(
                _ue8m0_zext_byte_to_fp32(byte_perm(sc1_word, Uint32(0), selector))
            )
    for vc in cutlass.range_constexpr(n_v_chunks):
        if cutlass.const_expr(n_hg == 2):
            if cutlass.const_expr(vc < 4):
                sc0_word = sc0_lo
                sc1_word = sc1_lo
                sc_byte = vc
            else:
                sc0_word = sc0_hi
                sc1_word = sc1_hi
                sc_byte = vc - 4
            selector = Int32(0x7770 + sc_byte)
            vsc0 = _ue8m0_zext_byte_to_fp32(byte_perm(sc0_word, Uint32(0), selector))
            vsc1 = _ue8m0_zext_byte_to_fp32(byte_perm(sc1_word, Uint32(0), selector))
        else:
            vsc0 = vsc_cache0[vc]
            vsc1 = vsc_cache1[vc]
        m00 = fmax_f32(w_pre0[0] * vsc0, w_pre0[1] * vsc1)
        m01 = fmax_f32(w_pre0[2] * vsc0, w_pre0[3] * vsc1)
        if cutlass.const_expr(two):
            m10 = fmax_f32(w_pre1[0] * vsc0, w_pre1[1] * vsc1)
            m11 = fmax_f32(w_pre1[2] * vsc0, w_pre1[3] * vsc1)
        atomic_max_shared_f32_offset(w_head_sc_lane_base, vc * hpb * 4, m00)
        atomic_max_shared_f32_offset(w_head_sc_lane_base, (vc * hpb + 8) * 4, m01)
        if cutlass.const_expr(two):
            atomic_max_shared_f32_offset(
                w_head_sc_lane_base,
                (n_v_chunks * hpb + vc * hpb) * 4,
                m10,
            )
            atomic_max_shared_f32_offset(
                w_head_sc_lane_base,
                (n_v_chunks * hpb + vc * hpb + 8) * 4,
                m11,
            )
    cute.arch.barrier(**bar_kw)

    i = tid_flat
    while i < Int32(n_hg * n_v_chunks * hpb):
        w_head_sc_view[i] = fmax_f32(w_head_sc_view[i], Float32(1e-10)) * Float32(
            1.0 / 448.0
        )
        i += Int32(num_threads)
    cute.arch.barrier(**bar_kw)

    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    # ldmatrix A-operand load row. FI applies the SAME row^(row>>3) swizzle on the
    # load (ldmatrix_load_A_fp8_layout<ROW_XOR>, ldmatrix_sm120.cuh:79-86) so it is
    # symmetric with the store -> numerically identity. const_expr(row_xor=False)
    # leaves a_row_eff == a_row (load address arithmetic textually unchanged).
    if cutlass.const_expr(row_xor):
        a_row_eff = _wfp8_row_xor(a_row)
    else:
        a_row_eff = a_row
    a_col = (lane >> Int32(4)) * Int32(16)
    for vc in cutlass.range_constexpr(n_v_chunks):
        w_fp8_parity_addr = w_fp8_base_addr + Int32(vc & 1) * Int32(w_fp8_parity_stride)
        w_fp8_g0 = w_fp8_parity_addr
        w_fp8_g1 = w_fp8_parity_addr + Int32(w_fp8_group_stride)

        sc00 = ld_shared_f32_offset(w_head_sc_lane_base, vc * hpb * 4)
        sc01 = ld_shared_f32_offset(w_head_sc_lane_base, (vc * hpb + 8) * 4)
        if cutlass.const_expr(two):
            sc10 = ld_shared_f32_offset(
                w_head_sc_lane_base,
                (n_v_chunks * hpb + vc * hpb) * 4,
            )
            sc11 = ld_shared_f32_offset(
                w_head_sc_lane_base,
                (n_v_chunks * hpb + vc * hpb + 8) * 4,
            )
        si00 = rcp_approx_ftz(sc00)
        si01 = rcp_approx_ftz(sc01)
        if cutlass.const_expr(two):
            si10 = rcp_approx_ftz(sc10)
            si11 = rcp_approx_ftz(sc11)

        if cutlass.const_expr(n_hg == 2):
            if cutlass.const_expr(vc < 4):
                sc0_word = sc0_lo
                sc1_word = sc1_lo
                sc_byte = vc
            else:
                sc0_word = sc0_hi
                sc1_word = sc1_hi
                sc_byte = vc - 4
            selector = Int32(0x7770 + sc_byte)
            vsc0 = _ue8m0_zext_byte_to_fp32(byte_perm(sc0_word, Uint32(0), selector))
            vsc1 = _ue8m0_zext_byte_to_fp32(byte_perm(sc1_word, Uint32(0), selector))
        else:
            vsc0 = vsc_cache0[vc]
            vsc1 = vsc_cache1[vc]

        # W (A-operand) store rows. FI stores at wrow0=gid, wrow1=gid+8 and, for
        # the dual pbs_extra==2 path, applies the bank-conflict swizzle row^(row>>3)
        # (prefill_kernel.cuh:1258-1262). const_expr(row_xor=False) -> r0/r8 are the
        # literal gid / gid+8, so the no-rowxor store address arithmetic is
        # textually identical to today (byte-identical PTX). Columns (cand_e0/e1)
        # are NEVER swizzled.
        if cutlass.const_expr(row_xor):
            r0 = _wfp8_row_xor(gid)
            r8 = _wfp8_row_xor(gid + Int32(8))
        else:
            r0 = gid
            r8 = gid + Int32(8)

        quantize_scaled_store_shared_v2_e4m3(
            w_fp8_g0 + r0 * Int32(w_fp8_stride) + cand_e0,
            w_pre0[0] * vsc0,
            w_pre0[1] * vsc1,
            si00,
        )
        quantize_scaled_store_shared_v2_e4m3(
            w_fp8_g0 + r8 * Int32(w_fp8_stride) + cand_e0,
            w_pre0[2] * vsc0,
            w_pre0[3] * vsc1,
            si01,
        )
        if cutlass.const_expr(two):
            quantize_scaled_store_shared_v2_e4m3(
                w_fp8_g1 + r0 * Int32(w_fp8_stride) + cand_e0,
                w_pre1[0] * vsc0,
                w_pre1[1] * vsc1,
                si10,
            )
            quantize_scaled_store_shared_v2_e4m3(
                w_fp8_g1 + r8 * Int32(w_fp8_stride) + cand_e0,
                w_pre1[2] * vsc0,
                w_pre1[3] * vsc1,
                si11,
            )
        cute.arch.barrier(**bar_kw)

        for nt in cutlass.range_constexpr(nt_per_warp_xv):
            at = vc * nt_per_warp_xv + nt
            dim = Int32(vc) * Int32(v_chunk) + (
                Int32(nt) * Int32(n_warps) + warp_id
            ) * Int32(8)
            xv00 = Float32(0.0)
            xv01 = Float32(0.0)
            xv02 = Float32(0.0)
            xv03 = Float32(0.0)
            if cutlass.const_expr(two):
                xv10 = Float32(0.0)
                xv11 = Float32(0.0)
                xv12 = Float32(0.0)
                xv13 = Float32(0.0)
            for kstep in cutlass.range_constexpr(bi // 32):
                ko = Int32(kstep) * Int32(32)
                b0, b1 = _d2_load_b_fp8(
                    kv_fp8_base_addr, ko, dim, lane, kv_smem_stride=kv_smem_stride
                )
                a_addr0 = w_fp8_g0 + a_row_eff * Int32(w_fp8_stride) + ko + a_col
                a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(a_addr0)
                xv00, xv01, xv02, xv03 = mma_m16n8k32_f32_e4m3(
                    xv00, xv01, xv02, xv03, a00, a01, a02, a03, b0, b1
                )
                if cutlass.const_expr(two):
                    a_addr1 = w_fp8_g1 + a_row_eff * Int32(w_fp8_stride) + ko + a_col
                    a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(a_addr1)
                    xv10, xv11, xv12, xv13 = mma_m16n8k32_f32_e4m3(
                        xv10, xv11, xv12, xv13, a10, a11, a12, a13, b0, b1
                    )

            acc0[at][0] = acc0[at][0] + xv00 * sc00
            acc0[at][1] = acc0[at][1] + xv01 * sc00
            acc0[at][2] = acc0[at][2] + xv02 * sc01
            acc0[at][3] = acc0[at][3] + xv03 * sc01
            if cutlass.const_expr(two):
                acc1[at][0] = acc1[at][0] + xv10 * sc10
                acc1[at][1] = acc1[at][1] + xv11 * sc10
                acc1[at][2] = acc1[at][2] + xv12 * sc11
                acc1[at][3] = acc1[at][3] + xv13 * sc11
    return acc0, acc1


@cute.jit
def _reduce_8warp_bf16x2_scaled(addr: Int32) -> Uint32:
    """Reduce 8 per-warp packed BF16x2 maxima (32 B), clamp to >= 1e-30, and divide by 2^15.

    In BF16, clamping both lanes to ``0x0DA3`` (~1.004e-30, exponent 27) guarantees
    that subtracting ``0x07800780`` (15 from each lane's 8-bit exponent) performs an
    exact ``* (1/32768)`` with zero cross-lane borrow and zero floating-point ops.
    """
    w0, w1, w2, w3 = ld_shared_v4_u32(addr)
    w4, w5, w6, w7 = ld_shared_v4_u32(addr + Int32(16))
    m0 = bfloat2_hmax2(bfloat2_hmax2(w0, w1), bfloat2_hmax2(w2, w3))
    m1 = bfloat2_hmax2(bfloat2_hmax2(w4, w5), bfloat2_hmax2(w6, w7))
    m = bfloat2_hmax2(bfloat2_hmax2(m0, m1), Uint32(0x0DA30DA3))
    return m - Uint32(0x07800780)


@cute.jit
def s0_quantize_q_to_smem_glm_next_mg(
    q_token: cute.Tensor,
    q_fp8_g0_addr: Int32,
    q_fp8_g1_addr: Int32,
    q_sc_g0_view: cute.Tensor,
    q_sc_g1_view: cute.Tensor,
    head_base: Int32,
    valid_hpb: Int32,
    sm_scale_log2: Float32,
    tid: Int32,
    *,
    quant_tile: cutlass.Constexpr,
    num_scales: cutlass.Constexpr,
    hpb: cutlass.Constexpr,
    q_nope_stride: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
):
    """Vectorized streaming (.cs) Q-NoPE E4M3 quantization for GLM_NEXT (d_rope==0).

    Uses 128-bit streaming global loads and 8-lane warp shuffle reductions with
    zero shared-memory atomics, staging all ``n_hg`` head groups before one barrier.
    """
    vecs_per_lane = quant_tile // 64
    total_slots = n_hg * hpb * num_scales
    subgroups = num_threads // 8
    iters = (total_slots + subgroups - 1) // subgroups
    lane8 = tid & Int32(7)
    sub = tid >> Int32(3)

    q_words = []
    for it in cutlass.range_constexpr(iters):
        slot = sub + Int32(it * subgroups)
        g = slot // Int32(hpb * num_scales)
        rem = slot - g * Int32(hpb * num_scales)
        h = rem // Int32(num_scales)
        blk = rem - h * Int32(num_scales)
        for v in cutlass.range_constexpr(vecs_per_lane):
            d = blk * Int32(quant_tile) + Int32(v * 64) + lane8 * Int32(8)
            w0, w1, w2, w3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            if slot < Int32(total_slots):
                in_head = True if cutlass.const_expr(n_hg == 2) else (h < valid_hpb)
                if in_head:
                    q_off = cute.crd2idx(
                        (head_base + g * Int32(hpb) + h, d), q_token.layout
                    )
                    w0, w1, w2, w3 = ld_global_cs_v4_u32(
                        get_ptr_as_int64(q_token, q_off)
                    )
            q_words.append((w0, w1, w2, w3))

    for it in cutlass.range_constexpr(iters):
        slot = sub + Int32(it * subgroups)
        g = slot // Int32(hpb * num_scales)
        rem = slot - g * Int32(hpb * num_scales)
        h = rem // Int32(num_scales)
        blk = rem - h * Int32(num_scales)
        vals = []
        amax = Float32(0.0)
        for v in cutlass.range_constexpr(vecs_per_lane):
            w0, w1, w2, w3 = q_words[it * vecs_per_lane + v]
            for w in (w0, w1, w2, w3):
                lo = _u32_to_f32(w << Uint32(16))
                hi = _u32_to_f32(w & Uint32(0xFFFF0000))
                vals.append(lo)
                vals.append(hi)
                amax = fmax_f32(amax, fabs_f32(lo))
                amax = fmax_f32(amax, fabs_f32(hi))
        for offset in (1, 2, 4):
            amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=offset))
        raw = fmax_f32(amax, Float32(1e-4)) * Float32(1.0 / 448.0)
        if slot < Int32(total_slots) and lane8 == Int32(0):
            scaled_qsc = raw * sm_scale_log2
            if cutlass.const_expr(n_hg == 2):
                if g == Int32(0):
                    q_sc_g0_view[rem] = scaled_qsc
                else:
                    q_sc_g1_view[rem] = scaled_qsc
            else:
                q_sc_g0_view[rem] = scaled_qsc
        inv_scale = rcp_approx_ftz(raw)
        dst_base = q_fp8_g0_addr
        if cutlass.const_expr(n_hg == 2):
            if g != Int32(0):
                dst_base = q_fp8_g1_addr
        for v in cutlass.range_constexpr(vecs_per_lane):
            packed = []
            for pair in cutlass.range_constexpr(4):
                x0 = vals[v * 8 + pair * 2] * inv_scale
                x1 = vals[v * 8 + pair * 2 + 1] * inv_scale
                packed.append(_cvt_f32x2_to_e4m3x2(x0, x1))
            b0 = packed[0] | (packed[1] << Uint32(16))
            b1 = packed[2] | (packed[3] << Uint32(16))
            if slot < Int32(total_slots):
                d = blk * Int32(quant_tile) + Int32(v * 64) + lane8 * Int32(8)
                out_addr = dst_base + h * Int32(q_nope_stride) + d
                st_shared_u32(out_addr, b0)
                st_shared_u32(out_addr + Int32(4), b1)
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=num_threads)


@cute.jit
def _s1_qk_nope_glm_next_mg2_pipelined(
    q_fp8_g0_addr: Int32,
    q_fp8_g1_addr: Int32,
    kv_fp8_base_addr: Int32,
    qsc00_all,
    qsc01_all,
    qsc10_all,
    qsc11_all,
    warp_first_cand: Int32,
    lane: Int32,
    *,
    num_scales: cutlass.Constexpr,
    quant_tile: cutlass.Constexpr,
    q_nope_stride: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """Pipelined FP8 QK-NoPE for GLM_NEXT (512 E4M3 + 4 inline FP32 scales).

    Consumes register-resident Q block scales (loaded once before the tile loop),
    loads per-candidate inline K/V scales with 128-bit shared loads, pipelines
    ``ldmatrix`` across all 16 k32 steps so group-1 and next-step fragment loads
    overlap with FP8 MMA execution, and returns raw Uint32 K/V scale words for
    mask-and-reuse in XV-NoPE.
    """
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    tid4 = lane & Int32(3)
    glm_c0 = warp_first_cand + tid4 * Int32(2)
    glm_c1 = glm_c0 + Int32(1)
    glm_scale_base = Int32(num_scales * quant_tile)

    k0u0, k0u1, k0u2, k0u3 = ld_shared_v4_u32(
        kv_fp8_base_addr + glm_c0 * Int32(kv_smem_stride) + glm_scale_base
    )
    k1u0, k1u1, k1u2, k1u3 = ld_shared_v4_u32(
        kv_fp8_base_addr + glm_c1 * Int32(kv_smem_stride) + glm_scale_base
    )
    ks0_all = (
        _u32_to_f32(k0u0),
        _u32_to_f32(k0u1),
        _u32_to_f32(k0u2),
        _u32_to_f32(k0u3),
    )
    ks1_all = (
        _u32_to_f32(k1u0),
        _u32_to_f32(k1u1),
        _u32_to_f32(k1u2),
        _u32_to_f32(k1u3),
    )

    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(16)
    b_row = lane & Int32(7)
    b_col = ((lane >> Int32(3)) & Int32(1)) * Int32(16)
    kv_cand_base = (warp_first_cand + b_row) * Int32(kv_smem_stride) + b_col
    q_row_off = a_row * Int32(q_nope_stride) + a_col

    k_steps_per_blk = quant_tile // 32
    total_k_steps = num_scales * k_steps_per_blk

    b0_cur, b1_cur = ldmatrix_m8n8x2_b16(kv_fp8_base_addr + kv_cand_base)
    a00_cur, a01_cur, a02_cur, a03_cur = ldmatrix_m8n8x4_b16(q_fp8_g0_addr + q_row_off)

    qk00, qk01, qk02, qk03 = (
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
    )
    qk10, qk11, qk12, qk13 = (
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
    )

    for blk in cutlass.range_constexpr(num_scales):
        t00, t01, t02, t03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        t10, t11, t12, t13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        for ks in cutlass.range_constexpr(k_steps_per_blk):
            step = blk * k_steps_per_blk + ks
            ko = Int32(step * 32)
            if cutlass.const_expr(two):
                a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(q_fp8_g1_addr + q_row_off + ko)
            t00, t01, t02, t03 = mma_m16n8k32_f32_e4m3(
                t00,
                t01,
                t02,
                t03,
                a00_cur,
                a01_cur,
                a02_cur,
                a03_cur,
                b0_cur,
                b1_cur,
            )
            if cutlass.const_expr(step + 1 < total_k_steps):
                ko_nxt = Int32((step + 1) * 32)
                b0_nxt, b1_nxt = ldmatrix_m8n8x2_b16(
                    kv_fp8_base_addr + kv_cand_base + ko_nxt
                )
                a00_nxt, a01_nxt, a02_nxt, a03_nxt = ldmatrix_m8n8x4_b16(
                    q_fp8_g0_addr + q_row_off + ko_nxt
                )
            if cutlass.const_expr(two):
                t10, t11, t12, t13 = mma_m16n8k32_f32_e4m3(
                    t10,
                    t11,
                    t12,
                    t13,
                    a10,
                    a11,
                    a12,
                    a13,
                    b0_cur,
                    b1_cur,
                )
            if cutlass.const_expr(step + 1 < total_k_steps):
                b0_cur, b1_cur = b0_nxt, b1_nxt
                a00_cur, a01_cur, a02_cur, a03_cur = (
                    a00_nxt,
                    a01_nxt,
                    a02_nxt,
                    a03_nxt,
                )
        ks0 = ks0_all[blk]
        ks1 = ks1_all[blk]
        if cutlass.const_expr(blk == 0):
            qk00 = t00 * (ks0 * qsc00_all[blk])
            qk01 = t01 * (ks1 * qsc00_all[blk])
            if cutlass.const_expr(hi0):
                qk02 = t02 * (ks0 * qsc01_all[blk])
                qk03 = t03 * (ks1 * qsc01_all[blk])
            if cutlass.const_expr(two):
                qk10 = t10 * (ks0 * qsc10_all[blk])
                qk11 = t11 * (ks1 * qsc10_all[blk])
                qk12 = t12 * (ks0 * qsc11_all[blk])
                qk13 = t13 * (ks1 * qsc11_all[blk])
        else:
            qk00 = qk00 + t00 * (ks0 * qsc00_all[blk])
            qk01 = qk01 + t01 * (ks1 * qsc00_all[blk])
            if cutlass.const_expr(hi0):
                qk02 = qk02 + t02 * (ks0 * qsc01_all[blk])
                qk03 = qk03 + t03 * (ks1 * qsc01_all[blk])
            if cutlass.const_expr(two):
                qk10 = qk10 + t10 * (ks0 * qsc10_all[blk])
                qk11 = qk11 + t11 * (ks1 * qsc10_all[blk])
                qk12 = qk12 + t12 * (ks0 * qsc11_all[blk])
                qk13 = qk13 + t13 * (ks1 * qsc11_all[blk])
    return (
        qk00,
        qk01,
        qk02,
        qk03,
        qk10,
        qk11,
        qk12,
        qk13,
        k0u0,
        k0u1,
        k0u2,
        k0u3,
        k1u0,
        k1u1,
        k1u2,
        k1u3,
    )


@cute.jit
def _s3_mask_glm_next_mg2_prefetched(
    qk00: Float32,
    qk01: Float32,
    qk02: Float32,
    qk03: Float32,
    qk10: Float32,
    qk11: Float32,
    qk12: Float32,
    qk13: Float32,
    k0u0: Uint32,
    k0u1: Uint32,
    k0u2: Uint32,
    k0u3: Uint32,
    k1u0: Uint32,
    k1u1: Uint32,
    k1u2: Uint32,
    k1u3: Uint32,
    idx0: Int32,
    idx1: Int32,
    kv_fp8_b: Int32,
    warp_first_cand: Int32,
    sm_scale_log2: Float32,
    lane: Int32,
    *,
    kv_smem_stride: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
    skip_scale: cutlass.Constexpr = False,
):
    """Mask QK scores, bitwise-zero hoisted K/V scales, and clear invalid KV rows.

    Uses pre-fetched candidate indices (``< 0`` when out-of-range or masked) so
    the global index loads overlap with prior PV/QK work. Zeroing ``k*u*`` via
    bitmask prevents non-finite values in unselected records from leaking into
    hoisted V scales.
    """
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    gid = lane >> Int32(2)
    tid4 = lane & Int32(3)
    c0 = warp_first_cand + tid4 * Int32(2)
    c1 = c0 + Int32(1)
    words_per_row = kv_smem_stride // 4

    # All warp lanes must finish QK LDSM reads of kv_fp8_b before any lane
    # overwrites an invalid candidate row in-place.
    cute.arch.sync_warp()
    m0 = Uint32(0xFFFFFFFF)
    if idx0 < Int32(0):
        qk00 = Float32(-1.0e30)
        if cutlass.const_expr(hi0):
            qk02 = Float32(-1.0e30)
        if cutlass.const_expr(two):
            qk10 = Float32(-1.0e30)
            qk12 = Float32(-1.0e30)
        m0 = Uint32(0)
        row0_dst = kv_fp8_b + c0 * Int32(kv_smem_stride)
        w = gid
        while w < Int32(words_per_row):
            st_shared_u32(row0_dst + w * Int32(4), Uint32(0))
            w += Int32(8)
    m1 = Uint32(0xFFFFFFFF)
    if idx1 < Int32(0):
        qk01 = Float32(-1.0e30)
        if cutlass.const_expr(hi0):
            qk03 = Float32(-1.0e30)
        if cutlass.const_expr(two):
            qk11 = Float32(-1.0e30)
            qk13 = Float32(-1.0e30)
        m1 = Uint32(0)
        row1_dst = kv_fp8_b + c1 * Int32(kv_smem_stride)
        w = gid
        while w < Int32(words_per_row):
            st_shared_u32(row1_dst + w * Int32(4), Uint32(0))
            w += Int32(8)

    if cutlass.const_expr(not skip_scale):
        qk00 = qk00 * sm_scale_log2
        qk01 = qk01 * sm_scale_log2
        if cutlass.const_expr(hi0):
            qk02 = qk02 * sm_scale_log2
            qk03 = qk03 * sm_scale_log2
        if cutlass.const_expr(two):
            qk10 = qk10 * sm_scale_log2
            qk11 = qk11 * sm_scale_log2
            qk12 = qk12 * sm_scale_log2
            qk13 = qk13 * sm_scale_log2

    return (
        qk00,
        qk01,
        qk02,
        qk03,
        qk10,
        qk11,
        qk12,
        qk13,
        _u32_to_f32(k0u0 & m0),
        _u32_to_f32(k0u1 & m0),
        _u32_to_f32(k0u2 & m0),
        _u32_to_f32(k0u3 & m0),
        _u32_to_f32(k1u0 & m1),
        _u32_to_f32(k1u1 & m1),
        _u32_to_f32(k1u2 & m1),
        _u32_to_f32(k1u3 & m1),
    )


@cute.jit
def _s4_store_warp_max_glm_next_mg2(
    qk00: Float32,
    qk01: Float32,
    qk02: Float32,
    qk03: Float32,
    qk10: Float32,
    qk11: Float32,
    qk12: Float32,
    qk13: Float32,
    reduce_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    hpb: cutlass.Constexpr,
    reduce_group_bytes: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """Reduce per-warp score maxima across each 4-lane quad and store to ``reduce_addr``."""
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    gid = lane >> Int32(2)
    tid4 = lane & Int32(3)

    lm00 = fmax_f32(qk00, qk01)
    lm00 = fmax_f32(lm00, cute.arch.shuffle_sync_bfly(lm00, offset=2))
    lm00 = fmax_f32(lm00, cute.arch.shuffle_sync_bfly(lm00, offset=1))
    if cutlass.const_expr(hi0):
        lm01 = fmax_f32(qk02, qk03)
        lm01 = fmax_f32(lm01, cute.arch.shuffle_sync_bfly(lm01, offset=2))
        lm01 = fmax_f32(lm01, cute.arch.shuffle_sync_bfly(lm01, offset=1))
    if cutlass.const_expr(two):
        lm10 = fmax_f32(qk10, qk11)
        lm11 = fmax_f32(qk12, qk13)
        lm10 = fmax_f32(lm10, cute.arch.shuffle_sync_bfly(lm10, offset=2))
        lm11 = fmax_f32(lm11, cute.arch.shuffle_sync_bfly(lm11, offset=2))
        lm10 = fmax_f32(lm10, cute.arch.shuffle_sync_bfly(lm10, offset=1))
        lm11 = fmax_f32(lm11, cute.arch.shuffle_sync_bfly(lm11, offset=1))

    reduce_warp_head_addr = reduce_addr + (warp_id * Int32(hpb) + gid) * Int32(4)
    if tid4 == Int32(0):
        st_shared_f32_offset(reduce_warp_head_addr, 0, lm00)
        if cutlass.const_expr(hi0):
            st_shared_f32_offset(reduce_warp_head_addr, 8 * 4, lm01)
        if cutlass.const_expr(two):
            st_shared_f32_offset(reduce_warp_head_addr, reduce_group_bytes, lm10)
            st_shared_f32_offset(
                reduce_warp_head_addr, reduce_group_bytes + 8 * 4, lm11
            )


@cute.jit
def _s4_reduce_bmax_alpha_glm_next_mg2(
    gmax0_frag: cute.Tensor,
    gmax1_frag: cute.Tensor,
    gsum0_frag: cute.Tensor,
    gsum1_frag: cute.Tensor,
    reduce_addr: Int32,
    lane: Int32,
    *,
    hpb: cutlass.Constexpr,
    reduce_group_bytes: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """Reduce 8 per-warp maxima into ``gmax*_frag``, rescale ``gsum*_frag``, and return ``(ngm*, alpha*)``."""
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    gid = lane >> Int32(2)
    tid4 = lane & Int32(3)

    half_warp_reduce_bytes = (_MATH_WARPS // 2) * hpb * 4
    w_addr = reduce_addr + (tid4 * Int32(hpb) + gid) * Int32(4)
    bmax00 = fmax_f32(
        ld_shared_f32_offset(w_addr, 0),
        ld_shared_f32_offset(w_addr, half_warp_reduce_bytes),
    )
    bmax00 = fmax_f32(bmax00, cute.arch.shuffle_sync_bfly(bmax00, offset=2))
    bmax00 = fmax_f32(bmax00, cute.arch.shuffle_sync_bfly(bmax00, offset=1))

    old_m00 = gmax0_frag[0]
    ngm00 = fmax_f32(old_m00, bmax00)
    gmax0_frag[0] = ngm00
    alpha00 = _exp2_approx_ftz_f32(old_m00 - ngm00)
    gsum0_frag[0] = gsum0_frag[0] * alpha00

    ngm01 = Float32(-1.0e30)
    alpha01 = Float32(1.0)
    if cutlass.const_expr(hi0):
        bmax01 = fmax_f32(
            ld_shared_f32_offset(w_addr, 8 * 4),
            ld_shared_f32_offset(w_addr, half_warp_reduce_bytes + 8 * 4),
        )
        bmax01 = fmax_f32(bmax01, cute.arch.shuffle_sync_bfly(bmax01, offset=2))
        bmax01 = fmax_f32(bmax01, cute.arch.shuffle_sync_bfly(bmax01, offset=1))
        old_m01 = gmax0_frag[1]
        ngm01 = fmax_f32(old_m01, bmax01)
        gmax0_frag[1] = ngm01
        alpha01 = _exp2_approx_ftz_f32(old_m01 - ngm01)
        gsum0_frag[1] = gsum0_frag[1] * alpha01

    ngm10 = Float32(-1.0e30)
    ngm11 = Float32(-1.0e30)
    alpha10 = Float32(1.0)
    alpha11 = Float32(1.0)
    if cutlass.const_expr(two):
        bmax10 = fmax_f32(
            ld_shared_f32_offset(w_addr, reduce_group_bytes),
            ld_shared_f32_offset(w_addr, reduce_group_bytes + half_warp_reduce_bytes),
        )
        bmax11 = fmax_f32(
            ld_shared_f32_offset(w_addr, reduce_group_bytes + 8 * 4),
            ld_shared_f32_offset(
                w_addr, reduce_group_bytes + half_warp_reduce_bytes + 8 * 4
            ),
        )
        bmax10 = fmax_f32(bmax10, cute.arch.shuffle_sync_bfly(bmax10, offset=2))
        bmax11 = fmax_f32(bmax11, cute.arch.shuffle_sync_bfly(bmax11, offset=2))
        bmax10 = fmax_f32(bmax10, cute.arch.shuffle_sync_bfly(bmax10, offset=1))
        bmax11 = fmax_f32(bmax11, cute.arch.shuffle_sync_bfly(bmax11, offset=1))
        old_m10 = gmax1_frag[0]
        ngm10 = fmax_f32(old_m10, bmax10)
        gmax1_frag[0] = ngm10
        old_m11 = gmax1_frag[1]
        ngm11 = fmax_f32(old_m11, bmax11)
        gmax1_frag[1] = ngm11
        alpha10 = _exp2_approx_ftz_f32(old_m10 - ngm10)
        alpha11 = _exp2_approx_ftz_f32(old_m11 - ngm11)
        gsum1_frag[0] = gsum1_frag[0] * alpha10
        gsum1_frag[1] = gsum1_frag[1] * alpha11

    return ngm00, ngm01, ngm10, ngm11, alpha00, alpha01, alpha10, alpha11


@cute.jit
def _s6b_reduce_wsc_glm_next_mg2(
    w_head_sc_base: Int32,
    gid: Int32,
    tid4: Int32,
    *,
    sc_g1_bytes: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """Reduce 8 per-warp packed BF16x2 absmaxes per lane and compute reciprocal scales."""
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    my_vc_addr = w_head_sc_base + (tid4 * Int32(8) + (gid ^ tid4)) * Int32(32)
    my_sc0_pk = _reduce_8warp_bf16x2_scaled(my_vc_addr)
    my_i00 = rcp_approx_ftz(_u32_to_f32(my_sc0_pk << Uint32(16)))
    my_i01 = Float32(0.0)
    if cutlass.const_expr(hi0):
        my_i01 = rcp_approx_ftz(_u32_to_f32(my_sc0_pk & Uint32(0xFFFF0000)))
    my_sc1_pk = Uint32(0)
    my_i10 = Float32(0.0)
    my_i11 = Float32(0.0)
    if cutlass.const_expr(two):
        my_sc1_pk = _reduce_8warp_bf16x2_scaled(my_vc_addr + Int32(sc_g1_bytes))
        my_i10 = rcp_approx_ftz(_u32_to_f32(my_sc1_pk << Uint32(16)))
        my_i11 = rcp_approx_ftz(_u32_to_f32(my_sc1_pk & Uint32(0xFFFF0000)))
    return my_sc0_pk, my_sc1_pk, my_i00, my_i01, my_i10, my_i11


@cute.jit
def _store_w16_slot_glm_next_mg2(
    w_fp8_addr: Int32,
    row0_off: Int32,
    row1_off: Int32,
    w00: Uint32,
    w01: Uint32,
    w10: Uint32,
    w11: Uint32,
    *,
    slot: cutlass.Constexpr,
    w16_group: cutlass.Constexpr,
    w16_vc: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """Store one V-chunk's packed FP16x2 weights into slot ``slot`` of ``w_fp8``."""
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    g0_base = w_fp8_addr + Int32(slot * w16_vc)
    st_shared_u32(g0_base + row0_off, w00)
    if cutlass.const_expr(hi0):
        st_shared_u32(g0_base + row1_off, w01)
    if cutlass.const_expr(two):
        g1_base = g0_base + Int32(w16_group)
        st_shared_u32(g1_base + row0_off, w10)
        st_shared_u32(g1_base + row1_off, w11)


@cute.jit
def _pv_accum_vc_glm_next_mg2(
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    xv0_0_0: Float32,
    xv0_0_1: Float32,
    xv0_0_2: Float32,
    xv0_0_3: Float32,
    xv0_1_0: Float32,
    xv0_1_1: Float32,
    xv0_1_2: Float32,
    xv0_1_3: Float32,
    xv1_0_0: Float32,
    xv1_0_1: Float32,
    xv1_0_2: Float32,
    xv1_0_3: Float32,
    xv1_1_0: Float32,
    xv1_1_1: Float32,
    xv1_1_2: Float32,
    xv1_1_3: Float32,
    sc0_pk: Uint32,
    sc1_pk: Uint32,
    *,
    vc: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """Unpack per-head BF16x2 scales for ``vc`` and accumulate XV tiles into ``acc*_frag``."""
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    at0 = vc * 2
    at1 = vc * 2 + 1
    sc00 = _u32_to_f32(sc0_pk << Uint32(16))
    acc0_frag[at0 * 4 + 0] = acc0_frag[at0 * 4 + 0] + xv0_0_0 * sc00
    acc0_frag[at0 * 4 + 1] = acc0_frag[at0 * 4 + 1] + xv0_0_1 * sc00
    acc0_frag[at1 * 4 + 0] = acc0_frag[at1 * 4 + 0] + xv0_1_0 * sc00
    acc0_frag[at1 * 4 + 1] = acc0_frag[at1 * 4 + 1] + xv0_1_1 * sc00
    if cutlass.const_expr(hi0):
        sc01 = _u32_to_f32(sc0_pk & Uint32(0xFFFF0000))
        acc0_frag[at0 * 4 + 2] = acc0_frag[at0 * 4 + 2] + xv0_0_2 * sc01
        acc0_frag[at0 * 4 + 3] = acc0_frag[at0 * 4 + 3] + xv0_0_3 * sc01
        acc0_frag[at1 * 4 + 2] = acc0_frag[at1 * 4 + 2] + xv0_1_2 * sc01
        acc0_frag[at1 * 4 + 3] = acc0_frag[at1 * 4 + 3] + xv0_1_3 * sc01
    if cutlass.const_expr(two):
        sc10 = _u32_to_f32(sc1_pk << Uint32(16))
        sc11 = _u32_to_f32(sc1_pk & Uint32(0xFFFF0000))
        acc1_frag[at0 * 4 + 0] = acc1_frag[at0 * 4 + 0] + xv1_0_0 * sc10
        acc1_frag[at0 * 4 + 1] = acc1_frag[at0 * 4 + 1] + xv1_0_1 * sc10
        acc1_frag[at0 * 4 + 2] = acc1_frag[at0 * 4 + 2] + xv1_0_2 * sc11
        acc1_frag[at0 * 4 + 3] = acc1_frag[at0 * 4 + 3] + xv1_0_3 * sc11
        acc1_frag[at1 * 4 + 0] = acc1_frag[at1 * 4 + 0] + xv1_1_0 * sc10
        acc1_frag[at1 * 4 + 1] = acc1_frag[at1 * 4 + 1] + xv1_1_1 * sc10
        acc1_frag[at1 * 4 + 2] = acc1_frag[at1 * 4 + 2] + xv1_1_2 * sc11
        acc1_frag[at1 * 4 + 3] = acc1_frag[at1 * 4 + 3] + xv1_1_3 * sc11


@cute.jit
def _pv_one_vc_cross_glm_next_mg2(
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    w_fp8_addr: Int32,
    v_lane_base: Int32,
    a_row_off: Int32,
    r0_cur: Uint32,
    r1_cur: Uint32,
    sc0_pk: Uint32,
    sc1_pk: Uint32,
    empty_mbar_ptr,
    *,
    vc: cutlass.Constexpr,
    slot: cutlass.Constexpr,
    v_chunk: cutlass.Constexpr,
    w16_group: cutlass.Constexpr,
    w16_vc: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,
    prefetch_next_vc: cutlass.Constexpr = False,
    arrive_empty_on_last_k16: cutlass.Constexpr = False,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """Run one V-chunk of FP16 HMMA PV with balanced LDSM/HMMA scheduling and
    cross-V-chunk V-load pipelining.

    When ``arrive_empty_on_last_k16`` is set (final V-chunk ``vc=3``), arrives
    on ``empty_mbar_ptr`` immediately after ``k16=3`` unpacks the last V words
    so IO warps begin prefetching tile ``ci+2`` ahead of the final HMMAs and
    accumulator scale-accumulate FFMAs.
    """
    two = cutlass.const_expr(n_hg == 2)
    g0_base = w_fp8_addr + Int32(slot * w16_vc)
    g1_base = g0_base + Int32(w16_group)
    v_warp_base = v_lane_base + Int32(vc * v_chunk)

    xv0_0_0, xv0_0_1, xv0_0_2, xv0_0_3 = (
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
    )
    xv0_1_0, xv0_1_1, xv0_1_2, xv0_1_3 = (
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
    )
    xv1_0_0, xv1_0_1, xv1_0_2, xv1_0_3 = (
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
    )
    xv1_1_0, xv1_1_1, xv1_1_2, xv1_1_3 = (
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
    )

    for k16 in cutlass.range_constexpr(4):
        a_off = a_row_off + Int32(k16 * 32)
        a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(g0_base + a_off)
        b0_lo, b0_hi = fp8x4_e4m3_to_half2x2(r0_cur)
        b1_lo, b1_hi = fp8x4_e4m3_to_half2x2(r1_cur)
        if cutlass.const_expr(k16 + 1 < 4):
            r0_nxt, r1_nxt = ldmatrix_m16n16x1_trans_b8(
                v_warp_base + Int32((k16 + 1) * 16 * kv_smem_stride)
            )
        elif cutlass.const_expr(prefetch_next_vc):
            r0_nxt, r1_nxt = ldmatrix_m16n16x1_trans_b8(
                v_lane_base + Int32((vc + 1) * v_chunk)
            )
        else:
            if cutlass.const_expr(arrive_empty_on_last_k16):
                cute.arch.fence_view_async_shared()
                cute.arch.mbarrier_arrive(empty_mbar_ptr)
            r0_nxt, r1_nxt = r0_cur, r1_cur
        xv0_0_0, xv0_0_1, xv0_0_2, xv0_0_3 = f16_mma_m16n8k16_f32(
            xv0_0_0,
            xv0_0_1,
            xv0_0_2,
            xv0_0_3,
            a00,
            a01,
            a02,
            a03,
            b0_lo,
            b0_hi,
        )
        xv0_1_0, xv0_1_1, xv0_1_2, xv0_1_3 = f16_mma_m16n8k16_f32(
            xv0_1_0,
            xv0_1_1,
            xv0_1_2,
            xv0_1_3,
            a00,
            a01,
            a02,
            a03,
            b1_lo,
            b1_hi,
        )
        if cutlass.const_expr(two):
            a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(g1_base + a_off)
            xv1_0_0, xv1_0_1, xv1_0_2, xv1_0_3 = f16_mma_m16n8k16_f32(
                xv1_0_0,
                xv1_0_1,
                xv1_0_2,
                xv1_0_3,
                a10,
                a11,
                a12,
                a13,
                b0_lo,
                b0_hi,
            )
            xv1_1_0, xv1_1_1, xv1_1_2, xv1_1_3 = f16_mma_m16n8k16_f32(
                xv1_1_0,
                xv1_1_1,
                xv1_1_2,
                xv1_1_3,
                a10,
                a11,
                a12,
                a13,
                b1_lo,
                b1_hi,
            )
        r0_cur, r1_cur = r0_nxt, r1_nxt

    _pv_accum_vc_glm_next_mg2(
        acc0_frag,
        acc1_frag,
        xv0_0_0,
        xv0_0_1,
        xv0_0_2,
        xv0_0_3,
        xv0_1_0,
        xv0_1_1,
        xv0_1_2,
        xv0_1_3,
        xv1_0_0,
        xv1_0_1,
        xv1_0_2,
        xv1_0_3,
        xv1_1_0,
        xv1_1_1,
        xv1_1_2,
        xv1_1_3,
        sc0_pk,
        sc1_pk,
        vc=vc,
        n_hg=n_hg,
        valid_hpb=valid_hpb,
    )
    return r0_cur, r1_cur


@cute.jit
def _run_glm_next_fp8_pipelined(
    topk_row: cute.Tensor,
    q_fp8_g0: Int32,
    q_fp8_g1: Int32,
    q_sc_g0_addr: Int32,
    q_sc_g1_addr: Int32,
    kv_fp8_addr: Int32,
    kv_fp8_buf: Int32,
    reduce_addr: Int32,
    w_fp8_addr: Int32,
    w_head_sc_base: Int32,
    mbar_base,
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    gsum0_frag: cute.Tensor,
    gsum1_frag: cute.Tensor,
    gmax0_frag: cute.Tensor,
    gmax1_frag: cute.Tensor,
    sm_scale_log2: Float32,
    section_len: Int32,
    loop_tiles: Int32,
    warp_first_cand: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    num_scales: cutlass.Constexpr,
    quant_tile: cutlass.Constexpr,
    n_v_chunks: cutlass.Constexpr,
    hpb: cutlass.Constexpr,
    n_acc_tiles: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,
    q_nope_stride: cutlass.Constexpr,
    reduce_group_bytes: cutlass.Constexpr,
    n_buf: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
    skip_scale: cutlass.Constexpr = False,
):
    """Register-recycled, zero-spill GLM_NEXT FP8 prefill loop.

    Stacks register recycling and latency hiding onto single-pass FP16 HMMA
    XV-NoPE while preserving a >100% tile IO prefetch window:
      - Preloads per-head Q block scales once into registers (4 LDS.128 for mg2,
        2 for mg1), eliminating 16 SMEM scale loads per tile in QK.
      - Prefetches per-lane candidate indices before QK so global/L2 index
        latency hides behind all 32 FP8 QK MMAs, and hoists inline K/V scales
        from QK through NaN-safe bitwise masking in S3 into XV-NoPE (zero V
        scale SMEM reloads).
      - Pipelines ``ldmatrix`` across all 16 k32 steps of FP8 QK.
      - Packs Pair-1 FP16x2 weights into 8 Uint32 registers before Pair-0 PV on
        mg2 (reclaiming all 32 ``pv`` and 16 ``inv`` registers before PV and
        reducing the inter-pair barrier window to 8 ``STS.32`` stores); on mg1
        stages all 4 V-chunks simultaneously in ``w_fp8`` (3 math BARs/tile and
        continuous cross-V-chunk V-load pipelining across all 4 V-chunks).
      - Releases ``empty[buf]`` immediately when ``vc=3, k16=3`` unpacks the
        final V words from ``kv_fp8[buf]`` (ahead of the final HMMAs and
        accumulator scale-accumulate FFMAs).
    """
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    all_4_w_slots = cutlass.const_expr(n_hg == 1)
    bar_kw = dict(barrier_id=barrier_id, number_of_threads=num_threads)

    gid = lane >> Int32(2)
    tid4 = lane & Int32(3)
    quad_base = gid << Int32(2)
    cand_e0 = warp_id * Int32(8) + tid4 * Int32(2)
    cand_e1 = cand_e0 + Int32(1)
    wcol_e0 = (
        (cand_e0 & ~Int32(15))
        + ((cand_e0 & Int32(2)) << Int32(2))
        + ((cand_e0 & Int32(12)) >> Int32(1))
    )
    wcol_bytes = wcol_e0 * Int32(2)

    w16_stride = 144
    w16_group = hpb * w16_stride
    w16_vc = n_hg * w16_group
    sc_g1_bytes = n_v_chunks * 8 * 32
    row0_off = gid * Int32(w16_stride) + wcol_bytes
    row1_off = (gid + Int32(8)) * Int32(w16_stride) + wcol_bytes
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(16)
    a_row_off = a_row * Int32(w16_stride) + a_col
    row_lane = lane & Int32(15)
    v_lane_off = row_lane * Int32(kv_smem_stride) + warp_id * Int32(16)

    # Preload per-head Q block scales once into registers.
    qs00_u0, qs00_u1, qs00_u2, qs00_u3 = ld_shared_v4_u32(
        q_sc_g0_addr + gid * Int32(16)
    )
    qsc00_all = (
        _u32_to_f32(qs00_u0),
        _u32_to_f32(qs00_u1),
        _u32_to_f32(qs00_u2),
        _u32_to_f32(qs00_u3),
    )
    if cutlass.const_expr(hi0):
        qs01_u0, qs01_u1, qs01_u2, qs01_u3 = ld_shared_v4_u32(
            q_sc_g0_addr + (gid + Int32(8)) * Int32(16)
        )
        qsc01_all = (
            _u32_to_f32(qs01_u0),
            _u32_to_f32(qs01_u1),
            _u32_to_f32(qs01_u2),
            _u32_to_f32(qs01_u3),
        )
    else:
        qsc01_all = (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
    if cutlass.const_expr(two):
        qs10_u0, qs10_u1, qs10_u2, qs10_u3 = ld_shared_v4_u32(
            q_sc_g1_addr + gid * Int32(16)
        )
        qs11_u0, qs11_u1, qs11_u2, qs11_u3 = ld_shared_v4_u32(
            q_sc_g1_addr + (gid + Int32(8)) * Int32(16)
        )
        qsc10_all = (
            _u32_to_f32(qs10_u0),
            _u32_to_f32(qs10_u1),
            _u32_to_f32(qs10_u2),
            _u32_to_f32(qs10_u3),
        )
        qsc11_all = (
            _u32_to_f32(qs11_u0),
            _u32_to_f32(qs11_u1),
            _u32_to_f32(qs11_u2),
            _u32_to_f32(qs11_u3),
        )
    else:
        qsc10_all = (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
        qsc11_all = (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))

    for lc in cutlass.range(loop_tiles, unroll=1):
        ci = Int32(lc)
        buf = ci & Int32(1)
        kv_fp8_b = kv_fp8_addr + buf * kv_fp8_buf
        v_lane_base = kv_fp8_b + v_lane_off

        split_start = ci * Int32(_CAND_WINDOW)
        split_end = split_start + Int32(_CAND_WINDOW)
        if split_end > section_len:
            split_end = section_len
        idx_ptr = get_ptr_as_int64(topk_row, split_start)

        # Prefetch candidate indices before QK so GMEM/L2 latency hides behind QK.
        idx0 = Int32(-1)
        if split_start + cand_e0 < split_end:
            idx0 = _ld_global_index_i32(idx_ptr, cand_e0)
        idx1 = Int32(-1)
        if split_start + cand_e1 < split_end:
            idx1 = _ld_global_index_i32(idx_ptr, cand_e1)

        # --- S1: pipelined FP8 QK-NoPE + hoisted inline K/V scales ---
        (
            qk00,
            qk01,
            qk02,
            qk03,
            qk10,
            qk11,
            qk12,
            qk13,
            k0u0,
            k0u1,
            k0u2,
            k0u3,
            k1u0,
            k1u1,
            k1u2,
            k1u3,
        ) = _s1_qk_nope_glm_next_mg2_pipelined(
            q_fp8_g0,
            q_fp8_g1,
            kv_fp8_b,
            qsc00_all,
            qsc01_all,
            qsc10_all,
            qsc11_all,
            warp_first_cand,
            lane,
            num_scales=num_scales,
            quant_tile=quant_tile,
            q_nope_stride=q_nope_stride,
            kv_smem_stride=kv_smem_stride,
            n_hg=n_hg,
            valid_hpb=valid_hpb,
        )

        # --- S3: mask QK, bitwise-zero hoisted K/V scales, zero invalid KV rows ---
        (
            qk00,
            qk01,
            qk02,
            qk03,
            qk10,
            qk11,
            qk12,
            qk13,
            vs0_0,
            vs0_1,
            vs0_2,
            vs0_3,
            vs1_0,
            vs1_1,
            vs1_2,
            vs1_3,
        ) = _s3_mask_glm_next_mg2_prefetched(
            qk00,
            qk01,
            qk02,
            qk03,
            qk10,
            qk11,
            qk12,
            qk13,
            k0u0,
            k0u1,
            k0u2,
            k0u3,
            k1u0,
            k1u1,
            k1u2,
            k1u3,
            idx0,
            idx1,
            kv_fp8_b,
            warp_first_cand,
            sm_scale_log2,
            lane,
            kv_smem_stride=kv_smem_stride,
            n_hg=n_hg,
            valid_hpb=valid_hpb,
            skip_scale=skip_scale,
        )

        # --- S4: online softmax (BAR 1) ---
        _s4_store_warp_max_glm_next_mg2(
            qk00,
            qk01,
            qk02,
            qk03,
            qk10,
            qk11,
            qk12,
            qk13,
            reduce_addr,
            warp_id,
            lane,
            hpb=hpb,
            reduce_group_bytes=reduce_group_bytes,
            n_hg=n_hg,
            valid_hpb=valid_hpb,
        )
        cute.arch.barrier(**bar_kw)

        ngm00, ngm01, ngm10, ngm11, alpha00, alpha01, alpha10, alpha11 = (
            _s4_reduce_bmax_alpha_glm_next_mg2(
                gmax0_frag,
                gmax1_frag,
                gsum0_frag,
                gsum1_frag,
                reduce_addr,
                lane,
                hpb=hpb,
                reduce_group_bytes=reduce_group_bytes,
                n_hg=n_hg,
                valid_hpb=valid_hpb,
            )
        )
        if cutlass.const_expr(hi0):
            if fmin_f32(alpha00, alpha01) < Float32(1.0):
                for at in cutlass.range_constexpr(n_acc_tiles):
                    acc0_frag[at * 4 + 0] = acc0_frag[at * 4 + 0] * alpha00
                    acc0_frag[at * 4 + 1] = acc0_frag[at * 4 + 1] * alpha00
                    acc0_frag[at * 4 + 2] = acc0_frag[at * 4 + 2] * alpha01
                    acc0_frag[at * 4 + 3] = acc0_frag[at * 4 + 3] * alpha01
        else:
            if alpha00 < Float32(1.0):
                for at in cutlass.range_constexpr(n_acc_tiles):
                    acc0_frag[at * 4 + 0] = acc0_frag[at * 4 + 0] * alpha00
                    acc0_frag[at * 4 + 1] = acc0_frag[at * 4 + 1] * alpha00
        if cutlass.const_expr(two):
            if fmin_f32(alpha10, alpha11) < Float32(1.0):
                for at in cutlass.range_constexpr(n_acc_tiles):
                    acc1_frag[at * 4 + 0] = acc1_frag[at * 4 + 0] * alpha10
                    acc1_frag[at * 4 + 1] = acc1_frag[at * 4 + 1] * alpha10
                    acc1_frag[at * 4 + 2] = acc1_frag[at * 4 + 2] * alpha11
                    acc1_frag[at * 4 + 3] = acc1_frag[at * 4 + 3] * alpha11

        p00 = _exp2_approx_ftz_f32(qk00 - ngm00)
        p01 = _exp2_approx_ftz_f32(qk01 - ngm00)
        gsum0_frag[0] = gsum0_frag[0] + (p00 + p01)
        if cutlass.const_expr(hi0):
            p02 = _exp2_approx_ftz_f32(qk02 - ngm01)
            p03 = _exp2_approx_ftz_f32(qk03 - ngm01)
            gsum0_frag[1] = gsum0_frag[1] + (p02 + p03)
        else:
            p02, p03 = Float32(0.0), Float32(0.0)
        if cutlass.const_expr(two):
            p10 = _exp2_approx_ftz_f32(qk10 - ngm10)
            p11 = _exp2_approx_ftz_f32(qk11 - ngm10)
            p12 = _exp2_approx_ftz_f32(qk12 - ngm11)
            p13 = _exp2_approx_ftz_f32(qk13 - ngm11)
            gsum1_frag[0] = gsum1_frag[0] + (p10 + p11)
            gsum1_frag[1] = gsum1_frag[1] + (p12 + p13)
        else:
            p10, p11, p12, p13 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )

        # --- S6a: compute pv = p * vs once and stage packed BF16x2 absmax (BAR 2) ---
        vs0_t = (vs0_0, vs0_1, vs0_2, vs0_3)
        vs1_t = (vs1_0, vs1_1, vs1_2, vs1_3)
        pv00_0, pv00_1 = [], []
        pv01_0, pv01_1 = [], []
        pv10_0, pv10_1 = [], []
        pv11_0, pv11_1 = [], []
        for vc in cutlass.range_constexpr(n_v_chunks):
            vs0 = vs0_t[vc]
            vs1 = vs1_t[vc]
            a0 = p00 * vs0
            a1 = p01 * vs1
            pv00_0.append(a0)
            pv00_1.append(a1)
            m00 = fmax_f32(fabs_f32(a0), fabs_f32(a1))
            if cutlass.const_expr(hi0):
                b0 = p02 * vs0
                b1 = p03 * vs1
                pv01_0.append(b0)
                pv01_1.append(b1)
                m01 = fmax_f32(fabs_f32(b0), fabs_f32(b1))
            else:
                pv01_0.append(Float32(0.0))
                pv01_1.append(Float32(0.0))
                m01 = Float32(0.0)
            p0_pk = pack_f32x2_to_bfloat2(m00, m01)
            p0_pk = bfloat2_hmax2(p0_pk, cute.arch.shuffle_sync_bfly(p0_pk, offset=2))
            p0_pk = bfloat2_hmax2(p0_pk, cute.arch.shuffle_sync_bfly(p0_pk, offset=1))
            slot_off = (Int32(vc * 8) + (gid ^ Int32(vc))) * Int32(
                32
            ) + warp_id * Int32(4)
            if tid4 == Int32(0):
                st_shared_u32(w_head_sc_base + slot_off, p0_pk)
            if cutlass.const_expr(two):
                c0 = p10 * vs0
                c1 = p11 * vs1
                d0 = p12 * vs0
                d1 = p13 * vs1
                pv10_0.append(c0)
                pv10_1.append(c1)
                pv11_0.append(d0)
                pv11_1.append(d1)
                m10 = fmax_f32(fabs_f32(c0), fabs_f32(c1))
                m11 = fmax_f32(fabs_f32(d0), fabs_f32(d1))
                p1_pk = pack_f32x2_to_bfloat2(m10, m11)
                p1_pk = bfloat2_hmax2(
                    p1_pk, cute.arch.shuffle_sync_bfly(p1_pk, offset=2)
                )
                p1_pk = bfloat2_hmax2(
                    p1_pk, cute.arch.shuffle_sync_bfly(p1_pk, offset=1)
                )
                if tid4 == Int32(0):
                    st_shared_u32(w_head_sc_base + Int32(sc_g1_bytes) + slot_off, p1_pk)
            else:
                pv10_0.append(Float32(0.0))
                pv10_1.append(Float32(0.0))
                pv11_0.append(Float32(0.0))
                pv11_1.append(Float32(0.0))
        cute.arch.barrier(**bar_kw)

        # --- S6b: reduce w_head_sc, pack all 4 V-chunks (BAR 3) ---
        my_sc0_pk, my_sc1_pk, my_i00, my_i01, my_i10, my_i11 = (
            _s6b_reduce_wsc_glm_next_mg2(
                w_head_sc_base,
                gid,
                tid4,
                sc_g1_bytes=sc_g1_bytes,
                n_hg=n_hg,
                valid_hpb=valid_hpb,
            )
        )
        sc0_pk_list = []
        sc1_pk_list = []
        w16_p1 = []
        for vc in cutlass.range_constexpr(n_v_chunks):
            src_lane = quad_base + Int32(vc)
            sc0_pk = cute.arch.shuffle_sync(my_sc0_pk, src_lane)
            sc0_pk_list.append(sc0_pk)
            i00 = cute.arch.shuffle_sync(my_i00, src_lane)
            w00 = pack_f32x2_to_half2(pv00_0[vc] * i00, pv00_1[vc] * i00)
            w01 = Uint32(0)
            if cutlass.const_expr(hi0):
                i01 = cute.arch.shuffle_sync(my_i01, src_lane)
                w01 = pack_f32x2_to_half2(pv01_0[vc] * i01, pv01_1[vc] * i01)
            sc1_pk = Uint32(0)
            w10 = Uint32(0)
            w11 = Uint32(0)
            if cutlass.const_expr(two):
                sc1_pk = cute.arch.shuffle_sync(my_sc1_pk, src_lane)
                i10 = cute.arch.shuffle_sync(my_i10, src_lane)
                i11 = cute.arch.shuffle_sync(my_i11, src_lane)
                w10 = pack_f32x2_to_half2(pv10_0[vc] * i10, pv10_1[vc] * i10)
                w11 = pack_f32x2_to_half2(pv11_0[vc] * i11, pv11_1[vc] * i11)
            sc1_pk_list.append(sc1_pk)
            if cutlass.const_expr(all_4_w_slots or vc < 2):
                _store_w16_slot_glm_next_mg2(
                    w_fp8_addr,
                    row0_off,
                    row1_off,
                    w00,
                    w01,
                    w10,
                    w11,
                    slot=vc,
                    w16_group=w16_group,
                    w16_vc=w16_vc,
                    n_hg=n_hg,
                    valid_hpb=valid_hpb,
                )
            else:
                w16_p1.append((w00, w01, w10, w11))
        cute.arch.barrier(**bar_kw)

        # --- PV: all 4 V-chunks with early empty[buf] release on vc=3, k16=3 ---
        empty_mbar_ptr = mbar_base + Int32(n_buf) + buf
        r0_cur, r1_cur = ldmatrix_m16n16x1_trans_b8(v_lane_base)
        r0_cur, r1_cur = _pv_one_vc_cross_glm_next_mg2(
            acc0_frag,
            acc1_frag,
            w_fp8_addr,
            v_lane_base,
            a_row_off,
            r0_cur,
            r1_cur,
            sc0_pk_list[0],
            sc1_pk_list[0],
            empty_mbar_ptr,
            vc=0,
            slot=0,
            v_chunk=quant_tile,
            w16_group=w16_group,
            w16_vc=w16_vc,
            kv_smem_stride=kv_smem_stride,
            prefetch_next_vc=True,
            arrive_empty_on_last_k16=False,
            n_hg=n_hg,
            valid_hpb=valid_hpb,
        )
        r0_cur, r1_cur = _pv_one_vc_cross_glm_next_mg2(
            acc0_frag,
            acc1_frag,
            w_fp8_addr,
            v_lane_base,
            a_row_off,
            r0_cur,
            r1_cur,
            sc0_pk_list[1],
            sc1_pk_list[1],
            empty_mbar_ptr,
            vc=1,
            slot=1,
            v_chunk=quant_tile,
            w16_group=w16_group,
            w16_vc=w16_vc,
            kv_smem_stride=kv_smem_stride,
            prefetch_next_vc=all_4_w_slots,
            arrive_empty_on_last_k16=False,
            n_hg=n_hg,
            valid_hpb=valid_hpb,
        )

        if cutlass.const_expr(not all_4_w_slots):
            cute.arch.barrier(**bar_kw)
            for sub in cutlass.range_constexpr(2):
                w00_s, w01_s, w10_s, w11_s = w16_p1[sub]
                _store_w16_slot_glm_next_mg2(
                    w_fp8_addr,
                    row0_off,
                    row1_off,
                    w00_s,
                    w01_s,
                    w10_s,
                    w11_s,
                    slot=sub,
                    w16_group=w16_group,
                    w16_vc=w16_vc,
                    n_hg=n_hg,
                    valid_hpb=valid_hpb,
                )
            cute.arch.barrier(**bar_kw)
            r0_cur, r1_cur = ldmatrix_m16n16x1_trans_b8(
                v_lane_base + Int32(2 * quant_tile)
            )

        slot_vc2 = cutlass.const_expr(2 if all_4_w_slots else 0)
        slot_vc3 = cutlass.const_expr(3 if all_4_w_slots else 1)
        r0_cur, r1_cur = _pv_one_vc_cross_glm_next_mg2(
            acc0_frag,
            acc1_frag,
            w_fp8_addr,
            v_lane_base,
            a_row_off,
            r0_cur,
            r1_cur,
            sc0_pk_list[2],
            sc1_pk_list[2],
            empty_mbar_ptr,
            vc=2,
            slot=slot_vc2,
            v_chunk=quant_tile,
            w16_group=w16_group,
            w16_vc=w16_vc,
            kv_smem_stride=kv_smem_stride,
            prefetch_next_vc=True,
            arrive_empty_on_last_k16=False,
            n_hg=n_hg,
            valid_hpb=valid_hpb,
        )
        _pv_one_vc_cross_glm_next_mg2(
            acc0_frag,
            acc1_frag,
            w_fp8_addr,
            v_lane_base,
            a_row_off,
            r0_cur,
            r1_cur,
            sc0_pk_list[3],
            sc1_pk_list[3],
            empty_mbar_ptr,
            vc=3,
            slot=slot_vc3,
            v_chunk=quant_tile,
            w16_group=w16_group,
            w16_vc=w16_vc,
            kv_smem_stride=kv_smem_stride,
            prefetch_next_vc=False,
            arrive_empty_on_last_k16=True,
            n_hg=n_hg,
            valid_hpb=valid_hpb,
        )

        next_lc = ci + Int32(1)
        if next_lc < loop_tiles:
            next_phase = (next_lc >> Int32(1)) & Int32(1)
            cute.arch.mbarrier_wait(mbar_base + (next_lc & Int32(1)), phase=next_phase)


@cute.jit
def s1_qk_nope_glm_mg2(
    qk0,
    qk1,
    q_fp8_g0: Int32,
    q_fp8_g1: Int32,
    kv_fp8_base_addr: Int32,
    q_sc_g0: cute.Tensor,
    q_sc_g1: cute.Tensor,
    warp_first_cand: Int32,
    lane: Int32,
    *,
    num_scales: cutlass.Constexpr,
    quant_tile: cutlass.Constexpr,
    q_nope_stride: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """Fused GLM (ARBITRARY_FP32) MG QK-NoPE for 1 or 2 HPB head groups.

    Loads the 4 inline FP32 K-group scales once per candidate via ld.shared.v4
    (returned so s6_xv_nope_mg_glm reuses them without reloading from smem) and
    shares each ldmatrix.x2 K operand across both head groups.
    """
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    glm_c0 = warp_first_cand + tid * Int32(2)
    glm_c1 = glm_c0 + Int32(1)
    glm_scale_base = Int32(num_scales * quant_tile)

    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(16)
    b_row = lane & Int32(7)
    b_col = ((lane >> Int32(3)) & Int32(1)) * Int32(16)
    sfa_head = gid + (lane & Int32(1)) * Int32(8)

    # Hoist all 4 inline FP32 scales per candidate in two 16B vectorized loads.
    k0_u0, k0_u1, k0_u2, k0_u3 = ld_shared_v4_u32(
        kv_fp8_base_addr + glm_c0 * Int32(kv_smem_stride) + glm_scale_base
    )
    k1_u0, k1_u1, k1_u2, k1_u3 = ld_shared_v4_u32(
        kv_fp8_base_addr + glm_c1 * Int32(kv_smem_stride) + glm_scale_base
    )
    ks0 = [
        _u32_to_f32(k0_u0),
        _u32_to_f32(k0_u1),
        _u32_to_f32(k0_u2),
        _u32_to_f32(k0_u3),
    ]
    ks1 = [
        _u32_to_f32(k1_u0),
        _u32_to_f32(k1_u1),
        _u32_to_f32(k1_u2),
        _u32_to_f32(k1_u3),
    ]

    sfb = Uint32(0x7F)
    k_base = (
        kv_fp8_base_addr + (warp_first_cand + b_row) * Int32(kv_smem_stride) + b_col
    )
    q0_base = q_fp8_g0 + a_row * Int32(q_nope_stride) + a_col
    q1_base = q_fp8_g1 + a_row * Int32(q_nope_stride) + a_col

    for blk in cutlass.range_constexpr(num_scales):
        sfa0 = _fp32_to_ue8m0_byte(q_sc_g0[sfa_head * Int32(num_scales) + Int32(blk)])
        if cutlass.const_expr(two):
            sfa1 = _fp32_to_ue8m0_byte(
                q_sc_g1[sfa_head * Int32(num_scales) + Int32(blk)]
            )
        acc00 = Float32(0.0)
        acc01 = Float32(0.0)
        acc02 = Float32(0.0)
        acc03 = Float32(0.0)
        if cutlass.const_expr(two):
            acc10 = Float32(0.0)
            acc11 = Float32(0.0)
            acc12 = Float32(0.0)
            acc13 = Float32(0.0)
        for ks in cutlass.range_constexpr(quant_tile // 32):
            ko = Int32(blk * quant_tile + ks * 32)
            b0, b1 = ldmatrix_m8n8x2_b16(k_base + ko)
            a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(q0_base + ko)
            acc00, acc01, acc02, acc03 = mxfp8_mma_m16n8k32_f32_e4m3(
                acc00, acc01, acc02, acc03, a00, a01, a02, a03, b0, b1, sfa0, sfb
            )
            if cutlass.const_expr(two):
                a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(q1_base + ko)
                acc10, acc11, acc12, acc13 = mxfp8_mma_m16n8k32_f32_e4m3(
                    acc10, acc11, acc12, acc13, a10, a11, a12, a13, b0, b1, sfa1, sfb
                )
        s0 = ks0[blk]
        s1 = ks1[blk]
        qk0[0] = qk0[0] + acc00 * s0
        qk0[1] = qk0[1] + acc01 * s1
        if cutlass.const_expr(hi0):
            qk0[2] = qk0[2] + acc02 * s0
            qk0[3] = qk0[3] + acc03 * s1
        if cutlass.const_expr(two):
            qk1[0] = qk1[0] + acc10 * s0
            qk1[1] = qk1[1] + acc11 * s1
            qk1[2] = qk1[2] + acc12 * s0
            qk1[3] = qk1[3] + acc13 * s1
    return qk0, qk1, [k0_u0, k0_u1, k0_u2, k0_u3], [k1_u0, k1_u1, k1_u2, k1_u3]


@cute.jit
def s3_mask_and_scale_global_glm_mg2(
    qk0,
    qk1,
    ks0,
    ks1,
    index_base_ptr: Int64,
    warp_first_cand: Int32,
    split_cand_start: Int32,
    split_cand_end: Int32,
    section_len: Int32,
    sm_scale_log2: Float32,
    lane: Int32,
    *,
    n_hg: cutlass.Constexpr = 2,
):
    """Fused S3 mask/scale for 1 or 2 head groups; loads idx0/idx1 once and zeros
    hoisted ks0/ks1 scales for masked candidates so invalid rows never inject NaN.
    """
    two = cutlass.const_expr(n_hg == 2)
    tid = lane & Int32(3)
    c0 = warp_first_cand + tid * Int32(2)
    c1 = c0 + Int32(1)
    abs_c0 = c0 + split_cand_start
    abs_c1 = c1 + split_cand_start

    idx0 = Int32(-1)
    if abs_c0 < section_len:
        idx0 = _ld_global_index_i32(index_base_ptr, c0)
    idx1 = Int32(-1)
    if abs_c1 < section_len:
        idx1 = _ld_global_index_i32(index_base_ptr, c1)

    m0 = Uint32(0xFFFFFFFF)
    if abs_c0 >= split_cand_end or idx0 < Int32(0):
        qk0[0] = Float32(-1.0e30)
        qk0[2] = Float32(-1.0e30)
        if cutlass.const_expr(two):
            qk1[0] = Float32(-1.0e30)
            qk1[2] = Float32(-1.0e30)
        m0 = Uint32(0)
    m1 = Uint32(0xFFFFFFFF)
    if abs_c1 >= split_cand_end or idx1 < Int32(0):
        qk0[1] = Float32(-1.0e30)
        qk0[3] = Float32(-1.0e30)
        if cutlass.const_expr(two):
            qk1[1] = Float32(-1.0e30)
            qk1[3] = Float32(-1.0e30)
        m1 = Uint32(0)
    ks0 = [
        _u32_to_f32(ks0[0] & m0),
        _u32_to_f32(ks0[1] & m0),
        _u32_to_f32(ks0[2] & m0),
        _u32_to_f32(ks0[3] & m0),
    ]
    ks1 = [
        _u32_to_f32(ks1[0] & m1),
        _u32_to_f32(ks1[1] & m1),
        _u32_to_f32(ks1[2] & m1),
        _u32_to_f32(ks1[3] & m1),
    ]

    qk0[0] = qk0[0] * sm_scale_log2
    qk0[1] = qk0[1] * sm_scale_log2
    qk0[2] = qk0[2] * sm_scale_log2
    qk0[3] = qk0[3] * sm_scale_log2
    if cutlass.const_expr(two):
        qk1[0] = qk1[0] * sm_scale_log2
        qk1[1] = qk1[1] * sm_scale_log2
        qk1[2] = qk1[2] * sm_scale_log2
        qk1[3] = qk1[3] * sm_scale_log2
    return qk0, qk1, ks0, ks1


@cute.jit
def s6_xv_nope_mg_glm(
    w_pre0,
    w_pre1,
    acc0,
    acc1,
    ks0,
    ks1,
    kv_fp8_base_addr: Int32,
    w_head_sc_view: cute.Tensor,
    w_fp8_base_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    n_v_chunks: cutlass.Constexpr,
    v_chunk: cutlass.Constexpr,
    hpb: cutlass.Constexpr,
    bi: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,
    w_fp8_stride: cutlass.Constexpr,
    n_warps: cutlass.Constexpr,
    nt_per_warp_xv: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
):
    """Fused GLM (ARBITRARY_FP32) two-pass W XV-NoPE for 1 or 2 HPB head groups.

    Assumes ``w_head_sc_view`` and negative-index ``kv_fp8`` rows were already
    zeroed before ``s4_online_softmax_mg2`` (riding on s4 CTA barriers),
    reuses hoisted ``ks0/ks1`` V-scales (zero smem loads), warp-reduces absmax
    before atomic_max (4x fewer smem atomics), skips the separate smem
    normalization pass/barrier, batches 2 V-chunks per barrier across 4 W
    staging slots, and shares each ``_d2_load_b_fp8_perm`` V fragment across
    both head groups and both HI/LO passes (4 barriers/tile vs 19).
    """
    two = cutlass.const_expr(n_hg == 2)
    bar_kw = dict(barrier_id=barrier_id, number_of_threads=num_threads)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    warp_first_cand = warp_id * Int32(8)
    cand_e0 = warp_first_cand + tid * Int32(2)
    cand_e1 = cand_e0 + Int32(1)
    wcol_e0 = _w_perm_col(cand_e0)
    wcol_e1 = _w_perm_col(cand_e1)

    # --- (1) Warp-reduced absmax of |w_pre * vsc| -> w_head_sc (1 barrier). ---
    w_head_sc_base = shared_ptr_to_u32(w_head_sc_view.iterator)
    w_head_sc_lane_base = w_head_sc_base + gid * Int32(4)
    g1_sc_bytes = n_v_chunks * hpb * 4

    for vc in cutlass.range_constexpr(n_v_chunks):
        vsc0 = ks0[vc]
        vsc1 = ks1[vc]
        m00 = fmax_f32(fabs_f32(w_pre0[0] * vsc0), fabs_f32(w_pre0[1] * vsc1))
        m01 = fmax_f32(fabs_f32(w_pre0[2] * vsc0), fabs_f32(w_pre0[3] * vsc1))
        m00 = fmax_f32(m00, cute.arch.shuffle_sync_bfly(m00, offset=2))
        m01 = fmax_f32(m01, cute.arch.shuffle_sync_bfly(m01, offset=2))
        m00 = fmax_f32(m00, cute.arch.shuffle_sync_bfly(m00, offset=1))
        m01 = fmax_f32(m01, cute.arch.shuffle_sync_bfly(m01, offset=1))
        if cutlass.const_expr(two):
            m10 = fmax_f32(fabs_f32(w_pre1[0] * vsc0), fabs_f32(w_pre1[1] * vsc1))
            m11 = fmax_f32(fabs_f32(w_pre1[2] * vsc0), fabs_f32(w_pre1[3] * vsc1))
            m10 = fmax_f32(m10, cute.arch.shuffle_sync_bfly(m10, offset=2))
            m11 = fmax_f32(m11, cute.arch.shuffle_sync_bfly(m11, offset=2))
            m10 = fmax_f32(m10, cute.arch.shuffle_sync_bfly(m10, offset=1))
            m11 = fmax_f32(m11, cute.arch.shuffle_sync_bfly(m11, offset=1))
        if tid == Int32(0):
            atomic_max_shared_f32_offset(w_head_sc_lane_base, vc * hpb * 4, m00)
            atomic_max_shared_f32_offset(w_head_sc_lane_base, (vc * hpb + 8) * 4, m01)
            if cutlass.const_expr(two):
                atomic_max_shared_f32_offset(
                    w_head_sc_lane_base, g1_sc_bytes + vc * hpb * 4, m10
                )
                atomic_max_shared_f32_offset(
                    w_head_sc_lane_base, g1_sc_bytes + (vc * hpb + 8) * 4, m11
                )
    cute.arch.barrier(**bar_kw)

    # --- (2) Batched 2-vc HI/LO W quantization + fused g0/g1 XV MMAs. ---
    w_group_bytes = Int32(hpb * w_fp8_stride)
    w_parity_bytes = Int32(n_hg * hpb * w_fp8_stride)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(16)
    inv_fp8_max = Float32(1.0 / 448.0)
    fp8_min = Float32(-448.0)
    fp8_max = Float32(448.0)

    for pair in cutlass.range_constexpr(n_v_chunks // 2):
        if cutlass.const_expr(pair > 0):
            cute.arch.barrier(**bar_kw)
        sc00_p = []
        sc01_p = []
        sc10_p = []
        sc11_p = []
        for vc_off in cutlass.range_constexpr(2):
            vc = pair * 2 + vc_off
            hi_g0 = w_fp8_base_addr + Int32(vc_off * 2) * w_parity_bytes
            lo_g0 = hi_g0 + w_parity_bytes
            vsc0 = ks0[vc]
            vsc1 = ks1[vc]

            raw00 = ld_shared_f32_offset(w_head_sc_lane_base, vc * hpb * 4)
            raw01 = ld_shared_f32_offset(w_head_sc_lane_base, (vc * hpb + 8) * 4)
            sc00 = fmax_f32(raw00, Float32(1e-10)) * inv_fp8_max
            sc01 = fmax_f32(raw01, Float32(1e-10)) * inv_fp8_max
            si00 = rcp_approx_ftz(sc00)
            si01 = rcp_approx_ftz(sc01)
            sc00_p.append(sc00)
            sc01_p.append(sc01)

            c00 = w_pre0[0] * vsc0 * si00
            c01 = w_pre0[1] * vsc1 * si00
            fhi = _cvt_f32x2_to_e4m3x2(c00, c01)
            h00, h01 = f16x2_to_f32x2(_cvt_e4m3x2_to_f16x2(fhi))
            flo = _cvt_f32x2_to_e4m3x2(c00 - h00, c01 - h01)
            row0_off = gid * Int32(w_fp8_stride)
            st_shared_u8(
                hi_g0 + row0_off + wcol_e0, (fhi & Uint32(0xFF)).to(cutlass.Uint8)
            )
            st_shared_u8(
                hi_g0 + row0_off + wcol_e1,
                ((fhi >> Uint32(8)) & Uint32(0xFF)).to(cutlass.Uint8),
            )
            st_shared_u8(
                lo_g0 + row0_off + wcol_e0, (flo & Uint32(0xFF)).to(cutlass.Uint8)
            )
            st_shared_u8(
                lo_g0 + row0_off + wcol_e1,
                ((flo >> Uint32(8)) & Uint32(0xFF)).to(cutlass.Uint8),
            )

            c02 = w_pre0[2] * vsc0 * si01
            c03 = w_pre0[3] * vsc1 * si01
            fhi = _cvt_f32x2_to_e4m3x2(c02, c03)
            h02, h03 = f16x2_to_f32x2(_cvt_e4m3x2_to_f16x2(fhi))
            flo = _cvt_f32x2_to_e4m3x2(c02 - h02, c03 - h03)
            row1_off = (gid + Int32(8)) * Int32(w_fp8_stride)
            st_shared_u8(
                hi_g0 + row1_off + wcol_e0, (fhi & Uint32(0xFF)).to(cutlass.Uint8)
            )
            st_shared_u8(
                hi_g0 + row1_off + wcol_e1,
                ((fhi >> Uint32(8)) & Uint32(0xFF)).to(cutlass.Uint8),
            )
            st_shared_u8(
                lo_g0 + row1_off + wcol_e0, (flo & Uint32(0xFF)).to(cutlass.Uint8)
            )
            st_shared_u8(
                lo_g0 + row1_off + wcol_e1,
                ((flo >> Uint32(8)) & Uint32(0xFF)).to(cutlass.Uint8),
            )

            if cutlass.const_expr(two):
                hi_g1 = hi_g0 + w_group_bytes
                lo_g1 = lo_g0 + w_group_bytes
                raw10 = ld_shared_f32_offset(
                    w_head_sc_lane_base, g1_sc_bytes + vc * hpb * 4
                )
                raw11 = ld_shared_f32_offset(
                    w_head_sc_lane_base, g1_sc_bytes + (vc * hpb + 8) * 4
                )
                sc10 = fmax_f32(raw10, Float32(1e-10)) * inv_fp8_max
                sc11 = fmax_f32(raw11, Float32(1e-10)) * inv_fp8_max
                si10 = rcp_approx_ftz(sc10)
                si11 = rcp_approx_ftz(sc11)
                sc10_p.append(sc10)
                sc11_p.append(sc11)

                c10 = w_pre1[0] * vsc0 * si10
                c11 = w_pre1[1] * vsc1 * si10
                fhi = _cvt_f32x2_to_e4m3x2(c10, c11)
                h10, h11 = f16x2_to_f32x2(_cvt_e4m3x2_to_f16x2(fhi))
                flo = _cvt_f32x2_to_e4m3x2(c10 - h10, c11 - h11)
                st_shared_u8(
                    hi_g1 + row0_off + wcol_e0, (fhi & Uint32(0xFF)).to(cutlass.Uint8)
                )
                st_shared_u8(
                    hi_g1 + row0_off + wcol_e1,
                    ((fhi >> Uint32(8)) & Uint32(0xFF)).to(cutlass.Uint8),
                )
                st_shared_u8(
                    lo_g1 + row0_off + wcol_e0, (flo & Uint32(0xFF)).to(cutlass.Uint8)
                )
                st_shared_u8(
                    lo_g1 + row0_off + wcol_e1,
                    ((flo >> Uint32(8)) & Uint32(0xFF)).to(cutlass.Uint8),
                )

                c12 = w_pre1[2] * vsc0 * si11
                c13 = w_pre1[3] * vsc1 * si11
                fhi = _cvt_f32x2_to_e4m3x2(c12, c13)
                h12, h13 = f16x2_to_f32x2(_cvt_e4m3x2_to_f16x2(fhi))
                flo = _cvt_f32x2_to_e4m3x2(c12 - h12, c13 - h13)
                st_shared_u8(
                    hi_g1 + row1_off + wcol_e0, (fhi & Uint32(0xFF)).to(cutlass.Uint8)
                )
                st_shared_u8(
                    hi_g1 + row1_off + wcol_e1,
                    ((fhi >> Uint32(8)) & Uint32(0xFF)).to(cutlass.Uint8),
                )
                st_shared_u8(
                    lo_g1 + row1_off + wcol_e0, (flo & Uint32(0xFF)).to(cutlass.Uint8)
                )
                st_shared_u8(
                    lo_g1 + row1_off + wcol_e1,
                    ((flo >> Uint32(8)) & Uint32(0xFF)).to(cutlass.Uint8),
                )

        cute.arch.barrier(**bar_kw)

        for vc_off in cutlass.range_constexpr(2):
            vc = pair * 2 + vc_off
            hi_g0 = (
                w_fp8_base_addr
                + Int32(vc_off * 2) * w_parity_bytes
                + a_row * Int32(w_fp8_stride)
                + a_col
            )
            lo_g0 = hi_g0 + w_parity_bytes
            sc00 = sc00_p[vc_off]
            sc01 = sc01_p[vc_off]
            if cutlass.const_expr(two):
                hi_g1 = hi_g0 + w_group_bytes
                lo_g1 = lo_g0 + w_group_bytes
                sc10 = sc10_p[vc_off]
                sc11 = sc11_p[vc_off]
            for nt in cutlass.range_constexpr(nt_per_warp_xv):
                at = vc * nt_per_warp_xv + nt
                dim = Int32(vc * v_chunk) + (Int32(nt * n_warps) + warp_id) * Int32(8)
                xv00 = Float32(0.0)
                xv01 = Float32(0.0)
                xv02 = Float32(0.0)
                xv03 = Float32(0.0)
                if cutlass.const_expr(two):
                    xv10 = Float32(0.0)
                    xv11 = Float32(0.0)
                    xv12 = Float32(0.0)
                    xv13 = Float32(0.0)
                for kstep in cutlass.range_constexpr(bi // 32):
                    ko = Int32(kstep * 32)
                    b0, b1 = _d2_load_b_fp8_perm(
                        kv_fp8_base_addr, ko, dim, lane, kv_smem_stride=kv_smem_stride
                    )
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(hi_g0 + ko)
                    xv00, xv01, xv02, xv03 = mma_m16n8k32_f32_e4m3(
                        xv00, xv01, xv02, xv03, a0, a1, a2, a3, b0, b1
                    )
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(lo_g0 + ko)
                    xv00, xv01, xv02, xv03 = mma_m16n8k32_f32_e4m3(
                        xv00, xv01, xv02, xv03, a0, a1, a2, a3, b0, b1
                    )
                    if cutlass.const_expr(two):
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(hi_g1 + ko)
                        xv10, xv11, xv12, xv13 = mma_m16n8k32_f32_e4m3(
                            xv10, xv11, xv12, xv13, a0, a1, a2, a3, b0, b1
                        )
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(lo_g1 + ko)
                        xv10, xv11, xv12, xv13 = mma_m16n8k32_f32_e4m3(
                            xv10, xv11, xv12, xv13, a0, a1, a2, a3, b0, b1
                        )
                acc0[at][0] = acc0[at][0] + xv00 * sc00
                acc0[at][1] = acc0[at][1] + xv01 * sc00
                acc0[at][2] = acc0[at][2] + xv02 * sc01
                acc0[at][3] = acc0[at][3] + xv03 * sc01
                if cutlass.const_expr(two):
                    acc1[at][0] = acc1[at][0] + xv10 * sc10
                    acc1[at][1] = acc1[at][1] + xv11 * sc10
                    acc1[at][2] = acc1[at][2] + xv12 * sc11
                    acc1[at][3] = acc1[at][3] + xv13 * sc11
    return acc0, acc1


class UnifiedPrefillMGKernel:
    def __init__(
        self,
        traits,
        layout,
        page_block_size,
        num_tiles,
        replicate_h,
        num_heads,
        q_stride,
        indices_stride0,
        output_stride,
        out_lse_stride,
        has_sink,
        topk,
        has_extra=False,
        pbs_extra=1,
        num_main_tiles=0,
        extra_topk=0,
        extra_indices_stride0=0,
        row_xor=False,
        head_offset=0,
        valid_hpb=None,
        pack_hilo_rows=False,
        fuse_mxfp8_wo=False,
        mxfp8_heads_per_group=0,
        mxfp8_cos_sin_stride=64,
    ):
        self.traits = traits
        self.layout = layout
        self.page_block_size = int(page_block_size)
        self.num_tiles = int(num_tiles)
        self.replicate_h = int(replicate_h)
        self.num_heads = int(num_heads)
        self.q_stride_row = int(q_stride[0])
        self.q_stride_head = int(q_stride[1])
        self.q_stride_dim = int(q_stride[2])
        self.indices_stride_row = int(indices_stride0)
        if output_stride is None:
            self.output_stride_row = 0
            self.output_stride_head = 0
            self.output_stride_dim = 0
        else:
            self.output_stride_row = int(output_stride[0])
            self.output_stride_head = int(output_stride[1])
            self.output_stride_dim = int(output_stride[2])
        self.out_lse_stride_row = int(out_lse_stride[0])
        self.out_lse_stride_head = int(out_lse_stride[1])
        self.has_sink = bool(has_sink)
        self.topk = int(topk)
        # DSV4 dual-cache (has_extra) prefill onto MG. All default to current
        # behavior apart from the shared outer-scale runtime scalar:
        # has_extra=False const_expr-elides every extra-section arm in _body,
        # row_xor=False keeps the s6_xv_nope_mg_dsv4 address arithmetic textually
        # unchanged. The union spans num_main_tiles main chunks (gathered from the
        # main cache) then ceil(extra_section_len/64) extra chunks (gathered from
        # the extra cache, page_block_size=pbs_extra).
        self.has_extra = bool(has_extra)
        if (
            traits.model_type == ModelType.GLM_NEXT
            and traits.compute_mode == ComputeMode.FP8
            and self.has_extra
        ):
            raise ValueError("GLM_NEXT FP8 prefill does not support has_extra=True")
        self.pbs_extra = int(pbs_extra)
        self.num_main_tiles = int(num_main_tiles)
        self.extra_topk = int(extra_topk)
        self.extra_indices_stride_row = int(extra_indices_stride0)
        self.row_xor = bool(row_xor)
        self.head_offset = int(head_offset)
        self.valid_hpb = int(traits.hpb if valid_hpb is None else valid_hpb)
        self.pack_hilo_rows = bool(pack_hilo_rows)
        self.fuse_mxfp8_wo = bool(fuse_mxfp8_wo)
        self.mxfp8_heads_per_group = int(mxfp8_heads_per_group)
        self.mxfp8_cos_sin_stride = int(mxfp8_cos_sin_stride)
        # MG head-group count (1 for heads==16, 2 for heads % 32 == 0). Derived
        # from the layout (heads_per_cta // hpb) and threaded as a compile-time
        # const so every group-1 op const_expr-elides for n_hg==1.
        self.mg_n_hg = int(layout.heads_per_cta // traits.hpb)
        self.math_threads = int(traits.math_threads)
        self.block_threads = _PREFILL_BLOCK_THREADS
        # H32 register-pool policy: give the CUTLASS 4.6 DSV4 FP8 trace eight
        # more math-warp registers while returning the same amount from the IO
        # warpgroup. Keep the budget pinned to the exact topk512 specialization;
        # every other trace retains the 232/32 split.
        self.use_h32_240_24_reg_budget = bool(
            int(traits.model_type) == int(ModelType.DSV4)
            and int(traits.compute_mode) == int(ComputeMode.FP8)
            and int(traits.scale_format) == int(ScaleFormat.UE8M0_BYTE)
            and not bool(traits.fp8_rope)
            and self.num_heads == 32
            and self.mg_n_hg == 2
            and self.valid_hpb == 16
            and self.num_tiles == 8
            and self.page_block_size == 64
            and self.topk == 512
            and self.replicate_h == 1
            and self.q_stride_row == 16384
            and self.q_stride_head == 512
            and self.q_stride_dim == 1
            and self.indices_stride_row == 512
            and self.output_stride_row == 16384
            and self.output_stride_head == 512
            and self.output_stride_dim == 1
            and self.out_lse_stride_row == 32
            and self.out_lse_stride_head == 1
            and not self.has_sink
            and not self.has_extra
            and self.pbs_extra == 1
            and self.num_main_tiles == 0
            and self.extra_topk == 0
            and self.extra_indices_stride_row == 512
            and not self.row_xor
            and self.head_offset == 0
            and not self.pack_hilo_rows
            and not self.fuse_mxfp8_wo
        )

    @cute.jit
    def __call__(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            output,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
        ).launch(
            grid=(num_tokens * Int32(self.replicate_h), 1, 1),
            block=[self.block_threads, 1, 1],
            # This is a one-CTA/SM warp-specialized kernel.  Emit the same
            # launch bound as the native implementation so ptxas can honor the
            # IO-warp setmaxnreg.dec / math-warp setmaxnreg.inc contract instead
            # of imposing the 384-thread static ~168-register ceiling on every
            # warp.  The bound is compile-time metadata and does not affect
            # graph capture or replay state.
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.jit
    def call_dual(
        self,
        q_all: cute.Tensor,  # (T, heads, D_QK) bf16
        kv_cache_u8: cute.Tensor,  # flat u8 MAIN cache
        indices: cute.Tensor,  # (T, topk) int32 MAIN indices
        topk_length: cute.Tensor,  # (T,) int32 per-token MAIN valid length
        attn_sink: cute.Tensor,  # (heads,) f32 (dummy 1-elem when no sink)
        output: cute.Tensor,  # (T, heads, D_V) bf16
        out_lse: cute.Tensor,  # (T, heads) f32 base-2 LSE
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,  # MAIN per-block byte stride
        extra_kv_cache_u8: cute.Tensor,  # flat u8 EXTRA cache (DSV4 dual-cache)
        extra_indices: cute.Tensor,  # (T, extra_topk) int32
        extra_topk_length: cute.Tensor,  # (T,) int32 per-token EXTRA valid length
        stride_extra_kv_block: Int64,  # EXTRA per-block byte stride
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        # DUAL-CACHE entry (DSV4 dual-cache prefill onto MG): the dispatcher selects
        # this (entry=kernel.call_dual) only when has_extra=True, so its DISTINCT
        # mangled name never collides with the single-cache __call__.
        # Launches the 14-param @cute.kernel (self.kernel_dual), which shares the
        # body via _body(has_extra=True, row_xor=self.row_xor). The extra device
        # args are appended AFTER stride_kv_block in the order:
        # extra_kv_cache_u8, extra_indices, extra_topk_length, stride_extra_kv_block.
        self.kernel_dual(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            output,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            stride_extra_kv_block,
        ).launch(
            grid=(num_tokens * Int32(self.replicate_h), 1, 1),
            block=[self.block_threads, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.jit
    def call_mxfp8(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        positions: cute.Tensor,
        cos_sin_cache: cute.Tensor,
        mxfp8_values: cute.Tensor,
        mxfp8_scale_rows: cute.Tensor,
        mxfp8_scale_phys: cute.Tensor,
        mxfp8_tokens: Int32,
        mxfp8_m_tiles: Int32,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel_mxfp8(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            positions,
            cos_sin_cache,
            mxfp8_values,
            mxfp8_scale_rows,
            mxfp8_scale_phys,
            mxfp8_tokens,
            mxfp8_m_tiles,
        ).launch(
            grid=(num_tokens * Int32(self.replicate_h), 1, 1),
            block=[self.block_threads, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.jit
    def call_dual_mxfp8(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        positions: cute.Tensor,
        cos_sin_cache: cute.Tensor,
        mxfp8_values: cute.Tensor,
        mxfp8_scale_rows: cute.Tensor,
        mxfp8_scale_phys: cute.Tensor,
        mxfp8_tokens: Int32,
        mxfp8_m_tiles: Int32,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel_dual_mxfp8(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            stride_extra_kv_block,
            positions,
            cos_sin_cache,
            mxfp8_values,
            mxfp8_scale_rows,
            mxfp8_scale_phys,
            mxfp8_tokens,
            mxfp8_m_tiles,
        ).launch(
            grid=(num_tokens * Int32(self.replicate_h), 1, 1),
            block=[self.block_threads, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
    ):
        # SINGLE-CACHE @cute.kernel (10 device params): the DSV4-main /
        # DSV4-BF16 / GLM MG prefill path. Threads dummy extra args (aliased to the
        # main tensors) into the shared body with has_extra=False so the
        # extra-section code is fully const_expr-elided.
        self._body(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            output,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            kv_cache_u8,
            indices,
            topk_length,
            stride_kv_block,
            has_extra=False,
            row_xor=False,
        )

    @cute.kernel
    def kernel_dual(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
    ):
        # DUAL-CACHE @cute.kernel (14 device params): threads the real extra-section
        # args into the shared body (has_extra=True, row_xor=self.row_xor).
        self._body(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            output,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            stride_extra_kv_block,
            has_extra=True,
            row_xor=cutlass.const_expr(self.row_xor),
        )

    @cute.kernel
    def kernel_mxfp8(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        positions: cute.Tensor,
        cos_sin_cache: cute.Tensor,
        mxfp8_values: cute.Tensor,
        mxfp8_scale_rows: cute.Tensor,
        mxfp8_scale_phys: cute.Tensor,
        mxfp8_tokens: Int32,
        mxfp8_m_tiles: Int32,
    ):
        self._body(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            q_all,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            kv_cache_u8,
            indices,
            topk_length,
            stride_kv_block,
            has_extra=False,
            row_xor=False,
            fuse_mxfp8_wo=True,
            positions=positions,
            cos_sin_cache=cos_sin_cache,
            mxfp8_values=mxfp8_values,
            mxfp8_scale_rows=mxfp8_scale_rows,
            mxfp8_scale_phys=mxfp8_scale_phys,
            mxfp8_tokens=mxfp8_tokens,
            mxfp8_m_tiles=mxfp8_m_tiles,
        )

    @cute.kernel
    def kernel_dual_mxfp8(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        positions: cute.Tensor,
        cos_sin_cache: cute.Tensor,
        mxfp8_values: cute.Tensor,
        mxfp8_scale_rows: cute.Tensor,
        mxfp8_scale_phys: cute.Tensor,
        mxfp8_tokens: Int32,
        mxfp8_m_tiles: Int32,
    ):
        self._body(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            q_all,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            stride_extra_kv_block,
            has_extra=True,
            row_xor=cutlass.const_expr(self.row_xor),
            fuse_mxfp8_wo=True,
            positions=positions,
            cos_sin_cache=cos_sin_cache,
            mxfp8_values=mxfp8_values,
            mxfp8_scale_rows=mxfp8_scale_rows,
            mxfp8_scale_phys=mxfp8_scale_phys,
            mxfp8_tokens=mxfp8_tokens,
            mxfp8_m_tiles=mxfp8_m_tiles,
        )

    @cute.jit
    def _body(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        *,
        has_extra: cutlass.Constexpr = False,
        row_xor: cutlass.Constexpr = False,
        fuse_mxfp8_wo: cutlass.Constexpr = False,
        positions=None,
        cos_sin_cache=None,
        mxfp8_values=None,
        mxfp8_scale_rows=None,
        mxfp8_scale_phys=None,
        mxfp8_tokens=Int32(0),
        mxfp8_m_tiles=Int32(0),
    ):
        t = self.traits
        L = self.layout
        tid = Int32(cute.arch.thread_idx()[0])
        lane = cute.arch.lane_idx()
        warp_id = tid >> Int32(5)
        block_x, _, _ = cute.arch.block_idx()
        block_x = Int32(block_x)
        rep_h = Int32(self.replicate_h)
        token_idx = block_x // rep_h
        h_tile = block_x - token_idx * rep_h
        head_base = Int32(self.head_offset) + h_tile * Int32(L.heads_per_cta)

        bf16_qk = cutlass.const_expr(t.compute_mode == ComputeMode.BF16)
        # Keep BF16 Q-RoPE resident in registers for every MG regime, matching
        # the native kernel.  The one-CTA launch bound gives math warps the
        # intended dynamic register budget, so the old SWA/C128 shared-memory
        # restore specialization is no longer needed.  This remains a fully
        # compile-time choice with no graph-replay state or allocation.
        reload_bf16_qrope = cutlass.const_expr(False)
        # GLM (ARBITRARY_FP32) const_expr arm: post-MMA fp32 QK scale, GLM 2-pass
        # W XV, V==nope (no XV-rope), 656/528 KV geometry, KV-rope from global/L2,
        # Q-rope registerized (aliased onto W_FP8). DSV4 is the scale_format==0 /
        # has_extra arm and is byte-identical.
        is_glm = cutlass.const_expr(
            t.model_type in (ModelType.GLM_NSA, ModelType.GLM_NEXT, ModelType.DSV41)
        )
        is_dsv41 = cutlass.const_expr(t.model_type == ModelType.DSV41)
        has_rope = cutlass.const_expr(t.d_rope > 0)
        # NVFP4 (E2M1 + E4M3 group-16) GLM-family arm: BF16-QK with native
        # in-register dequant, BF16 P.V staged in the dead W_FP8 region, and
        # the 432B/288B record geometry. is_glm stays true for NVFP4 so the
        # shared GLM staging (io gather / kv_sc absence / q_rope alias) applies.
        is_nvfp4 = cutlass.const_expr(t.scale_format == ScaleFormat.NVFP4_E4M3)
        dsv41_fp8_pv = cutlass.const_expr(
            t.model_type == ModelType.DSV41 and t.fp8_internal
        )
        is_glm_next_fp8 = cutlass.const_expr(
            t.model_type == ModelType.GLM_NEXT
            and not bf16_qk
            and t.scale_format == ScaleFormat.ARBITRARY_FP32
            and t.num_scales == 4
            and t.n_v_chunks == 4
            and t.nt_per_warp_xv == 2
            and not self.pack_hilo_rows
            and not has_extra
            and L.w_fp8_bufs >= 4
        )
        fast_glm_arb = cutlass.const_expr(
            is_glm
            and not is_dsv41
            and not is_glm_next_fp8
            and t.scale_format == ScaleFormat.ARBITRARY_FP32
            and t.num_scales == 4
            and t.n_v_chunks == 4
            and not self.pack_hilo_rows
            and L.w_fp8_bufs >= 4
        )
        q_head_dim = cutlass.const_expr(t.d_nope + t.d_rope)
        # Compile-time head-group count: 1 (heads==16) or 2 (heads % 32 == 0). All
        # group-1 work below const_expr-elides when n_hg==1 (single-group MG).
        n_hg = cutlass.const_expr(self.mg_n_hg)

        smem = cutlass_utils.SmemAllocator()
        SharedStorage = get_prefill_mg_shared_storage_cls(t, n_hg)
        st = smem.allocate(SharedStorage)

        kv_fp8_addr = shared_ptr_to_u32(st.kv_fp8.data_ptr())
        reduce_addr = shared_ptr_to_u32(st.reduce.data_ptr())
        w_fp8_addr = shared_ptr_to_u32(st.w_fp8.data_ptr())
        # GLM has no kv_sc footer (its fp32 scales are inline), EXCEPT the
        # NVFP4 per-token latent-scale mode and V4.1 FP8 PV, which stage the
        # post-normalization DSV4-compatible UE8M0 scales.
        if cutlass.const_expr(
            is_glm and not t.latent_scale_per_token and not dsv41_fp8_pv
        ):
            kv_sc_addr = Int32(0)
        else:
            kv_sc_addr = shared_ptr_to_u32(st.kv_sc.data_ptr())
        if cutlass.const_expr(dsv41_fp8_pv):
            kv_ratio_addr = shared_ptr_to_u32(st.kv_ratio.data_ptr())
        else:
            kv_ratio_addr = Int32(0)

        if cutlass.const_expr(bf16_qk):
            # BF16 Q-RoPE scratch aliases W_FP8 and is reloaded between tiles.
            q_nope_bf16_addr = shared_ptr_to_u32(st.q_nope_bf16.data_ptr())
            q_fp8_addr = Int32(0)
            q_rope_addr = w_fp8_addr
            q_sc_view_all = None
        else:
            q_nope_bf16_addr = Int32(0)
            q_fp8_addr = shared_ptr_to_u32(st.q_fp8.data_ptr())
            # GLM FP8 registerizes Q-rope: its scratch ALIASES W_FP8 (S0-only),
            # exactly like the BF16 path. DSV4 FP8 keeps a dedicated q_rope field.
            if cutlass.const_expr(is_glm):
                q_rope_addr = w_fp8_addr
            else:
                q_rope_addr = shared_ptr_to_u32(st.q_rope.data_ptr())
            q_sc_view_all = st.q_sc.get_tensor(cute.make_layout(int(L.q_sc_bytes // 4)))

        amax_view = st.reduce.get_tensor(
            cute.make_layout(int(L.reduce_group_bytes // 4))
        )
        w_head_sc_view_all = st.w_head_sc.get_tensor(
            cute.make_layout(int(L.w_head_sc_bytes // 4))
        )

        is_io = warp_id >= Int32(self.math_threads // 32)
        hybrid_dsv41_kv = cutlass.const_expr(
            is_dsv41 and not dsv41_fp8_pv and L.kv_fp8_buf_bytes < t.bi * 544
        )

        kv_fp8_buf = Int32(L.kv_fp8_buf_bytes)
        kv_sc_buf = Int32(L.kv_sc_buf_bytes)
        kv_ratio_buf = Int32(L.kv_ratio_buf_bytes)

        q_fp8_g0 = q_fp8_addr
        q_fp8_g1 = q_fp8_addr + Int32(L.q_fp8_group_bytes)
        q_rope_g0 = q_rope_addr
        q_rope_g1 = q_rope_addr + Int32(L.q_rope_group_bytes)
        q_nope_bf16_g0 = q_nope_bf16_addr
        q_nope_bf16_g1 = q_nope_bf16_addr + Int32(L.q_nope_bf16_group_bytes)
        reduce_g0 = reduce_addr
        reduce_g1 = reduce_addr + Int32(L.reduce_group_bytes)
        # GLM calls the per-group decode s6_xv_nope, which expects a CONTIGUOUS
        # per-group W_FP8 double-buffer [parity0(hpb)][parity1(hpb)] addressed by
        # ``(vc&1)*hpb*w_fp8_stride``. So each GLM group gets its own
        # 2*w_fp8_group_bytes slab (the total is identical to the DSV4 MG
        # [par0:g0,g1][par1:g0,g1] interleave; only the per-group base differs).
        glm_w_fp8_g0 = w_fp8_addr
        glm_w_fp8_g1 = w_fp8_addr + Int32(2 * L.w_fp8_group_bytes)

        if cutlass.const_expr(not bf16_qk):
            q_sc_g0 = cute.make_tensor(
                q_sc_view_all.iterator, cute.make_layout(int(L.q_sc_group_bytes // 4))
            )
            q_sc_g1 = cute.make_tensor(
                q_sc_view_all.iterator + Int32(L.q_sc_group_bytes // 4),
                cute.make_layout(int(L.q_sc_group_bytes // 4)),
            )
        w_head_sc_g0 = cute.make_tensor(
            w_head_sc_view_all.iterator,
            cute.make_layout(int(L.w_head_sc_group_bytes // 4)),
        )
        w_head_sc_g1 = cute.make_tensor(
            w_head_sc_view_all.iterator + Int32(L.w_head_sc_group_bytes // 4),
            cute.make_layout(int(L.w_head_sc_group_bytes // 4)),
        )

        mbar_base = st.mbar.data_ptr()
        n_buf = int(L.kv_bufs)
        mbar_arrive_count = prefill_full_mbar_arrive_count(
            int(t.bi),
            _PREFILL_IO_THREADS,
            dsv41_bf16=bool(is_dsv41 and not dsv41_fp8_pv),
        )
        if tid == Int32(0):
            if cutlass.const_expr(is_dsv41 and not dsv41_fp8_pv):
                # Dedicated mbarriers for DSV4.1 BF16:
                #   [0..1]: SWA full (IO arrive count = min(bi, io_threads))
                #   [2..4]: Indexed NVFP4 3-stage full
                #   [5..7]: Indexed NVFP4 3-stage empty (math_threads)
                #   [8..9]: SWA 2-stage empty for mg_n_hg==1 (math_threads)
                for s in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(mbar_base + s, Int32(mbar_arrive_count))
                for s in cutlass.range_constexpr(3):
                    cute.arch.mbarrier_init(
                        mbar_base + Int32(2 + s), Int32(mbar_arrive_count)
                    )
                    cute.arch.mbarrier_init(
                        mbar_base + Int32(5 + s), Int32(self.math_threads)
                    )
                for s in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(
                        mbar_base + Int32(8 + s), Int32(self.math_threads)
                    )
            else:
                for s in cutlass.range_constexpr(n_buf):
                    cute.arch.mbarrier_init(mbar_base + s, Int32(mbar_arrive_count))
                    if cutlass.const_expr(is_glm_next_fp8):
                        cute.arch.mbarrier_init(
                            mbar_base + n_buf + s, Int32(self.math_threads)
                        )
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        section_len = Int32(topk_length[token_idx])
        if section_len < Int32(0):
            section_len = Int32(0)
        if section_len > Int32(self.topk):
            section_len = Int32(self.topk)
        is_empty_row = section_len == Int32(0)
        actual_tiles = (section_len + Int32(_CAND_WINDOW - 1)) // Int32(_CAND_WINDOW)

        # Dual-cache (has_extra) union: run only the exact valid tiles for both
        # sections (active_main_tiles = ceil(section_len/64), num_extra_tiles =
        # ceil(extra_section_len/64)) so short/causal rows (Chunk 0, empty rows)
        # exit immediately after valid tiles instead of executing padded tiles.
        active_main_tiles = actual_tiles
        if cutlass.const_expr(has_extra):
            extra_total = Int32(self.extra_topk)
            extra_section_len = Int32(extra_topk_length[token_idx])
            if cutlass.const_expr(is_dsv41 and not dsv41_fp8_pv):
                extra_section_len = cute.arch.make_warp_uniform(extra_section_len)
            if extra_section_len < Int32(0):
                extra_section_len = Int32(0)
            if extra_section_len > extra_total:
                extra_section_len = extra_total
            is_empty_row = is_empty_row and (extra_section_len == Int32(0))
            num_extra_tiles = (extra_section_len + Int32(_CAND_WINDOW - 1)) // Int32(
                _CAND_WINDOW
            )
            if cutlass.const_expr(is_dsv41 and not dsv41_fp8_pv):
                num_extra_tiles = cute.arch.make_warp_uniform(num_extra_tiles)
            loop_tiles = active_main_tiles + num_extra_tiles
        else:
            extra_section_len = section_len
            num_extra_tiles = Int32(0)
            loop_tiles = actual_tiles

        topk_row = cute.make_tensor(
            indices.iterator + token_idx.to(Int64) * Int64(self.indices_stride_row),
            cute.make_layout(self.topk),
        )
        # extra_indices for THIS token row (DSV4 dual-cache). Built ONLY when
        # has_extra; const_expr-elided so the no-extra trace never references it.
        if cutlass.const_expr(has_extra):
            extra_row = cute.make_tensor(
                extra_indices.iterator
                + token_idx.to(Int64) * Int64(self.extra_indices_stride_row),
                cute.make_layout(self.extra_topk),
            )
        else:
            extra_row = topk_row
        q_token = cute.make_tensor(
            q_all.iterator + token_idx.to(Int64) * Int64(self.q_stride_row),
            cute.make_layout(
                (self.num_heads, q_head_dim),
                stride=(self.q_stride_head, self.q_stride_dim),
            ),
        )
        warp_first_cand = warp_id * Int32(8)
        use_240_24_reg_budget = cutlass.const_expr(
            self.use_h32_240_24_reg_budget or is_glm_next_fp8
        )

        if is_io:
            if cutlass.const_expr(use_240_24_reg_budget):
                cute.arch.setmaxregister_decrease(_H32_IO_REGS)
            else:
                cute.arch.setmaxregister_decrease(_IO_REGS)
            io_lane = tid - Int32(self.math_threads)

            # PROLOGUE: gather tile 0. When has_extra and active_main_tiles==0
            # (empty SWA section with active indexed keys), tile 0 comes from
            # the EXTRA cache; otherwise it comes from MAIN. DSV4.1 BF16 owns
            # its full SWA + 3-stage indexed pipeline below.
            if cutlass.const_expr(not (is_dsv41 and not dsv41_fp8_pv)):
                if loop_tiles > Int32(0):
                    if cutlass.const_expr(has_extra) and active_main_tiles == Int32(0):
                        g_end0 = Int32(_CAND_WINDOW)
                        if g_end0 > extra_section_len:
                            g_end0 = extra_section_len
                        if cutlass.const_expr(is_dsv41):
                            io_issue_gather_glm_mg(
                                extra_kv_cache_u8,
                                extra_row,
                                kv_fp8_addr,
                                mbar_base,
                                Int32(0),
                                g_end0,
                                Int32(self.pbs_extra),
                                stride_extra_kv_block,
                                io_lane,
                                bi=t.bi,
                                kv_smem_stride=(
                                    L.kv_smem_stride if dsv41_fp8_pv else 304
                                ),
                                io_threads=_PREFILL_IO_THREADS,
                                scale_format=t.scale_format,
                                fp8_rope=t.fp8_rope,
                                has_rope=has_rope,
                                kv_sc_dst_addr=kv_sc_addr,
                                dsv41=True,
                                dsv41_swa=False,
                                dsv41_fp8=dsv41_fp8_pv,
                                ratio_dst_addr=kv_ratio_addr,
                                ratio_stride=L.kv_ratio_stride,
                            )
                        else:
                            io_issue_gather_dsv4_nope(
                                extra_kv_cache_u8,
                                extra_row,
                                kv_fp8_addr,
                                kv_sc_addr,
                                mbar_base,
                                Int32(0),
                                g_end0,
                                Int32(self.pbs_extra),
                                stride_extra_kv_block,
                                io_lane,
                                bi=t.bi,
                                kv_smem_stride=L.kv_smem_stride,
                                io_threads=_PREFILL_IO_THREADS,
                            )
                    else:
                        g_end0 = Int32(_CAND_WINDOW)
                        if g_end0 > section_len:
                            g_end0 = section_len
                        if cutlass.const_expr(is_glm or is_dsv41):
                            io_issue_gather_glm_mg(
                                kv_cache_u8,
                                topk_row,
                                kv_fp8_addr,
                                mbar_base,
                                Int32(0),
                                g_end0,
                                Int32(self.page_block_size),
                                stride_kv_block,
                                io_lane,
                                bi=t.bi,
                                kv_smem_stride=(544 if is_dsv41 else L.kv_smem_stride),
                                io_threads=_PREFILL_IO_THREADS,
                                scale_format=t.scale_format,
                                fp8_rope=t.fp8_rope,
                                has_rope=has_rope,
                                per_token_latent_scale=t.latent_scale_per_token,
                                kv_sc_dst_addr=kv_sc_addr,
                                dsv41=t.model_type == ModelType.DSV41,
                                dsv41_fp8=dsv41_fp8_pv,
                                ratio_dst_addr=kv_ratio_addr,
                                ratio_stride=L.kv_ratio_stride,
                            )
                        else:
                            io_issue_gather_dsv4_nope(
                                kv_cache_u8,
                                topk_row,
                                kv_fp8_addr,
                                kv_sc_addr,
                                mbar_base,
                                Int32(0),
                                g_end0,
                                Int32(self.page_block_size),
                                stride_kv_block,
                                io_lane,
                                bi=t.bi,
                                kv_smem_stride=L.kv_smem_stride,
                                io_threads=_PREFILL_IO_THREADS,
                            )

            if cutlass.const_expr(is_glm_next_fp8):
                # True double-buffered IO pipeline: prefetch tile 1 into buf 1
                # immediately after tile 0, then wait on math empty mbarriers
                # instead of blocking all 384 threads at barrier_id=1.
                if loop_tiles > Int32(1):
                    g_start1 = Int32(_CAND_WINDOW)
                    g_end1 = g_start1 + Int32(_CAND_WINDOW)
                    if g_end1 > section_len:
                        g_end1 = section_len
                    io_issue_gather_glm_mg(
                        kv_cache_u8,
                        topk_row,
                        kv_fp8_addr + kv_fp8_buf,
                        mbar_base + Int32(1),
                        g_start1,
                        g_end1,
                        Int32(self.page_block_size),
                        stride_kv_block,
                        io_lane,
                        bi=t.bi,
                        kv_smem_stride=L.kv_smem_stride,
                        io_threads=_PREFILL_IO_THREADS,
                        scale_format=t.scale_format,
                        fp8_rope=False,
                        has_rope=False,
                        per_token_latent_scale=False,
                        kv_sc_dst_addr=kv_sc_addr,
                        dsv41=False,
                        dsv41_fp8=False,
                        ratio_dst_addr=kv_ratio_addr,
                        ratio_stride=L.kv_ratio_stride,
                    )
                for lc in cutlass.range(loop_tiles, unroll=1):
                    ci_done = Int32(lc)
                    buf_done = ci_done & Int32(1)
                    phase_done = (ci_done >> Int32(1)) & Int32(1)
                    cute.arch.mbarrier_wait(
                        mbar_base + Int32(n_buf) + buf_done, phase=phase_done
                    )
                    next_lc = ci_done + Int32(2)
                    if next_lc < loop_tiles:
                        g_start = next_lc * Int32(_CAND_WINDOW)
                        g_end = g_start + Int32(_CAND_WINDOW)
                        if g_end > section_len:
                            g_end = section_len
                        io_issue_gather_glm_mg(
                            kv_cache_u8,
                            topk_row,
                            kv_fp8_addr + buf_done * kv_fp8_buf,
                            mbar_base + buf_done,
                            g_start,
                            g_end,
                            Int32(self.page_block_size),
                            stride_kv_block,
                            io_lane,
                            bi=t.bi,
                            kv_smem_stride=L.kv_smem_stride,
                            io_threads=_PREFILL_IO_THREADS,
                            scale_format=t.scale_format,
                            fp8_rope=False,
                            has_rope=False,
                            per_token_latent_scale=False,
                            kv_sc_dst_addr=kv_sc_addr,
                            dsv41=False,
                            dsv41_fp8=False,
                            ratio_dst_addr=kv_ratio_addr,
                            ratio_stride=L.kv_ratio_stride,
                        )
            elif cutlass.const_expr(is_dsv41 and not dsv41_fp8_pv):
                idx_slot_bytes = Int32(t.bi * 304)
                swa_slot_bytes = Int32(t.bi * 544)
                idx_phys_offset = Int32(0)
                if active_main_tiles > Int32(0):
                    if cutlass.const_expr(hybrid_dsv41_kv):
                        idx_phys_offset = Int32(2)
                    else:
                        last_swa_buf = (active_main_tiles - Int32(1)) & Int32(1)
                        if last_swa_buf == Int32(0):
                            idx_phys_offset = Int32(2)

                if active_main_tiles > Int32(0):
                    g_end0 = Int32(_CAND_WINDOW)
                    if g_end0 > section_len:
                        g_end0 = section_len
                    io_issue_gather_glm_mg(
                        kv_cache_u8,
                        topk_row,
                        kv_fp8_addr,
                        mbar_base,
                        Int32(0),
                        g_end0,
                        Int32(self.page_block_size),
                        stride_kv_block,
                        io_lane,
                        bi=t.bi,
                        kv_smem_stride=544,
                        io_threads=_PREFILL_IO_THREADS,
                        scale_format=t.scale_format,
                        fp8_rope=False,
                        has_rope=False,
                        dsv41=True,
                        dsv41_swa=True,
                        dsv41_fp8=False,
                    )
                    if cutlass.const_expr(hybrid_dsv41_kv):
                        for lc_io_swa in cutlass.range(active_main_tiles, unroll=1):
                            next_swa = Int32(lc_io_swa) + Int32(1)
                            if cutlass.const_expr(has_extra):
                                if (
                                    next_swa == active_main_tiles
                                    and num_extra_tiles > Int32(0)
                                ):
                                    # Slot 2 [38912..58368) is disjoint from SWA
                                    # [0..34816), overlapping Indexed tile 0 with
                                    # the final SWA tile.
                                    g_end_i0 = Int32(_CAND_WINDOW)
                                    if g_end_i0 > extra_section_len:
                                        g_end_i0 = extra_section_len
                                    io_issue_gather_glm_mg(
                                        extra_kv_cache_u8,
                                        extra_row,
                                        kv_fp8_addr + Int32(2) * idx_slot_bytes,
                                        mbar_base + Int32(2),
                                        Int32(0),
                                        g_end_i0,
                                        Int32(self.pbs_extra),
                                        stride_extra_kv_block,
                                        io_lane,
                                        bi=t.bi,
                                        kv_smem_stride=304,
                                        io_threads=_PREFILL_IO_THREADS,
                                        scale_format=t.scale_format,
                                        fp8_rope=False,
                                        has_rope=False,
                                        dsv41=True,
                                        dsv41_swa=False,
                                        dsv41_fp8=False,
                                    )
                            cute.arch.barrier(
                                barrier_id=1, number_of_threads=self.block_threads
                            )
                            if next_swa < active_main_tiles:
                                mbar_slot = next_swa & Int32(1)
                                g_start = next_swa * Int32(_CAND_WINDOW)
                                g_end = g_start + Int32(_CAND_WINDOW)
                                if g_end > section_len:
                                    g_end = section_len
                                io_issue_gather_glm_mg(
                                    kv_cache_u8,
                                    topk_row,
                                    kv_fp8_addr,
                                    mbar_base + mbar_slot,
                                    g_start,
                                    g_end,
                                    Int32(self.page_block_size),
                                    stride_kv_block,
                                    io_lane,
                                    bi=t.bi,
                                    kv_smem_stride=544,
                                    io_threads=_PREFILL_IO_THREADS,
                                    scale_format=t.scale_format,
                                    fp8_rope=False,
                                    has_rope=False,
                                    dsv41=True,
                                    dsv41_swa=True,
                                    dsv41_fp8=False,
                                )
                    else:
                        if active_main_tiles > Int32(1):
                            g_start1 = Int32(_CAND_WINDOW)
                            g_end1 = g_start1 + Int32(_CAND_WINDOW)
                            if g_end1 > section_len:
                                g_end1 = section_len
                            io_issue_gather_glm_mg(
                                kv_cache_u8,
                                topk_row,
                                kv_fp8_addr + swa_slot_bytes,
                                mbar_base + Int32(1),
                                g_start1,
                                g_end1,
                                Int32(self.page_block_size),
                                stride_kv_block,
                                io_lane,
                                bi=t.bi,
                                kv_smem_stride=544,
                                io_threads=_PREFILL_IO_THREADS,
                                scale_format=t.scale_format,
                                fp8_rope=False,
                                has_rope=False,
                                dsv41=True,
                                dsv41_swa=True,
                                dsv41_fp8=False,
                            )
                        if active_main_tiles > Int32(2):
                            empty_bar = mbar_base + Int32(8)
                            for lc_io_swa_rem in cutlass.range(
                                active_main_tiles - Int32(2), unroll=1
                            ):
                                done_swa = Int32(lc_io_swa_rem)
                                b_swa = done_swa & Int32(1)
                                p_swa = (done_swa >> Int32(1)) & Int32(1)
                                cute.arch.mbarrier_wait(empty_bar + b_swa, phase=p_swa)
                                next_swa = done_swa + Int32(2)
                                g_start = next_swa * Int32(_CAND_WINDOW)
                                g_end = g_start + Int32(_CAND_WINDOW)
                                if g_end > section_len:
                                    g_end = section_len
                                io_issue_gather_glm_mg(
                                    kv_cache_u8,
                                    topk_row,
                                    kv_fp8_addr + b_swa * swa_slot_bytes,
                                    mbar_base + b_swa,
                                    g_start,
                                    g_end,
                                    Int32(self.page_block_size),
                                    stride_kv_block,
                                    io_lane,
                                    bi=t.bi,
                                    kv_smem_stride=544,
                                    io_threads=_PREFILL_IO_THREADS,
                                    scale_format=t.scale_format,
                                    fp8_rope=False,
                                    has_rope=False,
                                    dsv41=True,
                                    dsv41_swa=True,
                                    dsv41_fp8=False,
                                )
                        if cutlass.const_expr(has_extra):
                            if num_extra_tiles > Int32(0):
                                if active_main_tiles > Int32(1):
                                    prev_swa = active_main_tiles - Int32(2)
                                    pb_swa = prev_swa & Int32(1)
                                    pp_swa = (prev_swa >> Int32(1)) & Int32(1)
                                    cute.arch.mbarrier_wait(
                                        mbar_base + Int32(8) + pb_swa, phase=pp_swa
                                    )
                                g_end_i0 = Int32(_CAND_WINDOW)
                                if g_end_i0 > extra_section_len:
                                    g_end_i0 = extra_section_len
                                io_issue_gather_glm_mg(
                                    extra_kv_cache_u8,
                                    extra_row,
                                    kv_fp8_addr + idx_phys_offset * idx_slot_bytes,
                                    mbar_base + Int32(2),
                                    Int32(0),
                                    g_end_i0,
                                    Int32(self.pbs_extra),
                                    stride_extra_kv_block,
                                    io_lane,
                                    bi=t.bi,
                                    kv_smem_stride=304,
                                    io_threads=_PREFILL_IO_THREADS,
                                    scale_format=t.scale_format,
                                    fp8_rope=False,
                                    has_rope=False,
                                    dsv41=True,
                                    dsv41_swa=False,
                                    dsv41_fp8=False,
                                )
                                cute.arch.barrier(
                                    barrier_id=1, number_of_threads=self.block_threads
                                )

                if cutlass.const_expr(has_extra):
                    if num_extra_tiles > Int32(0):
                        if active_main_tiles == Int32(0):
                            g_end_i0 = Int32(_CAND_WINDOW)
                            if g_end_i0 > extra_section_len:
                                g_end_i0 = extra_section_len
                            io_issue_gather_glm_mg(
                                extra_kv_cache_u8,
                                extra_row,
                                kv_fp8_addr,
                                mbar_base + Int32(2),
                                Int32(0),
                                g_end_i0,
                                Int32(self.pbs_extra),
                                stride_extra_kv_block,
                                io_lane,
                                bi=t.bi,
                                kv_smem_stride=304,
                                io_threads=_PREFILL_IO_THREADS,
                                scale_format=t.scale_format,
                                fp8_rope=False,
                                has_rope=False,
                                dsv41=True,
                                dsv41_swa=False,
                                dsv41_fp8=False,
                            )
                        if num_extra_tiles > Int32(1):
                            phys1 = Int32(1) + idx_phys_offset
                            if phys1 >= Int32(3):
                                phys1 = phys1 - Int32(3)
                            g_start_i1 = Int32(_CAND_WINDOW)
                            g_end_i1 = g_start_i1 + Int32(_CAND_WINDOW)
                            if g_end_i1 > extra_section_len:
                                g_end_i1 = extra_section_len
                            io_issue_gather_glm_mg(
                                extra_kv_cache_u8,
                                extra_row,
                                kv_fp8_addr + phys1 * idx_slot_bytes,
                                mbar_base + Int32(3),
                                g_start_i1,
                                g_end_i1,
                                Int32(self.pbs_extra),
                                stride_extra_kv_block,
                                io_lane,
                                bi=t.bi,
                                kv_smem_stride=304,
                                io_threads=_PREFILL_IO_THREADS,
                                scale_format=t.scale_format,
                                fp8_rope=False,
                                has_rope=False,
                                dsv41=True,
                                dsv41_swa=False,
                                dsv41_fp8=False,
                            )
                        if num_extra_tiles > Int32(2):
                            phys2 = Int32(2) + idx_phys_offset
                            if phys2 >= Int32(3):
                                phys2 = phys2 - Int32(3)
                            g_start_i2 = Int32(2 * _CAND_WINDOW)
                            g_end_i2 = g_start_i2 + Int32(_CAND_WINDOW)
                            if g_end_i2 > extra_section_len:
                                g_end_i2 = extra_section_len
                            io_issue_gather_glm_mg(
                                extra_kv_cache_u8,
                                extra_row,
                                kv_fp8_addr + phys2 * idx_slot_bytes,
                                mbar_base + Int32(4),
                                g_start_i2,
                                g_end_i2,
                                Int32(self.pbs_extra),
                                stride_extra_kv_block,
                                io_lane,
                                bi=t.bi,
                                kv_smem_stride=304,
                                io_threads=_PREFILL_IO_THREADS,
                                scale_format=t.scale_format,
                                fp8_rope=False,
                                has_rope=False,
                                dsv41=True,
                                dsv41_swa=False,
                                dsv41_fp8=False,
                            )
                        if num_extra_tiles > Int32(3):
                            empty_bar = mbar_base + Int32(5)
                            io_slot = Int32(0)
                            io_phase = Int32(0)
                            for lc_io_idx_rem in cutlass.range(
                                num_extra_tiles - Int32(3), unroll=1
                            ):
                                cute.arch.mbarrier_wait(
                                    empty_bar + io_slot, phase=io_phase
                                )
                                next_cis = Int32(lc_io_idx_rem) + Int32(3)
                                phys_s = io_slot + idx_phys_offset
                                if phys_s >= Int32(3):
                                    phys_s = phys_s - Int32(3)
                                g_start = next_cis * Int32(_CAND_WINDOW)
                                g_end = g_start + Int32(_CAND_WINDOW)
                                if g_end > extra_section_len:
                                    g_end = extra_section_len
                                io_issue_gather_glm_mg(
                                    extra_kv_cache_u8,
                                    extra_row,
                                    kv_fp8_addr + phys_s * idx_slot_bytes,
                                    mbar_base + Int32(2) + io_slot,
                                    g_start,
                                    g_end,
                                    Int32(self.pbs_extra),
                                    stride_extra_kv_block,
                                    io_lane,
                                    bi=t.bi,
                                    kv_smem_stride=304,
                                    io_threads=_PREFILL_IO_THREADS,
                                    scale_format=t.scale_format,
                                    fp8_rope=False,
                                    has_rope=False,
                                    dsv41=True,
                                    dsv41_swa=False,
                                    dsv41_fp8=False,
                                )
                                io_slot = io_slot + Int32(1)
                                if io_slot == Int32(3):
                                    io_slot = Int32(0)
                                    io_phase = io_phase ^ Int32(1)
            else:
                for lc in cutlass.range(loop_tiles, unroll=1):
                    next_lc = Int32(lc) + Int32(1)
                    if next_lc < loop_tiles:
                        buf = next_lc & Int32(1)
                        if cutlass.const_expr(has_extra):
                            if next_lc >= active_main_tiles:
                                cis = next_lc - active_main_tiles
                                g_start = cis * Int32(_CAND_WINDOW)
                                g_end = g_start + Int32(_CAND_WINDOW)
                                if g_end > extra_section_len:
                                    g_end = extra_section_len
                                if cutlass.const_expr(is_dsv41):
                                    io_issue_gather_glm_mg(
                                        extra_kv_cache_u8,
                                        extra_row,
                                        kv_fp8_addr + buf * kv_fp8_buf,
                                        mbar_base + buf,
                                        g_start,
                                        g_end,
                                        Int32(self.pbs_extra),
                                        stride_extra_kv_block,
                                        io_lane,
                                        bi=t.bi,
                                        kv_smem_stride=(
                                            L.kv_smem_stride if dsv41_fp8_pv else 304
                                        ),
                                        io_threads=_PREFILL_IO_THREADS,
                                        scale_format=t.scale_format,
                                        fp8_rope=t.fp8_rope,
                                        has_rope=has_rope,
                                        kv_sc_dst_addr=kv_sc_addr + buf * kv_sc_buf,
                                        dsv41=True,
                                        dsv41_swa=False,
                                        dsv41_fp8=dsv41_fp8_pv,
                                        ratio_dst_addr=kv_ratio_addr
                                        + buf * kv_ratio_buf,
                                        ratio_stride=L.kv_ratio_stride,
                                    )
                                else:
                                    io_issue_gather_dsv4_nope(
                                        extra_kv_cache_u8,
                                        extra_row,
                                        kv_fp8_addr + buf * kv_fp8_buf,
                                        kv_sc_addr + buf * kv_sc_buf,
                                        mbar_base + buf,
                                        g_start,
                                        g_end,
                                        Int32(self.pbs_extra),
                                        stride_extra_kv_block,
                                        io_lane,
                                        bi=t.bi,
                                        kv_smem_stride=L.kv_smem_stride,
                                        io_threads=_PREFILL_IO_THREADS,
                                    )
                            else:
                                g_start = next_lc * Int32(_CAND_WINDOW)
                                g_end = g_start + Int32(_CAND_WINDOW)
                                if g_end > section_len:
                                    g_end = section_len
                                if cutlass.const_expr(is_dsv41):
                                    io_issue_gather_glm_mg(
                                        kv_cache_u8,
                                        topk_row,
                                        kv_fp8_addr + buf * kv_fp8_buf,
                                        mbar_base + buf,
                                        g_start,
                                        g_end,
                                        Int32(self.page_block_size),
                                        stride_kv_block,
                                        io_lane,
                                        bi=t.bi,
                                        kv_smem_stride=544,
                                        io_threads=_PREFILL_IO_THREADS,
                                        scale_format=t.scale_format,
                                        fp8_rope=t.fp8_rope,
                                        has_rope=has_rope,
                                        kv_sc_dst_addr=kv_sc_addr + buf * kv_sc_buf,
                                        dsv41=True,
                                        dsv41_swa=True,
                                        dsv41_fp8=dsv41_fp8_pv,
                                        ratio_dst_addr=kv_ratio_addr
                                        + buf * kv_ratio_buf,
                                        ratio_stride=L.kv_ratio_stride,
                                    )
                                else:
                                    io_issue_gather_dsv4_nope(
                                        kv_cache_u8,
                                        topk_row,
                                        kv_fp8_addr + buf * kv_fp8_buf,
                                        kv_sc_addr + buf * kv_sc_buf,
                                        mbar_base + buf,
                                        g_start,
                                        g_end,
                                        Int32(self.page_block_size),
                                        stride_kv_block,
                                        io_lane,
                                        bi=t.bi,
                                        kv_smem_stride=L.kv_smem_stride,
                                        io_threads=_PREFILL_IO_THREADS,
                                    )
                        else:
                            g_start = next_lc * Int32(_CAND_WINDOW)
                            g_end = g_start + Int32(_CAND_WINDOW)
                            if g_end > section_len:
                                g_end = section_len
                            if cutlass.const_expr(is_glm):
                                io_issue_gather_glm_mg(
                                    kv_cache_u8,
                                    topk_row,
                                    kv_fp8_addr + buf * kv_fp8_buf,
                                    mbar_base + buf,
                                    g_start,
                                    g_end,
                                    Int32(self.page_block_size),
                                    stride_kv_block,
                                    io_lane,
                                    bi=t.bi,
                                    kv_smem_stride=(
                                        544 if is_dsv41 else L.kv_smem_stride
                                    ),
                                    io_threads=_PREFILL_IO_THREADS,
                                    scale_format=t.scale_format,
                                    fp8_rope=t.fp8_rope,
                                    has_rope=has_rope,
                                    per_token_latent_scale=t.latent_scale_per_token,
                                    kv_sc_dst_addr=kv_sc_addr + buf * kv_sc_buf,
                                    dsv41=t.model_type == ModelType.DSV41,
                                    dsv41_fp8=dsv41_fp8_pv,
                                    ratio_dst_addr=kv_ratio_addr + buf * kv_ratio_buf,
                                    ratio_stride=L.kv_ratio_stride,
                                )
                            else:
                                io_issue_gather_dsv4_nope(
                                    kv_cache_u8,
                                    topk_row,
                                    kv_fp8_addr + buf * kv_fp8_buf,
                                    kv_sc_addr + buf * kv_sc_buf,
                                    mbar_base + buf,
                                    g_start,
                                    g_end,
                                    Int32(self.page_block_size),
                                    stride_kv_block,
                                    io_lane,
                                    bi=t.bi,
                                    kv_smem_stride=L.kv_smem_stride,
                                    io_threads=_PREFILL_IO_THREADS,
                                )
                    cute.arch.barrier(
                        barrier_id=1, number_of_threads=self.block_threads
                    )

        else:
            if cutlass.const_expr(use_240_24_reg_budget):
                cute.arch.setmaxregister_increase(_H32_MATH_REGS)
            else:
                cute.arch.setmaxregister_increase(_MATH_REGS)
            n_acc_tiles = int(t.n_v_chunks) * int(t.nt_per_warp_xv)
            if cutlass.const_expr(bf16_qk):
                vec_q = cutlass.const_expr(
                    self.q_stride_dim == 1
                    and self.q_stride_head % 8 == 0
                    and t.d_nope % 8 == 0
                    and t.d_rope % 8 == 0
                )
                # S0 (BF16): stage Q-NoPE and Q-RoPE in shared memory using
                # streaming (.cs) 128-bit vector loads when aligned. For
                # RoPE-free DSV4.1, skip loading Q altogether on empty rows.
                if cutlass.const_expr(not has_rope):
                    if loop_tiles > Int32(0):
                        s0_load_q_bf16_to_smem_mg(
                            q_token,
                            q_nope_bf16_g0,
                            q_nope_bf16_g1,
                            q_rope_g0,
                            q_rope_g1,
                            head_base,
                            tid,
                            d_nope=t.d_nope,
                            d_rope=t.d_rope,
                            hpb=t.hpb,
                            q_nope_bf16_stride=L.q_nope_bf16_stride,
                            q_rope_stride=L.q_rope_stride,
                            num_threads=self.math_threads,
                            barrier_id=2,
                            n_hg=n_hg,
                            valid_hpb=self.valid_hpb,
                            vec_q=vec_q,
                            q_stride_head=self.q_stride_head,
                        )
                else:
                    s0_load_q_bf16_to_smem_mg(
                        q_token,
                        q_nope_bf16_g0,
                        q_nope_bf16_g1,
                        q_rope_g0,
                        q_rope_g1,
                        head_base,
                        tid,
                        d_nope=t.d_nope,
                        d_rope=t.d_rope,
                        hpb=t.hpb,
                        q_nope_bf16_stride=L.q_nope_bf16_stride,
                        q_rope_stride=L.q_rope_stride,
                        num_threads=self.math_threads,
                        barrier_id=2,
                        n_hg=n_hg,
                        valid_hpb=self.valid_hpb,
                        vec_q=vec_q,
                        q_stride_head=self.q_stride_head,
                    )
                if cutlass.const_expr(is_nvfp4 and has_rope):
                    # NVFP4 QK-RoPE uses the GLM B-operand packing, so keep the
                    # Q-rope A operands as the GLM-style register ARRAYS (not
                    # the DSV4 scalar snapshot). W_FP8 is then free for the
                    # BF16 P staging in S5/S6.
                    q_rope_regs0 = preload_q_rope_regs_mg(
                        q_rope_g0,
                        lane,
                        d_rope=t.d_rope,
                        q_rope_stride=L.q_rope_stride,
                    )
                    if cutlass.const_expr(n_hg == 2):
                        q_rope_regs1 = preload_q_rope_regs_mg(
                            q_rope_g1,
                            lane,
                            d_rope=t.d_rope,
                            q_rope_stride=L.q_rope_stride,
                        )
                    else:
                        q_rope_regs1 = q_rope_regs0  # never read when n_hg==1.
                    cute.arch.barrier(barrier_id=2, number_of_threads=self.math_threads)
                elif cutlass.const_expr(not is_nvfp4 and not reload_bf16_qrope):
                    (
                        q000,
                        q001,
                        q002,
                        q003,
                        q010,
                        q011,
                        q012,
                        q013,
                        q020,
                        q021,
                        q022,
                        q023,
                        q030,
                        q031,
                        q032,
                        q033,
                    ) = preload_q_rope_regs_mg(
                        q_rope_g0,
                        lane,
                        d_rope=t.d_rope,
                        q_rope_stride=L.q_rope_stride,
                    )
                    if cutlass.const_expr(n_hg == 2):
                        (
                            q100,
                            q101,
                            q102,
                            q103,
                            q110,
                            q111,
                            q112,
                            q113,
                            q120,
                            q121,
                            q122,
                            q123,
                            q130,
                            q131,
                            q132,
                            q133,
                        ) = preload_q_rope_regs_mg(
                            q_rope_g1,
                            lane,
                            d_rope=t.d_rope,
                            q_rope_stride=L.q_rope_stride,
                        )
                    else:
                        # Group 1 is const-expr elided, but bind its scalar
                        # operands so both specializations trace one function.
                        q100, q101, q102, q103 = q000, q001, q002, q003
                        q110, q111, q112, q113 = q010, q011, q012, q013
                        q120, q121, q122, q123 = q020, q021, q022, q023
                        q130, q131, q132, q133 = q030, q031, q032, q033
                    cute.arch.barrier(barrier_id=2, number_of_threads=self.math_threads)
            else:
                if cutlass.const_expr(
                    is_glm_next_fp8
                    and self.q_stride_dim == 1
                    and self.q_stride_head % 8 == 0
                    and self.q_stride_row % 8 == 0
                ):
                    if loop_tiles > Int32(0):
                        s0_quantize_q_to_smem_glm_next_mg(
                            q_token,
                            q_fp8_g0,
                            q_fp8_g1,
                            q_sc_g0,
                            q_sc_g1,
                            head_base,
                            Int32(self.valid_hpb),
                            sm_scale_log2,
                            tid,
                            quant_tile=t.quant_tile,
                            num_scales=t.num_scales,
                            hpb=t.hpb,
                            q_nope_stride=t.q_nope_stride,
                            num_threads=self.math_threads,
                            barrier_id=2,
                            n_hg=n_hg,
                        )
                else:
                    s0_quantize_q_to_smem(
                        q_token,
                        q_fp8_g0,
                        q_sc_g0,
                        q_rope_g0,
                        amax_view,
                        head_base,
                        Int32(self.valid_hpb),
                        tid,
                        d_nope=t.d_nope,
                        d_rope=t.d_rope,
                        d_qk=t.d_nope + t.d_rope,
                        quant_tile=t.quant_tile,
                        num_scales=t.num_scales,
                        hpb=t.hpb,
                        q_nope_stride=t.q_nope_stride,
                        q_rope_stride=L.q_rope_stride,
                        num_threads=self.math_threads,
                        barrier_id=2,
                        fused_subgroup_quant=fast_glm_arb,
                    )
                    if cutlass.const_expr(n_hg == 2):
                        s0_quantize_q_to_smem(
                            q_token,
                            q_fp8_g1,
                            q_sc_g1,
                            q_rope_g1,
                            amax_view,
                            head_base + Int32(t.hpb),
                            Int32(t.hpb),
                            tid,
                            d_nope=t.d_nope,
                            d_rope=t.d_rope,
                            d_qk=t.d_nope + t.d_rope,
                            quant_tile=t.quant_tile,
                            num_scales=t.num_scales,
                            hpb=t.hpb,
                            q_nope_stride=t.q_nope_stride,
                            q_rope_stride=L.q_rope_stride,
                            num_threads=self.math_threads,
                            barrier_id=2,
                            fused_subgroup_quant=fast_glm_arb,
                        )
                if cutlass.const_expr(is_glm and has_rope):
                    # GLM FP8 registerizes Q-rope (the smem scratch aliases W_FP8,
                    # only live in S0/XV-free): preload the bf16 Q-rope A operands
                    # to registers, then sync so W_FP8 is free for S6 -- exactly
                    # like the BF16 path. DSV4 FP8 keeps Q-rope in smem (no preload).
                    q_rope_regs0 = preload_q_rope_regs_mg(
                        q_rope_g0,
                        lane,
                        d_rope=t.d_rope,
                        q_rope_stride=L.q_rope_stride,
                    )
                    if cutlass.const_expr(n_hg == 2):
                        q_rope_regs1 = preload_q_rope_regs_mg(
                            q_rope_g1,
                            lane,
                            d_rope=t.d_rope,
                            q_rope_stride=L.q_rope_stride,
                        )
                    else:
                        q_rope_regs1 = q_rope_regs0  # never read when n_hg==1.
                    cute.arch.barrier(barrier_id=2, number_of_threads=self.math_threads)

            acc0_frag = cute.make_rmem_tensor(n_acc_tiles * 4, Float32)
            acc1_frag = cute.make_rmem_tensor(n_acc_tiles * 4, Float32)
            rope0_frag = cute.make_rmem_tensor(4, Float32)
            rope1_frag = cute.make_rmem_tensor(4, Float32)
            gsum0_frag = cute.make_rmem_tensor(2, Float32)
            gsum1_frag = cute.make_rmem_tensor(2, Float32)
            gmax0_frag = cute.make_rmem_tensor(2, Float32)
            gmax1_frag = cute.make_rmem_tensor(2, Float32)
            for k in cutlass.range_constexpr(n_acc_tiles * 4):
                acc0_frag[k] = Float32(0.0)
                acc1_frag[k] = Float32(0.0)
            for k in cutlass.range_constexpr(4):
                rope0_frag[k] = Float32(0.0)
                rope1_frag[k] = Float32(0.0)
            gsum0_frag[0] = Float32(0.0)
            gsum0_frag[1] = Float32(0.0)
            gsum1_frag[0] = Float32(0.0)
            gsum1_frag[1] = Float32(0.0)
            gmax0_frag[0] = Float32(-1e30)
            gmax0_frag[1] = Float32(-1e30)
            gmax1_frag[0] = Float32(-1e30)
            gmax1_frag[1] = Float32(-1e30)

            if cutlass.const_expr(not (is_dsv41 and not dsv41_fp8_pv)):
                if loop_tiles > Int32(0):
                    cute.arch.mbarrier_wait(mbar_base, phase=0)

            if cutlass.const_expr(is_dsv41 and not dsv41_fp8_pv):
                qk0_frag = cute.make_rmem_tensor(4, Float32)
                qk1_frag = cute.make_rmem_tensor(4, Float32)
                idx_slot_bytes = Int32(t.bi * 304)
                swa_slot_bytes = Int32(t.bi * 544)
                sm_p_g0 = w_fp8_addr
                sm_p_g1 = w_fp8_addr + Int32(L.sm_p_full_stride * t.hpb * 2)

                idx_phys_offset = Int32(0)
                if active_main_tiles > Int32(0):
                    if cutlass.const_expr(hybrid_dsv41_kv):
                        idx_phys_offset = Int32(2)
                    else:
                        last_swa_buf = (active_main_tiles - Int32(1)) & Int32(1)
                        if last_swa_buf == Int32(0):
                            idx_phys_offset = Int32(2)

                # ---- SWA tiles ----
                if active_main_tiles > Int32(0):
                    for lc_swa in cutlass.range(active_main_tiles, unroll=1):
                        ci_swa = Int32(lc_swa)
                        buf_swa = ci_swa & Int32(1)
                        phase_swa = (ci_swa >> Int32(1)) & Int32(1)
                        cute.arch.mbarrier_wait(mbar_base + buf_swa, phase=phase_swa)
                        if cutlass.const_expr(hybrid_dsv41_kv):
                            kv_swa_b = kv_fp8_addr
                        else:
                            kv_swa_b = kv_fp8_addr + buf_swa * swa_slot_bytes
                        _run_dsv41_bf16_tile(
                            q_nope_bf16_g0,
                            q_nope_bf16_g1,
                            kv_swa_b,
                            reduce_addr,
                            w_fp8_addr,
                            acc0_frag,
                            acc1_frag,
                            qk0_frag,
                            qk1_frag,
                            gsum0_frag,
                            gsum1_frag,
                            gmax0_frag,
                            gmax1_frag,
                            sm_scale_log2,
                            warp_first_cand,
                            warp_id,
                            lane,
                            num_scales=t.num_scales,
                            quant_tile=t.quant_tile,
                            n_v_chunks=t.n_v_chunks,
                            nt_per_warp_xv=t.nt_per_warp_xv,
                            n_acc_tiles=n_acc_tiles,
                            bi=t.bi,
                            hpb=t.hpb,
                            valid_hpb=self.valid_hpb,
                            q_nope_bf16_stride=L.q_nope_bf16_stride,
                            sm_p_full_stride=L.sm_p_full_stride,
                            reduce_group_bytes=L.reduce_group_bytes,
                            math_threads=self.math_threads,
                            swa=True,
                            n_hg=n_hg,
                        )
                        cute.arch.fence_view_async_shared()
                        if cutlass.const_expr(hybrid_dsv41_kv):
                            cute.arch.barrier(
                                barrier_id=1, number_of_threads=self.block_threads
                            )
                        else:
                            cute.arch.mbarrier_arrive(mbar_base + Int32(8) + buf_swa)
                    if cutlass.const_expr(not hybrid_dsv41_kv and has_extra):
                        if num_extra_tiles > Int32(0):
                            cute.arch.barrier(
                                barrier_id=1, number_of_threads=self.block_threads
                            )

                # ---- Indexed NVFP4 3-stage register-recycled pipeline ----
                if cutlass.const_expr(has_extra):
                    if num_extra_tiles > Int32(0):
                        cur_slot = Int32(0)
                        nxt_slot = Int32(1)
                        nxt_phase = Int32(0)

                        # Prologue: QK(0) -> reg-only S3(0) -> S4_max(0) + BAR(3).
                        cute.arch.mbarrier_wait(mbar_base + Int32(2), phase=0)
                        kv_cur0 = kv_fp8_addr + idx_phys_offset * idx_slot_bytes
                        qk0_p = [
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        ]
                        qk1_p = [
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        ]
                        qk0_p, qk1_p, valid_ballot = s1_qk_dsv41_source_mg2(
                            qk0_p,
                            qk1_p,
                            q_nope_bf16_g0,
                            q_nope_bf16_g1,
                            kv_cur0,
                            warp_first_cand,
                            lane,
                            num_scales=t.num_scales,
                            quant_tile=t.quant_tile,
                            q_nope_bf16_stride=L.q_nope_bf16_stride,
                            swa=False,
                            n_hg=n_hg,
                        )
                        qk0_frag[0], qk0_frag[1], qk0_frag[2], qk0_frag[3] = (
                            qk0_p[0],
                            qk0_p[1],
                            qk0_p[2],
                            qk0_p[3],
                        )
                        if cutlass.const_expr(n_hg == 2):
                            qk1_frag[0], qk1_frag[1], qk1_frag[2], qk1_frag[3] = (
                                qk1_p[0],
                                qk1_p[1],
                                qk1_p[2],
                                qk1_p[3],
                            )
                        s3_mask_and_scale_dsv41_mg2(
                            qk0_frag,
                            qk1_frag,
                            valid_ballot,
                            sm_scale_log2,
                            lane,
                            n_hg=n_hg,
                            valid_hpb=self.valid_hpb,
                        )
                        s4_max_store_dsv41_mg2(
                            qk0_frag,
                            qk1_frag,
                            reduce_addr,
                            warp_id,
                            lane,
                            hpb=t.hpb,
                            reduce_group_bytes=L.reduce_group_bytes,
                            num_threads=self.math_threads,
                            barrier_id=3,
                            n_hg=n_hg,
                            valid_hpb=self.valid_hpb,
                        )

                        # Steady state: S4_exp_pack(t) -> BAR(3) ->
                        # [PV(t, ks=0..1) -> wait(t+1) -> interleaved PV(t, ks=2..3)+QK(t+1)]
                        # -> arrive(empty[t]) -> S3(t+1) -> S4_max(t+1) -> BAR(3).
                        if num_extra_tiles > Int32(1):
                            for _lc_idx in cutlass.range(
                                num_extra_tiles - Int32(1), unroll=1
                            ):
                                s4_exp_rescale_pack_dsv41_mg2(
                                    qk0_frag,
                                    qk1_frag,
                                    acc0_frag,
                                    acc1_frag,
                                    gsum0_frag,
                                    gsum1_frag,
                                    gmax0_frag,
                                    gmax1_frag,
                                    reduce_addr,
                                    w_fp8_addr,
                                    warp_id,
                                    lane,
                                    hpb=t.hpb,
                                    n_acc_tiles=n_acc_tiles,
                                    sm_p_stride=L.sm_p_full_stride,
                                    reduce_group_bytes=L.reduce_group_bytes,
                                    num_threads=self.math_threads,
                                    barrier_id=3,
                                    n_hg=n_hg,
                                    valid_hpb=self.valid_hpb,
                                )
                                phys_cur = cur_slot + idx_phys_offset
                                if phys_cur >= Int32(3):
                                    phys_cur = phys_cur - Int32(3)
                                phys_nxt = nxt_slot + idx_phys_offset
                                if phys_nxt >= Int32(3):
                                    phys_nxt = phys_nxt - Int32(3)
                                kv_cur = kv_fp8_addr + phys_cur * idx_slot_bytes
                                kv_nxt = kv_fp8_addr + phys_nxt * idx_slot_bytes

                                valid_ballot = s6_s1_pv_qk_interleaved_indexed_mg2(
                                    acc0_frag,
                                    acc1_frag,
                                    qk0_frag,
                                    qk1_frag,
                                    sm_p_g0,
                                    sm_p_g1,
                                    q_nope_bf16_g0,
                                    q_nope_bf16_g1,
                                    kv_cur,
                                    kv_nxt,
                                    mbar_base + Int32(2) + nxt_slot,
                                    nxt_phase,
                                    warp_first_cand,
                                    warp_id,
                                    lane,
                                    num_scales=t.num_scales,
                                    quant_tile=t.quant_tile,
                                    n_v_chunks=t.n_v_chunks,
                                    nt_per_warp_xv=t.nt_per_warp_xv,
                                    n_acc_tiles=n_acc_tiles,
                                    bi=t.bi,
                                    n_warps=8,
                                    q_nope_bf16_stride=L.q_nope_bf16_stride,
                                    sm_p_stride=L.sm_p_full_stride,
                                    n_hg=n_hg,
                                )
                                # Release cur_slot immediately for IO tile t+3.
                                cute.arch.fence_view_async_shared()
                                cute.arch.mbarrier_arrive(
                                    mbar_base + Int32(5) + cur_slot
                                )
                                s3_mask_and_scale_dsv41_mg2(
                                    qk0_frag,
                                    qk1_frag,
                                    valid_ballot,
                                    sm_scale_log2,
                                    lane,
                                    n_hg=n_hg,
                                    valid_hpb=self.valid_hpb,
                                )
                                s4_max_store_dsv41_mg2(
                                    qk0_frag,
                                    qk1_frag,
                                    reduce_addr,
                                    warp_id,
                                    lane,
                                    hpb=t.hpb,
                                    reduce_group_bytes=L.reduce_group_bytes,
                                    num_threads=self.math_threads,
                                    barrier_id=3,
                                    n_hg=n_hg,
                                    valid_hpb=self.valid_hpb,
                                )
                                cur_slot = nxt_slot
                                nxt_slot = nxt_slot + Int32(1)
                                if nxt_slot == Int32(3):
                                    nxt_slot = Int32(0)
                                    nxt_phase = nxt_phase ^ Int32(1)

                        # Epilogue: drain final Indexed tile (num_extra_tiles - 1).
                        s4_exp_rescale_pack_dsv41_mg2(
                            qk0_frag,
                            qk1_frag,
                            acc0_frag,
                            acc1_frag,
                            gsum0_frag,
                            gsum1_frag,
                            gmax0_frag,
                            gmax1_frag,
                            reduce_addr,
                            w_fp8_addr,
                            warp_id,
                            lane,
                            hpb=t.hpb,
                            n_acc_tiles=n_acc_tiles,
                            sm_p_stride=L.sm_p_full_stride,
                            reduce_group_bytes=L.reduce_group_bytes,
                            num_threads=self.math_threads,
                            barrier_id=3,
                            n_hg=n_hg,
                            valid_hpb=self.valid_hpb,
                        )
                        phys_last = cur_slot + idx_phys_offset
                        if phys_last >= Int32(3):
                            phys_last = phys_last - Int32(3)
                        kv_last = kv_fp8_addr + phys_last * idx_slot_bytes
                        acc0_ep = [
                            [
                                acc0_frag[at * 4 + 0],
                                acc0_frag[at * 4 + 1],
                                acc0_frag[at * 4 + 2],
                                acc0_frag[at * 4 + 3],
                            ]
                            for at in range(n_acc_tiles)
                        ]
                        acc1_ep = [
                            [
                                acc1_frag[at * 4 + 0],
                                acc1_frag[at * 4 + 1],
                                acc1_frag[at * 4 + 2],
                                acc1_frag[at * 4 + 3],
                            ]
                            for at in range(n_acc_tiles)
                        ]
                        acc0_ep, acc1_ep = s6_xv_dsv41_source_mg2(
                            acc0_ep,
                            acc1_ep,
                            sm_p_g0,
                            sm_p_g1,
                            kv_last,
                            warp_id,
                            lane,
                            n_v_chunks=t.n_v_chunks,
                            v_chunk=t.quant_tile,
                            bi=t.bi,
                            n_warps=8,
                            nt_per_warp_xv=t.nt_per_warp_xv,
                            sm_p_stride=L.sm_p_full_stride,
                            swa=False,
                            n_hg=n_hg,
                        )
                        for at in cutlass.range_constexpr(n_acc_tiles):
                            acc0_frag[at * 4 + 0] = acc0_ep[at][0]
                            acc0_frag[at * 4 + 1] = acc0_ep[at][1]
                            acc0_frag[at * 4 + 2] = acc0_ep[at][2]
                            acc0_frag[at * 4 + 3] = acc0_ep[at][3]
                        if cutlass.const_expr(n_hg == 2):
                            for at in cutlass.range_constexpr(n_acc_tiles):
                                acc1_frag[at * 4 + 0] = acc1_ep[at][0]
                                acc1_frag[at * 4 + 1] = acc1_ep[at][1]
                                acc1_frag[at * 4 + 2] = acc1_ep[at][2]
                                acc1_frag[at * 4 + 3] = acc1_ep[at][3]
            elif cutlass.const_expr(is_glm_next_fp8):
                if loop_tiles > Int32(0):
                    q_sc_g0_addr = shared_ptr_to_u32(q_sc_g0.iterator)
                    q_sc_g1_addr = shared_ptr_to_u32(q_sc_g1.iterator)
                    w_head_sc_base = shared_ptr_to_u32(w_head_sc_view_all.iterator)
                    _run_glm_next_fp8_pipelined(
                        topk_row,
                        q_fp8_g0,
                        q_fp8_g1,
                        q_sc_g0_addr,
                        q_sc_g1_addr,
                        kv_fp8_addr,
                        kv_fp8_buf,
                        reduce_addr,
                        w_fp8_addr,
                        w_head_sc_base,
                        mbar_base,
                        acc0_frag,
                        acc1_frag,
                        gsum0_frag,
                        gsum1_frag,
                        gmax0_frag,
                        gmax1_frag,
                        sm_scale_log2,
                        section_len,
                        loop_tiles,
                        warp_first_cand,
                        warp_id,
                        lane,
                        num_scales=t.num_scales,
                        quant_tile=t.quant_tile,
                        n_v_chunks=t.n_v_chunks,
                        hpb=t.hpb,
                        n_acc_tiles=n_acc_tiles,
                        kv_smem_stride=L.kv_smem_stride,
                        q_nope_stride=t.q_nope_stride,
                        reduce_group_bytes=L.reduce_group_bytes,
                        n_buf=n_buf,
                        num_threads=self.math_threads,
                        barrier_id=3,
                        n_hg=n_hg,
                        valid_hpb=self.valid_hpb,
                        skip_scale=cutlass.const_expr(
                            self.q_stride_dim == 1
                            and self.q_stride_head % 8 == 0
                            and self.q_stride_row % 8 == 0
                        ),
                    )
            else:
                for lc in cutlass.range(loop_tiles, unroll=1):
                    ci = Int32(lc)
                    split_cand_start = ci * Int32(_CAND_WINDOW)
                    sec_len_now = section_len
                    if cutlass.const_expr(has_extra):
                        if ci >= active_main_tiles:
                            cis = ci - active_main_tiles
                            split_cand_start = cis * Int32(_CAND_WINDOW)
                            sec_len_now = extra_section_len
                    split_cand_end = split_cand_start + Int32(_CAND_WINDOW)
                    if split_cand_end > sec_len_now:
                        split_cand_end = sec_len_now
                    buf = ci & Int32(1)
                    kv_fp8_b = kv_fp8_addr + buf * kv_fp8_buf
                    kv_sc_b = kv_sc_addr + buf * kv_sc_buf
                    index_base_ptr = get_ptr_as_int64(topk_row, split_cand_start)
                    if cutlass.const_expr(has_extra):
                        if ci >= active_main_tiles:
                            index_base_ptr = get_ptr_as_int64(
                                extra_row, split_cand_start
                            )

                    if cutlass.const_expr(
                        is_glm
                        and not is_dsv41
                        and not fast_glm_arb
                        and not is_glm_next_fp8
                    ):
                        zero_end = split_cand_end
                        if sec_len_now < zero_end:
                            zero_end = sec_len_now
                        entry = tid // Int32(4)
                        if entry < Int32(t.bi):
                            index = _ld_valid_global_index_i32(
                                index_base_ptr, entry, zero_end - split_cand_start
                            )
                            if index < Int32(0):
                                for chunk in cutlass.range_constexpr(
                                    L.kv_smem_stride // 16
                                ):
                                    offset = (tid % Int32(4)) * Int32(4) + Int32(
                                        chunk * 16
                                    )
                                    st_shared_u32(
                                        kv_fp8_b
                                        + entry * Int32(L.kv_smem_stride)
                                        + offset,
                                        Uint32(0),
                                    )
                        cute.arch.barrier(
                            barrier_id=3, number_of_threads=self.math_threads
                        )

                    rope_cache = kv_cache_u8
                    rope_pbs = Int32(self.page_block_size)
                    rope_stride = stride_kv_block
                    rope_delta = Int64(0)
                    if cutlass.const_expr(has_extra):
                        if ci >= active_main_tiles:
                            rope_pbs = Int32(self.pbs_extra)
                            rope_stride = stride_extra_kv_block
                            rope_delta = get_ptr_as_int64(
                                extra_kv_cache_u8, Int64(0)
                            ) - get_ptr_as_int64(kv_cache_u8, Int64(0))

                    acc0 = [
                        [
                            acc0_frag[at * 4 + 0],
                            acc0_frag[at * 4 + 1],
                            acc0_frag[at * 4 + 2],
                            acc0_frag[at * 4 + 3],
                        ]
                        for at in range(n_acc_tiles)
                    ]
                    rope0 = [rope0_frag[0], rope0_frag[1], rope0_frag[2], rope0_frag[3]]
                    gs0 = [gsum0_frag[0], gsum0_frag[1]]
                    qk0 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                    acc1 = [
                        [
                            acc1_frag[at * 4 + 0],
                            acc1_frag[at * 4 + 1],
                            acc1_frag[at * 4 + 2],
                            acc1_frag[at * 4 + 3],
                        ]
                        for at in range(n_acc_tiles)
                    ]
                    rope1 = [rope1_frag[0], rope1_frag[1], rope1_frag[2], rope1_frag[3]]
                    gs1 = [gsum1_frag[0], gsum1_frag[1]]
                    qk1 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]

                    if cutlass.const_expr(dsv41_fp8_pv):
                        s0_normalize_dsv41_kv_to_fp8(
                            kv_fp8_b,
                            kv_ratio_addr + buf * kv_ratio_buf,
                            warp_id,
                            lane,
                            bi=t.bi,
                            kv_smem_stride=L.kv_smem_stride,
                            ratio_smem_stride=L.kv_ratio_stride,
                            math_warps=8,
                        )
                        cute.arch.barrier(
                            barrier_id=3, number_of_threads=self.math_threads
                        )
                        qk0, qk1 = s1_qk_nope_bf16_mg2(
                            qk0,
                            qk1,
                            q_nope_bf16_g0,
                            q_nope_bf16_g1,
                            kv_fp8_b,
                            kv_sc_b,
                            warp_first_cand,
                            lane,
                            num_scales=t.num_scales,
                            quant_tile=t.quant_tile,
                            q_nope_bf16_stride=L.q_nope_bf16_stride,
                            kv_smem_stride=L.kv_smem_stride,
                            scale_bytes_per_token=8,
                            n_hg=n_hg,
                        )
                    elif cutlass.const_expr(is_nvfp4):
                        qk0, qk1 = s1_qk_nope_nvfp4_bf16_mg2(
                            qk0,
                            qk1,
                            q_nope_bf16_g0,
                            q_nope_bf16_g1,
                            kv_fp8_b,
                            warp_first_cand,
                            lane,
                            latent_scale,
                            num_scales=t.num_scales,
                            quant_tile=t.quant_tile,
                            q_nope_bf16_stride=L.q_nope_bf16_stride,
                            kv_smem_stride=L.kv_smem_stride,
                            n_hg=n_hg,
                            latent_scale_per_token=t.latent_scale_per_token,
                            kv_sc_base_addr=kv_sc_b,
                        )
                        if cutlass.const_expr(has_rope):
                            qk0, qk1 = s2_qk_rope_regs_mg_glm(
                                qk0,
                                qk1,
                                q_rope_regs0,
                                q_rope_regs1,
                                rope_cache,
                                index_base_ptr,
                                warp_first_cand,
                                lane,
                                rope_pbs,
                                rope_stride,
                                d_rope=t.d_rope,
                                n_hg=n_hg,
                                valid_hpb=self.valid_hpb,
                                scale_format=t.scale_format,
                                fp8_rope=t.fp8_rope,
                            )
                    elif cutlass.const_expr(bf16_qk):
                        if cutlass.const_expr(reload_bf16_qrope):
                            if ci > Int32(0):
                                reload_q_rope_bf16_to_smem_mg(
                                    q_token,
                                    q_rope_g0,
                                    q_rope_g1,
                                    head_base,
                                    tid,
                                    d_nope=t.d_nope,
                                    d_rope=t.d_rope,
                                    q_rope_stride=L.q_rope_stride,
                                    hpb=t.hpb,
                                    num_threads=self.math_threads,
                                    barrier_id=2,
                                    n_hg=n_hg,
                                    valid_hpb=self.valid_hpb,
                                )
                        rope_entry = warp_first_cand + (lane >> Int32(2))
                        rope_idx = _ld_valid_global_index_i32(
                            index_base_ptr,
                            rope_entry,
                            split_cand_end - split_cand_start,
                        )
                        rope_base = _dsv4_rope_base_off(
                            rope_idx, Int32(self.page_block_size), stride_kv_block
                        )
                        rope_base_ptr = get_ptr_as_int64(kv_cache_u8, rope_base)
                        if cutlass.const_expr(has_extra):
                            if ci >= active_main_tiles:
                                rope_base = _dsv4_rope_base_off(
                                    rope_idx,
                                    Int32(self.pbs_extra),
                                    stride_extra_kv_block,
                                )
                                rope_base_ptr = get_ptr_as_int64(
                                    extra_kv_cache_u8, rope_base
                                )
                        kv_rope_regs = prefetch_kv_rope_regs_dsv4(
                            rope_base_ptr, lane, d_rope=t.d_rope
                        )
                        qk0, qk1 = s1_qk_nope_bf16_mg2(
                            qk0,
                            qk1,
                            q_nope_bf16_g0,
                            q_nope_bf16_g1,
                            kv_fp8_b,
                            kv_sc_b,
                            warp_first_cand,
                            lane,
                            num_scales=t.num_scales,
                            quant_tile=t.quant_tile,
                            q_nope_bf16_stride=L.q_nope_bf16_stride,
                            kv_smem_stride=L.kv_smem_stride,
                            scale_bytes_per_token=8,
                            n_hg=n_hg,
                        )
                        if cutlass.const_expr(reload_bf16_qrope):
                            qk0, qk1 = s2_qk_rope_shared_prefetched_mg_dsv4(
                                qk0,
                                qk1,
                                q_rope_g0,
                                q_rope_g1,
                                kv_rope_regs,
                                lane,
                                d_rope=t.d_rope,
                                q_rope_stride=L.q_rope_stride,
                                n_hg=n_hg,
                            )
                        else:
                            qk0, qk1 = s2_qk_rope_prefetched_mg_dsv4_scalar(
                                qk0,
                                qk1,
                                q000,
                                q001,
                                q002,
                                q003,
                                q010,
                                q011,
                                q012,
                                q013,
                                q020,
                                q021,
                                q022,
                                q023,
                                q030,
                                q031,
                                q032,
                                q033,
                                q100,
                                q101,
                                q102,
                                q103,
                                q110,
                                q111,
                                q112,
                                q113,
                                q120,
                                q121,
                                q122,
                                q123,
                                q130,
                                q131,
                                q132,
                                q133,
                                kv_rope_regs,
                                n_hg=n_hg,
                            )
                    elif cutlass.const_expr(fast_glm_arb):
                        qk0, qk1, glm_ks0, glm_ks1 = s1_qk_nope_glm_mg2(
                            qk0,
                            qk1,
                            q_fp8_g0,
                            q_fp8_g1,
                            kv_fp8_b,
                            q_sc_g0,
                            q_sc_g1,
                            warp_first_cand,
                            lane,
                            num_scales=t.num_scales,
                            quant_tile=t.quant_tile,
                            q_nope_stride=t.q_nope_stride,
                            kv_smem_stride=L.kv_smem_stride,
                            n_hg=n_hg,
                            valid_hpb=self.valid_hpb,
                        )
                        if cutlass.const_expr(has_rope):
                            qk0, qk1 = s2_qk_rope_regs_mg_glm(
                                qk0,
                                qk1,
                                q_rope_regs0,
                                q_rope_regs1,
                                rope_cache,
                                index_base_ptr,
                                warp_first_cand,
                                lane,
                                rope_pbs,
                                rope_stride,
                                d_rope=t.d_rope,
                                n_hg=n_hg,
                                valid_hpb=self.valid_hpb,
                                scale_format=t.scale_format,
                                fp8_rope=t.fp8_rope,
                            )
                    else:
                        qk0 = s1_qk_nope_block_scaled(
                            qk0,
                            q_fp8_g0,
                            kv_fp8_b,
                            q_sc_g0,
                            kv_sc_b,
                            warp_first_cand,
                            lane,
                            latent_scale,
                            num_scales=t.num_scales,
                            quant_tile=t.quant_tile,
                            q_nope_stride=t.q_nope_stride,
                            kv_smem_stride=L.kv_smem_stride,
                            scale_bytes_per_token=8,
                            scale_format=t.scale_format,
                            valid_hpb=self.valid_hpb,
                        )
                        if cutlass.const_expr(n_hg == 2):
                            qk1 = s1_qk_nope_block_scaled(
                                qk1,
                                q_fp8_g1,
                                kv_fp8_b,
                                q_sc_g1,
                                kv_sc_b,
                                warp_first_cand,
                                lane,
                                latent_scale,
                                num_scales=t.num_scales,
                                quant_tile=t.quant_tile,
                                q_nope_stride=t.q_nope_stride,
                                kv_smem_stride=L.kv_smem_stride,
                                scale_bytes_per_token=8,
                                scale_format=t.scale_format,
                                valid_hpb=t.hpb,
                            )
                        if cutlass.const_expr(is_glm and has_rope):
                            qk0, qk1 = s2_qk_rope_regs_mg_glm(
                                qk0,
                                qk1,
                                q_rope_regs0,
                                q_rope_regs1,
                                rope_cache,
                                index_base_ptr,
                                warp_first_cand,
                                lane,
                                rope_pbs,
                                rope_stride,
                                d_rope=t.d_rope,
                                n_hg=n_hg,
                                valid_hpb=self.valid_hpb,
                                scale_format=t.scale_format,
                                fp8_rope=t.fp8_rope,
                            )
                        elif cutlass.const_expr(not is_glm):
                            qk0, qk1 = s2_qk_rope_global_mg_dsv4(
                                qk0,
                                qk1,
                                q_rope_g0,
                                q_rope_g1,
                                rope_cache,
                                index_base_ptr,
                                warp_first_cand,
                                lane,
                                rope_pbs,
                                rope_stride,
                                rope_delta,
                                split_cand_end - split_cand_start,
                                d_rope=t.d_rope,
                                q_rope_stride=L.q_rope_stride,
                                n_hg=n_hg,
                                valid_hpb=self.valid_hpb,
                            )
                    if cutlass.const_expr(fast_glm_arb):
                        qk0, qk1, glm_ks0, glm_ks1 = s3_mask_and_scale_global_glm_mg2(
                            qk0,
                            qk1,
                            glm_ks0,
                            glm_ks1,
                            index_base_ptr,
                            warp_first_cand,
                            split_cand_start,
                            split_cand_end,
                            sec_len_now,
                            sm_scale_log2,
                            lane,
                            n_hg=n_hg,
                        )
                        if tid < Int32(n_hg * t.n_v_chunks * t.hpb):
                            w_head_sc_view_all[tid] = Float32(0.0)
                        # Guard against intra-warp WAR hazard between S1 LDSM
                        # reads of kv_fp8_b and in-place zeroing of invalid rows.
                        cute.arch.sync_warp()
                        entry = tid // Int32(4)
                        if entry < Int32(t.bi):
                            index = _ld_valid_global_index_i32(
                                index_base_ptr, entry, split_cand_end - split_cand_start
                            )
                            if index < Int32(0):
                                for chunk in cutlass.range_constexpr(
                                    L.kv_smem_stride // 16
                                ):
                                    offset = (tid % Int32(4)) * Int32(4) + Int32(
                                        chunk * 16
                                    )
                                    st_shared_u32(
                                        kv_fp8_b
                                        + entry * Int32(L.kv_smem_stride)
                                        + offset,
                                        Uint32(0),
                                    )
                    else:
                        qk0 = s3_mask_and_scale_global(
                            qk0,
                            index_base_ptr,
                            warp_first_cand,
                            split_cand_start,
                            split_cand_end,
                            sec_len_now,
                            sm_scale_log2,
                            lane,
                        )
                        if cutlass.const_expr(n_hg == 2):
                            qk1 = s3_mask_and_scale_global(
                                qk1,
                                index_base_ptr,
                                warp_first_cand,
                                split_cand_start,
                                split_cand_end,
                                sec_len_now,
                                sm_scale_log2,
                                lane,
                            )
                    p0 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                    p1 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                    p0, p1, wr00, wr01, wr10, wr11 = s4_online_softmax_mg2(
                        qk0,
                        qk1,
                        p0,
                        p1,
                        acc0,
                        acc1,
                        rope0,
                        rope1,
                        gs0,
                        gs1,
                        acc0_frag,
                        acc1_frag,
                        rope0_frag,
                        rope1_frag,
                        gsum0_frag,
                        gsum1_frag,
                        gmax0_frag,
                        gmax1_frag,
                        reduce_addr,
                        warp_id,
                        lane,
                        tid,
                        n_v_chunks=t.n_v_chunks,
                        hpb=t.hpb,
                        n_warps=8,
                        num_threads=self.math_threads,
                        barrier_id=3,
                        n_acc_tiles=n_acc_tiles,
                        reduce_group_bytes=L.reduce_group_bytes,
                        reduce_sum_off=L.reduce_warp_sum_group_off,
                        n_hg=n_hg,
                        valid_hpb=self.valid_hpb,
                    )
                    w_pre0 = [p0[0] * wr00, p0[1] * wr00, p0[2] * wr01, p0[3] * wr01]
                    w_pre1 = [p1[0] * wr10, p1[1] * wr10, p1[2] * wr11, p1[3] * wr11]

                    if cutlass.const_expr(dsv41_fp8_pv):
                        acc0, acc1 = s6_xv_nope_mg_dsv4(
                            w_pre0,
                            w_pre1,
                            acc0,
                            acc1,
                            kv_fp8_b,
                            kv_sc_b,
                            w_head_sc_view_all,
                            w_fp8_addr,
                            warp_id,
                            lane,
                            tid,
                            index_base_ptr,
                            split_cand_end - split_cand_start,
                            n_v_chunks=t.n_v_chunks,
                            v_chunk=t.quant_tile,
                            hpb=t.hpb,
                            bi=t.bi,
                            kv_smem_stride=L.kv_smem_stride,
                            w_fp8_stride=t.bi + 16,
                            w_fp8_group_stride=L.w_fp8_group_bytes,
                            w_fp8_parity_stride=L.w_fp8_parity_bytes,
                            n_warps=8,
                            scale_bytes_per_token=8,
                            nt_per_warp_xv=t.nt_per_warp_xv,
                            num_threads=self.math_threads,
                            barrier_id=3,
                            n_hg=n_hg,
                            row_xor=False,
                        )
                    elif cutlass.const_expr(is_nvfp4):
                        s5_fill_sm_p_full_mg2_nvfp4(
                            w_pre0,
                            w_pre1,
                            w_fp8_addr,
                            warp_id,
                            lane,
                            bi=t.bi,
                            hpb=t.hpb,
                            sm_p_stride=L.sm_p_full_stride,
                            num_threads=self.math_threads,
                            barrier_id=3,
                            n_hg=n_hg,
                        )
                        sm_p_g0 = w_fp8_addr
                        sm_p_g1 = w_fp8_addr + Int32(L.sm_p_full_stride * t.hpb * 2)
                        acc0 = s6_xv_nope(
                            w_pre0,
                            acc0,
                            kv_fp8_b,
                            kv_sc_b,
                            w_head_sc_g0,
                            glm_w_fp8_g0,
                            warp_id,
                            lane,
                            tid,
                            latent_scale,
                            n_v_chunks=t.n_v_chunks,
                            v_chunk=t.quant_tile,
                            hpb=t.hpb,
                            bi=t.bi,
                            kv_smem_stride=L.kv_smem_stride,
                            w_fp8_stride=t.bi + 16,
                            n_warps=8,
                            scale_bytes_per_token=8,
                            nt_per_warp_xv=t.nt_per_warp_xv,
                            scale_format=t.scale_format,
                            num_threads=self.math_threads,
                            barrier_id=3,
                            sm_p_full_addr=sm_p_g0,
                            sm_p_stride=L.sm_p_full_stride,
                            latent_scale_per_token=t.latent_scale_per_token,
                        )
                        if cutlass.const_expr(n_hg == 2):
                            acc1 = s6_xv_nope(
                                w_pre1,
                                acc1,
                                kv_fp8_b,
                                kv_sc_b,
                                w_head_sc_g1,
                                glm_w_fp8_g1,
                                warp_id,
                                lane,
                                tid,
                                latent_scale,
                                n_v_chunks=t.n_v_chunks,
                                v_chunk=t.quant_tile,
                                hpb=t.hpb,
                                bi=t.bi,
                                kv_smem_stride=L.kv_smem_stride,
                                w_fp8_stride=t.bi + 16,
                                n_warps=8,
                                scale_bytes_per_token=8,
                                nt_per_warp_xv=t.nt_per_warp_xv,
                                scale_format=t.scale_format,
                                num_threads=self.math_threads,
                                barrier_id=3,
                                sm_p_full_addr=sm_p_g1,
                                sm_p_stride=L.sm_p_full_stride,
                                latent_scale_per_token=t.latent_scale_per_token,
                            )
                    elif cutlass.const_expr(fast_glm_arb):
                        acc0, acc1 = s6_xv_nope_mg_glm(
                            w_pre0,
                            w_pre1,
                            acc0,
                            acc1,
                            glm_ks0,
                            glm_ks1,
                            kv_fp8_b,
                            w_head_sc_view_all,
                            w_fp8_addr,
                            warp_id,
                            lane,
                            n_v_chunks=t.n_v_chunks,
                            v_chunk=t.quant_tile,
                            hpb=t.hpb,
                            bi=t.bi,
                            kv_smem_stride=L.kv_smem_stride,
                            w_fp8_stride=t.bi + 16,
                            n_warps=8,
                            nt_per_warp_xv=t.nt_per_warp_xv,
                            num_threads=self.math_threads,
                            barrier_id=3,
                            n_hg=n_hg,
                        )
                    elif cutlass.const_expr(is_glm):
                        i_hs = tid
                        while i_hs < Int32(n_hg * t.n_v_chunks * self.valid_hpb):
                            group_span = Int32(t.n_v_chunks * self.valid_hpb)
                            g_hs = i_hs // group_span
                            rem_hs = i_hs - g_hs * group_span
                            vc_hs = rem_hs // Int32(self.valid_hpb)
                            h_hs = rem_hs - vc_hs * Int32(self.valid_hpb)
                            slot_hs = (
                                g_hs * Int32(t.n_v_chunks * t.hpb)
                                + vc_hs * Int32(t.hpb)
                                + h_hs
                            )
                            w_head_sc_view_all[slot_hs] = Float32(0.0)
                            i_hs += Int32(self.math_threads)
                        cute.arch.barrier(
                            barrier_id=3, number_of_threads=self.math_threads
                        )
                        acc0 = s6_xv_nope(
                            w_pre0,
                            acc0,
                            kv_fp8_b,
                            kv_sc_b,
                            w_head_sc_g0,
                            glm_w_fp8_g0,
                            warp_id,
                            lane,
                            tid,
                            latent_scale,
                            n_v_chunks=t.n_v_chunks,
                            v_chunk=t.quant_tile,
                            hpb=t.hpb,
                            bi=t.bi,
                            kv_smem_stride=L.kv_smem_stride,
                            w_fp8_stride=t.bi + 16,
                            n_warps=8,
                            scale_bytes_per_token=8,
                            nt_per_warp_xv=t.nt_per_warp_xv,
                            scale_format=t.scale_format,
                            num_threads=self.math_threads,
                            barrier_id=3,
                            valid_hpb=self.valid_hpb,
                            pack_hilo_rows=self.pack_hilo_rows,
                        )
                        if cutlass.const_expr(n_hg == 2):
                            acc1 = s6_xv_nope(
                                w_pre1,
                                acc1,
                                kv_fp8_b,
                                kv_sc_b,
                                w_head_sc_g1,
                                glm_w_fp8_g1,
                                warp_id,
                                lane,
                                tid,
                                latent_scale,
                                n_v_chunks=t.n_v_chunks,
                                v_chunk=t.quant_tile,
                                hpb=t.hpb,
                                bi=t.bi,
                                kv_smem_stride=L.kv_smem_stride,
                                w_fp8_stride=t.bi + 16,
                                n_warps=8,
                                scale_bytes_per_token=8,
                                nt_per_warp_xv=t.nt_per_warp_xv,
                                scale_format=t.scale_format,
                                num_threads=self.math_threads,
                                barrier_id=3,
                                valid_hpb=t.hpb,
                            )
                    else:
                        acc0, acc1 = s6_xv_nope_mg_dsv4(
                            w_pre0,
                            w_pre1,
                            acc0,
                            acc1,
                            kv_fp8_b,
                            kv_sc_b,
                            w_head_sc_view_all,
                            w_fp8_addr,
                            warp_id,
                            lane,
                            tid,
                            index_base_ptr,
                            split_cand_end - split_cand_start,
                            n_v_chunks=t.n_v_chunks,
                            v_chunk=t.quant_tile,
                            hpb=t.hpb,
                            bi=t.bi,
                            kv_smem_stride=L.kv_smem_stride,
                            w_fp8_stride=t.bi + 16,
                            w_fp8_group_stride=L.w_fp8_group_bytes,
                            w_fp8_parity_stride=L.w_fp8_parity_bytes,
                            n_warps=8,
                            scale_bytes_per_token=8,
                            nt_per_warp_xv=t.nt_per_warp_xv,
                            num_threads=self.math_threads,
                            barrier_id=3,
                            n_hg=n_hg,
                            row_xor=cutlass.const_expr(row_xor),
                        )
                        if cutlass.const_expr(has_extra):
                            if ci >= active_main_tiles:
                                rope0, rope1 = s6b_xv_rope_global_mg_dsv4(
                                    rope0,
                                    rope1,
                                    w_pre0,
                                    w_pre1,
                                    w_fp8_addr,
                                    extra_kv_cache_u8,
                                    index_base_ptr,
                                    warp_id,
                                    lane,
                                    Int32(self.pbs_extra),
                                    stride_extra_kv_block,
                                    split_cand_end - split_cand_start,
                                    bi=t.bi,
                                    sm_p_stride=L.sm_p_full_stride,
                                    hpb=t.hpb,
                                    d_rope=t.d_rope,
                                    n_warps=8,
                                    num_threads=self.math_threads,
                                    barrier_id=3,
                                    n_hg=n_hg,
                                )
                            else:
                                rope0, rope1 = s6b_xv_rope_global_mg_dsv4(
                                    rope0,
                                    rope1,
                                    w_pre0,
                                    w_pre1,
                                    w_fp8_addr,
                                    kv_cache_u8,
                                    index_base_ptr,
                                    warp_id,
                                    lane,
                                    Int32(self.page_block_size),
                                    stride_kv_block,
                                    split_cand_end - split_cand_start,
                                    bi=t.bi,
                                    sm_p_stride=L.sm_p_full_stride,
                                    hpb=t.hpb,
                                    d_rope=t.d_rope,
                                    n_warps=8,
                                    num_threads=self.math_threads,
                                    barrier_id=3,
                                    n_hg=n_hg,
                                )
                        else:
                            rope0, rope1 = s6b_xv_rope_global_mg_dsv4(
                                rope0,
                                rope1,
                                w_pre0,
                                w_pre1,
                                w_fp8_addr,
                                rope_cache,
                                index_base_ptr,
                                warp_id,
                                lane,
                                rope_pbs,
                                rope_stride,
                                split_cand_end - split_cand_start,
                                bi=t.bi,
                                sm_p_stride=L.sm_p_full_stride,
                                hpb=t.hpb,
                                d_rope=t.d_rope,
                                n_warps=8,
                                num_threads=self.math_threads,
                                barrier_id=3,
                                n_hg=n_hg,
                            )
                    for at in cutlass.range_constexpr(n_acc_tiles):
                        acc0_frag[at * 4 + 0] = acc0[at][0]
                        acc0_frag[at * 4 + 1] = acc0[at][1]
                        acc0_frag[at * 4 + 2] = acc0[at][2]
                        acc0_frag[at * 4 + 3] = acc0[at][3]
                    rope0_frag[0] = rope0[0]
                    rope0_frag[1] = rope0[1]
                    rope0_frag[2] = rope0[2]
                    rope0_frag[3] = rope0[3]
                    gsum0_frag[0] = gs0[0]
                    gsum0_frag[1] = gs0[1]
                    if cutlass.const_expr(n_hg == 2):
                        for at in cutlass.range_constexpr(n_acc_tiles):
                            acc1_frag[at * 4 + 0] = acc1[at][0]
                            acc1_frag[at * 4 + 1] = acc1[at][1]
                            acc1_frag[at * 4 + 2] = acc1[at][2]
                            acc1_frag[at * 4 + 3] = acc1[at][3]
                        rope1_frag[0] = rope1[0]
                        rope1_frag[1] = rope1[1]
                        rope1_frag[2] = rope1[2]
                        rope1_frag[3] = rope1[3]
                        gsum1_frag[0] = gs1[0]
                        gsum1_frag[1] = gs1[1]

                    cute.arch.fence_view_async_shared()
                    cute.arch.barrier(
                        barrier_id=1, number_of_threads=self.block_threads
                    )
                    next_lc = ci + Int32(1)
                    if next_lc < loop_tiles:
                        next_phase = (next_lc >> Int32(1)) & Int32(1)
                        cute.arch.mbarrier_wait(
                            mbar_base + (next_lc & Int32(1)), phase=next_phase
                        )

            final_gmax0 = [gmax0_frag[0], gmax0_frag[1]]
            final_gmax1 = [gmax1_frag[0], gmax1_frag[1]]

            if is_empty_row:
                gsum0_frag[0] = Float32(0.0)
                gsum0_frag[1] = Float32(0.0)
                if cutlass.const_expr(n_hg == 2):
                    gsum1_frag[0] = Float32(0.0)
                    gsum1_frag[1] = Float32(0.0)

            final_sum0 = [gsum0_frag[0], gsum0_frag[1]]
            final_sum1 = [gsum1_frag[0], gsum1_frag[1]]
            final_sum0, final_sum1 = s4_finalize_row_sum_mg2(
                final_sum0,
                final_sum1,
                reduce_g0 + Int32(L.reduce_warp_sum_group_off),
                reduce_g1 + Int32(L.reduce_warp_sum_group_off),
                warp_id,
                lane,
                tid,
                hpb=t.hpb,
                n_warps=8,
                num_threads=self.math_threads,
                barrier_id=3,
                n_hg=n_hg,
                valid_hpb=self.valid_hpb,
                defer_quad_sum=cutlass.const_expr(
                    is_glm_next_fp8 or (is_dsv41 and not dsv41_fp8_pv)
                ),
            )
            gsum0_frag[0] = final_sum0[0]
            gsum0_frag[1] = final_sum0[1]
            if cutlass.const_expr(n_hg == 2):
                gsum1_frag[0] = final_sum1[0]
                gsum1_frag[1] = final_sum1[1]

            fin0 = [
                [
                    acc0_frag[at * 4 + 0],
                    acc0_frag[at * 4 + 1],
                    acc0_frag[at * 4 + 2],
                    acc0_frag[at * 4 + 3],
                ]
                for at in range(n_acc_tiles)
            ]
            rope0 = [rope0_frag[0], rope0_frag[1], rope0_frag[2], rope0_frag[3]]
            out_lse0 = cute.make_tensor(
                out_lse.iterator
                + token_idx.to(Int64) * Int64(self.out_lse_stride_row)
                + head_base.to(Int64) * Int64(self.out_lse_stride_head),
                cute.make_layout((self.valid_hpb,), stride=(self.out_lse_stride_head,)),
            )
            if cutlass.const_expr(fuse_mxfp8_wo):
                s7_epilogue_mxfp8_wo(
                    fin0,
                    rope0,
                    final_gmax0,
                    [gsum0_frag[0], gsum0_frag[1]],
                    out_lse0,
                    positions,
                    cos_sin_cache,
                    mxfp8_values,
                    mxfp8_scale_rows,
                    mxfp8_scale_phys,
                    token_idx,
                    mxfp8_tokens,
                    mxfp8_m_tiles,
                    warp_id,
                    lane,
                    n_v_chunks=t.n_v_chunks,
                    v_chunk=t.quant_tile,
                    d_nope=t.d_nope,
                    d_rope=t.d_rope,
                    n_warps=8,
                    valid_hpb=self.valid_hpb,
                    nt_per_warp_xv=t.nt_per_warp_xv,
                    v_has_rope=t.v_has_rope,
                    has_attn_sink=self.has_sink,
                    attn_sink=attn_sink,
                    head_base=head_base,
                    staging_base_addr=kv_fp8_addr,
                    cos_sin_smem_addr=kv_fp8_addr + Int32(16384),
                    d_v=t.d_v,
                    num_threads=self.math_threads,
                    barrier_id=3,
                    heads_per_group=self.mxfp8_heads_per_group,
                    cos_sin_stride=self.mxfp8_cos_sin_stride,
                    load_cos_sin=True,
                    contiguous_warp_dims=cutlass.const_expr(is_glm_next_fp8),
                )
            else:
                out_o0 = cute.make_tensor(
                    output.iterator
                    + token_idx.to(Int64) * Int64(self.output_stride_row)
                    + head_base.to(Int64) * Int64(self.output_stride_head),
                    cute.make_layout(
                        (self.valid_hpb, t.d_v),
                        stride=(self.output_stride_head, self.output_stride_dim),
                    ),
                )
                s7_epilogue(
                    fin0,
                    rope0,
                    final_gmax0,
                    [gsum0_frag[0], gsum0_frag[1]],
                    out_o0,
                    out_lse0,
                    warp_id,
                    lane,
                    n_v_chunks=t.n_v_chunks,
                    v_chunk=t.quant_tile,
                    d_nope=t.d_nope,
                    d_rope=t.d_rope,
                    n_warps=8,
                    valid_hpb=self.valid_hpb,
                    nt_per_warp_xv=t.nt_per_warp_xv,
                    v_has_rope=t.v_has_rope,
                    epilogue_mode=EPILOGUE_FINAL_BF16,
                    has_attn_sink=self.has_sink,
                    attn_sink=attn_sink,
                    head_base=head_base,
                    fast_rcp=True,
                    staging_base_addr=kv_fp8_addr,
                    d_v=t.d_v,
                    num_threads=self.math_threads,
                    barrier_id=3,
                    coalesced_output=cutlass.const_expr(
                        self.output_stride_dim == 1 and self.output_stride_head == t.d_v
                    ),
                    streaming_output=True,
                    contiguous_warp_dims=cutlass.const_expr(is_glm_next_fp8),
                )

            # Group-1 epilogue: const_expr-elided for n_hg==1 (single-group MG ->
            # only group-0 output). The inter-group barrier (group-0 epilogue reads
            # smem the group-1 path reuses) is part of the gated block, so n_hg==1
            # emits neither it nor any group-1 instruction.
            if cutlass.const_expr(n_hg == 2):
                cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)

                fin1 = [
                    [
                        acc1_frag[at * 4 + 0],
                        acc1_frag[at * 4 + 1],
                        acc1_frag[at * 4 + 2],
                        acc1_frag[at * 4 + 3],
                    ]
                    for at in range(n_acc_tiles)
                ]
                rope1 = [rope1_frag[0], rope1_frag[1], rope1_frag[2], rope1_frag[3]]
                head_base1 = head_base + Int32(t.hpb)
                out_lse1 = cute.make_tensor(
                    out_lse.iterator
                    + token_idx.to(Int64) * Int64(self.out_lse_stride_row)
                    + head_base1.to(Int64) * Int64(self.out_lse_stride_head),
                    cute.make_layout((t.hpb,), stride=(self.out_lse_stride_head,)),
                )
                if cutlass.const_expr(fuse_mxfp8_wo):
                    s7_epilogue_mxfp8_wo(
                        fin1,
                        rope1,
                        final_gmax1,
                        [gsum1_frag[0], gsum1_frag[1]],
                        out_lse1,
                        positions,
                        cos_sin_cache,
                        mxfp8_values,
                        mxfp8_scale_rows,
                        mxfp8_scale_phys,
                        token_idx,
                        mxfp8_tokens,
                        mxfp8_m_tiles,
                        warp_id,
                        lane,
                        n_v_chunks=t.n_v_chunks,
                        v_chunk=t.quant_tile,
                        d_nope=t.d_nope,
                        d_rope=t.d_rope,
                        n_warps=8,
                        valid_hpb=t.hpb,
                        nt_per_warp_xv=t.nt_per_warp_xv,
                        v_has_rope=t.v_has_rope,
                        has_attn_sink=self.has_sink,
                        attn_sink=attn_sink,
                        head_base=head_base1,
                        staging_base_addr=kv_fp8_addr,
                        cos_sin_smem_addr=kv_fp8_addr + Int32(16384),
                        d_v=t.d_v,
                        num_threads=self.math_threads,
                        barrier_id=3,
                        heads_per_group=self.mxfp8_heads_per_group,
                        cos_sin_stride=self.mxfp8_cos_sin_stride,
                        load_cos_sin=False,
                        contiguous_warp_dims=cutlass.const_expr(is_glm_next_fp8),
                    )
                else:
                    out_o1 = cute.make_tensor(
                        output.iterator
                        + token_idx.to(Int64) * Int64(self.output_stride_row)
                        + head_base1.to(Int64) * Int64(self.output_stride_head),
                        cute.make_layout(
                            (t.hpb, t.d_v),
                            stride=(self.output_stride_head, self.output_stride_dim),
                        ),
                    )
                    s7_epilogue(
                        fin1,
                        rope1,
                        final_gmax1,
                        [gsum1_frag[0], gsum1_frag[1]],
                        out_o1,
                        out_lse1,
                        warp_id,
                        lane,
                        n_v_chunks=t.n_v_chunks,
                        v_chunk=t.quant_tile,
                        d_nope=t.d_nope,
                        d_rope=t.d_rope,
                        n_warps=8,
                        valid_hpb=t.hpb,
                        nt_per_warp_xv=t.nt_per_warp_xv,
                        v_has_rope=t.v_has_rope,
                        epilogue_mode=EPILOGUE_FINAL_BF16,
                        has_attn_sink=self.has_sink,
                        attn_sink=attn_sink,
                        head_base=head_base1,
                        fast_rcp=True,
                        staging_base_addr=kv_fp8_addr,
                        d_v=t.d_v,
                        num_threads=self.math_threads,
                        barrier_id=3,
                        coalesced_output=cutlass.const_expr(
                            self.output_stride_dim == 1
                            and self.output_stride_head == t.d_v
                        ),
                        streaming_output=True,
                        contiguous_warp_dims=cutlass.const_expr(is_glm_next_fp8),
                    )


def _require_mxfp8_buffer_aligned(
    name: str, tensor: torch.Tensor, align: int = 4
) -> None:
    if (
        tensor.device.type != "meta"
        and not hasattr(tensor, "fake_mode")
        and int(tensor.data_ptr()) % align != 0
    ):
        raise ValueError(
            f"{name} base pointer must be {align}-byte aligned for st_global_u32"
        )


def _extract_mxfp8_wo_buffers(
    mxfp8_wo_out: object,
    *,
    num_tokens: int,
    total_heads: int,
    device: torch.device,
    heads_per_group: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Validate and zero-copy flatten MXFP8Rows bases for fused MLA->MXFP8 WO output."""
    values = getattr(mxfp8_wo_out, "values", None)
    scale_rows = getattr(mxfp8_wo_out, "scale_rows", None)
    scale_mma = getattr(mxfp8_wo_out, "scale_mma", None)
    if (
        not isinstance(values, torch.Tensor)
        or not isinstance(scale_rows, torch.Tensor)
        or not isinstance(scale_mma, torch.Tensor)
    ):
        raise ValueError(
            "mxfp8_wo_out must provide tensor fields values, scale_rows, and scale_mma"
        )
    if (
        values.device != device
        or scale_rows.device != device
        or scale_mma.device != device
    ):
        raise ValueError(
            f"mxfp8_wo_out buffers must reside on q.device ({device}), got "
            f"values={values.device}, scale_rows={scale_rows.device}, "
            f"scale_mma={scale_mma.device}"
        )
    if values.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"mxfp8_wo_out.values must have dtype torch.float8_e4m3fn, got {values.dtype}"
        )
    if scale_rows.dtype not in (torch.float8_e8m0fnu, torch.uint8):
        raise ValueError(
            "mxfp8_wo_out.scale_rows must have dtype float8_e8m0fnu or uint8, "
            f"got {scale_rows.dtype}"
        )
    if scale_mma.dtype not in (torch.float8_e8m0fnu, torch.uint8):
        raise ValueError(
            "mxfp8_wo_out.scale_mma must have dtype float8_e8m0fnu or uint8, "
            f"got {scale_mma.dtype}"
        )
    _require_mxfp8_buffer_aligned("mxfp8_wo_out.values", values, 4)
    _require_mxfp8_buffer_aligned("mxfp8_wo_out.scale_rows", scale_rows, 4)
    _require_mxfp8_buffer_aligned("mxfp8_wo_out.scale_mma", scale_mma, 4)
    if values.ndim == 2:
        m, gw = int(values.shape[0]), int(values.shape[1])
        groups = 1
        if not values.is_contiguous():
            raise ValueError("mxfp8_wo_out.values (2D) must be contiguous")
        values_u8 = values.view(torch.uint8).reshape(-1)
    elif values.ndim == 3:
        m, gw, groups = (
            int(values.shape[0]),
            int(values.shape[1]),
            int(values.shape[2]),
        )
        if values.stride() != (gw, 1, m * gw):
            raise ValueError(
                f"mxfp8_wo_out.values must have dense-GEMM stride {(gw, 1, m * gw)}, "
                f"got {tuple(values.stride())}"
            )
        values_phys = values.permute(2, 0, 1)
        if not values_phys.is_contiguous():
            raise ValueError(
                "mxfp8_wo_out.values physical [G, M, K] view must be contiguous"
            )
        values_u8 = values_phys.view(torch.uint8).reshape(-1)
    else:
        raise ValueError(
            f"mxfp8_wo_out.values must be 2D or 3D, got {tuple(values.shape)}"
        )
    if m != num_tokens:
        raise ValueError(
            f"mxfp8_wo_out token count mismatch: expected {num_tokens}, got {m}"
        )
    if gw % 512 != 0:
        raise ValueError(
            f"mxfp8_wo_out group_width must be a multiple of 512, got {gw}"
        )
    inferred_hpg = gw // 512
    hpg = inferred_hpg if heads_per_group is None else int(heads_per_group)
    if hpg != inferred_hpg or groups * hpg != total_heads:
        raise ValueError(
            f"mxfp8_wo_out heads mismatch: groups={groups}, heads_per_group={hpg}, "
            f"group_width={gw}, total_heads={total_heads}"
        )
    expected_sr_shape = (groups, num_tokens, gw // 32)
    if tuple(scale_rows.shape) != expected_sr_shape or not scale_rows.is_contiguous():
        raise ValueError(
            f"mxfp8_wo_out.scale_rows must be contiguous {expected_sr_shape}, "
            f"got {tuple(scale_rows.shape)}"
        )
    scale_rows_u8 = scale_rows.view(torch.uint8).reshape(-1)
    if scale_mma.ndim != 6:
        raise ValueError(
            f"mxfp8_wo_out.scale_mma must be 6D, got {scale_mma.ndim}D "
            f"with shape {tuple(scale_mma.shape)}"
        )
    scale_phys_6d = scale_mma.permute(5, 2, 4, 0, 1, 3)
    m_tiles = (num_tokens + 127) // 128
    k_tiles = (gw // 32) // 4
    expected_sp_shape = (groups, m_tiles, k_tiles, 32, 4, 4)
    if (
        tuple(scale_phys_6d.shape) != expected_sp_shape
        or not scale_phys_6d.is_contiguous()
    ):
        raise ValueError(
            f"mxfp8_wo_out.scale_mma physical layout must be contiguous "
            f"{expected_sp_shape}, got {tuple(scale_phys_6d.shape)}"
        )
    scale_phys_u8 = scale_phys_6d.view(torch.uint8).reshape(-1)
    return values_u8, scale_rows_u8, scale_phys_u8, hpg, m_tiles


def _sparse_mla_prefill_mg_flat_launch(
    q: torch.Tensor,
    kv_flat: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_length: torch.Tensor,
    attn_sink_t: torch.Tensor,
    output: torch.Tensor | None,
    lse_out: torch.Tensor,
    extra_kv_flat: torch.Tensor,
    extra_indices_t: torch.Tensor,
    extra_len_t: torch.Tensor,
    sm_scale: float,
    latent_scale: float,
    page_block_size: int,
    topk: int,
    num_tiles: int,
    stride_kv_block: int,
    has_sink: bool,
    compute_mode: int,
    mg_n_hg: int,
    model_type: int,
    scale_format: int,
    fp8_rope: bool,
    has_extra: bool,
    extra_topk: int,
    num_main_tiles: int,
    pbs_extra: int,
    stride_extra_kv_block: int,
    row_xor: bool,
    *,
    active_heads: int | None = None,
    head_offset: int = 0,
    latent_scale_per_token: bool = False,
    fp8_internal: bool = False,
    prepared: object | None = None,
    mxfp8_wo_out: object | None = None,
    positions: torch.Tensor | None = None,
    cos_sin_cache: torch.Tensor | None = None,
    mxfp8_heads_per_group: int | None = None,
) -> None:
    traits = make_unified_traits(
        int(model_type),
        compute_mode,
        int(scale_format),
        fp8_rope=bool(fp8_rope),
        latent_scale_per_token=bool(latent_scale_per_token),
    )
    traits = replace(traits, fp8_internal=bool(fp8_internal))
    layout = make_smem_layout_mg(traits, int(mg_n_hg))
    q_head_dim = int(q.shape[2])
    total_heads = int(q.shape[1])
    if active_heads is None:
        active_heads = total_heads
    active_heads = int(active_heads)
    head_offset = int(head_offset)
    heads_per_cta = int(layout.heads_per_cta)
    if active_heads <= 0:
        raise ValueError(
            f"SM120 sparse MLA MG prefill requires active_heads>0, got {active_heads}"
        )
    if head_offset < 0 or head_offset + active_heads > total_heads:
        raise ValueError(
            "SM120 sparse MLA MG prefill head range out of bounds: "
            f"head_offset={head_offset}, active_heads={active_heads}, total_heads={total_heads}"
        )
    if active_heads % heads_per_cta == 0:
        valid_hpb = int(traits.hpb)
        replicate_h = active_heads // heads_per_cta
    elif int(mg_n_hg) == 1 and active_heads == int(traits.hpb) // 2:
        valid_hpb = active_heads
        replicate_h = 1
    else:
        raise ValueError(
            "SM120 sparse MLA MG prefill active head range must be divisible by "
            f"heads_per_cta={heads_per_cta} (or active_heads==hpb//2 with "
            f"mg_n_hg==1 for the 8-head shard); got active_heads={active_heads}"
        )
    pack_hilo_rows = (
        is_glm_model_type(model_type)
        and int(scale_format) == int(ScaleFormat.ARBITRARY_FP32)
        and int(mg_n_hg) == 1
        and valid_hpb == 8
        and os.environ.get("B12X_MLA_SM120_PREFILL_PACK_HILO_ROWS", "1")
        not in ("0", "false", "False", "off")
    )
    # DSV4 dual-cache MG: the union puts tile 0 in the MAIN section, so
    # num_main_tiles MUST be >= 1 (topk==128 => 2). All-extra (num_main_tiles==0)
    # has no extra-prologue arm and is forbidden.
    if bool(has_extra) and int(num_main_tiles) < 1:
        raise ValueError(
            "SM120 sparse MLA MG dual-cache prefill requires num_main_tiles>=1 "
            f"(topk>=1); got num_main_tiles={num_main_tiles}"
        )
    fuse_mxfp8_wo = mxfp8_wo_out is not None
    mxfp8_hpg = 0
    mxfp8_cs_stride = 64
    mxfp8_m_tiles = 0
    mxfp8_values_u8 = None
    mxfp8_scale_rows_u8 = None
    mxfp8_scale_phys_u8 = None
    positions_t = None
    cos_sin_flat = None
    if fuse_mxfp8_wo:
        if output is not None:
            raise ValueError(
                "output and mxfp8_wo_out are mutually exclusive; pass output=None "
                "when using fused MLA->MXFP8 WO output"
            )
        if positions is None or cos_sin_cache is None:
            raise ValueError(
                "fused MLA->MXFP8 WO output requires positions and cos_sin_cache"
            )
        if int(model_type) not in (int(ModelType.DSV4), int(ModelType.DSV41)):
            raise ValueError(
                "fused MLA->MXFP8 WO output requires ModelType.DSV4 or ModelType.DSV41, "
                f"got model_type={int(model_type)}"
            )
        if int(traits.d_v) != 512:
            raise ValueError(
                f"fused MLA->MXFP8 WO output requires d_v==512, got {int(traits.d_v)}"
            )
        if (
            not isinstance(positions, torch.Tensor)
            or positions.device != q.device
            or positions.ndim != 1
            or not positions.is_contiguous()
            or positions.shape[0] < int(q.shape[0])
            or positions.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                "fused MLA->MXFP8 positions must be contiguous 1D int32/int64 on "
                "q.device with >= num_tokens entries"
            )
        if (
            not isinstance(cos_sin_cache, torch.Tensor)
            or cos_sin_cache.device != q.device
            or cos_sin_cache.ndim != 2
            or cos_sin_cache.shape[1] < 64
            or cos_sin_cache.stride(1) != 1
            or cos_sin_cache.dtype not in (torch.float32, torch.bfloat16)
        ):
            raise ValueError(
                "fused MLA->MXFP8 cos_sin_cache must be 2D float32/bfloat16 on "
                "q.device with stride(1)==1 and cols>=64"
            )
        cs_rows = int(cos_sin_cache.shape[0])
        mxfp8_cs_stride = int(cos_sin_cache.stride(0))
        if (cs_rows == 0 and int(q.shape[0]) > 0) or mxfp8_cs_stride < 64:
            raise ValueError(
                "fused MLA->MXFP8 cos_sin_cache requires rows>0 (when num_tokens>0) "
                f"and stride(0)>=64, got shape={tuple(cos_sin_cache.shape)}, "
                f"stride={tuple(cos_sin_cache.stride())}"
            )
        (
            mxfp8_values_u8,
            mxfp8_scale_rows_u8,
            mxfp8_scale_phys_u8,
            mxfp8_hpg,
            mxfp8_m_tiles,
        ) = _extract_mxfp8_wo_buffers(
            mxfp8_wo_out,
            num_tokens=int(q.shape[0]),
            total_heads=total_heads,
            device=q.device,
            heads_per_group=mxfp8_heads_per_group,
        )
        positions_t = positions
        flat_elems = (
            0
            if cs_rows == 0
            else (cs_rows - 1) * mxfp8_cs_stride + int(cos_sin_cache.shape[1])
        )
        cos_sin_flat = torch.as_strided(
            cos_sin_cache,
            (flat_elems,),
            (1,),
        )
    elif output is None:
        raise ValueError("output must not be None when mxfp8_wo_out is None")
    kernel = UnifiedPrefillMGKernel(
        traits,
        layout,
        int(page_block_size),
        int(num_tiles),
        replicate_h=replicate_h,
        num_heads=total_heads,
        q_stride=tuple(q.stride()),
        indices_stride0=int(topk_indices.stride(0)),
        output_stride=None if fuse_mxfp8_wo else tuple(output.stride()),
        out_lse_stride=tuple(lse_out.stride()),
        has_sink=bool(has_sink),
        topk=int(topk),
        has_extra=bool(has_extra),
        pbs_extra=int(pbs_extra),
        num_main_tiles=int(num_main_tiles),
        extra_topk=int(extra_topk),
        extra_indices_stride0=int(extra_indices_t.stride(0)),
        row_xor=bool(row_xor),
        head_offset=head_offset,
        valid_hpb=valid_hpb,
        pack_hilo_rows=pack_hilo_rows,
        fuse_mxfp8_wo=fuse_mxfp8_wo,
        mxfp8_heads_per_group=mxfp8_hpg,
        mxfp8_cos_sin_stride=mxfp8_cs_stride,
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    if fuse_mxfp8_wo:
        pos_cute_dtype = (
            cutlass.Int64 if positions_t.dtype == torch.int64 else cutlass.Int32
        )
        cs_cute_dtype = (
            cutlass.BFloat16
            if cos_sin_cache.dtype == torch.bfloat16
            else cutlass.Float32
        )
        base_args = (
            _to_cute(q, cutlass.BFloat16, dynamic_layout=True),
            _to_cute(kv_flat, cutlass.Uint8, align=16),
            _to_cute(topk_indices, cutlass.Int32, align=4, dynamic_layout=True),
            _to_cute(topk_length, cutlass.Int32, align=4, dynamic_layout=True),
            _to_cute(attn_sink_t, cutlass.Float32, align=4),
            _to_cute(lse_out, cutlass.Float32, align=4, dynamic_layout=True),
            Float32(float(sm_scale) * LOG2_E),
            Float32(float(latent_scale)),
            Int64(stride_kv_block),
        )
        mxfp8_tail = (
            _to_cute(positions_t, pos_cute_dtype, align=4, dynamic_layout=True),
            _to_cute(cos_sin_flat, cs_cute_dtype, align=cos_sin_cache.element_size()),
            _to_cute(mxfp8_values_u8, cutlass.Uint8, align=4),
            _to_cute(mxfp8_scale_rows_u8, cutlass.Uint8, align=4),
            _to_cute(mxfp8_scale_phys_u8, cutlass.Uint8, align=4),
            Int32(int(q.shape[0])),
            Int32(mxfp8_m_tiles),
            Int32(int(q.shape[0])),
            stream,
        )
        if has_extra:
            args = (
                base_args
                + (
                    _to_cute(extra_kv_flat, cutlass.Uint8, align=16),
                    _to_cute(
                        extra_indices_t, cutlass.Int32, align=4, dynamic_layout=True
                    ),
                    _to_cute(extra_len_t, cutlass.Int32, align=4, dynamic_layout=True),
                    Int64(stride_extra_kv_block),
                )
                + mxfp8_tail
            )
        else:
            args = base_args + mxfp8_tail
    else:
        base_args = (
            _to_cute(q, cutlass.BFloat16, dynamic_layout=True),
            _to_cute(kv_flat, cutlass.Uint8, align=16),
            _to_cute(topk_indices, cutlass.Int32, align=4, dynamic_layout=True),
            _to_cute(topk_length, cutlass.Int32, align=4, dynamic_layout=True),
            _to_cute(attn_sink_t, cutlass.Float32, align=4),
            _to_cute(output, cutlass.BFloat16, align=16, dynamic_layout=True),
            _to_cute(lse_out, cutlass.Float32, align=4, dynamic_layout=True),
            Float32(float(sm_scale) * LOG2_E),
            Float32(float(latent_scale)),
            Int64(stride_kv_block),
        )
        if has_extra:
            # call_dual signature: ... stride_kv_block, extra_kv, extra_indices,
            # extra_topk_length, stride_extra_kv_block, num_tokens, stream.
            args = base_args + (
                _to_cute(extra_kv_flat, cutlass.Uint8, align=16),
                _to_cute(extra_indices_t, cutlass.Int32, align=4, dynamic_layout=True),
                _to_cute(extra_len_t, cutlass.Int32, align=4, dynamic_layout=True),
                Int64(stride_extra_kv_block),
                Int32(int(q.shape[0])),
                stream,
            )
        else:
            args = base_args + (Int32(int(q.shape[0])), stream)
    spec_fields = [
        key_field("model_type", int(model_type)),
        key_field("compute_mode", int(compute_mode)),
        key_field("scale_format", int(scale_format)),
        key_field("fp8_rope", int(traits.fp8_rope)),
        key_field("latent_scale_per_token", int(traits.latent_scale_per_token)),
        key_field("fp8_internal", int(traits.fp8_internal)),
        key_field("num_heads", total_heads),
        key_field("heads_per_cta", heads_per_cta),
        key_field("mg_n_hg", int(mg_n_hg)),
        key_field("valid_hpb", int(valid_hpb)),
        key_field("pack_hilo_rows", int(pack_hilo_rows)),
        key_field("num_tiles", int(num_tiles)),
        key_field("page_block_size", int(page_block_size)),
        key_field("topk_bucket", _topk_bucket(topk)),
        key_field("has_sink", int(has_sink)),
        tensor_key(
            "q",
            q,
            dims=(
                DimKey.dynamic(),
                DimKey.exact(total_heads),
                DimKey.exact(q_head_dim),
            ),
        ),
        tensor_key(
            "topk_indices", topk_indices, dims=(DimKey.dynamic(), DimKey.bucket(topk))
        ),
    ]
    if not fuse_mxfp8_wo:
        spec_fields.append(
            tensor_key(
                "output",
                output,
                dims=(DimKey.dynamic(), DimKey.exact(total_heads), DimKey.exact(512)),
            )
        )
    spec_fields.append(
        tensor_key(
            "out_lse", lse_out, dims=(DimKey.dynamic(), DimKey.exact(total_heads))
        )
    )
    if active_heads != total_heads or head_offset != 0:
        spec_fields.extend(
            [
                key_field("active_heads", active_heads),
                key_field("head_offset", head_offset),
            ]
        )
    if has_extra:
        # The dual key_fields are appended ONLY for has_extra so the single-cache
        # shape key remains free of dual-only fields. The explicit v2 version
        # below deliberately invalidates the old device ABI.
        spec_fields.extend(
            [
                key_field("has_extra", int(has_extra)),
                key_field("num_main_tiles", int(num_main_tiles)),
                key_field("pbs_extra", int(pbs_extra)),
                key_field("extra_topk_bucket", _topk_bucket(extra_topk)),
                key_field("row_xor", int(row_xor)),
                tensor_key(
                    "extra_indices",
                    extra_indices_t,
                    dims=(DimKey.dynamic(), DimKey.bucket(max(extra_topk, 1))),
                ),
            ]
        )
    if fuse_mxfp8_wo:
        spec_fields.extend(
            [
                key_field("fuse_mxfp8_wo", 1),
                key_field("mxfp8_heads_per_group", mxfp8_hpg),
                key_field("mxfp8_cos_sin_stride", mxfp8_cs_stride),
                key_field("mxfp8_pos_i64", int(positions_t.dtype == torch.int64)),
                key_field("mxfp8_cs_bf16", int(cos_sin_cache.dtype == torch.bfloat16)),
            ]
        )
    compile_spec = KernelCompileSpec.from_fields(
        "attention.mla.sm120.prefill_mg",
        # v10: emit mbarrier_init_fence after mbarrier_init and reuse shared
        # _lib/intrinsics packed/MMA helpers (satfinite BF16x2 scale packing).
        # v11: add fused inv-RoPE MXFP8 WO epilogue (call_mxfp8 / call_dual_mxfp8)
        # writing quantized MXFP8 rows + block scales directly from MLA prefill.
        # v12: synchronize active producer warps with sync_warp around
        # per-warp leader mbarrier_arrive_and_expect_tx and bulk TMA copies.
        # v13: single-pass DSV4.1 BF16 gather with pow2 page-size shifts in io_mg.
        13,
        key_field(
            "latent_scale_identity",
            int(float(latent_scale) == 1.0 or bool(latent_scale_per_token)),
        ),
        *spec_fields,
    )
    if fuse_mxfp8_wo:
        entry = kernel.call_dual_mxfp8 if has_extra else kernel.call_mxfp8
    else:
        entry = kernel.call_dual if has_extra else kernel
    if prepared is not None:
        return run_compiled(prepared, args)
    return b12x_launch(
        entry, compile_spec=compile_spec, compile_args=args, runtime_args=args
    )


@torch.library.custom_op(
    "b12x::sparse_mla_sm120_prefill_mg",
    mutates_args=("output", "lse_out"),
)
def _sparse_mla_prefill_mg_op(
    q: torch.Tensor,
    kv_flat: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_length: torch.Tensor,
    attn_sink_t: torch.Tensor,
    output: torch.Tensor,
    lse_out: torch.Tensor,
    sm_scale: float,
    latent_scale: float,
    page_block_size: int,
    topk: int,
    num_tiles: int,
    stride_kv_block: int,
    has_sink: bool,
    compute_mode: int,
    mg_n_hg: int,
    model_type: int,
    scale_format: int,
    fp8_rope: bool,
    latent_scale_per_token: bool = False,
) -> None:
    # SINGLE-CACHE op (DSV4 main / DSV4-BF16 / GLM MG). It carries the new
    # latent_scale runtime scalar and passes has_extra=False with extra device
    # args aliased to the main tensors (never read under const_expr(False)).
    _sparse_mla_prefill_mg_flat_launch(
        q,
        kv_flat,
        topk_indices,
        topk_length,
        attn_sink_t,
        output,
        lse_out,
        kv_flat,  # extra_kv_flat alias (never read)
        topk_indices,  # extra_indices alias (never read)
        topk_length,  # extra_len alias (never read)
        sm_scale,
        latent_scale,
        page_block_size,
        topk,
        num_tiles,
        stride_kv_block,
        has_sink,
        compute_mode,
        mg_n_hg,
        model_type,
        scale_format,
        fp8_rope,
        False,  # has_extra
        0,  # extra_topk
        0,  # num_main_tiles
        1,  # pbs_extra
        0,  # stride_extra_kv_block
        False,  # row_xor
        latent_scale_per_token=latent_scale_per_token,
    )


@_sparse_mla_prefill_mg_op.register_fake
def _sparse_mla_prefill_mg_fake(
    q: torch.Tensor,
    kv_flat: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_length: torch.Tensor,
    attn_sink_t: torch.Tensor,
    output: torch.Tensor,
    lse_out: torch.Tensor,
    sm_scale: float,
    latent_scale: float,
    page_block_size: int,
    topk: int,
    num_tiles: int,
    stride_kv_block: int,
    has_sink: bool,
    compute_mode: int,
    mg_n_hg: int,
    model_type: int,
    scale_format: int,
    fp8_rope: bool,
    latent_scale_per_token: bool = False,
) -> None:
    return None


@torch.library.custom_op(
    "b12x::sparse_mla_sm120_prefill_mg_dual",
    mutates_args=("output", "lse_out"),
)
def _sparse_mla_prefill_mg_dual_op(
    q: torch.Tensor,
    kv_flat: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_length: torch.Tensor,
    attn_sink_t: torch.Tensor,
    output: torch.Tensor,
    lse_out: torch.Tensor,
    extra_kv_flat: torch.Tensor,
    extra_indices_t: torch.Tensor,
    extra_len_t: torch.Tensor,
    sm_scale: float,
    latent_scale: float,
    page_block_size: int,
    topk: int,
    num_tiles: int,
    stride_kv_block: int,
    has_sink: bool,
    compute_mode: int,
    mg_n_hg: int,
    model_type: int,
    scale_format: int,
    extra_topk: int,
    num_main_tiles: int,
    pbs_extra: int,
    stride_extra_kv_block: int,
    row_xor: bool,
) -> None:
    # DUAL-CACHE op (DSV4 has_extra union -> MG). Separate from the single-cache
    # op; both carry the same outer-scale runtime scalar. has_extra is implicitly
    # True here.
    _sparse_mla_prefill_mg_flat_launch(
        q,
        kv_flat,
        topk_indices,
        topk_length,
        attn_sink_t,
        output,
        lse_out,
        extra_kv_flat,
        extra_indices_t,
        extra_len_t,
        sm_scale,
        latent_scale,
        page_block_size,
        topk,
        num_tiles,
        stride_kv_block,
        has_sink,
        compute_mode,
        mg_n_hg,
        model_type,
        scale_format,
        False,  # fp8_rope (dual cache is DSV4-only)
        True,  # has_extra
        extra_topk,
        num_main_tiles,
        pbs_extra,
        stride_extra_kv_block,
        row_xor,
    )


@_sparse_mla_prefill_mg_dual_op.register_fake
def _sparse_mla_prefill_mg_dual_fake(
    q: torch.Tensor,
    kv_flat: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_length: torch.Tensor,
    attn_sink_t: torch.Tensor,
    output: torch.Tensor,
    lse_out: torch.Tensor,
    extra_kv_flat: torch.Tensor,
    extra_indices_t: torch.Tensor,
    extra_len_t: torch.Tensor,
    sm_scale: float,
    latent_scale: float,
    page_block_size: int,
    topk: int,
    num_tiles: int,
    stride_kv_block: int,
    has_sink: bool,
    compute_mode: int,
    mg_n_hg: int,
    model_type: int,
    scale_format: int,
    extra_topk: int,
    num_main_tiles: int,
    pbs_extra: int,
    stride_extra_kv_block: int,
    row_xor: bool,
) -> None:
    return None


def run_unified_prefill_mg(
    *,
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    sm_scale: float,
    page_block_size: int,
    topk_length: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    lse_out: torch.Tensor | None = None,
    stride_kv_block: int | None = None,
    compute_mode: int = ComputeMode.FP8,
    mg_n_hg: int = 2,
    model_type: int = ModelType.DSV4,
    scale_format: int | None = None,
    latent_scale: float = 1.0,
    fp8_rope: bool | None = None,
    latent_scale_per_token: bool = False,
    extra_kv_cache: torch.Tensor | None = None,
    extra_indices: torch.Tensor | None = None,
    extra_topk_length: torch.Tensor | None = None,
    extra_page_block_size: int | None = None,
    stride_extra_kv_block: int | None = None,
    active_heads: int | None = None,
    head_offset: int = 0,
    traits_override: UnifiedMLATraits | None = None,
    prepared: object | None = None,
    mxfp8_wo_out: object | None = None,
    positions: torch.Tensor | None = None,
    cos_sin_cache: torch.Tensor | None = None,
    mxfp8_heads_per_group: int | None = None,
):
    if traits_override is not None:
        model_type = int(traits_override.model_type)
    else:
        model_type = int(model_type)
    is_glm = is_glm_model_type(model_type)
    # DSV4 dual-cache (has_extra) union. all-or-none + DSV4-only (GLM has no extra
    # section). Forced BF16-QK by the caller (FI ships dual-cache as BF16 only).
    has_extra = extra_kv_cache is not None
    if has_extra:
        if extra_indices is None or extra_page_block_size is None:
            raise ValueError(
                "SM120 sparse MLA MG dual-cache prefill requires extra_kv_cache, "
                "extra_indices, and extra_page_block_size together"
            )
        if is_glm:
            raise ValueError(
                "SM120 sparse MLA MG dual-cache prefill is DSV4-only "
                "(q_head_dim==512); GLM/DSV3.2 has no extra cache"
            )
    if traits_override is not None:
        traits = traits_override
        compute_mode = int(traits.compute_mode)
        scale_format = int(traits.scale_format)
        fp8_rope = bool(traits.fp8_rope)
        latent_scale_per_token = bool(traits.latent_scale_per_token)
    else:
        if scale_format is None:
            scale_format = (
                ScaleFormat.ARBITRARY_FP32 if is_glm else ScaleFormat.UE8M0_BYTE
            )
        scale_format = int(scale_format)
        traits = resolve_unplanned_traits(
            int(q.shape[-1]),
            kv_cache.dtype,
            int(kv_cache.shape[-1]),
            model_type=model_type,
            scale_format=scale_format,
            fp8_rope=fp8_rope,
            latent_scale_per_token=bool(latent_scale_per_token),
        )
        compute_mode = int(traits.compute_mode)
        fp8_rope = bool(traits.fp8_rope)
        latent_scale_per_token = bool(traits.latent_scale_per_token)
    expected_qdim = {
        ModelType.DSV4: _DSV4_HEAD_DIM,
        ModelType.GLM_NSA: _GLM_HEAD_DIM,
        ModelType.GLM_NEXT: _GLM_NEXT_HEAD_DIM,
        ModelType.DSV41: 512,
    }.get(model_type)
    if expected_qdim is None:
        raise ValueError(f"unsupported sparse MLA model_type={model_type}")
    if int(q.shape[-1]) != expected_qdim:
        raise ValueError(
            f"SM120 sparse MLA MG prefill ({'GLM' if is_glm else 'DSV4'}) expects "
            f"q_head_dim={expected_qdim}, got {int(q.shape[-1])}"
        )
    if int(mg_n_hg) not in (1, 2):
        raise ValueError(
            f"SM120 sparse MLA MG prefill supports mg_n_hg in {{1, 2}}, got {mg_n_hg}"
        )
    num_tokens, heads, _ = q.shape
    total_heads = int(heads)
    if active_heads is None:
        active_heads = total_heads
    active_heads = int(active_heads)
    head_offset = int(head_offset)
    if active_heads <= 0:
        raise ValueError(
            f"SM120 sparse MLA MG prefill requires active_heads>0, got {active_heads}"
        )
    if head_offset < 0 or head_offset + active_heads > total_heads:
        raise ValueError(
            "SM120 sparse MLA MG prefill head range out of bounds: "
            f"head_offset={head_offset}, active_heads={active_heads}, total_heads={total_heads}"
        )
    # heads_per_cta = mg_n_hg * HPB. mg_n_hg==2 covers paired head groups; mg_n_hg==1
    # covers a single-group launch, including 16-head tails and the heads==8
    # valid_hpb shard. The caller picks mg_n_hg and active head range.
    heads_per_cta = int(mg_n_hg) * int(traits.hpb)
    full_head_tile = active_heads % heads_per_cta == 0
    valid_hpb_shard = int(mg_n_hg) == 1 and active_heads == int(traits.hpb) // 2
    if not full_head_tile and not valid_hpb_shard:
        raise ValueError(
            f"SM120 sparse MLA MG prefill (mg_n_hg={mg_n_hg}) requires heads divisible "
            f"by {heads_per_cta} (or active_heads==hpb//2 with mg_n_hg==1 for the "
            f"8-head shard), got active_heads={active_heads}"
        )

    topk = int(topk_indices.shape[1])
    num_main_tiles = (topk + _CAND_WINDOW - 1) // _CAND_WINDOW
    device = q.device
    if topk_length is None:
        topk_length = torch.full((num_tokens,), topk, dtype=torch.int32, device=device)
    else:
        topk_length = topk_length.to(device=device, dtype=torch.int32).contiguous()

    has_sink = attn_sink is not None
    if has_sink:
        attn_sink_t = attn_sink.to(device=device, dtype=torch.float32).contiguous()
    else:
        # ``has_sink=False`` const-expr-elides every device read of this
        # argument. Reuse one caller-owned int32 length word as an f32-typed
        # placeholder instead of allocating a CUDA tensor on every serving
        # launch (including during graph capture).
        attn_sink_t = topk_length.view(torch.float32).as_strided((1,), (1,))

    if stride_kv_block is None:
        stride_kv_block = _cache_block_stride_bytes(
            kv_cache,
            page_size=int(page_block_size),
            is_glm=bool(is_glm),
            model_type=int(model_type),
            record_bytes=(
                None if model_type == ModelType.DSV41 else int(traits.kv_gmem_stride)
            ),
            cache_kind="swa",
        )

    q = q.contiguous()
    topk_indices = topk_indices.contiguous()
    fuse_mxfp8_wo = mxfp8_wo_out is not None
    if fuse_mxfp8_wo and output is not None:
        raise ValueError(
            "output and mxfp8_wo_out are mutually exclusive; pass output=None "
            "when using fused MLA->MXFP8 WO output"
        )
    if output is None and not fuse_mxfp8_wo:
        output = torch.empty(
            (num_tokens, heads, int(traits.d_v)),
            dtype=torch.bfloat16,
            device=device,
        )
    if lse_out is None:
        lse_out = torch.empty((num_tokens, heads), dtype=torch.float32, device=device)

    if has_extra:
        # DSV4 dual-cache union -> the separate dual op. num_main_tiles main chunks
        # then ceil(extra_topk/64) extra chunks; the kernel masks each section by
        # its per-token length. row_xor = (pbs_extra == 2) (FI USE_WFP8_ROW_XOR).
        pbs_extra = int(extra_page_block_size)
        if stride_extra_kv_block is None:
            stride_extra_kv_block = _cache_block_stride_bytes(
                extra_kv_cache,
                page_size=pbs_extra,
                is_glm=False,
                model_type=int(model_type),
                cache_kind="indexed",
            )
        extra_topk = int(extra_indices.shape[1])
        num_extra_tiles = (extra_topk + _CAND_WINDOW - 1) // _CAND_WINDOW
        num_tiles = num_main_tiles + num_extra_tiles
        row_xor = pbs_extra == 2
        extra_indices_t = extra_indices.contiguous()
        if extra_topk_length is None:
            extra_len_t = torch.full(
                (num_tokens,), extra_topk, dtype=torch.int32, device=device
            )
        else:
            extra_len_t = extra_topk_length.to(
                device=device, dtype=torch.int32
            ).contiguous()
        if (
            full_head_tile
            and active_heads == total_heads
            and head_offset == 0
            and not traits.fp8_internal
            and not fuse_mxfp8_wo
            and prepared is None
            and not compile_only_launches_enabled()
        ):
            torch.ops.b12x.sparse_mla_sm120_prefill_mg_dual(
                q,
                _cache_base_tensor(kv_cache),
                topk_indices,
                topk_length,
                attn_sink_t,
                output,
                lse_out,
                _cache_base_tensor(extra_kv_cache),
                extra_indices_t,
                extra_len_t,
                float(sm_scale),
                float(latent_scale),
                int(page_block_size),
                int(topk),
                int(num_tiles),
                int(stride_kv_block),
                bool(has_sink),
                int(compute_mode),
                int(mg_n_hg),
                model_type,
                scale_format,
                int(extra_topk),
                int(num_main_tiles),
                int(pbs_extra),
                int(stride_extra_kv_block),
                bool(row_xor),
            )
        else:
            result = _sparse_mla_prefill_mg_flat_launch(
                q,
                _cache_base_tensor(kv_cache),
                topk_indices,
                topk_length,
                attn_sink_t,
                output,
                lse_out,
                _cache_base_tensor(extra_kv_cache),
                extra_indices_t,
                extra_len_t,
                float(sm_scale),
                float(latent_scale),
                int(page_block_size),
                int(topk),
                int(num_tiles),
                int(stride_kv_block),
                bool(has_sink),
                int(compute_mode),
                int(mg_n_hg),
                model_type,
                scale_format,
                False,
                True,
                int(extra_topk),
                int(num_main_tiles),
                int(pbs_extra),
                int(stride_extra_kv_block),
                bool(row_xor),
                active_heads=active_heads,
                head_offset=head_offset,
                fp8_internal=bool(traits.fp8_internal),
                prepared=prepared,
                mxfp8_wo_out=mxfp8_wo_out,
                positions=positions,
                cos_sin_cache=cos_sin_cache,
                mxfp8_heads_per_group=mxfp8_heads_per_group,
            )
            if compile_only_launches_enabled():
                return result
        return (mxfp8_wo_out if fuse_mxfp8_wo else output), lse_out

    if (
        full_head_tile
        and active_heads == total_heads
        and head_offset == 0
        and not traits.fp8_internal
        and not fuse_mxfp8_wo
        and prepared is None
        and not compile_only_launches_enabled()
    ):
        torch.ops.b12x.sparse_mla_sm120_prefill_mg(
            q,
            _cache_base_tensor(kv_cache),
            topk_indices,
            topk_length,
            attn_sink_t,
            output,
            lse_out,
            float(sm_scale),
            float(latent_scale),
            int(page_block_size),
            int(topk),
            int(num_main_tiles),
            int(stride_kv_block),
            bool(has_sink),
            int(compute_mode),
            int(mg_n_hg),
            model_type,
            scale_format,
            bool(traits.fp8_rope),
            bool(latent_scale_per_token),
        )
    else:
        result = _sparse_mla_prefill_mg_flat_launch(
            q,
            _cache_base_tensor(kv_cache),
            topk_indices,
            topk_length,
            attn_sink_t,
            output,
            lse_out,
            _cache_base_tensor(kv_cache),  # extra_kv_flat alias (never read)
            topk_indices,  # extra_indices alias (never read)
            topk_length,  # extra_len alias (never read)
            float(sm_scale),
            float(latent_scale),
            int(page_block_size),
            int(topk),
            int(num_main_tiles),
            int(stride_kv_block),
            bool(has_sink),
            int(compute_mode),
            int(mg_n_hg),
            model_type,
            scale_format,
            bool(traits.fp8_rope),
            False,  # has_extra
            0,  # extra_topk
            0,  # num_main_tiles
            1,  # pbs_extra
            0,  # stride_extra_kv_block
            False,  # row_xor
            active_heads=active_heads,
            head_offset=head_offset,
            latent_scale_per_token=bool(latent_scale_per_token),
            fp8_internal=bool(traits.fp8_internal),
            prepared=prepared,
            mxfp8_wo_out=mxfp8_wo_out,
            positions=positions,
            cos_sin_cache=cos_sin_cache,
            mxfp8_heads_per_group=mxfp8_heads_per_group,
        )
        if compile_only_launches_enabled():
            return result
    return (mxfp8_wo_out if fuse_mxfp8_wo else output), lse_out
