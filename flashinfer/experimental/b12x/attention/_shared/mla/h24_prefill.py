# Copyright (c) 2025-2026 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Native one-launch 24-head DSV4.1 BF16 MLA prefill kernels for SM120.

Handles all 24 query heads in a single CTA per query token (320 threads = 8
math warps + 2 IO warps, 240/24 register split) with Wave 16.4/30.9 V2 upgrades
enabled by default on SM120:
- Early PDL ``griddepcontrol_launch_dependents()`` hoisted before S7 stores
- Empty-row zero-store fast exit (skips Q load, barriers, and SMEM staging)
- Zero-drain disjoint SWA->Indexed tile-0 prefetch (10 mbarriers, 0 B SMEM growth)
- S4 quad-max read, ``exp2``-before-rescale SFU/FMA overlap, deferred quad row-sum
- ``LDS.128`` QK loads with batch 4-scale unpack + contiguous-warp-dim predeq PV
- Optional Split-KV + last-CTA-wins fused merge for short prefills (``rows <= 128``)
  with runtime-adaptive S=1 fast-path when live rows >= 96
- Fused inverse-RoPE MXFP8 output (``H24PrefillMxfp8Kernel`` & ``H24PrefillSplitKernel``)
"""

from __future__ import annotations

from dataclasses import dataclass
import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics.atomics import (
    ld_shared_f32_offset,
    ld_shared_u32,
    st_shared_f32_offset,
    st_shared_u32,
    store_bf16x2,
)
from b12x._lib.intrinsics.constants import mma_m16n8k16_f32_bf16
from b12x._lib.intrinsics.conversion import cvt_f32x4_to_e4m3x4
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32, fmin_f32, rcp_approx_ftz
from b12x._lib.intrinsics.memory import (
    cp_async_bulk_g2s_mbar,
    get_ptr_as_int64,
    ld_global_cg_f32,
    ld_global_nc_u32,
    ld_global_u32,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x4_b16,
    shared_ptr_to_u32,
    st_global_cs_v4_u32,
    st_global_u32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.packed import (
    byte_perm,
    f32_to_raw_bits,
    mxfp8_pair_to_bf16x2_sm120,
    nvfp4_pair_to_bf16x2_sm120,
    pack_f32x2_to_bfloat2,
)
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x.attention._shared.cute.ops import LOG2_E
from b12x.attention._shared.mla import decode_math as dm
from b12x.attention._shared.mla.decode_math import (
    EPILOGUE_FINAL_BF16,
    EPILOGUE_PARTIAL_WRITEBACK,
    _NEG_INF,
    _exp2_approx_ftz_f32,
    _log2_approx_ftz_f32,
)
from b12x.attention._shared.mla.kernel import _exit_thread
from b12x.attention._shared.mla.prefill_mg import (
    _bf16x2_to_f32x2,
    _mxfp8_fast_b16_scale,
)
from b12x.attention._shared.mla.traits import (
    H24_DEFAULT_PREFILL_SPLITKV_MAX_ROWS as DEFAULT_PREFILL_SPLITKV_MAX_ROWS,
    H24_DEFAULT_PREFILL_SPLITS as DEFAULT_PREFILL_SPLITS,
    resolve_h24_prefill_splits as resolve_prefill_splits,
)

from .h24_decode import (
    BI,
    CAND_WINDOW,
    D_NOPE,
    FUSED_MERGE_MAX_SPLITS,
    H24_HEADS,
    HEADS,
    KV_SMEM_STRIDE,
    KV_SMEM_STRIDE_NVFP4,
    MATH_THREADS,
    N_V_CHUNKS,
    Q_NOPE_STRIDE,
    REDUCE_GROUP_BYTES,
    REDUCE_WARP_SUM_OFF,
    SM_P_STRIDE,
    SMEM_LIMIT,
    _ld_global_cg_u16,
    _ld_global_cg_v4_u32,
    _ld_shared_u8_offset_u32,
    _ld_shared_u16_offset_u32,
    _mxfp8_pv_pair_sel_sm120,
    _normalize_angles,
    _normalize_split_arrive,
    _nvfp4_pv_pair_sel_sm120,
    _pv_pair_inplace,
    _split_arrive_elect_last,
    check_traits,
    compute_balanced_split_ranges,
    s0_load_q24,
    s1_pair,
    s3_mask_and_scale_tag_pair,
    s4_finalize_row_sum_h24,
    s4_online_softmax_h24,
    s5_pair,
    s7_epilogue_h24,
    shared_split_arrive,
    st_shared_bf16x2_from_f32,
)

IO_THREADS = 64
BLOCK_THREADS = MATH_THREADS + IO_THREADS  # 320 (8 math warps + 2 IO warps)
IO_REGS = 24
MATH_REGS = 240
PREFILL_MBAR_COUNT = 10  # 2 SWA full + 3 IDX full + 2 SWA empty + 3 IDX empty
DEFAULT_ADAPTIVE_S1_MIN_LIVE = 96

KERNEL_ID = "attention.mla.sm120.prefill_h24"
KERNEL_ID_ROPE = "attention.mla.sm120.prefill_h24_rope"
KERNEL_VERSION = 3


def prefill_smem_offsets():
    """(name, offset, bytes) of the H24 prefill layout, mirrored by prefill_storage_cls."""

    def align(value, to):
        return (value + to - 1) // to * to

    regions = (
        ("q", HEADS * Q_NOPE_STRIDE * 2, 128),
        ("kv", 2 * BI * KV_SMEM_STRIDE, 128),
        ("tag", 3 * BI * 4, 16),
        ("mbar", PREFILL_MBAR_COUNT * 8, 16),
        ("reduce", 2 * REDUCE_GROUP_BYTES, 4),
        ("sm_p", 16 * SM_P_STRIDE * 2, 128),
        ("sm_p2", 8 * SM_P_STRIDE * 2, 16),
    )
    out, offset = [], 0
    for name, size, alignment in regions:
        offset = align(offset, alignment)
        out.append((name, offset, size))
        offset += size
    return tuple(out), align(offset, 128)


def is_h24_prefill_eligible(
    *,
    q: torch.Tensor,
    model_type: int,
    compute_mode: int,
    scale_format: int,
    fp8_rope: bool,
    latent_scale_per_token: bool,
    fp8_internal: bool,
    fuse_mxfp8_wo: bool = False,
    out_mxfp8_values: torch.Tensor | None = None,
    out_mxfp8_scale_mma: torch.Tensor | None = None,
    mxfp8_heads_per_group: int | None = None,
    latent_scale: float = 1.0,
) -> bool:
    """Return True when SM120 DSV4.1 BF16 24-head prefill should use ``H24PrefillKernel``."""
    from b12x.attention._shared.mla.traits import ComputeMode, ModelType, ScaleFormat

    if not q.is_cuda:
        return False
    if float(latent_scale) != 1.0:
        return False
    if int(q.shape[1]) != HEADS or int(q.shape[2]) != D_NOPE or int(q.stride(2)) != 1:
        return False
    if not (
        int(model_type) == int(ModelType.DSV41)
        and int(compute_mode) == int(ComputeMode.BF16)
        and int(scale_format) == int(ScaleFormat.NVFP4_E4M3)
        and not bool(fp8_rope)
        and not bool(latent_scale_per_token)
        and not bool(fp8_internal)
    ):
        return False
    has_mxfp8 = out_mxfp8_values is not None or out_mxfp8_scale_mma is not None
    if fuse_mxfp8_wo:
        if has_mxfp8:
            return False
        if mxfp8_heads_per_group is not None and (
            int(mxfp8_heads_per_group) <= 0 or HEADS % int(mxfp8_heads_per_group) != 0
        ):
            return False
        return True
    if has_mxfp8:
        if out_mxfp8_values is None or out_mxfp8_scale_mma is None:
            return False
        if mxfp8_heads_per_group is not None and (
            int(mxfp8_heads_per_group) <= 0 or HEADS % int(mxfp8_heads_per_group) != 0
        ):
            return False
    return True


@dataclass(frozen=True)
class H24PrefillLaunch:
    """Prepared native H24 prefill executable handle for direct b12x replay."""

    program: object
    num_splits: int
    fuse_rope: bool
    fuse_mxfp8_out: bool
    fuse_mxfp8_wo: bool = False
    mid_out_stride: tuple[int, ...] | None = None
    mid_lse_stride: tuple[int, ...] | None = None

    @property
    def __b12x_programs__(self):
        return getattr(self.program, "__b12x_programs__", ())

    @property
    def __b12x_dependencies__(self):
        return (self.program,)


@functools.lru_cache(maxsize=1)
def prefill_storage_cls():
    class SharedStorage:
        pass

    SharedStorage.__annotations__ = {
        "q": cute.struct.Align[
            cute.struct.MemRange[cutlass.BFloat16, HEADS * Q_NOPE_STRIDE], 128
        ],
        "kv": cute.struct.Align[
            cute.struct.MemRange[cutlass.Uint8, 2 * BI * KV_SMEM_STRIDE], 128
        ],
        "tag": cute.struct.Align[cute.struct.MemRange[cutlass.Uint32, 3 * BI], 16],
        "mbar": cute.struct.Align[
            cute.struct.MemRange[cutlass.Uint64, PREFILL_MBAR_COUNT], 16
        ],
        "reduce": cute.struct.MemRange[cutlass.Float32, 2 * REDUCE_GROUP_BYTES // 4],
        "sm_p": cute.struct.Align[
            cute.struct.MemRange[cutlass.BFloat16, 16 * SM_P_STRIDE], 128
        ],
        "sm_p2": cute.struct.Align[
            cute.struct.MemRange[cutlass.BFloat16, 8 * SM_P_STRIDE], 16
        ],
    }
    storage = cute.struct(SharedStorage)
    expected, total = prefill_smem_offsets()
    if dict(storage._offsets) != {name: offset for name, offset, _ in expected}:
        raise ValueError(
            f"H24 prefill SharedStorage offsets {dict(storage._offsets)} diverge from {expected}"
        )
    if int(storage.size_in_bytes()) != total or total > SMEM_LIMIT:
        raise ValueError(
            f"H24 prefill SharedStorage is {int(storage.size_in_bytes())} B (layout {total}, limit {SMEM_LIMIT})"
        )
    return storage


@dsl_user_op
def _unpack_dsv41_scales_4x_sm120(sc_word: Uint32, *, swa: bool, loc=None, ip=None):
    """Unpack 4 packed DSV4.1 scale bytes (UE8M0 for SWA, E4M3 for NVFP4) into 4 broadcast bf16x2 factors."""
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
    """Decode two packed DSV4.1 pairs (E4M3x2 for SWA, E2M1x2 for NVFP4) scaled by pre-unpacked bf16x2 ``factors``."""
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


_STAGE_STRIDE = 520  # Bank-conflict-free 24x520 BF16 epilogue staging (24,960 B <= 67,584 B kv SMEM; +4 banks/row)


@dsl_user_op
def _st_global_cs_u32(base_ptr: Int64, val: Uint32, *, loc=None, ip=None):
    """Store 32 bits to global memory with streaming (.cs / evict-first) hint."""
    llvm.inline_asm(
        None,
        [
            Int64(base_ptr).ir_value(loc=loc, ip=ip),
            Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_cs_v2_u32(base_ptr: Int64, v0: Uint32, v1: Uint32, *, loc=None, ip=None):
    """Store 64 bits (2 x uint32) to global memory with streaming (.cs / evict-first) hint."""
    llvm.inline_asm(
        None,
        [
            Int64(base_ptr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v2.u32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _unpack_swa_scales_2x_sm120(sc16: Uint32, *, loc=None, ip=None):
    """Unpack 2 packed UE8M0 bytes (in low 16 bits) into 2 broadcast bf16x2 scale factors."""
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [Uint32(sc16).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 sf;
            .reg .b32 p01;
            cvt.u16.u32 sf, $2;
            cvt.rn.bf16x2.ue8m0x2 p01, sf;
            prmt.b32 $0, p01, p01, 0x1010;
            prmt.b32 $1, p01, p01, 0x3232;
        }
        """,
        "=r,=r,r",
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
def _pv_pair_prescaled_sm120(
    q0: Uint32, q8: Uint32, f0: Uint32, f8: Uint32, *, swa: bool, loc=None, ip=None
):
    """Decode two DSV4.1 pairs (row0, row8) scaled by pre-unpacked bf16x2 factors (f0, f8)."""
    value_type = "e4m3x2" if swa else "e2m1x2"
    source_bits = 16 if swa else 8
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            Uint32(q0).ir_value(loc=loc, ip=ip),
            Uint32(q8).ir_value(loc=loc, ip=ip),
            Uint32(f0).ir_value(loc=loc, ip=ip),
            Uint32(f8).ir_value(loc=loc, ip=ip),
        ],
        f"""
        {{
            .reg .b{source_bits} hq0, hq8;
            .reg .b32 v0, v8;
            cvt.u{source_bits}.u32 hq0, $2;
            cvt.u{source_bits}.u32 hq8, $3;
            cvt.rn.bf16x2.{value_type} v0, hq0;
            cvt.rn.bf16x2.{value_type} v8, hq8;
            mul.bf16x2 $0, v0, $4;
            mul.bf16x2 $1, v8, $5;
        }}
        """,
        "=r,=r,r,r,r,r",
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
def _round_bf16_pair_to_f32(a: Float32, b: Float32, *, loc=None, ip=None):
    """Round two FP32 values to BF16 and widen back to FP32 (matches unfused BF16->quantize bit-for-bit)."""
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(f32, f32)>"),
        [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 pk, lo, hi;
            cvt.rn.bf16x2.f32 pk, $3, $2;
            shl.b32 lo, pk, 16;
            and.b32 hi, pk, 0xFFFF0000;
            mov.b32 $0, lo;
            mov.b32 $1, hi;
        }
        """,
        "=f,=f,f,f",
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
def _io_issue_gather_dsv41_prefill(
    kv_cache_u8: cute.Tensor,
    topk_indices: cute.Tensor,
    kv_dst_addr: Int32,
    tag_dst_addr: Int32,
    full_mbar_ptr,
    g_start: Int32,
    g_end: Int32,
    stride_kv_block: Int64,
    io_lane: Int32,
    *,
    page_block_size: cutlass.Constexpr,
    dsv41_swa: cutlass.Constexpr,
):
    """Single-pass DSV41 prefill IO gather for 64 IO threads (2 warps, 1 candidate per thread).

    Uses default L2 residency (``cp_async_bulk_g2s_mbar`` — avoids L2 thrashing across CTAs) and
    bank-conflict-free SMEM row strides: 528 B (+4 banks/row) for SWA MXFP8 and 304 B (+12
    banks/row) for Indexed NVFP4, with source tags stored in the separate ``[3, 64]`` u32 ``tag``
    SMEM array. Loads ``topk_indices[g_start + entry]`` ONCE, counts exact valid lanes per IO warp
    via ``vote_ballot_sync`` + ``popc`` to skip invalid tail/sentinel TMA gathers (``idx_raw < 0``)
    with exact ``mbarrier_expect_tx(warp_valid * _nope)`` accounting, then overlaps ``source_tag``
    store + CTA fence under TMA before each IO warp arrives.
    """
    _ios = Int64(528 if dsv41_swa else 288)
    _nope = Int32(528 if dsv41_swa else 288)
    _row_stride = cutlass.const_expr(
        KV_SMEM_STRIDE if dsv41_swa else KV_SMEM_STRIDE_NVFP4
    )
    _valid_tag = Uint32(1 if dsv41_swa else 0)
    _pbs = Int32(page_block_size)

    entry = io_lane
    cand_pos = g_start + entry
    idx_raw = Int32(-1)
    if cand_pos < g_end:
        idx_raw = Int32(topk_indices[cand_pos])

    is_valid = idx_raw >= Int32(0)
    warp_valid = Int32(cute.arch.popc(cute.arch.vote_ballot_sync(is_valid)))
    if (io_lane & Int32(31)) == Int32(0):
        if warp_valid > Int32(0):
            cute.arch.mbarrier_expect_tx(full_mbar_ptr, warp_valid * _nope)
    cute.arch.sync_warp()

    if is_valid:
        block_idx = idx_raw // _pbs
        local_idx = idx_raw - block_idx * _pbs
        data_base_off = Int64(block_idx) * stride_kv_block + Int64(local_idx) * _ios
        row_dst = kv_dst_addr + entry * Int32(_row_stride)
        cp_async_bulk_g2s_mbar(
            row_dst,
            get_ptr_as_int64(kv_cache_u8, data_base_off),
            _nope,
            shared_ptr_to_u32(full_mbar_ptr),
        )

    source_tag = _valid_tag
    if not is_valid:
        source_tag = Uint32(2)
    st_shared_u32(tag_dst_addr + entry * Int32(4), source_tag)
    cute.arch.fence_acq_rel_cta()
    cute.arch.sync_warp()
    if (io_lane & Int32(31)) == Int32(0):
        cute.arch.mbarrier_arrive(full_mbar_ptr)


@cute.jit
def _s1_pair_prefill_v2(
    qk,
    qk2,
    q_addr: Int32,
    kv_addr: Int32,
    tag_addr: Int32,
    warp_first_cand: Int32,
    lane: Int32,
    *,
    known_swa: cutlass.Constexpr,
):
    """Prefill-only V2 QK for 16 + 8 heads: LDS.128 K loads, batch 4-scale unpack, 1-step K prefetch."""
    kv_row_stride = cutlass.const_expr(
        KV_SMEM_STRIDE if known_swa else KV_SMEM_STRIDE_NVFP4
    )
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    kv_gid_row = warp_first_cand + gid
    tag = ld_shared_u32(tag_addr + kv_gid_row * Int32(4)).to(Int32)
    want_tag = Int32(1 if known_swa else 0)
    valid = tag == want_tag
    all_valid = cute.arch.vote_all_sync(valid)
    none_valid = cute.arch.vote_all_sync(not valid)

    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_row2 = Int32(16) + (lane & Int32(7))
    a_col = (lane >> Int32(4)) * Int32(8)
    row = kv_addr + kv_gid_row * Int32(kv_row_stride)
    q_a_base = q_addr + (a_row * Int32(Q_NOPE_STRIDE) + a_col) * Int32(2)
    q_c_base = q_addr + (a_row2 * Int32(Q_NOPE_STRIDE) + a_col) * Int32(2)
    q0, q1, q2, q3 = qk[0], qk[1], qk[2], qk[3]
    r0, r1, r2, r3 = qk2[0], qk2[1], qk2[2], qk2[3]

    if all_valid:
        if cutlass.const_expr(known_swa):
            sw0, sw1, sw2, sw3 = ld_shared_v4_u32(row + Int32(512))
            sc_words = (sw0, sw1, sw2, sw3)
            tid_pair = (tid & Int32(2)) != Int32(0)
            tid_hi_shift = ((tid & Int32(1)) * Int32(16)).to(Uint32)
            w0, w1, w2, w3 = ld_shared_v4_u32(row)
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
                            row + Int32((gstep + 1) * 16)
                        )
                    wp0 = w0
                    wp1 = w2
                    if tid_pair:
                        wp0 = w1
                        wp1 = w3
                    b0, b1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                        wp0 >> tid_hi_shift,
                        wp1 >> tid_hi_shift,
                        factors_list[step],
                        swa=True,
                    )
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_a_base + Int32(ko_imm * 2))
                    q0, q1, q2, q3 = mma_m16n8k16_f32_bf16(
                        q0, q1, q2, q3, a0, a1, a2, a3, b0, b1
                    )
                    c0, c1, c2, c3 = ldmatrix_m8n8x4_b16(q_c_base + Int32(ko_imm * 2))
                    r0, r1, r2, r3 = mma_m16n8k16_f32_bf16(
                        r0, r1, r2, r3, c0, c1, c2, c3, b0, b1
                    )
                    if cutlass.const_expr(gstep + 1 < 32):
                        w0, w1, w2, w3 = w0_n, w1_n, w2_n, w3_n
        else:
            sw0, sw1, sw2, sw3 = ld_shared_v4_u32(row + Int32(256))
            sw4, sw5, sw6, sw7 = ld_shared_v4_u32(row + Int32(272))
            sc_words = (sw0, sw1, sw2, sw3, sw4, sw5, sw6, sw7)
            tid_shift = (tid * Int32(8)).to(Uint32)
            # Bank-conflict-free LDS.128 loads 16 B (2 k-steps) broadcast across the 4-lane quad (16 LDS vs 64, 0 shfl).
            w0, w1, w2, w3 = ld_shared_v4_u32(row)
            for blk in cutlass.range_constexpr(8):
                f0, f1, f2, f3 = _unpack_dsv41_scales_4x_sm120(sc_words[blk], swa=False)
                factors_pair = ((f0, f1), (f2, f3))
                for half in cutlass.range_constexpr(2):
                    h_idx = blk * 2 + half
                    if cutlass.const_expr(h_idx + 1 < 16):
                        w0_n, w1_n, w2_n, w3_n = ld_shared_v4_u32(
                            row + Int32((h_idx + 1) * 16)
                        )
                    fe, fo = factors_pair[half]
                    ko0 = h_idx * 32
                    b0, b1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                        w0 >> tid_shift,
                        w1 >> tid_shift,
                        fe,
                        swa=False,
                    )
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_a_base + Int32(ko0 * 2))
                    q0, q1, q2, q3 = mma_m16n8k16_f32_bf16(
                        q0, q1, q2, q3, a0, a1, a2, a3, b0, b1
                    )
                    c0, c1, c2, c3 = ldmatrix_m8n8x4_b16(q_c_base + Int32(ko0 * 2))
                    r0, r1, r2, r3 = mma_m16n8k16_f32_bf16(
                        r0, r1, r2, r3, c0, c1, c2, c3, b0, b1
                    )

                    ko1 = ko0 + 16
                    b0, b1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                        w2 >> tid_shift,
                        w3 >> tid_shift,
                        fo,
                        swa=False,
                    )
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_a_base + Int32(ko1 * 2))
                    q0, q1, q2, q3 = mma_m16n8k16_f32_bf16(
                        q0, q1, q2, q3, a0, a1, a2, a3, b0, b1
                    )
                    c0, c1, c2, c3 = ldmatrix_m8n8x4_b16(q_c_base + Int32(ko1 * 2))
                    r0, r1, r2, r3 = mma_m16n8k16_f32_bf16(
                        r0, r1, r2, r3, c0, c1, c2, c3, b0, b1
                    )
                    if cutlass.const_expr(h_idx + 1 < 16):
                        w0, w1, w2, w3 = w0_n, w1_n, w2_n, w3_n
    elif not none_valid:
        if cutlass.const_expr(known_swa):
            sw0, sw1, sw2, sw3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            if valid:
                sw0, sw1, sw2, sw3 = ld_shared_v4_u32(row + Int32(512))
            sc_words = (sw0, sw1, sw2, sw3)
            lane_data_base = row + tid * Int32(2)
            for sw_idx in cutlass.range_constexpr(4):
                f0, f1, f2, f3 = _unpack_dsv41_scales_4x_sm120(
                    sc_words[sw_idx], swa=True
                )
                factors_list = (f0, f0, f1, f1, f2, f2, f3, f3)
                for step in cutlass.range_constexpr(8):
                    ko_imm = (sw_idx * 8 + step) * 16
                    b0, b1 = Uint32(0), Uint32(0)
                    if valid:
                        p0 = _ld_shared_u16_offset_u32(lane_data_base, ko_imm)
                        p1 = _ld_shared_u16_offset_u32(lane_data_base, ko_imm + 8)
                        b0, b1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                            p0,
                            p1,
                            factors_list[step],
                            swa=True,
                        )
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_a_base + Int32(ko_imm * 2))
                    q0, q1, q2, q3 = mma_m16n8k16_f32_bf16(
                        q0, q1, q2, q3, a0, a1, a2, a3, b0, b1
                    )
                    c0, c1, c2, c3 = ldmatrix_m8n8x4_b16(q_c_base + Int32(ko_imm * 2))
                    r0, r1, r2, r3 = mma_m16n8k16_f32_bf16(
                        r0, r1, r2, r3, c0, c1, c2, c3, b0, b1
                    )
        else:
            sw0, sw1, sw2, sw3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            sw4, sw5, sw6, sw7 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            if valid:
                sw0, sw1, sw2, sw3 = ld_shared_v4_u32(row + Int32(256))
                sw4, sw5, sw6, sw7 = ld_shared_v4_u32(row + Int32(272))
            sc_words = (sw0, sw1, sw2, sw3, sw4, sw5, sw6, sw7)
            lane_data_base = row + tid
            for blk in cutlass.range_constexpr(8):
                f0, f1, f2, f3 = _unpack_dsv41_scales_4x_sm120(sc_words[blk], swa=False)
                factors_list = (f0, f1, f2, f3)
                for ks in cutlass.range_constexpr(4):
                    ko_imm = blk * 64 + ks * 16
                    byte_imm = blk * 32 + ks * 8
                    b0, b1 = Uint32(0), Uint32(0)
                    if valid:
                        p0 = _ld_shared_u8_offset_u32(lane_data_base, byte_imm)
                        p1 = _ld_shared_u8_offset_u32(lane_data_base, byte_imm + 4)
                        b0, b1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                            p0,
                            p1,
                            factors_list[ks],
                            swa=False,
                        )
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_a_base + Int32(ko_imm * 2))
                    q0, q1, q2, q3 = mma_m16n8k16_f32_bf16(
                        q0, q1, q2, q3, a0, a1, a2, a3, b0, b1
                    )
                    c0, c1, c2, c3 = ldmatrix_m8n8x4_b16(q_c_base + Int32(ko_imm * 2))
                    r0, r1, r2, r3 = mma_m16n8k16_f32_bf16(
                        r0, r1, r2, r3, c0, c1, c2, c3, b0, b1
                    )

    qk[0], qk[1], qk[2], qk[3] = q0, q1, q2, q3
    qk2[0], qk2[1], qk2[2], qk2[3] = r0, r1, r2, r3
    return qk, qk2, all_valid, tag


@cute.jit
def _s4_online_softmax_prefill_v2(
    qk0,
    qk1,
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    gmax0_frag: cute.Tensor,
    gmax1_frag: cute.Tensor,
    gsum0_frag: cute.Tensor,
    gsum1_frag: cute.Tensor,
    reduce_addr: Int32,
    is_first: cutlass.Boolean,
    warp_id: Int32,
    lane: Int32,
):
    """Prefill-only V2 S4: quad-max read (6 LDS.32 + 6 shfl), exp2-before-rescale SFU/FMA overlap, deferred quad sum."""
    bar_kw = dict(barrier_id=3, number_of_threads=MATH_THREADS)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)

    lm00 = fmax_f32(qk0[0], qk0[1])
    lm01 = fmax_f32(qk0[2], qk0[3])
    lm10 = fmax_f32(qk1[0], qk1[1])
    lm00 = fmax_f32(lm00, cute.arch.shuffle_sync_bfly(lm00, offset=2))
    lm01 = fmax_f32(lm01, cute.arch.shuffle_sync_bfly(lm01, offset=2))
    lm10 = fmax_f32(lm10, cute.arch.shuffle_sync_bfly(lm10, offset=2))
    lm00 = fmax_f32(lm00, cute.arch.shuffle_sync_bfly(lm00, offset=1))
    lm01 = fmax_f32(lm01, cute.arch.shuffle_sync_bfly(lm01, offset=1))
    lm10 = fmax_f32(lm10, cute.arch.shuffle_sync_bfly(lm10, offset=1))

    reduce_warp_head_addr = reduce_addr + (warp_id * Int32(16) + gid) * Int32(4)
    if tid == Int32(0):
        st_shared_f32_offset(reduce_warp_head_addr, 0, lm00)
        st_shared_f32_offset(reduce_warp_head_addr, 8 * 4, lm01)
        st_shared_f32_offset(reduce_warp_head_addr, REDUCE_GROUP_BYTES, lm10)
    cute.arch.barrier(**bar_kw)

    # Quad-max read: each lane tid in 0..3 reads warps (tid, tid+4) -> 6 LDS.32 + 6 shfl.bfly vs 24 LDS.32.
    w_addr = reduce_addr + (tid * Int32(16) + gid) * Int32(4)
    bmax00 = fmax_f32(
        ld_shared_f32_offset(w_addr, 0), ld_shared_f32_offset(w_addr, 4 * 16 * 4)
    )
    bmax01 = fmax_f32(
        ld_shared_f32_offset(w_addr, 8 * 4),
        ld_shared_f32_offset(w_addr, 4 * 16 * 4 + 8 * 4),
    )
    bmax10 = fmax_f32(
        ld_shared_f32_offset(w_addr, REDUCE_GROUP_BYTES),
        ld_shared_f32_offset(w_addr, REDUCE_GROUP_BYTES + 4 * 16 * 4),
    )
    bmax00 = fmax_f32(bmax00, cute.arch.shuffle_sync_bfly(bmax00, offset=2))
    bmax01 = fmax_f32(bmax01, cute.arch.shuffle_sync_bfly(bmax01, offset=2))
    bmax10 = fmax_f32(bmax10, cute.arch.shuffle_sync_bfly(bmax10, offset=2))
    bmax00 = fmax_f32(bmax00, cute.arch.shuffle_sync_bfly(bmax00, offset=1))
    bmax01 = fmax_f32(bmax01, cute.arch.shuffle_sync_bfly(bmax01, offset=1))
    bmax10 = fmax_f32(bmax10, cute.arch.shuffle_sync_bfly(bmax10, offset=1))

    ngm00 = bmax00
    ngm01 = bmax01
    ngm10 = bmax10
    alpha00 = Float32(1.0)
    alpha01 = Float32(1.0)
    alpha10 = Float32(1.0)
    if is_first:
        gmax0_frag[0] = ngm00
        gmax0_frag[1] = ngm01
        gmax1_frag[0] = ngm10
    else:
        old_m00 = gmax0_frag[0]
        old_m01 = gmax0_frag[1]
        old_m10 = gmax1_frag[0]
        ngm00 = fmax_f32(old_m00, bmax00)
        ngm01 = fmax_f32(old_m01, bmax01)
        ngm10 = fmax_f32(old_m10, bmax10)
        alpha00 = _exp2_approx_ftz_f32(old_m00 - ngm00)
        alpha01 = _exp2_approx_ftz_f32(old_m01 - ngm01)
        alpha10 = _exp2_approx_ftz_f32(old_m10 - ngm10)
        gmax0_frag[0] = ngm00
        gmax0_frag[1] = ngm01
        gmax1_frag[0] = ngm10

    # Issue probability exp2 on the SFU BEFORE rescaling accumulators on FMA for SFU/FMA pipe overlap.
    p00 = _exp2_approx_ftz_f32(qk0[0] - ngm00)
    p01 = _exp2_approx_ftz_f32(qk0[1] - ngm00)
    p02 = _exp2_approx_ftz_f32(qk0[2] - ngm01)
    p03 = _exp2_approx_ftz_f32(qk0[3] - ngm01)
    p10 = _exp2_approx_ftz_f32(qk1[0] - ngm10)
    p11 = _exp2_approx_ftz_f32(qk1[1] - ngm10)

    if not is_first:
        if fmin_f32(alpha00, alpha01) < Float32(1.0):
            for vc in cutlass.range_constexpr(N_V_CHUNKS):
                acc0_frag[vc * 4 + 0] = acc0_frag[vc * 4 + 0] * alpha00
                acc0_frag[vc * 4 + 1] = acc0_frag[vc * 4 + 1] * alpha00
                acc0_frag[vc * 4 + 2] = acc0_frag[vc * 4 + 2] * alpha01
                acc0_frag[vc * 4 + 3] = acc0_frag[vc * 4 + 3] * alpha01
            gsum0_frag[0] = gsum0_frag[0] * alpha00
            gsum0_frag[1] = gsum0_frag[1] * alpha01

        if alpha10 < Float32(1.0):
            for vc in cutlass.range_constexpr(N_V_CHUNKS):
                acc1_frag[vc * 2 + 0] = acc1_frag[vc * 2 + 0] * alpha10
                acc1_frag[vc * 2 + 1] = acc1_frag[vc * 2 + 1] * alpha10
            gsum1_frag[0] = gsum1_frag[0] * alpha10

    # Defer 4-lane quad row-sum butterfly to _s4_finalize_row_sum_prefill_v2 (linear under alpha rescaling).
    gsum0_frag[0] = gsum0_frag[0] + (p00 + p01)
    gsum0_frag[1] = gsum0_frag[1] + (p02 + p03)
    gsum1_frag[0] = gsum1_frag[0] + (p10 + p11)
    return [p00, p01, p02, p03], [p10, p11, Float32(0.0), Float32(0.0)]


@cute.jit
def _s4_finalize_row_sum_prefill_v2(
    gs0,
    gs1,
    reduce0_sum_addr: Int32,
    reduce1_sum_addr: Int32,
    warp_id: Int32,
    lane: Int32,
):
    """Prefill-only V2 row-sum finalizer: 4-lane deferred quad butterfly + 6 LDS.32 quad-sum read."""
    bar_kw = dict(barrier_id=3, number_of_threads=MATH_THREADS)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)

    s00 = gs0[0]
    s01 = gs0[1]
    s10 = gs1[0]
    s00 = s00 + cute.arch.shuffle_sync_bfly(s00, offset=2)
    s01 = s01 + cute.arch.shuffle_sync_bfly(s01, offset=2)
    s10 = s10 + cute.arch.shuffle_sync_bfly(s10, offset=2)
    s00 = s00 + cute.arch.shuffle_sync_bfly(s00, offset=1)
    s01 = s01 + cute.arch.shuffle_sync_bfly(s01, offset=1)
    s10 = s10 + cute.arch.shuffle_sync_bfly(s10, offset=1)

    if tid == Int32(0):
        st_shared_f32_offset(
            reduce0_sum_addr + (warp_id * Int32(16) + gid) * Int32(4), 0, s00
        )
        st_shared_f32_offset(
            reduce0_sum_addr + (warp_id * Int32(16) + gid) * Int32(4), 8 * 4, s01
        )
        st_shared_f32_offset(
            reduce1_sum_addr + (warp_id * Int32(16) + gid) * Int32(4), 0, s10
        )
    cute.arch.barrier(**bar_kw)

    w0_addr = reduce0_sum_addr + (tid * Int32(16) + gid) * Int32(4)
    w1_addr = reduce1_sum_addr + (tid * Int32(16) + gid) * Int32(4)
    t00 = ld_shared_f32_offset(w0_addr, 0) + ld_shared_f32_offset(w0_addr, 4 * 16 * 4)
    t01 = ld_shared_f32_offset(w0_addr, 8 * 4) + ld_shared_f32_offset(
        w0_addr, 4 * 16 * 4 + 8 * 4
    )
    t10 = ld_shared_f32_offset(w1_addr, 0) + ld_shared_f32_offset(w1_addr, 4 * 16 * 4)
    t00 = t00 + cute.arch.shuffle_sync_bfly(t00, offset=2)
    t01 = t01 + cute.arch.shuffle_sync_bfly(t01, offset=2)
    t10 = t10 + cute.arch.shuffle_sync_bfly(t10, offset=2)
    t00 = t00 + cute.arch.shuffle_sync_bfly(t00, offset=1)
    t01 = t01 + cute.arch.shuffle_sync_bfly(t01, offset=1)
    t10 = t10 + cute.arch.shuffle_sync_bfly(t10, offset=1)
    gs0[0] = t00
    gs0[1] = t01
    gs1[0] = t10
    return gs0, gs1


@cute.jit
def _transpose_swa_v4_row(
    d0: Uint32,
    d1: Uint32,
    d2: Uint32,
    d3: Uint32,
    gp_odd: cutlass.Boolean,
    gp_hi: cutlass.Boolean,
):
    """4x4 u32 transpose across gid_pair lanes (offsets 8, 16) packing all 8 vc pairs for SWA MXFP8."""
    t0 = byte_perm(d0, d2, Int32(0x5410))
    t1 = byte_perm(d0, d2, Int32(0x7632))
    t2 = byte_perm(d1, d3, Int32(0x5410))
    t3 = byte_perm(d1, d3, Int32(0x7632))

    send_a = t0 if gp_odd else t1
    send_b = t2 if gp_odd else t3
    recv_a = cute.arch.shuffle_sync_bfly(send_a, offset=8)
    recv_b = cute.arch.shuffle_sync_bfly(send_b, offset=8)

    a0 = recv_a if gp_odd else t0
    a1 = t1 if gp_odd else recv_a
    b0 = recv_b if gp_odd else t2
    b1 = t3 if gp_odd else recv_b

    s2_0 = a0 if gp_hi else b0
    s2_1 = a1 if gp_hi else b1
    r2_0 = cute.arch.shuffle_sync_bfly(s2_0, offset=16)
    r2_1 = cute.arch.shuffle_sync_bfly(s2_1, offset=16)

    out0 = r2_0 if gp_hi else a0
    out1 = r2_1 if gp_hi else a1
    out2 = b0 if gp_hi else r2_0
    out3 = b1 if gp_hi else r2_1
    return out0, out1, out2, out3


@cute.jit
def _transpose_nvfp4_v2_row(
    d0: Uint32, d1: Uint32, nvfp4_perm_sel: Int32, gp_hi: cutlass.Boolean
):
    """4x4 u8-pair transpose across gid_pair lanes (3 shfl.bfly) packing all 8 vc bytes for NVFP4."""
    u0 = byte_perm(d0, d1, Int32(0x5140))
    u1 = byte_perm(d0, d1, Int32(0x7362))
    p_u0 = cute.arch.shuffle_sync_bfly(u0, offset=8)
    p_u1 = cute.arch.shuffle_sync_bfly(u1, offset=8)
    a = byte_perm(u0, p_u0, nvfp4_perm_sel)
    b = byte_perm(u1, p_u1, nvfp4_perm_sel)
    send = a if gp_hi else b
    recv = cute.arch.shuffle_sync_bfly(send, offset=16)
    r_lo = recv if gp_hi else a
    r_hi = b if gp_hi else recv
    return r_lo, r_hi


@dsl_user_op
def _unpack_2x_scales_predeq_h24(
    sc_mine: Uint32,
    sc_peer: Uint32,
    sc_sel: Int32,
    *,
    swa: bool,
    loc=None,
    ip=None,
):
    """Unpack 2 even/odd row scale pairs (bf16x2) after offset=4 exchange."""
    scale_type = "ue8m0x2" if swa else "e4m3x2"
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            Uint32(sc_mine).ir_value(loc=loc, ip=ip),
            Uint32(sc_peer).ir_value(loc=loc, ip=ip),
            Int32(sc_sel).ir_value(loc=loc, ip=ip),
        ],
        f"""
        {{
            .reg .b16 s0, s1;
            .reg .b32 merged;
            prmt.b32 merged, $2, $3, $4;
            mov.b32 {{s0, s1}}, merged;
            cvt.rn.bf16x2.{scale_type} $0, s0;
            cvt.rn.bf16x2.{scale_type} $1, s1;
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
def _interleave_nvfp4_predeq_h24(
    mine: Uint32, peer: Uint32, is_odd_i32: Int32, *, loc=None, ip=None
) -> Uint32:
    """Interleave raw E2M1 nibbles of mine and offset=4 peer across all 4 bytes at once."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(mine).ir_value(loc=loc, ip=ip),
                Uint32(peer).ir_value(loc=loc, ip=ip),
                Int32(is_odd_i32).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .pred podd;
                .reg .b32 sh_l, sh_r, lo_s, hi_s, a, b;
                setp.ne.s32 podd, $3, 0;
                shl.b32 sh_l, $2, 4;
                shr.u32 sh_r, $2, 4;
                selp.b32 lo_s, sh_r, $1, podd;
                selp.b32 hi_s, $1, sh_l, podd;
                and.b32 a, lo_s, 0x0f0f0f0f;
                and.b32 b, hi_s, 0xf0f0f0f0;
                or.b32 $0, a, b;
            }""",
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pv_pair_prescaled_swa_half_h24(
    w0: Uint32,
    w8: Uint32,
    f0: Uint32,
    f8: Uint32,
    *,
    hi: bool,
    loc=None,
    ip=None,
):
    """Decode low or high E4M3x2 halfword directly into scaled BF16x2 (F2FP.E4M3.UNPACK_B .H1, 0 SHF)."""
    pick = "q0_hi" if hi else "q0_lo"
    pick8 = "q8_hi" if hi else "q8_lo"
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            Uint32(w0).ir_value(loc=loc, ip=ip),
            Uint32(w8).ir_value(loc=loc, ip=ip),
            Uint32(f0).ir_value(loc=loc, ip=ip),
            Uint32(f8).ir_value(loc=loc, ip=ip),
        ],
        f"""
        {{
            .reg .b16 q0_lo, q0_hi, q8_lo, q8_hi;
            .reg .b32 v0, v8;
            mov.b32 {{q0_lo, q0_hi}}, $2;
            mov.b32 {{q8_lo, q8_hi}}, $3;
            cvt.rn.bf16x2.e4m3x2 v0, {pick};
            cvt.rn.bf16x2.e4m3x2 v8, {pick8};
            mul.bf16x2 $0, v0, $4;
            mul.bf16x2 $1, v8, $5;
        }}
        """,
        "=r,=r,r,r,r,r",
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
def _pv_pair_prefill_v2_contig(
    accn: cute.Tensor,
    accn2: cute.Tensor,
    sm_p_addr: Int32,
    sm_p2_addr: Int32,
    kv_addr: Int32,
    tag_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    latent_scale: Float32,
    *,
    known_swa: cutlass.Constexpr,
    predeq_pv: cutlass.Constexpr = False,
):
    """Wave 30.8 PF30.8-3D contiguous-warp-dims PV (d = warp_id*64 + vc*8 + ...).

    Each math warp owns one contiguous 64-dim block:
    - SWA MXFP8: 2 zero-bank-conflict ``LDS.128`` + 2 ``LDS.U16`` scale loads per ``ks`` (vs 16 ``LDS.U16`` +
      2 ``LDS.128``), unpacking 2 UE8M0 scales once per ``ks`` instead of 8x.
    - Indexed NVFP4: 2 zero-bank-conflict ``LDS.64`` + 2 ``LDS.32`` scale loads per ``ks`` (vs 16 ``LDS.U8`` +
      4 ``LDS.128``), unpacking 4 E4M3 scales once per ``ks`` instead of 8x.
    """
    kv_row_stride = cutlass.const_expr(
        KV_SMEM_STRIDE if known_swa else KV_SMEM_STRIDE_NVFP4
    )
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    entry_parity = gid & Int32(1)
    gp = gid >> Int32(1)
    gp_odd = (gp & Int32(1)) != Int32(0)
    gp_hi = (gp & Int32(2)) != Int32(0)
    pair_selector = Int32(0x5410 if entry_parity == Int32(0) else 0x3276)
    nvfp4_perm_sel = Int32(0x3276 if gp_odd else 0x5410)
    sc_sel_lo = Int32(0x5140 if entry_parity == Int32(0) else 0x1504)
    sc_sel_hi = Int32(0x7362 if entry_parity == Int32(0) else 0x3726)
    swa_perm_sel = Int32(0x6240 if entry_parity == Int32(0) else 0x3715)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_row2 = lane & Int32(7)
    a_col = (lane >> Int32(4)) * Int32(8)
    want_tag = Int32(1 if known_swa else 0)
    if cutlass.const_expr(known_swa):
        data_off = warp_id * Int32(64) + gp * Int32(16)
        sc_off = Int32(512) + warp_id * Int32(2)
    else:
        data_off = warp_id * Int32(32) + gp * Int32(8)
        sc_off = Int32(256) + warp_id * Int32(4)

    for ks in cutlass.range_constexpr(BI // 16):
        k_base = Int32(ks * 16)
        ent0 = k_base + tid * Int32(2) + entry_parity
        row0 = kv_addr + ent0 * Int32(kv_row_stride)
        row8 = row0 + Int32(8 * kv_row_stride)
        tag0 = ld_shared_u32(tag_addr + ent0 * Int32(4)).to(Int32)
        tag8 = ld_shared_u32(tag_addr + (ent0 + Int32(8)) * Int32(4)).to(Int32)
        v0_ok = tag0 == want_tag
        v8_ok = tag8 == want_tag
        none_valid = cute.arch.vote_all_sync((not v0_ok) & (not v8_ok))
        if not none_valid:
            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                sm_p_addr + (a_row * Int32(SM_P_STRIDE) + (k_base + a_col)) * Int32(2)
            )
            c0, c1, c2, c3 = ldmatrix_m8n8x4_b16(
                sm_p2_addr + (a_row2 * Int32(SM_P_STRIDE) + (k_base + a_col)) * Int32(2)
            )
            all_valid = cute.arch.vote_all_sync(v0_ok & v8_ok)
            if cutlass.const_expr(known_swa):
                sc0_u, sc8_u = Uint32(0), Uint32(0)
                d0_0, d0_1, d0_2, d0_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                d8_0, d8_1, d8_2, d8_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if all_valid:
                    sc0_u = _ld_shared_u16_offset_u32(row0 + sc_off, 0)
                    sc8_u = _ld_shared_u16_offset_u32(row8 + sc_off, 0)
                    d0_0, d0_1, d0_2, d0_3 = ld_shared_v4_u32(row0 + data_off)
                    d8_0, d8_1, d8_2, d8_3 = ld_shared_v4_u32(row8 + data_off)
                else:
                    if v0_ok:
                        sc0_u = _ld_shared_u16_offset_u32(row0 + sc_off, 0)
                        d0_0, d0_1, d0_2, d0_3 = ld_shared_v4_u32(row0 + data_off)
                    if v8_ok:
                        sc8_u = _ld_shared_u16_offset_u32(row8 + sc_off, 0)
                        d8_0, d8_1, d8_2, d8_3 = ld_shared_v4_u32(row8 + data_off)
                r0_0, r0_1, r0_2, r0_3 = _transpose_swa_v4_row(
                    d0_0, d0_1, d0_2, d0_3, gp_odd, gp_hi
                )
                r8_0, r8_1, r8_2, r8_3 = _transpose_swa_v4_row(
                    d8_0, d8_1, d8_2, d8_3, gp_odd, gp_hi
                )
                if cutlass.const_expr(predeq_pv):
                    sc08_u = (sc0_u & Uint32(0xFFFF)) | (sc8_u << Uint32(16))
                    peer_sc08_u = cute.arch.shuffle_sync_bfly(sc08_u, offset=4)
                    f0_lo, f0_hi = _unpack_2x_scales_predeq_h24(
                        sc08_u, peer_sc08_u, sc_sel_lo, swa=True
                    )
                    f8_lo, f8_hi = _unpack_2x_scales_predeq_h24(
                        sc08_u, peer_sc08_u, sc_sel_hi, swa=True
                    )
                    p0_0 = cute.arch.shuffle_sync_bfly(r0_0, offset=4)
                    p0_1 = cute.arch.shuffle_sync_bfly(r0_1, offset=4)
                    p0_2 = cute.arch.shuffle_sync_bfly(r0_2, offset=4)
                    p0_3 = cute.arch.shuffle_sync_bfly(r0_3, offset=4)
                    p8_0 = cute.arch.shuffle_sync_bfly(r8_0, offset=4)
                    p8_1 = cute.arch.shuffle_sync_bfly(r8_1, offset=4)
                    p8_2 = cute.arch.shuffle_sync_bfly(r8_2, offset=4)
                    p8_3 = cute.arch.shuffle_sync_bfly(r8_3, offset=4)
                    r0_0 = byte_perm(r0_0, p0_0, swa_perm_sel)
                    r0_1 = byte_perm(r0_1, p0_1, swa_perm_sel)
                    r0_2 = byte_perm(r0_2, p0_2, swa_perm_sel)
                    r0_3 = byte_perm(r0_3, p0_3, swa_perm_sel)
                    r8_0 = byte_perm(r8_0, p8_0, swa_perm_sel)
                    r8_1 = byte_perm(r8_1, p8_1, swa_perm_sel)
                    r8_2 = byte_perm(r8_2, p8_2, swa_perm_sel)
                    r8_3 = byte_perm(r8_3, p8_3, swa_perm_sel)
                else:
                    f0_lo, f0_hi = _unpack_swa_scales_2x_sm120(sc0_u)
                    f8_lo, f8_hi = _unpack_swa_scales_2x_sm120(sc8_u)
                r0_words = (r0_0, r0_1, r0_2, r0_3)
                r8_words = (r8_0, r8_1, r8_2, r8_3)
                for vc in cutlass.range_constexpr(N_V_CHUNKS):
                    if cutlass.const_expr(predeq_pv):
                        b0, b1 = _pv_pair_prescaled_swa_half_h24(
                            r0_words[vc // 2],
                            r8_words[vc // 2],
                            f0_lo if cutlass.const_expr(vc < 4) else f0_hi,
                            f8_lo if cutlass.const_expr(vc < 4) else f8_hi,
                            hi=((vc & 1) != 0),
                        )
                    else:
                        q0 = (
                            r0_words[vc // 2]
                            if cutlass.const_expr((vc & 1) == 0)
                            else (r0_words[vc // 2] >> Uint32(16))
                        )
                        q8 = (
                            r8_words[vc // 2]
                            if cutlass.const_expr((vc & 1) == 0)
                            else (r8_words[vc // 2] >> Uint32(16))
                        )
                        pair0, pair8 = _pv_pair_prescaled_sm120(
                            q0,
                            q8,
                            f0_lo if cutlass.const_expr(vc < 4) else f0_hi,
                            f8_lo if cutlass.const_expr(vc < 4) else f8_hi,
                            swa=True,
                        )
                        if not all_valid:
                            if not v0_ok:
                                pair0 = Uint32(0)
                            if not v8_ok:
                                pair8 = Uint32(0)
                        peer0 = cute.arch.shuffle_sync_bfly(pair0, offset=4)
                        peer8 = cute.arch.shuffle_sync_bfly(pair8, offset=4)
                        b0 = byte_perm(pair0, peer0, pair_selector)
                        b1 = byte_perm(pair8, peer8, pair_selector)
                    (
                        accn[vc * 4 + 0],
                        accn[vc * 4 + 1],
                        accn[vc * 4 + 2],
                        accn[vc * 4 + 3],
                    ) = mma_m16n8k16_f32_bf16(
                        accn[vc * 4 + 0],
                        accn[vc * 4 + 1],
                        accn[vc * 4 + 2],
                        accn[vc * 4 + 3],
                        a0,
                        a1,
                        a2,
                        a3,
                        b0,
                        b1,
                    )
                    accn2[vc * 2 + 0], accn2[vc * 2 + 1], _, _ = mma_m16n8k16_f32_bf16(
                        accn2[vc * 2 + 0],
                        accn2[vc * 2 + 1],
                        Float32(0.0),
                        Float32(0.0),
                        c0,
                        c1,
                        c2,
                        c3,
                        b0,
                        b1,
                    )
            else:
                sc0_u, sc8_u = Uint32(0), Uint32(0)
                d0_0, d0_1 = Uint32(0), Uint32(0)
                d8_0, d8_1 = Uint32(0), Uint32(0)
                if all_valid:
                    sc0_u = ld_shared_u32(row0 + sc_off)
                    sc8_u = ld_shared_u32(row8 + sc_off)
                    d0_0, d0_1 = ld_shared_v2_u32(row0 + data_off)
                    d8_0, d8_1 = ld_shared_v2_u32(row8 + data_off)
                else:
                    if v0_ok:
                        sc0_u = ld_shared_u32(row0 + sc_off)
                        d0_0, d0_1 = ld_shared_v2_u32(row0 + data_off)
                    if v8_ok:
                        sc8_u = ld_shared_u32(row8 + sc_off)
                        d8_0, d8_1 = ld_shared_v2_u32(row8 + data_off)
                r0_lo, r0_hi = _transpose_nvfp4_v2_row(
                    d0_0, d0_1, nvfp4_perm_sel, gp_hi
                )
                r8_lo, r8_hi = _transpose_nvfp4_v2_row(
                    d8_0, d8_1, nvfp4_perm_sel, gp_hi
                )
                if cutlass.const_expr(predeq_pv):
                    peer_sc0_u = cute.arch.shuffle_sync_bfly(sc0_u, offset=4)
                    peer_sc8_u = cute.arch.shuffle_sync_bfly(sc8_u, offset=4)
                    f0_0, f0_1 = _unpack_2x_scales_predeq_h24(
                        sc0_u, peer_sc0_u, sc_sel_lo, swa=False
                    )
                    f0_2, f0_3 = _unpack_2x_scales_predeq_h24(
                        sc0_u, peer_sc0_u, sc_sel_hi, swa=False
                    )
                    f8_0, f8_1 = _unpack_2x_scales_predeq_h24(
                        sc8_u, peer_sc8_u, sc_sel_lo, swa=False
                    )
                    f8_2, f8_3 = _unpack_2x_scales_predeq_h24(
                        sc8_u, peer_sc8_u, sc_sel_hi, swa=False
                    )
                    p0_lo = cute.arch.shuffle_sync_bfly(r0_lo, offset=4)
                    p0_hi = cute.arch.shuffle_sync_bfly(r0_hi, offset=4)
                    p8_lo = cute.arch.shuffle_sync_bfly(r8_lo, offset=4)
                    p8_hi = cute.arch.shuffle_sync_bfly(r8_hi, offset=4)
                    r0_lo = _interleave_nvfp4_predeq_h24(r0_lo, p0_lo, entry_parity)
                    r0_hi = _interleave_nvfp4_predeq_h24(r0_hi, p0_hi, entry_parity)
                    r8_lo = _interleave_nvfp4_predeq_h24(r8_lo, p8_lo, entry_parity)
                    r8_hi = _interleave_nvfp4_predeq_h24(r8_hi, p8_hi, entry_parity)
                else:
                    f0_0, f0_1, f0_2, f0_3 = _unpack_dsv41_scales_4x_sm120(
                        sc0_u, swa=False
                    )
                    f8_0, f8_1, f8_2, f8_3 = _unpack_dsv41_scales_4x_sm120(
                        sc8_u, swa=False
                    )
                f0_list = (f0_0, f0_1, f0_2, f0_3)
                f8_list = (f8_0, f8_1, f8_2, f8_3)
                for vc in cutlass.range_constexpr(N_V_CHUNKS):
                    w0_vc = r0_lo if cutlass.const_expr(vc < 4) else r0_hi
                    w8_vc = r8_lo if cutlass.const_expr(vc < 4) else r8_hi
                    sh = cutlass.const_expr((vc & 3) * 8)
                    q0 = w0_vc if cutlass.const_expr(sh == 0) else (w0_vc >> Uint32(sh))
                    q8 = w8_vc if cutlass.const_expr(sh == 0) else (w8_vc >> Uint32(sh))
                    pair0, pair8 = _pv_pair_prescaled_sm120(
                        q0,
                        q8,
                        f0_list[vc // 2],
                        f8_list[vc // 2],
                        swa=False,
                    )
                    if cutlass.const_expr(predeq_pv):
                        b0, b1 = pair0, pair8
                    else:
                        if not all_valid:
                            if not v0_ok:
                                pair0 = Uint32(0)
                            if not v8_ok:
                                pair8 = Uint32(0)
                        peer0 = cute.arch.shuffle_sync_bfly(pair0, offset=4)
                        peer8 = cute.arch.shuffle_sync_bfly(pair8, offset=4)
                        b0 = byte_perm(pair0, peer0, pair_selector)
                        b1 = byte_perm(pair8, peer8, pair_selector)
                    (
                        accn[vc * 4 + 0],
                        accn[vc * 4 + 1],
                        accn[vc * 4 + 2],
                        accn[vc * 4 + 3],
                    ) = mma_m16n8k16_f32_bf16(
                        accn[vc * 4 + 0],
                        accn[vc * 4 + 1],
                        accn[vc * 4 + 2],
                        accn[vc * 4 + 3],
                        a0,
                        a1,
                        a2,
                        a3,
                        b0,
                        b1,
                    )
                    accn2[vc * 2 + 0], accn2[vc * 2 + 1], _, _ = mma_m16n8k16_f32_bf16(
                        accn2[vc * 2 + 0],
                        accn2[vc * 2 + 1],
                        Float32(0.0),
                        Float32(0.0),
                        c0,
                        c1,
                        c2,
                        c3,
                        b0,
                        b1,
                    )


@cute.jit
def _pv_pair_prefill_v2(
    accn: cute.Tensor,
    accn2: cute.Tensor,
    sm_p_addr: Int32,
    sm_p2_addr: Int32,
    kv_addr: Int32,
    tag_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    latent_scale: Float32,
    *,
    known_swa: cutlass.Constexpr,
    contig_pv: cutlass.Constexpr = True,
    predeq_pv: cutlass.Constexpr = False,
):
    """Prefill-only V2 P.V for 16 + 8 heads (contiguous-warp LDS.128 when contig_pv=True, else strided V2)."""
    if cutlass.const_expr(contig_pv):
        _pv_pair_prefill_v2_contig(
            accn,
            accn2,
            sm_p_addr,
            sm_p2_addr,
            kv_addr,
            tag_addr,
            warp_id,
            lane,
            latent_scale,
            known_swa=known_swa,
            predeq_pv=predeq_pv,
        )
        return
    kv_row_stride = cutlass.const_expr(
        KV_SMEM_STRIDE if known_swa else KV_SMEM_STRIDE_NVFP4
    )
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    entry_parity = gid & Int32(1)
    pair_selector = Int32(0x5410 if entry_parity == Int32(0) else 0x3276)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_row2 = lane & Int32(7)
    a_col = (lane >> Int32(4)) * Int32(8)
    col_warp_lane = warp_id * Int32(8) + (gid & ~Int32(1))
    want_tag = Int32(1 if known_swa else 0)
    swa_scale_lane = warp_id >> Int32(2)
    nvfp4_scale_lane = warp_id >> Int32(1)
    sel_even = Int32(0)
    sel_odd = Int32(0)
    sel_nvfp4 = Int32(0)
    if cutlass.const_expr(known_swa):
        sel_even = Int32(0x0040) + swa_scale_lane * Int32(0x11)
        sel_odd = Int32(0x0062) + swa_scale_lane * Int32(0x11)
        data_off = col_warp_lane
    else:
        sel_nvfp4 = Int32(0x0040) + nvfp4_scale_lane * Int32(0x11)
        data_off = col_warp_lane >> Int32(1)

    for ks in cutlass.range_constexpr(BI // 16):
        k_base = Int32(ks * 16)
        ent0 = k_base + tid * Int32(2) + entry_parity
        row0 = kv_addr + ent0 * Int32(kv_row_stride)
        row8 = row0 + Int32(8 * kv_row_stride)
        tag0 = ld_shared_u32(tag_addr + ent0 * Int32(4)).to(Int32)
        tag8 = ld_shared_u32(tag_addr + (ent0 + Int32(8)) * Int32(4)).to(Int32)
        v0_ok = tag0 == want_tag
        v8_ok = tag8 == want_tag
        none_valid = cute.arch.vote_all_sync((not v0_ok) & (not v8_ok))
        if not none_valid:
            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                sm_p_addr + (a_row * Int32(SM_P_STRIDE) + (k_base + a_col)) * Int32(2)
            )
            c0, c1, c2, c3 = ldmatrix_m8n8x4_b16(
                sm_p2_addr + (a_row2 * Int32(SM_P_STRIDE) + (k_base + a_col)) * Int32(2)
            )
            data_row0 = row0 + data_off
            data_row8 = row8 + data_off
            all_valid = cute.arch.vote_all_sync(v0_ok & v8_ok)
            if all_valid:
                if cutlass.const_expr(known_swa):
                    r0_s0, r0_s1, r0_s2, r0_s3 = ld_shared_v4_u32(row0 + Int32(512))
                    r8_s0, r8_s1, r8_s2, r8_s3 = ld_shared_v4_u32(row8 + Int32(512))
                    r0_sc = (r0_s0, r0_s1, r0_s2, r0_s3)
                    r8_sc = (r8_s0, r8_s1, r8_s2, r8_s3)
                    q0 = _ld_shared_u16_offset_u32(data_row0, 0)
                    q8 = _ld_shared_u16_offset_u32(data_row8, 0)
                    for vc in cutlass.range_constexpr(N_V_CHUNKS):
                        if cutlass.const_expr(vc + 1 < N_V_CHUNKS):
                            q0_n = _ld_shared_u16_offset_u32(data_row0, (vc + 1) * 64)
                            q8_n = _ld_shared_u16_offset_u32(data_row8, (vc + 1) * 64)
                        pair0, pair8 = _mxfp8_pv_pair_sel_sm120(
                            q0,
                            q8,
                            r0_sc[vc // 2],
                            r8_sc[vc // 2],
                            sel_even if cutlass.const_expr((vc & 1) == 0) else sel_odd,
                        )
                        peer0 = cute.arch.shuffle_sync_bfly(pair0, offset=4)
                        peer8 = cute.arch.shuffle_sync_bfly(pair8, offset=4)
                        b0 = byte_perm(pair0, peer0, pair_selector)
                        b1 = byte_perm(pair8, peer8, pair_selector)
                        (
                            accn[vc * 4 + 0],
                            accn[vc * 4 + 1],
                            accn[vc * 4 + 2],
                            accn[vc * 4 + 3],
                        ) = mma_m16n8k16_f32_bf16(
                            accn[vc * 4 + 0],
                            accn[vc * 4 + 1],
                            accn[vc * 4 + 2],
                            accn[vc * 4 + 3],
                            a0,
                            a1,
                            a2,
                            a3,
                            b0,
                            b1,
                        )
                        accn2[vc * 2 + 0], accn2[vc * 2 + 1], _, _ = (
                            mma_m16n8k16_f32_bf16(
                                accn2[vc * 2 + 0],
                                accn2[vc * 2 + 1],
                                Float32(0.0),
                                Float32(0.0),
                                c0,
                                c1,
                                c2,
                                c3,
                                b0,
                                b1,
                            )
                        )
                        if cutlass.const_expr(vc + 1 < N_V_CHUNKS):
                            q0, q8 = q0_n, q8_n
                else:
                    q0 = _ld_shared_u8_offset_u32(data_row0, 0)
                    q8 = _ld_shared_u8_offset_u32(data_row8, 0)
                    for half in cutlass.range_constexpr(2):
                        r0_s0, r0_s1, r0_s2, r0_s3 = ld_shared_v4_u32(
                            row0 + Int32(256 + half * 16)
                        )
                        r8_s0, r8_s1, r8_s2, r8_s3 = ld_shared_v4_u32(
                            row8 + Int32(256 + half * 16)
                        )
                        r0_sc = (r0_s0, r0_s1, r0_s2, r0_s3)
                        r8_sc = (r8_s0, r8_s1, r8_s2, r8_s3)
                        for sub in cutlass.range_constexpr(4):
                            vc = half * 4 + sub
                            if cutlass.const_expr(vc + 1 < N_V_CHUNKS):
                                q0_n = _ld_shared_u8_offset_u32(
                                    data_row0, (vc + 1) * 32
                                )
                                q8_n = _ld_shared_u8_offset_u32(
                                    data_row8, (vc + 1) * 32
                                )
                            pair0, pair8 = _nvfp4_pv_pair_sel_sm120(
                                q0,
                                q8,
                                r0_sc[sub],
                                r8_sc[sub],
                                sel_nvfp4,
                            )
                            peer0 = cute.arch.shuffle_sync_bfly(pair0, offset=4)
                            peer8 = cute.arch.shuffle_sync_bfly(pair8, offset=4)
                            b0 = byte_perm(pair0, peer0, pair_selector)
                            b1 = byte_perm(pair8, peer8, pair_selector)
                            (
                                accn[vc * 4 + 0],
                                accn[vc * 4 + 1],
                                accn[vc * 4 + 2],
                                accn[vc * 4 + 3],
                            ) = mma_m16n8k16_f32_bf16(
                                accn[vc * 4 + 0],
                                accn[vc * 4 + 1],
                                accn[vc * 4 + 2],
                                accn[vc * 4 + 3],
                                a0,
                                a1,
                                a2,
                                a3,
                                b0,
                                b1,
                            )
                            accn2[vc * 2 + 0], accn2[vc * 2 + 1], _, _ = (
                                mma_m16n8k16_f32_bf16(
                                    accn2[vc * 2 + 0],
                                    accn2[vc * 2 + 1],
                                    Float32(0.0),
                                    Float32(0.0),
                                    c0,
                                    c1,
                                    c2,
                                    c3,
                                    b0,
                                    b1,
                                )
                            )
                            if cutlass.const_expr(vc + 1 < N_V_CHUNKS):
                                q0, q8 = q0_n, q8_n
            else:
                for vc in cutlass.range_constexpr(N_V_CHUNKS):
                    pair0 = Uint32(0)
                    pair8 = Uint32(0)
                    if cutlass.const_expr(known_swa):
                        sc_off = Int32(512 + vc * 2) + swa_scale_lane
                        if v0_ok:
                            pair0 = mxfp8_pair_to_bf16x2_sm120(
                                _ld_shared_u16_offset_u32(data_row0, vc * 64),
                                dm._ld_u8_zext(row0, sc_off),
                            )
                        if v8_ok:
                            pair8 = mxfp8_pair_to_bf16x2_sm120(
                                _ld_shared_u16_offset_u32(data_row8, vc * 64),
                                dm._ld_u8_zext(row8, sc_off),
                            )
                    else:
                        sc_off = Int32(256 + vc * 4) + nvfp4_scale_lane
                        if v0_ok:
                            pair0 = nvfp4_pair_to_bf16x2_sm120(
                                _ld_shared_u8_offset_u32(data_row0, vc * 32),
                                dm._ld_u8_zext(row0, sc_off),
                            )
                        if v8_ok:
                            pair8 = nvfp4_pair_to_bf16x2_sm120(
                                _ld_shared_u8_offset_u32(data_row8, vc * 32),
                                dm._ld_u8_zext(row8, sc_off),
                            )
                    peer0 = cute.arch.shuffle_sync_bfly(pair0, offset=4)
                    peer8 = cute.arch.shuffle_sync_bfly(pair8, offset=4)
                    b0 = byte_perm(pair0, peer0, pair_selector)
                    b1 = byte_perm(pair8, peer8, pair_selector)
                    (
                        accn[vc * 4 + 0],
                        accn[vc * 4 + 1],
                        accn[vc * 4 + 2],
                        accn[vc * 4 + 3],
                    ) = mma_m16n8k16_f32_bf16(
                        accn[vc * 4 + 0],
                        accn[vc * 4 + 1],
                        accn[vc * 4 + 2],
                        accn[vc * 4 + 3],
                        a0,
                        a1,
                        a2,
                        a3,
                        b0,
                        b1,
                    )
                    accn2[vc * 2 + 0], accn2[vc * 2 + 1], _, _ = mma_m16n8k16_f32_bf16(
                        accn2[vc * 2 + 0],
                        accn2[vc * 2 + 1],
                        Float32(0.0),
                        Float32(0.0),
                        c0,
                        c1,
                        c2,
                        c3,
                        b0,
                        b1,
                    )


@cute.jit
def _pv_pair_h24(
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    sm_p_addr: Int32,
    sm_p2_addr: Int32,
    kv_addr: Int32,
    tag_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    latent_scale: Float32,
    *,
    known_swa: cutlass.Constexpr,
):
    """BF16 P.V for 16 + 8 heads sharing the inverted outer-ks, inner-vc H24 PV implementation."""
    _pv_pair_inplace(
        acc0_frag,
        acc1_frag,
        sm_p_addr,
        sm_p2_addr,
        kv_addr,
        tag_addr,
        warp_id,
        lane,
        latent_scale,
        known_swa=known_swa,
    )


@cute.jit
def _run_prefill_tile_h24(
    is_first: cutlass.Boolean,
    buf: Int32,
    cons_phase: Int32,
    kv_b: Int32,
    tag_b: Int32,
    mbar_base,
    q_addr: Int32,
    reduce_addr: Int32,
    sm_p_addr: Int32,
    sm_p2_addr: Int32,
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    gmax0_frag: cute.Tensor,
    gmax1_frag: cute.Tensor,
    gsum0_frag: cute.Tensor,
    gsum1_frag: cute.Tensor,
    sm_scale_log2: Float32,
    latent_scale: Float32,
    warp_first_cand: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    known_swa: cutlass.Constexpr,
):
    """Execute one compile-time source-specialized (SWA MXFP8 or Indexed NVFP4) prefill tile (V1 path).

    Uses a 1-barrier ring arrival (each of the 8 math warps arrives directly on ``mbar_base + 3 + buf``
    after PV, eliminating the trailing math-wide CTA barrier per tile; ``s4_online_softmax_h24``'s
    barrier on the next tile protects ``sm_p``/``sm_p2`` before ``s5_pair`` overwrites them).
    """
    cute.arch.mbarrier_wait(mbar_base + buf, phase=cons_phase)

    qk0 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
    qk1 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
    qk0, qk1, all_valid, tag = s1_pair(
        qk0,
        qk1,
        q_addr,
        kv_b,
        tag_b,
        warp_first_cand,
        lane,
        known_swa=known_swa,
    )
    qk0, qk1 = s3_mask_and_scale_tag_pair(qk0, qk1, tag, all_valid, sm_scale_log2, lane)
    p0, p1 = s4_online_softmax_h24(
        qk0,
        qk1,
        acc0_frag,
        acc1_frag,
        gmax0_frag,
        gmax1_frag,
        gsum0_frag,
        gsum1_frag,
        reduce_addr,
        is_first,
        warp_id,
        lane,
    )
    s5_pair(p0, p1, sm_p_addr, sm_p2_addr, warp_id, lane)
    cute.arch.barrier(barrier_id=3, number_of_threads=MATH_THREADS)
    _pv_pair_h24(
        acc0_frag,
        acc1_frag,
        sm_p_addr,
        sm_p2_addr,
        kv_b,
        tag_b,
        warp_id,
        lane,
        latent_scale,
        known_swa=known_swa,
    )

    empty_bar = mbar_base + Int32(3) + buf
    cute.arch.fence_view_async_shared()
    cute.arch.sync_warp()
    if lane == Int32(0):
        cute.arch.mbarrier_arrive(empty_bar)


@cute.jit
def _s7_epilogue_h24_contig(
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    gmax0: Float32,
    gmax1: Float32,
    gmax2: Float32,
    gsum0: Float32,
    gsum1: Float32,
    gsum2: Float32,
    out_o: cute.Tensor,
    out_lse: cute.Tensor,
    warp_id: Int32,
    lane: Int32,
    tid_flat: Int32,
    staging_base_addr: Int32,
    *,
    out_stride_head: cutlass.Constexpr,
    epilogue_mode: cutlass.Constexpr = EPILOGUE_FINAL_BF16,
    has_attn_sink: cutlass.Constexpr = False,
    attn_sink=None,
    fast_rcp: cutlass.Constexpr = True,
    coalesced_output: cutlass.Constexpr = True,
    streaming_output: cutlass.Constexpr = True,
    contig_pv: cutlass.Constexpr = True,
):
    """Bank-conflict-free 24-head S7 BF16 epilogue supporting contiguous-warp-dims PV (STAGE_STRIDE=520)."""
    gid = lane >> Int32(2)
    tid = lane & Int32(3)

    inv_g0 = Float32(0.0)
    inv_g1 = Float32(0.0)
    inv_g2 = Float32(0.0)
    sink0 = Float32(0.0)
    sink1 = Float32(0.0)
    sink2 = Float32(0.0)
    if cutlass.const_expr(epilogue_mode == EPILOGUE_FINAL_BF16 and has_attn_sink):
        sink0 = Float32(attn_sink[gid]) * Float32(LOG2_E)
        sink1 = Float32(attn_sink[gid + Int32(8)]) * Float32(LOG2_E)
        sink2 = Float32(attn_sink[gid + Int32(16)]) * Float32(LOG2_E)
        denom0 = gsum0 + _exp2_approx_ftz_f32(sink0 - gmax0)
        denom1 = gsum1 + _exp2_approx_ftz_f32(sink1 - gmax1)
        denom2 = gsum2 + _exp2_approx_ftz_f32(sink2 - gmax2)
        if denom0 != Float32(0.0):
            inv_g0 = (
                rcp_approx_ftz(denom0)
                if cutlass.const_expr(fast_rcp)
                else Float32(1.0) / denom0
            )
        if denom1 != Float32(0.0):
            inv_g1 = (
                rcp_approx_ftz(denom1)
                if cutlass.const_expr(fast_rcp)
                else Float32(1.0) / denom1
            )
        if denom2 != Float32(0.0):
            inv_g2 = (
                rcp_approx_ftz(denom2)
                if cutlass.const_expr(fast_rcp)
                else Float32(1.0) / denom2
            )
    else:
        if gsum0 != Float32(0.0):
            inv_g0 = (
                rcp_approx_ftz(gsum0)
                if cutlass.const_expr(fast_rcp)
                else Float32(1.0) / gsum0
            )
        if gsum1 != Float32(0.0):
            inv_g1 = (
                rcp_approx_ftz(gsum1)
                if cutlass.const_expr(fast_rcp)
                else Float32(1.0) / gsum1
            )
        if gsum2 != Float32(0.0):
            inv_g2 = (
                rcp_approx_ftz(gsum2)
                if cutlass.const_expr(fast_rcp)
                else Float32(1.0) / gsum2
            )

    for vc in cutlass.range_constexpr(N_V_CHUNKS):
        if cutlass.const_expr(contig_pv):
            d0 = warp_id * Int32(64) + Int32(vc * 8) + tid * Int32(2)
        else:
            d0 = Int32(vc * 64) + warp_id * Int32(8) + tid * Int32(2)
        if cutlass.const_expr(coalesced_output):
            st_shared_bf16x2_from_f32(
                staging_base_addr + (gid * Int32(_STAGE_STRIDE) + d0) * Int32(2),
                acc0_frag[vc * 4 + 0] * inv_g0,
                acc0_frag[vc * 4 + 1] * inv_g0,
            )
            st_shared_bf16x2_from_f32(
                staging_base_addr
                + ((gid + Int32(8)) * Int32(_STAGE_STRIDE) + d0) * Int32(2),
                acc0_frag[vc * 4 + 2] * inv_g1,
                acc0_frag[vc * 4 + 3] * inv_g1,
            )
            st_shared_bf16x2_from_f32(
                staging_base_addr
                + ((gid + Int32(16)) * Int32(_STAGE_STRIDE) + d0) * Int32(2),
                acc1_frag[vc * 2 + 0] * inv_g2,
                acc1_frag[vc * 2 + 1] * inv_g2,
            )
        else:
            store_bf16x2(
                get_ptr_as_int64(out_o, cute.crd2idx((gid, d0), out_o.layout)),
                acc0_frag[vc * 4 + 0] * inv_g0,
                acc0_frag[vc * 4 + 1] * inv_g0,
            )
            store_bf16x2(
                get_ptr_as_int64(
                    out_o, cute.crd2idx((gid + Int32(8), d0), out_o.layout)
                ),
                acc0_frag[vc * 4 + 2] * inv_g1,
                acc0_frag[vc * 4 + 3] * inv_g1,
            )
            store_bf16x2(
                get_ptr_as_int64(
                    out_o, cute.crd2idx((gid + Int32(16), d0), out_o.layout)
                ),
                acc1_frag[vc * 2 + 0] * inv_g2,
                acc1_frag[vc * 2 + 1] * inv_g2,
            )

    if cutlass.const_expr(coalesced_output):
        cute.arch.barrier(barrier_id=3, number_of_threads=MATH_THREADS)
        pack = tid_flat & Int32(63)
        h0 = tid_flat >> Int32(6)
        d8 = pack * Int32(8)
        for step in cutlass.range_constexpr((HEADS * (D_NOPE // 8)) // MATH_THREADS):
            h = h0 + Int32(step * 4)
            v0, v1, v2, v3 = ld_shared_v4_u32(
                staging_base_addr + (h * Int32(_STAGE_STRIDE) + d8) * Int32(2)
            )
            out_ptr = get_ptr_as_int64(
                out_o, h.to(Int64) * Int64(out_stride_head) + d8.to(Int64)
            )
            if cutlass.const_expr(streaming_output):
                st_global_cs_v4_u32(out_ptr, v0, v1, v2, v3)
            else:
                st_global_v4_u32(out_ptr, v0, v1, v2, v3)

    if warp_id == Int32(0) and tid == Int32(0):
        lse0 = Float32(_NEG_INF)
        lse1 = Float32(_NEG_INF)
        lse2 = Float32(_NEG_INF)
        if gsum0 != Float32(0.0):
            lse0 = _log2_approx_ftz_f32(gsum0) + gmax0
        if gsum1 != Float32(0.0):
            lse1 = _log2_approx_ftz_f32(gsum1) + gmax1
        if gsum2 != Float32(0.0):
            lse2 = _log2_approx_ftz_f32(gsum2) + gmax2
        if cutlass.const_expr(epilogue_mode == EPILOGUE_FINAL_BF16 and has_attn_sink):
            m0 = fmax_f32(lse0, sink0)
            lse0 = m0 + _log2_approx_ftz_f32(
                _exp2_approx_ftz_f32(lse0 - m0) + _exp2_approx_ftz_f32(sink0 - m0)
            )
            m1 = fmax_f32(lse1, sink1)
            lse1 = m1 + _log2_approx_ftz_f32(
                _exp2_approx_ftz_f32(lse1 - m1) + _exp2_approx_ftz_f32(sink1 - m1)
            )
            m2 = fmax_f32(lse2, sink2)
            lse2 = m2 + _log2_approx_ftz_f32(
                _exp2_approx_ftz_f32(lse2 - m2) + _exp2_approx_ftz_f32(sink2 - m2)
            )
        out_lse[gid] = lse0
        out_lse[gid + Int32(8)] = lse1
        out_lse[gid + Int32(16)] = lse2


@cute.jit
def _fast_b16_mxfp8_scale(max_abs: Float32):
    """Exact FAST_B16_SCALE UE8M0 scale matching b12x _quantize_attention_inv_rope_to_tdg_kernel."""
    max_bits = f32_to_raw_bits(max_abs)
    biased_exp = Int32((max_bits >> Uint32(23)) & Uint32(0xFF))
    mantissa = max_bits & Uint32(0x7FFFFF)
    scale_exp = biased_exp - Int32(135)
    if mantissa > Uint32(0x600000):
        scale_exp = scale_exp + Int32(1)
    if scale_exp < Int32(-127):
        scale_exp = Int32(-127)
    if scale_exp > Int32(127):
        scale_exp = Int32(127)
    if not (max_abs > Float32(0.0)):
        scale_exp = Int32(0)
    inv_scale_bits = Uint32(0x00400000)
    if scale_exp != Int32(127):
        inv_scale_bits = (Int32(127) - scale_exp).to(Uint32) << Uint32(23)
    inv_scale = u32_as_f32(inv_scale_bits)
    scale_u8 = (scale_exp + Int32(127)).to(Uint32) & Uint32(0xFF)
    return inv_scale, scale_u8


@cute.jit
def _s7_empty_row_mxfp8_h24(
    out_mxfp8_values: cute.Tensor,
    out_mxfp8_scale_mma: cute.Tensor,
    out_lse: cute.Tensor,
    attn_sink: cute.Tensor,
    token_idx: Int32,
    m_tiles: Int32,
    values_stride_t: Int64,
    values_stride_g: Int64,
    warp_id: Int32,
    lane: Int32,
    tid: Int32,
    *,
    has_attn_sink: cutlass.Constexpr,
    heads_per_group: cutlass.Constexpr,
):
    """Direct zero-store fast exit for empty rows when writing fused inv-RoPE MXFP8 TDG output."""
    if tid < Int32(MATH_THREADS):
        heads_per_warp = HEADS // 8  # 3
        k_tiles = Int32(heads_per_group * 4)
        tile_m = token_idx >> Int32(7)
        row4 = (token_idx >> Int32(5)) & Int32(3)
        row32 = token_idx & Int32(31)
        values_base_ptr = get_ptr_as_int64(out_mxfp8_values, Int64(0))
        scale_mma_base_ptr = get_ptr_as_int64(out_mxfp8_scale_mma, Int64(0))
        for hi in cutlass.range_constexpr(heads_per_warp):
            h_global = warp_id * Int32(heads_per_warp) + Int32(hi)
            group = h_global // Int32(heads_per_group)
            head_in_group = h_global - group * Int32(heads_per_group)
            val_head_ptr = (
                values_base_ptr
                + group.to(Int64) * values_stride_g
                + token_idx.to(Int64) * values_stride_t
                + head_in_group.to(Int64) * Int64(512)
            )
            for tk_in_head in cutlass.range_constexpr(4):
                _st_global_cs_u32(
                    val_head_ptr + Int64(tk_in_head * 128) + lane.to(Int64) * Int64(4),
                    Uint32(0),
                )
        n_scale_stores = heads_per_warp * 4  # 12
        if lane < Int32(n_scale_stores):
            hi_s = lane >> Int32(2)
            tk_s = lane & Int32(3)
            h_global_s = warp_id * Int32(heads_per_warp) + hi_s
            group_s = h_global_s // Int32(heads_per_group)
            head_in_group_s = h_global_s - group_s * Int32(heads_per_group)
            tile_k_s = head_in_group_s * Int32(4) + tk_s
            scale_off = (
                (
                    (
                        (group_s.to(Int64) * m_tiles.to(Int64) + tile_m.to(Int64))
                        * k_tiles.to(Int64)
                        + tile_k_s.to(Int64)
                    )
                    * Int64(32)
                    + row32.to(Int64)
                )
                * Int64(4)
                + row4.to(Int64)
            ) * Int64(4)
            _st_global_cs_u32(scale_mma_base_ptr + scale_off, Uint32(0x7F7F7F7F))
    if tid < Int32(HEADS):
        if cutlass.const_expr(has_attn_sink):
            out_lse[token_idx, tid] = Float32(attn_sink[tid]) * Float32(LOG2_E)
        else:
            out_lse[token_idx, tid] = Float32(-Float32.inf)


@cute.jit
def _s7_epilogue_mxfp8_inv_rope_h24(
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    gmax0: Float32,
    gmax1: Float32,
    gmax2: Float32,
    gsum0: Float32,
    gsum1: Float32,
    gsum2: Float32,
    out_mxfp8_values: cute.Tensor,
    out_mxfp8_scale_mma: cute.Tensor,
    inv_rope_angles_row: cute.Tensor,
    out_lse: cute.Tensor,
    attn_sink: cute.Tensor,
    token_idx: Int32,
    m_tiles: Int32,
    values_stride_t: Int64,
    values_stride_g: Int64,
    warp_id: Int32,
    lane: Int32,
    staging_base_addr: Int32,
    *,
    has_attn_sink: cutlass.Constexpr,
    heads_per_group: cutlass.Constexpr,
    contig_pv: cutlass.Constexpr = True,
    coherent_loads: cutlass.Constexpr = False,
):
    """Wave 30.8 PF30.8-3D fused inv-RoPE (dims [448, 512)) + block-32 MXFP8 TDG epilogue for 24 heads."""
    gid = lane >> Int32(2)
    tid = lane & Int32(3)

    inv_g0 = Float32(0.0)
    inv_g1 = Float32(0.0)
    inv_g2 = Float32(0.0)
    sink0 = Float32(0.0)
    sink1 = Float32(0.0)
    sink2 = Float32(0.0)
    if cutlass.const_expr(has_attn_sink):
        sink0 = Float32(attn_sink[gid]) * Float32(LOG2_E)
        sink1 = Float32(attn_sink[gid + Int32(8)]) * Float32(LOG2_E)
        sink2 = Float32(attn_sink[gid + Int32(16)]) * Float32(LOG2_E)
        denom0 = gsum0 + _exp2_approx_ftz_f32(sink0 - gmax0)
        denom1 = gsum1 + _exp2_approx_ftz_f32(sink1 - gmax1)
        denom2 = gsum2 + _exp2_approx_ftz_f32(sink2 - gmax2)
        if denom0 != Float32(0.0):
            inv_g0 = rcp_approx_ftz(denom0)
        if denom1 != Float32(0.0):
            inv_g1 = rcp_approx_ftz(denom1)
        if denom2 != Float32(0.0):
            inv_g2 = rcp_approx_ftz(denom2)
    else:
        if gsum0 != Float32(0.0):
            inv_g0 = rcp_approx_ftz(gsum0)
        if gsum1 != Float32(0.0):
            inv_g1 = rcp_approx_ftz(gsum1)
        if gsum2 != Float32(0.0):
            inv_g2 = rcp_approx_ftz(gsum2)

    for vc in cutlass.range_constexpr(N_V_CHUNKS):
        if cutlass.const_expr(contig_pv):
            d0 = warp_id * Int32(64) + Int32(vc * 8) + tid * Int32(2)
        else:
            d0 = Int32(vc * 64) + warp_id * Int32(8) + tid * Int32(2)
        st_shared_bf16x2_from_f32(
            staging_base_addr + (gid * Int32(_STAGE_STRIDE) + d0) * Int32(2),
            acc0_frag[vc * 4 + 0] * inv_g0,
            acc0_frag[vc * 4 + 1] * inv_g0,
        )
        st_shared_bf16x2_from_f32(
            staging_base_addr
            + ((gid + Int32(8)) * Int32(_STAGE_STRIDE) + d0) * Int32(2),
            acc0_frag[vc * 4 + 2] * inv_g1,
            acc0_frag[vc * 4 + 3] * inv_g1,
        )
        st_shared_bf16x2_from_f32(
            staging_base_addr
            + ((gid + Int32(16)) * Int32(_STAGE_STRIDE) + d0) * Int32(2),
            acc1_frag[vc * 2 + 0] * inv_g2,
            acc1_frag[vc * 2 + 1] * inv_g2,
        )
    cute.arch.barrier(barrier_id=3, number_of_threads=MATH_THREADS)

    cos0 = Float32(1.0)
    cos1 = Float32(1.0)
    sin0 = Float32(0.0)
    sin1 = Float32(0.0)
    is_rope_lane = lane >= Int32(16)
    if is_rope_lane:
        pair0 = (lane - Int32(16)) * Int32(2)
        if cutlass.const_expr(coherent_loads):
            cos0 = u32_as_f32(
                ld_global_u32(get_ptr_as_int64(inv_rope_angles_row, pair0))
            )
            cos1 = u32_as_f32(
                ld_global_u32(get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(1)))
            )
            sin0 = u32_as_f32(
                ld_global_u32(get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(32)))
            )
            sin1 = u32_as_f32(
                ld_global_u32(get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(33)))
            )
        else:
            cos0 = u32_as_f32(
                ld_global_nc_u32(get_ptr_as_int64(inv_rope_angles_row, pair0))
            )
            cos1 = u32_as_f32(
                ld_global_nc_u32(
                    get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(1))
                )
            )
            sin0 = u32_as_f32(
                ld_global_nc_u32(
                    get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(32))
                )
            )
            sin1 = u32_as_f32(
                ld_global_nc_u32(
                    get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(33))
                )
            )

    heads_per_warp = HEADS // 8  # 3
    k_tiles = Int32(heads_per_group * 4)
    tile_m = token_idx >> Int32(7)
    row4 = (token_idx >> Int32(5)) & Int32(3)
    row32 = token_idx & Int32(31)
    values_base_ptr = get_ptr_as_int64(out_mxfp8_values, Int64(0))
    scale_mma_base_ptr = get_ptr_as_int64(out_mxfp8_scale_mma, Int64(0))

    warp_sc = Uint32(0)
    for hi in cutlass.range_constexpr(heads_per_warp):
        h_global = warp_id * Int32(heads_per_warp) + Int32(hi)
        group = h_global // Int32(heads_per_group)
        head_in_group = h_global - group * Int32(heads_per_group)
        val_head_ptr = (
            values_base_ptr
            + group.to(Int64) * values_stride_g
            + token_idx.to(Int64) * values_stride_t
            + head_in_group.to(Int64) * Int64(512)
        )
        smem_head_addr = staging_base_addr + h_global * Int32(_STAGE_STRIDE * 2)
        for tk_in_head in cutlass.range_constexpr(4):
            v0, v1 = ld_shared_v2_u32(
                smem_head_addr + Int32(tk_in_head * 128 * 2) + lane * Int32(8)
            )
            e0 = u32_as_f32(v0 << Uint32(16))
            o0 = u32_as_f32(v0 & Uint32(0xFFFF0000))
            e1 = u32_as_f32(v1 << Uint32(16))
            o1 = u32_as_f32(v1 & Uint32(0xFFFF0000))
            if cutlass.const_expr(tk_in_head == 3):
                if is_rope_lane:
                    re0 = e0 * cos0 + o0 * sin0
                    ro0 = o0 * cos0 - e0 * sin0
                    re1 = e1 * cos1 + o1 * sin1
                    ro1 = o1 * cos1 - e1 * sin1
                    e0, o0, e1, o1 = re0, ro0, re1, ro1

            max_abs = fmax_f32(
                fmax_f32(fabs_f32(e0), fabs_f32(o0)),
                fmax_f32(fabs_f32(e1), fabs_f32(o1)),
            )
            max_abs = fmax_f32(max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=4))
            max_abs = fmax_f32(max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=2))
            max_abs = fmax_f32(max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=1))

            inv_scale, scale_u8 = _fast_b16_mxfp8_scale(max_abs)
            q_u32 = cvt_f32x4_to_e4m3x4(
                e0 * inv_scale, o0 * inv_scale, e1 * inv_scale, o1 * inv_scale
            )
            _st_global_cs_u32(
                val_head_ptr + Int64(tk_in_head * 128) + lane.to(Int64) * Int64(4),
                q_u32,
            )

            sc_b = scale_u8 << ((lane >> Int32(3)).to(Uint32) * Uint32(8))
            sc_b = sc_b | cute.arch.shuffle_sync_bfly(sc_b, offset=16)
            sc_packed = sc_b | cute.arch.shuffle_sync_bfly(sc_b, offset=8)
            if lane == Int32(hi * 4 + tk_in_head):
                warp_sc = sc_packed

    n_scale_stores = heads_per_warp * 4  # 12
    if lane < Int32(n_scale_stores):
        hi_s = lane >> Int32(2)
        tk_s = lane & Int32(3)
        h_global_s = warp_id * Int32(heads_per_warp) + hi_s
        group_s = h_global_s // Int32(heads_per_group)
        head_in_group_s = h_global_s - group_s * Int32(heads_per_group)
        tile_k_s = head_in_group_s * Int32(4) + tk_s
        scale_off = (
            (
                (
                    (group_s.to(Int64) * m_tiles.to(Int64) + tile_m.to(Int64))
                    * k_tiles.to(Int64)
                    + tile_k_s.to(Int64)
                )
                * Int64(32)
                + row32.to(Int64)
            )
            * Int64(4)
            + row4.to(Int64)
        ) * Int64(4)
        _st_global_cs_u32(scale_mma_base_ptr + scale_off, warp_sc)

    if warp_id == Int32(0) and tid == Int32(0):
        lse0 = Float32(_NEG_INF)
        lse1 = Float32(_NEG_INF)
        lse2 = Float32(_NEG_INF)
        if gsum0 != Float32(0.0):
            lse0 = _log2_approx_ftz_f32(gsum0) + gmax0
        if gsum1 != Float32(0.0):
            lse1 = _log2_approx_ftz_f32(gsum1) + gmax1
        if gsum2 != Float32(0.0):
            lse2 = _log2_approx_ftz_f32(gsum2) + gmax2
        if cutlass.const_expr(has_attn_sink):
            m0 = fmax_f32(lse0, sink0)
            lse0 = m0 + _log2_approx_ftz_f32(
                _exp2_approx_ftz_f32(lse0 - m0) + _exp2_approx_ftz_f32(sink0 - m0)
            )
            m1 = fmax_f32(lse1, sink1)
            lse1 = m1 + _log2_approx_ftz_f32(
                _exp2_approx_ftz_f32(lse1 - m1) + _exp2_approx_ftz_f32(sink1 - m1)
            )
            m2 = fmax_f32(lse2, sink2)
            lse2 = m2 + _log2_approx_ftz_f32(
                _exp2_approx_ftz_f32(lse2 - m2) + _exp2_approx_ftz_f32(sink2 - m2)
            )
        out_lse[gid] = lse0
        out_lse[gid + Int32(8)] = lse1
        out_lse[gid + Int32(16)] = lse2


@cute.jit
def _s7_epilogue_mxfp8_wo_h24(
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    gmax0: Float32,
    gmax1: Float32,
    gmax2: Float32,
    gsum0: Float32,
    gsum1: Float32,
    gsum2: Float32,
    out_lse: cute.Tensor,
    positions: cute.Tensor,
    cos_sin_cache: cute.Tensor,
    mxfp8_values: cute.Tensor,
    mxfp8_scale_rows: cute.Tensor,
    mxfp8_scale_phys: cute.Tensor,
    attn_sink: cute.Tensor,
    token_idx: Int32,
    mxfp8_tokens: Int32,
    mxfp8_m_tiles: Int32,
    warp_id: Int32,
    lane: Int32,
    tid_flat: Int32,
    staging_base_addr: Int32,
    *,
    has_attn_sink: cutlass.Constexpr,
    heads_per_group: cutlass.Constexpr,
    cos_sin_stride: cutlass.Constexpr,
    contig_pv: cutlass.Constexpr = True,
    write_scale_rows: cutlass.Constexpr = True,
):
    """Fused H24 MLA epilogue: normalize -> SMEM BF16 stage -> inv-RoPE + MXFP8 WO quant.

    Bit-exact with ``_s7_epilogue_h24_contig`` followed by
    ``wo_mxfp8.quantize_wo_a_input_inv_rope_mxfp8``.
    """
    gid = lane >> Int32(2)
    tid = lane & Int32(3)

    inv_g0 = Float32(0.0)
    inv_g1 = Float32(0.0)
    inv_g2 = Float32(0.0)
    sink0 = Float32(0.0)
    sink1 = Float32(0.0)
    sink2 = Float32(0.0)
    if cutlass.const_expr(has_attn_sink):
        sink0 = Float32(attn_sink[gid]) * Float32(LOG2_E)
        sink1 = Float32(attn_sink[gid + Int32(8)]) * Float32(LOG2_E)
        sink2 = Float32(attn_sink[gid + Int32(16)]) * Float32(LOG2_E)
        denom0 = gsum0 + _exp2_approx_ftz_f32(sink0 - gmax0)
        denom1 = gsum1 + _exp2_approx_ftz_f32(sink1 - gmax1)
        denom2 = gsum2 + _exp2_approx_ftz_f32(sink2 - gmax2)
        if denom0 != Float32(0.0):
            inv_g0 = rcp_approx_ftz(denom0)
        if denom1 != Float32(0.0):
            inv_g1 = rcp_approx_ftz(denom1)
        if denom2 != Float32(0.0):
            inv_g2 = rcp_approx_ftz(denom2)
    else:
        if gsum0 != Float32(0.0):
            inv_g0 = rcp_approx_ftz(gsum0)
        if gsum1 != Float32(0.0):
            inv_g1 = rcp_approx_ftz(gsum1)
        if gsum2 != Float32(0.0):
            inv_g2 = rcp_approx_ftz(gsum2)

    for vc in cutlass.range_constexpr(N_V_CHUNKS):
        if cutlass.const_expr(contig_pv):
            d0 = warp_id * Int32(64) + Int32(vc * 8) + tid * Int32(2)
        else:
            d0 = Int32(vc * 64) + warp_id * Int32(8) + tid * Int32(2)
        st_shared_bf16x2_from_f32(
            staging_base_addr + (gid * Int32(_STAGE_STRIDE) + d0) * Int32(2),
            acc0_frag[vc * 4 + 0] * inv_g0,
            acc0_frag[vc * 4 + 1] * inv_g0,
        )
        st_shared_bf16x2_from_f32(
            staging_base_addr
            + ((gid + Int32(8)) * Int32(_STAGE_STRIDE) + d0) * Int32(2),
            acc0_frag[vc * 4 + 2] * inv_g1,
            acc0_frag[vc * 4 + 3] * inv_g1,
        )
        st_shared_bf16x2_from_f32(
            staging_base_addr
            + ((gid + Int32(16)) * Int32(_STAGE_STRIDE) + d0) * Int32(2),
            acc1_frag[vc * 2 + 0] * inv_g2,
            acc1_frag[vc * 2 + 1] * inv_g2,
        )

    # 24 * 520 * 2 = 24,960 B <= 25,088 B; 25,088 + 256 = 25,344 B <= 67,584 B dead kv SMEM.
    cos_sin_smem_addr = staging_base_addr + Int32(25088)
    if tid_flat < Int32(64):
        pos = Int64(positions[token_idx])
        cs_val = Float32(cos_sin_cache[pos * Int64(cos_sin_stride) + Int64(tid_flat)])
        st_shared_f32_offset(cos_sin_smem_addr + tid_flat * Int32(4), 0, cs_val)

    cute.arch.barrier(barrier_id=3, number_of_threads=MATH_THREADS)

    tile_m = token_idx >> Int32(7)
    row4 = (token_idx >> Int32(5)) & Int32(3)
    row32 = token_idx & Int32(31)
    phys_row_off = Int64(row32 * Int32(16) + row4 * Int32(4))
    sub = lane >> Int32(3)
    sl = lane & Int32(7)
    group_width = heads_per_group * 512
    sf_cols = heads_per_group * 16
    k_tiles = heads_per_group * 4
    heads_per_warp = HEADS // 8  # 3

    for hi in cutlass.range_constexpr(heads_per_warp):
        h_local = warp_id * Int32(heads_per_warp) + Int32(hi)
        group = h_local // Int32(heads_per_group)
        head_in_group = h_local - group * Int32(heads_per_group)
        group_tok = group.to(Int64) * mxfp8_tokens.to(Int64) + token_idx.to(Int64)
        val_head_off = group_tok * Int64(group_width) + head_in_group.to(Int64) * Int64(
            512
        )
        sr_head_off = group_tok * Int64(sf_cols) + head_in_group.to(Int64) * Int64(16)
        sp_head_off = (
            (group.to(Int64) * mxfp8_m_tiles.to(Int64) + tile_m.to(Int64))
            * Int64(k_tiles * 512)
            + head_in_group.to(Int64) * Int64(4 * 512)
            + phys_row_off
        )
        smem_head_addr = staging_base_addr + h_local * Int32(_STAGE_STRIDE * 2)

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
                    c0 = ld_shared_f32_offset(cos_sin_smem_addr + p0 * Int32(4), 0)
                    s0 = ld_shared_f32_offset(cos_sin_smem_addr + p0 * Int32(4), 128)
                    c1 = ld_shared_f32_offset(cos_sin_smem_addr + p1 * Int32(4), 0)
                    s1 = ld_shared_f32_offset(cos_sin_smem_addr + p1 * Int32(4), 128)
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
                    sf0 | (sf1 << Uint32(8)) | (sf2 << Uint32(16)) | (sf3 << Uint32(24))
                )
                if cutlass.const_expr(write_scale_rows):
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

    if warp_id == Int32(0) and tid == Int32(0):
        lse0 = Float32(_NEG_INF)
        lse1 = Float32(_NEG_INF)
        lse2 = Float32(_NEG_INF)
        if gsum0 != Float32(0.0):
            lse0 = _log2_approx_ftz_f32(gsum0) + gmax0
        if gsum1 != Float32(0.0):
            lse1 = _log2_approx_ftz_f32(gsum1) + gmax1
        if gsum2 != Float32(0.0):
            lse2 = _log2_approx_ftz_f32(gsum2) + gmax2
        if cutlass.const_expr(has_attn_sink):
            m0 = fmax_f32(lse0, sink0)
            lse0 = m0 + _log2_approx_ftz_f32(
                _exp2_approx_ftz_f32(lse0 - m0) + _exp2_approx_ftz_f32(sink0 - m0)
            )
            m1 = fmax_f32(lse1, sink1)
            lse1 = m1 + _log2_approx_ftz_f32(
                _exp2_approx_ftz_f32(lse1 - m1) + _exp2_approx_ftz_f32(sink1 - m1)
            )
            m2 = fmax_f32(lse2, sink2)
            lse2 = m2 + _log2_approx_ftz_f32(
                _exp2_approx_ftz_f32(lse2 - m2) + _exp2_approx_ftz_f32(sink2 - m2)
            )
        out_lse[gid] = lse0
        out_lse[gid + Int32(8)] = lse1
        out_lse[gid + Int32(16)] = lse2


@cute.jit
def _fused_register_direct_sink_merge_prefill(
    mid_out: cute.Tensor,
    mid_lse: cute.Tensor,
    output: cute.Tensor,
    out_lse: cute.Tensor,
    out_mxfp8_values: cute.Tensor,
    out_mxfp8_scale_mma: cute.Tensor,
    inv_rope_angles_row: cute.Tensor,
    attn_sink: cute.Tensor,
    token_idx: Int32,
    m_tiles: Int32,
    values_stride_t: Int64,
    values_stride_g: Int64,
    warp_id: Int32,
    lane: Int32,
    *,
    has_sink: cutlass.Constexpr,
    static_num_splits: cutlass.Constexpr,
    mid_out_stride_row: cutlass.Constexpr,
    mid_out_stride_head: cutlass.Constexpr,
    mid_out_stride_split: cutlass.Constexpr,
    mid_out_stride_dim: cutlass.Constexpr,
    mid_lse_stride_row: cutlass.Constexpr,
    mid_lse_stride_head: cutlass.Constexpr,
    mid_lse_stride_split: cutlass.Constexpr,
    output_stride_row: cutlass.Constexpr,
    output_stride_head: cutlass.Constexpr,
    vector_partials: cutlass.Constexpr,
    vector_output: cutlass.Constexpr,
    fuse_mxfp8_out: cutlass.Constexpr,
    heads_per_group: cutlass.Constexpr,
    coherent_loads: cutlass.Constexpr = False,
):
    """8-warp register-direct split-KV merge for 24 heads writing final LSE + BF16 or fused inv-RoPE MXFP8."""
    s_count = int(static_num_splits)
    red_width = (
        2 if s_count <= 2 else (4 if s_count <= 4 else (8 if s_count <= 8 else 16))
    )
    red_offsets = (
        (1,)
        if red_width == 2
        else (
            (2, 1)
            if red_width == 4
            else ((4, 2, 1) if red_width == 8 else (8, 4, 2, 1))
        )
    )

    dim0 = lane * Int32(8)
    dim1 = (lane + Int32(32)) * Int32(8)
    acc0 = cute.make_rmem_tensor(8, Float32)
    acc1 = cute.make_rmem_tensor(8, Float32)

    tok_mid_base = token_idx.to(Int64) * Int64(mid_out_stride_row)
    tok_lse_base = token_idx.to(Int64) * Int64(mid_lse_stride_row)
    tok_out_base = token_idx.to(Int64) * Int64(output_stride_row)

    cos0 = Float32(1.0)
    cos1 = Float32(1.0)
    cos2 = Float32(1.0)
    cos3 = Float32(1.0)
    sin0 = Float32(0.0)
    sin1 = Float32(0.0)
    sin2 = Float32(0.0)
    sin3 = Float32(0.0)
    is_rope_lane = lane >= Int32(24)
    if cutlass.const_expr(fuse_mxfp8_out):
        if is_rope_lane:
            pair0 = (lane - Int32(24)) * Int32(4)
            if cutlass.const_expr(coherent_loads):
                cos0 = u32_as_f32(
                    ld_global_u32(get_ptr_as_int64(inv_rope_angles_row, pair0))
                )
                cos1 = u32_as_f32(
                    ld_global_u32(
                        get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(1))
                    )
                )
                cos2 = u32_as_f32(
                    ld_global_u32(
                        get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(2))
                    )
                )
                cos3 = u32_as_f32(
                    ld_global_u32(
                        get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(3))
                    )
                )
                sin0 = u32_as_f32(
                    ld_global_u32(
                        get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(32))
                    )
                )
                sin1 = u32_as_f32(
                    ld_global_u32(
                        get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(33))
                    )
                )
                sin2 = u32_as_f32(
                    ld_global_u32(
                        get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(34))
                    )
                )
                sin3 = u32_as_f32(
                    ld_global_u32(
                        get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(35))
                    )
                )
            else:
                cos0 = u32_as_f32(
                    ld_global_nc_u32(get_ptr_as_int64(inv_rope_angles_row, pair0))
                )
                cos1 = u32_as_f32(
                    ld_global_nc_u32(
                        get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(1))
                    )
                )
                cos2 = u32_as_f32(
                    ld_global_nc_u32(
                        get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(2))
                    )
                )
                cos3 = u32_as_f32(
                    ld_global_nc_u32(
                        get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(3))
                    )
                )
                sin0 = u32_as_f32(
                    ld_global_nc_u32(
                        get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(32))
                    )
                )
                sin1 = u32_as_f32(
                    ld_global_nc_u32(
                        get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(33))
                    )
                )
                sin2 = u32_as_f32(
                    ld_global_nc_u32(
                        get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(34))
                    )
                )
                sin3 = u32_as_f32(
                    ld_global_nc_u32(
                        get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(35))
                    )
                )

    k_tiles = Int32(heads_per_group * 4)
    tile_m = token_idx >> Int32(7)
    row4 = (token_idx >> Int32(5)) & Int32(3)
    row32 = token_idx & Int32(31)
    values_base_ptr = (
        get_ptr_as_int64(out_mxfp8_values, Int64(0))
        if cutlass.const_expr(fuse_mxfp8_out)
        else Int64(0)
    )
    scale_mma_base_ptr = (
        get_ptr_as_int64(out_mxfp8_scale_mma, Int64(0))
        if cutlass.const_expr(fuse_mxfp8_out)
        else Int64(0)
    )
    blk_shift = ((lane >> Int32(2)) & Int32(3)).to(Uint32) * Uint32(8)

    for h_step in cutlass.range(3, unroll=1):
        head_idx = warp_id + Int32(h_step) * Int32(8)
        lse_val = Float32(_NEG_INF)
        if lane < Int32(s_count):
            lse_ptr = get_ptr_as_int64(
                mid_lse,
                tok_lse_base
                + head_idx.to(Int64) * Int64(mid_lse_stride_head)
                + lane.to(Int64) * Int64(mid_lse_stride_split),
            )
            lse_val = ld_global_cg_f32(lse_ptr)

        m = lse_val
        for off in cutlass.range_constexpr(len(red_offsets)):
            m = fmax_f32(m, cute.arch.shuffle_sync_bfly(m, offset=red_offsets[off]))

        w_lane = Float32(0.0)
        if lane < Int32(s_count) and lse_val != Float32(_NEG_INF):
            w_lane = _exp2_approx_ftz_f32(lse_val - m)

        d = w_lane
        for off in cutlass.range_constexpr(len(red_offsets)):
            d = d + cute.arch.shuffle_sync_bfly(d, offset=red_offsets[off])

        w_norm = Float32(0.0)
        if lane < Int32(s_count) and d != Float32(0.0):
            scale = Float32(0.0)
            if cutlass.const_expr(has_sink):
                sink_m = Float32(attn_sink[head_idx]) * Float32(LOG2_E)
                new_m = fmax_f32(m, sink_m)
                prev_scale = _exp2_approx_ftz_f32(m - new_m)
                sink_scale = _exp2_approx_ftz_f32(sink_m - new_m)
                scale = prev_scale * cute.arch.rcp_approx(d * prev_scale + sink_scale)
            else:
                scale = cute.arch.rcp_approx(d)
            w_norm = w_lane * scale

        if lane == Int32(0):
            lse_final = Float32(_NEG_INF)
            if d != Float32(0.0):
                lse_final = m + _log2_approx_ftz_f32(d)
            if cutlass.const_expr(has_sink):
                sink_m0 = Float32(attn_sink[head_idx]) * Float32(LOG2_E)
                if d != Float32(0.0):
                    mm = fmax_f32(lse_final, sink_m0)
                    lse_final = mm + _log2_approx_ftz_f32(
                        _exp2_approx_ftz_f32(lse_final - mm)
                        + _exp2_approx_ftz_f32(sink_m0 - mm)
                    )
                else:
                    lse_final = sink_m0
            out_lse[token_idx, head_idx] = lse_final

        for i in cutlass.range_constexpr(8):
            acc0[i] = Float32(0.0)
            acc1[i] = Float32(0.0)

        head_mid_base = tok_mid_base + head_idx.to(Int64) * Int64(mid_out_stride_head)
        for s in cutlass.range_constexpr(s_count):
            ws = cute.arch.shuffle_sync(w_norm, Int32(s))
            if ws != Float32(0.0):
                split_base = head_mid_base + Int64(s * mid_out_stride_split)
                if cutlass.const_expr(vector_partials):
                    src0 = get_ptr_as_int64(mid_out, split_base + dim0.to(Int64))
                    src1 = get_ptr_as_int64(mid_out, split_base + dim1.to(Int64))
                    x0, x1, x2, x3 = _ld_global_cg_v4_u32(src0)
                    y0, y1, y2, y3 = _ld_global_cg_v4_u32(src1)
                    i = 0
                    for x in (x0, x1, x2, x3):
                        acc0[i] = acc0[i] + ws * u32_as_f32(x << Uint32(16))
                        acc0[i + 1] = acc0[i + 1] + ws * u32_as_f32(
                            x & Uint32(0xFFFF0000)
                        )
                        i += 2
                    i = 0
                    for y in (y0, y1, y2, y3):
                        acc1[i] = acc1[i] + ws * u32_as_f32(y << Uint32(16))
                        acc1[i + 1] = acc1[i + 1] + ws * u32_as_f32(
                            y & Uint32(0xFFFF0000)
                        )
                        i += 2
                else:
                    for i in cutlass.range_constexpr(8):
                        p0 = get_ptr_as_int64(
                            mid_out,
                            split_base
                            + (dim0 + Int32(i)).to(Int64) * Int64(mid_out_stride_dim),
                        )
                        p1 = get_ptr_as_int64(
                            mid_out,
                            split_base
                            + (dim1 + Int32(i)).to(Int64) * Int64(mid_out_stride_dim),
                        )
                        acc0[i] = acc0[i] + ws * u32_as_f32(
                            _ld_global_cg_u16(p0) << Uint32(16)
                        )
                        acc1[i] = acc1[i] + ws * u32_as_f32(
                            _ld_global_cg_u16(p1) << Uint32(16)
                        )

        if cutlass.const_expr(fuse_mxfp8_out):
            group = head_idx // Int32(heads_per_group)
            head_in_group = head_idx - group * Int32(heads_per_group)
            val_head_ptr = (
                values_base_ptr
                + group.to(Int64) * values_stride_g
                + token_idx.to(Int64) * values_stride_t
                + head_in_group.to(Int64) * Int64(512)
            )
            # Half 0: dims [0..255] -> tk_in_head = 0 (lanes 0..15) and 1 (lanes 16..31)
            a0, a1 = _round_bf16_pair_to_f32(acc0[0], acc0[1])
            a2, a3 = _round_bf16_pair_to_f32(acc0[2], acc0[3])
            a4, a5 = _round_bf16_pair_to_f32(acc0[4], acc0[5])
            a6, a7 = _round_bf16_pair_to_f32(acc0[6], acc0[7])
            m0 = fmax_f32(
                fmax_f32(
                    fmax_f32(fabs_f32(a0), fabs_f32(a1)),
                    fmax_f32(fabs_f32(a2), fabs_f32(a3)),
                ),
                fmax_f32(
                    fmax_f32(fabs_f32(a4), fabs_f32(a5)),
                    fmax_f32(fabs_f32(a6), fabs_f32(a7)),
                ),
            )
            m0 = fmax_f32(m0, cute.arch.shuffle_sync_bfly(m0, offset=2))
            m0 = fmax_f32(m0, cute.arch.shuffle_sync_bfly(m0, offset=1))
            inv_s0, sc0_u8 = _fast_b16_mxfp8_scale(m0)
            q0_lo = cvt_f32x4_to_e4m3x4(
                a0 * inv_s0, a1 * inv_s0, a2 * inv_s0, a3 * inv_s0
            )
            q0_hi = cvt_f32x4_to_e4m3x4(
                a4 * inv_s0, a5 * inv_s0, a6 * inv_s0, a7 * inv_s0
            )
            _st_global_cs_v2_u32(val_head_ptr + lane.to(Int64) * Int64(8), q0_lo, q0_hi)
            sc0_b = sc0_u8 << blk_shift
            sc0_b = sc0_b | cute.arch.shuffle_sync_bfly(sc0_b, offset=8)
            sc0_pk = sc0_b | cute.arch.shuffle_sync_bfly(sc0_b, offset=4)

            # Half 1: dims [256..511] -> tk_in_head = 2 (lanes 0..15) and 3 (lanes 16..31, RoPE on lanes 24..31)
            b0, b1 = _round_bf16_pair_to_f32(acc1[0], acc1[1])
            b2, b3 = _round_bf16_pair_to_f32(acc1[2], acc1[3])
            b4, b5 = _round_bf16_pair_to_f32(acc1[4], acc1[5])
            b6, b7 = _round_bf16_pair_to_f32(acc1[6], acc1[7])
            if is_rope_lane:
                rb0, rb1 = b0 * cos0 + b1 * sin0, b1 * cos0 - b0 * sin0
                rb2, rb3 = b2 * cos1 + b3 * sin1, b3 * cos1 - b2 * sin1
                rb4, rb5 = b4 * cos2 + b5 * sin2, b5 * cos2 - b4 * sin2
                rb6, rb7 = b6 * cos3 + b7 * sin3, b7 * cos3 - b6 * sin3
                b0, b1, b2, b3, b4, b5, b6, b7 = rb0, rb1, rb2, rb3, rb4, rb5, rb6, rb7
            m1 = fmax_f32(
                fmax_f32(
                    fmax_f32(fabs_f32(b0), fabs_f32(b1)),
                    fmax_f32(fabs_f32(b2), fabs_f32(b3)),
                ),
                fmax_f32(
                    fmax_f32(fabs_f32(b4), fabs_f32(b5)),
                    fmax_f32(fabs_f32(b6), fabs_f32(b7)),
                ),
            )
            m1 = fmax_f32(m1, cute.arch.shuffle_sync_bfly(m1, offset=2))
            m1 = fmax_f32(m1, cute.arch.shuffle_sync_bfly(m1, offset=1))
            inv_s1, sc1_u8 = _fast_b16_mxfp8_scale(m1)
            q1_lo = cvt_f32x4_to_e4m3x4(
                b0 * inv_s1, b1 * inv_s1, b2 * inv_s1, b3 * inv_s1
            )
            q1_hi = cvt_f32x4_to_e4m3x4(
                b4 * inv_s1, b5 * inv_s1, b6 * inv_s1, b7 * inv_s1
            )
            _st_global_cs_v2_u32(
                val_head_ptr + Int64(256) + lane.to(Int64) * Int64(8), q1_lo, q1_hi
            )
            sc1_b = sc1_u8 << blk_shift
            sc1_b = sc1_b | cute.arch.shuffle_sync_bfly(sc1_b, offset=8)
            sc1_pk = sc1_b | cute.arch.shuffle_sync_bfly(sc1_b, offset=4)

            if lane == Int32(0) or lane == Int32(16):
                tk0 = Int32(0) if lane == Int32(0) else Int32(1)
                tk1 = Int32(2) if lane == Int32(0) else Int32(3)
                tile_k0 = head_in_group * Int32(4) + tk0
                tile_k1 = head_in_group * Int32(4) + tk1
                gm_off = (
                    group.to(Int64) * m_tiles.to(Int64) + tile_m.to(Int64)
                ) * k_tiles.to(Int64)
                tail_off = (row32.to(Int64) * Int64(4) + row4.to(Int64)) * Int64(4)
                off0 = (gm_off + tile_k0.to(Int64)) * Int64(512) + tail_off
                off1 = (gm_off + tile_k1.to(Int64)) * Int64(512) + tail_off
                _st_global_cs_u32(scale_mma_base_ptr + off0, sc0_pk)
                _st_global_cs_u32(scale_mma_base_ptr + off1, sc1_pk)
        else:
            if cutlass.const_expr(vector_output):
                head_out_base = tok_out_base + head_idx.to(Int64) * Int64(
                    output_stride_head
                )
                dst0 = get_ptr_as_int64(output, head_out_base + dim0.to(Int64))
                dst1 = get_ptr_as_int64(output, head_out_base + dim1.to(Int64))
                st_global_cs_v4_u32(
                    dst0,
                    pack_f32x2_to_bfloat2(acc0[0], acc0[1]),
                    pack_f32x2_to_bfloat2(acc0[2], acc0[3]),
                    pack_f32x2_to_bfloat2(acc0[4], acc0[5]),
                    pack_f32x2_to_bfloat2(acc0[6], acc0[7]),
                )
                st_global_cs_v4_u32(
                    dst1,
                    pack_f32x2_to_bfloat2(acc1[0], acc1[1]),
                    pack_f32x2_to_bfloat2(acc1[2], acc1[3]),
                    pack_f32x2_to_bfloat2(acc1[4], acc1[5]),
                    pack_f32x2_to_bfloat2(acc1[6], acc1[7]),
                )
            else:
                for i in cutlass.range_constexpr(8):
                    output[token_idx, head_idx, dim0 + Int32(i)] = acc0[i].to(
                        output.element_type
                    )
                    output[token_idx, head_idx, dim1 + Int32(i)] = acc1[i].to(
                        output.element_type
                    )


@cute.jit
def _run_prefill_tile_h24_v2(
    is_first: cutlass.Boolean,
    full_mbar_ptr,
    empty_bar,
    cons_phase: Int32,
    kv_b: Int32,
    tag_b: Int32,
    q_addr: Int32,
    reduce_addr: Int32,
    sm_p_addr: Int32,
    sm_p2_addr: Int32,
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    gmax0_frag: cute.Tensor,
    gmax1_frag: cute.Tensor,
    gsum0_frag: cute.Tensor,
    gsum1_frag: cute.Tensor,
    sm_scale_log2: Float32,
    latent_scale: Float32,
    warp_first_cand: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    known_swa: cutlass.Constexpr,
    contig_pv: cutlass.Constexpr = True,
    predeq_pv: cutlass.Constexpr = False,
):
    """Execute one compile-time source-specialized V2 prefill tile with explicit full/empty mbarriers."""
    cute.arch.mbarrier_wait(full_mbar_ptr, phase=cons_phase)

    qk0 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
    qk1 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
    qk0, qk1, all_valid, tag = _s1_pair_prefill_v2(
        qk0,
        qk1,
        q_addr,
        kv_b,
        tag_b,
        warp_first_cand,
        lane,
        known_swa=known_swa,
    )
    qk0, qk1 = s3_mask_and_scale_tag_pair(qk0, qk1, tag, all_valid, sm_scale_log2, lane)
    p0, p1 = _s4_online_softmax_prefill_v2(
        qk0,
        qk1,
        acc0_frag,
        acc1_frag,
        gmax0_frag,
        gmax1_frag,
        gsum0_frag,
        gsum1_frag,
        reduce_addr,
        is_first,
        warp_id,
        lane,
    )
    s5_pair(p0, p1, sm_p_addr, sm_p2_addr, warp_id, lane)
    cute.arch.barrier(barrier_id=3, number_of_threads=MATH_THREADS)
    _pv_pair_prefill_v2(
        acc0_frag,
        acc1_frag,
        sm_p_addr,
        sm_p2_addr,
        kv_b,
        tag_b,
        warp_id,
        lane,
        latent_scale,
        known_swa=known_swa,
        contig_pv=contig_pv,
        predeq_pv=predeq_pv,
    )

    cute.arch.fence_view_async_shared()
    cute.arch.sync_warp()
    if lane == Int32(0):
        cute.arch.mbarrier_arrive(empty_bar)


class H24PrefillKernel:
    """DSV41 BF16 single-pass prefill for 24 heads in one CTA per query token."""

    def __init__(
        self,
        traits,
        page_block_size,
        num_tiles,
        *,
        q_stride,
        indices_stride0,
        output_stride,
        out_lse_stride,
        has_sink=False,
        topk=0,
        has_extra=False,
        pbs_extra=64,
        num_main_tiles=0,
        extra_topk=0,
        extra_indices_stride0=0,
        angles_stride0=64,
        split_angles=True,
        use_pdl=False,
        use_v2=True,
        contig_pv=True,
        predeq_pv=False,
        mxfp8_heads_per_group=8,
        mxfp8_cos_sin_stride=64,
        mxfp8_write_scale_rows=True,
    ):
        check_traits(traits)
        self.traits = traits
        self.page_block_size = int(page_block_size)
        self.num_tiles = int(num_tiles)
        self.q_stride_row, self.q_stride_head, self.q_stride_dim = (
            int(v) for v in q_stride
        )
        self.indices_stride_row = int(indices_stride0)
        self.output_stride_row, self.output_stride_head, self.output_stride_dim = (
            int(v) for v in output_stride
        )
        self.out_lse_stride_row, self.out_lse_stride_head = (
            int(v) for v in out_lse_stride
        )
        self.has_sink = bool(has_sink)
        self.topk = int(topk) if topk > 0 else int(num_tiles) * CAND_WINDOW
        self.has_extra = bool(has_extra)
        self.pbs_extra = int(pbs_extra)
        self.num_main_tiles = int(num_main_tiles)
        self.extra_topk = int(extra_topk)
        self.extra_indices_stride_row = int(extra_indices_stride0)
        self.angles_stride_row = int(angles_stride0)
        self.split_angles = bool(split_angles)
        self.use_pdl = bool(use_pdl)
        self.use_v2 = bool(use_v2)
        self.contig_pv = bool(contig_pv)
        self.predeq_pv = bool(predeq_pv and contig_pv)
        self.mxfp8_heads_per_group = int(mxfp8_heads_per_group)
        self.mxfp8_cos_sin_stride = int(mxfp8_cos_sin_stride)
        self.mxfp8_write_scale_rows = bool(mxfp8_write_scale_rows)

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
        stream,
    ):
        self.kernel_single(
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
            grid=(num_tokens, 1, 1),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_single_rope(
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
        angles: cute.Tensor,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_single_rope(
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
            angles,
        ).launch(
            grid=(num_tokens, 1, 1),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_dual(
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
        num_tokens: Int32,
        stream,
    ):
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
            grid=(num_tokens, 1, 1),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_dual_rope(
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
        angles: cute.Tensor,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_dual_rope(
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
            angles,
        ).launch(
            grid=(num_tokens, 1, 1),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_single_mxfp8_wo(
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
        stream,
    ):
        self.kernel_single_mxfp8_wo(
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
            grid=(num_tokens, 1, 1),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_single_rope_mxfp8_wo(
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
        angles: cute.Tensor,
        positions: cute.Tensor,
        cos_sin_cache: cute.Tensor,
        mxfp8_values: cute.Tensor,
        mxfp8_scale_rows: cute.Tensor,
        mxfp8_scale_phys: cute.Tensor,
        mxfp8_tokens: Int32,
        mxfp8_m_tiles: Int32,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_single_rope_mxfp8_wo(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            angles,
            positions,
            cos_sin_cache,
            mxfp8_values,
            mxfp8_scale_rows,
            mxfp8_scale_phys,
            mxfp8_tokens,
            mxfp8_m_tiles,
        ).launch(
            grid=(num_tokens, 1, 1),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_dual_mxfp8_wo(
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
        stream,
    ):
        self.kernel_dual_mxfp8_wo(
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
            grid=(num_tokens, 1, 1),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_dual_rope_mxfp8_wo(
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
        angles: cute.Tensor,
        positions: cute.Tensor,
        cos_sin_cache: cute.Tensor,
        mxfp8_values: cute.Tensor,
        mxfp8_scale_rows: cute.Tensor,
        mxfp8_scale_phys: cute.Tensor,
        mxfp8_tokens: Int32,
        mxfp8_m_tiles: Int32,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_dual_rope_mxfp8_wo(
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
            angles,
            positions,
            cos_sin_cache,
            mxfp8_values,
            mxfp8_scale_rows,
            mxfp8_scale_phys,
            mxfp8_tokens,
            mxfp8_m_tiles,
        ).launch(
            grid=(num_tokens, 1, 1),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel_single(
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
        self._kernel_body(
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
            q_all,
            topk_length,
            attn_sink,
            kv_cache_u8,
            kv_cache_u8,
            kv_cache_u8,
            Int32(0),
            Int32(0),
            has_extra=False,
            fuse_rope=False,
            fuse_mxfp8_wo=False,
        )

    @cute.kernel
    def kernel_single_rope(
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
        angles: cute.Tensor,
    ):
        self._kernel_body(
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
            angles,
            topk_length,
            attn_sink,
            kv_cache_u8,
            kv_cache_u8,
            kv_cache_u8,
            Int32(0),
            Int32(0),
            has_extra=False,
            fuse_rope=True,
            fuse_mxfp8_wo=False,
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
        self._kernel_body(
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
            q_all,
            topk_length,
            attn_sink,
            kv_cache_u8,
            kv_cache_u8,
            kv_cache_u8,
            Int32(0),
            Int32(0),
            has_extra=True,
            fuse_rope=False,
            fuse_mxfp8_wo=False,
        )

    @cute.kernel
    def kernel_dual_rope(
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
        angles: cute.Tensor,
    ):
        self._kernel_body(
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
            angles,
            topk_length,
            attn_sink,
            kv_cache_u8,
            kv_cache_u8,
            kv_cache_u8,
            Int32(0),
            Int32(0),
            has_extra=True,
            fuse_rope=True,
            fuse_mxfp8_wo=False,
        )

    @cute.kernel
    def kernel_single_mxfp8_wo(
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
        self._kernel_body(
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
            q_all,
            positions,
            cos_sin_cache,
            mxfp8_values,
            mxfp8_scale_rows,
            mxfp8_scale_phys,
            mxfp8_tokens,
            mxfp8_m_tiles,
            has_extra=False,
            fuse_rope=False,
            fuse_mxfp8_wo=True,
        )

    @cute.kernel
    def kernel_single_rope_mxfp8_wo(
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
        angles: cute.Tensor,
        positions: cute.Tensor,
        cos_sin_cache: cute.Tensor,
        mxfp8_values: cute.Tensor,
        mxfp8_scale_rows: cute.Tensor,
        mxfp8_scale_phys: cute.Tensor,
        mxfp8_tokens: Int32,
        mxfp8_m_tiles: Int32,
    ):
        self._kernel_body(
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
            angles,
            positions,
            cos_sin_cache,
            mxfp8_values,
            mxfp8_scale_rows,
            mxfp8_scale_phys,
            mxfp8_tokens,
            mxfp8_m_tiles,
            has_extra=False,
            fuse_rope=True,
            fuse_mxfp8_wo=True,
        )

    @cute.kernel
    def kernel_dual_mxfp8_wo(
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
        self._kernel_body(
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
            q_all,
            positions,
            cos_sin_cache,
            mxfp8_values,
            mxfp8_scale_rows,
            mxfp8_scale_phys,
            mxfp8_tokens,
            mxfp8_m_tiles,
            has_extra=True,
            fuse_rope=False,
            fuse_mxfp8_wo=True,
        )

    @cute.kernel
    def kernel_dual_rope_mxfp8_wo(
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
        angles: cute.Tensor,
        positions: cute.Tensor,
        cos_sin_cache: cute.Tensor,
        mxfp8_values: cute.Tensor,
        mxfp8_scale_rows: cute.Tensor,
        mxfp8_scale_phys: cute.Tensor,
        mxfp8_tokens: Int32,
        mxfp8_m_tiles: Int32,
    ):
        self._kernel_body(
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
            angles,
            positions,
            cos_sin_cache,
            mxfp8_values,
            mxfp8_scale_rows,
            mxfp8_scale_phys,
            mxfp8_tokens,
            mxfp8_m_tiles,
            has_extra=True,
            fuse_rope=True,
            fuse_mxfp8_wo=True,
        )

    @cute.jit
    def _kernel_body(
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
        angles: cute.Tensor,
        positions: cute.Tensor,
        cos_sin_cache: cute.Tensor,
        mxfp8_values: cute.Tensor,
        mxfp8_scale_rows: cute.Tensor,
        mxfp8_scale_phys: cute.Tensor,
        mxfp8_tokens: Int32,
        mxfp8_m_tiles: Int32,
        *,
        has_extra: cutlass.Constexpr,
        fuse_rope: cutlass.Constexpr,
        fuse_mxfp8_wo: cutlass.Constexpr = False,
    ):
        t = self.traits
        tid = Int32(cute.arch.thread_idx()[0])
        lane = cute.arch.lane_idx()
        warp_id = tid >> Int32(5)
        token_idx = Int32(cute.arch.block_idx()[0])

        smem = cutlass_utils.SmemAllocator()
        st = smem.allocate(prefill_storage_cls())
        q_addr = shared_ptr_to_u32(st.q.data_ptr())
        kv_addr = shared_ptr_to_u32(st.kv.data_ptr())
        tag_addr = shared_ptr_to_u32(st.tag.data_ptr())
        reduce_addr = shared_ptr_to_u32(st.reduce.data_ptr())
        reduce_g0 = reduce_addr
        reduce_g1 = reduce_addr + Int32(REDUCE_GROUP_BYTES)
        sm_p_addr = shared_ptr_to_u32(st.sm_p.data_ptr())
        sm_p2_addr = shared_ptr_to_u32(st.sm_p2.data_ptr())
        mbar_base = st.mbar.data_ptr()
        kv_buf_swa = Int32(BI * KV_SMEM_STRIDE)
        kv_buf_extra = Int32(BI * KV_SMEM_STRIDE_NVFP4)
        tag_buf = Int32(BI * 4)
        is_io = warp_id >= Int32(MATH_THREADS // 32)

        # Hoist mbarrier init + CTA barrier ahead of PDL wait so SMEM setup overlaps prior grid tail.
        # V2 uses 10 dedicated mbarriers: [0..1] SWA full, [2..4] IDX full, [5..6] SWA empty, [7..9] IDX empty.
        # V1 keeps 6 shared mbarriers: [0..2] full, [3..5] empty.
        n_buf = 3
        if tid == Int32(0):
            if cutlass.const_expr(self.use_v2):
                for s in cutlass.range_constexpr(5):
                    cute.arch.mbarrier_init(mbar_base + s, Int32(IO_THREADS // 32))
                    cute.arch.mbarrier_init(
                        mbar_base + Int32(5) + s, Int32(MATH_THREADS // 32)
                    )
            else:
                for s in cutlass.range_constexpr(n_buf):
                    cute.arch.mbarrier_init(mbar_base + s, Int32(IO_THREADS // 32))
                    cute.arch.mbarrier_init(
                        mbar_base + n_buf + s, Int32(MATH_THREADS // 32)
                    )
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        section_len = Int32(topk_length[token_idx])
        if section_len < Int32(0):
            section_len = Int32(0)
        if section_len > Int32(self.topk):
            section_len = Int32(self.topk)
        is_empty_row = section_len == Int32(0)
        actual_tiles = (section_len + Int32(CAND_WINDOW - 1)) // Int32(CAND_WINDOW)

        num_main_tiles = Int32(self.num_main_tiles)
        actual_main = actual_tiles
        if cutlass.const_expr(has_extra):
            if actual_main > num_main_tiles:
                actual_main = num_main_tiles
            extra_section_len = Int32(extra_topk_length[token_idx])
            if extra_section_len < Int32(0):
                extra_section_len = Int32(0)
            if extra_section_len > Int32(self.extra_topk):
                extra_section_len = Int32(self.extra_topk)
            is_empty_row = is_empty_row and (extra_section_len == Int32(0))
            num_extra_tiles = (extra_section_len + Int32(CAND_WINDOW - 1)) // Int32(
                CAND_WINDOW
            )
        else:
            extra_section_len = section_len
            num_extra_tiles = Int32(0)

        # Direct zero-store fast exit on empty/ragged rows: skips Q load, 2 CTA barriers, and 24 KB SMEM staging.
        # For fuse_mxfp8_wo, fall through to _s7_epilogue_mxfp8_wo_h24 so inv-RoPE preserves exact -0.0 sign bits.
        if cutlass.const_expr(self.use_v2 and not fuse_mxfp8_wo):
            if is_empty_row:
                if tid < Int32(MATH_THREADS):
                    if cutlass.const_expr(
                        self.output_stride_dim == 1
                        and self.output_stride_head % 8 == 0
                        and self.output_stride_row % 8 == 0
                    ):
                        row_base = token_idx.to(Int64) * Int64(self.output_stride_row)
                        for step in cutlass.range_constexpr(
                            (HEADS * (D_NOPE // 8)) // MATH_THREADS
                        ):
                            idx = Int32(step * MATH_THREADS) + tid
                            h = idx >> Int32(6)
                            d8 = (idx & Int32(63)) * Int32(8)
                            st_global_cs_v4_u32(
                                get_ptr_as_int64(
                                    output,
                                    row_base
                                    + h.to(Int64) * Int64(self.output_stride_head)
                                    + d8.to(Int64),
                                ),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                            )
                    else:
                        zero_bf16 = cutlass.BFloat16(0.0)
                        for step in cutlass.range_constexpr(
                            (HEADS * (D_NOPE // 8)) // MATH_THREADS
                        ):
                            idx = Int32(step * MATH_THREADS) + tid
                            h = idx >> Int32(6)
                            d8 = (idx & Int32(63)) * Int32(8)
                            for off in cutlass.range_constexpr(8):
                                output[token_idx, h, d8 + Int32(off)] = zero_bf16
                if tid < Int32(HEADS):
                    if cutlass.const_expr(self.has_sink):
                        out_lse[token_idx, tid] = Float32(attn_sink[tid]) * Float32(
                            LOG2_E
                        )
                    else:
                        out_lse[token_idx, tid] = Float32(-Float32.inf)
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                _exit_thread()

        # Disjoint physical slot offset for V2 zero-drain SWA->Indexed tile-0 prefetch:
        # SWA buf 0 covers [0..33,792) (disjoint from NVFP4 slot 2 [38,912..58,368) and tag slot 2);
        # SWA buf 1 covers [33,792..67,584) (disjoint from NVFP4 slot 0 [0..19,456) and tag slot 0).
        idx_phys_offset = Int32(0)
        if cutlass.const_expr(self.use_v2 and has_extra):
            if actual_main > Int32(0):
                last_swa_buf = (actual_main - Int32(1)) & Int32(1)
                if last_swa_buf == Int32(0):
                    idx_phys_offset = Int32(2)

        # Starting mbarrier phase parity for V1 shared 3-buf Indexed NVFP4 loop after `actual_main` SWA tiles.
        init_p0 = ((actual_main + Int32(1)) >> Int32(1)) & Int32(1)
        init_p1 = (actual_main >> Int32(1)) & Int32(1)

        topk_row = cute.make_tensor(
            indices.iterator + token_idx.to(Int64) * Int64(self.indices_stride_row),
            cute.make_layout(self.topk),
        )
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
                (HEADS, D_NOPE), stride=(self.q_stride_head, self.q_stride_dim)
            ),
        )
        warp_first_cand = warp_id * Int32(8)

        if is_io:
            io_lane = tid - Int32(MATH_THREADS)
            if cutlass.const_expr(self.use_v2):
                empty_bar = mbar_base + Int32(5)
                # 2-buf SWA (528B stride, mbar[0..1] full / mbar[5..6] empty).
                for lc_swa in cutlass.range(actual_main, unroll=1):
                    ci = Int32(lc_swa)
                    buf = ci & Int32(1)
                    prod_phase = ((ci >> Int32(1)) & Int32(1)) ^ Int32(1)
                    cute.arch.mbarrier_wait(empty_bar + buf, phase=prod_phase)
                    g_start = ci * Int32(CAND_WINDOW)
                    g_end = g_start + Int32(CAND_WINDOW)
                    if g_end > section_len:
                        g_end = section_len
                    _io_issue_gather_dsv41_prefill(
                        kv_cache_u8,
                        topk_row,
                        kv_addr + buf * kv_buf_swa,
                        tag_addr + buf * tag_buf,
                        mbar_base + buf,
                        g_start,
                        g_end,
                        stride_kv_block,
                        io_lane,
                        page_block_size=self.page_block_size,
                        dsv41_swa=True,
                    )
                if cutlass.const_expr(has_extra):
                    if num_extra_tiles > Int32(0):
                        # Wait only for prev_swa (if >= 2 SWA tiles) so disjoint slot `idx_phys_offset` is free
                        # while Math is still computing `last_swa_buf` (zero SWA->Indexed drain bubble!).
                        if actual_main > Int32(1):
                            prev_swa = actual_main - Int32(2)
                            prev_buf = prev_swa & Int32(1)
                            prev_phase = (prev_swa >> Int32(1)) & Int32(1)
                            cute.arch.mbarrier_wait(
                                empty_bar + prev_buf, phase=prev_phase
                            )
                        g_end0 = Int32(CAND_WINDOW)
                        if g_end0 > extra_section_len:
                            g_end0 = extra_section_len
                        _io_issue_gather_dsv41_prefill(
                            extra_kv_cache_u8,
                            extra_row,
                            kv_addr + idx_phys_offset * kv_buf_extra,
                            tag_addr + idx_phys_offset * tag_buf,
                            mbar_base + Int32(2),
                            Int32(0),
                            g_end0,
                            stride_extra_kv_block,
                            io_lane,
                            page_block_size=self.pbs_extra,
                            dsv41_swa=False,
                        )
                        if num_extra_tiles > Int32(1):
                            # Wait for the final SWA tile before reusing its SMEM region for Indexed tile 1+.
                            if actual_main > Int32(0):
                                last_swa = actual_main - Int32(1)
                                last_buf = last_swa & Int32(1)
                                last_phase = (last_swa >> Int32(1)) & Int32(1)
                                cute.arch.mbarrier_wait(
                                    empty_bar + last_buf, phase=last_phase
                                )
                            ex_stage = Int32(1)
                            ex_rp = Int32(0)
                            for lc_idx in cutlass.range(
                                num_extra_tiles - Int32(1), unroll=1
                            ):
                                cis = Int32(lc_idx) + Int32(1)
                                prod_phase = ex_rp ^ Int32(1)
                                cute.arch.mbarrier_wait(
                                    empty_bar + Int32(2) + ex_stage, phase=prod_phase
                                )
                                phys_s = ex_stage + idx_phys_offset
                                if phys_s >= Int32(3):
                                    phys_s = phys_s - Int32(3)
                                g_start = cis * Int32(CAND_WINDOW)
                                g_end = g_start + Int32(CAND_WINDOW)
                                if g_end > extra_section_len:
                                    g_end = extra_section_len
                                _io_issue_gather_dsv41_prefill(
                                    extra_kv_cache_u8,
                                    extra_row,
                                    kv_addr + phys_s * kv_buf_extra,
                                    tag_addr + phys_s * tag_buf,
                                    mbar_base + Int32(2) + ex_stage,
                                    g_start,
                                    g_end,
                                    stride_extra_kv_block,
                                    io_lane,
                                    page_block_size=self.pbs_extra,
                                    dsv41_swa=False,
                                )
                                ex_stage = ex_stage + Int32(1)
                                if ex_stage == Int32(3):
                                    ex_stage = Int32(0)
                                    ex_rp = ex_rp ^ Int32(1)
            else:
                # V1 path: 2-buf SWA followed by 3-buf Indexed NVFP4 sharing mbar[0..5] with boundary drain.
                for lc_swa in cutlass.range(actual_main, unroll=1):
                    ci = Int32(lc_swa)
                    buf = ci & Int32(1)
                    prod_phase = ((ci >> Int32(1)) & Int32(1)) ^ Int32(1)
                    cute.arch.mbarrier_wait(
                        mbar_base + Int32(n_buf) + buf, phase=prod_phase
                    )
                    g_start = ci * Int32(CAND_WINDOW)
                    g_end = g_start + Int32(CAND_WINDOW)
                    if g_end > section_len:
                        g_end = section_len
                    _io_issue_gather_dsv41_prefill(
                        kv_cache_u8,
                        topk_row,
                        kv_addr + buf * kv_buf_swa,
                        tag_addr + buf * tag_buf,
                        mbar_base + buf,
                        g_start,
                        g_end,
                        stride_kv_block,
                        io_lane,
                        page_block_size=self.page_block_size,
                        dsv41_swa=True,
                    )
                if cutlass.const_expr(has_extra):
                    if actual_main > Int32(0) and num_extra_tiles > Int32(0):
                        cute.arch.mbarrier_wait(
                            mbar_base + Int32(n_buf), phase=init_p0 ^ Int32(1)
                        )
                        if actual_main > Int32(1):
                            cute.arch.mbarrier_wait(
                                mbar_base + Int32(n_buf + 1), phase=init_p1 ^ Int32(1)
                            )
                    ex_stage = Int32(0)
                    ex_rp = Int32(0)
                    for lc_idx in cutlass.range(num_extra_tiles, unroll=1):
                        cis = Int32(lc_idx)
                        init_p = Int32(0)
                        if ex_stage == Int32(0):
                            init_p = init_p0
                        elif ex_stage == Int32(1):
                            init_p = init_p1
                        prod_phase = (init_p ^ ex_rp) ^ Int32(1)
                        cute.arch.mbarrier_wait(
                            mbar_base + Int32(n_buf) + ex_stage, phase=prod_phase
                        )
                        g_start = cis * Int32(CAND_WINDOW)
                        g_end = g_start + Int32(CAND_WINDOW)
                        if g_end > extra_section_len:
                            g_end = extra_section_len
                        _io_issue_gather_dsv41_prefill(
                            extra_kv_cache_u8,
                            extra_row,
                            kv_addr + ex_stage * kv_buf_extra,
                            tag_addr + ex_stage * tag_buf,
                            mbar_base + ex_stage,
                            g_start,
                            g_end,
                            stride_extra_kv_block,
                            io_lane,
                            page_block_size=self.pbs_extra,
                            dsv41_swa=False,
                        )
                        ex_stage = ex_stage + Int32(1)
                        if ex_stage == Int32(3):
                            ex_stage = Int32(0)
                            ex_rp = ex_rp ^ Int32(1)
        else:
            if not is_empty_row:
                if cutlass.const_expr(fuse_rope):
                    angles_row = cute.make_tensor(
                        angles.iterator
                        + token_idx.to(Int64) * Int64(self.angles_stride_row),
                        cute.make_layout(64),
                    )
                    s0_load_q24(
                        q_token,
                        q_addr,
                        tid,
                        angles_row,
                        fuse_rope=True,
                        split_angles=self.split_angles,
                        streaming_q=True,
                        coherent_loads=self.use_pdl,
                    )
                else:
                    s0_load_q24(
                        q_token,
                        q_addr,
                        tid,
                        streaming_q=True,
                        coherent_loads=self.use_pdl,
                    )

            acc0_frag = cute.make_rmem_tensor(N_V_CHUNKS * 4, Float32)
            acc1_frag = cute.make_rmem_tensor(N_V_CHUNKS * 2, Float32)
            gmax0_frag = cute.make_rmem_tensor(2, Float32)
            gmax1_frag = cute.make_rmem_tensor(1, Float32)
            gsum0_frag = cute.make_rmem_tensor(2, Float32)
            gsum1_frag = cute.make_rmem_tensor(1, Float32)
            for k in cutlass.range_constexpr(N_V_CHUNKS * 4):
                acc0_frag[k] = Float32(0.0)
            for k in cutlass.range_constexpr(N_V_CHUNKS * 2):
                acc1_frag[k] = Float32(0.0)
            gmax0_frag[0] = Float32(-1e30)
            gmax0_frag[1] = Float32(-1e30)
            gmax1_frag[0] = Float32(-1e30)
            gsum0_frag[0] = Float32(0.0)
            gsum0_frag[1] = Float32(0.0)
            gsum1_frag[0] = Float32(0.0)

            if cutlass.const_expr(self.use_v2):
                for lc_swa in cutlass.range(actual_main, unroll=1):
                    ci = Int32(lc_swa)
                    buf = ci & Int32(1)
                    cons_phase = (ci >> Int32(1)) & Int32(1)
                    _run_prefill_tile_h24_v2(
                        ci == Int32(0),
                        mbar_base + buf,
                        mbar_base + Int32(5) + buf,
                        cons_phase,
                        kv_addr + buf * kv_buf_swa,
                        tag_addr + buf * tag_buf,
                        q_addr,
                        reduce_addr,
                        sm_p_addr,
                        sm_p2_addr,
                        acc0_frag,
                        acc1_frag,
                        gmax0_frag,
                        gmax1_frag,
                        gsum0_frag,
                        gsum1_frag,
                        sm_scale_log2,
                        latent_scale,
                        warp_first_cand,
                        warp_id,
                        lane,
                        known_swa=True,
                        contig_pv=self.contig_pv,
                        predeq_pv=self.predeq_pv,
                    )
                if cutlass.const_expr(has_extra):
                    ex_stage = Int32(0)
                    ex_rp = Int32(0)
                    for lc_idx in cutlass.range(num_extra_tiles, unroll=1):
                        phys_s = ex_stage + idx_phys_offset
                        if phys_s >= Int32(3):
                            phys_s = phys_s - Int32(3)
                        _run_prefill_tile_h24_v2(
                            (actual_main + Int32(lc_idx)) == Int32(0),
                            mbar_base + Int32(2) + ex_stage,
                            mbar_base + Int32(7) + ex_stage,
                            ex_rp,
                            kv_addr + phys_s * kv_buf_extra,
                            tag_addr + phys_s * tag_buf,
                            q_addr,
                            reduce_addr,
                            sm_p_addr,
                            sm_p2_addr,
                            acc0_frag,
                            acc1_frag,
                            gmax0_frag,
                            gmax1_frag,
                            gsum0_frag,
                            gsum1_frag,
                            sm_scale_log2,
                            latent_scale,
                            warp_first_cand,
                            warp_id,
                            lane,
                            known_swa=False,
                            contig_pv=self.contig_pv,
                            predeq_pv=self.predeq_pv,
                        )
                        ex_stage = ex_stage + Int32(1)
                        if ex_stage == Int32(3):
                            ex_stage = Int32(0)
                            ex_rp = ex_rp ^ Int32(1)

                final_sum0, final_sum1 = _s4_finalize_row_sum_prefill_v2(
                    [gsum0_frag[0], gsum0_frag[1]],
                    [gsum1_frag[0], Float32(0.0)],
                    reduce_g0 + Int32(REDUCE_WARP_SUM_OFF),
                    reduce_g1 + Int32(REDUCE_WARP_SUM_OFF),
                    warp_id,
                    lane,
                )
            else:
                for lc_swa in cutlass.range(actual_main, unroll=1):
                    ci = Int32(lc_swa)
                    buf = ci & Int32(1)
                    cons_phase = (ci >> Int32(1)) & Int32(1)
                    _run_prefill_tile_h24(
                        ci == Int32(0),
                        buf,
                        cons_phase,
                        kv_addr + buf * kv_buf_swa,
                        tag_addr + buf * tag_buf,
                        mbar_base,
                        q_addr,
                        reduce_addr,
                        sm_p_addr,
                        sm_p2_addr,
                        acc0_frag,
                        acc1_frag,
                        gmax0_frag,
                        gmax1_frag,
                        gsum0_frag,
                        gsum1_frag,
                        sm_scale_log2,
                        latent_scale,
                        warp_first_cand,
                        warp_id,
                        lane,
                        known_swa=True,
                    )
                if cutlass.const_expr(has_extra):
                    ex_stage = Int32(0)
                    ex_rp = Int32(0)
                    for lc_idx in cutlass.range(num_extra_tiles, unroll=1):
                        init_p = Int32(0)
                        if ex_stage == Int32(0):
                            init_p = init_p0
                        elif ex_stage == Int32(1):
                            init_p = init_p1
                        cons_phase = init_p ^ ex_rp
                        _run_prefill_tile_h24(
                            (actual_main + Int32(lc_idx)) == Int32(0),
                            ex_stage,
                            cons_phase,
                            kv_addr + ex_stage * kv_buf_extra,
                            tag_addr + ex_stage * tag_buf,
                            mbar_base,
                            q_addr,
                            reduce_addr,
                            sm_p_addr,
                            sm_p2_addr,
                            acc0_frag,
                            acc1_frag,
                            gmax0_frag,
                            gmax1_frag,
                            gsum0_frag,
                            gsum1_frag,
                            sm_scale_log2,
                            latent_scale,
                            warp_first_cand,
                            warp_id,
                            lane,
                            known_swa=False,
                        )
                        ex_stage = ex_stage + Int32(1)
                        if ex_stage == Int32(3):
                            ex_stage = Int32(0)
                            ex_rp = ex_rp ^ Int32(1)

                if is_empty_row:
                    gsum0_frag[0] = Float32(0.0)
                    gsum0_frag[1] = Float32(0.0)
                    gsum1_frag[0] = Float32(0.0)

                final_sum0, final_sum1 = s4_finalize_row_sum_h24(
                    [gsum0_frag[0], gsum0_frag[1]],
                    [gsum1_frag[0], Float32(0.0)],
                    reduce_g0 + Int32(REDUCE_WARP_SUM_OFF),
                    reduce_g1 + Int32(REDUCE_WARP_SUM_OFF),
                    warp_id,
                    lane,
                    tid,
                )

            # Hoist PDL launch_dependents BEFORE s7_epilogue_h24 so downstream Wo CTA startup overlaps O stores.
            if cutlass.const_expr(self.use_pdl and self.use_v2):
                cute.arch.griddepcontrol_launch_dependents()

            out_lse_row = cute.make_tensor(
                out_lse.iterator + token_idx.to(Int64) * Int64(self.out_lse_stride_row),
                cute.make_layout((HEADS,), stride=(self.out_lse_stride_head,)),
            )
            if cutlass.const_expr(fuse_mxfp8_wo):
                _s7_epilogue_mxfp8_wo_h24(
                    acc0_frag,
                    acc1_frag,
                    gmax0_frag[0],
                    gmax0_frag[1],
                    gmax1_frag[0],
                    final_sum0[0],
                    final_sum0[1],
                    final_sum1[0],
                    out_lse_row,
                    positions,
                    cos_sin_cache,
                    mxfp8_values,
                    mxfp8_scale_rows,
                    mxfp8_scale_phys,
                    attn_sink,
                    token_idx,
                    mxfp8_tokens,
                    mxfp8_m_tiles,
                    warp_id,
                    lane,
                    tid,
                    kv_addr,
                    has_attn_sink=self.has_sink,
                    heads_per_group=self.mxfp8_heads_per_group,
                    cos_sin_stride=self.mxfp8_cos_sin_stride,
                    contig_pv=self.use_v2 and self.contig_pv,
                    write_scale_rows=self.mxfp8_write_scale_rows,
                )
            else:
                coalesced = cutlass.const_expr(
                    self.output_stride_dim == 1
                    and self.output_stride_head == t.d_v
                    and self.output_stride_row % 8 == 0
                )
                out_o = cute.make_tensor(
                    output.iterator
                    + token_idx.to(Int64) * Int64(self.output_stride_row),
                    cute.make_layout(
                        (HEADS, t.d_v),
                        stride=(self.output_stride_head, self.output_stride_dim),
                    ),
                )
                if cutlass.const_expr(self.use_v2 and self.contig_pv):
                    _s7_epilogue_h24_contig(
                        acc0_frag,
                        acc1_frag,
                        gmax0_frag[0],
                        gmax0_frag[1],
                        gmax1_frag[0],
                        final_sum0[0],
                        final_sum0[1],
                        final_sum1[0],
                        out_o,
                        out_lse_row,
                        warp_id,
                        lane,
                        tid,
                        kv_addr,
                        out_stride_head=self.output_stride_head,
                        epilogue_mode=EPILOGUE_FINAL_BF16,
                        has_attn_sink=self.has_sink,
                        attn_sink=attn_sink,
                        fast_rcp=True,
                        coalesced_output=coalesced,
                        streaming_output=True,
                        contig_pv=True,
                    )
                else:
                    s7_epilogue_h24(
                        acc0_frag,
                        acc1_frag,
                        gmax0_frag[0],
                        gmax0_frag[1],
                        gmax1_frag[0],
                        final_sum0[0],
                        final_sum0[1],
                        final_sum1[0],
                        out_o,
                        out_lse_row,
                        warp_id,
                        lane,
                        tid,
                        kv_addr,
                        out_stride_head=self.output_stride_head,
                        epilogue_mode=EPILOGUE_FINAL_BF16,
                        has_attn_sink=self.has_sink,
                        attn_sink=attn_sink,
                        fast_rcp=True,
                        coalesced_output=coalesced,
                        streaming_output=True,
                    )
            if cutlass.const_expr(self.use_pdl and not self.use_v2):
                cute.arch.griddepcontrol_launch_dependents()


class H24PrefillMxfp8Kernel:
    """Wave 30.8 PF30.8-3D single-pass 24-head prefill writing fused inv-RoPE MXFP8 TDG output."""

    def __init__(
        self,
        traits,
        page_block_size,
        num_tiles,
        *,
        q_stride,
        indices_stride0,
        out_lse_stride,
        mxfp8_heads_per_group,
        inv_rope_angles_stride0=64,
        has_sink=False,
        topk=0,
        has_extra=False,
        pbs_extra=64,
        num_main_tiles=0,
        extra_topk=0,
        extra_indices_stride0=0,
        angles_stride0=64,
        split_angles=True,
        use_pdl=False,
        contig_pv=True,
        predeq_pv=False,
    ):
        check_traits(traits)
        self.traits = traits
        self.page_block_size = int(page_block_size)
        self.num_tiles = int(num_tiles)
        self.q_stride_row, self.q_stride_head, self.q_stride_dim = (
            int(v) for v in q_stride
        )
        self.indices_stride_row = int(indices_stride0)
        self.out_lse_stride_row, self.out_lse_stride_head = (
            int(v) for v in out_lse_stride
        )
        self.mxfp8_heads_per_group = int(mxfp8_heads_per_group)
        if self.mxfp8_heads_per_group <= 0 or HEADS % self.mxfp8_heads_per_group != 0:
            raise ValueError(
                f"H24 prefill MXFP8 requires mxfp8_heads_per_group dividing {HEADS}, got {mxfp8_heads_per_group}"
            )
        self.inv_rope_angles_stride_row = int(inv_rope_angles_stride0)
        self.has_sink = bool(has_sink)
        self.topk = int(topk) if topk > 0 else int(num_tiles) * CAND_WINDOW
        self.has_extra = bool(has_extra)
        self.pbs_extra = int(pbs_extra)
        self.num_main_tiles = int(num_main_tiles)
        self.extra_topk = int(extra_topk)
        self.extra_indices_stride_row = int(extra_indices_stride0)
        self.angles_stride_row = int(angles_stride0)
        self.split_angles = bool(split_angles)
        self.use_pdl = bool(use_pdl)
        self.contig_pv = bool(contig_pv)
        self.predeq_pv = bool(predeq_pv and contig_pv)

    @cute.jit
    def call_single(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_single(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            out_mxfp8_values,
            out_mxfp8_scale_mma,
            inv_rope_angles,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            m_tiles,
            values_stride_t,
            values_stride_g,
        ).launch(
            grid=(num_tokens, 1, 1),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_single_rope(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        angles: cute.Tensor,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_single_rope(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            out_mxfp8_values,
            out_mxfp8_scale_mma,
            inv_rope_angles,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            angles,
            m_tiles,
            values_stride_t,
            values_stride_g,
        ).launch(
            grid=(num_tokens, 1, 1),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_dual(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_dual(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            out_mxfp8_values,
            out_mxfp8_scale_mma,
            inv_rope_angles,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            stride_extra_kv_block,
            m_tiles,
            values_stride_t,
            values_stride_g,
        ).launch(
            grid=(num_tokens, 1, 1),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_dual_rope(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        angles: cute.Tensor,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_dual_rope(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            out_mxfp8_values,
            out_mxfp8_scale_mma,
            inv_rope_angles,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            stride_extra_kv_block,
            angles,
            m_tiles,
            values_stride_t,
            values_stride_g,
        ).launch(
            grid=(num_tokens, 1, 1),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel_single(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
    ):
        self._mxfp8_kernel_body(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            out_mxfp8_values,
            out_mxfp8_scale_mma,
            inv_rope_angles,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            kv_cache_u8,
            indices,
            topk_length,
            stride_kv_block,
            inv_rope_angles,
            m_tiles,
            values_stride_t,
            values_stride_g,
            has_extra=False,
            fuse_rope=False,
        )

    @cute.kernel
    def kernel_single_rope(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        angles: cute.Tensor,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
    ):
        self._mxfp8_kernel_body(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            out_mxfp8_values,
            out_mxfp8_scale_mma,
            inv_rope_angles,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            kv_cache_u8,
            indices,
            topk_length,
            stride_kv_block,
            angles,
            m_tiles,
            values_stride_t,
            values_stride_g,
            has_extra=False,
            fuse_rope=True,
        )

    @cute.kernel
    def kernel_dual(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
    ):
        self._mxfp8_kernel_body(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            out_mxfp8_values,
            out_mxfp8_scale_mma,
            inv_rope_angles,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            stride_extra_kv_block,
            inv_rope_angles,
            m_tiles,
            values_stride_t,
            values_stride_g,
            has_extra=True,
            fuse_rope=False,
        )

    @cute.kernel
    def kernel_dual_rope(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        angles: cute.Tensor,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
    ):
        self._mxfp8_kernel_body(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            out_mxfp8_values,
            out_mxfp8_scale_mma,
            inv_rope_angles,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            stride_extra_kv_block,
            angles,
            m_tiles,
            values_stride_t,
            values_stride_g,
            has_extra=True,
            fuse_rope=True,
        )

    @cute.jit
    def _mxfp8_kernel_body(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        angles: cute.Tensor,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
        *,
        has_extra: cutlass.Constexpr,
        fuse_rope: cutlass.Constexpr,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        lane = cute.arch.lane_idx()
        warp_id = tid >> Int32(5)
        token_idx = Int32(cute.arch.block_idx()[0])

        smem = cutlass_utils.SmemAllocator()
        st = smem.allocate(prefill_storage_cls())
        q_addr = shared_ptr_to_u32(st.q.data_ptr())
        kv_addr = shared_ptr_to_u32(st.kv.data_ptr())
        tag_addr = shared_ptr_to_u32(st.tag.data_ptr())
        reduce_addr = shared_ptr_to_u32(st.reduce.data_ptr())
        reduce_g0 = reduce_addr
        reduce_g1 = reduce_addr + Int32(REDUCE_GROUP_BYTES)
        sm_p_addr = shared_ptr_to_u32(st.sm_p.data_ptr())
        sm_p2_addr = shared_ptr_to_u32(st.sm_p2.data_ptr())
        mbar_base = st.mbar.data_ptr()
        kv_buf_swa = Int32(BI * KV_SMEM_STRIDE)
        kv_buf_extra = Int32(BI * KV_SMEM_STRIDE_NVFP4)
        tag_buf = Int32(BI * 4)
        is_io = warp_id >= Int32(MATH_THREADS // 32)

        if tid == Int32(0):
            for s in cutlass.range_constexpr(5):
                cute.arch.mbarrier_init(mbar_base + s, Int32(IO_THREADS // 32))
                cute.arch.mbarrier_init(
                    mbar_base + Int32(5) + s, Int32(MATH_THREADS // 32)
                )
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        section_len = Int32(topk_length[token_idx])
        if section_len < Int32(0):
            section_len = Int32(0)
        if section_len > Int32(self.topk):
            section_len = Int32(self.topk)
        is_empty_row = section_len == Int32(0)
        actual_tiles = (section_len + Int32(CAND_WINDOW - 1)) // Int32(CAND_WINDOW)

        num_main_tiles = Int32(self.num_main_tiles)
        actual_main = actual_tiles
        if cutlass.const_expr(has_extra):
            if actual_main > num_main_tiles:
                actual_main = num_main_tiles
            extra_section_len = Int32(extra_topk_length[token_idx])
            if extra_section_len < Int32(0):
                extra_section_len = Int32(0)
            if extra_section_len > Int32(self.extra_topk):
                extra_section_len = Int32(self.extra_topk)
            is_empty_row = is_empty_row and (extra_section_len == Int32(0))
            num_extra_tiles = (extra_section_len + Int32(CAND_WINDOW - 1)) // Int32(
                CAND_WINDOW
            )
        else:
            extra_section_len = section_len
            num_extra_tiles = Int32(0)

        if is_empty_row:
            _s7_empty_row_mxfp8_h24(
                out_mxfp8_values,
                out_mxfp8_scale_mma,
                out_lse,
                attn_sink,
                token_idx,
                m_tiles,
                values_stride_t,
                values_stride_g,
                warp_id,
                lane,
                tid,
                has_attn_sink=self.has_sink,
                heads_per_group=self.mxfp8_heads_per_group,
            )
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            _exit_thread()

        idx_phys_offset = Int32(0)
        if cutlass.const_expr(has_extra):
            if actual_main > Int32(0):
                last_swa_buf = (actual_main - Int32(1)) & Int32(1)
                if last_swa_buf == Int32(0):
                    idx_phys_offset = Int32(2)

        topk_row = cute.make_tensor(
            indices.iterator + token_idx.to(Int64) * Int64(self.indices_stride_row),
            cute.make_layout(self.topk),
        )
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
                (HEADS, D_NOPE), stride=(self.q_stride_head, self.q_stride_dim)
            ),
        )
        warp_first_cand = warp_id * Int32(8)

        if is_io:
            io_lane = tid - Int32(MATH_THREADS)
            empty_bar = mbar_base + Int32(5)
            for lc_swa in cutlass.range(actual_main, unroll=1):
                ci = Int32(lc_swa)
                buf = ci & Int32(1)
                prod_phase = ((ci >> Int32(1)) & Int32(1)) ^ Int32(1)
                cute.arch.mbarrier_wait(empty_bar + buf, phase=prod_phase)
                g_start = ci * Int32(CAND_WINDOW)
                g_end = g_start + Int32(CAND_WINDOW)
                if g_end > section_len:
                    g_end = section_len
                _io_issue_gather_dsv41_prefill(
                    kv_cache_u8,
                    topk_row,
                    kv_addr + buf * kv_buf_swa,
                    tag_addr + buf * tag_buf,
                    mbar_base + buf,
                    g_start,
                    g_end,
                    stride_kv_block,
                    io_lane,
                    page_block_size=self.page_block_size,
                    dsv41_swa=True,
                )
            if cutlass.const_expr(has_extra):
                if num_extra_tiles > Int32(0):
                    if actual_main > Int32(1):
                        prev_swa = actual_main - Int32(2)
                        prev_buf = prev_swa & Int32(1)
                        prev_phase = (prev_swa >> Int32(1)) & Int32(1)
                        cute.arch.mbarrier_wait(empty_bar + prev_buf, phase=prev_phase)
                    g_end0 = Int32(CAND_WINDOW)
                    if g_end0 > extra_section_len:
                        g_end0 = extra_section_len
                    _io_issue_gather_dsv41_prefill(
                        extra_kv_cache_u8,
                        extra_row,
                        kv_addr + idx_phys_offset * kv_buf_extra,
                        tag_addr + idx_phys_offset * tag_buf,
                        mbar_base + Int32(2),
                        Int32(0),
                        g_end0,
                        stride_extra_kv_block,
                        io_lane,
                        page_block_size=self.pbs_extra,
                        dsv41_swa=False,
                    )
                    if num_extra_tiles > Int32(1):
                        if actual_main > Int32(0):
                            last_swa = actual_main - Int32(1)
                            last_buf = last_swa & Int32(1)
                            last_phase = (last_swa >> Int32(1)) & Int32(1)
                            cute.arch.mbarrier_wait(
                                empty_bar + last_buf, phase=last_phase
                            )
                        ex_stage = Int32(1)
                        ex_rp = Int32(0)
                        for lc_idx in cutlass.range(
                            num_extra_tiles - Int32(1), unroll=1
                        ):
                            cis = Int32(lc_idx) + Int32(1)
                            prod_phase = ex_rp ^ Int32(1)
                            cute.arch.mbarrier_wait(
                                empty_bar + Int32(2) + ex_stage, phase=prod_phase
                            )
                            phys_s = ex_stage + idx_phys_offset
                            if phys_s >= Int32(3):
                                phys_s = phys_s - Int32(3)
                            g_start = cis * Int32(CAND_WINDOW)
                            g_end = g_start + Int32(CAND_WINDOW)
                            if g_end > extra_section_len:
                                g_end = extra_section_len
                            _io_issue_gather_dsv41_prefill(
                                extra_kv_cache_u8,
                                extra_row,
                                kv_addr + phys_s * kv_buf_extra,
                                tag_addr + phys_s * tag_buf,
                                mbar_base + Int32(2) + ex_stage,
                                g_start,
                                g_end,
                                stride_extra_kv_block,
                                io_lane,
                                page_block_size=self.pbs_extra,
                                dsv41_swa=False,
                            )
                            ex_stage = ex_stage + Int32(1)
                            if ex_stage == Int32(3):
                                ex_stage = Int32(0)
                                ex_rp = ex_rp ^ Int32(1)
        else:
            if cutlass.const_expr(fuse_rope):
                angles_row = cute.make_tensor(
                    angles.iterator
                    + token_idx.to(Int64) * Int64(self.angles_stride_row),
                    cute.make_layout(64),
                )
                s0_load_q24(
                    q_token,
                    q_addr,
                    tid,
                    angles_row,
                    fuse_rope=True,
                    split_angles=self.split_angles,
                    streaming_q=True,
                    coherent_loads=self.use_pdl,
                )
            else:
                s0_load_q24(
                    q_token,
                    q_addr,
                    tid,
                    streaming_q=True,
                    coherent_loads=self.use_pdl,
                )

            acc0_frag = cute.make_rmem_tensor(N_V_CHUNKS * 4, Float32)
            acc1_frag = cute.make_rmem_tensor(N_V_CHUNKS * 2, Float32)
            gmax0_frag = cute.make_rmem_tensor(2, Float32)
            gmax1_frag = cute.make_rmem_tensor(1, Float32)
            gsum0_frag = cute.make_rmem_tensor(2, Float32)
            gsum1_frag = cute.make_rmem_tensor(1, Float32)
            for k in cutlass.range_constexpr(N_V_CHUNKS * 4):
                acc0_frag[k] = Float32(0.0)
            for k in cutlass.range_constexpr(N_V_CHUNKS * 2):
                acc1_frag[k] = Float32(0.0)
            gmax0_frag[0] = Float32(-1e30)
            gmax0_frag[1] = Float32(-1e30)
            gmax1_frag[0] = Float32(-1e30)
            gsum0_frag[0] = Float32(0.0)
            gsum0_frag[1] = Float32(0.0)
            gsum1_frag[0] = Float32(0.0)

            for lc_swa in cutlass.range(actual_main, unroll=1):
                ci = Int32(lc_swa)
                buf = ci & Int32(1)
                cons_phase = (ci >> Int32(1)) & Int32(1)
                _run_prefill_tile_h24_v2(
                    ci == Int32(0),
                    mbar_base + buf,
                    mbar_base + Int32(5) + buf,
                    cons_phase,
                    kv_addr + buf * kv_buf_swa,
                    tag_addr + buf * tag_buf,
                    q_addr,
                    reduce_addr,
                    sm_p_addr,
                    sm_p2_addr,
                    acc0_frag,
                    acc1_frag,
                    gmax0_frag,
                    gmax1_frag,
                    gsum0_frag,
                    gsum1_frag,
                    sm_scale_log2,
                    latent_scale,
                    warp_first_cand,
                    warp_id,
                    lane,
                    known_swa=True,
                    contig_pv=self.contig_pv,
                    predeq_pv=self.predeq_pv,
                )
            if cutlass.const_expr(has_extra):
                ex_stage = Int32(0)
                ex_rp = Int32(0)
                for lc_idx in cutlass.range(num_extra_tiles, unroll=1):
                    phys_s = ex_stage + idx_phys_offset
                    if phys_s >= Int32(3):
                        phys_s = phys_s - Int32(3)
                    _run_prefill_tile_h24_v2(
                        (actual_main + Int32(lc_idx)) == Int32(0),
                        mbar_base + Int32(2) + ex_stage,
                        mbar_base + Int32(7) + ex_stage,
                        ex_rp,
                        kv_addr + phys_s * kv_buf_extra,
                        tag_addr + phys_s * tag_buf,
                        q_addr,
                        reduce_addr,
                        sm_p_addr,
                        sm_p2_addr,
                        acc0_frag,
                        acc1_frag,
                        gmax0_frag,
                        gmax1_frag,
                        gsum0_frag,
                        gsum1_frag,
                        sm_scale_log2,
                        latent_scale,
                        warp_first_cand,
                        warp_id,
                        lane,
                        known_swa=False,
                        contig_pv=self.contig_pv,
                        predeq_pv=self.predeq_pv,
                    )
                    ex_stage = ex_stage + Int32(1)
                    if ex_stage == Int32(3):
                        ex_stage = Int32(0)
                        ex_rp = ex_rp ^ Int32(1)

            final_sum0, final_sum1 = _s4_finalize_row_sum_prefill_v2(
                [gsum0_frag[0], gsum0_frag[1]],
                [gsum1_frag[0], Float32(0.0)],
                reduce_g0 + Int32(REDUCE_WARP_SUM_OFF),
                reduce_g1 + Int32(REDUCE_WARP_SUM_OFF),
                warp_id,
                lane,
            )

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

            inv_angles_row = cute.make_tensor(
                inv_rope_angles.iterator
                + token_idx.to(Int64) * Int64(self.inv_rope_angles_stride_row),
                cute.make_layout(64),
            )
            out_lse_row = cute.make_tensor(
                out_lse.iterator + token_idx.to(Int64) * Int64(self.out_lse_stride_row),
                cute.make_layout((HEADS,), stride=(self.out_lse_stride_head,)),
            )
            _s7_epilogue_mxfp8_inv_rope_h24(
                acc0_frag,
                acc1_frag,
                gmax0_frag[0],
                gmax0_frag[1],
                gmax1_frag[0],
                final_sum0[0],
                final_sum0[1],
                final_sum1[0],
                out_mxfp8_values,
                out_mxfp8_scale_mma,
                inv_angles_row,
                out_lse_row,
                attn_sink,
                token_idx,
                m_tiles,
                values_stride_t,
                values_stride_g,
                warp_id,
                lane,
                kv_addr,
                has_attn_sink=self.has_sink,
                heads_per_group=self.mxfp8_heads_per_group,
                contig_pv=self.contig_pv,
                coherent_loads=self.use_pdl,
            )


class H24PrefillSplitKernel:
    """Wave 30.8 PF30.8-3D split-KV (2 <= S <= 10) 24-head prefill with last-CTA-wins fused merge.

    Supports both BF16 output and fused inv-RoPE MXFP8 TDG output directly in the winning CTA's
    register-direct merge epilogue, with zero-atomic empty-row fast exit for ragged prefill128/suffix128.
    """

    def __init__(
        self,
        traits,
        page_block_size,
        num_tiles,
        num_splits,
        split_bounds,
        *,
        q_stride,
        indices_stride0,
        output_stride,
        out_lse_stride,
        mid_out_stride,
        mid_lse_stride,
        has_sink=False,
        topk=0,
        has_extra=False,
        pbs_extra=64,
        num_main_tiles=0,
        extra_topk=0,
        extra_indices_stride0=0,
        angles_stride0=64,
        split_angles=True,
        fuse_mxfp8_out=False,
        mxfp8_heads_per_group=8,
        inv_rope_angles_stride0=64,
        use_pdl=False,
        contig_pv=True,
        predeq_pv=False,
        adaptive_s1=False,
        adaptive_s1_min_live=48,
    ):
        check_traits(traits)
        self.traits = traits
        self.page_block_size = int(page_block_size)
        self.num_tiles = int(num_tiles)
        self.num_splits = int(num_splits)
        if not (2 <= self.num_splits <= FUSED_MERGE_MAX_SPLITS):
            raise ValueError(
                f"H24PrefillSplitKernel requires 2 <= num_splits <= {FUSED_MERGE_MAX_SPLITS}, got {self.num_splits}"
            )
        self.split_bounds = tuple((int(a), int(b)) for a, b in split_bounds)
        if len(self.split_bounds) != self.num_splits:
            raise ValueError(
                f"H24PrefillSplitKernel split_bounds length {len(self.split_bounds)} != num_splits {self.num_splits}"
            )
        self.q_stride_row, self.q_stride_head, self.q_stride_dim = (
            int(v) for v in q_stride
        )
        self.indices_stride_row = int(indices_stride0)
        self.output_stride_row, self.output_stride_head, self.output_stride_dim = (
            int(v) for v in output_stride
        )
        self.out_lse_stride_row, self.out_lse_stride_head = (
            int(v) for v in out_lse_stride
        )
        (
            self.mid_out_stride_row,
            self.mid_out_stride_head,
            self.mid_out_stride_split,
            self.mid_out_stride_dim,
        ) = (int(v) for v in mid_out_stride)
        self.mid_lse_stride_row, self.mid_lse_stride_head, self.mid_lse_stride_split = (
            int(v) for v in mid_lse_stride
        )
        self.has_sink = bool(has_sink)
        self.topk = int(topk) if topk > 0 else int(num_tiles) * CAND_WINDOW
        self.has_extra = bool(has_extra)
        self.pbs_extra = int(pbs_extra)
        self.num_main_tiles = int(num_main_tiles)
        self.extra_topk = int(extra_topk)
        self.extra_indices_stride_row = int(extra_indices_stride0)
        self.angles_stride_row = int(angles_stride0)
        self.split_angles = bool(split_angles)
        self.fuse_mxfp8_out = bool(fuse_mxfp8_out)
        self.mxfp8_heads_per_group = int(mxfp8_heads_per_group)
        if self.fuse_mxfp8_out and (
            self.mxfp8_heads_per_group <= 0 or HEADS % self.mxfp8_heads_per_group != 0
        ):
            raise ValueError(
                f"H24PrefillSplitKernel MXFP8 requires heads_per_group dividing {HEADS}, got {mxfp8_heads_per_group}"
            )
        self.inv_rope_angles_stride_row = int(inv_rope_angles_stride0)
        self.use_pdl = bool(use_pdl)
        self.contig_pv = bool(contig_pv)
        self.predeq_pv = bool(predeq_pv and contig_pv)
        self.adaptive_s1 = bool(adaptive_s1)
        self.adaptive_s1_min_live = max(1, int(adaptive_s1_min_live))

    @cute.jit
    def call_single(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        out_lse: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        split_arrive: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_single(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            output,
            out_lse,
            mid_out,
            mid_lse,
            split_arrive,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
        ).launch(
            grid=(num_tokens, 1, self.num_splits),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_single_rope(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        out_lse: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        split_arrive: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        angles: cute.Tensor,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_single_rope(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            output,
            out_lse,
            mid_out,
            mid_lse,
            split_arrive,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            angles,
        ).launch(
            grid=(num_tokens, 1, self.num_splits),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_dual(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        out_lse: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        split_arrive: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_dual(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            output,
            out_lse,
            mid_out,
            mid_lse,
            split_arrive,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            stride_extra_kv_block,
        ).launch(
            grid=(num_tokens, 1, self.num_splits),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_dual_rope(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        out_lse: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        split_arrive: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        angles: cute.Tensor,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_dual_rope(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            output,
            out_lse,
            mid_out,
            mid_lse,
            split_arrive,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            stride_extra_kv_block,
            angles,
        ).launch(
            grid=(num_tokens, 1, self.num_splits),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_single_mxfp8(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        out_lse: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        split_arrive: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_single_mxfp8(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            out_mxfp8_values,
            out_mxfp8_scale_mma,
            inv_rope_angles,
            out_lse,
            mid_out,
            mid_lse,
            split_arrive,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            m_tiles,
            values_stride_t,
            values_stride_g,
        ).launch(
            grid=(num_tokens, 1, self.num_splits),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_single_rope_mxfp8(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        out_lse: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        split_arrive: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        angles: cute.Tensor,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_single_rope_mxfp8(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            out_mxfp8_values,
            out_mxfp8_scale_mma,
            inv_rope_angles,
            out_lse,
            mid_out,
            mid_lse,
            split_arrive,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            angles,
            m_tiles,
            values_stride_t,
            values_stride_g,
        ).launch(
            grid=(num_tokens, 1, self.num_splits),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_dual_mxfp8(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        out_lse: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        split_arrive: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_dual_mxfp8(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            out_mxfp8_values,
            out_mxfp8_scale_mma,
            inv_rope_angles,
            out_lse,
            mid_out,
            mid_lse,
            split_arrive,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            stride_extra_kv_block,
            m_tiles,
            values_stride_t,
            values_stride_g,
        ).launch(
            grid=(num_tokens, 1, self.num_splits),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_dual_rope_mxfp8(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        out_lse: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        split_arrive: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        angles: cute.Tensor,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
        num_tokens: Int32,
        stream,
    ):
        self.kernel_dual_rope_mxfp8(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            out_mxfp8_values,
            out_mxfp8_scale_mma,
            inv_rope_angles,
            out_lse,
            mid_out,
            mid_lse,
            split_arrive,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            stride_extra_kv_block,
            angles,
            m_tiles,
            values_stride_t,
            values_stride_g,
        ).launch(
            grid=(num_tokens, 1, self.num_splits),
            block=[BLOCK_THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel_single(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        out_lse: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        split_arrive: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
    ):
        self._split_kernel_body(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            output,
            out_lse,
            kv_cache_u8,
            kv_cache_u8,
            out_lse,
            mid_out,
            mid_lse,
            split_arrive,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            kv_cache_u8,
            indices,
            topk_length,
            stride_kv_block,
            out_lse,
            Int32(0),
            Int64(0),
            Int64(0),
            has_extra=False,
            fuse_rope=False,
            fuse_mxfp8_out=False,
        )

    @cute.kernel
    def kernel_single_rope(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        out_lse: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        split_arrive: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        angles: cute.Tensor,
    ):
        self._split_kernel_body(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            output,
            out_lse,
            kv_cache_u8,
            kv_cache_u8,
            angles,
            mid_out,
            mid_lse,
            split_arrive,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            kv_cache_u8,
            indices,
            topk_length,
            stride_kv_block,
            angles,
            Int32(0),
            Int64(0),
            Int64(0),
            has_extra=False,
            fuse_rope=True,
            fuse_mxfp8_out=False,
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
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        split_arrive: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
    ):
        self._split_kernel_body(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            output,
            out_lse,
            kv_cache_u8,
            kv_cache_u8,
            out_lse,
            mid_out,
            mid_lse,
            split_arrive,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            stride_extra_kv_block,
            out_lse,
            Int32(0),
            Int64(0),
            Int64(0),
            has_extra=True,
            fuse_rope=False,
            fuse_mxfp8_out=False,
        )

    @cute.kernel
    def kernel_dual_rope(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        out_lse: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        split_arrive: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        angles: cute.Tensor,
    ):
        self._split_kernel_body(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            output,
            out_lse,
            kv_cache_u8,
            kv_cache_u8,
            angles,
            mid_out,
            mid_lse,
            split_arrive,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            stride_extra_kv_block,
            angles,
            Int32(0),
            Int64(0),
            Int64(0),
            has_extra=True,
            fuse_rope=True,
            fuse_mxfp8_out=False,
        )

    @cute.kernel
    def kernel_single_mxfp8(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        out_lse: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        split_arrive: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
    ):
        self._split_kernel_body(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            q_all,
            out_lse,
            out_mxfp8_values,
            out_mxfp8_scale_mma,
            inv_rope_angles,
            mid_out,
            mid_lse,
            split_arrive,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            kv_cache_u8,
            indices,
            topk_length,
            stride_kv_block,
            inv_rope_angles,
            m_tiles,
            values_stride_t,
            values_stride_g,
            has_extra=False,
            fuse_rope=False,
            fuse_mxfp8_out=True,
        )

    @cute.kernel
    def kernel_single_rope_mxfp8(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        out_lse: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        split_arrive: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        angles: cute.Tensor,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
    ):
        self._split_kernel_body(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            q_all,
            out_lse,
            out_mxfp8_values,
            out_mxfp8_scale_mma,
            inv_rope_angles,
            mid_out,
            mid_lse,
            split_arrive,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            kv_cache_u8,
            indices,
            topk_length,
            stride_kv_block,
            angles,
            m_tiles,
            values_stride_t,
            values_stride_g,
            has_extra=False,
            fuse_rope=True,
            fuse_mxfp8_out=True,
        )

    @cute.kernel
    def kernel_dual_mxfp8(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        out_lse: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        split_arrive: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
    ):
        self._split_kernel_body(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            q_all,
            out_lse,
            out_mxfp8_values,
            out_mxfp8_scale_mma,
            inv_rope_angles,
            mid_out,
            mid_lse,
            split_arrive,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            stride_extra_kv_block,
            inv_rope_angles,
            m_tiles,
            values_stride_t,
            values_stride_g,
            has_extra=True,
            fuse_rope=False,
            fuse_mxfp8_out=True,
        )

    @cute.kernel
    def kernel_dual_rope_mxfp8(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        out_lse: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        split_arrive: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        angles: cute.Tensor,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
    ):
        self._split_kernel_body(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            q_all,
            out_lse,
            out_mxfp8_values,
            out_mxfp8_scale_mma,
            inv_rope_angles,
            mid_out,
            mid_lse,
            split_arrive,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            stride_extra_kv_block,
            angles,
            m_tiles,
            values_stride_t,
            values_stride_g,
            has_extra=True,
            fuse_rope=True,
            fuse_mxfp8_out=True,
        )

    @cute.jit
    def _split_kernel_body(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        out_lse: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        split_arrive: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        angles: cute.Tensor,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
        *,
        has_extra: cutlass.Constexpr,
        fuse_rope: cutlass.Constexpr,
        fuse_mxfp8_out: cutlass.Constexpr,
    ):
        t = self.traits
        tid = Int32(cute.arch.thread_idx()[0])
        lane = cute.arch.lane_idx()
        warp_id = tid >> Int32(5)
        token_idx = Int32(cute.arch.block_idx()[0])
        split_idx = Int32(cute.arch.block_idx()[2])

        smem = cutlass_utils.SmemAllocator()
        st = smem.allocate(prefill_storage_cls())
        q_addr = shared_ptr_to_u32(st.q.data_ptr())
        kv_addr = shared_ptr_to_u32(st.kv.data_ptr())
        tag_addr = shared_ptr_to_u32(st.tag.data_ptr())
        reduce_addr = shared_ptr_to_u32(st.reduce.data_ptr())
        reduce_g0 = reduce_addr
        reduce_g1 = reduce_addr + Int32(REDUCE_GROUP_BYTES)
        sm_p_addr = shared_ptr_to_u32(st.sm_p.data_ptr())
        sm_p2_addr = shared_ptr_to_u32(st.sm_p2.data_ptr())
        mbar_base = st.mbar.data_ptr()
        kv_buf_swa = Int32(BI * KV_SMEM_STRIDE)
        kv_buf_extra = Int32(BI * KV_SMEM_STRIDE_NVFP4)
        tag_buf = Int32(BI * 4)
        is_io = warp_id >= Int32(MATH_THREADS // 32)

        if tid == Int32(0):
            for s in cutlass.range_constexpr(5):
                cute.arch.mbarrier_init(mbar_base + s, Int32(IO_THREADS // 32))
                cute.arch.mbarrier_init(
                    mbar_base + Int32(5) + s, Int32(MATH_THREADS // 32)
                )
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        use_s1_fast = cutlass.Boolean(False)
        if cutlass.const_expr(self.adaptive_s1):
            num_tokens = Int32(cute.arch.grid_dim()[0])
            live_cnt_warp = Int32(0)
            if tid < Int32(128):
                base_r = Int32(0)
                while base_r < num_tokens:
                    r_scan = base_r + tid
                    row_live = cutlass.Boolean(False)
                    if r_scan < num_tokens:
                        row_live = Int32(topk_length[r_scan]) > Int32(0)
                        if cutlass.const_expr(has_extra):
                            row_live = row_live or (
                                Int32(extra_topk_length[r_scan]) > Int32(0)
                            )
                    live_cnt_warp = live_cnt_warp + Int32(
                        cute.arch.popc(cute.arch.vote_ballot_sync(row_live))
                    )
                    base_r = base_r + Int32(128)
                if lane == Int32(0):
                    st_shared_u32(
                        reduce_addr + warp_id * Int32(4), live_cnt_warp.to(Uint32)
                    )
            cute.arch.barrier()
            live_rows = (
                ld_shared_u32(reduce_addr).to(Int32)
                + ld_shared_u32(reduce_addr + Int32(4)).to(Int32)
                + ld_shared_u32(reduce_addr + Int32(8)).to(Int32)
                + ld_shared_u32(reduce_addr + Int32(12)).to(Int32)
            )
            use_s1_fast = live_rows >= Int32(self.adaptive_s1_min_live)

        section_len = Int32(topk_length[token_idx])
        if section_len < Int32(0):
            section_len = Int32(0)
        if section_len > Int32(self.topk):
            section_len = Int32(self.topk)
        is_empty_row = section_len == Int32(0)
        main_valid_tiles = (section_len + Int32(CAND_WINDOW - 1)) // Int32(CAND_WINDOW)

        num_main_tiles = Int32(self.num_main_tiles)
        if cutlass.const_expr(has_extra):
            if main_valid_tiles > num_main_tiles:
                main_valid_tiles = num_main_tiles
            extra_section_len = Int32(extra_topk_length[token_idx])
            if extra_section_len < Int32(0):
                extra_section_len = Int32(0)
            if extra_section_len > Int32(self.extra_topk):
                extra_section_len = Int32(self.extra_topk)
            is_empty_row = is_empty_row and (extra_section_len == Int32(0))
            extra_valid_tiles = (extra_section_len + Int32(CAND_WINDOW - 1)) // Int32(
                CAND_WINDOW
            )
        else:
            extra_section_len = Int32(0)
            extra_valid_tiles = Int32(0)

        # Zero-atomic empty-row fast exit: split 0 writes zero output + LSE; splits 1..S-1 exit immediately.
        if is_empty_row:
            if split_idx == Int32(0):
                if cutlass.const_expr(fuse_mxfp8_out):
                    _s7_empty_row_mxfp8_h24(
                        out_mxfp8_values,
                        out_mxfp8_scale_mma,
                        out_lse,
                        attn_sink,
                        token_idx,
                        m_tiles,
                        values_stride_t,
                        values_stride_g,
                        warp_id,
                        lane,
                        tid,
                        has_attn_sink=self.has_sink,
                        heads_per_group=self.mxfp8_heads_per_group,
                    )
                else:
                    if tid < Int32(MATH_THREADS):
                        if cutlass.const_expr(
                            self.output_stride_dim == 1
                            and self.output_stride_head % 8 == 0
                            and self.output_stride_row % 8 == 0
                        ):
                            row_base = token_idx.to(Int64) * Int64(
                                self.output_stride_row
                            )
                            for step in cutlass.range_constexpr(
                                (HEADS * (D_NOPE // 8)) // MATH_THREADS
                            ):
                                idx = Int32(step * MATH_THREADS) + tid
                                h = idx >> Int32(6)
                                d8 = (idx & Int32(63)) * Int32(8)
                                st_global_cs_v4_u32(
                                    get_ptr_as_int64(
                                        output,
                                        row_base
                                        + h.to(Int64) * Int64(self.output_stride_head)
                                        + d8.to(Int64),
                                    ),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                )
                        else:
                            zero_bf16 = cutlass.BFloat16(0.0)
                            for step in cutlass.range_constexpr(
                                (HEADS * (D_NOPE // 8)) // MATH_THREADS
                            ):
                                idx = Int32(step * MATH_THREADS) + tid
                                h = idx >> Int32(6)
                                d8 = (idx & Int32(63)) * Int32(8)
                                for off in cutlass.range_constexpr(8):
                                    output[token_idx, h, d8 + Int32(off)] = zero_bf16
                    if tid < Int32(HEADS):
                        if cutlass.const_expr(self.has_sink):
                            out_lse[token_idx, tid] = Float32(attn_sink[tid]) * Float32(
                                LOG2_E
                            )
                        else:
                            out_lse[token_idx, tid] = Float32(-Float32.inf)
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
            _exit_thread()

        split_first_tile = Int32(0)
        split_last_tile = Int32(0)
        if cutlass.const_expr(self.adaptive_s1):
            if use_s1_fast:
                if split_idx > Int32(0):
                    _exit_thread()
                split_first_tile = Int32(0)
                split_last_tile = Int32(self.num_tiles)
            else:
                for s_idx in cutlass.range_constexpr(len(self.split_bounds)):
                    if split_idx == Int32(s_idx):
                        split_first_tile = Int32(self.split_bounds[s_idx][0])
                        split_last_tile = Int32(self.split_bounds[s_idx][1])
        else:
            for s_idx in cutlass.range_constexpr(len(self.split_bounds)):
                if split_idx == Int32(s_idx):
                    split_first_tile = Int32(self.split_bounds[s_idx][0])
                    split_last_tile = Int32(self.split_bounds[s_idx][1])

        main_end = split_last_tile
        if main_end > main_valid_tiles:
            main_end = main_valid_tiles
        main_count = main_end - split_first_tile
        if main_count < Int32(0):
            main_count = Int32(0)

        extra_first = split_first_tile
        extra_count = Int32(0)
        if cutlass.const_expr(has_extra):
            if extra_first < num_main_tiles:
                extra_first = num_main_tiles
            extra_end = split_last_tile
            extra_valid_end = num_main_tiles + extra_valid_tiles
            if extra_end > extra_valid_end:
                extra_end = extra_valid_end
            extra_count = extra_end - extra_first
            if extra_count < Int32(0):
                extra_count = Int32(0)

        active_tiles = main_count + extra_count
        if active_tiles == Int32(0):
            if tid < Int32(HEADS):
                mid_lse[token_idx, tid, split_idx] = Float32(-Float32.inf)
        else:
            idx_phys_offset = Int32(0)
            if cutlass.const_expr(has_extra):
                if main_count > Int32(0):
                    last_swa_buf = (main_count - Int32(1)) & Int32(1)
                    if last_swa_buf == Int32(0):
                        idx_phys_offset = Int32(2)

            topk_row = cute.make_tensor(
                indices.iterator + token_idx.to(Int64) * Int64(self.indices_stride_row),
                cute.make_layout(self.topk),
            )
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
                    (HEADS, D_NOPE), stride=(self.q_stride_head, self.q_stride_dim)
                ),
            )
            warp_first_cand = warp_id * Int32(8)

            if is_io:
                io_lane = tid - Int32(MATH_THREADS)
                empty_bar = mbar_base + Int32(5)
                for lc_swa in cutlass.range(main_count, unroll=1):
                    active_i = Int32(lc_swa)
                    ci = split_first_tile + active_i
                    buf = active_i & Int32(1)
                    prod_phase = ((active_i >> Int32(1)) & Int32(1)) ^ Int32(1)
                    cute.arch.mbarrier_wait(empty_bar + buf, phase=prod_phase)
                    g_start = ci * Int32(CAND_WINDOW)
                    g_end = g_start + Int32(CAND_WINDOW)
                    if g_end > section_len:
                        g_end = section_len
                    _io_issue_gather_dsv41_prefill(
                        kv_cache_u8,
                        topk_row,
                        kv_addr + buf * kv_buf_swa,
                        tag_addr + buf * tag_buf,
                        mbar_base + buf,
                        g_start,
                        g_end,
                        stride_kv_block,
                        io_lane,
                        page_block_size=self.page_block_size,
                        dsv41_swa=True,
                    )
                if cutlass.const_expr(has_extra):
                    if extra_count > Int32(0):
                        if main_count > Int32(1):
                            prev_swa = main_count - Int32(2)
                            prev_buf = prev_swa & Int32(1)
                            prev_phase = (prev_swa >> Int32(1)) & Int32(1)
                            cute.arch.mbarrier_wait(
                                empty_bar + prev_buf, phase=prev_phase
                            )
                        cis0 = extra_first - num_main_tiles
                        g_start0 = cis0 * Int32(CAND_WINDOW)
                        g_end0 = g_start0 + Int32(CAND_WINDOW)
                        if g_end0 > extra_section_len:
                            g_end0 = extra_section_len
                        _io_issue_gather_dsv41_prefill(
                            extra_kv_cache_u8,
                            extra_row,
                            kv_addr + idx_phys_offset * kv_buf_extra,
                            tag_addr + idx_phys_offset * tag_buf,
                            mbar_base + Int32(2),
                            g_start0,
                            g_end0,
                            stride_extra_kv_block,
                            io_lane,
                            page_block_size=self.pbs_extra,
                            dsv41_swa=False,
                        )
                        if extra_count > Int32(1):
                            if main_count > Int32(0):
                                last_swa = main_count - Int32(1)
                                last_buf = last_swa & Int32(1)
                                last_phase = (last_swa >> Int32(1)) & Int32(1)
                                cute.arch.mbarrier_wait(
                                    empty_bar + last_buf, phase=last_phase
                                )
                            ex_stage = Int32(1)
                            ex_rp = Int32(0)
                            for lc_idx in cutlass.range(
                                extra_count - Int32(1), unroll=1
                            ):
                                cis = cis0 + Int32(lc_idx) + Int32(1)
                                prod_phase = ex_rp ^ Int32(1)
                                cute.arch.mbarrier_wait(
                                    empty_bar + Int32(2) + ex_stage, phase=prod_phase
                                )
                                phys_s = ex_stage + idx_phys_offset
                                if phys_s >= Int32(3):
                                    phys_s = phys_s - Int32(3)
                                g_start = cis * Int32(CAND_WINDOW)
                                g_end = g_start + Int32(CAND_WINDOW)
                                if g_end > extra_section_len:
                                    g_end = extra_section_len
                                _io_issue_gather_dsv41_prefill(
                                    extra_kv_cache_u8,
                                    extra_row,
                                    kv_addr + phys_s * kv_buf_extra,
                                    tag_addr + phys_s * tag_buf,
                                    mbar_base + Int32(2) + ex_stage,
                                    g_start,
                                    g_end,
                                    stride_extra_kv_block,
                                    io_lane,
                                    page_block_size=self.pbs_extra,
                                    dsv41_swa=False,
                                )
                                ex_stage = ex_stage + Int32(1)
                                if ex_stage == Int32(3):
                                    ex_stage = Int32(0)
                                    ex_rp = ex_rp ^ Int32(1)
            else:
                if cutlass.const_expr(fuse_rope):
                    angles_row = cute.make_tensor(
                        angles.iterator
                        + token_idx.to(Int64) * Int64(self.angles_stride_row),
                        cute.make_layout(64),
                    )
                    s0_load_q24(
                        q_token,
                        q_addr,
                        tid,
                        angles_row,
                        fuse_rope=True,
                        split_angles=self.split_angles,
                        streaming_q=True,
                        coherent_loads=self.use_pdl,
                    )
                else:
                    s0_load_q24(
                        q_token,
                        q_addr,
                        tid,
                        streaming_q=True,
                        coherent_loads=self.use_pdl,
                    )

                acc0_frag = cute.make_rmem_tensor(N_V_CHUNKS * 4, Float32)
                acc1_frag = cute.make_rmem_tensor(N_V_CHUNKS * 2, Float32)
                gmax0_frag = cute.make_rmem_tensor(2, Float32)
                gmax1_frag = cute.make_rmem_tensor(1, Float32)
                gsum0_frag = cute.make_rmem_tensor(2, Float32)
                gsum1_frag = cute.make_rmem_tensor(1, Float32)
                for k in cutlass.range_constexpr(N_V_CHUNKS * 4):
                    acc0_frag[k] = Float32(0.0)
                for k in cutlass.range_constexpr(N_V_CHUNKS * 2):
                    acc1_frag[k] = Float32(0.0)
                gmax0_frag[0] = Float32(-1e30)
                gmax0_frag[1] = Float32(-1e30)
                gmax1_frag[0] = Float32(-1e30)
                gsum0_frag[0] = Float32(0.0)
                gsum0_frag[1] = Float32(0.0)
                gsum1_frag[0] = Float32(0.0)

                for lc_swa in cutlass.range(main_count, unroll=1):
                    active_i = Int32(lc_swa)
                    buf = active_i & Int32(1)
                    cons_phase = (active_i >> Int32(1)) & Int32(1)
                    _run_prefill_tile_h24_v2(
                        active_i == Int32(0),
                        mbar_base + buf,
                        mbar_base + Int32(5) + buf,
                        cons_phase,
                        kv_addr + buf * kv_buf_swa,
                        tag_addr + buf * tag_buf,
                        q_addr,
                        reduce_addr,
                        sm_p_addr,
                        sm_p2_addr,
                        acc0_frag,
                        acc1_frag,
                        gmax0_frag,
                        gmax1_frag,
                        gsum0_frag,
                        gsum1_frag,
                        sm_scale_log2,
                        latent_scale,
                        warp_first_cand,
                        warp_id,
                        lane,
                        known_swa=True,
                        contig_pv=self.contig_pv,
                        predeq_pv=self.predeq_pv,
                    )
                if cutlass.const_expr(has_extra):
                    ex_stage = Int32(0)
                    ex_rp = Int32(0)
                    for lc_idx in cutlass.range(extra_count, unroll=1):
                        phys_s = ex_stage + idx_phys_offset
                        if phys_s >= Int32(3):
                            phys_s = phys_s - Int32(3)
                        _run_prefill_tile_h24_v2(
                            (main_count + Int32(lc_idx)) == Int32(0),
                            mbar_base + Int32(2) + ex_stage,
                            mbar_base + Int32(7) + ex_stage,
                            ex_rp,
                            kv_addr + phys_s * kv_buf_extra,
                            tag_addr + phys_s * tag_buf,
                            q_addr,
                            reduce_addr,
                            sm_p_addr,
                            sm_p2_addr,
                            acc0_frag,
                            acc1_frag,
                            gmax0_frag,
                            gmax1_frag,
                            gsum0_frag,
                            gsum1_frag,
                            sm_scale_log2,
                            latent_scale,
                            warp_first_cand,
                            warp_id,
                            lane,
                            known_swa=False,
                            contig_pv=self.contig_pv,
                            predeq_pv=self.predeq_pv,
                        )
                        ex_stage = ex_stage + Int32(1)
                        if ex_stage == Int32(3):
                            ex_stage = Int32(0)
                            ex_rp = ex_rp ^ Int32(1)

                final_sum0, final_sum1 = _s4_finalize_row_sum_prefill_v2(
                    [gsum0_frag[0], gsum0_frag[1]],
                    [gsum1_frag[0], Float32(0.0)],
                    reduce_g0 + Int32(REDUCE_WARP_SUM_OFF),
                    reduce_g1 + Int32(REDUCE_WARP_SUM_OFF),
                    warp_id,
                    lane,
                )

                if cutlass.const_expr(self.adaptive_s1):
                    if use_s1_fast:
                        if cutlass.const_expr(self.use_pdl):
                            cute.arch.griddepcontrol_launch_dependents()
                        out_lse_row = cute.make_tensor(
                            out_lse.iterator
                            + token_idx.to(Int64) * Int64(self.out_lse_stride_row),
                            cute.make_layout(
                                (HEADS,), stride=(self.out_lse_stride_head,)
                            ),
                        )
                        if cutlass.const_expr(fuse_mxfp8_out):
                            inv_angles_row = cute.make_tensor(
                                inv_rope_angles.iterator
                                + token_idx.to(Int64)
                                * Int64(self.inv_rope_angles_stride_row),
                                cute.make_layout(64),
                            )
                            _s7_epilogue_mxfp8_inv_rope_h24(
                                acc0_frag,
                                acc1_frag,
                                gmax0_frag[0],
                                gmax0_frag[1],
                                gmax1_frag[0],
                                final_sum0[0],
                                final_sum0[1],
                                final_sum1[0],
                                out_mxfp8_values,
                                out_mxfp8_scale_mma,
                                inv_angles_row,
                                out_lse_row,
                                attn_sink,
                                token_idx,
                                m_tiles,
                                values_stride_t,
                                values_stride_g,
                                warp_id,
                                lane,
                                kv_addr,
                                has_attn_sink=self.has_sink,
                                heads_per_group=self.mxfp8_heads_per_group,
                                contig_pv=self.contig_pv,
                                coherent_loads=self.use_pdl,
                            )
                        else:
                            coalesced_s1 = cutlass.const_expr(
                                self.output_stride_dim == 1
                                and self.output_stride_head == t.d_v
                                and self.output_stride_row % 8 == 0
                            )
                            out_o = cute.make_tensor(
                                output.iterator
                                + token_idx.to(Int64) * Int64(self.output_stride_row),
                                cute.make_layout(
                                    (HEADS, t.d_v),
                                    stride=(
                                        self.output_stride_head,
                                        self.output_stride_dim,
                                    ),
                                ),
                            )
                            _s7_epilogue_h24_contig(
                                acc0_frag,
                                acc1_frag,
                                gmax0_frag[0],
                                gmax0_frag[1],
                                gmax1_frag[0],
                                final_sum0[0],
                                final_sum0[1],
                                final_sum1[0],
                                out_o,
                                out_lse_row,
                                warp_id,
                                lane,
                                tid,
                                kv_addr,
                                out_stride_head=self.output_stride_head,
                                epilogue_mode=EPILOGUE_FINAL_BF16,
                                has_attn_sink=self.has_sink,
                                attn_sink=attn_sink,
                                fast_rcp=True,
                                coalesced_output=coalesced_s1,
                                streaming_output=True,
                                contig_pv=self.contig_pv,
                            )
                    else:
                        coalesced_split = cutlass.const_expr(
                            self.mid_out_stride_dim == 1
                            and self.mid_out_stride_head % 8 == 0
                            and self.mid_out_stride_split % 8 == 0
                            and self.mid_out_stride_row % 8 == 0
                        )
                        part_o = cute.make_tensor(
                            mid_out.iterator
                            + token_idx.to(Int64) * Int64(self.mid_out_stride_row)
                            + split_idx.to(Int64) * Int64(self.mid_out_stride_split),
                            cute.make_layout(
                                (HEADS, t.d_v),
                                stride=(
                                    self.mid_out_stride_head,
                                    self.mid_out_stride_dim,
                                ),
                            ),
                        )
                        part_lse = cute.make_tensor(
                            mid_lse.iterator
                            + token_idx.to(Int64) * Int64(self.mid_lse_stride_row)
                            + split_idx.to(Int64) * Int64(self.mid_lse_stride_split),
                            cute.make_layout(
                                (HEADS,), stride=(self.mid_lse_stride_head,)
                            ),
                        )
                        _s7_epilogue_h24_contig(
                            acc0_frag,
                            acc1_frag,
                            gmax0_frag[0],
                            gmax0_frag[1],
                            gmax1_frag[0],
                            final_sum0[0],
                            final_sum0[1],
                            final_sum1[0],
                            part_o,
                            part_lse,
                            warp_id,
                            lane,
                            tid,
                            kv_addr,
                            out_stride_head=self.mid_out_stride_head,
                            epilogue_mode=EPILOGUE_PARTIAL_WRITEBACK,
                            has_attn_sink=False,
                            attn_sink=attn_sink,
                            fast_rcp=True,
                            coalesced_output=coalesced_split,
                            streaming_output=False,
                            contig_pv=self.contig_pv,
                        )
                else:
                    coalesced_split = cutlass.const_expr(
                        self.mid_out_stride_dim == 1
                        and self.mid_out_stride_head % 8 == 0
                        and self.mid_out_stride_split % 8 == 0
                        and self.mid_out_stride_row % 8 == 0
                    )
                    part_o = cute.make_tensor(
                        mid_out.iterator
                        + token_idx.to(Int64) * Int64(self.mid_out_stride_row)
                        + split_idx.to(Int64) * Int64(self.mid_out_stride_split),
                        cute.make_layout(
                            (HEADS, t.d_v),
                            stride=(self.mid_out_stride_head, self.mid_out_stride_dim),
                        ),
                    )
                    part_lse = cute.make_tensor(
                        mid_lse.iterator
                        + token_idx.to(Int64) * Int64(self.mid_lse_stride_row)
                        + split_idx.to(Int64) * Int64(self.mid_lse_stride_split),
                        cute.make_layout((HEADS,), stride=(self.mid_lse_stride_head,)),
                    )
                    # Keep partial stores L2-cached (streaming_output=False) so winning CTA reads partials hot from L2.
                    _s7_epilogue_h24_contig(
                        acc0_frag,
                        acc1_frag,
                        gmax0_frag[0],
                        gmax0_frag[1],
                        gmax1_frag[0],
                        final_sum0[0],
                        final_sum0[1],
                        final_sum1[0],
                        part_o,
                        part_lse,
                        warp_id,
                        lane,
                        tid,
                        kv_addr,
                        out_stride_head=self.mid_out_stride_head,
                        epilogue_mode=EPILOGUE_PARTIAL_WRITEBACK,
                        has_attn_sink=False,
                        attn_sink=attn_sink,
                        fast_rcp=True,
                        coalesced_output=coalesced_split,
                        streaming_output=False,
                        contig_pv=self.contig_pv,
                    )

        # Lock-free last-CTA-wins atomic arrival + fused register-direct sink/MXFP8 merge.
        # Use reduce_addr + 16 (disjoint from reduce_addr + 0..12 read by IO warps for adaptive_s1).
        if (not is_io) and (not use_s1_fast):
            is_last = _split_arrive_elect_last(
                split_arrive,
                token_idx,
                self.num_splits,
                reduce_addr + Int32(16),
                tid,
            )
            if is_last != Uint32(0):
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                coalesced_partials = cutlass.const_expr(
                    self.mid_out_stride_dim == 1
                    and self.mid_out_stride_row % 8 == 0
                    and self.mid_out_stride_head % 8 == 0
                    and self.mid_out_stride_split % 8 == 0
                )
                coalesced_final = cutlass.const_expr(
                    self.output_stride_dim == 1
                    and self.output_stride_row % 8 == 0
                    and self.output_stride_head % 8 == 0
                )
                if cutlass.const_expr(fuse_mxfp8_out):
                    inv_angles_row = cute.make_tensor(
                        inv_rope_angles.iterator
                        + token_idx.to(Int64) * Int64(self.inv_rope_angles_stride_row),
                        cute.make_layout(64),
                    )
                else:
                    inv_angles_row = inv_rope_angles
                _fused_register_direct_sink_merge_prefill(
                    mid_out,
                    mid_lse,
                    output,
                    out_lse,
                    out_mxfp8_values,
                    out_mxfp8_scale_mma,
                    inv_angles_row,
                    attn_sink,
                    token_idx,
                    m_tiles,
                    values_stride_t,
                    values_stride_g,
                    warp_id,
                    lane,
                    has_sink=self.has_sink,
                    static_num_splits=self.num_splits,
                    mid_out_stride_row=self.mid_out_stride_row,
                    mid_out_stride_head=self.mid_out_stride_head,
                    mid_out_stride_split=self.mid_out_stride_split,
                    mid_out_stride_dim=self.mid_out_stride_dim,
                    mid_lse_stride_row=self.mid_lse_stride_row,
                    mid_lse_stride_head=self.mid_lse_stride_head,
                    mid_lse_stride_split=self.mid_lse_stride_split,
                    output_stride_row=self.output_stride_row,
                    output_stride_head=self.output_stride_head,
                    vector_partials=coalesced_partials,
                    vector_output=coalesced_final,
                    fuse_mxfp8_out=fuse_mxfp8_out,
                    heads_per_group=self.mxfp8_heads_per_group,
                    coherent_loads=self.use_pdl,
                )


def _normalize_mxfp8_outputs(
    out_mxfp8_values: torch.Tensor,
    out_mxfp8_scale_mma: torch.Tensor,
    inv_rope_angles: torch.Tensor | None,
    *,
    num_tokens: int,
    device: torch.device | None = None,
    mxfp8_heads_per_group: int | None = None,
    fallback_angles: torch.Tensor | None = None,
):
    """Validate and flatten MXFP8 TDG output buffers + split FP32 inv-RoPE angles."""
    if out_mxfp8_values is None or out_mxfp8_scale_mma is None:
        raise ValueError(
            "H24 prefill MXFP8 output requires out_mxfp8_values and out_mxfp8_scale_mma together"
        )
    if device is not None and (
        out_mxfp8_values.device != device or out_mxfp8_scale_mma.device != device
    ):
        raise ValueError(
            f"out_mxfp8 buffers must reside on q.device ({device}), got "
            f"values={out_mxfp8_values.device}, scale_mma={out_mxfp8_scale_mma.device}"
        )
    if out_mxfp8_values.device != out_mxfp8_scale_mma.device:
        raise ValueError(
            "out_mxfp8_values and out_mxfp8_scale_mma must reside on the same device, got "
            f"values={out_mxfp8_values.device}, scale_mma={out_mxfp8_scale_mma.device}"
        )
    if out_mxfp8_values.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"out_mxfp8_values must have dtype torch.float8_e4m3fn, got {out_mxfp8_values.dtype}"
        )
    if out_mxfp8_scale_mma.dtype not in (torch.float8_e8m0fnu, torch.uint8):
        raise ValueError(
            "out_mxfp8_scale_mma must have dtype float8_e8m0fnu or uint8, "
            f"got {out_mxfp8_scale_mma.dtype}"
        )
    for _buf_name, _buf, _align in (
        ("out_mxfp8_values", out_mxfp8_values, 16),
        ("out_mxfp8_scale_mma", out_mxfp8_scale_mma, 4),
    ):
        if (
            _buf.device.type != "meta"
            and not hasattr(_buf, "fake_mode")
            and int(_buf.data_ptr()) % _align != 0
        ):
            raise ValueError(f"{_buf_name} base pointer must be {_align}-byte aligned")
    angles_src = inv_rope_angles if inv_rope_angles is not None else fallback_angles
    if angles_src is None:
        raise ValueError(
            "H24 prefill fused MXFP8 inv-RoPE epilogue requires inv_rope_angles (or q_angles)"
        )
    if device is not None and angles_src.device != device:
        raise ValueError(
            f"inv_rope_angles must reside on q.device ({device}), got {angles_src.device}"
        )
    num_tok = int(num_tokens)
    inv_rope_angles_2d, inv_split = _normalize_angles(angles_src, num_tok)
    if not inv_split:
        raise ValueError(
            "H24 prefill fused MXFP8 inv-RoPE requires split [rows, 64] FP32 inv_rope_angles"
        )
    mxfp8_m_tiles = (num_tok + 127) // 128

    if out_mxfp8_values.ndim == 2:
        if int(out_mxfp8_values.shape[0]) != num_tok:
            raise ValueError(
                f"out_mxfp8_values rows ({out_mxfp8_values.shape[0]}) != num_tokens ({num_tok})"
            )
        groups = 1
        group_width = int(out_mxfp8_values.shape[1])
        if int(out_mxfp8_values.stride(1)) != 1:
            raise ValueError("out_mxfp8_values must be contiguous along group_width")
        val_stride_t = int(out_mxfp8_values.stride(0))
        if val_stride_t < group_width:
            raise ValueError(
                f"out_mxfp8_values row stride ({val_stride_t}) < group_width ({group_width})"
            )
        if val_stride_t % 16 != 0:
            raise ValueError(
                f"2D out_mxfp8_values row stride ({val_stride_t}) must be 16-byte aligned"
            )
        val_stride_g = 0
        u8_vals = out_mxfp8_values.view(torch.uint8)
        if u8_vals.is_contiguous():
            val_flat = u8_vals.view(-1)
        else:
            span = (num_tok - 1) * val_stride_t + group_width if num_tok > 0 else 0
            # Build a zero-copy 1D byte view spanning the strided backing
            # storage so the kernel writes directly into out_mxfp8_values
            # without allocating a smaller contiguous temp copy.
            val_flat = u8_vals.as_strided((span,), (1,))
    elif out_mxfp8_values.ndim == 3:
        if (
            int(out_mxfp8_values.shape[0]) == num_tok
            and int(out_mxfp8_values.stride(1)) == 1
        ):
            group_width = int(out_mxfp8_values.shape[1])
            groups = int(out_mxfp8_values.shape[2])
            val_stride_t = int(out_mxfp8_values.stride(0))
            val_stride_g = int(out_mxfp8_values.stride(2))
            if val_stride_t != group_width or val_stride_g != num_tok * group_width:
                raise ValueError(
                    "out_mxfp8_values [T, group_width, groups] view must be backed by physical "
                    "[groups, T, group_width] storage"
                )
            val_flat = out_mxfp8_values.permute(2, 0, 1).view(torch.uint8).reshape(-1)
        elif (
            int(out_mxfp8_values.shape[1]) == num_tok
            and out_mxfp8_values.is_contiguous()
        ):
            groups = int(out_mxfp8_values.shape[0])
            group_width = int(out_mxfp8_values.shape[2])
            val_stride_t = int(out_mxfp8_values.stride(1))
            val_stride_g = int(out_mxfp8_values.stride(0))
            val_flat = out_mxfp8_values.view(torch.uint8).reshape(-1)
        else:
            raise ValueError(
                "out_mxfp8_values must be [T, group_width, groups] MNL view or contiguous "
                f"[groups, T, group_width], got shape={tuple(out_mxfp8_values.shape)} "
                f"stride={tuple(out_mxfp8_values.stride())}"
            )
    else:
        raise ValueError(
            f"out_mxfp8_values must be 2D or 3D, got {out_mxfp8_values.ndim}D"
        )

    if mxfp8_heads_per_group is None:
        if group_width % D_NOPE != 0:
            raise ValueError(
                f"out_mxfp8_values group_width ({group_width}) must be a multiple of {D_NOPE}"
            )
        mxfp8_hpg = group_width // D_NOPE
    else:
        mxfp8_hpg = int(mxfp8_heads_per_group)
    if (
        mxfp8_hpg <= 0
        or mxfp8_hpg * D_NOPE != group_width
        or groups * mxfp8_hpg != HEADS
    ):
        raise ValueError(
            f"H24 prefill out_mxfp8_values geometry mismatch: groups={groups}, "
            f"heads_per_group={mxfp8_hpg}, group_width={group_width}, total_heads={HEADS}"
        )

    k_tiles_expected = mxfp8_hpg * 4
    expected_phys_shape = (groups, mxfp8_m_tiles, k_tiles_expected, 32, 4, 4)
    expected_perm_shape = (32, 4, mxfp8_m_tiles, 4, k_tiles_expected, groups)
    sc_u8 = out_mxfp8_scale_mma.view(torch.uint8)
    if tuple(sc_u8.shape) == expected_phys_shape and sc_u8.is_contiguous():
        sc_flat = sc_u8.reshape(-1)
    elif tuple(sc_u8.shape) == expected_perm_shape:
        sc_phys = sc_u8.permute(5, 2, 4, 0, 1, 3)
        if not sc_phys.is_contiguous():
            raise ValueError(
                "out_mxfp8_scale_mma permuted view must be backed by contiguous physical "
                "[groups, m_tiles, k_tiles, 32, 4, 4] storage"
            )
        sc_flat = sc_phys.reshape(-1)
    else:
        raise ValueError(
            f"out_mxfp8_scale_mma shape must be {expected_phys_shape} or {expected_perm_shape}, "
            f"got {tuple(sc_u8.shape)}"
        )

    return (
        val_flat,
        sc_flat,
        inv_rope_angles_2d,
        mxfp8_hpg,
        mxfp8_m_tiles,
        val_stride_t,
        val_stride_g,
    )


def _normalize_mxfp8_wo_outputs(
    mxfp8_wo_out,
    positions: torch.Tensor | None,
    cos_sin_cache: torch.Tensor | None,
    *,
    num_tokens: int,
    device: torch.device,
    mxfp8_heads_per_group: int | None = None,
):
    from b12x.attention._shared.mla.prefill_mg import _extract_mxfp8_wo_buffers

    if positions is None or cos_sin_cache is None:
        raise ValueError(
            "fused H24 MLA->MXFP8 WO output requires positions and cos_sin_cache"
        )
    if positions.device != device:
        raise ValueError(
            f"fused H24 MLA->MXFP8 positions must reside on q.device ({device}), got {positions.device}"
        )
    if cos_sin_cache.device != device:
        raise ValueError(
            f"fused H24 MLA->MXFP8 cos_sin_cache must reside on q.device ({device}), got {cos_sin_cache.device}"
        )
    if (
        positions.ndim != 1
        or int(positions.shape[0]) != num_tokens
        or not positions.is_contiguous()
        or positions.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(
            "fused H24 MLA->MXFP8 positions must be contiguous 1D int32/int64 of length num_tokens"
        )
    if (
        cos_sin_cache.ndim != 2
        or int(cos_sin_cache.shape[1]) < 64
        or int(cos_sin_cache.stride(1)) != 1
        or cos_sin_cache.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError(
            "fused H24 MLA->MXFP8 cos_sin_cache must be 2D float32/bfloat16 on "
            "q.device with stride(1)==1 and cols>=64"
        )
    cs_rows = int(cos_sin_cache.shape[0])
    mxfp8_cs_stride = int(cos_sin_cache.stride(0))
    if (cs_rows == 0 and num_tokens > 0) or mxfp8_cs_stride < 64:
        raise ValueError(
            "fused H24 MLA->MXFP8 cos_sin_cache requires rows>0 (when num_tokens>0) "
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
        num_tokens=num_tokens,
        total_heads=HEADS,
        device=device,
        heads_per_group=mxfp8_heads_per_group,
    )
    flat_elems = (
        0
        if cs_rows == 0
        else (cs_rows - 1) * mxfp8_cs_stride + int(cos_sin_cache.shape[1])
    )
    cos_sin_flat = torch.as_strided(cos_sin_cache, (flat_elems,), (1,))
    return (
        positions,
        cos_sin_flat,
        cos_sin_cache.dtype,
        cos_sin_cache.element_size(),
        mxfp8_values_u8,
        mxfp8_scale_rows_u8,
        mxfp8_scale_phys_u8,
        mxfp8_hpg,
        mxfp8_m_tiles,
        mxfp8_cs_stride,
    )


def _prefill_runtime_args(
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
    stride_kv_block,
    has_extra: bool,
    stride_extra_kv_block,
    *,
    angles_2d: torch.Tensor | None = None,
    mid_out: torch.Tensor | None = None,
    mid_lse: torch.Tensor | None = None,
    split_arrive: torch.Tensor | None = None,
    mxfp8_pack=None,
    mxfp8_wo_pack=None,
):
    from b12x.attention._shared.mla.prefill_mg import _to_cute

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    args = (
        _to_cute(q, cutlass.BFloat16, dynamic_layout=True),
        _to_cute(kv_flat, cutlass.Uint8, align=16),
        _to_cute(topk_indices, cutlass.Int32, align=4, dynamic_layout=True),
        _to_cute(topk_length, cutlass.Int32, align=4, dynamic_layout=True),
        _to_cute(attn_sink_t, cutlass.Float32, align=4),
    )
    if mxfp8_wo_pack is not None:
        args = args + (
            _to_cute(lse_out, cutlass.Float32, align=4, dynamic_layout=True),
        )
    elif mxfp8_pack is not None:
        val_flat, sc_flat, inv_angles_2d, m_tiles, val_stride_t, val_stride_g = (
            mxfp8_pack
        )
        args = args + (
            _to_cute(val_flat, cutlass.Uint8, align=16, dynamic_layout=True),
            _to_cute(sc_flat, cutlass.Uint8, align=4, dynamic_layout=True),
            _to_cute(inv_angles_2d, cutlass.Float32, align=16, dynamic_layout=True),
            _to_cute(lse_out, cutlass.Float32, align=4, dynamic_layout=True),
        )
    else:
        args = args + (
            _to_cute(output, cutlass.BFloat16, align=16, dynamic_layout=True),
            _to_cute(lse_out, cutlass.Float32, align=4, dynamic_layout=True),
        )
    if mid_out is not None:
        if mid_lse is None or split_arrive is None:
            raise ValueError(
                "H24 prefill split-KV runtime args require mid_out, mid_lse, and split_arrive"
            )
        args = args + (
            _to_cute(mid_out, cutlass.BFloat16, align=16, dynamic_layout=True),
            _to_cute(mid_lse, cutlass.Float32, align=4, dynamic_layout=True),
            _to_cute(split_arrive, cutlass.Int32, align=4, dynamic_layout=True),
        )
    args = args + (
        Float32(float(sm_scale) * LOG2_E),
        Float32(float(latent_scale)),
        Int64(stride_kv_block),
    )
    if has_extra:
        args = args + (
            _to_cute(extra_kv_flat, cutlass.Uint8, align=16),
            _to_cute(extra_indices_t, cutlass.Int32, align=4, dynamic_layout=True),
            _to_cute(extra_len_t, cutlass.Int32, align=4, dynamic_layout=True),
            Int64(stride_extra_kv_block),
        )
    if angles_2d is not None:
        args = args + (
            _to_cute(angles_2d, cutlass.Float32, align=16, dynamic_layout=True),
        )
    if mxfp8_wo_pack is not None:
        (
            positions_t,
            cos_sin_flat,
            cs_dtype,
            cs_elem_size,
            mxfp8_values_u8,
            mxfp8_scale_rows_u8,
            mxfp8_scale_phys_u8,
            _mxfp8_hpg,
            mxfp8_m_tiles,
            _mxfp8_cs_stride,
        ) = mxfp8_wo_pack
        pos_cute_dtype = (
            cutlass.Int64 if positions_t.dtype == torch.int64 else cutlass.Int32
        )
        cs_cute_dtype = (
            cutlass.BFloat16 if cs_dtype == torch.bfloat16 else cutlass.Float32
        )
        scale_rows_arg = (
            mxfp8_scale_phys_u8 if mxfp8_scale_rows_u8 is None else mxfp8_scale_rows_u8
        )
        args = args + (
            _to_cute(positions_t, pos_cute_dtype, align=4, dynamic_layout=True),
            _to_cute(cos_sin_flat, cs_cute_dtype, align=cs_elem_size),
            _to_cute(mxfp8_values_u8, cutlass.Uint8, align=4),
            _to_cute(scale_rows_arg, cutlass.Uint8, align=4),
            _to_cute(mxfp8_scale_phys_u8, cutlass.Uint8, align=4),
            Int32(int(q.shape[0])),
            Int32(int(mxfp8_m_tiles)),
        )
    elif mxfp8_pack is not None:
        _, _, _, m_tiles, val_stride_t, val_stride_g = mxfp8_pack
        args = args + (
            Int32(int(m_tiles)),
            Int64(int(val_stride_t)),
            Int64(int(val_stride_g)),
        )
    return args + (Int32(int(q.shape[0])), stream)


def launch_h24_prefill(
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
    has_extra,
    extra_topk,
    num_main_tiles,
    pbs_extra,
    stride_extra_kv_block,
    *,
    angles: torch.Tensor | None = None,
    use_pdl: bool | None = None,
    use_v2: bool = True,
    contig_pv: bool = True,
    predeq_pv: bool = True,
    num_splits: int | None = None,
    split_kv: bool = True,
    adaptive_s1: bool = True,
    adaptive_s1_min_live: int = DEFAULT_ADAPTIVE_S1_MIN_LIVE,
    out_mxfp8_values: torch.Tensor | None = None,
    out_mxfp8_scale_mma: torch.Tensor | None = None,
    inv_rope_angles: torch.Tensor | None = None,
    mxfp8_wo_out: object | None = None,
    positions: torch.Tensor | None = None,
    cos_sin_cache: torch.Tensor | None = None,
    mxfp8_heads_per_group: int | None = None,
    mid_out: torch.Tensor | None = None,
    mid_lse: torch.Tensor | None = None,
    split_arrive: torch.Tensor | None = None,
    prepared: H24PrefillLaunch | None = None,
):
    """Compile (or replay ``prepared``) and launch native SM120 H24 prefill kernels.

    Supports single-pass BF16 (``H24PrefillKernel``), single-pass fused inv-RoPE MXFP8
    WO output (``mxfp8_wo_out``), single-pass fused inv-RoPE MXFP8 TDG output
    (``H24PrefillMxfp8Kernel``), and short-prefill Split-KV + last-CTA-wins fused merge
    (``H24PrefillSplitKernel``, both BF16 and fused inv-RoPE MXFP8).
    """
    from b12x._lib.compile_plan import compile_only_launches_enabled
    from b12x._lib.compiler import (
        DimKey,
        KernelCompileSpec,
        key_field,
        launch,
        run_compiled,
        tensor_key,
    )
    from b12x.attention._shared.mla.prefill_mg import _topk_bucket
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
    )

    if float(latent_scale) != 1.0:
        raise ValueError(
            f"H24 prefill requires latent_scale == 1.0, got {latent_scale}"
        )
    if tuple(q.shape[1:]) != (HEADS, D_NOPE) or int(q.stride(2)) != 1:
        raise ValueError(
            f"H24 prefill needs q (rows, 24, 512) with unit dim stride, got {tuple(q.shape)}"
        )
    rows = int(q.shape[0])
    has_extra = bool(has_extra)
    if has_extra and int(num_main_tiles) < 1:
        raise ValueError(
            f"H24 dual-cache prefill requires num_main_tiles>=1, got {num_main_tiles}"
        )
    angles_2d, split_angles = _normalize_angles(angles, rows)
    fuse_rope = angles_2d is not None
    fuse_mxfp8_out = out_mxfp8_values is not None or out_mxfp8_scale_mma is not None
    fuse_mxfp8_wo = mxfp8_wo_out is not None
    if fuse_mxfp8_wo and fuse_mxfp8_out:
        raise ValueError(
            "mxfp8_wo_out and out_mxfp8_values/out_mxfp8_scale_mma are mutually exclusive"
        )
    if fuse_mxfp8_wo and output is not None:
        raise ValueError("output and mxfp8_wo_out are mutually exclusive")

    mxfp8_pack = None
    mxfp8_wo_pack = None
    mxfp8_hpg = 8
    mxfp8_cs_stride = 64
    inv_rope_angles_2d = None
    if fuse_mxfp8_wo:
        mxfp8_wo_pack = _normalize_mxfp8_wo_outputs(
            mxfp8_wo_out,
            positions,
            cos_sin_cache,
            num_tokens=rows,
            device=q.device,
            mxfp8_heads_per_group=mxfp8_heads_per_group,
        )
        mxfp8_hpg = int(mxfp8_wo_pack[7])
        mxfp8_cs_stride = int(mxfp8_wo_pack[9])
    elif fuse_mxfp8_out:
        (
            val_flat,
            sc_flat,
            inv_rope_angles_2d,
            mxfp8_hpg,
            m_tiles,
            val_stride_t,
            val_stride_g,
        ) = _normalize_mxfp8_outputs(
            out_mxfp8_values,
            out_mxfp8_scale_mma,
            inv_rope_angles,
            num_tokens=rows,
            device=q.device,
            mxfp8_heads_per_group=mxfp8_heads_per_group,
            fallback_angles=angles,
        )
        mxfp8_pack = (
            val_flat,
            sc_flat,
            inv_rope_angles_2d,
            m_tiles,
            val_stride_t,
            val_stride_g,
        )

    if prepared is not None:
        if not isinstance(prepared, H24PrefillLaunch):
            raise TypeError(f"expected H24PrefillLaunch, got {type(prepared)!r}")
        if prepared.fuse_rope != fuse_rope:
            raise RuntimeError(
                "H24 prefill replay q_angles presence differs from prepared plan"
            )
        if prepared.fuse_mxfp8_out != fuse_mxfp8_out:
            raise RuntimeError(
                "H24 prefill replay MXFP8 output mode differs from prepared plan"
            )
        if prepared.fuse_mxfp8_wo != fuse_mxfp8_wo:
            raise RuntimeError(
                "H24 prefill replay MXFP8 WO output mode differs from prepared plan"
            )
        num_splits_i = int(prepared.num_splits)
        mid_out_t = mid_lse_t = arrive_t = None
        if num_splits_i > 1:
            if mid_out is None or mid_lse is None:
                raise ValueError(
                    "prepared H24 split-KV prefill replay requires caller-owned "
                    "mid_out and mid_lse buffers"
                )
            if (
                mid_out.ndim != 4
                or mid_out.dtype != torch.bfloat16
                or mid_out.device != q.device
                or int(mid_out.shape[0]) < rows
                or tuple(int(d) for d in mid_out.shape[1:])
                != (HEADS, num_splits_i, D_NOPE)
            ):
                raise ValueError(
                    "prepared H24 split-KV mid_out must be bfloat16 on q.device with shape "
                    f"(>={rows}, {HEADS}, {num_splits_i}, {D_NOPE}), got "
                    f"{tuple(mid_out.shape)} {mid_out.dtype} on {mid_out.device}"
                )
            if prepared.mid_out_stride is not None and tuple(
                int(s) for s in mid_out.stride()
            ) != tuple(prepared.mid_out_stride):
                raise ValueError(
                    f"prepared H24 split-KV mid_out stride {tuple(mid_out.stride())} "
                    f"differs from compiled stride {prepared.mid_out_stride}"
                )
            if (
                mid_lse.ndim != 3
                or mid_lse.dtype != torch.float32
                or mid_lse.device != q.device
                or int(mid_lse.shape[0]) < rows
                or tuple(int(d) for d in mid_lse.shape[1:]) != (HEADS, num_splits_i)
            ):
                raise ValueError(
                    "prepared H24 split-KV mid_lse must be float32 on q.device with shape "
                    f"(>={rows}, {HEADS}, {num_splits_i}), got "
                    f"{tuple(mid_lse.shape)} {mid_lse.dtype} on {mid_lse.device}"
                )
            if prepared.mid_lse_stride is not None and tuple(
                int(s) for s in mid_lse.stride()
            ) != tuple(prepared.mid_lse_stride):
                raise ValueError(
                    f"prepared H24 split-KV mid_lse stride {tuple(mid_lse.stride())} "
                    f"differs from compiled stride {prepared.mid_lse_stride}"
                )
            mid_out_t = mid_out
            mid_lse_t = mid_lse
            arrive_src = (
                split_arrive
                if split_arrive is not None
                else shared_split_arrive(q.device, min_rows=rows, like=q)
            )
            arrive_t = _normalize_split_arrive(arrive_src, rows)
        runtime_args = _prefill_runtime_args(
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
            stride_kv_block,
            has_extra,
            stride_extra_kv_block,
            angles_2d=angles_2d,
            mid_out=mid_out_t,
            mid_lse=mid_lse_t,
            split_arrive=arrive_t,
            mxfp8_pack=mxfp8_pack,
            mxfp8_wo_pack=mxfp8_wo_pack,
        )
        return run_compiled(prepared.program, runtime_args)

    traits = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3, fp8_rope=False
    )
    check_traits(traits)
    use_pdl = (
        bool(
            sm120_consumer_pdl_enabled(
                q.device, env_var="B12X_MLA_PREFILL_PDL", default=True
            )
        )
        if use_pdl is None
        else bool(use_pdl)
    )
    use_v2 = bool(use_v2)
    contig_pv = bool(contig_pv)
    predeq_pv = bool(predeq_pv) and contig_pv
    adaptive_s1 = bool(adaptive_s1)
    adaptive_s1_min_live = max(1, int(adaptive_s1_min_live))

    num_splits_i = (
        1
        if fuse_mxfp8_wo
        else resolve_prefill_splits(
            rows,
            int(num_tiles),
            num_splits=num_splits,
            use_v2=use_v2,
            split_kv=split_kv,
        )
    )

    mid_out_t = mid_lse_t = arrive_t = None
    split_bounds = None
    if num_splits_i > 1:
        main_tiles = int(num_main_tiles) if has_extra else int(num_tiles)
        extra_tiles = max(0, int(num_tiles) - main_tiles) if has_extra else 0
        split_bounds = compute_balanced_split_ranges(
            main_tiles, extra_tiles, num_splits_i
        )
        mid_out_t = (
            mid_out
            if mid_out is not None
            else q.new_empty((rows, HEADS, num_splits_i, D_NOPE), dtype=torch.bfloat16)
        )
        mid_lse_t = (
            mid_lse
            if mid_lse is not None
            else q.new_empty((rows, HEADS, num_splits_i), dtype=torch.float32)
        )
        arrive_src = (
            split_arrive
            if split_arrive is not None
            else shared_split_arrive(q.device, min_rows=rows, like=q)
        )
        arrive_t = _normalize_split_arrive(arrive_src, rows)

    out_stride = (
        tuple(output.stride())
        if (output is not None and getattr(output, "ndim", 0) == 3)
        else (HEADS * D_NOPE, D_NOPE, 1)
    )

    if num_splits_i > 1:
        kernel = H24PrefillSplitKernel(
            traits,
            int(page_block_size),
            int(num_tiles),
            num_splits_i,
            split_bounds,
            q_stride=tuple(q.stride()),
            indices_stride0=int(topk_indices.stride(0)),
            output_stride=out_stride,
            out_lse_stride=tuple(lse_out.stride()),
            mid_out_stride=tuple(mid_out_t.stride()),
            mid_lse_stride=tuple(mid_lse_t.stride()),
            has_sink=bool(has_sink),
            topk=int(topk),
            has_extra=has_extra,
            pbs_extra=int(pbs_extra),
            num_main_tiles=int(num_main_tiles),
            extra_topk=int(extra_topk),
            extra_indices_stride0=int(extra_indices_t.stride(0)),
            angles_stride0=int(angles_2d.stride(0)) if fuse_rope else 64,
            split_angles=split_angles,
            fuse_mxfp8_out=fuse_mxfp8_out,
            mxfp8_heads_per_group=mxfp8_hpg if fuse_mxfp8_out else 8,
            inv_rope_angles_stride0=int(inv_rope_angles_2d.stride(0))
            if fuse_mxfp8_out
            else 64,
            use_pdl=use_pdl,
            contig_pv=contig_pv,
            predeq_pv=predeq_pv,
            adaptive_s1=adaptive_s1,
            adaptive_s1_min_live=adaptive_s1_min_live,
        )
    elif fuse_mxfp8_out:
        kernel = H24PrefillMxfp8Kernel(
            traits,
            int(page_block_size),
            int(num_tiles),
            q_stride=tuple(q.stride()),
            indices_stride0=int(topk_indices.stride(0)),
            out_lse_stride=tuple(lse_out.stride()),
            mxfp8_heads_per_group=mxfp8_hpg,
            inv_rope_angles_stride0=int(inv_rope_angles_2d.stride(0)),
            has_sink=bool(has_sink),
            topk=int(topk),
            has_extra=has_extra,
            pbs_extra=int(pbs_extra),
            num_main_tiles=int(num_main_tiles),
            extra_topk=int(extra_topk),
            extra_indices_stride0=int(extra_indices_t.stride(0)),
            angles_stride0=int(angles_2d.stride(0)) if fuse_rope else 64,
            split_angles=split_angles,
            use_pdl=use_pdl,
            contig_pv=contig_pv,
            predeq_pv=predeq_pv,
        )
    else:
        kernel = H24PrefillKernel(
            traits,
            int(page_block_size),
            int(num_tiles),
            q_stride=tuple(q.stride()),
            indices_stride0=int(topk_indices.stride(0)),
            output_stride=out_stride,
            out_lse_stride=tuple(lse_out.stride()),
            has_sink=bool(has_sink),
            topk=int(topk),
            has_extra=has_extra,
            pbs_extra=int(pbs_extra),
            num_main_tiles=int(num_main_tiles),
            extra_topk=int(extra_topk),
            extra_indices_stride0=int(extra_indices_t.stride(0)),
            angles_stride0=int(angles_2d.stride(0)) if fuse_rope else 64,
            split_angles=split_angles,
            use_pdl=use_pdl,
            use_v2=use_v2,
            contig_pv=contig_pv,
            predeq_pv=predeq_pv,
            mxfp8_heads_per_group=mxfp8_hpg,
            mxfp8_cos_sin_stride=mxfp8_cs_stride,
            mxfp8_write_scale_rows=(
                True if mxfp8_wo_pack is None else (mxfp8_wo_pack[5] is not None)
            ),
        )

    args = _prefill_runtime_args(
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
        stride_kv_block,
        has_extra,
        stride_extra_kv_block,
        angles_2d=angles_2d,
        mid_out=mid_out_t,
        mid_lse=mid_lse_t,
        split_arrive=arrive_t,
        mxfp8_pack=mxfp8_pack,
        mxfp8_wo_pack=mxfp8_wo_pack,
    )

    spec_fields = [
        key_field("use_pdl", int(use_pdl)),
        key_field("use_v2", int(use_v2)),
        key_field("contig_pv", int(contig_pv)),
        key_field("predeq_pv", int(predeq_pv)),
        key_field("latent_scale_identity", int(float(latent_scale) == 1.0)),
        key_field("num_tiles", int(num_tiles)),
        key_field("page_block_size", int(page_block_size)),
        key_field("topk_bucket", _topk_bucket(topk)),
        key_field("has_sink", int(has_sink)),
        tensor_key(
            "q", q, dims=(DimKey.dynamic(), DimKey.exact(HEADS), DimKey.exact(D_NOPE))
        ),
        tensor_key(
            "topk_indices", topk_indices, dims=(DimKey.dynamic(), DimKey.bucket(topk))
        ),
        tensor_key("out_lse", lse_out, dims=(DimKey.dynamic(), DimKey.exact(HEADS))),
    ]
    if fuse_mxfp8_wo:
        (
            positions_t,
            cos_sin_flat,
            _cs_dtype,
            _cs_elem_size,
            mxfp8_values_u8,
            mxfp8_scale_rows_u8,
            mxfp8_scale_phys_u8,
            _mxfp8_hpg,
            _mxfp8_m_tiles,
            _mxfp8_cs_stride,
        ) = mxfp8_wo_pack
        spec_fields.extend(
            [
                key_field("fuse_mxfp8_wo", 1),
                key_field("mxfp8_heads_per_group", int(mxfp8_hpg)),
                key_field("mxfp8_cos_sin_stride", int(mxfp8_cs_stride)),
                key_field(
                    "mxfp8_write_scale_rows", int(mxfp8_scale_rows_u8 is not None)
                ),
                tensor_key("positions", positions_t, dims=(DimKey.dynamic(),)),
                tensor_key("cos_sin_cache", cos_sin_flat, dims=(DimKey.dynamic(),)),
                tensor_key("mxfp8_values", mxfp8_values_u8, dims=(DimKey.dynamic(),)),
                tensor_key(
                    "mxfp8_scale_rows",
                    mxfp8_scale_phys_u8
                    if mxfp8_scale_rows_u8 is None
                    else mxfp8_scale_rows_u8,
                    dims=(DimKey.dynamic(),),
                ),
                tensor_key(
                    "mxfp8_scale_phys", mxfp8_scale_phys_u8, dims=(DimKey.dynamic(),)
                ),
            ]
        )
    elif fuse_mxfp8_out:
        spec_fields.extend(
            [
                key_field("fuse_mxfp8_out", 1),
                key_field("mxfp8_heads_per_group", int(mxfp8_hpg)),
                tensor_key(
                    "inv_rope_angles",
                    inv_rope_angles_2d,
                    dims=(DimKey.dynamic(), DimKey.exact(64)),
                ),
            ]
        )
    else:
        spec_fields.append(
            tensor_key(
                "output",
                output,
                dims=(DimKey.dynamic(), DimKey.exact(HEADS), DimKey.exact(512)),
            )
        )
    if num_splits_i > 1:
        spec_fields.extend(
            [
                key_field("num_splits", int(num_splits_i)),
                key_field("adaptive_s1", int(adaptive_s1)),
                key_field(
                    "adaptive_s1_min_live",
                    int(adaptive_s1_min_live) if adaptive_s1 else 0,
                ),
                key_field(
                    "split_bounds",
                    ",".join(f"{a}:{b}" for a, b in split_bounds),
                ),
                tensor_key(
                    "mid_out",
                    mid_out_t,
                    dims=(
                        DimKey.dynamic(),
                        DimKey.exact(HEADS),
                        DimKey.bucket(num_splits_i),
                        DimKey.exact(D_NOPE),
                    ),
                ),
                tensor_key(
                    "mid_lse",
                    mid_lse_t,
                    dims=(
                        DimKey.dynamic(),
                        DimKey.exact(HEADS),
                        DimKey.bucket(num_splits_i),
                    ),
                ),
                tensor_key("split_arrive", arrive_t, dims=(DimKey.dynamic(),)),
            ]
        )
    if has_extra:
        spec_fields.extend(
            [
                key_field("has_extra", 1),
                key_field("num_main_tiles", int(num_main_tiles)),
                key_field("pbs_extra", int(pbs_extra)),
                key_field("extra_topk_bucket", _topk_bucket(extra_topk)),
                tensor_key(
                    "extra_indices",
                    extra_indices_t,
                    dims=(DimKey.dynamic(), DimKey.bucket(max(extra_topk, 1))),
                ),
            ]
        )
    if fuse_rope:
        spec_fields.extend(
            [
                key_field("split_angles", int(split_angles)),
                tensor_key(
                    "angles", angles_2d, dims=(DimKey.dynamic(), DimKey.exact(64))
                ),
            ]
        )
    spec = KernelCompileSpec.from_fields(
        KERNEL_ID_ROPE if fuse_rope else KERNEL_ID, KERNEL_VERSION, *spec_fields
    )
    if num_splits_i > 1:
        if fuse_mxfp8_out:
            if has_extra:
                entry = (
                    kernel.call_dual_rope_mxfp8 if fuse_rope else kernel.call_dual_mxfp8
                )
            else:
                entry = (
                    kernel.call_single_rope_mxfp8
                    if fuse_rope
                    else kernel.call_single_mxfp8
                )
        elif has_extra:
            entry = kernel.call_dual_rope if fuse_rope else kernel.call_dual
        else:
            entry = kernel.call_single_rope if fuse_rope else kernel.call_single
    elif fuse_mxfp8_wo:
        if has_extra:
            entry = (
                kernel.call_dual_rope_mxfp8_wo
                if fuse_rope
                else kernel.call_dual_mxfp8_wo
            )
        else:
            entry = (
                kernel.call_single_rope_mxfp8_wo
                if fuse_rope
                else kernel.call_single_mxfp8_wo
            )
    elif fuse_mxfp8_out:
        if has_extra:
            entry = kernel.call_dual_rope if fuse_rope else kernel.call_dual
        else:
            entry = kernel.call_single_rope if fuse_rope else kernel.call_single
    elif has_extra:
        entry = kernel.call_dual_rope if fuse_rope else kernel.call_dual
    else:
        entry = kernel.call_single_rope if fuse_rope else kernel

    compiled = launch(entry, compile_spec=spec, compile_args=args, runtime_args=args)
    if compile_only_launches_enabled():
        return H24PrefillLaunch(
            program=compiled,
            num_splits=num_splits_i,
            fuse_rope=fuse_rope,
            fuse_mxfp8_out=fuse_mxfp8_out,
            fuse_mxfp8_wo=fuse_mxfp8_wo,
            mid_out_stride=(
                tuple(int(s) for s in mid_out_t.stride()) if num_splits_i > 1 else None
            ),
            mid_lse_stride=(
                tuple(int(s) for s in mid_lse_t.stride()) if num_splits_i > 1 else None
            ),
        )
    return compiled


def run_h24_prefill(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    sm_scale: float,
    page_block_size: int = 64,
    topk_length: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    lse_out: torch.Tensor | None = None,
    stride_kv_block: int | None = None,
    extra_kv_cache: torch.Tensor | None = None,
    extra_indices: torch.Tensor | None = None,
    extra_topk_length: torch.Tensor | None = None,
    extra_page_block_size: int | None = None,
    stride_extra_kv_block: int | None = None,
    latent_scale: float = 1.0,
    q_angles: torch.Tensor | None = None,
    out_mxfp8_values: torch.Tensor | None = None,
    out_mxfp8_scale_mma: torch.Tensor | None = None,
    inv_rope_angles: torch.Tensor | None = None,
    mxfp8_wo_out: object | None = None,
    positions: torch.Tensor | None = None,
    cos_sin_cache: torch.Tensor | None = None,
    mxfp8_heads_per_group: int | None = None,
    num_splits: int | None = None,
    split_kv: bool = True,
    use_v2: bool = True,
    use_pdl: bool | None = None,
    contig_pv: bool = True,
    predeq_pv: bool = True,
    adaptive_s1: bool = True,
    adaptive_s1_min_live: int = DEFAULT_ADAPTIVE_S1_MIN_LIVE,
    mid_out: torch.Tensor | None = None,
    mid_lse: torch.Tensor | None = None,
    split_arrive: torch.Tensor | None = None,
    prepared: H24PrefillLaunch | None = None,
):
    """High-level typed entrypoint for native SM120 24-head DSV4.1 BF16 MLA prefill."""
    from b12x._lib.compile_plan import compile_only_launches_enabled
    from b12x.attention._shared.mla.cache_layout import (
        cache_base_tensor as _cache_base_tensor,
        cache_block_stride_bytes as _cache_block_stride_bytes,
    )
    from b12x.attention._shared.mla.traits import ModelType

    num_tokens, heads, d_qk = map(int, q.shape)
    if heads != HEADS or d_qk != D_NOPE:
        raise ValueError(
            f"run_h24_prefill expects q [T, 24, 512], got {tuple(q.shape)}"
        )
    device = q.device
    q = q.contiguous()
    topk_indices = topk_indices.contiguous()
    topk = int(topk_indices.shape[1])
    if topk_length is None:
        topk_length = torch.full((num_tokens,), topk, dtype=torch.int32, device=device)
    else:
        topk_length = topk_length.to(device=device, dtype=torch.int32).contiguous()

    fuse_mxfp8_out = out_mxfp8_values is not None or out_mxfp8_scale_mma is not None
    fuse_mxfp8_wo = mxfp8_wo_out is not None
    if fuse_mxfp8_wo and fuse_mxfp8_out:
        raise ValueError(
            "mxfp8_wo_out and out_mxfp8_values/out_mxfp8_scale_mma are mutually exclusive"
        )
    if fuse_mxfp8_wo and output is not None:
        raise ValueError("output and mxfp8_wo_out are mutually exclusive")
    if fuse_mxfp8_out and output is not None:
        raise ValueError(
            "output and out_mxfp8_values/out_mxfp8_scale_mma are mutually exclusive"
        )
    if output is None and not fuse_mxfp8_out and not fuse_mxfp8_wo:
        output = torch.empty(
            (num_tokens, HEADS, D_NOPE), dtype=torch.bfloat16, device=device
        )
    if lse_out is None:
        lse_out = torch.empty((num_tokens, HEADS), dtype=torch.float32, device=device)

    has_extra = extra_kv_cache is not None
    if has_extra and (extra_indices is None or extra_page_block_size is None):
        raise ValueError(
            "extra_kv_cache requires extra_indices and extra_page_block_size"
        )

    if stride_kv_block is None:
        stride_kv_block = _cache_block_stride_bytes(
            kv_cache,
            page_size=int(page_block_size),
            model_type=int(ModelType.DSV41),
            cache_kind="swa",
        )
    kv_flat = _cache_base_tensor(kv_cache)
    num_main_tiles = (topk + BI - 1) // BI
    if has_extra:
        extra_indices_t = extra_indices.contiguous()
        extra_topk = int(extra_indices_t.shape[1])
        extra_len_t = (
            torch.full((num_tokens,), extra_topk, dtype=torch.int32, device=device)
            if extra_topk_length is None
            else extra_topk_length.to(device=device, dtype=torch.int32).contiguous()
        )
        pbs_extra = int(extra_page_block_size)
        if stride_extra_kv_block is None:
            stride_extra_kv_block = _cache_block_stride_bytes(
                extra_kv_cache,
                page_size=pbs_extra,
                model_type=int(ModelType.DSV41),
                cache_kind="indexed",
            )
        extra_kv_flat = _cache_base_tensor(extra_kv_cache)
        num_extra_tiles = (extra_topk + BI - 1) // BI
        num_tiles = num_main_tiles + num_extra_tiles
    else:
        extra_indices_t = topk_indices
        extra_topk = 0
        extra_len_t = topk_length
        pbs_extra = 1
        stride_extra_kv_block = 0
        extra_kv_flat = kv_flat
        num_tiles = num_main_tiles

    has_sink = attn_sink is not None
    attn_sink_t = (
        attn_sink.detach().contiguous() if has_sink else lse_out.as_strided((1,), (1,))
    )

    result = launch_h24_prefill(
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
        float(sm_scale),
        float(latent_scale),
        int(page_block_size),
        topk,
        num_tiles,
        int(stride_kv_block),
        has_sink,
        has_extra,
        extra_topk,
        num_main_tiles,
        pbs_extra,
        int(stride_extra_kv_block),
        angles=q_angles,
        use_pdl=use_pdl,
        use_v2=use_v2,
        contig_pv=contig_pv,
        predeq_pv=predeq_pv,
        num_splits=num_splits,
        split_kv=split_kv,
        adaptive_s1=adaptive_s1,
        adaptive_s1_min_live=adaptive_s1_min_live,
        out_mxfp8_values=out_mxfp8_values,
        out_mxfp8_scale_mma=out_mxfp8_scale_mma,
        inv_rope_angles=inv_rope_angles,
        mxfp8_wo_out=mxfp8_wo_out,
        positions=positions,
        cos_sin_cache=cos_sin_cache,
        mxfp8_heads_per_group=mxfp8_heads_per_group,
        mid_out=mid_out,
        mid_lse=mid_lse,
        split_arrive=split_arrive,
        prepared=prepared,
    )
    if compile_only_launches_enabled():
        return result
    if fuse_mxfp8_wo:
        return mxfp8_wo_out, lse_out
    if fuse_mxfp8_out:
        return out_mxfp8_values, out_mxfp8_scale_mma, lse_out
    return output, lse_out


__all__ = [
    "H24_HEADS",
    "HEADS",
    "IO_THREADS",
    "BLOCK_THREADS",
    "DEFAULT_PREFILL_SPLITS",
    "DEFAULT_PREFILL_SPLITKV_MAX_ROWS",
    "DEFAULT_ADAPTIVE_S1_MIN_LIVE",
    "H24PrefillLaunch",
    "H24PrefillKernel",
    "H24PrefillMxfp8Kernel",
    "H24PrefillSplitKernel",
    "prefill_smem_offsets",
    "resolve_prefill_splits",
    "is_h24_prefill_eligible",
    "launch_h24_prefill",
    "run_h24_prefill",
]
