"""Zero-sync SM120 CuTe DSL kernels for PCIe EP4 token-deduplicated All-to-All.

Implements the five CUDA-graph-capturable kernels backing ``PCIeEpAllToAll`` for
DP-Attention + EP-MoE serving on PCIe P2P multi-GPU boxes (e.g., 4x RTX PRO 6000
Blackwell SM120):

1. ``_EpRoutePlanLaunch``: deterministic warp-ballot token deduplication per peer
   rank, building ``send_counts``, ``send_peer_slot``,
   local-expert masked ``local_topk_ids``, and 16B-aligned compact routing headers
   without global atomics.
2. ``_EpDispatchPushLaunch``: fused single-pass BF16 -> MXFP8 / BF16
   quantize-once + 16B vectorized P2P BAR1 push of only deduplicated remote tokens
   and routing headers, followed by GPU-arrival-fenced ``st.release.sys.global.u64``
   generation-tagged count publication.
3. ``_EpDispatchWaitUnpackLaunch``: system-scope acquire wait on remote peer flags,
   GPU-side ``ep_num_valid_tokens`` / ``recv_offsets`` computation, and contiguous
   unpack into ``ep_values`` / ``ep_scales`` / ``ep_topk_ids`` / ``ep_topk_weights``
   (zero copy for local tokens, zero re-quantization for MXFP8 inputs).
4. ``_EpCombinePushLaunch``: 16B vectorized P2P BAR1 push of remote-token MoE
   partial outputs (lossless ``bf16`` or opt-in ``mxfp8``) back to each owning
   peer, with generation-tagged ``st.release.sys.global.u64`` completion flags.
5. ``_EpCombineWaitReduceLaunch``: system-scope acquire wait + FP32 accumulation
   of local expert partial + remote peer combine payloads + optional fused shared
   expert addend into BF16 output.
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import (
    BFloat16,
    Float32,
    Int32,
    Int64,
    T,
    Uint8,
    Uint32,
    Uint64,
    dsl_user_op,
)

from b12x._lib.intrinsics.atomics import ld_shared_u32, st_shared_u32
from b12x._lib.intrinsics.conversion import (
    cvt_e4m3x4_to_f32x4,
    cvt_e8m0_to_f32,
    cvt_f32x4_to_e4m3x4,
    f16x2_to_f32x2,
    pack_f32x2_to_bf16x2,
    pack_f32x2_to_f16x2,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_v4_u32,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v4_u32,
    st_shared_v4_u32,
)
from ._cute_intrinsics import (
    ld_relaxed_gpu_u32,
    ld_relaxed_sys_global_v4_u32,
    st_relaxed_sys_global_v4_u32,
    sync_threads_after_u32,
    unpack_bf16x2,
)


SUPPORTED_EP_WORLD_SIZES = (2, 4, 8)
SUPPORTED_DISPATCH_CODECS = ("mxfp8", "bf16")
SUPPORTED_COMBINE_CODECS = ("bf16", "mxfp8")
SUPPORTED_EXPERT_LAYOUTS = ("interleaved", "contiguous")
SUPPORTED_NUM_BANKS = (2, 4)

_MXFP8_E4M3_MAX = 448.0
_DEFAULT_THREADS = 256
_FLAG_ALIGN_BYTES = 256
_MAX_STAGED_RECORD_BYTES = 24576


def _peer_for_step(rank: int, step: int, world_size: int) -> int:
    """Return a conflict-free bijective peer schedule (XOR on power-of-2 worlds)."""
    if (world_size & (world_size - 1)) == 0:
        return rank ^ step
    return (rank + step) % world_size


def _combine_should_swap(cnt_a: int, cnt_b: int) -> bool:
    """Return True iff peer ``a`` is materially heavier than peer ``b`` (>1.5x + 32).

    Preserves the exact conflict-free XOR schedule under symmetric decode loads
    while ordering small decoding / zero-live peers strictly ahead of heavy
    prefilling peers under asymmetric ``HeteroSplit`` waves.
    """
    return cnt_a > cnt_b + (cnt_b >> 1) + 32


def _order_combine_peers_by_count(
    rank: int,
    recv_counts: list[int] | tuple[int, ...],
    world_size: int,
    *,
    recv_offsets: list[int] | tuple[int, ...] | None = None,
    max_local_tokens: int | None = None,
    max_ep_tokens: int | None = None,
) -> list[int]:
    """Reference asymmetric ascending peer schedule matching ``_EpCombinePushLaunch``.

    When ``recv_offsets``, ``max_local_tokens``, and/or ``max_ep_tokens`` are
    provided, each peer count is clamped identically to ``_EpCombinePushLaunch``:
    ``max(0, min(raw_cnt, max_local_tokens, max_ep_tokens - max(0, recv_offsets[p])))``.
    """
    peers = [_peer_for_step(rank, step, world_size) for step in range(1, world_size)]
    counts: list[int] = []
    for p in peers:
        cnt = max(0, int(recv_counts[p]))
        if max_local_tokens is not None:
            cnt = min(cnt, int(max_local_tokens))
        if recv_offsets is not None and max_ep_tokens is not None:
            safe_off = max(0, int(recv_offsets[p]))
            cnt = max(0, min(cnt, int(max_ep_tokens) - safe_off))
        counts.append(cnt)
    n = len(peers)
    for _ in range(max(0, n - 1)):
        for j in range(n - 1):
            if _combine_should_swap(counts[j], counts[j + 1]):
                peers[j], peers[j + 1] = peers[j + 1], peers[j]
                counts[j], counts[j + 1] = counts[j + 1], counts[j]
    return peers


def ep_arrived_words(layout: EpSlabLayout) -> int:
    """Number of uint32 slots required in rank-local ``arrived`` scratch.

    Slots ``[0 .. 4 * num_banks)`` store per-bank kernel arrival counters
    (dispatch push, dispatch wait, combine push legacy, combine wait).
    Slots ``[4 * num_banks .. (4 + world_size) * num_banks)`` store per-peer
    combine-push arrival counters enabling immediate per-peer flag release
    without changing ``EpSlabLayout`` IPC slab geometry.
    """
    return (4 + layout.world_size) * layout.num_banks


def _align_up(value: int, alignment: int) -> int:
    return ((int(value) + alignment - 1) // alignment) * alignment


def _validate_wait_threads(owner: str, threads: int) -> int:
    t = int(threads)
    if t < 32 or t > 1024 or (t % 32) != 0:
        raise ValueError(
            f"{owner} requires threads to be a multiple of 32 in 32..1024, got {threads}"
        )
    return t


def _default_push_threads(layout: EpSlabLayout) -> int:
    """Return a warp-aligned CTA size matching dispatch/combine push row width.

    Choosing ``hidden_size // 16`` (320 for H=5120, 448 for H=7168, 256 for
    H=4096) yields ``warps = hidden_size // 512`` so ``groups_k = hidden_size // 32``
    is an exact 2-pass multiple of ``warps * 8`` for MXFP8 quantization and an
    exact 2-vector unrolled transfer for BF16 with zero idle tail warps.
    """
    vec16_count = layout.hidden_size // 16
    if (layout.hidden_size % 512) == 0 and _DEFAULT_THREADS < vec16_count <= 512:
        return vec16_count
    return _DEFAULT_THREADS


def _default_dispatch_push_threads(layout: EpSlabLayout) -> int:
    """Return a warp-aligned CTA size matching dispatch push row width."""
    return _default_push_threads(layout)


def _default_combine_push_threads(layout: EpSlabLayout) -> int:
    """Return a warp-aligned CTA size matching combine push row width."""
    return _default_push_threads(layout)


def _default_dispatch_wait_threads(layout: EpSlabLayout) -> int:
    """Return a warp-aligned CTA size that covers one remote dispatch row in one pass."""
    val_vecs = layout.dispatch_values_bytes // 16
    sc_row_bytes = layout.hidden_size // 32
    if layout.dispatch_scales_bytes > 0 and (sc_row_bytes % 16) != 0:
        return _DEFAULT_THREADS
    sc_vecs = (sc_row_bytes // 16) if layout.dispatch_scales_bytes > 0 else 0
    total_units = val_vecs + sc_vecs + layout.topk
    if _DEFAULT_THREADS < total_units <= 512:
        return _align_up(total_units, 32)
    return _DEFAULT_THREADS


def _default_combine_wait_threads(layout: EpSlabLayout) -> int:
    """Return a warp-aligned CTA size matching combine row width without tail warps."""
    vec16_count = layout.hidden_size // 16
    if (layout.hidden_size % 128) == 0 and _DEFAULT_THREADS < vec16_count <= 512:
        return _align_up(vec16_count, 32)
    return _DEFAULT_THREADS


def route_header_words(topk: int) -> int:
    """Number of u32 words per compact per-token routing header (16B-aligned).

    Each slot packs ``(uint16(f16_weight) << 16) | (int16(local_exp) & 0xffff)``
    into one u32 word; padded to a multiple of 4 words (16 bytes) for vectorized
    16B P2P transfers.
    """
    if topk <= 0 or topk > 16:
        raise ValueError(f"EP topk must be in 1..16, got {topk}")
    return _align_up(topk, 4)


@dataclass(frozen=True)
class EpSlabLayout:
    """Symmetric two-bank IPC slab geometry shared across all EP ranks."""

    world_size: int
    max_local_tokens: int
    hidden_size: int
    topk: int
    dispatch_codec: str
    combine_codec: str
    route_words: int
    dispatch_values_bytes: int
    dispatch_scales_bytes: int
    dispatch_route_bytes: int
    dispatch_record_bytes: int
    combine_values_bytes: int
    combine_scales_bytes: int
    combine_record_bytes: int
    dispatch_recv_offset: int
    combine_recv_offset: int
    dispatch_flags_offset: int
    combine_flags_offset: int
    bank_stride_bytes: int
    total_slab_bytes: int
    num_banks: int = 2

    @classmethod
    def build(
        cls,
        *,
        world_size: int,
        max_local_tokens: int,
        hidden_size: int,
        topk: int,
        dispatch_codec: str = "mxfp8",
        combine_codec: str = "bf16",
        num_banks: int = 2,
    ) -> "EpSlabLayout":
        if world_size not in SUPPORTED_EP_WORLD_SIZES:
            raise ValueError(
                f"EP world_size must be one of {SUPPORTED_EP_WORLD_SIZES}, got {world_size}"
            )
        if num_banks not in SUPPORTED_NUM_BANKS:
            raise ValueError(
                f"EP num_banks must be one of {SUPPORTED_NUM_BANKS}, got {num_banks}"
            )
        if max_local_tokens <= 0:
            raise ValueError(
                f"max_local_tokens must be positive, got {max_local_tokens}"
            )
        if hidden_size <= 0 or hidden_size % 128 != 0:
            raise ValueError(
                f"hidden_size must be a positive multiple of 128, got {hidden_size}"
            )
        if dispatch_codec not in SUPPORTED_DISPATCH_CODECS:
            raise ValueError(
                f"dispatch_codec must be one of {SUPPORTED_DISPATCH_CODECS}, got {dispatch_codec!r}"
            )
        if combine_codec not in SUPPORTED_COMBINE_CODECS:
            raise ValueError(
                f"combine_codec must be one of {SUPPORTED_COMBINE_CODECS}, got {combine_codec!r}"
            )
        r_words = route_header_words(topk)
        r_bytes = r_words * 4
        if dispatch_codec == "mxfp8":
            d_val = hidden_size
            d_sc = _align_up(hidden_size // 32, 16)
        else:
            d_val = hidden_size * 2
            d_sc = 0
        d_rec = _align_up(d_val + d_sc + r_bytes, 16)

        if combine_codec == "mxfp8":
            c_val = hidden_size
            c_sc = _align_up(hidden_size // 32, 16)
        else:
            c_val = hidden_size * 2
            c_sc = 0
        c_rec = _align_up(c_val + c_sc, 16)

        dispatch_recv_bytes = _align_up(
            world_size * max_local_tokens * d_rec, _FLAG_ALIGN_BYTES
        )
        combine_recv_bytes = _align_up(
            world_size * max_local_tokens * c_rec, _FLAG_ALIGN_BYTES
        )
        flags_bytes = _align_up(2 * world_size * 8, _FLAG_ALIGN_BYTES)

        d_off = 0
        c_off = d_off + dispatch_recv_bytes
        df_off = c_off + combine_recv_bytes
        cf_off = df_off + world_size * 8
        bank_stride = df_off + flags_bytes
        return cls(
            world_size=int(world_size),
            max_local_tokens=int(max_local_tokens),
            hidden_size=int(hidden_size),
            topk=int(topk),
            dispatch_codec=dispatch_codec,
            combine_codec=combine_codec,
            route_words=r_words,
            dispatch_values_bytes=d_val,
            dispatch_scales_bytes=d_sc,
            dispatch_route_bytes=r_bytes,
            dispatch_record_bytes=d_rec,
            combine_values_bytes=c_val,
            combine_scales_bytes=c_sc,
            combine_record_bytes=c_rec,
            dispatch_recv_offset=d_off,
            combine_recv_offset=c_off,
            dispatch_flags_offset=df_off,
            combine_flags_offset=cf_off,
            bank_stride_bytes=bank_stride,
            total_slab_bytes=int(num_banks) * bank_stride,
            num_banks=int(num_banks),
        )


# ---------------------------------------------------------------------------
# Minimal PTX intrinsics for zero-sync PCIe BAR1 P2P & warp-ballot scan
# ---------------------------------------------------------------------------


@dsl_user_op
def _fence_acq_rel_sys(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.sys;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_acquire_gpu(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "fence.acquire.gpu;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atom_release_gpu_inc_u32(
    addr: Int64, limit: Uint32, *, loc=None, ip=None
) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint32(limit).ir_value(loc=loc, ip=ip),
            ],
            "atom.release.gpu.global.inc.u32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_relaxed_gpu_u32(addr: Int64, value: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(value).ir_value(loc=loc, ip=ip)],
        "st.relaxed.gpu.global.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_release_sys_global_u64(
    addr: Int64, value: Uint64, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint64(value).ir_value(loc=loc, ip=ip)],
        "st.release.sys.global.u64 [$0], $1;",
        "l,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _spin_wait_acquire_sys_u64(
    addr: Int64, expected_gen: Uint32, *, loc=None, ip=None
) -> Uint32:
    """Spin on system-scope acquire u64 flag until ``(val >> 32) == expected_gen``.

    Returns the lower 32-bit payload minus 1 (exact peer token count).
    """
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint32(expected_gen).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b64 raw;
                .reg .b32 hi, lo;
                .reg .pred done;
            ep_wait_flag:
                ld.acquire.sys.global.u64 raw, [$1];
                mov.b64 {lo, hi}, raw;
                setp.eq.u32 done, hi, $2;
                @done bra ep_wait_done;
                nanosleep.u32 24;
                bra ep_wait_flag;
            ep_wait_done:
                sub.u32 $0, lo, 1;
            }
            """,
            "=r,l,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_relaxed_sys_global_u32(
    addr: Int64, value: Uint32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(value).ir_value(loc=loc, ip=ip)],
        "st.relaxed.sys.global.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_relaxed_sys_global_u32_addr(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """Load one u32 written over PCIe BAR1 P2P at system scope (bypassing stale SM L1)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.relaxed.sys.global.u32 $0, [$1];",
            "=r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _vote_ballot_u32(flag_u32: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(flag_u32).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .pred p;
                setp.ne.u32 p, $1, 0;
                vote.sync.ballot.b32 $0, p, 0xffffffff;
            }
            """,
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _popc_u32(mask: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(mask).ir_value(loc=loc, ip=ip)],
            "popc.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _next_gen_u32(gen: Uint32, *, loc=None, ip=None) -> Uint32:
    """Increment monotonic generation counter, skipping 0 and preserving 2/4-bank parity on wrap."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(gen).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b32 nxt;
                .reg .pred is_zero;
                add.u32 nxt, $1, 1;
                setp.eq.u32 is_zero, nxt, 0;
                selp.u32 $0, 4, nxt, is_zero;
            }
            """,
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pack_u64_flag(gen: Uint32, count_u32: Uint32, *, loc=None, ip=None) -> Uint64:
    """Pack ``(gen << 32) | (count + 1)`` into one u64 system flag."""
    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [
                Uint32(gen).ir_value(loc=loc, ip=ip),
                Uint32(count_u32).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b32 lo;
                add.u32 lo, $2, 1;
                mov.b64 $0, {lo, $1};
            }
            """,
            "=l,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _quantize_mxfp8_words_group32(
    w0: Uint32,
    w1: Uint32,
    w2: Uint32,
    w3: Uint32,
) -> tuple[Uint32, Uint32, Uint32]:
    """Quantize 32 BF16 elements (4 threads x 8 elems, already loaded) to MXFP8."""
    v0, v1 = unpack_bf16x2(w0)
    v2, v3 = unpack_bf16x2(w1)
    v4, v5 = unpack_bf16x2(w2)
    v6, v7 = unpack_bf16x2(w3)

    amax = fmax_f32(fabs_f32(v0), fabs_f32(v1))
    amax = fmax_f32(amax, fmax_f32(fabs_f32(v2), fabs_f32(v3)))
    amax = fmax_f32(amax, fmax_f32(fabs_f32(v4), fabs_f32(v5)))
    amax = fmax_f32(amax, fmax_f32(fabs_f32(v6), fabs_f32(v7)))
    amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
    amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))

    _, scale_byte = pow2_ceil_ue8m0(amax * Float32(1.0 / _MXFP8_E4M3_MAX))
    inv_scale = ue8m0_to_output_scale(scale_byte)
    q_lo = cvt_f32x4_to_e4m3x4(
        v0 * inv_scale, v1 * inv_scale, v2 * inv_scale, v3 * inv_scale
    )
    q_hi = cvt_f32x4_to_e4m3x4(
        v4 * inv_scale, v5 * inv_scale, v6 * inv_scale, v7 * inv_scale
    )
    return q_lo, q_hi, scale_byte


def _quantize_mxfp8_group32(
    src_row_addr: Int64,
    group_idx: Int32,
    lane4: Int32,
) -> tuple[Uint32, Uint32, Uint32]:
    """Quantize 32 contiguous BF16 elements (4 threads x 8 elems) to MXFP8.

    Returns ``(e4m3_lo4_u32, e4m3_hi4_u32, ue8m0_scale_byte_u32)``.
    """
    k0 = Int64(group_idx) * Int64(32) + Int64(lane4) * Int64(8)
    w0, w1, w2, w3 = ld_global_v4_u32(src_row_addr + k0 * Int64(2))
    return _quantize_mxfp8_words_group32(w0, w1, w2, w3)


# ---------------------------------------------------------------------------
# Kernel 1: Deterministic Token-Deduplicated EP Route Plan
# ---------------------------------------------------------------------------


class _EpRoutePlanLaunch:
    """Single-CTA deterministic token deduplication & local-expert masking."""

    def __init__(
        self,
        *,
        world_size: int,
        my_rank: int,
        local_experts: int,
        topk: int,
        interleaved: bool = True,
        threads: int = _DEFAULT_THREADS,
        use_pdl: bool = False,
    ) -> None:
        if world_size not in SUPPORTED_EP_WORLD_SIZES:
            raise ValueError(f"unsupported world_size={world_size}")
        if not 0 <= my_rank < world_size:
            raise ValueError(
                f"my_rank={my_rank} out of range for world_size={world_size}"
            )
        if not 1 <= local_experts <= 32768:
            raise ValueError(f"local_experts must be in 1..32768, got {local_experts}")
        if threads != 256:
            raise ValueError("_EpRoutePlanLaunch requires threads == 256")
        self._world = int(world_size)
        self._rank = int(my_rank)
        self._local_experts = int(local_experts)
        self._total_experts = int(local_experts) * int(world_size)
        self._topk = int(topk)
        self._route_words = route_header_words(topk)
        self._interleaved = bool(interleaved)
        self._threads = int(threads)
        self._warps = self._threads // 32
        self._use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        topk_ids_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        live_local_ptr: cute.Pointer,
        send_counts_ptr: cute.Pointer,
        send_peer_slot_ptr: cute.Pointer,
        local_topk_ids_ptr: cute.Pointer,
        local_topk_weights_ptr: cute.Pointer,
        send_route_meta_ptr: cute.Pointer,
        max_local_tokens: Int32,
        stream: cuda.CUstream,
    ) -> None:
        layout_m = cutlass.max(Int32(1), max_local_tokens)
        topk_ids = cute.make_tensor(
            topk_ids_ptr, cute.make_ordered_layout((layout_m, self._topk), order=(1, 0))
        )
        topk_weights = cute.make_tensor(
            topk_weights_ptr,
            cute.make_ordered_layout((layout_m, self._topk), order=(1, 0)),
        )
        live_local = cute.make_tensor(live_local_ptr, cute.make_layout((1,)))
        send_counts = cute.make_tensor(
            send_counts_ptr, cute.make_layout((self._world,))
        )
        send_peer_slot = cute.make_tensor(
            send_peer_slot_ptr,
            cute.make_ordered_layout((layout_m, self._world), order=(1, 0)),
        )
        local_topk_ids = cute.make_tensor(
            local_topk_ids_ptr,
            cute.make_ordered_layout((layout_m, self._topk), order=(1, 0)),
        )
        local_topk_weights = cute.make_tensor(
            local_topk_weights_ptr,
            cute.make_ordered_layout((layout_m, self._topk), order=(1, 0)),
        )
        send_route_meta = cute.make_tensor(
            send_route_meta_ptr,
            cute.make_ordered_layout(
                (self._world, layout_m, self._route_words), order=(2, 1, 0)
            ),
        )
        self.kernel(
            topk_ids,
            topk_weights,
            live_local,
            send_counts,
            send_peer_slot,
            local_topk_ids,
            local_topk_weights,
            send_route_meta,
            max_local_tokens,
        ).launch(
            grid=(1, 1, 1),
            block=[self._threads, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self._use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        live_local: cute.Tensor,
        send_counts: cute.Tensor,
        send_peer_slot: cute.Tensor,
        local_topk_ids: cute.Tensor,
        local_topk_weights: cute.Tensor,
        send_route_meta: cute.Tensor,
        max_local_tokens: Int32,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        lane_mask = (Uint32(1) << Uint32(lane)) - Uint32(1)
        smem = cutlass.memory.SmemAllocator()
        warp_totals = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8, 8)), 16)
        peer_running = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), 16)
        s_n_live = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), 16)

        if tid < Int32(8):
            peer_running[tid] = Int32(0)
        if cutlass.const_expr(self._use_pdl):
            # Wait for upstream router/TopK (`topk_ids`, `topk_weights`, `live_local`)
            # before reading them, then launch `_EpDispatchPushLaunch` onto free SMs
            # so its SMEM padding init overlaps route planning.
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        if tid == Int32(0):
            raw_live = live_local[0].to(Int32)
            s_n_live[0] = cutlass.max(Int32(0), cutlass.min(raw_live, max_local_tokens))
        cute.arch.sync_threads()

        n_live = s_n_live[0]

        reg_owner = cute.make_rmem_tensor((self._topk,), Int32)
        reg_local_e = cute.make_rmem_tensor((self._topk,), Int32)
        reg_w_h16 = cute.make_rmem_tensor((self._topk,), Uint32)
        reg_lane_off = cute.make_rmem_tensor((self._world,), Int32)
        reg_need = cute.make_rmem_tensor((self._world,), Uint32)
        reg_base_p = cute.make_rmem_tensor((self._world,), Int32)

        rmeta_base = get_ptr_as_int64(send_route_meta, Int64(0))
        chunk_base = Int32(0)
        while chunk_base < n_live:
            t = chunk_base + tid
            in_bounds = t < n_live
            peer_mask = Uint32(0)
            if in_bounds:
                for k in cutlass.range_constexpr(self._topk):
                    raw_e = topk_ids[t, k].to(Int32)
                    w_f32 = topk_weights[t, k].to(Float32)
                    owner_k = Int32(-1)
                    local_e_k = Int32(-1)
                    local_e_out = Int32(-1)
                    if raw_e >= Int32(0) and raw_e < Int32(self._total_experts):
                        if cutlass.const_expr(self._interleaved):
                            owner_k = raw_e % Int32(self._world)
                            local_e_k = raw_e // Int32(self._world)
                        else:
                            owner_k = raw_e // Int32(self._local_experts)
                            local_e_k = raw_e - owner_k * Int32(self._local_experts)
                        peer_mask = peer_mask | (Uint32(1) << Uint32(owner_k))
                        if owner_k == Int32(self._rank):
                            local_e_out = local_e_k
                    reg_owner[k] = owner_k
                    reg_local_e[k] = local_e_k
                    reg_w_h16[k] = (
                        pack_f32x2_to_f16x2(w_f32, Float32(0.0)) & Uint32(0xFFFF)
                    ) << Uint32(16)
                    local_topk_ids[t, k] = local_e_out
                    local_topk_weights[t, k] = w_f32
                send_peer_slot[t, Int32(self._rank)] = t

            # Snapshot peer_running & compute warp ballots for ALL peers before sync_threads().
            for p in cutlass.range_constexpr(self._world):
                if cutlass.const_expr(p != self._rank):
                    reg_base_p[p] = peer_running[p]
                    need_u32 = Uint32(0)
                    if in_bounds and ((peer_mask >> Uint32(p)) & Uint32(1)) != Uint32(
                        0
                    ):
                        need_u32 = Uint32(1)
                    ballot = _vote_ballot_u32(need_u32)
                    reg_need[p] = need_u32
                    reg_lane_off[p] = Int32(_popc_u32(ballot & lane_mask))
                    warp_cnt = Int32(_popc_u32(ballot))
                    if lane == Int32(0):
                        warp_totals[p, warp] = warp_cnt
            cute.arch.sync_threads()

            # Scatter slots & vectorized 16B route headers for all peers using cached registers.
            for p in cutlass.range_constexpr(self._world):
                if cutlass.const_expr(p != self._rank):
                    warp_base = Int32(0)
                    chunk_total = Int32(0)
                    for w_idx in cutlass.range_constexpr(8):
                        wt = warp_totals[p, w_idx]
                        if w_idx < warp:
                            warp_base = warp_base + wt
                        chunk_total = chunk_total + wt
                    base_p = reg_base_p[p]

                    if in_bounds:
                        if reg_need[p] != Uint32(0):
                            slot = base_p + warp_base + reg_lane_off[p]
                            send_peer_slot[t, p] = slot
                            dst_meta_row = rmeta_base + (
                                Int64(p) * Int64(max_local_tokens) + Int64(slot)
                            ) * Int64(self._route_words * 4)
                            for vec_idx in cutlass.range_constexpr(
                                self._route_words // 4
                            ):
                                k0 = vec_idx * 4
                                words = []
                                for lane_w in cutlass.range_constexpr(4):
                                    kk = k0 + lane_w
                                    if cutlass.const_expr(kk < self._topk):
                                        pe = (
                                            reg_local_e[kk]
                                            if reg_owner[kk] == Int32(p)
                                            else Int32(-1)
                                        )
                                        pw = reg_w_h16[kk] | (
                                            Uint32(pe) & Uint32(0xFFFF)
                                        )
                                        words.append(pw)
                                    else:
                                        words.append(Uint32(0x0000FFFF))
                                st_global_v4_u32(
                                    dst_meta_row + Int64(vec_idx * 16),
                                    words[0],
                                    words[1],
                                    words[2],
                                    words[3],
                                )
                        else:
                            send_peer_slot[t, p] = Int32(-1)
                    if tid == Int32(0):
                        peer_running[p] = base_p + chunk_total
            cute.arch.sync_threads()
            chunk_base = chunk_base + Int32(self._threads)

        if tid < Int32(self._world):
            sc_val = (
                n_live.to(Uint32)
                if tid == Int32(self._rank)
                else peer_running[tid].to(Uint32)
            )
            _st_relaxed_gpu_u32(
                get_ptr_as_int64(send_counts, Int64(tid)),
                sc_val,
            )


# ---------------------------------------------------------------------------
# Kernel 2: Fused Quantize-Once + 16B Vectorized PCIe BAR1 Dispatch Push
# ---------------------------------------------------------------------------


class _EpDispatchPushLaunch:
    """Quantize local BF16 rows once and push deduplicated rows to remote peers."""

    def __init__(
        self,
        *,
        layout: EpSlabLayout,
        my_rank: int,
        threads: int = _DEFAULT_THREADS,
        use_pdl: bool = False,
    ) -> None:
        if not 0 <= my_rank < layout.world_size:
            raise ValueError(f"my_rank={my_rank} out of range")
        self._layout = layout
        self._rank = int(my_rank)
        self._threads = _validate_wait_threads("_EpDispatchPushLaunch", threads)
        self._use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        live_local_ptr: cute.Pointer,
        send_counts_ptr: cute.Pointer,
        send_peer_slot_ptr: cute.Pointer,
        send_route_meta_ptr: cute.Pointer,
        ep_values_ptr: cute.Pointer,
        ep_scales_ptr: cute.Pointer,
        peer_slabs_ptr: cute.Pointer,
        epoch_state_ptr: cute.Pointer,
        arrived_ptr: cute.Pointer,
        max_local_tokens: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        lay = self._layout
        layout_m = cutlass.max(Int32(1), max_local_tokens)
        layout_ep = Int32(lay.world_size) * layout_m
        x = cute.make_tensor(
            x_ptr, cute.make_ordered_layout((layout_m, lay.hidden_size), order=(1, 0))
        )
        live_local = cute.make_tensor(live_local_ptr, cute.make_layout((1,)))
        send_counts = cute.make_tensor(
            send_counts_ptr, cute.make_layout((lay.world_size,))
        )
        send_peer_slot = cute.make_tensor(
            send_peer_slot_ptr,
            cute.make_ordered_layout((layout_m, lay.world_size), order=(1, 0)),
        )
        send_route_meta = cute.make_tensor(
            send_route_meta_ptr,
            cute.make_ordered_layout(
                (lay.world_size, layout_m, lay.route_words), order=(2, 1, 0)
            ),
        )
        ep_values = cute.make_tensor(
            ep_values_ptr,
            cute.make_ordered_layout(
                (layout_ep, lay.dispatch_values_bytes), order=(1, 0)
            ),
        )
        scale_cols = max(1, lay.hidden_size // 32)
        ep_scales = cute.make_tensor(
            ep_scales_ptr,
            cute.make_ordered_layout((layout_ep, scale_cols), order=(1, 0)),
        )
        peer_slabs = cute.make_tensor(
            peer_slabs_ptr, cute.make_layout((lay.world_size,))
        )
        epoch_state = cute.make_tensor(epoch_state_ptr, cute.make_layout((4,)))
        arrived = cute.make_tensor(arrived_ptr, cute.make_layout((4 * lay.num_banks,)))
        self.kernel(
            x,
            live_local,
            send_counts,
            send_peer_slot,
            send_route_meta,
            ep_values,
            ep_scales,
            peer_slabs,
            epoch_state,
            arrived,
            max_local_tokens,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self._threads, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self._use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        live_local: cute.Tensor,
        send_counts: cute.Tensor,
        send_peer_slot: cute.Tensor,
        send_route_meta: cute.Tensor,
        ep_values: cute.Tensor,
        ep_scales: cute.Tensor,
        peer_slabs: cute.Tensor,
        epoch_state: cute.Tensor,
        arrived: cute.Tensor,
        max_local_tokens: Int32,
    ) -> None:
        lay = self._layout
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        subgroup = lane // Int32(4)
        lane4 = lane % Int32(4)

        x_base = get_ptr_as_int64(x, Int64(0))
        ep_val_base = get_ptr_as_int64(ep_values, Int64(0))
        ep_sc_base = get_ptr_as_int64(ep_scales, Int64(0))
        rmeta_base = get_ptr_as_int64(send_route_meta, Int64(0))

        groups_k = lay.hidden_size // 32
        sc_words = groups_k // 4
        sc_padded_words = lay.dispatch_scales_bytes // 4
        sc_u32_cap = (groups_k + 15) // 16 * 4
        row_stride_x = Int64(lay.hidden_size * 2)
        row_stride_val = Int64(lay.dispatch_values_bytes)
        peer_rank_off = Int64(lay.dispatch_recv_offset) + Int64(
            self._rank * lay.max_local_tokens * lay.dispatch_record_bytes
        )

        payload_bytes = lay.dispatch_values_bytes + lay.dispatch_scales_bytes
        stage_payload = (
            payload_bytes <= _MAX_STAGED_RECORD_BYTES and payload_bytes % 16 == 0
        )
        double_buf = stage_payload and (2 * payload_bytes) <= _MAX_STAGED_RECORD_BYTES
        buf_count = 2 if double_buf else 1
        payload_u32_words = (payload_bytes // 4) * buf_count if stage_payload else 4
        payload_vecs = payload_bytes // 16
        route_vecs = lay.route_words // 4
        rec_route_off = Int64(payload_bytes)
        warps = self._threads // 32
        g_step = warps * 8
        single_pass_burst = stage_payload and self._threads >= (
            payload_vecs + route_vecs
        )

        smem = cutlass.memory.SmemAllocator()
        s_scales_u32 = smem.allocate_tensor(
            cutlass.Uint32,
            cute.make_layout(
                (
                    4
                    if (lay.dispatch_codec != "mxfp8" or stage_payload)
                    else max(4, sc_u32_cap),
                )
            ),
            16,
        )
        s_n_live = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), 16)
        s_payload_u32 = smem.allocate_tensor(
            cutlass.Uint32, cute.make_layout((payload_u32_words,)), 16
        )
        payload_smem_base = shared_ptr_to_u32(s_payload_u32.iterator)

        if cutlass.const_expr(
            stage_payload
            and lay.dispatch_codec == "mxfp8"
            and sc_padded_words > sc_words
        ):
            pad_cnt = sc_padded_words - sc_words
            if tid < Int32(pad_cnt):
                pad_off = Int32(lay.dispatch_values_bytes) + (
                    Int32(sc_words) + tid
                ) * Int32(4)
                for b in cutlass.range_constexpr(buf_count):
                    st_shared_u32(
                        payload_smem_base + Int32(b * payload_bytes) + pad_off,
                        Uint32(0),
                    )
        if cutlass.const_expr(self._use_pdl):
            # Must wait before reading epoch_state[0], peer_slabs, live_local, or
            # `_EpRoutePlanLaunch` outputs so back-to-back PDL collectives never race.
            cute.arch.griddepcontrol_wait()

        epoch_addr = get_ptr_as_int64(epoch_state, Int64(0))
        gen = sync_threads_after_u32(ld_relaxed_gpu_u32(epoch_addr))
        bank = Int64(gen & Uint32(lay.num_banks - 1))
        bank_off = bank * Int64(lay.bank_stride_bytes)

        reg_peer_slabs = cute.make_rmem_tensor((lay.world_size,), Int64)
        for p in cutlass.range_constexpr(lay.world_size):
            if cutlass.const_expr(p != self._rank):
                reg_peer_slabs[p] = peer_slabs[p].to(Int64) + bank_off + peer_rank_off
            else:
                reg_peer_slabs[p] = Int64(0)

        if tid == Int32(0):
            raw_live = live_local[0].to(Int32)
            s_n_live[0] = cutlass.max(Int32(0), cutlass.min(raw_live, max_local_tokens))
        cute.arch.sync_threads()

        n_live = s_n_live[0]
        reg_peer_slot = cute.make_rmem_tensor((lay.world_size,), Int32)
        reg_peer_rec = cute.make_rmem_tensor((lay.world_size,), Int64)
        buf_idx = Int32(0)

        t = Int32(bidx)
        while t < n_live:
            for p in cutlass.range_constexpr(lay.world_size):
                if cutlass.const_expr(p != self._rank):
                    sl = send_peer_slot[t, Int32(p)].to(Int32)
                    reg_peer_slot[p] = sl
                    if sl >= Int32(0):
                        reg_peer_rec[p] = reg_peer_slabs[p] + Int64(sl) * Int64(
                            lay.dispatch_record_bytes
                        )
                    else:
                        reg_peer_rec[p] = Int64(0)
                else:
                    reg_peer_slot[p] = Int32(-1)
                    reg_peer_rec[p] = Int64(0)

            cur_smem_base = (
                payload_smem_base + buf_idx * Int32(payload_bytes)
                if cutlass.const_expr(double_buf)
                else payload_smem_base
            )
            src_row = x_base + Int64(t) * row_stride_x
            dst_local_val = ep_val_base + Int64(t) * row_stride_val
            dst_local_sc = ep_sc_base + Int64(t) * Int64(groups_k)

            if cutlass.const_expr(lay.dispatch_codec == "mxfp8"):
                if cutlass.const_expr(stage_payload and (groups_k % (2 * g_step)) == 0):
                    # Exact 2-pass unrolled BF16 load prefetch (2x MLP).
                    warp_g0 = warp * Int32(8)
                    while warp_g0 < Int32(groups_k):
                        g_idx0 = warp_g0 + subgroup
                        g_idx1 = g_idx0 + Int32(g_step)
                        k0_0 = Int64(g_idx0) * Int64(32) + Int64(lane4) * Int64(8)
                        k0_1 = Int64(g_idx1) * Int64(32) + Int64(lane4) * Int64(8)
                        a0, a1, a2, a3 = ld_global_v4_u32(src_row + k0_0 * Int64(2))
                        b0, b1, b2, b3 = ld_global_v4_u32(src_row + k0_1 * Int64(2))

                        q_lo0, q_hi0, sc_b0 = _quantize_mxfp8_words_group32(
                            a0, a1, a2, a3
                        )
                        p_lo0 = cute.arch.shuffle_sync_bfly(q_lo0, offset=1)
                        p_hi0 = cute.arch.shuffle_sync_bfly(q_hi0, offset=1)
                        if (lane4 & Int32(1)) == Int32(0):
                            val_off0 = Int64(g_idx0) * Int64(32) + Int64(
                                lane4 >> Int32(1)
                            ) * Int64(16)
                            st_global_v4_u32(
                                dst_local_val + val_off0, q_lo0, q_hi0, p_lo0, p_hi0
                            )
                            st_shared_v4_u32(
                                cur_smem_base + Int32(val_off0),
                                q_lo0,
                                q_hi0,
                                p_lo0,
                                p_hi0,
                            )
                        sc_sh0 = cute.arch.shuffle_sync(
                            sc_b0, offset=0, mask_and_clamp=0x1F
                        )
                        sc_sh1 = cute.arch.shuffle_sync(
                            sc_b0, offset=4, mask_and_clamp=0x1F
                        )
                        sc_sh2 = cute.arch.shuffle_sync(
                            sc_b0, offset=8, mask_and_clamp=0x1F
                        )
                        sc_sh3 = cute.arch.shuffle_sync(
                            sc_b0, offset=12, mask_and_clamp=0x1F
                        )
                        sc_sh4 = cute.arch.shuffle_sync(
                            sc_b0, offset=16, mask_and_clamp=0x1F
                        )
                        sc_sh5 = cute.arch.shuffle_sync(
                            sc_b0, offset=20, mask_and_clamp=0x1F
                        )
                        sc_sh6 = cute.arch.shuffle_sync(
                            sc_b0, offset=24, mask_and_clamp=0x1F
                        )
                        sc_sh7 = cute.arch.shuffle_sync(
                            sc_b0, offset=28, mask_and_clamp=0x1F
                        )
                        if lane == Int32(0):
                            sc_w0 = (
                                (sc_sh0 & Uint32(0xFF))
                                | ((sc_sh1 & Uint32(0xFF)) << Uint32(8))
                                | ((sc_sh2 & Uint32(0xFF)) << Uint32(16))
                                | ((sc_sh3 & Uint32(0xFF)) << Uint32(24))
                            )
                            sc_w1 = (
                                (sc_sh4 & Uint32(0xFF))
                                | ((sc_sh5 & Uint32(0xFF)) << Uint32(8))
                                | ((sc_sh6 & Uint32(0xFF)) << Uint32(16))
                                | ((sc_sh7 & Uint32(0xFF)) << Uint32(24))
                            )
                            sc_addr0 = (
                                cur_smem_base
                                + Int32(lay.dispatch_values_bytes)
                                + ((warp_g0 >> Int32(2)) << Int32(2))
                            )
                            st_shared_u32(sc_addr0, sc_w0)
                            st_shared_u32(sc_addr0 + Int32(4), sc_w1)

                        q_lo1, q_hi1, sc_b1 = _quantize_mxfp8_words_group32(
                            b0, b1, b2, b3
                        )
                        p_lo1 = cute.arch.shuffle_sync_bfly(q_lo1, offset=1)
                        p_hi1 = cute.arch.shuffle_sync_bfly(q_hi1, offset=1)
                        if (lane4 & Int32(1)) == Int32(0):
                            val_off1 = Int64(g_idx1) * Int64(32) + Int64(
                                lane4 >> Int32(1)
                            ) * Int64(16)
                            st_global_v4_u32(
                                dst_local_val + val_off1, q_lo1, q_hi1, p_lo1, p_hi1
                            )
                            st_shared_v4_u32(
                                cur_smem_base + Int32(val_off1),
                                q_lo1,
                                q_hi1,
                                p_lo1,
                                p_hi1,
                            )
                        sc_sh0 = cute.arch.shuffle_sync(
                            sc_b1, offset=0, mask_and_clamp=0x1F
                        )
                        sc_sh1 = cute.arch.shuffle_sync(
                            sc_b1, offset=4, mask_and_clamp=0x1F
                        )
                        sc_sh2 = cute.arch.shuffle_sync(
                            sc_b1, offset=8, mask_and_clamp=0x1F
                        )
                        sc_sh3 = cute.arch.shuffle_sync(
                            sc_b1, offset=12, mask_and_clamp=0x1F
                        )
                        sc_sh4 = cute.arch.shuffle_sync(
                            sc_b1, offset=16, mask_and_clamp=0x1F
                        )
                        sc_sh5 = cute.arch.shuffle_sync(
                            sc_b1, offset=20, mask_and_clamp=0x1F
                        )
                        sc_sh6 = cute.arch.shuffle_sync(
                            sc_b1, offset=24, mask_and_clamp=0x1F
                        )
                        sc_sh7 = cute.arch.shuffle_sync(
                            sc_b1, offset=28, mask_and_clamp=0x1F
                        )
                        if lane == Int32(0):
                            sc_w0 = (
                                (sc_sh0 & Uint32(0xFF))
                                | ((sc_sh1 & Uint32(0xFF)) << Uint32(8))
                                | ((sc_sh2 & Uint32(0xFF)) << Uint32(16))
                                | ((sc_sh3 & Uint32(0xFF)) << Uint32(24))
                            )
                            sc_w1 = (
                                (sc_sh4 & Uint32(0xFF))
                                | ((sc_sh5 & Uint32(0xFF)) << Uint32(8))
                                | ((sc_sh6 & Uint32(0xFF)) << Uint32(16))
                                | ((sc_sh7 & Uint32(0xFF)) << Uint32(24))
                            )
                            sc_addr1 = (
                                cur_smem_base
                                + Int32(lay.dispatch_values_bytes)
                                + (((warp_g0 + Int32(g_step)) >> Int32(2)) << Int32(2))
                            )
                            st_shared_u32(sc_addr1, sc_w0)
                            st_shared_u32(sc_addr1 + Int32(4), sc_w1)
                        warp_g0 = warp_g0 + Int32(2 * g_step)
                else:
                    warp_g0 = warp * Int32(8)
                    while warp_g0 < Int32(groups_k):
                        g_idx = warp_g0 + subgroup
                        in_g = g_idx < Int32(groups_k)
                        safe_g = cutlass.min(g_idx, Int32(groups_k - 1))
                        q_lo, q_hi, sc_byte = _quantize_mxfp8_group32(
                            src_row, safe_g, lane4
                        )
                        pair_lo0 = cute.arch.shuffle_sync_bfly(q_lo, offset=1)
                        pair_hi0 = cute.arch.shuffle_sync_bfly(q_hi, offset=1)
                        if (lane4 & Int32(1)) == Int32(0) and in_g:
                            val_off = Int64(g_idx) * Int64(32) + Int64(
                                lane4 >> Int32(1)
                            ) * Int64(16)
                            st_global_v4_u32(
                                dst_local_val + val_off, q_lo, q_hi, pair_lo0, pair_hi0
                            )
                            if cutlass.const_expr(stage_payload):
                                st_shared_v4_u32(
                                    cur_smem_base + Int32(val_off),
                                    q_lo,
                                    q_hi,
                                    pair_lo0,
                                    pair_hi0,
                                )
                            else:
                                for step in cutlass.range_constexpr(1, lay.world_size):
                                    p = _peer_for_step(self._rank, step, lay.world_size)
                                    p_rec = reg_peer_rec[p]
                                    if p_rec != Int64(0):
                                        st_relaxed_sys_global_v4_u32(
                                            p_rec + val_off,
                                            q_lo,
                                            q_hi,
                                            pair_lo0,
                                            pair_hi0,
                                        )
                        sc_sh0 = cute.arch.shuffle_sync(
                            sc_byte, offset=0, mask_and_clamp=0x1F
                        )
                        sc_sh1 = cute.arch.shuffle_sync(
                            sc_byte, offset=4, mask_and_clamp=0x1F
                        )
                        sc_sh2 = cute.arch.shuffle_sync(
                            sc_byte, offset=8, mask_and_clamp=0x1F
                        )
                        sc_sh3 = cute.arch.shuffle_sync(
                            sc_byte, offset=12, mask_and_clamp=0x1F
                        )
                        sc_sh4 = cute.arch.shuffle_sync(
                            sc_byte, offset=16, mask_and_clamp=0x1F
                        )
                        sc_sh5 = cute.arch.shuffle_sync(
                            sc_byte, offset=20, mask_and_clamp=0x1F
                        )
                        sc_sh6 = cute.arch.shuffle_sync(
                            sc_byte, offset=24, mask_and_clamp=0x1F
                        )
                        sc_sh7 = cute.arch.shuffle_sync(
                            sc_byte, offset=28, mask_and_clamp=0x1F
                        )
                        if lane == Int32(0):
                            sc_w0 = (
                                (sc_sh0 & Uint32(0xFF))
                                | ((sc_sh1 & Uint32(0xFF)) << Uint32(8))
                                | ((sc_sh2 & Uint32(0xFF)) << Uint32(16))
                                | ((sc_sh3 & Uint32(0xFF)) << Uint32(24))
                            )
                            sc_w1 = (
                                (sc_sh4 & Uint32(0xFF))
                                | ((sc_sh5 & Uint32(0xFF)) << Uint32(8))
                                | ((sc_sh6 & Uint32(0xFF)) << Uint32(16))
                                | ((sc_sh7 & Uint32(0xFF)) << Uint32(24))
                            )
                            w_idx_s = warp_g0 >> Int32(2)
                            if cutlass.const_expr(stage_payload):
                                sc_addr = (
                                    cur_smem_base
                                    + Int32(lay.dispatch_values_bytes)
                                    + (w_idx_s << Int32(2))
                                )
                                st_shared_u32(sc_addr, sc_w0)
                                if warp_g0 + Int32(4) < Int32(groups_k):
                                    st_shared_u32(sc_addr + Int32(4), sc_w1)
                            else:
                                s_scales_u32[w_idx_s] = sc_w0
                                if warp_g0 + Int32(4) < Int32(groups_k):
                                    s_scales_u32[w_idx_s + Int32(1)] = sc_w1
                        warp_g0 = warp_g0 + Int32(g_step)

                if cutlass.const_expr(not stage_payload):
                    cute.arch.sync_threads()
                    if cutlass.const_expr(groups_k % 16 == 0):
                        sc_vecs = groups_k // 16
                        sv = tid
                        while sv < Int32(sc_vecs):
                            s0 = s_scales_u32[sv * Int32(4)]
                            s1 = s_scales_u32[sv * Int32(4) + Int32(1)]
                            s2 = s_scales_u32[sv * Int32(4) + Int32(2)]
                            s3 = s_scales_u32[sv * Int32(4) + Int32(3)]
                            sv_off = Int64(sv) * Int64(16)
                            st_global_v4_u32(dst_local_sc + sv_off, s0, s1, s2, s3)
                            for step in cutlass.range_constexpr(1, lay.world_size):
                                p = _peer_for_step(self._rank, step, lay.world_size)
                                p_rec = reg_peer_rec[p]
                                if p_rec != Int64(0):
                                    st_relaxed_sys_global_v4_u32(
                                        p_rec
                                        + Int64(lay.dispatch_values_bytes)
                                        + sv_off,
                                        s0,
                                        s1,
                                        s2,
                                        s3,
                                    )
                            sv = sv + Int32(self._threads)
                    else:
                        sw = tid
                        while sw < Int32(sc_words):
                            sw_off = Int64(sw) * Int64(4)
                            sw_val = s_scales_u32[sw]
                            st_global_u32(dst_local_sc + sw_off, sw_val)
                            for step in cutlass.range_constexpr(1, lay.world_size):
                                p = _peer_for_step(self._rank, step, lay.world_size)
                                p_rec = reg_peer_rec[p]
                                if p_rec != Int64(0):
                                    _st_relaxed_sys_global_u32(
                                        p_rec
                                        + Int64(lay.dispatch_values_bytes)
                                        + sw_off,
                                        sw_val,
                                    )
                            sw = sw + Int32(self._threads)
            else:
                vec_count = lay.dispatch_values_bytes // 16
                v = tid
                while v < Int32(vec_count):
                    b_off = Int64(v) * Int64(16)
                    w0, w1, w2, w3 = ld_global_v4_u32(src_row + b_off)
                    st_global_v4_u32(dst_local_val + b_off, w0, w1, w2, w3)
                    if cutlass.const_expr(stage_payload):
                        st_shared_v4_u32(cur_smem_base + Int32(b_off), w0, w1, w2, w3)
                    else:
                        for step in cutlass.range_constexpr(1, lay.world_size):
                            p = _peer_for_step(self._rank, step, lay.world_size)
                            p_rec = reg_peer_rec[p]
                            if p_rec != Int64(0):
                                st_relaxed_sys_global_v4_u32(
                                    p_rec + b_off, w0, w1, w2, w3
                                )
                    v = v + Int32(self._threads)

            # Burst contiguous payload + 16B-aligned routing header one peer at a
            # time in bijective XOR/rotated order to avoid PCIe receiver incast
            # and remote BAR1 write-combining fragmentation.
            if cutlass.const_expr(stage_payload):
                cute.arch.sync_threads()
                if cutlass.const_expr(lay.dispatch_codec == "mxfp8"):
                    if cutlass.const_expr(groups_k % 16 == 0):
                        sc_vecs = groups_k // 16
                        sv = tid
                        while sv < Int32(sc_vecs):
                            sv_off = Int32(sv) * Int32(16)
                            s0, s1, s2, s3 = ld_shared_v4_u32(
                                cur_smem_base
                                + Int32(lay.dispatch_values_bytes)
                                + sv_off
                            )
                            st_global_v4_u32(
                                dst_local_sc + Int64(sv_off), s0, s1, s2, s3
                            )
                            sv = sv + Int32(self._threads)
                    else:
                        sw = tid
                        while sw < Int32(sc_words):
                            sw_off = Int32(sw) * Int32(4)
                            sw_val = ld_shared_u32(
                                cur_smem_base
                                + Int32(lay.dispatch_values_bytes)
                                + sw_off
                            )
                            st_global_u32(dst_local_sc + Int64(sw_off), sw_val)
                            sw = sw + Int32(self._threads)
                for step in cutlass.range_constexpr(1, lay.world_size):
                    p = _peer_for_step(self._rank, step, lay.world_size)
                    p_rec = reg_peer_rec[p]
                    if p_rec != Int64(0):
                        if cutlass.const_expr(single_pass_burst):
                            if tid < Int32(payload_vecs):
                                pb_off = tid * Int32(16)
                                pw0, pw1, pw2, pw3 = ld_shared_v4_u32(
                                    cur_smem_base + pb_off
                                )
                                st_relaxed_sys_global_v4_u32(
                                    p_rec + Int64(pb_off), pw0, pw1, pw2, pw3
                                )
                            elif tid < Int32(payload_vecs + route_vecs):
                                rv = tid - Int32(payload_vecs)
                                r_vec_off = Int64(rv) * Int64(16)
                                slot = reg_peer_slot[p]
                                src_meta = (
                                    rmeta_base
                                    + (Int64(p) * Int64(max_local_tokens) + Int64(slot))
                                    * Int64(lay.route_words * 4)
                                    + r_vec_off
                                )
                                m0, m1, m2, m3 = ld_global_v4_u32(src_meta)
                                st_relaxed_sys_global_v4_u32(
                                    p_rec + rec_route_off + r_vec_off, m0, m1, m2, m3
                                )
                        else:
                            pv = tid
                            while pv < Int32(payload_vecs):
                                pb_off = Int32(pv) * Int32(16)
                                pw0, pw1, pw2, pw3 = ld_shared_v4_u32(
                                    cur_smem_base + pb_off
                                )
                                st_relaxed_sys_global_v4_u32(
                                    p_rec + Int64(pb_off), pw0, pw1, pw2, pw3
                                )
                                pv = pv + Int32(self._threads)
                            if tid < Int32(route_vecs):
                                r_vec_off = Int64(tid) * Int64(16)
                                slot = reg_peer_slot[p]
                                src_meta = (
                                    rmeta_base
                                    + (Int64(p) * Int64(max_local_tokens) + Int64(slot))
                                    * Int64(lay.route_words * 4)
                                    + r_vec_off
                                )
                                m0, m1, m2, m3 = ld_global_v4_u32(src_meta)
                                st_relaxed_sys_global_v4_u32(
                                    p_rec + rec_route_off + r_vec_off, m0, m1, m2, m3
                                )
                if cutlass.const_expr(double_buf):
                    buf_idx = Int32(1) - buf_idx
                else:
                    cute.arch.sync_threads()
            else:
                if tid < Int32(route_vecs):
                    r_vec_off = Int64(tid) * Int64(16)
                    for step in cutlass.range_constexpr(1, lay.world_size):
                        p = _peer_for_step(self._rank, step, lay.world_size)
                        p_rec = reg_peer_rec[p]
                        if p_rec != Int64(0):
                            slot = reg_peer_slot[p]
                            src_meta = (
                                rmeta_base
                                + (Int64(p) * Int64(max_local_tokens) + Int64(slot))
                                * Int64(lay.route_words * 4)
                                + r_vec_off
                            )
                            m0, m1, m2, m3 = ld_global_v4_u32(src_meta)
                            st_relaxed_sys_global_v4_u32(
                                p_rec + rec_route_off + r_vec_off, m0, m1, m2, m3
                            )
                cute.arch.sync_threads()
            t = t + Int32(gdim)

        cute.arch.sync_threads()
        if tid == Int32(0):
            _fence_acq_rel_sys()
            arr_addr = get_ptr_as_int64(arrived, bank)
            prior = _atom_release_gpu_inc_u32(arr_addr, Uint32(gdim) - Uint32(1))
            if prior == Uint32(gdim) - Uint32(1):
                _fence_acquire_gpu()
                _st_relaxed_gpu_u32(epoch_addr, _next_gen_u32(gen))
                for step in cutlass.range_constexpr(1, lay.world_size):
                    p = _peer_for_step(self._rank, step, lay.world_size)
                    flag_addr = (
                        peer_slabs[p].to(Int64)
                        + bank_off
                        + Int64(lay.dispatch_flags_offset + self._rank * 8)
                    )
                    cnt_p = ld_relaxed_gpu_u32(get_ptr_as_int64(send_counts, Int64(p)))
                    _st_release_sys_global_u64(flag_addr, _pack_u64_flag(gen, cnt_p))
        if cutlass.const_expr(self._use_pdl):
            # Launch downstream kernel only after arrival, epoch_state[0] advance,
            # and all remote BAR1 dispatch flags are published by the final CTA.
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# Kernel 3: Dispatch Acquire-Wait & Contiguous EP Assembly
# ---------------------------------------------------------------------------


class _EpDispatchWaitUnpackLaunch:
    """Wait on remote peer flags, compute ep_num_valid_tokens, and unpack remote rows."""

    def __init__(
        self,
        *,
        layout: EpSlabLayout,
        my_rank: int,
        threads: int = _DEFAULT_THREADS,
        use_pdl: bool = False,
    ) -> None:
        if not 0 <= my_rank < layout.world_size:
            raise ValueError(f"my_rank={my_rank} out of range")
        self._layout = layout
        self._rank = int(my_rank)
        self._threads = _validate_wait_threads("_EpDispatchWaitUnpackLaunch", threads)
        self._use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        local_slab_ptr: cute.Pointer,
        local_count_ptr: cute.Pointer,
        ep_values_ptr: cute.Pointer,
        ep_scales_ptr: cute.Pointer,
        ep_topk_ids_ptr: cute.Pointer,
        ep_topk_weights_ptr: cute.Pointer,
        recv_counts_ptr: cute.Pointer,
        recv_offsets_ptr: cute.Pointer,
        ep_valid_tokens_ptr: cute.Pointer,
        ep_overflow_ptr: cute.Pointer,
        epoch_state_ptr: cute.Pointer,
        arrived_ptr: cute.Pointer,
        max_ep_tokens: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        lay = self._layout
        layout_ep = cutlass.max(Int32(1), max_ep_tokens)
        local_slab = cute.make_tensor(
            local_slab_ptr, cute.make_layout((lay.total_slab_bytes,))
        )
        local_count = cute.make_tensor(local_count_ptr, cute.make_layout((1,)))
        ep_values = cute.make_tensor(
            ep_values_ptr,
            cute.make_ordered_layout(
                (layout_ep, lay.dispatch_values_bytes), order=(1, 0)
            ),
        )
        scale_cols = max(1, lay.hidden_size // 32)
        ep_scales = cute.make_tensor(
            ep_scales_ptr,
            cute.make_ordered_layout((layout_ep, scale_cols), order=(1, 0)),
        )
        ep_topk_ids = cute.make_tensor(
            ep_topk_ids_ptr,
            cute.make_ordered_layout((layout_ep, lay.topk), order=(1, 0)),
        )
        ep_topk_weights = cute.make_tensor(
            ep_topk_weights_ptr,
            cute.make_ordered_layout((layout_ep, lay.topk), order=(1, 0)),
        )
        recv_counts = cute.make_tensor(
            recv_counts_ptr, cute.make_layout((lay.world_size,))
        )
        recv_offsets = cute.make_tensor(
            recv_offsets_ptr, cute.make_layout((lay.world_size,))
        )
        ep_valid_tokens = cute.make_tensor(ep_valid_tokens_ptr, cute.make_layout((1,)))
        ep_overflow = cute.make_tensor(ep_overflow_ptr, cute.make_layout((1,)))
        epoch_state = cute.make_tensor(epoch_state_ptr, cute.make_layout((4,)))
        arrived = cute.make_tensor(arrived_ptr, cute.make_layout((4 * lay.num_banks,)))
        self.kernel(
            local_slab,
            local_count,
            ep_values,
            ep_scales,
            ep_topk_ids,
            ep_topk_weights,
            recv_counts,
            recv_offsets,
            ep_valid_tokens,
            ep_overflow,
            epoch_state,
            arrived,
            max_ep_tokens,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self._threads, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self._use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        local_slab: cute.Tensor,
        local_count: cute.Tensor,
        ep_values: cute.Tensor,
        ep_scales: cute.Tensor,
        ep_topk_ids: cute.Tensor,
        ep_topk_weights: cute.Tensor,
        recv_counts: cute.Tensor,
        recv_offsets: cute.Tensor,
        ep_valid_tokens: cute.Tensor,
        ep_overflow: cute.Tensor,
        epoch_state: cute.Tensor,
        arrived: cute.Tensor,
        max_ep_tokens: Int32,
    ) -> None:
        lay = self._layout
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)

        smem = cutlass.memory.SmemAllocator()
        s_counts = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), 16)
        s_offsets = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), 16)
        s_total = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), 16)

        if cutlass.const_expr(self._use_pdl):
            # Must wait before reading epoch_state[1], spinning on remote flags, or
            # reading local_count/ep_values so back-to-back PDL collectives never race
            # on epoch slots or starve SMs ahead of upstream flag publication.
            cute.arch.griddepcontrol_wait()

        epoch_addr = get_ptr_as_int64(epoch_state, Int64(1))
        gen = sync_threads_after_u32(ld_relaxed_gpu_u32(epoch_addr))
        bank = Int64(gen & Uint32(lay.num_banks - 1))
        slab_base = get_ptr_as_int64(local_slab, Int64(0)) + bank * Int64(
            lay.bank_stride_bytes
        )

        if tid < Int32(lay.world_size):
            if tid == Int32(self._rank):
                raw_live = ld_relaxed_gpu_u32(
                    get_ptr_as_int64(local_count, Int64(0))
                ).to(Int32)
                s_counts[tid] = cutlass.max(
                    Int32(0), cutlass.min(raw_live, Int32(lay.max_local_tokens))
                )
            else:
                flag_addr = (
                    slab_base + Int64(lay.dispatch_flags_offset) + Int64(tid) * Int64(8)
                )
                cnt = Int32(_spin_wait_acquire_sys_u64(flag_addr, gen))
                s_counts[tid] = cutlass.max(
                    Int32(0), cutlass.min(cnt, Int32(lay.max_local_tokens))
                )
        cute.arch.sync_threads()

        if tid == Int32(0):
            s_offsets[Int32(self._rank)] = Int32(0)
            local_req = s_counts[Int32(self._rank)]
            local_safe = cutlass.max(Int32(0), cutlass.min(local_req, max_ep_tokens))
            dropped = cutlass.max(Int32(0), local_req - local_safe)
            s_counts[Int32(self._rank)] = local_safe
            running = local_safe
            for r in cutlass.range_constexpr(lay.world_size):
                if cutlass.const_expr(r != self._rank):
                    s_offsets[r] = running
                    r_req = s_counts[r]
                    r_safe = cutlass.max(
                        Int32(0), cutlass.min(r_req, max_ep_tokens - running)
                    )
                    dropped = dropped + cutlass.max(Int32(0), r_req - r_safe)
                    s_counts[r] = r_safe
                    running = running + r_safe
            s_total[0] = running
            if Int32(bidx) == Int32(0):
                for r in cutlass.range_constexpr(lay.world_size):
                    recv_counts[r] = s_counts[r]
                    recv_offsets[r] = s_offsets[r]
                ep_valid_tokens[0] = running
                ep_overflow[0] = dropped
        cute.arch.sync_threads()

        ep_val_base = get_ptr_as_int64(ep_values, Int64(0))
        ep_sc_base = get_ptr_as_int64(ep_scales, Int64(0))
        val_vecs = lay.dispatch_values_bytes // 16
        sc_row_bytes = lay.hidden_size // 32
        sc_u32_words = sc_row_bytes // 4
        sc_vecs = (sc_row_bytes // 16) if lay.dispatch_scales_bytes > 0 else 0
        meta_start = val_vecs + sc_vecs
        total_units = meta_start + lay.topk
        use_fused_single_pass = self._threads >= total_units and (
            lay.dispatch_scales_bytes == 0 or sc_row_bytes % 16 == 0
        )
        rec_stride = Int64(lay.dispatch_record_bytes)
        val_stride = Int64(lay.dispatch_values_bytes)
        sc_stride = Int64(sc_row_bytes)
        rmeta_base_off = Int64(lay.dispatch_values_bytes + lay.dispatch_scales_bytes)
        gdim_i32 = Int32(gdim)
        gdim_i64 = Int64(gdim)
        step2 = gdim_i32 + gdim_i32

        for r in cutlass.range_constexpr(lay.world_size):
            if cutlass.const_expr(r != self._rank):
                r_cnt = s_counts[r]
                r_off = s_offsets[r]
                r_cnt_safe = cutlass.max(
                    Int32(0), cutlass.min(r_cnt, max_ep_tokens - r_off)
                )
                r_src_base = (
                    slab_base
                    + Int64(lay.dispatch_recv_offset)
                    + Int64(r * lay.max_local_tokens * lay.dispatch_record_bytes)
                )
                i = Int32(bidx)
                if cutlass.const_expr(use_fused_single_pass):
                    # Partition values, 16B scale vectors, and routing metadata across
                    # disjoint lanes so each token finishes in one pass with 2-row ILP.
                    pair_limit = r_cnt_safe - gdim_i32
                    if tid < Int32(val_vecs):
                        b_off = Int64(tid) * Int64(16)
                        rec_step = gdim_i64 * rec_stride
                        val_step = gdim_i64 * val_stride
                        while i < pair_limit:
                            rec0 = r_src_base + Int64(i) * rec_stride + b_off
                            dst0 = ep_val_base + Int64(r_off + i) * val_stride + b_off
                            w0, w1, w2, w3 = ld_relaxed_sys_global_v4_u32(rec0)
                            u0, u1, u2, u3 = ld_relaxed_sys_global_v4_u32(
                                rec0 + rec_step
                            )
                            st_global_v4_u32(dst0, w0, w1, w2, w3)
                            st_global_v4_u32(dst0 + val_step, u0, u1, u2, u3)
                            i = i + step2
                        if i < r_cnt_safe:
                            rec0 = r_src_base + Int64(i) * rec_stride + b_off
                            dst0 = ep_val_base + Int64(r_off + i) * val_stride + b_off
                            w0, w1, w2, w3 = ld_relaxed_sys_global_v4_u32(rec0)
                            st_global_v4_u32(dst0, w0, w1, w2, w3)
                    else:
                        if cutlass.const_expr(sc_vecs > 0):
                            if tid < Int32(meta_start):
                                s_off = Int64(tid - Int32(val_vecs)) * Int64(16)
                                src_s_off = val_stride + s_off
                                rec_step = gdim_i64 * rec_stride
                                sc_step = gdim_i64 * sc_stride
                                while i < pair_limit:
                                    rec0 = (
                                        r_src_base + Int64(i) * rec_stride + src_s_off
                                    )
                                    dst0 = (
                                        ep_sc_base
                                        + Int64(r_off + i) * sc_stride
                                        + s_off
                                    )
                                    sw0, sw1, sw2, sw3 = ld_relaxed_sys_global_v4_u32(
                                        rec0
                                    )
                                    su0, su1, su2, su3 = ld_relaxed_sys_global_v4_u32(
                                        rec0 + rec_step
                                    )
                                    st_global_v4_u32(dst0, sw0, sw1, sw2, sw3)
                                    st_global_v4_u32(dst0 + sc_step, su0, su1, su2, su3)
                                    i = i + step2
                                if i < r_cnt_safe:
                                    rec0 = (
                                        r_src_base + Int64(i) * rec_stride + src_s_off
                                    )
                                    dst0 = (
                                        ep_sc_base
                                        + Int64(r_off + i) * sc_stride
                                        + s_off
                                    )
                                    sw0, sw1, sw2, sw3 = ld_relaxed_sys_global_v4_u32(
                                        rec0
                                    )
                                    st_global_v4_u32(dst0, sw0, sw1, sw2, sw3)
                            else:
                                if tid < Int32(total_units):
                                    m_idx = tid - Int32(meta_start)
                                    m_off = rmeta_base_off + Int64(m_idx) * Int64(4)
                                    rec_step = gdim_i64 * rec_stride
                                    while i < pair_limit:
                                        rec0 = (
                                            r_src_base + Int64(i) * rec_stride + m_off
                                        )
                                        packed0 = _ld_relaxed_sys_global_u32_addr(rec0)
                                        packed1 = _ld_relaxed_sys_global_u32_addr(
                                            rec0 + rec_step
                                        )
                                        raw0 = Int32(packed0 & Uint32(0xFFFF))
                                        exp0 = (
                                            raw0 - Int32(65536)
                                            if raw0 >= Int32(32768)
                                            else raw0
                                        )
                                        w_lo0, _ = f16x2_to_f32x2(packed0 >> Uint32(16))
                                        raw1 = Int32(packed1 & Uint32(0xFFFF))
                                        exp1 = (
                                            raw1 - Int32(65536)
                                            if raw1 >= Int32(32768)
                                            else raw1
                                        )
                                        w_lo1, _ = f16x2_to_f32x2(packed1 >> Uint32(16))
                                        dst_row0 = r_off + i
                                        dst_row1 = dst_row0 + gdim_i32
                                        ep_topk_ids[dst_row0, m_idx] = exp0
                                        ep_topk_weights[dst_row0, m_idx] = w_lo0
                                        ep_topk_ids[dst_row1, m_idx] = exp1
                                        ep_topk_weights[dst_row1, m_idx] = w_lo1
                                        i = i + step2
                                    if i < r_cnt_safe:
                                        rec0 = (
                                            r_src_base + Int64(i) * rec_stride + m_off
                                        )
                                        packed0 = _ld_relaxed_sys_global_u32_addr(rec0)
                                        raw0 = Int32(packed0 & Uint32(0xFFFF))
                                        exp0 = (
                                            raw0 - Int32(65536)
                                            if raw0 >= Int32(32768)
                                            else raw0
                                        )
                                        w_lo0, _ = f16x2_to_f32x2(packed0 >> Uint32(16))
                                        dst_row0 = r_off + i
                                        ep_topk_ids[dst_row0, m_idx] = exp0
                                        ep_topk_weights[dst_row0, m_idx] = w_lo0
                        else:
                            if tid < Int32(total_units):
                                m_idx = tid - Int32(meta_start)
                                m_off = rmeta_base_off + Int64(m_idx) * Int64(4)
                                rec_step = gdim_i64 * rec_stride
                                while i < pair_limit:
                                    rec0 = r_src_base + Int64(i) * rec_stride + m_off
                                    packed0 = _ld_relaxed_sys_global_u32_addr(rec0)
                                    packed1 = _ld_relaxed_sys_global_u32_addr(
                                        rec0 + rec_step
                                    )
                                    raw0 = Int32(packed0 & Uint32(0xFFFF))
                                    exp0 = (
                                        raw0 - Int32(65536)
                                        if raw0 >= Int32(32768)
                                        else raw0
                                    )
                                    w_lo0, _ = f16x2_to_f32x2(packed0 >> Uint32(16))
                                    raw1 = Int32(packed1 & Uint32(0xFFFF))
                                    exp1 = (
                                        raw1 - Int32(65536)
                                        if raw1 >= Int32(32768)
                                        else raw1
                                    )
                                    w_lo1, _ = f16x2_to_f32x2(packed1 >> Uint32(16))
                                    dst_row0 = r_off + i
                                    dst_row1 = dst_row0 + gdim_i32
                                    ep_topk_ids[dst_row0, m_idx] = exp0
                                    ep_topk_weights[dst_row0, m_idx] = w_lo0
                                    ep_topk_ids[dst_row1, m_idx] = exp1
                                    ep_topk_weights[dst_row1, m_idx] = w_lo1
                                    i = i + step2
                                if i < r_cnt_safe:
                                    rec0 = r_src_base + Int64(i) * rec_stride + m_off
                                    packed0 = _ld_relaxed_sys_global_u32_addr(rec0)
                                    raw0 = Int32(packed0 & Uint32(0xFFFF))
                                    exp0 = (
                                        raw0 - Int32(65536)
                                        if raw0 >= Int32(32768)
                                        else raw0
                                    )
                                    w_lo0, _ = f16x2_to_f32x2(packed0 >> Uint32(16))
                                    dst_row0 = r_off + i
                                    ep_topk_ids[dst_row0, m_idx] = exp0
                                    ep_topk_weights[dst_row0, m_idx] = w_lo0
                else:
                    while i < r_cnt_safe:
                        rec_addr = r_src_base + Int64(i) * rec_stride
                        dst_row = r_off + i
                        dst_val_addr = ep_val_base + Int64(dst_row) * val_stride
                        v = tid
                        while v < Int32(val_vecs):
                            b_off = Int64(v) * Int64(16)
                            w0, w1, w2, w3 = ld_relaxed_sys_global_v4_u32(
                                rec_addr + b_off
                            )
                            st_global_v4_u32(dst_val_addr + b_off, w0, w1, w2, w3)
                            v = v + Int32(self._threads)
                        if cutlass.const_expr(lay.dispatch_scales_bytes > 0):
                            dst_sc_addr = ep_sc_base + Int64(dst_row) * sc_stride
                            s_base = rec_addr + val_stride
                            if cutlass.const_expr(sc_row_bytes % 16 == 0):
                                sv = tid
                                while sv < Int32(sc_vecs):
                                    s_off = Int64(sv) * Int64(16)
                                    sw0, sw1, sw2, sw3 = ld_relaxed_sys_global_v4_u32(
                                        s_base + s_off
                                    )
                                    st_global_v4_u32(
                                        dst_sc_addr + s_off, sw0, sw1, sw2, sw3
                                    )
                                    sv = sv + Int32(self._threads)
                            else:
                                sw = tid
                                while sw < Int32(sc_u32_words):
                                    s_off = Int64(sw) * Int64(4)
                                    st_global_u32(
                                        dst_sc_addr + s_off,
                                        _ld_relaxed_sys_global_u32_addr(s_base + s_off),
                                    )
                                    sw = sw + Int32(self._threads)
                        if tid < Int32(lay.topk):
                            rmeta_addr = (
                                rec_addr + rmeta_base_off + Int64(tid) * Int64(4)
                            )
                            packed_slot = _ld_relaxed_sys_global_u32_addr(rmeta_addr)
                            raw_i16 = Int32(packed_slot & Uint32(0xFFFF))
                            exp_id = (
                                raw_i16 - Int32(65536)
                                if raw_i16 >= Int32(32768)
                                else raw_i16
                            )
                            w_lo, _ = f16x2_to_f32x2(packed_slot >> Uint32(16))
                            ep_topk_ids[dst_row, tid] = exp_id
                            ep_topk_weights[dst_row, tid] = w_lo
                        i = i + gdim_i32

        # Mask unused tail rows [total_ep_tokens .. max_ep_tokens) with -1 so stale
        # route IDs from a wider prior CUDA graph replay can never execute.
        # Flatten across all threads in the grid for coalesced full-warp 32-bit stores.
        total_ep = s_total[0]
        ep_ids_base = get_ptr_as_int64(ep_topk_ids, Int64(0))
        ep_w_base = get_ptr_as_int64(ep_topk_weights, Int64(0))
        tail_end = max_ep_tokens * Int32(lay.topk)
        tail_stride = Int32(gdim) * Int32(self._threads)
        tail_idx = total_ep * Int32(lay.topk) + Int32(bidx) * Int32(self._threads) + tid
        while tail_idx < tail_end:
            byte_off = Int64(tail_idx) * Int64(4)
            st_global_u32(ep_ids_base + byte_off, Uint32(0xFFFFFFFF))
            st_global_u32(ep_w_base + byte_off, Uint32(0))
            tail_idx = tail_idx + tail_stride

        cute.arch.sync_threads()
        if tid == Int32(0):
            arr_addr = get_ptr_as_int64(arrived, Int64(lay.num_banks) + bank)
            prior = _atom_release_gpu_inc_u32(arr_addr, Uint32(gdim) - Uint32(1))
            if prior == Uint32(gdim) - Uint32(1):
                _fence_acquire_gpu()
                _st_relaxed_gpu_u32(epoch_addr, _next_gen_u32(gen))
        if cutlass.const_expr(self._use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# Kernel 4: EP Combine Push (MXFP8 or Lossless BF16)
# ---------------------------------------------------------------------------


class _EpCombinePushLaunch:
    """Push remote tokens' local-expert outputs back to their owning peers."""

    def __init__(
        self,
        *,
        layout: EpSlabLayout,
        my_rank: int,
        threads: int = _DEFAULT_THREADS,
        use_pdl: bool = False,
        per_peer_release: bool = False,
    ) -> None:
        if not 0 <= my_rank < layout.world_size:
            raise ValueError(f"my_rank={my_rank} out of range")
        self._layout = layout
        self._rank = int(my_rank)
        self._threads = _validate_wait_threads("_EpCombinePushLaunch", threads)
        self._use_pdl = bool(use_pdl)
        self._per_peer_release = bool(per_peer_release)

    @cute.jit
    def __call__(
        self,
        ep_out_ptr: cute.Pointer,
        recv_counts_ptr: cute.Pointer,
        recv_offsets_ptr: cute.Pointer,
        peer_slabs_ptr: cute.Pointer,
        epoch_state_ptr: cute.Pointer,
        arrived_ptr: cute.Pointer,
        max_ep_tokens: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        lay = self._layout
        layout_ep = cutlass.max(Int32(1), max_ep_tokens)
        ep_out = cute.make_tensor(
            ep_out_ptr,
            cute.make_ordered_layout((layout_ep, lay.hidden_size), order=(1, 0)),
        )
        recv_counts = cute.make_tensor(
            recv_counts_ptr, cute.make_layout((lay.world_size,))
        )
        recv_offsets = cute.make_tensor(
            recv_offsets_ptr, cute.make_layout((lay.world_size,))
        )
        peer_slabs = cute.make_tensor(
            peer_slabs_ptr, cute.make_layout((lay.world_size,))
        )
        epoch_state = cute.make_tensor(epoch_state_ptr, cute.make_layout((4,)))
        arrived_len = (
            ep_arrived_words(lay) if self._per_peer_release else 4 * lay.num_banks
        )
        arrived = cute.make_tensor(arrived_ptr, cute.make_layout((arrived_len,)))
        self.kernel(
            ep_out,
            recv_counts,
            recv_offsets,
            peer_slabs,
            epoch_state,
            arrived,
            max_ep_tokens,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self._threads, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self._use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        ep_out: cute.Tensor,
        recv_counts: cute.Tensor,
        recv_offsets: cute.Tensor,
        peer_slabs: cute.Tensor,
        epoch_state: cute.Tensor,
        arrived: cute.Tensor,
        max_ep_tokens: Int32,
    ) -> None:
        lay = self._layout
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        subgroup = lane // Int32(4)
        lane4 = lane % Int32(4)

        ep_out_base = get_ptr_as_int64(ep_out, Int64(0))
        row_stride_bf16 = Int64(lay.hidden_size * 2)
        peer_rank_off = Int64(lay.combine_recv_offset) + Int64(
            self._rank * lay.max_local_tokens * lay.combine_record_bytes
        )
        groups_k = lay.hidden_size // 32
        sc_words = groups_k // 4
        sc_padded_words = lay.combine_scales_bytes // 4
        sc_u32_cap = (groups_k + 15) // 16 * 4
        stage_combine = (
            lay.combine_codec == "mxfp8"
            and lay.combine_record_bytes <= _MAX_STAGED_RECORD_BYTES
            and lay.combine_record_bytes % 16 == 0
        )
        double_buf = (
            stage_combine and (2 * lay.combine_record_bytes) <= _MAX_STAGED_RECORD_BYTES
        )
        buf_count = 2 if double_buf else 1
        comb_u32_words = (
            (lay.combine_record_bytes // 4) * buf_count if stage_combine else 4
        )
        comb_vecs = lay.combine_record_bytes // 16
        warps = self._threads // 32
        g_step = warps * 8
        single_pass_comb = stage_combine and self._threads >= comb_vecs
        smem = cutlass.memory.SmemAllocator()
        s_scales_u32 = smem.allocate_tensor(
            cutlass.Uint32,
            cute.make_layout(
                (
                    4
                    if (lay.combine_codec != "mxfp8" or stage_combine)
                    else max(4, sc_u32_cap),
                )
            ),
            16,
        )
        s_comb_u32 = smem.allocate_tensor(
            cutlass.Uint32, cute.make_layout((comb_u32_words,)), 16
        )
        s_peer_order = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), 16)
        s_peer_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), 16)
        s_peer_off = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), 16)
        comb_smem_base = shared_ptr_to_u32(s_comb_u32.iterator)
        if cutlass.const_expr(stage_combine and sc_padded_words > sc_words):
            pad_cnt = sc_padded_words - sc_words
            if tid < Int32(pad_cnt):
                pad_off = Int32(lay.combine_values_bytes) + (
                    Int32(sc_words) + tid
                ) * Int32(4)
                for b in cutlass.range_constexpr(buf_count):
                    st_shared_u32(
                        comb_smem_base + Int32(b * lay.combine_record_bytes) + pad_off,
                        Uint32(0),
                    )
        if cutlass.const_expr(self._use_pdl):
            # Must wait before reading epoch_state[2], `ep_out`, `recv_counts`, and
            # `recv_offsets` so back-to-back PDL collectives never race.
            cute.arch.griddepcontrol_wait()

        epoch_addr = get_ptr_as_int64(epoch_state, Int64(2))
        gen = sync_threads_after_u32(ld_relaxed_gpu_u32(epoch_addr))
        bank = Int64(gen & Uint32(lay.num_banks - 1))
        bank_off = bank * Int64(lay.bank_stride_bytes)
        # Compute deterministic peer push order in SMEM (0 extra registers):
        # starts from conflict-free XOR `_peer_for_step` and stably moves materially
        # smaller peers (>1.5x + 32 lighter) ahead of heavy prefill peers so decoding
        # ranks under HeteroSplit never block behind 3-to-1 BAR1 prefill incast.
        num_peers = lay.world_size - 1
        if tid == Int32(0):
            for idx in cutlass.range_constexpr(num_peers):
                pr = _peer_for_step(self._rank, idx + 1, lay.world_size)
                raw_cnt = recv_counts[pr].to(Int32)
                safe_off = cutlass.max(Int32(0), recv_offsets[pr].to(Int32))
                safe_cnt = cutlass.max(
                    Int32(0),
                    cutlass.min(
                        cutlass.min(raw_cnt, Int32(lay.max_local_tokens)),
                        max_ep_tokens - safe_off,
                    ),
                )
                s_peer_order[idx] = Int32(pr)
                s_peer_cnt[idx] = safe_cnt
                s_peer_off[idx] = safe_off
            if cutlass.const_expr(num_peers > 1):
                for _pass in cutlass.range_constexpr(num_peers - 1):
                    for j in cutlass.range_constexpr(num_peers - 1):
                        ca = s_peer_cnt[j]
                        cb = s_peer_cnt[j + 1]
                        if ca > cb + (cb >> Int32(1)) + Int32(32):
                            pa = s_peer_order[j]
                            pb = s_peer_order[j + 1]
                            oa = s_peer_off[j]
                            ob = s_peer_off[j + 1]
                            s_peer_order[j] = pb
                            s_peer_order[j + 1] = pa
                            s_peer_cnt[j] = cb
                            s_peer_cnt[j + 1] = ca
                            s_peer_off[j] = ob
                            s_peer_off[j + 1] = oa
        cute.arch.sync_threads()

        buf_idx = Int32(0)
        p_idx = Int32(0)
        while p_idx < Int32(num_peers):
            r = s_peer_order[p_idx]
            r_cnt_safe = s_peer_cnt[p_idx]
            r_off = s_peer_off[p_idx]
            p_base = peer_slabs[r].to(Int64) + bank_off + peer_rank_off
            i = Int32(bidx)
            while i < r_cnt_safe:
                src_row = ep_out_base + Int64(r_off + i) * row_stride_bf16
                dst_rec = p_base + Int64(i) * Int64(lay.combine_record_bytes)
                if cutlass.const_expr(lay.combine_codec == "mxfp8"):
                    cur_smem_base = (
                        comb_smem_base + buf_idx * Int32(lay.combine_record_bytes)
                        if cutlass.const_expr(double_buf)
                        else comb_smem_base
                    )
                    if cutlass.const_expr(
                        stage_combine and (groups_k % (2 * g_step)) == 0
                    ):
                        # Exact 2-pass unrolled BF16 load prefetch (2x MLP).
                        warp_g0 = warp * Int32(8)
                        while warp_g0 < Int32(groups_k):
                            g_idx0 = warp_g0 + subgroup
                            g_idx1 = g_idx0 + Int32(g_step)
                            k0_0 = Int64(g_idx0) * Int64(32) + Int64(lane4) * Int64(8)
                            k0_1 = Int64(g_idx1) * Int64(32) + Int64(lane4) * Int64(8)
                            a0, a1, a2, a3 = ld_global_v4_u32(src_row + k0_0 * Int64(2))
                            b0, b1, b2, b3 = ld_global_v4_u32(src_row + k0_1 * Int64(2))

                            q_lo0, q_hi0, sc_b0 = _quantize_mxfp8_words_group32(
                                a0, a1, a2, a3
                            )
                            p_lo0 = cute.arch.shuffle_sync_bfly(q_lo0, offset=1)
                            p_hi0 = cute.arch.shuffle_sync_bfly(q_hi0, offset=1)
                            if (lane4 & Int32(1)) == Int32(0):
                                val_off0 = Int32(g_idx0) * Int32(32) + (
                                    lane4 >> Int32(1)
                                ) * Int32(16)
                                st_shared_v4_u32(
                                    cur_smem_base + val_off0,
                                    q_lo0,
                                    q_hi0,
                                    p_lo0,
                                    p_hi0,
                                )
                            sc_sh0 = cute.arch.shuffle_sync(
                                sc_b0, offset=0, mask_and_clamp=0x1F
                            )
                            sc_sh1 = cute.arch.shuffle_sync(
                                sc_b0, offset=4, mask_and_clamp=0x1F
                            )
                            sc_sh2 = cute.arch.shuffle_sync(
                                sc_b0, offset=8, mask_and_clamp=0x1F
                            )
                            sc_sh3 = cute.arch.shuffle_sync(
                                sc_b0, offset=12, mask_and_clamp=0x1F
                            )
                            sc_sh4 = cute.arch.shuffle_sync(
                                sc_b0, offset=16, mask_and_clamp=0x1F
                            )
                            sc_sh5 = cute.arch.shuffle_sync(
                                sc_b0, offset=20, mask_and_clamp=0x1F
                            )
                            sc_sh6 = cute.arch.shuffle_sync(
                                sc_b0, offset=24, mask_and_clamp=0x1F
                            )
                            sc_sh7 = cute.arch.shuffle_sync(
                                sc_b0, offset=28, mask_and_clamp=0x1F
                            )
                            if lane == Int32(0):
                                sc_w0 = (
                                    (sc_sh0 & Uint32(0xFF))
                                    | ((sc_sh1 & Uint32(0xFF)) << Uint32(8))
                                    | ((sc_sh2 & Uint32(0xFF)) << Uint32(16))
                                    | ((sc_sh3 & Uint32(0xFF)) << Uint32(24))
                                )
                                sc_w1 = (
                                    (sc_sh4 & Uint32(0xFF))
                                    | ((sc_sh5 & Uint32(0xFF)) << Uint32(8))
                                    | ((sc_sh6 & Uint32(0xFF)) << Uint32(16))
                                    | ((sc_sh7 & Uint32(0xFF)) << Uint32(24))
                                )
                                sc_addr0 = (
                                    cur_smem_base
                                    + Int32(lay.combine_values_bytes)
                                    + ((warp_g0 >> Int32(2)) << Int32(2))
                                )
                                st_shared_u32(sc_addr0, sc_w0)
                                st_shared_u32(sc_addr0 + Int32(4), sc_w1)

                            q_lo1, q_hi1, sc_b1 = _quantize_mxfp8_words_group32(
                                b0, b1, b2, b3
                            )
                            p_lo1 = cute.arch.shuffle_sync_bfly(q_lo1, offset=1)
                            p_hi1 = cute.arch.shuffle_sync_bfly(q_hi1, offset=1)
                            if (lane4 & Int32(1)) == Int32(0):
                                val_off1 = Int32(g_idx1) * Int32(32) + (
                                    lane4 >> Int32(1)
                                ) * Int32(16)
                                st_shared_v4_u32(
                                    cur_smem_base + val_off1,
                                    q_lo1,
                                    q_hi1,
                                    p_lo1,
                                    p_hi1,
                                )
                            sc_sh0 = cute.arch.shuffle_sync(
                                sc_b1, offset=0, mask_and_clamp=0x1F
                            )
                            sc_sh1 = cute.arch.shuffle_sync(
                                sc_b1, offset=4, mask_and_clamp=0x1F
                            )
                            sc_sh2 = cute.arch.shuffle_sync(
                                sc_b1, offset=8, mask_and_clamp=0x1F
                            )
                            sc_sh3 = cute.arch.shuffle_sync(
                                sc_b1, offset=12, mask_and_clamp=0x1F
                            )
                            sc_sh4 = cute.arch.shuffle_sync(
                                sc_b1, offset=16, mask_and_clamp=0x1F
                            )
                            sc_sh5 = cute.arch.shuffle_sync(
                                sc_b1, offset=20, mask_and_clamp=0x1F
                            )
                            sc_sh6 = cute.arch.shuffle_sync(
                                sc_b1, offset=24, mask_and_clamp=0x1F
                            )
                            sc_sh7 = cute.arch.shuffle_sync(
                                sc_b1, offset=28, mask_and_clamp=0x1F
                            )
                            if lane == Int32(0):
                                sc_w0 = (
                                    (sc_sh0 & Uint32(0xFF))
                                    | ((sc_sh1 & Uint32(0xFF)) << Uint32(8))
                                    | ((sc_sh2 & Uint32(0xFF)) << Uint32(16))
                                    | ((sc_sh3 & Uint32(0xFF)) << Uint32(24))
                                )
                                sc_w1 = (
                                    (sc_sh4 & Uint32(0xFF))
                                    | ((sc_sh5 & Uint32(0xFF)) << Uint32(8))
                                    | ((sc_sh6 & Uint32(0xFF)) << Uint32(16))
                                    | ((sc_sh7 & Uint32(0xFF)) << Uint32(24))
                                )
                                sc_addr1 = (
                                    cur_smem_base
                                    + Int32(lay.combine_values_bytes)
                                    + (
                                        ((warp_g0 + Int32(g_step)) >> Int32(2))
                                        << Int32(2)
                                    )
                                )
                                st_shared_u32(sc_addr1, sc_w0)
                                st_shared_u32(sc_addr1 + Int32(4), sc_w1)
                            warp_g0 = warp_g0 + Int32(2 * g_step)
                    else:
                        warp_g0 = warp * Int32(8)
                        while warp_g0 < Int32(groups_k):
                            g_idx = warp_g0 + subgroup
                            in_g = g_idx < Int32(groups_k)
                            safe_g = cutlass.min(g_idx, Int32(groups_k - 1))
                            q_lo, q_hi, sc_byte = _quantize_mxfp8_group32(
                                src_row, safe_g, lane4
                            )
                            pair_lo0 = cute.arch.shuffle_sync_bfly(q_lo, offset=1)
                            pair_hi0 = cute.arch.shuffle_sync_bfly(q_hi, offset=1)
                            if (lane4 & Int32(1)) == Int32(0) and in_g:
                                val_off = Int64(g_idx) * Int64(32) + Int64(
                                    lane4 >> Int32(1)
                                ) * Int64(16)
                                if cutlass.const_expr(stage_combine):
                                    st_shared_v4_u32(
                                        cur_smem_base + Int32(val_off),
                                        q_lo,
                                        q_hi,
                                        pair_lo0,
                                        pair_hi0,
                                    )
                                else:
                                    st_relaxed_sys_global_v4_u32(
                                        dst_rec + val_off,
                                        q_lo,
                                        q_hi,
                                        pair_lo0,
                                        pair_hi0,
                                    )
                            sc_sh0 = cute.arch.shuffle_sync(
                                sc_byte, offset=0, mask_and_clamp=0x1F
                            )
                            sc_sh1 = cute.arch.shuffle_sync(
                                sc_byte, offset=4, mask_and_clamp=0x1F
                            )
                            sc_sh2 = cute.arch.shuffle_sync(
                                sc_byte, offset=8, mask_and_clamp=0x1F
                            )
                            sc_sh3 = cute.arch.shuffle_sync(
                                sc_byte, offset=12, mask_and_clamp=0x1F
                            )
                            sc_sh4 = cute.arch.shuffle_sync(
                                sc_byte, offset=16, mask_and_clamp=0x1F
                            )
                            sc_sh5 = cute.arch.shuffle_sync(
                                sc_byte, offset=20, mask_and_clamp=0x1F
                            )
                            sc_sh6 = cute.arch.shuffle_sync(
                                sc_byte, offset=24, mask_and_clamp=0x1F
                            )
                            sc_sh7 = cute.arch.shuffle_sync(
                                sc_byte, offset=28, mask_and_clamp=0x1F
                            )
                            if lane == Int32(0):
                                sc_w0 = (
                                    (sc_sh0 & Uint32(0xFF))
                                    | ((sc_sh1 & Uint32(0xFF)) << Uint32(8))
                                    | ((sc_sh2 & Uint32(0xFF)) << Uint32(16))
                                    | ((sc_sh3 & Uint32(0xFF)) << Uint32(24))
                                )
                                sc_w1 = (
                                    (sc_sh4 & Uint32(0xFF))
                                    | ((sc_sh5 & Uint32(0xFF)) << Uint32(8))
                                    | ((sc_sh6 & Uint32(0xFF)) << Uint32(16))
                                    | ((sc_sh7 & Uint32(0xFF)) << Uint32(24))
                                )
                                w_idx_s = warp_g0 >> Int32(2)
                                if cutlass.const_expr(stage_combine):
                                    sc_addr = (
                                        cur_smem_base
                                        + Int32(lay.combine_values_bytes)
                                        + (w_idx_s << Int32(2))
                                    )
                                    st_shared_u32(sc_addr, sc_w0)
                                    if warp_g0 + Int32(4) < Int32(groups_k):
                                        st_shared_u32(sc_addr + Int32(4), sc_w1)
                                else:
                                    s_scales_u32[w_idx_s] = sc_w0
                                    if warp_g0 + Int32(4) < Int32(groups_k):
                                        s_scales_u32[w_idx_s + Int32(1)] = sc_w1
                            warp_g0 = warp_g0 + Int32(g_step)

                    cute.arch.sync_threads()
                    if cutlass.const_expr(stage_combine):
                        if cutlass.const_expr(single_pass_comb):
                            if tid < Int32(comb_vecs):
                                c_off = tid * Int32(16)
                                cw0, cw1, cw2, cw3 = ld_shared_v4_u32(
                                    cur_smem_base + c_off
                                )
                                st_relaxed_sys_global_v4_u32(
                                    dst_rec + Int64(c_off), cw0, cw1, cw2, cw3
                                )
                        else:
                            cv = tid
                            while cv < Int32(comb_vecs):
                                c_off = Int32(cv) * Int32(16)
                                cw0, cw1, cw2, cw3 = ld_shared_v4_u32(
                                    cur_smem_base + c_off
                                )
                                st_relaxed_sys_global_v4_u32(
                                    dst_rec + Int64(c_off), cw0, cw1, cw2, cw3
                                )
                                cv = cv + Int32(self._threads)
                        if cutlass.const_expr(double_buf):
                            buf_idx = Int32(1) - buf_idx
                        else:
                            cute.arch.sync_threads()
                    else:
                        if cutlass.const_expr(groups_k % 16 == 0):
                            sc_vecs = groups_k // 16
                            sv = tid
                            while sv < Int32(sc_vecs):
                                s0 = s_scales_u32[sv * Int32(4)]
                                s1 = s_scales_u32[sv * Int32(4) + Int32(1)]
                                s2 = s_scales_u32[sv * Int32(4) + Int32(2)]
                                s3 = s_scales_u32[sv * Int32(4) + Int32(3)]
                                st_relaxed_sys_global_v4_u32(
                                    dst_rec
                                    + Int64(lay.combine_values_bytes)
                                    + Int64(sv) * Int64(16),
                                    s0,
                                    s1,
                                    s2,
                                    s3,
                                )
                                sv = sv + Int32(self._threads)
                        else:
                            sw = tid
                            while sw < Int32(sc_words):
                                _st_relaxed_sys_global_u32(
                                    dst_rec
                                    + Int64(lay.combine_values_bytes)
                                    + Int64(sw) * Int64(4),
                                    s_scales_u32[sw],
                                )
                                sw = sw + Int32(self._threads)
                        cute.arch.sync_threads()
                else:
                    vec_count = lay.combine_values_bytes // 16
                    if cutlass.const_expr(vec_count == 2 * self._threads):
                        b_off0 = Int64(tid) * Int64(16)
                        b_off1 = Int64(tid + Int32(self._threads)) * Int64(16)
                        w0, w1, w2, w3 = ld_global_v4_u32(src_row + b_off0)
                        u0, u1, u2, u3 = ld_global_v4_u32(src_row + b_off1)
                        st_relaxed_sys_global_v4_u32(dst_rec + b_off0, w0, w1, w2, w3)
                        st_relaxed_sys_global_v4_u32(dst_rec + b_off1, u0, u1, u2, u3)
                    else:
                        v = tid
                        while v < Int32(vec_count):
                            b_off = Int64(v) * Int64(16)
                            w0, w1, w2, w3 = ld_global_v4_u32(src_row + b_off)
                            st_relaxed_sys_global_v4_u32(
                                dst_rec + b_off, w0, w1, w2, w3
                            )
                            v = v + Int32(self._threads)
                i = i + Int32(gdim)

            if cutlass.const_expr(self._per_peer_release):
                cute.arch.sync_threads()
                if tid == Int32(0):
                    _fence_acq_rel_sys()
                    peer_arr_slot = (
                        Int64(4 * lay.num_banks)
                        + Int64(r) * Int64(lay.num_banks)
                        + bank
                    )
                    peer_arr_addr = get_ptr_as_int64(arrived, peer_arr_slot)
                    prior = _atom_release_gpu_inc_u32(
                        peer_arr_addr, Uint32(gdim) - Uint32(1)
                    )
                    if prior == Uint32(gdim) - Uint32(1):
                        _fence_acquire_gpu()
                        flag_addr = (
                            peer_slabs[r].to(Int64)
                            + bank_off
                            + Int64(lay.combine_flags_offset + self._rank * 8)
                        )
                        _st_release_sys_global_u64(
                            flag_addr, _pack_u64_flag(gen, r_cnt_safe.to(Uint32))
                        )
                        if p_idx == Int32(num_peers - 1):
                            _st_relaxed_gpu_u32(epoch_addr, _next_gen_u32(gen))
            p_idx = p_idx + Int32(1)

        if cutlass.const_expr(not self._per_peer_release):
            cute.arch.sync_threads()
            if tid == Int32(0):
                _fence_acq_rel_sys()
                arr_addr = get_ptr_as_int64(arrived, Int64(2 * lay.num_banks) + bank)
                prior = _atom_release_gpu_inc_u32(arr_addr, Uint32(gdim) - Uint32(1))
                if prior == Uint32(gdim) - Uint32(1):
                    _fence_acquire_gpu()
                    _st_relaxed_gpu_u32(epoch_addr, _next_gen_u32(gen))
                    for idx in cutlass.range_constexpr(num_peers):
                        r_f = s_peer_order[idx]
                        flag_addr = (
                            peer_slabs[r_f].to(Int64)
                            + bank_off
                            + Int64(lay.combine_flags_offset + self._rank * 8)
                        )
                        cnt_r = s_peer_cnt[idx].to(Uint32)
                        _st_release_sys_global_u64(
                            flag_addr, _pack_u64_flag(gen, cnt_r)
                        )
        if cutlass.const_expr(self._use_pdl):
            # Release downstream kernel only after all BAR1 combine flags and
            # epoch_state[2] advance have been published by the final CTA.
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# Kernel 5: EP Combine Wait + Fused Local/Remote/Shared FP32 Reduction
# ---------------------------------------------------------------------------


class _EpCombineWaitReduceLaunch:
    """Wait on remote combine flags and reduce local + remote (+ shared) in FP32."""

    def __init__(
        self,
        *,
        layout: EpSlabLayout,
        my_rank: int,
        has_addend: bool = False,
        threads: int = _DEFAULT_THREADS,
        use_pdl: bool = False,
    ) -> None:
        if not 0 <= my_rank < layout.world_size:
            raise ValueError(f"my_rank={my_rank} out of range")
        self._layout = layout
        self._rank = int(my_rank)
        self._has_addend = bool(has_addend)
        self._threads = _validate_wait_threads("_EpCombineWaitReduceLaunch", threads)
        self._use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        local_slab_ptr: cute.Pointer,
        ep_out_ptr: cute.Pointer,
        addend_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        live_local_ptr: cute.Pointer,
        send_peer_slot_ptr: cute.Pointer,
        epoch_state_ptr: cute.Pointer,
        arrived_ptr: cute.Pointer,
        max_local_tokens: Int32,
        max_ep_tokens: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        lay = self._layout
        layout_ep = cutlass.max(Int32(1), max_ep_tokens)
        layout_loc = cutlass.max(Int32(1), max_local_tokens)
        local_slab = cute.make_tensor(
            local_slab_ptr, cute.make_layout((lay.total_slab_bytes,))
        )
        ep_out = cute.make_tensor(
            ep_out_ptr,
            cute.make_ordered_layout((layout_ep, lay.hidden_size), order=(1, 0)),
        )
        addend = cute.make_tensor(
            addend_ptr,
            cute.make_ordered_layout((layout_loc, lay.hidden_size), order=(1, 0)),
        )
        out = cute.make_tensor(
            out_ptr,
            cute.make_ordered_layout((layout_loc, lay.hidden_size), order=(1, 0)),
        )
        live_local = cute.make_tensor(live_local_ptr, cute.make_layout((1,)))
        send_peer_slot = cute.make_tensor(
            send_peer_slot_ptr,
            cute.make_ordered_layout((layout_loc, lay.world_size), order=(1, 0)),
        )
        epoch_state = cute.make_tensor(epoch_state_ptr, cute.make_layout((4,)))
        arrived = cute.make_tensor(arrived_ptr, cute.make_layout((4 * lay.num_banks,)))
        self.kernel(
            local_slab,
            ep_out,
            addend,
            out,
            live_local,
            send_peer_slot,
            epoch_state,
            arrived,
            max_local_tokens,
            max_ep_tokens,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self._threads, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self._use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        local_slab: cute.Tensor,
        ep_out: cute.Tensor,
        addend: cute.Tensor,
        out: cute.Tensor,
        live_local: cute.Tensor,
        send_peer_slot: cute.Tensor,
        epoch_state: cute.Tensor,
        arrived: cute.Tensor,
        max_local_tokens: Int32,
        max_ep_tokens: Int32,
    ) -> None:
        lay = self._layout
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)

        if cutlass.const_expr(self._use_pdl):
            # Must wait before reading epoch_state[3], spinning on peer combine flags,
            # or reading live_local/ep_out/addend/send_peer_slot so back-to-back PDL
            # collectives never race on epoch selection or starve SMs.
            cute.arch.griddepcontrol_wait()

        epoch_addr = get_ptr_as_int64(epoch_state, Int64(3))
        gen = sync_threads_after_u32(ld_relaxed_gpu_u32(epoch_addr))
        bank = Int64(gen & Uint32(lay.num_banks - 1))
        slab_base = get_ptr_as_int64(local_slab, Int64(0)) + bank * Int64(
            lay.bank_stride_bytes
        )

        ep_out_base = get_ptr_as_int64(ep_out, Int64(0))
        addend_base = get_ptr_as_int64(addend, Int64(0))
        out_base = get_ptr_as_int64(out, Int64(0))
        row_stride_bf16 = Int64(lay.hidden_size * 2)
        groups_k = lay.hidden_size // 32
        vec16_count = lay.hidden_size // 16
        sc_u32_cap = max(4, ((groups_k + 15) // 16) * 4)
        # Warp-uniform 8-lane scale broadcast removes the per-row scale SMEM stage
        # and CTA barrier whenever every loop iteration executes with full 32-lane warps.
        use_warp_scale_shfl = (
            lay.combine_codec == "mxfp8"
            and (vec16_count % 32) == 0
            and (groups_k % 4) == 0
            and (self._threads % 32) == 0
        )
        use_smem_scales = lay.combine_codec == "mxfp8" and not use_warp_scale_shfl
        hoist_remote_loads = lay.world_size <= 4

        smem = cutlass.memory.SmemAllocator()
        s_peer_scales = smem.allocate_tensor(
            cutlass.Uint32,
            cute.make_layout((lay.world_size, sc_u32_cap if use_smem_scales else 1)),
            16,
        )
        s_n_live = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), 16)
        s_comb_counts = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), 16)

        if tid < Int32(lay.world_size):
            if tid == Int32(self._rank):
                raw_live = ld_relaxed_gpu_u32(
                    get_ptr_as_int64(live_local, Int64(0))
                ).to(Int32)
                s_n_live[0] = cutlass.max(
                    Int32(0), cutlass.min(raw_live, max_local_tokens)
                )
                s_comb_counts[tid] = Int32(0)
            else:
                flag_addr = (
                    slab_base + Int64(lay.combine_flags_offset) + Int64(tid) * Int64(8)
                )
                cnt = Int32(_spin_wait_acquire_sys_u64(flag_addr, gen))
                s_comb_counts[tid] = cutlass.max(
                    Int32(0), cutlass.min(cnt, Int32(lay.max_local_tokens))
                )
        cute.arch.sync_threads()

        n_live = s_n_live[0]
        combine_recv_base = slab_base + Int64(lay.combine_recv_offset)
        combine_peer_stride = Int64(lay.max_local_tokens * lay.combine_record_bytes)
        combine_rec_stride = Int64(lay.combine_record_bytes)
        peer_cnts = []
        peer_bases = []
        for p in cutlass.range_constexpr(lay.world_size):
            if cutlass.const_expr(p != self._rank):
                peer_cnts.append(s_comb_counts[p])
                peer_bases.append(combine_recv_base + Int64(p) * combine_peer_stride)
            else:
                peer_cnts.append(Int32(0))
                peer_bases.append(Int64(0))
        is_sc_leader = (tid & Int32(7)) == Int32(0)
        sc_leader_lane = tid & Int32(24)

        t = Int32(bidx)
        while t < n_live:
            peer_recs = []
            for p in cutlass.range_constexpr(lay.world_size):
                if cutlass.const_expr(p != self._rank):
                    sl = send_peer_slot[t, p].to(Int32)
                    ra_p = (
                        peer_bases[p] + Int64(sl) * combine_rec_stride
                        if (sl >= Int32(0) and sl < peer_cnts[p])
                        else Int64(0)
                    )
                    peer_recs.append(ra_p)
                else:
                    peer_recs.append(Int64(0))

            # Fallback SMEM scale preload when hidden width is not warp-scale-aligned.
            if cutlass.const_expr(use_smem_scales):
                for p in cutlass.range_constexpr(lay.world_size):
                    if cutlass.const_expr(p != self._rank):
                        p_rec = peer_recs[p]
                        if p_rec != Int64(0):
                            sc_src = p_rec + Int64(lay.combine_values_bytes)
                            if cutlass.const_expr(groups_k % 16 == 0):
                                sc_vecs = groups_k // 16
                                sv = tid
                                while sv < Int32(sc_vecs):
                                    sv0, sv1, sv2, sv3 = ld_relaxed_sys_global_v4_u32(
                                        sc_src + Int64(sv) * Int64(16)
                                    )
                                    s_peer_scales[p, sv * Int32(4)] = sv0
                                    s_peer_scales[p, sv * Int32(4) + Int32(1)] = sv1
                                    s_peer_scales[p, sv * Int32(4) + Int32(2)] = sv2
                                    s_peer_scales[p, sv * Int32(4) + Int32(3)] = sv3
                                    sv = sv + Int32(self._threads)
                            else:
                                sc_words = groups_k // 4
                                sw = tid
                                while sw < Int32(sc_words):
                                    s_peer_scales[p, sw] = (
                                        _ld_relaxed_sys_global_u32_addr(
                                            sc_src + Int64(sw) * Int64(4)
                                        )
                                    )
                                    sw = sw + Int32(self._threads)
                cute.arch.sync_threads()

            has_local_ep = t < max_ep_tokens
            local_row = ep_out_base + Int64(t) * row_stride_bf16
            add_row = addend_base + Int64(t) * row_stride_bf16
            dst_row = out_base + Int64(t) * row_stride_bf16

            if cutlass.const_expr(lay.combine_codec == "mxfp8"):
                # Process 16 elements per thread step (one 16B v4 load of MXFP8, two 16B BF16 loads/stores).
                v16 = tid
                while v16 < Int32(vec16_count):
                    b_off0 = Int64(v16) * Int64(32)
                    b_off1 = b_off0 + Int64(16)
                    grp = v16 >> Int32(1)
                    sc_word_idx = grp >> Int32(2)
                    sc_shift = Uint32((grp & Int32(3)) << Int32(3))
                    sc_off = Int64(lay.combine_values_bytes) + Int64(
                        sc_word_idx
                    ) * Int64(4)
                    q_off = Int64(v16) * Int64(16)
                    l0 = Uint32(0)
                    l1 = Uint32(0)
                    l2 = Uint32(0)
                    l3 = Uint32(0)
                    l4 = Uint32(0)
                    l5 = Uint32(0)
                    l6 = Uint32(0)
                    l7 = Uint32(0)
                    if has_local_ep:
                        l0, l1, l2, l3 = ld_global_v4_u32(local_row + b_off0)
                        l4, l5, l6, l7 = ld_global_v4_u32(local_row + b_off1)
                    s0 = Uint32(0)
                    s1 = Uint32(0)
                    s2 = Uint32(0)
                    s3 = Uint32(0)
                    s4 = Uint32(0)
                    s5 = Uint32(0)
                    s6 = Uint32(0)
                    s7 = Uint32(0)
                    if cutlass.const_expr(self._has_addend):
                        s0, s1, s2, s3 = ld_global_v4_u32(add_row + b_off0)
                        s4, s5, s6, s7 = ld_global_v4_u32(add_row + b_off1)

                    if cutlass.const_expr(hoist_remote_loads):
                        # Issue all active remote sys-scope loads up front to overlap
                        # DRAM latency across peers without altering FP32 add order.
                        peer_vals = []
                        peer_sws = []
                        for p in cutlass.range_constexpr(lay.world_size):
                            if cutlass.const_expr(p != self._rank):
                                rec_addr = peer_recs[p]
                                q0 = Uint32(0)
                                q1 = Uint32(0)
                                q2 = Uint32(0)
                                q3 = Uint32(0)
                                sw_p = Uint32(0)
                                if rec_addr != Int64(0):
                                    q0, q1, q2, q3 = ld_relaxed_sys_global_v4_u32(
                                        rec_addr + q_off
                                    )
                                    if cutlass.const_expr(use_warp_scale_shfl):
                                        if is_sc_leader:
                                            sw_p = _ld_relaxed_sys_global_u32_addr(
                                                rec_addr + sc_off
                                            )
                                peer_vals.append((q0, q1, q2, q3))
                                peer_sws.append(sw_p)
                            else:
                                peer_vals.append(None)
                                peer_sws.append(Uint32(0))

                    a0, a1 = unpack_bf16x2(l0)
                    a2, a3 = unpack_bf16x2(l1)
                    a4, a5 = unpack_bf16x2(l2)
                    a6, a7 = unpack_bf16x2(l3)
                    a8, a9 = unpack_bf16x2(l4)
                    a10, a11 = unpack_bf16x2(l5)
                    a12, a13 = unpack_bf16x2(l6)
                    a14, a15 = unpack_bf16x2(l7)
                    if cutlass.const_expr(self._has_addend):
                        d0, d1 = unpack_bf16x2(s0)
                        d2, d3 = unpack_bf16x2(s1)
                        d4, d5 = unpack_bf16x2(s2)
                        d6, d7 = unpack_bf16x2(s3)
                        d8, d9 = unpack_bf16x2(s4)
                        d10, d11 = unpack_bf16x2(s5)
                        d12, d13 = unpack_bf16x2(s6)
                        d14, d15 = unpack_bf16x2(s7)
                        a0 = a0 + d0
                        a1 = a1 + d1
                        a2 = a2 + d2
                        a3 = a3 + d3
                        a4 = a4 + d4
                        a5 = a5 + d5
                        a6 = a6 + d6
                        a7 = a7 + d7
                        a8 = a8 + d8
                        a9 = a9 + d9
                        a10 = a10 + d10
                        a11 = a11 + d11
                        a12 = a12 + d12
                        a13 = a13 + d13
                        a14 = a14 + d14
                        a15 = a15 + d15

                    for p in cutlass.range_constexpr(lay.world_size):
                        if cutlass.const_expr(p != self._rank):
                            rec_addr = peer_recs[p]
                            if rec_addr != Int64(0):
                                if cutlass.const_expr(hoist_remote_loads):
                                    rq0, rq1, rq2, rq3 = peer_vals[p]
                                    if cutlass.const_expr(use_warp_scale_shfl):
                                        sc_word = cute.arch.shuffle_sync(
                                            peer_sws[p], sc_leader_lane
                                        )
                                    else:
                                        sc_word = s_peer_scales[p, sc_word_idx]
                                else:
                                    rq0, rq1, rq2, rq3 = ld_relaxed_sys_global_v4_u32(
                                        rec_addr + q_off
                                    )
                                    if cutlass.const_expr(use_warp_scale_shfl):
                                        rsw_p = (
                                            _ld_relaxed_sys_global_u32_addr(
                                                rec_addr + sc_off
                                            )
                                            if is_sc_leader
                                            else Uint32(0)
                                        )
                                        sc_word = cute.arch.shuffle_sync(
                                            rsw_p, sc_leader_lane
                                        )
                                    else:
                                        sc_word = s_peer_scales[p, sc_word_idx]
                                sc_byte = (sc_word >> sc_shift) & Uint32(0xFF)
                                sc_f32 = cvt_e8m0_to_f32(sc_byte)
                                r0, r1, r2, r3 = cvt_e4m3x4_to_f32x4(rq0)
                                r4, r5, r6, r7 = cvt_e4m3x4_to_f32x4(rq1)
                                r8, r9, r10, r11 = cvt_e4m3x4_to_f32x4(rq2)
                                r12, r13, r14, r15 = cvt_e4m3x4_to_f32x4(rq3)
                                a0 = a0 + r0 * sc_f32
                                a1 = a1 + r1 * sc_f32
                                a2 = a2 + r2 * sc_f32
                                a3 = a3 + r3 * sc_f32
                                a4 = a4 + r4 * sc_f32
                                a5 = a5 + r5 * sc_f32
                                a6 = a6 + r6 * sc_f32
                                a7 = a7 + r7 * sc_f32
                                a8 = a8 + r8 * sc_f32
                                a9 = a9 + r9 * sc_f32
                                a10 = a10 + r10 * sc_f32
                                a11 = a11 + r11 * sc_f32
                                a12 = a12 + r12 * sc_f32
                                a13 = a13 + r13 * sc_f32
                                a14 = a14 + r14 * sc_f32
                                a15 = a15 + r15 * sc_f32

                    st_global_v4_u32(
                        dst_row + b_off0,
                        pack_f32x2_to_bf16x2(a0, a1),
                        pack_f32x2_to_bf16x2(a2, a3),
                        pack_f32x2_to_bf16x2(a4, a5),
                        pack_f32x2_to_bf16x2(a6, a7),
                    )
                    st_global_v4_u32(
                        dst_row + b_off1,
                        pack_f32x2_to_bf16x2(a8, a9),
                        pack_f32x2_to_bf16x2(a10, a11),
                        pack_f32x2_to_bf16x2(a12, a13),
                        pack_f32x2_to_bf16x2(a14, a15),
                    )
                    v16 = v16 + Int32(self._threads)
            else:
                vec_count = lay.hidden_size // 8
                v = tid
                while v < Int32(vec_count):
                    b_off = Int64(v) * Int64(16)
                    l0 = Uint32(0)
                    l1 = Uint32(0)
                    l2 = Uint32(0)
                    l3 = Uint32(0)
                    if has_local_ep:
                        l0, l1, l2, l3 = ld_global_v4_u32(local_row + b_off)
                    s0 = Uint32(0)
                    s1 = Uint32(0)
                    s2 = Uint32(0)
                    s3 = Uint32(0)
                    if cutlass.const_expr(self._has_addend):
                        s0, s1, s2, s3 = ld_global_v4_u32(add_row + b_off)
                    if cutlass.const_expr(hoist_remote_loads):
                        peer_vals = []
                        for p in cutlass.range_constexpr(lay.world_size):
                            if cutlass.const_expr(p != self._rank):
                                rec_addr = peer_recs[p]
                                p0 = Uint32(0)
                                p1 = Uint32(0)
                                p2 = Uint32(0)
                                p3 = Uint32(0)
                                if rec_addr != Int64(0):
                                    p0, p1, p2, p3 = ld_relaxed_sys_global_v4_u32(
                                        rec_addr + b_off
                                    )
                                peer_vals.append((p0, p1, p2, p3))
                            else:
                                peer_vals.append(None)

                    a0, a1 = unpack_bf16x2(l0)
                    a2, a3 = unpack_bf16x2(l1)
                    a4, a5 = unpack_bf16x2(l2)
                    a6, a7 = unpack_bf16x2(l3)
                    if cutlass.const_expr(self._has_addend):
                        d0, d1 = unpack_bf16x2(s0)
                        d2, d3 = unpack_bf16x2(s1)
                        d4, d5 = unpack_bf16x2(s2)
                        d6, d7 = unpack_bf16x2(s3)
                        a0 = a0 + d0
                        a1 = a1 + d1
                        a2 = a2 + d2
                        a3 = a3 + d3
                        a4 = a4 + d4
                        a5 = a5 + d5
                        a6 = a6 + d6
                        a7 = a7 + d7

                    for p in cutlass.range_constexpr(lay.world_size):
                        if cutlass.const_expr(p != self._rank):
                            rec_addr = peer_recs[p]
                            if rec_addr != Int64(0):
                                if cutlass.const_expr(hoist_remote_loads):
                                    rp0, rp1, rp2, rp3 = peer_vals[p]
                                else:
                                    rp0, rp1, rp2, rp3 = ld_relaxed_sys_global_v4_u32(
                                        rec_addr + b_off
                                    )
                                r0, r1 = unpack_bf16x2(rp0)
                                r2, r3 = unpack_bf16x2(rp1)
                                r4, r5 = unpack_bf16x2(rp2)
                                r6, r7 = unpack_bf16x2(rp3)
                                a0 = a0 + r0
                                a1 = a1 + r1
                                a2 = a2 + r2
                                a3 = a3 + r3
                                a4 = a4 + r4
                                a5 = a5 + r5
                                a6 = a6 + r6
                                a7 = a7 + r7

                    st_global_v4_u32(
                        dst_row + b_off,
                        pack_f32x2_to_bf16x2(a0, a1),
                        pack_f32x2_to_bf16x2(a2, a3),
                        pack_f32x2_to_bf16x2(a4, a5),
                        pack_f32x2_to_bf16x2(a6, a7),
                    )
                    v = v + Int32(self._threads)
            if cutlass.const_expr(use_smem_scales):
                cute.arch.sync_threads()
            t = t + Int32(gdim)

        # Zero inactive padding rows [n_live .. max_local_tokens) so uninitialized
        # graph output buffers cannot propagate NaN/Inf on partial prefills or idle DP ranks.
        vec_zero_count = lay.hidden_size // 8
        t_pad = n_live + Int32(bidx)
        while t_pad < max_local_tokens:
            dst_pad = out_base + Int64(t_pad) * row_stride_bf16
            vz = tid
            while vz < Int32(vec_zero_count):
                st_global_v4_u32(
                    dst_pad + Int64(vz) * Int64(16),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                )
                vz = vz + Int32(self._threads)
            t_pad = t_pad + Int32(gdim)

        cute.arch.sync_threads()
        if tid == Int32(0):
            arr_addr = get_ptr_as_int64(arrived, Int64(3 * lay.num_banks) + bank)
            prior = _atom_release_gpu_inc_u32(arr_addr, Uint32(gdim) - Uint32(1))
            if prior == Uint32(gdim) - Uint32(1):
                _fence_acquire_gpu()
                _st_relaxed_gpu_u32(epoch_addr, _next_gen_u32(gen))
        if cutlass.const_expr(self._use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


__all__ = [
    "EpSlabLayout",
    "SUPPORTED_COMBINE_CODECS",
    "SUPPORTED_DISPATCH_CODECS",
    "SUPPORTED_EP_WORLD_SIZES",
    "SUPPORTED_EXPERT_LAYOUTS",
    "SUPPORTED_NUM_BANKS",
    "ep_arrived_words",
    "route_header_words",
    "_combine_should_swap",
    "_default_combine_push_threads",
    "_default_combine_wait_threads",
    "_default_dispatch_push_threads",
    "_default_dispatch_wait_threads",
    "_order_combine_peers_by_count",
    "_EpRoutePlanLaunch",
    "_EpDispatchPushLaunch",
    "_EpDispatchWaitUnpackLaunch",
    "_EpCombinePushLaunch",
    "_EpCombineWaitReduceLaunch",
]
