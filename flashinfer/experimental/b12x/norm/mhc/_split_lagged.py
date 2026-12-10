"""SM120 cluster-parallel split-lagged mHC kernels for decode, verify, and draft (M <= 256).

In lagged hyperconnections, the branch input ``y = RMSNorm(contract(pre_mix, residual_out))``
depends only on ``residual_out`` and ``pre_mix`` — not on ``fn @ residual_out`` or the
Sinkhorn projection (``pre_out, post_out, comb_out``), which are not consumed until after
the sublayer's tensor-parallel AllReduce.

Splitting mHC into two stages separates the critical path from the coefficient projection:
1. ``ClusterMhcPostYNorm`` (main stream): SM120 cluster-parallel (or single-CTA for wide
   batches) post-update, lagged contraction, and RMSNorm, with optional bit-exact MXFP8
   quantization matching ``quantize_mxfp8_rows_cute``.
2. ``ReadOnlyFnPartialM8`` (M <= 8) or ``ReadOnlyFnPartial`` (9 <= M <= 128) followed by
   ``_SplitFinalize`` (auxiliary stream): reads the finalized residual stream and computes
   ``fn @ residual_out`` plus Sinkhorn normalization concurrently with the sublayer's
   tensor-parallel AllReduce.
"""

from __future__ import annotations

import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.arch import get_sm_version
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    cp_async4_shared_global_l2hint,
    cp_async_u32_shared_global,
    cp_async_u32_shared_global_l2hint,
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    ld_global_v4_u32,
    shared_ptr_to_u32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.mma import tf32_mma_m16n8k8_f32
from b12x._lib.intrinsics.packed import f32_to_raw_bits, f32_to_tf32_bits
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import (
    _active_green_ctx_sm_count,
    cuda_stream_from_int_or_current,
    cuda_stream_to_int,
    current_cuda_stream,
    get_active_sm_count,
    record_min_compute_sms,
)
from b12x._lib.utils.pointers import make_ptr
from b12x.comm.pcie._cute_intrinsics import (
    add_bf16x2,
    ld_relaxed_gpu_u32,
    ld_relaxed_sys_global_v4_u32,
    pack_f32x2_to_bf16x2,
    plain_graph_epoch_arrive,
    st_relaxed_sys_global_v4_u32,
    sync_threads_after_u32,
    unpack_bf16x2,
)
from b12x.comm.pcie._oneshot_cute import (
    _MAX_RANKS,
    _PLAIN_GRAPH_ARRIVED_OFFSET,
    _PLAIN_GRAPH_EPOCH_OFFSET,
)

from ._fused_tf32 import _pack_bf16_pair
from ._kernels import (
    _contract_four,
    _tf32_residual_bits,
    _warp_allreduce_sum,
    _warp_column4_allreduce_sum,
    _warp_quad_allreduce_max,
    _warp_quad_allreduce_sum,
)

SPLIT_LAGGED_MAX_TOKENS = 4096
SPLIT_LAGGED_HIDDEN_SIZES = (4096, 5120, 7168)
CLUSTER_AR_MHC_MAX_TOKENS = 256
_CLUSTER_AR_MHC_MAX_ROW_BLOCKS = 128
CLUSTER_AR_MHC_ONESHOT_MAX_TOKENS = 1
_MAX_CLUSTER_ALLREDUCE_SIZE = 4
CLUSTER_AR_MHC_WORLD_SIZES = (2, 3, 4, 6, 8)
CLUSTER_AR_MHC_CLUSTER_SIZES = (1, 2, 4, 8)
_CLUSTER_AR_MHC_TRANSPORTS = ("oneshot", "rsag")
_PARTIAL_STRIDE = 32


def _cluster_ar_row_blocks(tokens: int) -> int:
    return min(int(tokens), _CLUSTER_AR_MHC_MAX_ROW_BLOCKS)


def cluster_allreduce_cluster_size(tokens: int) -> int:
    """Return the SM120 CTA-per-row cluster size for ``ClusterMhcAllReducePostYNorm``.

    On SM120 PCIe links, a 4-CTA cluster minimizes tiny-batch latency (``M <= 4``),
    while single-CTA-per-row (``cluster_size=1``) eliminates hardware DSM cluster
    barriers and keeps every warp full-width (32 lanes = 512B coalesced PCIe TLP
    bursts) for ``M >= 5``.
    """
    return _MAX_CLUSTER_ALLREDUCE_SIZE if int(tokens) <= 4 else 1


def _is_legal_cluster_allreduce_size(packs: int, cluster_size: int) -> bool:
    cs = int(cluster_size)
    if cs not in CLUSTER_AR_MHC_CLUSTER_SIZES or packs % cs != 0:
        return False
    packs_per_cta = packs // cs
    if packs_per_cta % 4 != 0:
        return False
    threads = ((packs_per_cta + 31) // 32) * 32
    return threads <= 1024


def _device_sm_count(device_or_ordinal: torch.device | int | None) -> int | None:
    if device_or_ordinal is None:
        return None
    if isinstance(device_or_ordinal, torch.device) and device_or_ordinal.type != "cuda":
        return None
    try:
        sm_count = int(
            torch.cuda.get_device_properties(device_or_ordinal).multi_processor_count
        )
    except Exception:
        return None
    return sm_count if sm_count > 0 else None


def _stream_green_ctx_sm_count(
    device_or_ordinal: torch.device | int | None,
    stream: object | None = None,
) -> int | None:
    """Return the SM count of the active CUDA Green Context for ``stream`` or context, if any."""
    if device_or_ordinal is None:
        return None
    if isinstance(device_or_ordinal, torch.device):
        if device_or_ordinal.type != "cuda":
            return None
        ordinal = (
            int(device_or_ordinal.index)
            if device_or_ordinal.index is not None
            else (
                int(torch.cuda.current_device()) if torch.cuda.is_available() else None
            )
        )
    elif isinstance(device_or_ordinal, int) and not isinstance(device_or_ordinal, bool):
        ordinal = int(device_or_ordinal) if device_or_ordinal >= 0 else None
    else:
        return None
    if ordinal is None:
        return None
    return _active_green_ctx_sm_count(ordinal, stream=stream)


def _available_sm_count(
    device_or_ordinal: torch.device | int | None,
    *,
    stream: object | None = None,
    available_sms: int | None = None,
) -> int | None:
    """Return the runtime SM count available to launches on ``device_or_ordinal``.

    Prefers an explicit ``available_sms`` bound, then the CUDA Green Context SM
    resource attached to ``stream`` (or the active context on ``device_or_ordinal``),
    falling back to the physical device SM count.
    """
    if available_sms is not None:
        return int(available_sms)
    if device_or_ordinal is None or (
        isinstance(device_or_ordinal, torch.device) and device_or_ordinal.type != "cuda"
    ):
        return None
    green_sms = _stream_green_ctx_sm_count(device_or_ordinal, stream=stream)
    if green_sms is not None:
        return green_sms
    return _device_sm_count(device_or_ordinal)


def _safe_cluster_allreduce_size(
    tokens: int,
    requested_cs: int,
    sm_count: int | None,
    *,
    hidden: int = 5120,
) -> int:
    """Resolve a rank-uniform cluster size capped by ``cluster_allreduce_cluster_size`` and validate SM co-residency.

    Clamping depends solely on ``tokens`` and ``hidden`` (never on local ``sm_count``),
    so every rank in a collective group selects the identical ``cluster_size`` and
    RSAG pack ownership even on heterogeneous SM counts, then fails closed if the
    agreed grid exceeds local SM capacity.
    """
    tokens_i = int(tokens)
    cs = int(requested_cs)
    if cs < 1:
        raise ValueError(f"cluster_size must be >= 1, got {cs}")
    packs = int(hidden) // 8
    if not _is_legal_cluster_allreduce_size(packs, cs):
        raise ValueError(
            f"cluster_size={cs} is not legal for hidden={hidden} (packs={packs}); "
            f"expected one of {CLUSTER_AR_MHC_CLUSTER_SIZES}"
        )
    if tokens_i <= 0:
        return cs
    cap = cluster_allreduce_cluster_size(tokens_i)
    if cs > cap:
        if _is_legal_cluster_allreduce_size(packs, cap):
            cs = cap
        elif _is_legal_cluster_allreduce_size(packs, 1):
            cs = 1
        else:
            raise ValueError(
                f"no legal cluster_size <= {cap} fits hidden={hidden} at tokens={tokens_i}"
            )
    if sm_count is not None:
        sm_count_i = int(sm_count)
        row_blocks = _cluster_ar_row_blocks(tokens_i)
        if row_blocks * cs > sm_count_i:
            raise ValueError(
                f"ClusterMhcAllReducePostYNorm requires row_blocks * cluster_size "
                f"({row_blocks} * {cs} = {row_blocks * cs}) <= available SM count "
                f"({sm_count_i}) for full-grid Lamport co-residency"
            )
    return cs


def cluster_allreduce_transport(tokens: int, world_size: int) -> str:
    """Return the Lamport PCIe transport for ``ClusterMhcAllReducePostYNorm``.

    For TP2 (where 1-hop and 2-hop move identical byte volume) or single-token
    batches (``tokens <= 1``), 1-hop ``"oneshot"`` minimizes round-trip latency.
    For multi-token batches (``2 <= tokens <= 256``) with ``world_size >= 3``,
    2-hop Lamport reduce-scatter + all-gather (``"rsag"``) halves per-rank PCIe
    TX traffic on TP4 (1.5x vs 3.0x payload) while keeping the entire AllReduce +
    mHC + RMSNorm + MXFP8 sequence fused in a single kernel launch.
    """
    if int(world_size) <= 2 or int(tokens) <= CLUSTER_AR_MHC_ONESHOT_MAX_TOKENS:
        return "oneshot"
    return "rsag"


_DEFAULT_MHC_POST_YNORM_CLUSTER4_MAX_M = 41
_DEFAULT_MHC_POST_YNORM_CLUSTER2_MAX_M = 64
_DEFAULT_MHC_RO_M8_K_STEPS = 2


def _parse_nonneg_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"invalid {name} integer value: {raw!r}") from exc
    if val < 0:
        raise ValueError(f"{name} must be non-negative, got {val}")
    return val


def mhc_post_ynorm_cluster4_max_m() -> int:
    """Return max tokens using 4-CTA DSM cluster for ``ClusterMhcPostYNorm``.

    Guarded by ``B12X_MHC_POST_YNORM_CLUSTER4_MAX_M`` (default ``41``: at
    ``M=41``, ``4 * 41 = 164`` CTAs leave 24 SMs of headroom on 188-SM SM120,
    avoiding exact-188-SM 4-CTA cluster starvation when a concurrent auxiliary
    kernel holds SMs by dropping ``M=42..64`` to ``cluster=2``).
    """
    return _parse_nonneg_int_env(
        "B12X_MHC_POST_YNORM_CLUSTER4_MAX_M",
        _DEFAULT_MHC_POST_YNORM_CLUSTER4_MAX_M,
    )


def mhc_post_ynorm_cluster2_max_m() -> int:
    """Return max tokens using 2-CTA DSM cluster for ``ClusterMhcPostYNorm``.

    Guarded by ``B12X_MHC_POST_YNORM_CLUSTER2_MAX_M`` (default ``64``, so
    ``42..64`` runs with ``cluster=2`` -> <= 128 <= 188 SMs on SM120).
    """
    return _parse_nonneg_int_env(
        "B12X_MHC_POST_YNORM_CLUSTER2_MAX_M",
        _DEFAULT_MHC_POST_YNORM_CLUSTER2_MAX_M,
    )


def mhc_ro_m8_k_steps(hidden: int) -> int:
    """Return K-slices per CTA for ``ReadOnlyFnPartialM8`` on >=128-SM GPUs.

    Guarded by ``B12X_MHC_RO_M8_K_STEPS`` (default ``2``: ``80`` CTAs at
    ``hidden=5120`` vs ``160`` at ``k_steps=1``, ``40`` at ``k_steps=4``).
    Explicitly configured values must be positive integers that evenly divide
    ``hidden // 32`` with a multiple-of-8 partial count for ``_SplitFinalize``.
    """
    base_splits = int(hidden) // 32
    raw = os.environ.get("B12X_MHC_RO_M8_K_STEPS")
    if raw is None or not raw.strip():
        req = _DEFAULT_MHC_RO_M8_K_STEPS
        if base_splits % req == 0 and (base_splits // req) % 8 == 0:
            return req
        return 1
    try:
        req = int(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"invalid B12X_MHC_RO_M8_K_STEPS integer value: {raw!r}"
        ) from exc
    if req < 1 or base_splits % req != 0 or (base_splits // req) % 8 != 0:
        raise ValueError(
            f"B12X_MHC_RO_M8_K_STEPS={req} is invalid for hidden={hidden} "
            f"(must divide {base_splits} with multiple-of-8 partial count)"
        )
    return req


def _select_split_lagged_cluster_size(
    tokens: int, *, cluster4_max_m: int, cluster2_max_m: int
) -> int:
    tokens = int(tokens)
    if tokens <= 16:
        return 8
    if tokens <= cluster4_max_m:
        return 4
    if tokens <= cluster2_max_m:
        return 2
    return 1


def split_lagged_cluster_size(tokens: int) -> int:
    """Return the SM120 CTA-per-row cluster size for ``ClusterMhcPostYNorm``.

    By default:
    - ``tokens <= 16``: 8-CTA DSM cluster (at most 128 CTAs <= 188 SMs).
    - ``17 <= tokens <= 41`` (``B12X_MHC_POST_YNORM_CLUSTER4_MAX_M``): 4-CTA DSM
      cluster (at ``M=41``, 164 CTAs <= 188 SMs with 24-SM headroom for
      concurrent auxiliary streams).
    - ``42 <= tokens <= 64`` (``B12X_MHC_POST_YNORM_CLUSTER2_MAX_M``): 2-CTA DSM
      cluster (at most 128 CTAs <= 188 SMs, avoiding 4-CTA oversubscription).
    - ``tokens > 64``: 1 CTA per row.
    """
    return _select_split_lagged_cluster_size(
        tokens,
        cluster4_max_m=mhc_post_ynorm_cluster4_max_m(),
        cluster2_max_m=mhc_post_ynorm_cluster2_max_m(),
    )


def supports_split_lagged(
    device: torch.device,
    max_tokens: int,
    hidden_size: int,
    norm_dtype: torch.dtype,
) -> bool:
    """Return True when SM120 cluster split-lagged mHC is supported for this geometry."""
    if device.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    if major < 12:
        return False
    return (
        1 <= int(max_tokens) <= SPLIT_LAGGED_MAX_TOKENS
        and int(hidden_size) in SPLIT_LAGGED_HIDDEN_SIZES
        and norm_dtype in (torch.bfloat16, torch.float32)
    )


def split_lagged_partials_shape(tokens: int, hidden_size: int) -> tuple[int, int, int]:
    return (int(tokens), int(hidden_size) // 32, _PARTIAL_STRIDE)


def readonly_fn_m8_grid_ctas(hidden: int, sm_count: int) -> int:
    """Return ``ReadOnlyFnPartialM8`` grid CTAs for ``hidden`` on ``sm_count`` SMs.

    On low-SM GPUs (``sm_count < 128``, such as 48-SM SM121), cap the auxiliary
    partial grid to leave at least 8 SMs free so concurrent 4-CTA communication
    kernels launch immediately without waiting behind a full-chip wave.
    On high-SM GPUs (``sm_count >= 128``), fold ``mhc_ro_m8_k_steps(hidden)``
    K-tiles per CTA (default 2 -> 80 CTAs at ``hidden=5120``) so the auxiliary
    stream halves launch/reduction overhead while leaving ample SM headroom.
    """
    k_tiles = int(hidden) // 32
    if int(sm_count) < 128:
        budget = max(8, ((int(sm_count) - 8) // 8) * 8)
        return min(k_tiles, budget)
    return k_tiles // mhc_ro_m8_k_steps(hidden)


def readonly_fn_wide_grid_ctas(hidden: int, sm_count: int) -> int:
    """Return ``ReadOnlyFnPartial`` split-K CTAs per M-tile for ``hidden`` on ``sm_count`` SMs.

    On small-SM GPUs (``sm_count <= 64``, such as 48-SM SM121), cap split-K
    CTAs per 32-token M-tile while reserving at least 4 SMs and keeping
    ``num_partials`` divisible by 8 for ``_SplitFinalize`` warp reduction.
    """
    k_tiles = int(hidden) // 32
    if int(sm_count) <= 64:
        budget = max(8, ((int(sm_count) - 4) // 8) * 8)
        return min(k_tiles, budget)
    return k_tiles


@dsl_user_op
def _ld_dsm_f32(smem_u32: Uint32, cta_rank: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Uint32(smem_u32).ir_value(loc=loc, ip=ip),
                Int32(cta_rank).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .u32 remote_addr;
                mapa.shared::cluster.u32 remote_addr, $1, $2;
                ld.shared::cluster.f32 $0, [remote_addr];
            }""",
            "=f,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class ClusterMhcPostYNorm:
    """SM120 cluster-parallel post-update + lagged contraction + RMSNorm [+ bit-exact MXFP8].

    Grid is ``(cluster_size, tokens, 1)`` with hardware cluster ``(cluster_size, 1, 1)``.
    For hidden sizes in (4096, 5120, 7168) with ``cluster_size = 8``, every CTA owns
    ``(hidden // 8) // 8`` 128-bit packs (64, 80, or 112 — always a multiple of 4 so
    every 4 consecutive threads hold 32 consecutive BF16 values = 1 exact MXFP8 block).
    All warp-level shuffles execute uniformly across all 32 lanes (outside ``if active``).
    """

    def __init__(
        self,
        hidden: int,
        pre_only: bool,
        norm_eps: float,
        norm_is_bf16: bool,
        cluster_size: int = 8,
        emit_mxfp8: bool = False,
        emit_mxfp8_mma: bool = False,
    ):
        self.hidden = int(hidden)
        self.pre_only = bool(pre_only)
        self.norm_eps = float(norm_eps)
        self.norm_is_bf16 = bool(norm_is_bf16)
        self.packs = self.hidden // 8
        self.cluster_size = int(cluster_size)
        if self.cluster_size < 1:
            raise ValueError(f"cluster_size must be >= 1, got {self.cluster_size}")
        if self.cluster_size not in CLUSTER_AR_MHC_CLUSTER_SIZES:
            raise ValueError(
                f"cluster_size must be in {CLUSTER_AR_MHC_CLUSTER_SIZES}, got {self.cluster_size}"
            )
        if self.packs % self.cluster_size != 0:
            raise ValueError(
                f"hidden packs ({self.packs}) must be divisible by cluster_size ({self.cluster_size})"
            )
        self.packs_per_cta = self.packs // self.cluster_size
        if self.packs_per_cta % 4 != 0:
            raise ValueError(
                f"packs_per_cta ({self.packs_per_cta}) must be a multiple of 4 for MXFP8 block alignment"
            )
        self.threads = ((self.packs_per_cta + 31) // 32) * 32
        self.num_warps = self.threads // 32
        if self.threads > 1024 or self.num_warps > 32:
            raise ValueError(
                f"ClusterMhcPostYNorm requires threads <= 1024, got {self.threads}"
            )
        self.emit_mxfp8 = bool(emit_mxfp8)
        self.emit_mxfp8_mma = bool(emit_mxfp8_mma)
        if self.emit_mxfp8_mma:
            if not self.emit_mxfp8:
                raise ValueError("emit_mxfp8_mma requires emit_mxfp8=True")
            if self.hidden % 128 != 0:
                raise ValueError(
                    f"emit_mxfp8_mma requires hidden divisible by 128, got {self.hidden}"
                )
        self.mxfp8_k_tiles = self.hidden // 128
        self.mxfp8_mma_u32_fast = self.packs_per_cta % 16 == 0

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        prev_post_ptr: cute.Pointer,
        prev_comb_ptr: cute.Pointer,
        incoming_ptr: cute.Pointer,
        norm_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        a_values_u32_ptr: cute.Pointer,
        a_scales_ptr: cute.Pointer,
        a_scale_mma_ptr: cute.Pointer,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        launch_call = self.kernel(
            x_ptr,
            res_ptr,
            cute.make_tensor(prev_post_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(prev_comb_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(incoming_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            norm_ptr,
            cute.make_tensor(norm_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            out_ptr,
            y_ptr,
            cute.make_tensor(
                a_values_u32_ptr, cute.make_layout((Int64(1) << Int64(30),))
            ),
            cute.make_tensor(a_scales_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            a_scale_mma_ptr,
            cute.make_tensor(
                a_scale_mma_ptr, cute.make_layout((Int64(1) << Int64(30),))
            ),
            tokens,
        )
        if const_expr(self.cluster_size > 1):
            launch_call.launch(
                grid=(self.cluster_size, tokens, 1),
                block=(self.threads, 1, 1),
                cluster=(self.cluster_size, 1, 1),
                stream=stream,
            )
        else:
            launch_call.launch(
                grid=(1, tokens, 1),
                block=(self.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        prev_post: cute.Tensor,
        prev_comb: cute.Tensor,
        incoming: cute.Tensor,
        norm_ptr: cute.Pointer,
        norm_t: cute.Tensor,
        out_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        a_values_u32: cute.Tensor,
        a_scales: cute.Tensor,
        a_scale_mma_ptr: cute.Pointer,
        a_scale_mma: cute.Tensor,
        tokens: Int32,
    ):
        c_rank, row, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32

        smem = utils.SmemAllocator()
        warp_sq = smem.allocate_tensor(Float32, cute.make_layout((32,)), 16)
        cta_sq = smem.allocate_tensor(Float32, cute.make_layout((1,)), 16)
        cta_sq_u32 = shared_ptr_to_u32(cta_sq.iterator)

        row4 = Int64(row) * Int64(4)
        in0 = Float32(incoming[row4 + Int64(0)])
        in1 = Float32(incoming[row4 + Int64(1)])
        in2 = Float32(incoming[row4 + Int64(2)])
        in3 = Float32(incoming[row4 + Int64(3)])
        c00 = Float32(0)
        c01 = Float32(0)
        c02 = Float32(0)
        c03 = Float32(0)
        c10 = Float32(0)
        c11 = Float32(0)
        c12 = Float32(0)
        c13 = Float32(0)
        c20 = Float32(0)
        c21 = Float32(0)
        c22 = Float32(0)
        c23 = Float32(0)
        c30 = Float32(0)
        c31 = Float32(0)
        c32 = Float32(0)
        c33 = Float32(0)
        p0 = Float32(0)
        p1 = Float32(0)
        p2 = Float32(0)
        p3 = Float32(0)
        if const_expr(not self.pre_only):
            cv = (
                Float32(prev_comb[Int64(row) * Int64(16) + Int64(lane)])
                if lane < 16
                else Float32(0)
            )
            pv = Float32(prev_post[row4 + Int64(lane)]) if lane < 4 else Float32(0)
            c00 = Float32(cute.arch.shuffle_sync(cv, Int32(0)))
            c01 = Float32(cute.arch.shuffle_sync(cv, Int32(4)))
            c02 = Float32(cute.arch.shuffle_sync(cv, Int32(8)))
            c03 = Float32(cute.arch.shuffle_sync(cv, Int32(12)))
            c10 = Float32(cute.arch.shuffle_sync(cv, Int32(1)))
            c11 = Float32(cute.arch.shuffle_sync(cv, Int32(5)))
            c12 = Float32(cute.arch.shuffle_sync(cv, Int32(9)))
            c13 = Float32(cute.arch.shuffle_sync(cv, Int32(13)))
            c20 = Float32(cute.arch.shuffle_sync(cv, Int32(2)))
            c21 = Float32(cute.arch.shuffle_sync(cv, Int32(6)))
            c22 = Float32(cute.arch.shuffle_sync(cv, Int32(10)))
            c23 = Float32(cute.arch.shuffle_sync(cv, Int32(14)))
            c30 = Float32(cute.arch.shuffle_sync(cv, Int32(3)))
            c31 = Float32(cute.arch.shuffle_sync(cv, Int32(7)))
            c32 = Float32(cute.arch.shuffle_sync(cv, Int32(11)))
            c33 = Float32(cute.arch.shuffle_sync(cv, Int32(15)))
            p0 = Float32(cute.arch.shuffle_sync(pv, Int32(0)))
            p1 = Float32(cute.arch.shuffle_sync(pv, Int32(1)))
            p2 = Float32(cute.arch.shuffle_sync(pv, Int32(2)))
            p3 = Float32(cute.arch.shuffle_sync(pv, Int32(3)))

        row_bytes = Int64(self.hidden * 2)
        res_base = Int64(res_ptr.toint()) + Int64(row) * Int64(4) * row_bytes
        out_base = Int64(out_ptr.toint()) + Int64(row) * Int64(4) * row_bytes
        x_base = Int64(x_ptr.toint()) + Int64(row) * row_bytes
        y_base = Int64(y_ptr.toint()) + Int64(row) * row_bytes
        norm_base = Int64(norm_ptr.toint())

        y_reg = cute.make_rmem_tensor((4,), Uint32)
        sq_y = Float32(0.0)
        pack = c_rank * self.packs_per_cta + tid
        active = tid < self.packs_per_cta
        if active:
            boff = Int64(pack) * Int64(16)
            rw0 = ld_global_v4_u32(res_base + Int64(0) * row_bytes + boff)
            rw1 = ld_global_v4_u32(res_base + Int64(1) * row_bytes + boff)
            rw2 = ld_global_v4_u32(res_base + Int64(2) * row_bytes + boff)
            rw3 = ld_global_v4_u32(res_base + Int64(3) * row_bytes + boff)
            xw = (
                ld_global_v4_u32(x_base + boff)
                if const_expr(not self.pre_only)
                else rw0
            )
            o0 = cute.make_rmem_tensor((4,), Uint32)
            o1 = cute.make_rmem_tensor((4,), Uint32)
            o2 = cute.make_rmem_tensor((4,), Uint32)
            o3 = cute.make_rmem_tensor((4,), Uint32)
            for wd in cutlass.range_constexpr(4):
                r0_lo = u32_as_f32(rw0[wd] << Uint32(16))
                r0_hi = u32_as_f32(rw0[wd] & Uint32(0xFFFF0000))
                r1_lo = u32_as_f32(rw1[wd] << Uint32(16))
                r1_hi = u32_as_f32(rw1[wd] & Uint32(0xFFFF0000))
                r2_lo = u32_as_f32(rw2[wd] << Uint32(16))
                r2_hi = u32_as_f32(rw2[wd] & Uint32(0xFFFF0000))
                r3_lo = u32_as_f32(rw3[wd] << Uint32(16))
                r3_hi = u32_as_f32(rw3[wd] & Uint32(0xFFFF0000))
                if const_expr(not self.pre_only):
                    xv_lo = u32_as_f32(xw[wd] << Uint32(16))
                    xv_hi = u32_as_f32(xw[wd] & Uint32(0xFFFF0000))
                    b0_lo = (
                        p0 * xv_lo
                        + c00 * r0_lo
                        + c01 * r1_lo
                        + c02 * r2_lo
                        + c03 * r3_lo
                    ).to(BFloat16)
                    b0_hi = (
                        p0 * xv_hi
                        + c00 * r0_hi
                        + c01 * r1_hi
                        + c02 * r2_hi
                        + c03 * r3_hi
                    ).to(BFloat16)
                    b1_lo = (
                        p1 * xv_lo
                        + c10 * r0_lo
                        + c11 * r1_lo
                        + c12 * r2_lo
                        + c13 * r3_lo
                    ).to(BFloat16)
                    b1_hi = (
                        p1 * xv_hi
                        + c10 * r0_hi
                        + c11 * r1_hi
                        + c12 * r2_hi
                        + c13 * r3_hi
                    ).to(BFloat16)
                    b2_lo = (
                        p2 * xv_lo
                        + c20 * r0_lo
                        + c21 * r1_lo
                        + c22 * r2_lo
                        + c23 * r3_lo
                    ).to(BFloat16)
                    b2_hi = (
                        p2 * xv_hi
                        + c20 * r0_hi
                        + c21 * r1_hi
                        + c22 * r2_hi
                        + c23 * r3_hi
                    ).to(BFloat16)
                    b3_lo = (
                        p3 * xv_lo
                        + c30 * r0_lo
                        + c31 * r1_lo
                        + c32 * r2_lo
                        + c33 * r3_lo
                    ).to(BFloat16)
                    b3_hi = (
                        p3 * xv_hi
                        + c30 * r0_hi
                        + c31 * r1_hi
                        + c32 * r2_hi
                        + c33 * r3_hi
                    ).to(BFloat16)
                    r0_lo, r0_hi = Float32(b0_lo), Float32(b0_hi)
                    r1_lo, r1_hi = Float32(b1_lo), Float32(b1_hi)
                    r2_lo, r2_hi = Float32(b2_lo), Float32(b2_hi)
                    r3_lo, r3_hi = Float32(b3_lo), Float32(b3_hi)
                o0[wd] = _pack_bf16_pair(r0_lo, r0_hi)
                o1[wd] = _pack_bf16_pair(r1_lo, r1_hi)
                o2[wd] = _pack_bf16_pair(r2_lo, r2_hi)
                o3[wd] = _pack_bf16_pair(r3_lo, r3_hi)
                yb_lo = _contract_four(
                    in0, in1, in2, in3, r0_lo, r1_lo, r2_lo, r3_lo
                ).to(BFloat16)
                yb_hi = _contract_four(
                    in0, in1, in2, in3, r0_hi, r1_hi, r2_hi, r3_hi
                ).to(BFloat16)
                yl, yh = Float32(yb_lo), Float32(yb_hi)
                sq_y += yl * yl + yh * yh
                y_reg[wd] = _pack_bf16_pair(yl, yh)
            st_global_v4_u32(
                out_base + Int64(0) * row_bytes + boff, o0[0], o0[1], o0[2], o0[3]
            )
            st_global_v4_u32(
                out_base + Int64(1) * row_bytes + boff, o1[0], o1[1], o1[2], o1[3]
            )
            st_global_v4_u32(
                out_base + Int64(2) * row_bytes + boff, o2[0], o2[1], o2[2], o2[3]
            )
            st_global_v4_u32(
                out_base + Int64(3) * row_bytes + boff, o3[0], o3[1], o3[2], o3[3]
            )

        # CTA-local reduction (all 32 lanes participate) -> cta_sq[0]
        wsum = _warp_allreduce_sum(sq_y)
        if lane == 0:
            warp_sq[warp] = wsum
        cute.arch.sync_threads()
        if warp == 0:
            ct = warp_sq[lane] if lane < self.num_warps else Float32(0.0)
            ct = _warp_allreduce_sum(ct)
            if lane == 0:
                cta_sq[0] = ct
        if const_expr(self.cluster_size > 1):
            # Cluster-wide DSM reduction (~25ns)
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            tot = Float32(0.0)
            for cr in cutlass.range_constexpr(self.cluster_size):
                tot += _ld_dsm_f32(cta_sq_u32, Int32(cr))
            # Signal completion of remote cta_sq reads before norm epilogue so
            # the exit cluster_wait overlaps with RMSNorm and global stores.
            cute.arch.cluster_arrive()
        else:
            cute.arch.sync_threads()
            tot = cta_sq[0]
        inv = cute.math.rsqrt(
            tot / Float32(self.hidden) + Float32(self.norm_eps), fastmath=True
        )

        vals_f = cute.make_rmem_tensor((8,), Float32)
        max_abs = Float32(0.0)
        if active:
            boff = Int64(pack) * Int64(16)
            outw = cute.make_rmem_tensor((4,), Uint32)
            norm_aligned = (norm_base & Int64(15)) == Int64(0)
            if norm_aligned:
                if const_expr(self.norm_is_bf16):
                    ww = ld_global_v4_u32(norm_base + boff)
                    for wd in cutlass.range_constexpr(4):
                        yw = y_reg[wd]
                        v0 = u32_as_f32(yw << Uint32(16))
                        v1 = u32_as_f32(yw & Uint32(0xFFFF0000))
                        w0 = u32_as_f32(ww[wd] << Uint32(16))
                        w1 = u32_as_f32(ww[wd] & Uint32(0xFFFF0000))
                        p_u32 = _pack_bf16_pair(v0 * inv * w0, v1 * inv * w1)
                        outw[wd] = p_u32
                        if const_expr(self.emit_mxfp8):
                            vals_f[wd * 2] = u32_as_f32(p_u32 << Uint32(16))
                            vals_f[wd * 2 + 1] = u32_as_f32(p_u32 & Uint32(0xFFFF0000))
                else:
                    wlo = ld_global_v4_u32(norm_base + Int64(pack) * Int64(32))
                    whi = ld_global_v4_u32(
                        norm_base + Int64(pack) * Int64(32) + Int64(16)
                    )
                    ws = (
                        u32_as_f32(wlo[0]),
                        u32_as_f32(wlo[1]),
                        u32_as_f32(wlo[2]),
                        u32_as_f32(wlo[3]),
                        u32_as_f32(whi[0]),
                        u32_as_f32(whi[1]),
                        u32_as_f32(whi[2]),
                        u32_as_f32(whi[3]),
                    )
                    for wd in cutlass.range_constexpr(4):
                        yw = y_reg[wd]
                        v0 = u32_as_f32(yw << Uint32(16))
                        v1 = u32_as_f32(yw & Uint32(0xFFFF0000))
                        p_u32 = _pack_bf16_pair(
                            v0 * inv * ws[wd * 2], v1 * inv * ws[wd * 2 + 1]
                        )
                        outw[wd] = p_u32
                        if const_expr(self.emit_mxfp8):
                            vals_f[wd * 2] = u32_as_f32(p_u32 << Uint32(16))
                            vals_f[wd * 2 + 1] = u32_as_f32(p_u32 & Uint32(0xFFFF0000))
            else:
                col_base = Int64(pack) * Int64(8)
                for wd in cutlass.range_constexpr(4):
                    yw = y_reg[wd]
                    v0 = u32_as_f32(yw << Uint32(16))
                    v1 = u32_as_f32(yw & Uint32(0xFFFF0000))
                    w0 = Float32(norm_t[col_base + Int64(wd * 2)])
                    w1 = Float32(norm_t[col_base + Int64(wd * 2 + 1)])
                    p_u32 = _pack_bf16_pair(v0 * inv * w0, v1 * inv * w1)
                    outw[wd] = p_u32
                    if const_expr(self.emit_mxfp8):
                        vals_f[wd * 2] = u32_as_f32(p_u32 << Uint32(16))
                        vals_f[wd * 2 + 1] = u32_as_f32(p_u32 & Uint32(0xFFFF0000))
            st_global_v4_u32(y_base + boff, outw[0], outw[1], outw[2], outw[3])
            if const_expr(self.emit_mxfp8):
                max_abs = fabs_f32(vals_f[0])
                for e in cutlass.range_constexpr(1, 8):
                    max_abs = fmax_f32(max_abs, fabs_f32(vals_f[e]))

        if const_expr(self.emit_mxfp8):
            # Uniform across all 32 lanes in every warp (zero warp divergence!)
            max_abs = fmax_f32(max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=1))
            max_abs = fmax_f32(max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=2))
            scale_byte = Uint32(127)
            if active:
                _, scale_byte = pow2_ceil_ue8m0(
                    max_abs * Float32(1.0 / FLOAT8_E4M3_MAX)
                )
                if max_abs == Float32(0.0):
                    scale_byte = Uint32(127)
                inv_sc = ue8m0_to_output_scale(scale_byte)
                word_base = Int64(row) * Int64(self.hidden // 4) + Int64(pack * 2)
                w_lo = cvt_f32x4_to_e4m3x4(
                    vals_f[0] * inv_sc,
                    vals_f[1] * inv_sc,
                    vals_f[2] * inv_sc,
                    vals_f[3] * inv_sc,
                )
                w_hi = cvt_f32x4_to_e4m3x4(
                    vals_f[4] * inv_sc,
                    vals_f[5] * inv_sc,
                    vals_f[6] * inv_sc,
                    vals_f[7] * inv_sc,
                )
                _st_global_v2_u32(get_ptr_as_int64(a_values_u32, word_base), w_lo, w_hi)
                if (lane & Int32(3)) == Int32(0):
                    a_scales[
                        Int64(row) * Int64(self.hidden // 32) + Int64(pack >> Int32(2))
                    ] = scale_byte.to(Uint8)
            if const_expr(self.emit_mxfp8_mma):
                k_tiles = Int64(self.mxfp8_k_tiles)
                padded_rows = ((tokens + Int32(127)) >> Int32(7)) << Int32(7)
                if const_expr(self.mxfp8_mma_u32_fast):
                    # Uniform across all 32 lanes: pack 4 consecutive k_grp scales
                    # (lanes +0, +4, +8, +12) into one little-endian Uint32 matching
                    # F8_128x4 [1, m_tiles, k_tiles, 32, 4, 4] and neutral-127 pad
                    # trailing rows [tokens, padded_rows) in the same launch.
                    sb1 = cute.arch.shuffle_sync_bfly(scale_byte, offset=4)
                    sb01 = scale_byte | (sb1 << Uint32(8))
                    sb23 = cute.arch.shuffle_sync_bfly(sb01, offset=8)
                    packed4 = sb01 | (sb23 << Uint32(16))
                    if active and (lane & Int32(15)) == Int32(0):
                        smma_base = Int64(a_scale_mma_ptr.toint())
                        k_tile = Int64(pack >> Int32(4))
                        m_tile = Int64(row >> Int32(7))
                        r_in = Int32(row) & Int32(127)
                        m_quad = Int64(r_in >> Int32(5))
                        m_lane = Int64(r_in & Int32(31))
                        u32_idx = (
                            (m_tile * k_tiles + k_tile) * Int64(32) + m_lane
                        ) * Int64(4) + m_quad
                        _st_global_u32(smma_base + u32_idx * Int64(4), packed4)
                        pad_r = tokens + Int32(row)
                        while pad_r < padded_rows:
                            pm_tile = Int64(pad_r >> Int32(7))
                            pr_in = pad_r & Int32(127)
                            pm_quad = Int64(pr_in >> Int32(5))
                            pm_lane = Int64(pr_in & Int32(31))
                            pu32_idx = (
                                (pm_tile * k_tiles + k_tile) * Int64(32) + pm_lane
                            ) * Int64(4) + pm_quad
                            _st_global_u32(
                                smma_base + pu32_idx * Int64(4), Uint32(0x7F7F7F7F)
                            )
                            pad_r = pad_r + tokens
                else:
                    if active and (lane & Int32(3)) == Int32(0):
                        k_grp = Int32(pack >> Int32(2))
                        k_tile = Int64(k_grp >> Int32(2))
                        k_inner = Int64(k_grp & Int32(3))
                        m_tile = Int64(row >> Int32(7))
                        r_in = Int32(row) & Int32(127)
                        m_quad = Int64(r_in >> Int32(5))
                        m_lane = Int64(r_in & Int32(31))
                        byte_off = (
                            ((m_tile * k_tiles + k_tile) * Int64(32) + m_lane)
                            * Int64(4)
                            + m_quad
                        ) * Int64(4) + k_inner
                        a_scale_mma[byte_off] = scale_byte.to(Uint8)
                        pad_r = tokens + Int32(row)
                        while pad_r < padded_rows:
                            pm_tile = Int64(pad_r >> Int32(7))
                            pr_in = pad_r & Int32(127)
                            pm_quad = Int64(pr_in >> Int32(5))
                            pm_lane = Int64(pr_in & Int32(31))
                            pbyte_off = (
                                ((pm_tile * k_tiles + k_tile) * Int64(32) + pm_lane)
                                * Int64(4)
                                + pm_quad
                            ) * Int64(4) + k_inner
                            a_scale_mma[pbyte_off] = Uint8(127)
                            pad_r = pad_r + tokens

        if const_expr(self.cluster_size > 1):
            # Hold shared memory until every CTA in the cluster has read cta_sq
            cute.arch.cluster_wait()


def _split_pdl_enabled(ordinal: int) -> bool:
    """Enable cluster=1 consumer PDL between ReadOnlyFnPartial and _SplitFinalize on SM120+."""
    import os

    import b12x._lib.compiler as b12x_compiler
    from b12x._lib.utils.pdl import parse_pdl_env

    arch_key = b12x_compiler._device_arch_key(ordinal)
    if arch_key is not None:
        supported = arch_key[1] >= (12, 0)
    else:
        supported = get_sm_version(ordinal) >= 120
    if not supported:
        return False
    specific = parse_pdl_env(os.environ.get("B12X_MHC_SPLIT_PDL"))
    if specific is not None:
        return specific
    global_override = parse_pdl_env(os.environ.get("B12X_SM120_CONSUMER_PDL"))
    if global_override is not None:
        return global_override
    return True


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
def _ld_global_f32_ef(addr: Int64, policy: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Int64(policy).ir_value(loc=loc, ip=ip),
            ],
            "ld.global.L1::evict_first.L2::cache_hint.f32 $0, [$1], $2;",
            "=f,l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_u32(addr: Int64, v0: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
        ],
        "st.global.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_v2_u32(
    addr: Int64, v0: Uint32, v1: Uint32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.u32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _transpose_4x4_u32(x0: Uint32, x1: Uint32, x2: Uint32, x3: Uint32, sub: Int32):
    b0 = (sub & Int32(1)) != Int32(0)
    b1 = (sub & Int32(2)) != Int32(0)
    p0 = cute.arch.shuffle_sync_bfly(x0 if b0 else x1, offset=1)
    p2 = cute.arch.shuffle_sync_bfly(x2 if b0 else x3, offset=1)
    y0 = p0 if b0 else x0
    y1 = x1 if b0 else p0
    y2 = p2 if b0 else x2
    y3 = x3 if b0 else p2
    q0 = cute.arch.shuffle_sync_bfly(y0 if b1 else y2, offset=2)
    q1 = cute.arch.shuffle_sync_bfly(y1 if b1 else y3, offset=2)
    o0 = q0 if b1 else y0
    o1 = q1 if b1 else y1
    o2 = y2 if b1 else q0
    o3 = y3 if b1 else q1
    return o0, o1, o2, o3


class ReadOnlyFnPartialM8:
    """Read-only ``residual_out @ fn.T`` partial projection for M <= 8 (6 compensated TF32 warps).

    Uses direct-register LDG.256 (L1/L2 evict_first) of ``fn`` with warp 4x4 transpose
    (eliminating the 12.6 KB SMEM bounce while preserving exact 4-stream x 32 K order).
    When ``num_partials < hidden // 32``, each CTA strides over multiple K-tiles and
    accumulates into a single partial slot so low-SM GPUs retain free SMs for concurrent
    communication kernels.
    """

    def __init__(
        self,
        hidden: int,
        num_partials: int | None = None,
        *,
        use_pdl: bool = False,
    ):
        self.hidden = int(hidden)
        self.k_tiles = self.hidden // 32
        self.num_partials = self.k_tiles if num_partials is None else int(num_partials)
        if not 1 <= self.num_partials <= self.k_tiles:
            raise ValueError(
                f"ReadOnlyFnPartialM8 num_partials must be in [1, {self.k_tiles}], got {self.num_partials}"
            )
        self.splits = self.num_partials
        self.max_iters = (self.k_tiles + self.num_partials - 1) // self.num_partials
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        res_ptr: cute.Pointer,
        fn_ptr: cute.Pointer,
        partials_ptr: cute.Pointer,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            cute.make_tensor(res_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            fn_ptr,
            cute.make_tensor(partials_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            tokens,
        ).launch(
            grid=(self.num_partials, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        residual_out: cute.Tensor,
        fn_ptr: cute.Pointer,
        partials: cute.Tensor,
        tokens: Int32,
    ):
        bid, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        smem = utils.SmemAllocator()
        a = smem.allocate_tensor(
            BFloat16, cute.make_layout((8, 128), stride=(132, 1)), 16
        )
        half_sum = smem.allocate_tensor(
            Float32, cute.make_layout((8, 24), stride=(24, 1)), 16
        )
        fn_base = Int64(fn_ptr.toint())
        group, sub = lane // 4, lane % 4
        k_half = warp // 3
        n_grp = warp % 3
        mix = n_grp * 8 + group
        row = warp
        fn_aligned32 = (fn_base & Int64(31)) == Int64(0)

        total0, total1 = Float32(0.0), Float32(0.0)
        sq_r_acc = Float32(0.0)

        cute.arch.griddepcontrol_wait()

        for step in cutlass.range_constexpr(self.max_iters):
            k_tile = bid + Int32(step * self.num_partials)
            if k_tile < Int32(self.k_tiles):
                hbase = k_tile * Int32(32)
                # Direct-register LDG.256 (L1/L2 evict_first) of read-only fn weights
                # before griddepcontrol_wait(), eliminating the 12.6 KB zero-reuse SMEM bounce.
                s0_v0 = Uint32(0)
                s0_v1 = Uint32(0)
                s0_v2 = Uint32(0)
                s0_v3 = Uint32(0)
                s0_v4 = Uint32(0)
                s0_v5 = Uint32(0)
                s0_v6 = Uint32(0)
                s0_v7 = Uint32(0)
                s1_v0 = Uint32(0)
                s1_v1 = Uint32(0)
                s1_v2 = Uint32(0)
                s1_v3 = Uint32(0)
                s1_v4 = Uint32(0)
                s1_v5 = Uint32(0)
                s1_v6 = Uint32(0)
                s1_v7 = Uint32(0)
                if warp < 6:
                    fn_mix_off = (
                        Int64(mix) * Int64(4 * self.hidden)
                        + Int64(k_half * 2) * Int64(self.hidden)
                        + Int64(hbase + sub * 8)
                    )
                    addr_s0 = fn_base + fn_mix_off * Int64(4)
                    addr_s1 = addr_s0 + Int64(self.hidden) * Int64(4)
                    if fn_aligned32:
                        s0_v0, s0_v1, s0_v2, s0_v3, s0_v4, s0_v5, s0_v6, s0_v7 = (
                            _ld_global_nc_ef_v8_u32(addr_s0)
                        )
                        s1_v0, s1_v1, s1_v2, s1_v3, s1_v4, s1_v5, s1_v6, s1_v7 = (
                            _ld_global_nc_ef_v8_u32(addr_s1)
                        )
                    else:
                        fn_t = cute.make_tensor(
                            fn_ptr, cute.make_layout((Int64(1) << Int64(30),))
                        )
                        s0_v0 = f32_to_raw_bits(Float32(fn_t[fn_mix_off + Int64(0)]))
                        s0_v1 = f32_to_raw_bits(Float32(fn_t[fn_mix_off + Int64(1)]))
                        s0_v2 = f32_to_raw_bits(Float32(fn_t[fn_mix_off + Int64(2)]))
                        s0_v3 = f32_to_raw_bits(Float32(fn_t[fn_mix_off + Int64(3)]))
                        s0_v4 = f32_to_raw_bits(Float32(fn_t[fn_mix_off + Int64(4)]))
                        s0_v5 = f32_to_raw_bits(Float32(fn_t[fn_mix_off + Int64(5)]))
                        s0_v6 = f32_to_raw_bits(Float32(fn_t[fn_mix_off + Int64(6)]))
                        s0_v7 = f32_to_raw_bits(Float32(fn_t[fn_mix_off + Int64(7)]))
                        fn_mix_off1 = fn_mix_off + Int64(self.hidden)
                        s1_v0 = f32_to_raw_bits(Float32(fn_t[fn_mix_off1 + Int64(0)]))
                        s1_v1 = f32_to_raw_bits(Float32(fn_t[fn_mix_off1 + Int64(1)]))
                        s1_v2 = f32_to_raw_bits(Float32(fn_t[fn_mix_off1 + Int64(2)]))
                        s1_v3 = f32_to_raw_bits(Float32(fn_t[fn_mix_off1 + Int64(3)]))
                        s1_v4 = f32_to_raw_bits(Float32(fn_t[fn_mix_off1 + Int64(4)]))
                        s1_v5 = f32_to_raw_bits(Float32(fn_t[fn_mix_off1 + Int64(5)]))
                        s1_v6 = f32_to_raw_bits(Float32(fn_t[fn_mix_off1 + Int64(6)]))
                        s1_v7 = f32_to_raw_bits(Float32(fn_t[fn_mix_off1 + Int64(7)]))
                if cutlass.const_expr(self.use_pdl and step == 0):
                    cute.arch.griddepcontrol_wait()
                    cute.arch.griddepcontrol_launch_dependents()
                h = hbase + lane
                r0, r1, r2, r3 = Float32(0), Float32(0), Float32(0), Float32(0)
                if row < tokens:
                    rbase = Int64(row) * Int64(4 * self.hidden) + Int64(h)
                    r0 = Float32(residual_out[rbase + Int64(0 * self.hidden)])
                    r1 = Float32(residual_out[rbase + Int64(1 * self.hidden)])
                    r2 = Float32(residual_out[rbase + Int64(2 * self.hidden)])
                    r3 = Float32(residual_out[rbase + Int64(3 * self.hidden)])
                    sq_r_acc = sq_r_acc + (r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3)
                a[row, 0 + lane] = r0.to(BFloat16)
                a[row, 32 + lane] = r1.to(BFloat16)
                a[row, 64 + lane] = r2.to(BFloat16)
                a[row, 96 + lane] = r3.to(BFloat16)
                cute.arch.sync_threads()

                if warp < 6:
                    s0_lo = _transpose_4x4_u32(s0_v0, s0_v1, s0_v2, s0_v3, sub)
                    s0_hi = _transpose_4x4_u32(s0_v4, s0_v5, s0_v6, s0_v7, sub)
                    hi0, hi1, hi2, hi3 = Float32(0), Float32(0), Float32(0), Float32(0)
                    lo0, lo1, lo2, lo3 = Float32(0), Float32(0), Float32(0), Float32(0)
                    for kk in cutlass.range_constexpr(4):
                        k0 = (k_half * 8 + kk) * 8 + sub
                        k1 = k0 + 4
                        a0 = f32_to_raw_bits(Float32(a[group, k0]))
                        a2 = f32_to_raw_bits(Float32(a[group, k1]))
                        b0 = u32_as_f32(s0_lo[kk])
                        b1 = u32_as_f32(s0_hi[kk])
                        h0, h1 = f32_to_tf32_bits(b0), f32_to_tf32_bits(b1)
                        hi0, hi1, hi2, hi3 = tf32_mma_m16n8k8_f32(
                            hi0, hi1, hi2, hi3, a0, Uint32(0), a2, Uint32(0), h0, h1
                        )
                        lo0, lo1, lo2, lo3 = tf32_mma_m16n8k8_f32(
                            lo0,
                            lo1,
                            lo2,
                            lo3,
                            a0,
                            Uint32(0),
                            a2,
                            Uint32(0),
                            _tf32_residual_bits(b0, h0),
                            _tf32_residual_bits(b1, h1),
                        )
                    total0 += hi0 + lo0
                    total1 += hi1 + lo1

                    s1_lo = _transpose_4x4_u32(s1_v0, s1_v1, s1_v2, s1_v3, sub)
                    s1_hi = _transpose_4x4_u32(s1_v4, s1_v5, s1_v6, s1_v7, sub)
                    hi0, hi1, hi2, hi3 = Float32(0), Float32(0), Float32(0), Float32(0)
                    lo0, lo1, lo2, lo3 = Float32(0), Float32(0), Float32(0), Float32(0)
                    for kk in cutlass.range_constexpr(4):
                        k0 = (k_half * 8 + 4 + kk) * 8 + sub
                        k1 = k0 + 4
                        a0 = f32_to_raw_bits(Float32(a[group, k0]))
                        a2 = f32_to_raw_bits(Float32(a[group, k1]))
                        b0 = u32_as_f32(s1_lo[kk])
                        b1 = u32_as_f32(s1_hi[kk])
                        h0, h1 = f32_to_tf32_bits(b0), f32_to_tf32_bits(b1)
                        hi0, hi1, hi2, hi3 = tf32_mma_m16n8k8_f32(
                            hi0, hi1, hi2, hi3, a0, Uint32(0), a2, Uint32(0), h0, h1
                        )
                        lo0, lo1, lo2, lo3 = tf32_mma_m16n8k8_f32(
                            lo0,
                            lo1,
                            lo2,
                            lo3,
                            a0,
                            Uint32(0),
                            a2,
                            Uint32(0),
                            _tf32_residual_bits(b0, h0),
                            _tf32_residual_bits(b1, h1),
                        )
                    total0 += hi0 + lo0
                    total1 += hi1 + lo1
            if const_expr(self.max_iters > 1 and step + 1 < self.max_iters):
                cute.arch.sync_threads()

        if warp >= 3 and warp < 6:
            n0 = n_grp * 8 + sub * 2
            half_sum[group, n0] = total0
            half_sum[group, n0 + 1] = total1
        sq_r = _warp_allreduce_sum(sq_r_acc)
        cute.arch.sync_threads()
        if warp < 3 and group < tokens:
            n0 = n_grp * 8 + sub * 2
            pbase = (Int64(group) * Int64(self.num_partials) + Int64(bid)) * Int64(
                _PARTIAL_STRIDE
            )
            partials[pbase + Int64(n0 + 1)] = total0 + half_sum[group, n0]
            partials[pbase + Int64(n0 + 2)] = total1 + half_sum[group, n0 + 1]
        if lane == 0 and row < tokens:
            pbase = (Int64(row) * Int64(self.num_partials) + Int64(bid)) * Int64(
                _PARTIAL_STRIDE
            )
            partials[pbase] = sq_r


class ReadOnlyFnPartial:
    """Read-only ``residual_out @ fn.T`` partial projection for M <= 256 (tile_m=32, 6 TF32 warps).

    Uses a 2D ``(ceil(tokens / 32), num_partials, 1)`` grid with 20.6 KiB SMEM per CTA
    (``a[32, 128]`` BF16 + ``b[24, 128]`` FP32, stride 132) and compensated TF32
    ``m16n8k8`` MMAs matching ``_FusedPartial`` bit-for-bit. When ``num_partials < hidden // 32``,
    each CTA strides over multiple K-tiles and accumulates into a single partial slot so
    low-SM GPUs retain free SMs for concurrent communication kernels.
    """

    def __init__(
        self,
        hidden: int,
        num_partials: int | None = None,
        *,
        use_pdl: bool = False,
    ):
        self.hidden = int(hidden)
        self.k_tiles = self.hidden // 32
        self.num_partials = self.k_tiles if num_partials is None else int(num_partials)
        if not 1 <= self.num_partials <= self.k_tiles:
            raise ValueError(
                f"ReadOnlyFnPartial num_partials must be in [1, {self.k_tiles}], got {self.num_partials}"
            )
        self.splits = self.num_partials
        self.max_iters = (self.k_tiles + self.num_partials - 1) // self.num_partials
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        res_ptr: cute.Pointer,
        fn_ptr: cute.Pointer,
        partials_ptr: cute.Pointer,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            cute.make_tensor(res_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            fn_ptr,
            cute.make_tensor(partials_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            tokens,
        ).launch(
            grid=((tokens + Int32(31)) // Int32(32), self.num_partials, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        residual_out: cute.Tensor,
        fn_ptr: cute.Pointer,
        partials: cute.Tensor,
        tokens: Int32,
    ):
        tile, bid, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        smem = utils.SmemAllocator()
        a = smem.allocate_tensor(
            BFloat16, cute.make_layout((32, 128), stride=(132, 1)), 16
        )
        b = smem.allocate_tensor(
            Float32, cute.make_layout((24, 128), stride=(132, 1)), 16
        )
        bbase = shared_ptr_to_u32(b.iterator)
        fn_base = Int64(fn_ptr.toint())
        evict_policy = create_l2_evict_first_policy()
        m_base = tile * Int32(32)
        group, sub = lane // 4, lane % 4
        row0 = (warp // 3) * 16 + group
        row1 = row0 + 8
        mix = (warp % 3) * 8 + group
        n0 = (warp % 3) * 8 + sub * 2

        sq_r_acc = cute.make_rmem_tensor((4,), Float32)
        for mi in cutlass.range_constexpr(4):
            sq_r_acc[mi] = Float32(0.0)
        total0, total1, total2, total3 = (
            Float32(0),
            Float32(0),
            Float32(0),
            Float32(0),
        )

        cute.arch.griddepcontrol_wait()

        for step in cutlass.range_constexpr(self.max_iters):
            k_tile = bid + Int32(step * self.num_partials)
            if k_tile < Int32(self.k_tiles):
                hbase = k_tile * Int32(32)
                for i in cutlass.range_constexpr(3):
                    linear = i * 1024 + tid * 4
                    n, k = linear // 128, linear % 128
                    src = (
                        Int64(n) * Int64(4 * self.hidden)
                        + Int64(k // 32) * Int64(self.hidden)
                        + Int64(hbase + k % 32)
                    )
                    dst = bbase + (n * 132 + k) * 4
                    address = fn_base + src * Int64(4)
                    if (address & Int64(15)) == Int64(0):
                        cp_async4_shared_global_l2hint(dst, address, evict_policy)
                    else:
                        for part in cutlass.range_constexpr(4):
                            cp_async_u32_shared_global_l2hint(
                                dst + part * 4, address + Int64(part * 4), evict_policy
                            )
                cute.arch.cp_async_commit_group()
                if cutlass.const_expr(self.use_pdl and step == 0):
                    cute.arch.griddepcontrol_wait()
                    cute.arch.griddepcontrol_launch_dependents()

                h = hbase + lane
                for mi in cutlass.range_constexpr(4):
                    localrow = warp + mi * 8
                    row = m_base + localrow
                    r0, r1, r2, r3 = Float32(0), Float32(0), Float32(0), Float32(0)
                    if row < tokens:
                        rbase = Int64(row) * Int64(4 * self.hidden) + Int64(h)
                        r0 = Float32(residual_out[rbase + Int64(0 * self.hidden)])
                        r1 = Float32(residual_out[rbase + Int64(1 * self.hidden)])
                        r2 = Float32(residual_out[rbase + Int64(2 * self.hidden)])
                        r3 = Float32(residual_out[rbase + Int64(3 * self.hidden)])
                        sq_r_acc[mi] = sq_r_acc[mi] + (
                            r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3
                        )
                    a[localrow, 0 + lane] = r0.to(BFloat16)
                    a[localrow, 32 + lane] = r1.to(BFloat16)
                    a[localrow, 64 + lane] = r2.to(BFloat16)
                    a[localrow, 96 + lane] = r3.to(BFloat16)
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

                if warp < 6 and m_base + (warp // 3) * 16 < tokens:
                    hi0, hi1, hi2, hi3 = Float32(0), Float32(0), Float32(0), Float32(0)
                    lo0, lo1, lo2, lo3 = Float32(0), Float32(0), Float32(0), Float32(0)
                    for kk in cutlass.range_constexpr(16):
                        k0 = kk * 8 + sub
                        k1 = k0 + 4
                        a0 = f32_to_raw_bits(Float32(a[row0, k0]))
                        a1 = f32_to_raw_bits(Float32(a[row1, k0]))
                        a2 = f32_to_raw_bits(Float32(a[row0, k1]))
                        a3 = f32_to_raw_bits(Float32(a[row1, k1]))
                        b0 = Float32(b[mix, k0])
                        b1 = Float32(b[mix, k1])
                        h0, h1 = f32_to_tf32_bits(b0), f32_to_tf32_bits(b1)
                        hi0, hi1, hi2, hi3 = tf32_mma_m16n8k8_f32(
                            hi0, hi1, hi2, hi3, a0, a1, a2, a3, h0, h1
                        )
                        lo0, lo1, lo2, lo3 = tf32_mma_m16n8k8_f32(
                            lo0,
                            lo1,
                            lo2,
                            lo3,
                            a0,
                            a1,
                            a2,
                            a3,
                            _tf32_residual_bits(b0, h0),
                            _tf32_residual_bits(b1, h1),
                        )
                        if const_expr(kk % 4 == 3):
                            total0 += hi0 + lo0
                            total1 += hi1 + lo1
                            total2 += hi2 + lo2
                            total3 += hi3 + lo3
                            hi0, hi1, hi2, hi3 = (
                                Float32(0),
                                Float32(0),
                                Float32(0),
                                Float32(0),
                            )
                            lo0, lo1, lo2, lo3 = (
                                Float32(0),
                                Float32(0),
                                Float32(0),
                                Float32(0),
                            )
            if const_expr(self.max_iters > 1 and step + 1 < self.max_iters):
                cute.arch.sync_threads()

        for mi in cutlass.range_constexpr(4):
            localrow = warp + mi * 8
            row = m_base + localrow
            sq_r = _warp_allreduce_sum(sq_r_acc[mi])
            if lane == 0 and row < tokens:
                pbase = (Int64(row) * Int64(self.num_partials) + Int64(bid)) * Int64(
                    _PARTIAL_STRIDE
                )
                partials[pbase] = sq_r
        if warp < 6 and m_base + (warp // 3) * 16 < tokens:
            if m_base + row0 < tokens:
                p0 = (
                    Int64(m_base + row0) * Int64(self.num_partials) + Int64(bid)
                ) * Int64(_PARTIAL_STRIDE)
                partials[p0 + Int64(n0 + 1)] = total0
                partials[p0 + Int64(n0 + 2)] = total1
            if m_base + row1 < tokens:
                p1 = (
                    Int64(m_base + row1) * Int64(self.num_partials) + Int64(bid)
                ) * Int64(_PARTIAL_STRIDE)
                partials[p1 + Int64(n0 + 1)] = total2
                partials[p1 + Int64(n0 + 2)] = total3


@cute.jit
def _reg_sinkhorn_4x4(
    c00: Float32,
    c01: Float32,
    c02: Float32,
    c03: Float32,
    c10: Float32,
    c11: Float32,
    c12: Float32,
    c13: Float32,
    c20: Float32,
    c21: Float32,
    c22: Float32,
    c23: Float32,
    c30: Float32,
    c31: Float32,
    c32: Float32,
    c33: Float32,
    hc_eps: Float32,
    sinkhorn_iters: cutlass.Constexpr[int],
):
    """0-ULP register-resident 4x4 Sinkhorn matching warp-shuffle tree order exactly."""

    def _max4(a: Float32, b: Float32, c: Float32, d: Float32) -> Float32:
        return fmax_f32(fmax_f32(a, b), fmax_f32(c, d))

    rm0 = _max4(c00, c01, c02, c03)
    rm1 = _max4(c10, c11, c12, c13)
    rm2 = _max4(c20, c21, c22, c23)
    rm3 = _max4(c30, c31, c32, c33)

    c00 = cute.math.exp(c00 - rm0, fastmath=True)
    c01 = cute.math.exp(c01 - rm0, fastmath=True)
    c02 = cute.math.exp(c02 - rm0, fastmath=True)
    c03 = cute.math.exp(c03 - rm0, fastmath=True)
    c10 = cute.math.exp(c10 - rm1, fastmath=True)
    c11 = cute.math.exp(c11 - rm1, fastmath=True)
    c12 = cute.math.exp(c12 - rm1, fastmath=True)
    c13 = cute.math.exp(c13 - rm1, fastmath=True)
    c20 = cute.math.exp(c20 - rm2, fastmath=True)
    c21 = cute.math.exp(c21 - rm2, fastmath=True)
    c22 = cute.math.exp(c22 - rm2, fastmath=True)
    c23 = cute.math.exp(c23 - rm2, fastmath=True)
    c30 = cute.math.exp(c30 - rm3, fastmath=True)
    c31 = cute.math.exp(c31 - rm3, fastmath=True)
    c32 = cute.math.exp(c32 - rm3, fastmath=True)
    c33 = cute.math.exp(c33 - rm3, fastmath=True)

    ir0 = cute.arch.rcp_approx((c00 + c01) + (c02 + c03))
    ir1 = cute.arch.rcp_approx((c10 + c11) + (c12 + c13))
    ir2 = cute.arch.rcp_approx((c20 + c21) + (c22 + c23))
    ir3 = cute.arch.rcp_approx((c30 + c31) + (c32 + c33))
    c00 = c00 * ir0 + hc_eps
    c01 = c01 * ir0 + hc_eps
    c02 = c02 * ir0 + hc_eps
    c03 = c03 * ir0 + hc_eps
    c10 = c10 * ir1 + hc_eps
    c11 = c11 * ir1 + hc_eps
    c12 = c12 * ir1 + hc_eps
    c13 = c13 * ir1 + hc_eps
    c20 = c20 * ir2 + hc_eps
    c21 = c21 * ir2 + hc_eps
    c22 = c22 * ir2 + hc_eps
    c23 = c23 * ir2 + hc_eps
    c30 = c30 * ir3 + hc_eps
    c31 = c31 * ir3 + hc_eps
    c32 = c32 * ir3 + hc_eps
    c33 = c33 * ir3 + hc_eps

    ic0 = cute.arch.rcp_approx(((c00 + c10) + (c20 + c30)) + hc_eps)
    ic1 = cute.arch.rcp_approx(((c01 + c11) + (c21 + c31)) + hc_eps)
    ic2 = cute.arch.rcp_approx(((c02 + c12) + (c22 + c32)) + hc_eps)
    ic3 = cute.arch.rcp_approx(((c03 + c13) + (c23 + c33)) + hc_eps)
    c00 *= ic0
    c10 *= ic0
    c20 *= ic0
    c30 *= ic0
    c01 *= ic1
    c11 *= ic1
    c21 *= ic1
    c31 *= ic1
    c02 *= ic2
    c12 *= ic2
    c22 *= ic2
    c32 *= ic2
    c03 *= ic3
    c13 *= ic3
    c23 *= ic3
    c33 *= ic3

    for _ in cutlass.range_constexpr(sinkhorn_iters - 1):
        ir0 = cute.arch.rcp_approx(((c00 + c01) + (c02 + c03)) + hc_eps)
        ir1 = cute.arch.rcp_approx(((c10 + c11) + (c12 + c13)) + hc_eps)
        ir2 = cute.arch.rcp_approx(((c20 + c21) + (c22 + c23)) + hc_eps)
        ir3 = cute.arch.rcp_approx(((c30 + c31) + (c32 + c33)) + hc_eps)
        c00 *= ir0
        c01 *= ir0
        c02 *= ir0
        c03 *= ir0
        c10 *= ir1
        c11 *= ir1
        c12 *= ir1
        c13 *= ir1
        c20 *= ir2
        c21 *= ir2
        c22 *= ir2
        c23 *= ir2
        c30 *= ir3
        c31 *= ir3
        c32 *= ir3
        c33 *= ir3

        ic0 = cute.arch.rcp_approx(((c00 + c10) + (c20 + c30)) + hc_eps)
        ic1 = cute.arch.rcp_approx(((c01 + c11) + (c21 + c31)) + hc_eps)
        ic2 = cute.arch.rcp_approx(((c02 + c12) + (c22 + c32)) + hc_eps)
        ic3 = cute.arch.rcp_approx(((c03 + c13) + (c23 + c33)) + hc_eps)
        c00 *= ic0
        c10 *= ic0
        c20 *= ic0
        c30 *= ic0
        c01 *= ic1
        c11 *= ic1
        c21 *= ic1
        c31 *= ic1
        c02 *= ic2
        c12 *= ic2
        c22 *= ic2
        c32 *= ic2
        c03 *= ic3
        c13 *= ic3
        c23 *= ic3
        c33 *= ic3

    return (
        c00,
        c01,
        c02,
        c03,
        c10,
        c11,
        c12,
        c13,
        c20,
        c21,
        c22,
        c23,
        c30,
        c31,
        c32,
        c33,
    )


class _SplitFinalize:
    """Reduce split-K partials and run register-only 4x4 Sinkhorn to produce (pre_out, post_out, comb_out)."""

    def __init__(
        self,
        hidden: int,
        rms_eps: float,
        hc_eps: float,
        sinkhorn_iters: int,
        num_partials: int | None = None,
        *,
        use_pdl: bool = False,
    ):
        self.hidden = int(hidden)
        self.rms_eps = float(rms_eps)
        self.hc_eps = float(hc_eps)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.use_pdl = bool(use_pdl)
        self.splits = self.hidden // 32 if num_partials is None else int(num_partials)
        self.num_warps = 16 if (self.splits % 16 == 0) else 8
        if self.splits <= 0 or (self.splits % self.num_warps) != 0:
            raise ValueError(
                f"_SplitFinalize requires positive num_partials divisible by 8, got {self.splits}"
            )
        self.splits_per_warp = self.splits // self.num_warps

    @cute.jit
    def __call__(
        self,
        partials_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        bias_ptr: cute.Pointer,
        pre_ptr: cute.Pointer,
        post_ptr: cute.Pointer,
        comb_ptr: cute.Pointer,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            cute.make_tensor(partials_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(scale_ptr, cute.make_layout((Int64(1) << Int64(16),))),
            cute.make_tensor(bias_ptr, cute.make_layout((Int64(1) << Int64(16),))),
            cute.make_tensor(pre_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(post_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(comb_ptr, cute.make_layout((Int64(1) << Int64(30),))),
        ).launch(
            grid=(tokens, 1, 1),
            block=(self.num_warps * 32, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        partials: cute.Tensor,
        scale: cute.Tensor,
        bias: cute.Tensor,
        pre: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
    ):
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % 32
        warp = tid // 32

        smem = utils.SmemAllocator()
        warp_partials = smem.allocate_tensor(
            Float32, cute.make_layout((self.num_warps, 32), stride=(32, 1)), 16
        )
        # Pre-load read-only scale/bias into SMEM before PDL wait so they
        # overlap with ReadOnlyFnPartial's compute and epilogue.
        sb_smem = smem.allocate_tensor(Float32, cute.make_layout((32,)), 16)
        if warp == 0:
            if lane < 24:
                sb_smem[lane] = Float32(bias[lane])
            elif lane < 27:
                sb_smem[lane] = Float32(scale[lane - 24])
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if lane < 25:
            acc = Float32(0)
            row_base = Int64(row) * Int64(self.splits)
            split_base = warp * self.splits_per_warp
            p_base_ptr = get_ptr_as_int64(partials, Int64(0))
            evict_policy = create_l2_evict_first_policy().to(Int64)
            # Pre-issue all splits_per_warp coherent evict-first loads to expose
            # full L2 MLP before summing in exact s=0..splits_per_warp-1 order.
            loaded = cute.make_rmem_tensor((self.splits_per_warp,), Float32)
            for s in cutlass.range_constexpr(self.splits_per_warp):
                idx = (row_base + Int64(split_base + s)) * Int64(
                    _PARTIAL_STRIDE
                ) + Int64(lane)
                loaded[s] = _ld_global_f32_ef(p_base_ptr + idx * Int64(4), evict_policy)
            for s in cutlass.range_constexpr(self.splits_per_warp):
                acc += loaded[s]
            warp_partials[warp, lane] = acc
        cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        if warp == 0:
            value = Float32(0)
            if lane < 25:
                for w in cutlass.range_constexpr(self.num_warps):
                    value += warp_partials[w, lane]
                warp_partials[0, lane] = value
            cute.arch.sync_warp()
            square = Float32(cute.arch.shuffle_sync(value, Int32(0)))
            inv = cute.math.rsqrt(
                square / Float32(4 * self.hidden) + Float32(self.rms_eps), fastmath=True
            )
            if lane >= 1 and lane <= 4:
                i = lane - 1
                pre[Int64(row) * Int64(4) + Int64(i)] = Float32(1) / (
                    Float32(1)
                    + cute.math.exp(
                        -(value * inv * sb_smem[24] + sb_smem[i]),
                        fastmath=True,
                    )
                ) + Float32(self.hc_eps)
            if lane >= 5 and lane <= 8:
                i = lane - 5
                post[Int64(row) * Int64(4) + Int64(i)] = Float32(2) / (
                    Float32(1)
                    + cute.math.exp(
                        -(value * inv * sb_smem[25] + sb_smem[i + 4]),
                        fastmath=True,
                    )
                )
            if lane == 0:
                s2 = sb_smem[26]
                out_c = _reg_sinkhorn_4x4(
                    Float32(warp_partials[0, 9]) * inv * s2 + sb_smem[8],
                    Float32(warp_partials[0, 10]) * inv * s2 + sb_smem[9],
                    Float32(warp_partials[0, 11]) * inv * s2 + sb_smem[10],
                    Float32(warp_partials[0, 12]) * inv * s2 + sb_smem[11],
                    Float32(warp_partials[0, 13]) * inv * s2 + sb_smem[12],
                    Float32(warp_partials[0, 14]) * inv * s2 + sb_smem[13],
                    Float32(warp_partials[0, 15]) * inv * s2 + sb_smem[14],
                    Float32(warp_partials[0, 16]) * inv * s2 + sb_smem[15],
                    Float32(warp_partials[0, 17]) * inv * s2 + sb_smem[16],
                    Float32(warp_partials[0, 18]) * inv * s2 + sb_smem[17],
                    Float32(warp_partials[0, 19]) * inv * s2 + sb_smem[18],
                    Float32(warp_partials[0, 20]) * inv * s2 + sb_smem[19],
                    Float32(warp_partials[0, 21]) * inv * s2 + sb_smem[20],
                    Float32(warp_partials[0, 22]) * inv * s2 + sb_smem[21],
                    Float32(warp_partials[0, 23]) * inv * s2 + sb_smem[22],
                    Float32(warp_partials[0, 24]) * inv * s2 + sb_smem[23],
                    Float32(self.hc_eps),
                    self.sinkhorn_iters,
                )
                cbase = Int64(row) * Int64(16)
                c_addr = get_ptr_as_int64(comb, cbase)
                if (c_addr & Int64(15)) == Int64(0):
                    for g4 in cutlass.range_constexpr(4):
                        st_global_v4_u32(
                            c_addr + Int64(g4 * 16),
                            f32_to_raw_bits(out_c[g4 * 4 + 0]),
                            f32_to_raw_bits(out_c[g4 * 4 + 1]),
                            f32_to_raw_bits(out_c[g4 * 4 + 2]),
                            f32_to_raw_bits(out_c[g4 * 4 + 3]),
                        )
                else:
                    for idx in cutlass.range_constexpr(16):
                        comb[cbase + Int64(idx)] = out_c[idx]


def _cluster_post_y_norm_context_key(
    ordinal: int,
    hidden: int,
    pre_only: bool,
    norm_eps: float,
    norm_dtype: torch.dtype,
    *,
    cluster_size: int | None = None,
    emit_mxfp8: bool = False,
    emit_mxfp8_mma: bool = False,
):
    if cluster_size is not None:
        return ()
    return (mhc_post_ynorm_cluster4_max_m(), mhc_post_ynorm_cluster2_max_m())


@program_cache(context_key=_cluster_post_y_norm_context_key)
def compile_cluster_post_y_norm(
    ordinal: int,
    hidden: int,
    pre_only: bool,
    norm_eps: float,
    norm_dtype: torch.dtype,
    *,
    cluster_size: int | None = None,
    emit_mxfp8: bool = False,
    emit_mxfp8_mma: bool = False,
):
    hidden = int(hidden)
    pre_only = bool(pre_only)
    norm_eps = float(norm_eps)
    norm_is_bf16 = norm_dtype == torch.bfloat16
    emit_mxfp8 = bool(emit_mxfp8)
    emit_mxfp8_mma = bool(emit_mxfp8_mma)
    if emit_mxfp8_mma and not emit_mxfp8:
        raise ValueError(
            "compile_cluster_post_y_norm(emit_mxfp8_mma=True) requires emit_mxfp8=True"
        )
    norm_cute_dt = BFloat16 if norm_is_bf16 else Float32
    cluster_sizes = (8, 4, 2, 1) if cluster_size is None else (int(cluster_size),)
    cluster4_max_m = mhc_post_ynorm_cluster4_max_m() if cluster_size is None else 0
    cluster2_max_m = mhc_post_ynorm_cluster2_max_m() if cluster_size is None else 0

    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(norm_cute_dt, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
    )
    compiled_by_cluster: dict[int, object] = {}
    with torch.cuda.device(ordinal):
        for cs in cluster_sizes:
            kernel = ClusterMhcPostYNorm(
                hidden,
                pre_only,
                norm_eps,
                norm_is_bf16,
                cluster_size=cs,
                emit_mxfp8=emit_mxfp8,
                emit_mxfp8_mma=emit_mxfp8_mma,
            )
            key = (
                hidden,
                pre_only,
                norm_eps,
                "bf16" if norm_is_bf16 else "fp32",
                cs,
                emit_mxfp8,
            )
            if emit_mxfp8_mma:
                key = (*key, True)
            compiled_by_cluster[cs] = b12x_compile(
                kernel,
                *fake,
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "norm.mhc.cluster_post_y_norm", 4, key
                ),
            )
    fixed_raw = (
        compiled_by_cluster[cluster_sizes[0]] if len(cluster_sizes) == 1 else None
    )

    def run(
        x,
        residual,
        prev_post,
        prev_comb,
        incoming,
        norm_weight,
        out,
        y,
        a_values=None,
        a_scales=None,
        a_scale_mma=None,
        stream=None,
    ):
        tokens = int(residual.shape[0])
        if tokens == 0:
            return
        if emit_mxfp8_mma and a_scale_mma is None:
            raise ValueError(
                "compile_cluster_post_y_norm(emit_mxfp8_mma=True) requires a_scale_mma"
            )
        raw = (
            fixed_raw
            if fixed_raw is not None
            else compiled_by_cluster[
                _select_split_lagged_cluster_size(
                    tokens,
                    cluster4_max_m=cluster4_max_m,
                    cluster2_max_m=cluster2_max_m,
                )
            ]
        )
        x_t = residual if pre_only else x
        pp_t = incoming if pre_only else prev_post
        pc_t = incoming if pre_only else prev_comb
        av_t = a_values if (emit_mxfp8 and a_values is not None) else y
        as_t = a_scales if (emit_mxfp8 and a_scales is not None) else y
        smma_t = a_scale_mma if (emit_mxfp8_mma and a_scale_mma is not None) else y
        stream_int = stream.cuda_stream if hasattr(stream, "cuda_stream") else stream
        run_compiled(
            raw,
            (
                make_ptr(
                    BFloat16, x_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    BFloat16,
                    residual.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Float32, pp_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Float32, pc_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Float32,
                    incoming.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    norm_cute_dt,
                    norm_weight.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    BFloat16, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    BFloat16, y.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    Uint32, av_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    Uint8, as_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    Uint8, smma_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                Int32(tokens),
                cuda_stream_from_int_or_current(stream_int),
            ),
        )

    return attach_programs(run, *compiled_by_cluster.values())


def _readonly_fn_cache_context_key(
    ordinal: int,
    hidden: int,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    *,
    max_tokens: int | None = None,
    m8_grid_ctas: int | None = None,
    wide_grid_ctas: int | None = None,
):
    return (None if m8_grid_ctas is not None else mhc_ro_m8_k_steps(hidden),)


@program_cache(context_key=_readonly_fn_cache_context_key)
def compile_readonly_fn_sinkhorn(
    ordinal: int,
    hidden: int,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    *,
    max_tokens: int | None = None,
    m8_grid_ctas: int | None = None,
    wide_grid_ctas: int | None = None,
):
    hidden = int(hidden)
    rms_eps = float(rms_eps)
    hc_eps = float(hc_eps)
    sinkhorn_iters = int(sinkhorn_iters)
    if max_tokens is not None:
        max_tokens = int(max_tokens)
        if not 1 <= max_tokens <= SPLIT_LAGGED_MAX_TOKENS:
            raise ValueError(
                f"max_tokens must be in [1, {SPLIT_LAGGED_MAX_TOKENS}], got {max_tokens}"
            )
        need_m8 = max_tokens <= 8
        need_wide = max_tokens > 8
    else:
        need_m8 = True
        need_wide = True

    sm_count = None
    if m8_grid_ctas is None or wide_grid_ctas is None:
        sm_count = _available_sm_count(ordinal)
        if sm_count is None:
            sm_count = int(get_active_sm_count(ordinal))
    m8_num_partials = (
        readonly_fn_m8_grid_ctas(hidden, sm_count)
        if m8_grid_ctas is None
        else int(m8_grid_ctas)
    )
    wide_num_partials = (
        readonly_fn_wide_grid_ctas(hidden, sm_count)
        if wide_grid_ctas is None
        else int(wide_grid_ctas)
    )

    fake_p = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
    )
    fake_f = (
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    raw_partial_m8 = None
    raw_partial_wide = None
    raw_finalize_m8 = None
    raw_finalize_wide = None
    use_pdl = _split_pdl_enabled(ordinal)
    programs = []
    with torch.cuda.device(ordinal):
        if need_m8:
            raw_partial_m8 = b12x_compile(
                ReadOnlyFnPartialM8(
                    hidden, num_partials=m8_num_partials, use_pdl=use_pdl
                ),
                *fake_p,
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "norm.mhc.readonly_fn_partial_m8",
                    9,
                    (hidden, m8_num_partials, use_pdl),
                ),
            )
            programs.append(raw_partial_m8)
            raw_finalize_m8 = b12x_compile(
                _SplitFinalize(
                    hidden,
                    rms_eps,
                    hc_eps,
                    sinkhorn_iters,
                    num_partials=m8_num_partials,
                    use_pdl=use_pdl,
                ),
                *fake_f,
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "norm.mhc.split_finalize",
                    8,
                    (hidden, m8_num_partials, rms_eps, hc_eps, sinkhorn_iters, use_pdl),
                ),
            )
            programs.append(raw_finalize_m8)
        if need_wide:
            raw_partial_wide = b12x_compile(
                ReadOnlyFnPartial(
                    hidden, num_partials=wide_num_partials, use_pdl=use_pdl
                ),
                *fake_p,
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "norm.mhc.readonly_fn_partial",
                    7,
                    (hidden, wide_num_partials, use_pdl),
                ),
            )
            programs.append(raw_partial_wide)
            if raw_finalize_m8 is not None and m8_num_partials == wide_num_partials:
                raw_finalize_wide = raw_finalize_m8
            else:
                raw_finalize_wide = b12x_compile(
                    _SplitFinalize(
                        hidden,
                        rms_eps,
                        hc_eps,
                        sinkhorn_iters,
                        num_partials=wide_num_partials,
                        use_pdl=use_pdl,
                    ),
                    *fake_f,
                    Int32(1),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key(
                        "norm.mhc.split_finalize",
                        8,
                        (
                            hidden,
                            wide_num_partials,
                            rms_eps,
                            hc_eps,
                            sinkhorn_iters,
                            use_pdl,
                        ),
                    ),
                )
                programs.append(raw_finalize_wide)

    def run(
        residual_out,
        fn,
        scale,
        bias,
        partials,
        pre_out,
        post_out,
        comb_out,
        stream=None,
    ):
        tokens = int(residual_out.shape[0])
        if tokens == 0:
            return
        if tokens > SPLIT_LAGGED_MAX_TOKENS:
            raise ValueError(
                f"split-lagged mHC supports at most {SPLIT_LAGGED_MAX_TOKENS} tokens, got {tokens}"
            )
        if tokens <= 8 and raw_partial_m8 is not None:
            raw_partial = raw_partial_m8
            raw_finalize = raw_finalize_m8
        elif raw_partial_wide is not None:
            raw_partial = raw_partial_wide
            raw_finalize = raw_finalize_wide
        else:
            raise ValueError(
                f"split-lagged mHC runner was compiled for tokens <= 8, got {tokens}"
            )
        stream_int = stream.cuda_stream if hasattr(stream, "cuda_stream") else stream
        cs = cuda_stream_from_int_or_current(stream_int)
        p_ptr = make_ptr(
            Float32, partials.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
        )
        run_compiled(
            raw_partial,
            (
                make_ptr(
                    BFloat16,
                    residual_out.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Float32, fn.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                p_ptr,
                Int32(tokens),
                cs,
            ),
        )
        run_compiled(
            raw_finalize,
            (
                p_ptr,
                make_ptr(
                    Float32, scale.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Float32, bias.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Float32, pre_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Float32,
                    post_out.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Float32,
                    comb_out.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                Int32(tokens),
                cs,
            ),
        )

    return attach_programs(run, *programs)


def supports_cluster_allreduce_post_y_norm(
    device: torch.device,
    max_tokens: int,
    hidden_size: int,
    norm_dtype: torch.dtype,
    world_size: int,
    cluster_size: int | None = None,
    *,
    available_sms: int | None = None,
    stream=None,
) -> bool:
    """Return True when fused Lamport-sentinel AllReduce + ClusterMhcPostYNorm is supported.

    Verifies SM120+ architecture, geometry, world size, and full-grid SM residency
    (respecting CUDA Green Context SM partitions on ``stream`` or the current stream,
    or an explicit ``available_sms`` bound) so peer-waiting Lamport CTAs can never
    deadlock from partial grid scheduling.
    """
    max_tokens_i = int(max_tokens)
    if not (
        supports_split_lagged(device, max_tokens_i, hidden_size, norm_dtype)
        and max_tokens_i <= CLUSTER_AR_MHC_MAX_TOKENS
        and int(world_size) in CLUSTER_AR_MHC_WORLD_SIZES
    ):
        return False
    eff_cluster_size = (
        cluster_allreduce_cluster_size(max_tokens_i)
        if cluster_size is None
        else int(cluster_size)
    )
    if not _is_legal_cluster_allreduce_size(int(hidden_size) // 8, eff_cluster_size):
        return False
    sm_count = _available_sm_count(device, stream=stream, available_sms=available_sms)
    if sm_count is None:
        return False
    # Grid is (eff_cluster_size, _cluster_ar_row_blocks(max_tokens), 1);
    # peer-spinning Lamport CTAs require every CTA in the grid to co-reside simultaneously.
    row_blocks = _cluster_ar_row_blocks(max_tokens_i)
    return sm_count >= max(36, row_blocks * eff_cluster_size)


def oneshot_channel_sentinel_params(
    channel,
    *,
    capturing: bool | None = None,
) -> tuple[int, int, int, int, bool, int]:
    """Extract Lamport-sentinel launch parameters from a live ``PCIeOneshotAllReduce`` channel.

    Returns ``(peer_table_address, signal_table_address, shard_packs,
    payload_ready_region_packs, device_slot_selection, slot_bias)``.
    """
    from b12x.comm.pcie.pcie_oneshot import (
        _enable_device_slot_selection,
        _is_current_stream_capturing,
    )

    state = channel._ext._state(channel._ptr)
    if state.eager_tables is None or state.eager_buffer_bytes is None:
        raise ValueError(
            "fused sentinel ClusterMhcAllReducePostYNorm requires staged PCIe eager buffers"
        )
    if state.plain_payload_ready_region_packs <= 0:
        raise ValueError(
            "PCIe oneshot channel does not have payload-ready Lamport sentinel storage"
        )
    is_capturing = (
        _is_current_stream_capturing(channel.device)
        if capturing is None
        else bool(capturing)
    )
    _enable_device_slot_selection(state, capturing=is_capturing)
    if state.device_slot_selection:
        peer_table_address = int(state.eager_tables[0])
    else:
        slot = state.eager_slot % 2
        state.eager_slot += 1
        peer_table_address = int(state.eager_tables[slot])
    return (
        peer_table_address,
        int(state.signal_table_address),
        int(state.eager_buffer_bytes) // 16,
        int(state.plain_payload_ready_region_packs),
        bool(state.device_slot_selection),
        int(state.slot_bias) & 1 if state.device_slot_selection else 0,
    )


@cute.jit
def _encode_bf16_sentinel_word(value: Uint32) -> Uint32:
    """Encode +0.0 BF16 lanes (0x0000) as -0.0 (0x8000) so 0x0000 stays the empty sentinel."""
    return (
        value
        | (Uint32((value & Uint32(0xFFFF)) == Uint32(0)) << Uint32(15))
        | (Uint32((value & Uint32(0xFFFF0000)) == Uint32(0)) << Uint32(31))
    )


class ClusterMhcAllReducePostYNorm:
    """Fused 1-hop Lamport-sentinel PCIe AllReduce + ``ClusterMhcPostYNorm``.

    Eliminates the standalone AllReduce kernel launch and intermediate ``[M, H]`` BF16
    HBM write/read by fusing:
    1. Rotated 1-hop Lamport-sentinel peer push (``st.relaxed.sys.global.v4.u32``) of
       local ``branch_output`` (optionally ``+ input_addend`` rounded to BF16 via
       ``add.rn.bf16x2``, matching ``OneshotAllReduce``).
    2. Overlapped ``[M, 4, H]`` residual preload while peer TLPs are in flight.
    3. Lamport-sentinel poll (``ld.relaxed.sys.global.v4.u32``), immediate slot reset
       to zero, canonical rank-order (``0 -> 1 -> ... -> world_size - 1``) FP32 sum,
       and exact BF16 rounding seam (``pack_f32x2_to_bf16x2``).
    4. In-register ``ClusterMhcPostYNorm`` residual stream update, lagged contraction,
       DSMEM cluster RMSNorm, and optional bit-exact MXFP8 quantization + SM120 PDL
       ``griddepcontrol.launch_dependents``.
    """

    def __init__(
        self,
        hidden: int,
        world_size: int,
        rank: int,
        norm_eps: float,
        norm_is_bf16: bool,
        cluster_size: int = 8,
        emit_mxfp8: bool = False,
        has_addend: bool = False,
        device_slot_selection: bool = True,
        slot_bias: int = 0,
        release_dependents: bool = False,
        transport: str = "oneshot",
    ):
        self.hidden = int(hidden)
        self.world_size = int(world_size)
        self.rank = int(rank)
        if self.world_size not in CLUSTER_AR_MHC_WORLD_SIZES:
            raise ValueError(
                f"world_size must be in {CLUSTER_AR_MHC_WORLD_SIZES}, got {self.world_size}"
            )
        if not 0 <= self.rank < self.world_size:
            raise ValueError(f"rank ({self.rank}) must be in [0, {self.world_size})")
        if transport not in _CLUSTER_AR_MHC_TRANSPORTS:
            raise ValueError(
                f"transport must be in {_CLUSTER_AR_MHC_TRANSPORTS}, got {transport!r}"
            )
        self.transport = str(transport)
        self.norm_eps = float(norm_eps)
        self.norm_is_bf16 = bool(norm_is_bf16)
        self.packs = self.hidden // 8
        self.cluster_size = int(cluster_size)
        if self.cluster_size < 1:
            raise ValueError(f"cluster_size must be >= 1, got {self.cluster_size}")
        if self.cluster_size not in CLUSTER_AR_MHC_CLUSTER_SIZES:
            raise ValueError(
                f"cluster_size must be in {CLUSTER_AR_MHC_CLUSTER_SIZES}, got {self.cluster_size}"
            )
        if self.packs % self.cluster_size != 0:
            raise ValueError(
                f"hidden packs ({self.packs}) must be divisible by cluster_size ({self.cluster_size})"
            )
        self.packs_per_cta = self.packs // self.cluster_size
        if self.packs_per_cta % 4 != 0:
            raise ValueError(
                f"packs_per_cta ({self.packs_per_cta}) must be a multiple of 4 for MXFP8 block alignment"
            )
        self.threads = ((self.packs_per_cta + 31) // 32) * 32
        self.num_warps = self.threads // 32
        if self.threads > 1024 or self.num_warps > 32:
            raise ValueError(
                f"ClusterMhcAllReducePostYNorm requires threads <= 1024, got {self.threads}"
            )
        self.emit_mxfp8 = bool(emit_mxfp8)
        self.has_addend = bool(has_addend)
        self.device_slot_selection = bool(device_slot_selection)
        self.slot_bias = int(slot_bias) & 1 if self.device_slot_selection else 0
        self.release_dependents = bool(release_dependents)

    @cute.jit
    def __call__(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        x_ptr: cute.Pointer,
        addend_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        prev_post_ptr: cute.Pointer,
        prev_comb_ptr: cute.Pointer,
        incoming_ptr: cute.Pointer,
        norm_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        a_values_u32_ptr: cute.Pointer,
        a_scales_ptr: cute.Pointer,
        shard_packs: Int64,
        payload_ready_region_packs: Int64,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        launch_call = self.kernel(
            peer_ptrs,
            signal_ptrs,
            x_ptr,
            addend_ptr,
            res_ptr,
            cute.make_tensor(prev_post_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(prev_comb_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(incoming_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            norm_ptr,
            cute.make_tensor(norm_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            out_ptr,
            y_ptr,
            cute.make_tensor(
                a_values_u32_ptr, cute.make_layout((Int64(1) << Int64(30),))
            ),
            cute.make_tensor(a_scales_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            shard_packs,
            payload_ready_region_packs,
            tokens,
        )
        if const_expr(self.cluster_size > 1):
            launch_call.launch(
                grid=(self.cluster_size, tokens, 1),
                block=(self.threads, 1, 1),
                cluster=(self.cluster_size, 1, 1),
                stream=stream,
            )
        else:
            row_blocks = cutlass.min(tokens, Int32(_CLUSTER_AR_MHC_MAX_ROW_BLOCKS))
            launch_call.launch(
                grid=(1, row_blocks, 1),
                block=(self.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        x_ptr: cute.Pointer,
        addend_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        prev_post: cute.Tensor,
        prev_comb: cute.Tensor,
        incoming: cute.Tensor,
        norm_ptr: cute.Pointer,
        norm_t: cute.Tensor,
        out_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        a_values_u32: cute.Tensor,
        a_scales: cute.Tensor,
        shard_packs: Int64,
        payload_ready_region_packs: Int64,
        tokens: Int32,
    ):
        c_rank, by, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        gdim_x, gdim_y, _ = cute.arch.grid_dim()
        lane, warp = tid % 32, tid // 32

        smem = utils.SmemAllocator()
        warp_sq = smem.allocate_tensor(Float32, cute.make_layout((32,)), 16)
        cta_sq = smem.allocate_tensor(Float32, cute.make_layout((1,)), 16)
        cta_sq_u32 = shared_ptr_to_u32(cta_sq.iterator)

        slot_table = peer_ptrs
        if const_expr(self.device_slot_selection):
            self_signal = Int64(signal_ptrs[self.rank])
            generation = ld_relaxed_gpu_u32(
                self_signal + Int64(_PLAIN_GRAPH_EPOCH_OFFSET)
            )
            # Every thread's epoch load must complete before the CTA barrier so
            # the final CTA cannot advance the epoch ahead of a pending load.
            generation = sync_threads_after_u32(generation)
            slot = (generation + Uint32(self.slot_bias)) % Uint32(2)
            slot_table = peer_ptrs + Int64(slot) * Int64(_MAX_RANKS)
            if tid == Int32(self.threads - 1):
                plain_graph_epoch_arrive(
                    self_signal + Int64(_PLAIN_GRAPH_EPOCH_OFFSET),
                    self_signal + Int64(_PLAIN_GRAPH_ARRIVED_OFFSET),
                    Uint32(gdim_x) * Uint32(gdim_y),
                )

        if const_expr(self.cluster_size == 1):
            row = Int32(by)
            while row < tokens:
                self._run_row(
                    c_rank,
                    row,
                    tid,
                    lane,
                    warp,
                    slot_table,
                    warp_sq,
                    cta_sq,
                    cta_sq_u32,
                    x_ptr,
                    addend_ptr,
                    res_ptr,
                    prev_post,
                    prev_comb,
                    incoming,
                    norm_ptr,
                    norm_t,
                    out_ptr,
                    y_ptr,
                    a_values_u32,
                    a_scales,
                    shard_packs,
                    payload_ready_region_packs,
                )
                cute.arch.sync_threads()
                row += Int32(gdim_y)
        else:
            self._run_row(
                c_rank,
                Int32(by),
                tid,
                lane,
                warp,
                slot_table,
                warp_sq,
                cta_sq,
                cta_sq_u32,
                x_ptr,
                addend_ptr,
                res_ptr,
                prev_post,
                prev_comb,
                incoming,
                norm_ptr,
                norm_t,
                out_ptr,
                y_ptr,
                a_values_u32,
                a_scales,
                shard_packs,
                payload_ready_region_packs,
            )

        if const_expr(self.cluster_size > 1):
            # Hold shared memory until every CTA in the cluster has read cta_sq
            # and completed its output writes before releasing dependents.
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()

        if const_expr(self.release_dependents):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _run_row(
        self,
        c_rank,
        row: Int32,
        tid,
        lane,
        warp,
        slot_table: cute.Pointer,
        warp_sq: cute.Tensor,
        cta_sq: cute.Tensor,
        cta_sq_u32: Uint32,
        x_ptr: cute.Pointer,
        addend_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        prev_post: cute.Tensor,
        prev_comb: cute.Tensor,
        incoming: cute.Tensor,
        norm_ptr: cute.Pointer,
        norm_t: cute.Tensor,
        out_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        a_values_u32: cute.Tensor,
        a_scales: cute.Tensor,
        shard_packs: Int64,
        payload_ready_region_packs: Int64,
    ):
        row_bytes = Int64(self.hidden * 2)
        res_base = Int64(res_ptr.toint()) + Int64(row) * Int64(4) * row_bytes
        out_base = Int64(out_ptr.toint()) + Int64(row) * Int64(4) * row_bytes
        x_base = Int64(x_ptr.toint()) + Int64(row) * row_bytes
        addend_base = Int64(addend_ptr.toint()) + Int64(row) * row_bytes
        y_base = Int64(y_ptr.toint()) + Int64(row) * row_bytes
        norm_base = Int64(norm_ptr.toint())
        region_bytes = payload_ready_region_packs * Int64(16)

        pack = c_rank * self.packs_per_cta + tid
        active = tid < self.packs_per_cta
        pack_idx = Int64(row) * Int64(self.packs) + Int64(pack)
        boff = Int64(pack) * Int64(16)

        xw = cute.make_rmem_tensor((4,), Uint32)
        rw_buf = cute.make_rmem_tensor((4, 4), Uint32)

        if active:
            # Step A: load local branch output (+ optional addend), sentinel-encode, and
            # push to all remote peers in rotated order to avoid RX incast.
            local_words = ld_global_v4_u32(x_base + boff)
            if const_expr(self.has_addend):
                extra_words = ld_global_v4_u32(addend_base + boff)
                self_enc0 = _encode_bf16_sentinel_word(
                    add_bf16x2(local_words[0], extra_words[0])
                )
                self_enc1 = _encode_bf16_sentinel_word(
                    add_bf16x2(local_words[1], extra_words[1])
                )
                self_enc2 = _encode_bf16_sentinel_word(
                    add_bf16x2(local_words[2], extra_words[2])
                )
                self_enc3 = _encode_bf16_sentinel_word(
                    add_bf16x2(local_words[3], extra_words[3])
                )
            else:
                self_enc0 = _encode_bf16_sentinel_word(local_words[0])
                self_enc1 = _encode_bf16_sentinel_word(local_words[1])
                self_enc2 = _encode_bf16_sentinel_word(local_words[2])
                self_enc3 = _encode_bf16_sentinel_word(local_words[3])

            self_shard_off = (Int64(self.rank) * shard_packs + pack_idx) * Int64(16)
            local_base = Int64(slot_table[self.rank]) + region_bytes
            if const_expr(self.transport == "oneshot"):
                for peer_index in cutlass.range_constexpr(1, self.world_size):
                    target = (self.rank + peer_index) % self.world_size
                    dst_addr = Int64(slot_table[target]) + region_bytes + self_shard_off
                    st_relaxed_sys_global_v4_u32(
                        dst_addr, self_enc0, self_enc1, self_enc2, self_enc3
                    )

                # Overlap [M, 4, H] residual stream preload while peer PCIe TLPs are in flight.
                rw0 = ld_global_v4_u32(res_base + Int64(0) * row_bytes + boff)
                rw1 = ld_global_v4_u32(res_base + Int64(1) * row_bytes + boff)
                rw2 = ld_global_v4_u32(res_base + Int64(2) * row_bytes + boff)
                rw3 = ld_global_v4_u32(res_base + Int64(3) * row_bytes + boff)
                for wd in cutlass.range_constexpr(4):
                    rw_buf[0, wd] = rw0[wd]
                    rw_buf[1, wd] = rw1[wd]
                    rw_buf[2, wd] = rw2[wd]
                    rw_buf[3, wd] = rw3[wd]

                # Step B: spin on local Lamport slots until every remote peer arrives,
                # clear consumed slots to zero, and sum in canonical rank order 0..W-1.
                incoming_words = cute.make_rmem_tensor((self.world_size, 4), Uint32)
                incoming_words[self.rank, 0] = self_enc0
                incoming_words[self.rank, 1] = self_enc1
                incoming_words[self.rank, 2] = self_enc2
                incoming_words[self.rank, 3] = self_enc3

                waiting = cutlass.Boolean(True)
                while waiting:
                    waiting = cutlass.Boolean(False)
                    for peer_index in cutlass.range_constexpr(1, self.world_size):
                        peer = (self.rank + peer_index) % self.world_size
                        addr = local_base + (
                            Int64(peer) * shard_packs + pack_idx
                        ) * Int64(16)
                        words = ld_relaxed_sys_global_v4_u32(addr)
                        for wd in cutlass.range_constexpr(4):
                            incoming_words[peer, wd] = words[wd]
                            waiting = (
                                waiting
                                | ((words[wd] & Uint32(0xFFFF)) == Uint32(0))
                                | ((words[wd] & Uint32(0xFFFF0000)) == Uint32(0))
                            )

                for peer_index in cutlass.range_constexpr(1, self.world_size):
                    peer = (self.rank + peer_index) % self.world_size
                    addr = local_base + (Int64(peer) * shard_packs + pack_idx) * Int64(
                        16
                    )
                    st_relaxed_sys_global_v4_u32(
                        addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    )

                for wd in cutlass.range_constexpr(4):
                    acc_lo = Float32(0.0)
                    acc_hi = Float32(0.0)
                    for peer in cutlass.range_constexpr(self.world_size):
                        lo, hi = unpack_bf16x2(incoming_words[peer, wd])
                        if const_expr(peer == 0):
                            acc_lo = lo
                            acc_hi = hi
                        else:
                            acc_lo = acc_lo + lo
                            acc_hi = acc_hi + hi
                    xw[wd] = pack_f32x2_to_bf16x2(acc_lo, acc_hi)
            else:
                # 2-hop Lamport reduce-scatter + all-gather with warp-uniform rotated owners.
                # Every 32-thread warp owns one uniform peer rank, ensuring coalesced 512B
                # PCIe TLP bursts and zero warp divergence between owner and non-owner warps.
                owner = (
                    Int32(row) + Int32(c_rank) * Int32(self.num_warps) + Int32(warp)
                ) % Int32(self.world_size)

                if owner != Int32(self.rank):
                    dst_addr = Int64(slot_table[owner]) + region_bytes + self_shard_off
                    st_relaxed_sys_global_v4_u32(
                        dst_addr, self_enc0, self_enc1, self_enc2, self_enc3
                    )

                # Overlap [M, 4, H] residual stream preload while Hop-1 PCIe TLPs are in flight.
                rw0 = ld_global_v4_u32(res_base + Int64(0) * row_bytes + boff)
                rw1 = ld_global_v4_u32(res_base + Int64(1) * row_bytes + boff)
                rw2 = ld_global_v4_u32(res_base + Int64(2) * row_bytes + boff)
                rw3 = ld_global_v4_u32(res_base + Int64(3) * row_bytes + boff)
                for wd in cutlass.range_constexpr(4):
                    rw_buf[0, wd] = rw0[wd]
                    rw_buf[1, wd] = rw1[wd]
                    rw_buf[2, wd] = rw2[wd]
                    rw_buf[3, wd] = rw3[wd]

                if owner == Int32(self.rank):
                    incoming_words = cute.make_rmem_tensor((self.world_size, 4), Uint32)
                    incoming_words[self.rank, 0] = self_enc0
                    incoming_words[self.rank, 1] = self_enc1
                    incoming_words[self.rank, 2] = self_enc2
                    incoming_words[self.rank, 3] = self_enc3

                    waiting = cutlass.Boolean(True)
                    while waiting:
                        waiting = cutlass.Boolean(False)
                        for peer_index in cutlass.range_constexpr(1, self.world_size):
                            peer = (self.rank + peer_index) % self.world_size
                            addr = local_base + (
                                Int64(peer) * shard_packs + pack_idx
                            ) * Int64(16)
                            words = ld_relaxed_sys_global_v4_u32(addr)
                            for wd in cutlass.range_constexpr(4):
                                incoming_words[peer, wd] = words[wd]
                                waiting = (
                                    waiting
                                    | ((words[wd] & Uint32(0xFFFF)) == Uint32(0))
                                    | ((words[wd] & Uint32(0xFFFF0000)) == Uint32(0))
                                )

                    for peer_index in cutlass.range_constexpr(1, self.world_size):
                        peer = (self.rank + peer_index) % self.world_size
                        addr = local_base + (
                            Int64(peer) * shard_packs + pack_idx
                        ) * Int64(16)
                        st_relaxed_sys_global_v4_u32(
                            addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        )

                    for wd in cutlass.range_constexpr(4):
                        acc_lo = Float32(0.0)
                        acc_hi = Float32(0.0)
                        for peer in cutlass.range_constexpr(self.world_size):
                            lo, hi = unpack_bf16x2(incoming_words[peer, wd])
                            if const_expr(peer == 0):
                                acc_lo = lo
                                acc_hi = hi
                            else:
                                acc_lo = acc_lo + lo
                                acc_hi = acc_hi + hi
                        xw[wd] = _encode_bf16_sentinel_word(
                            pack_f32x2_to_bf16x2(acc_lo, acc_hi)
                        )

                    # Hop 2 (All-Gather): broadcast reduced sentinel words to every peer.
                    for peer_index in cutlass.range_constexpr(1, self.world_size):
                        target = (self.rank + peer_index) % self.world_size
                        dst_addr = (
                            Int64(slot_table[target]) + region_bytes + self_shard_off
                        )
                        st_relaxed_sys_global_v4_u32(
                            dst_addr, xw[0], xw[1], xw[2], xw[3]
                        )
                else:
                    # Hop 2 (All-Gather): wait on owner's reduced pack and clear slot.
                    addr = local_base + (Int64(owner) * shard_packs + pack_idx) * Int64(
                        16
                    )
                    waiting = cutlass.Boolean(True)
                    while waiting:
                        words = ld_relaxed_sys_global_v4_u32(addr)
                        waiting = cutlass.Boolean(False)
                        for wd in cutlass.range_constexpr(4):
                            xw[wd] = words[wd]
                            waiting = (
                                waiting
                                | ((words[wd] & Uint32(0xFFFF)) == Uint32(0))
                                | ((words[wd] & Uint32(0xFFFF0000)) == Uint32(0))
                            )
                    st_relaxed_sys_global_v4_u32(
                        addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    )

        # Step C: in-register ClusterMhcPostYNorm (load coefficients after PCIe spin to
        # keep register pressure low and preserve Sinkhorn overlap).
        row4 = Int64(row) * Int64(4)
        in0 = Float32(incoming[row4 + Int64(0)])
        in1 = Float32(incoming[row4 + Int64(1)])
        in2 = Float32(incoming[row4 + Int64(2)])
        in3 = Float32(incoming[row4 + Int64(3)])
        cv = (
            Float32(prev_comb[Int64(row) * Int64(16) + Int64(lane)])
            if lane < 16
            else Float32(0)
        )
        pv = Float32(prev_post[row4 + Int64(lane)]) if lane < 4 else Float32(0)
        c00 = Float32(cute.arch.shuffle_sync(cv, Int32(0)))
        c01 = Float32(cute.arch.shuffle_sync(cv, Int32(4)))
        c02 = Float32(cute.arch.shuffle_sync(cv, Int32(8)))
        c03 = Float32(cute.arch.shuffle_sync(cv, Int32(12)))
        c10 = Float32(cute.arch.shuffle_sync(cv, Int32(1)))
        c11 = Float32(cute.arch.shuffle_sync(cv, Int32(5)))
        c12 = Float32(cute.arch.shuffle_sync(cv, Int32(9)))
        c13 = Float32(cute.arch.shuffle_sync(cv, Int32(13)))
        c20 = Float32(cute.arch.shuffle_sync(cv, Int32(2)))
        c21 = Float32(cute.arch.shuffle_sync(cv, Int32(6)))
        c22 = Float32(cute.arch.shuffle_sync(cv, Int32(10)))
        c23 = Float32(cute.arch.shuffle_sync(cv, Int32(14)))
        c30 = Float32(cute.arch.shuffle_sync(cv, Int32(3)))
        c31 = Float32(cute.arch.shuffle_sync(cv, Int32(7)))
        c32 = Float32(cute.arch.shuffle_sync(cv, Int32(11)))
        c33 = Float32(cute.arch.shuffle_sync(cv, Int32(15)))
        p0 = Float32(cute.arch.shuffle_sync(pv, Int32(0)))
        p1 = Float32(cute.arch.shuffle_sync(pv, Int32(1)))
        p2 = Float32(cute.arch.shuffle_sync(pv, Int32(2)))
        p3 = Float32(cute.arch.shuffle_sync(pv, Int32(3)))

        y_reg = cute.make_rmem_tensor((4,), Uint32)
        sq_y = Float32(0.0)
        if active:
            o0 = cute.make_rmem_tensor((4,), Uint32)
            o1 = cute.make_rmem_tensor((4,), Uint32)
            o2 = cute.make_rmem_tensor((4,), Uint32)
            o3 = cute.make_rmem_tensor((4,), Uint32)
            for wd in cutlass.range_constexpr(4):
                r0_lo = u32_as_f32(rw_buf[0, wd] << Uint32(16))
                r0_hi = u32_as_f32(rw_buf[0, wd] & Uint32(0xFFFF0000))
                r1_lo = u32_as_f32(rw_buf[1, wd] << Uint32(16))
                r1_hi = u32_as_f32(rw_buf[1, wd] & Uint32(0xFFFF0000))
                r2_lo = u32_as_f32(rw_buf[2, wd] << Uint32(16))
                r2_hi = u32_as_f32(rw_buf[2, wd] & Uint32(0xFFFF0000))
                r3_lo = u32_as_f32(rw_buf[3, wd] << Uint32(16))
                r3_hi = u32_as_f32(rw_buf[3, wd] & Uint32(0xFFFF0000))
                xv_lo = u32_as_f32(xw[wd] << Uint32(16))
                xv_hi = u32_as_f32(xw[wd] & Uint32(0xFFFF0000))
                b0_lo = (
                    p0 * xv_lo + c00 * r0_lo + c01 * r1_lo + c02 * r2_lo + c03 * r3_lo
                ).to(BFloat16)
                b0_hi = (
                    p0 * xv_hi + c00 * r0_hi + c01 * r1_hi + c02 * r2_hi + c03 * r3_hi
                ).to(BFloat16)
                b1_lo = (
                    p1 * xv_lo + c10 * r0_lo + c11 * r1_lo + c12 * r2_lo + c13 * r3_lo
                ).to(BFloat16)
                b1_hi = (
                    p1 * xv_hi + c10 * r0_hi + c11 * r1_hi + c12 * r2_hi + c13 * r3_hi
                ).to(BFloat16)
                b2_lo = (
                    p2 * xv_lo + c20 * r0_lo + c21 * r1_lo + c22 * r2_lo + c23 * r3_lo
                ).to(BFloat16)
                b2_hi = (
                    p2 * xv_hi + c20 * r0_hi + c21 * r1_hi + c22 * r2_hi + c23 * r3_hi
                ).to(BFloat16)
                b3_lo = (
                    p3 * xv_lo + c30 * r0_lo + c31 * r1_lo + c32 * r2_lo + c33 * r3_lo
                ).to(BFloat16)
                b3_hi = (
                    p3 * xv_hi + c30 * r0_hi + c31 * r1_hi + c32 * r2_hi + c33 * r3_hi
                ).to(BFloat16)
                r0_lo, r0_hi = Float32(b0_lo), Float32(b0_hi)
                r1_lo, r1_hi = Float32(b1_lo), Float32(b1_hi)
                r2_lo, r2_hi = Float32(b2_lo), Float32(b2_hi)
                r3_lo, r3_hi = Float32(b3_lo), Float32(b3_hi)
                o0[wd] = _pack_bf16_pair(r0_lo, r0_hi)
                o1[wd] = _pack_bf16_pair(r1_lo, r1_hi)
                o2[wd] = _pack_bf16_pair(r2_lo, r2_hi)
                o3[wd] = _pack_bf16_pair(r3_lo, r3_hi)
                yb_lo = _contract_four(
                    in0, in1, in2, in3, r0_lo, r1_lo, r2_lo, r3_lo
                ).to(BFloat16)
                yb_hi = _contract_four(
                    in0, in1, in2, in3, r0_hi, r1_hi, r2_hi, r3_hi
                ).to(BFloat16)
                yl, yh = Float32(yb_lo), Float32(yb_hi)
                sq_y += yl * yl + yh * yh
                y_reg[wd] = _pack_bf16_pair(yl, yh)
            st_global_v4_u32(
                out_base + Int64(0) * row_bytes + boff, o0[0], o0[1], o0[2], o0[3]
            )
            st_global_v4_u32(
                out_base + Int64(1) * row_bytes + boff, o1[0], o1[1], o1[2], o1[3]
            )
            st_global_v4_u32(
                out_base + Int64(2) * row_bytes + boff, o2[0], o2[1], o2[2], o2[3]
            )
            st_global_v4_u32(
                out_base + Int64(3) * row_bytes + boff, o3[0], o3[1], o3[2], o3[3]
            )

        # CTA-local reduction (all 32 lanes participate) -> cta_sq[0]
        wsum = _warp_allreduce_sum(sq_y)
        if lane == 0:
            warp_sq[warp] = wsum
        cute.arch.sync_threads()
        if warp == 0:
            ct = warp_sq[lane] if lane < self.num_warps else Float32(0.0)
            ct = _warp_allreduce_sum(ct)
            if lane == 0:
                cta_sq[0] = ct
        if const_expr(self.cluster_size > 1):
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            tot = Float32(0.0)
            for cr in cutlass.range_constexpr(self.cluster_size):
                tot += _ld_dsm_f32(cta_sq_u32, Int32(cr))
        else:
            cute.arch.sync_threads()
            tot = cta_sq[0]
        inv = cute.math.rsqrt(
            tot / Float32(self.hidden) + Float32(self.norm_eps), fastmath=True
        )

        vals_f = cute.make_rmem_tensor((8,), Float32)
        max_abs = Float32(0.0)
        if active:
            outw = cute.make_rmem_tensor((4,), Uint32)
            norm_aligned = (norm_base & Int64(15)) == Int64(0)
            if norm_aligned:
                if const_expr(self.norm_is_bf16):
                    ww = ld_global_v4_u32(norm_base + boff)
                    for wd in cutlass.range_constexpr(4):
                        yw = y_reg[wd]
                        v0 = u32_as_f32(yw << Uint32(16))
                        v1 = u32_as_f32(yw & Uint32(0xFFFF0000))
                        w0 = u32_as_f32(ww[wd] << Uint32(16))
                        w1 = u32_as_f32(ww[wd] & Uint32(0xFFFF0000))
                        p_u32 = _pack_bf16_pair(v0 * inv * w0, v1 * inv * w1)
                        outw[wd] = p_u32
                        if const_expr(self.emit_mxfp8):
                            vals_f[wd * 2] = u32_as_f32(p_u32 << Uint32(16))
                            vals_f[wd * 2 + 1] = u32_as_f32(p_u32 & Uint32(0xFFFF0000))
                else:
                    wlo = ld_global_v4_u32(norm_base + Int64(pack) * Int64(32))
                    whi = ld_global_v4_u32(
                        norm_base + Int64(pack) * Int64(32) + Int64(16)
                    )
                    ws = (
                        u32_as_f32(wlo[0]),
                        u32_as_f32(wlo[1]),
                        u32_as_f32(wlo[2]),
                        u32_as_f32(wlo[3]),
                        u32_as_f32(whi[0]),
                        u32_as_f32(whi[1]),
                        u32_as_f32(whi[2]),
                        u32_as_f32(whi[3]),
                    )
                    for wd in cutlass.range_constexpr(4):
                        yw = y_reg[wd]
                        v0 = u32_as_f32(yw << Uint32(16))
                        v1 = u32_as_f32(yw & Uint32(0xFFFF0000))
                        p_u32 = _pack_bf16_pair(
                            v0 * inv * ws[wd * 2], v1 * inv * ws[wd * 2 + 1]
                        )
                        outw[wd] = p_u32
                        if const_expr(self.emit_mxfp8):
                            vals_f[wd * 2] = u32_as_f32(p_u32 << Uint32(16))
                            vals_f[wd * 2 + 1] = u32_as_f32(p_u32 & Uint32(0xFFFF0000))
            else:
                col_base = Int64(pack) * Int64(8)
                for wd in cutlass.range_constexpr(4):
                    yw = y_reg[wd]
                    v0 = u32_as_f32(yw << Uint32(16))
                    v1 = u32_as_f32(yw & Uint32(0xFFFF0000))
                    w0 = Float32(norm_t[col_base + Int64(wd * 2)])
                    w1 = Float32(norm_t[col_base + Int64(wd * 2 + 1)])
                    p_u32 = _pack_bf16_pair(v0 * inv * w0, v1 * inv * w1)
                    outw[wd] = p_u32
                    if const_expr(self.emit_mxfp8):
                        vals_f[wd * 2] = u32_as_f32(p_u32 << Uint32(16))
                        vals_f[wd * 2 + 1] = u32_as_f32(p_u32 & Uint32(0xFFFF0000))
            st_global_v4_u32(y_base + boff, outw[0], outw[1], outw[2], outw[3])
            if const_expr(self.emit_mxfp8):
                max_abs = fabs_f32(vals_f[0])
                for e in cutlass.range_constexpr(1, 8):
                    max_abs = fmax_f32(max_abs, fabs_f32(vals_f[e]))

        if const_expr(self.emit_mxfp8):
            max_abs = fmax_f32(max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=1))
            max_abs = fmax_f32(max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=2))
            if active:
                _, scale_byte = pow2_ceil_ue8m0(
                    max_abs * Float32(1.0 / FLOAT8_E4M3_MAX)
                )
                if max_abs == Float32(0.0):
                    scale_byte = Uint32(127)
                inv_sc = ue8m0_to_output_scale(scale_byte)
                word_base = Int64(row) * Int64(self.hidden // 4) + Int64(pack * 2)
                w_lo = cvt_f32x4_to_e4m3x4(
                    vals_f[0] * inv_sc,
                    vals_f[1] * inv_sc,
                    vals_f[2] * inv_sc,
                    vals_f[3] * inv_sc,
                )
                w_hi = cvt_f32x4_to_e4m3x4(
                    vals_f[4] * inv_sc,
                    vals_f[5] * inv_sc,
                    vals_f[6] * inv_sc,
                    vals_f[7] * inv_sc,
                )
                _st_global_v2_u32(get_ptr_as_int64(a_values_u32, word_base), w_lo, w_hi)
                if (lane & Int32(3)) == Int32(0):
                    a_scales[
                        Int64(row) * Int64(self.hidden // 32) + Int64(pack >> Int32(2))
                    ] = scale_byte.to(Uint8)

        if const_expr(self.cluster_size > 1):
            # Hold shared memory until every CTA in the cluster has read cta_sq
            # and completed its output writes before releasing dependents.
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()

        if const_expr(self.release_dependents):
            if const_expr(self.cluster_size == 1):
                cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@program_cache
def compile_cluster_allreduce_post_y_norm(
    ordinal: int,
    hidden: int,
    world_size: int,
    rank: int,
    norm_eps: float,
    norm_dtype: torch.dtype,
    *,
    cluster_size: int | None = None,
    emit_mxfp8: bool = False,
    has_addend: bool = False,
    device_slot_selection: bool = True,
    slot_bias: int = 0,
    release_dependents: bool = False,
    transport: str = "auto",
):
    hidden = int(hidden)
    world_size = int(world_size)
    rank = int(rank)
    norm_eps = float(norm_eps)
    norm_is_bf16 = norm_dtype == torch.bfloat16
    emit_mxfp8 = bool(emit_mxfp8)
    has_addend = bool(has_addend)
    device_slot_selection = bool(device_slot_selection)
    slot_bias = int(slot_bias) & 1 if device_slot_selection else 0
    release_dependents = bool(release_dependents)
    if transport not in ("auto", *_CLUSTER_AR_MHC_TRANSPORTS):
        raise ValueError(
            f"transport must be 'auto' or in {_CLUSTER_AR_MHC_TRANSPORTS}, got {transport!r}"
        )
    norm_cute_dt = BFloat16 if norm_is_bf16 else Float32
    packs = hidden // 8
    if cluster_size is not None:
        requested_cs_init = int(cluster_size)
        if requested_cs_init < 1:
            raise ValueError(f"cluster_size must be >= 1, got {requested_cs_init}")
        if not _is_legal_cluster_allreduce_size(packs, requested_cs_init):
            raise ValueError(
                f"cluster_size={requested_cs_init} is not legal for hidden={hidden} "
                f"(packs={packs}); expected one of {CLUSTER_AR_MHC_CLUSTER_SIZES}"
            )
    specs: list[tuple[int, str]] = []
    # Compile exactly the reachable (cluster_size, transport) pairs across
    # all token regimes: M=1 (oneshot), M=2..4 (rsag/oneshot), and M=5..256 (cs=1,
    # looping up to two rows per CTA across 128 row blocks when M > 128).
    # Runtime dispatch clamps requested_cs <= cluster_allreduce_cluster_size(tokens) <= 4,
    # so any cluster_size > _MAX_CLUSTER_ALLREDUCE_SIZE (e.g. legacy cluster_size=8)
    # never compiles unreachable cs=8 cubins.
    for sample_tokens in (1, 2, 5):
        req_cs = (
            int(cluster_size)
            if cluster_size is not None
            else cluster_allreduce_cluster_size(sample_tokens)
        )
        cs = _safe_cluster_allreduce_size(sample_tokens, req_cs, None, hidden=hidden)
        resolved_t = (
            cluster_allreduce_transport(sample_tokens, world_size)
            if transport == "auto"
            else transport
        )
        specs.append((cs, resolved_t))
    specs = list(dict.fromkeys(specs))

    fake = (
        make_ptr(cutlass.Uint64, 16, cute.AddressSpace.gmem, assumed_align=8),
        make_ptr(cutlass.Uint64, 16, cute.AddressSpace.gmem, assumed_align=8),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(norm_cute_dt, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
    )
    compiled_by_spec: dict[tuple[int, str], object] = {}
    with torch.cuda.device(ordinal):
        for cs, resolved_t in specs:
            kernel = ClusterMhcAllReducePostYNorm(
                hidden,
                world_size,
                rank,
                norm_eps,
                norm_is_bf16,
                cluster_size=cs,
                emit_mxfp8=emit_mxfp8,
                has_addend=has_addend,
                device_slot_selection=device_slot_selection,
                slot_bias=slot_bias,
                release_dependents=release_dependents,
                transport=resolved_t,
            )
            key = (
                hidden,
                world_size,
                rank,
                norm_eps,
                "bf16" if norm_is_bf16 else "fp32",
                cs,
                emit_mxfp8,
                has_addend,
                device_slot_selection,
                slot_bias,
                release_dependents,
                resolved_t,
            )
            compiled_by_spec[(cs, resolved_t)] = b12x_compile(
                kernel,
                *fake,
                Int64(1),
                Int64(0),
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "norm.mhc.cluster_allreduce_post_y_norm", 6, key
                ),
            )

    def run(
        peer_table_address: int,
        signal_table_address: int,
        x,
        residual,
        prev_post,
        prev_comb,
        incoming,
        norm_weight,
        out,
        y,
        *,
        shard_packs: int,
        payload_ready_region_packs: int = 0,
        input_addend=None,
        a_values=None,
        a_scales=None,
        stream=None,
        available_sms: int | None = None,
    ):
        tokens = int(residual.shape[0])
        if tokens == 0:
            return
        if tokens > CLUSTER_AR_MHC_MAX_TOKENS:
            raise ValueError(
                f"ClusterMhcAllReducePostYNorm supports at most {CLUSTER_AR_MHC_MAX_TOKENS} "
                f"tokens, got {tokens}"
            )
        if has_addend:
            if input_addend is None:
                raise ValueError(
                    "ClusterMhcAllReducePostYNorm compiled with has_addend=True requires input_addend"
                )
        elif input_addend is not None:
            raise ValueError(
                "ClusterMhcAllReducePostYNorm compiled with has_addend=False does not accept input_addend"
            )
        if int(shard_packs) < tokens * (hidden // 8):
            raise ValueError(
                f"shard_packs ({shard_packs}) must cover payload packs ({tokens * (hidden // 8)})"
            )
        stream_int = cuda_stream_to_int(stream)
        launch_stream = cuda_stream_from_int_or_current(stream_int)
        requested_cs = (
            int(cluster_size)
            if cluster_size is not None
            else cluster_allreduce_cluster_size(tokens)
        )
        residual_device = getattr(residual, "device", None)
        sm_device = (
            residual_device
            if isinstance(residual_device, torch.device)
            and residual_device.type == "cuda"
            else ordinal
        )
        eff_sm_count = _available_sm_count(
            sm_device,
            stream=launch_stream if launch_stream is not None else stream_int,
            available_sms=available_sms,
        )
        cs = _safe_cluster_allreduce_size(
            tokens, requested_cs, eff_sm_count, hidden=hidden
        )
        row_blocks = _cluster_ar_row_blocks(tokens)
        record_min_compute_sms(row_blocks * int(cs))
        resolved_t = (
            cluster_allreduce_transport(tokens, world_size)
            if transport == "auto"
            else transport
        )
        raw = compiled_by_spec[(cs, resolved_t)]
        add_t = input_addend if has_addend else x
        av_t = a_values if (emit_mxfp8 and a_values is not None) else y
        as_t = a_scales if (emit_mxfp8 and a_scales is not None) else y
        sig_addr = (
            int(signal_table_address)
            if device_slot_selection
            else int(peer_table_address)
        )
        run_compiled(
            raw,
            (
                make_ptr(
                    cutlass.Uint64,
                    int(peer_table_address),
                    cute.AddressSpace.gmem,
                    assumed_align=8,
                ),
                make_ptr(
                    cutlass.Uint64,
                    sig_addr,
                    cute.AddressSpace.gmem,
                    assumed_align=8,
                ),
                make_ptr(
                    BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    BFloat16, add_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    BFloat16,
                    residual.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Float32,
                    prev_post.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Float32,
                    prev_comb.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Float32,
                    incoming.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    norm_cute_dt,
                    norm_weight.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    BFloat16, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    BFloat16, y.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    Uint32, av_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    Uint8, as_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                Int64(int(shard_packs)),
                Int64(int(payload_ready_region_packs)),
                Int32(tokens),
                launch_stream,
            ),
        )

    return attach_programs(run, *compiled_by_spec.values())


__all__ = [
    "CLUSTER_AR_MHC_MAX_TOKENS",
    "CLUSTER_AR_MHC_ONESHOT_MAX_TOKENS",
    "CLUSTER_AR_MHC_WORLD_SIZES",
    "ClusterMhcAllReducePostYNorm",
    "ReadOnlyFnPartialM8",
    "SPLIT_LAGGED_HIDDEN_SIZES",
    "SPLIT_LAGGED_MAX_TOKENS",
    "cluster_allreduce_cluster_size",
    "cluster_allreduce_transport",
    "compile_cluster_allreduce_post_y_norm",
    "compile_cluster_post_y_norm",
    "compile_readonly_fn_sinkhorn",
    "mhc_post_ynorm_cluster2_max_m",
    "mhc_post_ynorm_cluster4_max_m",
    "mhc_ro_m8_k_steps",
    "readonly_fn_m8_grid_ctas",
    "readonly_fn_wide_grid_ctas",
    "oneshot_channel_sentinel_params",
    "split_lagged_cluster_size",
    "split_lagged_partials_shape",
    "supports_cluster_allreduce_post_y_norm",
    "supports_split_lagged",
]
