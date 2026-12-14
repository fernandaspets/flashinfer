"""CE-driven PCIe ring allreduce for prefill-size tensors.

NCCL's SM-copy transport sustains ~34 GB/s bus bandwidth on this fabric
while CE peer copies run at ~56 GB/s on every ring hop concurrently
(including the two root-complex crossings, which each own a partition
uplink per direction). This runtime drives a classic reduce-scatter +
all-gather ring where the data plane is CE copies and the SM only
synchronizes (monotonic flag kernels) and reduces, so captured graphs
replay without host patching.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from contextlib import contextmanager, suppress
from typing import Optional
from weakref import finalize

import cuda.bindings.driver as cuda
import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from b12x.preparation.types import Plan, require_prepared

from ._dma_kernels import DmaKernels, supports_stream_mem_ops
from ._cuda_ipc import CudaRTLibrary
from .pcie_oneshot import PCIeOneshotAllReduce, _normalize_device

logger = logging.getLogger(__name__)

SUPPORTED_DTYPES = {
    torch.bfloat16: 0,
    torch.float16: 1,
    torch.float32: 2,
}
ALL_TO_ALL_DTYPES = frozenset((*SUPPORTED_DTYPES, torch.float8_e4m3fn, torch.uint8))
ALL_TO_ALL_WORLD_SIZES = (2, 3, 4, 6, 8, 10)
SUPPORTED_WORLD_SIZES = (2, 3, 4, 6, 8, 10, 16)
FLAG_STRIDE = 128
FLAG_SLOTS = 272
_CROSS_FLAG_BASE = 64
_DONE_INTRA_SLOT = FLAG_SLOTS - 4
_DONE_CROSS_SLOT = FLAG_SLOTS - 3
MAX_PIECES = 8
SCRATCH_ALIGN = 256
FP8_QUANT_BLOCK = 128
# Flag slots [0 .. 2 * (max_world - 1) * MAX_PIECES - 1] (= 0..143 for TP10)
# belong to ring/FP8 data steps. Slots 144..255 hold all_to_all data and
# shared all-peer entry/exit barriers (used by both all_to_all and
# _all_reduce_fp8); slots 256..267 hold disjoint TP4/TP3 memop completion slots;
# slots 268..271 hold intra/cross done, ring done, and priming.
_A2A_DATA_FLAG_BASE = 144
# Disjoint TP3 1-hop sub-round phase-lock slots (2 * MAX_PIECES = 16 slots, 208..223).
# On world_size=3, A2A/1-hop data slots occupy 144..159 (SM-flag) or 0..15 (memop),
# leaving 208..223 unused across every TP3 collective.
_TP3_PHASE_FLAG_BASE = 208
_A2A_READY_FLAG_BASE = 224
_A2A_DONE_FLAG_BASE = 240
_MEMOP_DONE_TP4_FLAG_BASE = 256
PCIE_DMA_AG_SUPPORTS_1HOP = True
PCIE_DMA_AG_SUPPORTS_ASYMMETRIC_SHARDS = True
PCIE_DMA_AG_SUPPORTS_SCRATCH_VIEWS = True
PCIE_DMA_AG_SUPPORTS_TO_DST = True
PCIE_DMA_RS_SUPPORTS_1HOP = True
PCIE_DMA_RS_SUPPORTS_PIECE_SLICE = True
PCIE_DMA_SUPPORTS_PHASE_LOCK = True
PCIE_DMA_SUPPORTS_RS_AG_SLOTS = True
PCIE_DMA_A2A_SUPPORTS_MEMOP = True
PCIE_DMA_A2A_SUPPORTS_SM_LOCAL_COPY = True
PCIE_DMA_A2A_SUPPORTS_DMA_COPY = True
PCIE_DMA_SUPPORTS_HALF_SLOT_AR = True
PCIE_DMA_RS_SUPPORTS_P2P_DONE_EVENT = True
PCIE_DMA_SUPPORTS_SYM_AG_FAST = True
_AG_SINGLE_PIECE_MAX_BYTES = 3 << 20


class _ScratchSlabView:
    """Zero-copy __cuda_array_interface__ view over a local DMA scratch slot."""

    def __init__(self, ptr: int, nbytes: int, owner: object) -> None:
        self._owner = owner
        self.__cuda_array_interface__ = {
            "shape": (int(nbytes),),
            "typestr": "|u1",
            "data": (int(ptr), False),
            "version": 3,
        }


def _create_high_priority_stream(device: torch.device) -> torch.cuda.ExternalStream:
    """Create a dedicated non-pooled high-priority CUDA stream.

    A pooled torch.cuda.Stream can alias a caller's later graph capture stream,
    silently serializing DMA copies and flag kernels onto the capture stream.
    Highest stream priority lets lightweight FlagLaunch/AddLaunch kernels
    preempt concurrent multi-wave compute GEMMs instead of stalling the ring.
    """
    with torch.cuda.device(device):
        # Ensure the primary CUDA context is active on this device before driver calls.
        torch.cuda.current_stream(device)
        pstatus, _least, greatest = cuda.cuCtxGetStreamPriorityRange()
        if pstatus == cuda.CUresult.CUDA_SUCCESS and greatest < 0:
            status, handle = cuda.cuStreamCreateWithPriority(
                cuda.CUstream_flags.CU_STREAM_NON_BLOCKING, greatest
            )
        else:
            status, handle = cuda.cuStreamCreate(
                cuda.CUstream_flags.CU_STREAM_NON_BLOCKING
            )
        if status != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"creating high-priority DMA stream failed: {status}")
        try:
            stream = torch.cuda.ExternalStream(int(handle), device=device)
        except BaseException:
            cuda.cuStreamDestroy(handle)
            raise

    def release() -> None:
        try:
            with torch.cuda.device(device):
                status = cuda.cuStreamDestroy(handle)
                code = status[0] if isinstance(status, tuple) else status
                if code not in (
                    cuda.CUresult.CUDA_SUCCESS,
                    cuda.CUresult.CUDA_ERROR_DEINITIALIZED,
                    cuda.CUresult.CUDA_ERROR_CONTEXT_IS_DESTROYED,
                    cuda.CUresult.CUDA_ERROR_INVALID_CONTEXT,
                ):
                    logger.debug(
                        "ignoring cuStreamDestroy error during stream release: %s", code
                    )
        except Exception as exc:
            logger.debug("ignoring CUDA stream release error during GC: %s", exc)

    stream._b12x_release = finalize(stream, release)
    stream._b12x_release.atexit = False
    return stream


def _eager_replay_capacities(
    max_bytes: int,
    min_bytes: int,
    itemsize: int,
    world_size: int,
    *,
    max_elements: int | None = None,
) -> tuple[int, ...]:
    """Fixed element capacities with eight-value shards on every supported ring."""
    multiple = world_size * 8
    elements = max_bytes // itemsize
    if max_elements is not None:
        if max_elements <= 0 or max_elements > elements:
            raise ValueError("DMA dtype capacity must fit the positive ring byte bound")
        elements = max_elements
    elements -= elements % multiple
    if elements <= 0:
        raise ValueError("DMA replay capacity is too small")
    size_bytes = 1 << (max(1 << 20, min_bytes) - 1).bit_length()
    capacities = []
    while size_bytes < elements * itemsize:
        capacity = size_bytes // itemsize
        capacity -= capacity % multiple
        if capacity > 0:
            capacities.append(capacity)
        size_bytes *= 2
    return (*capacities, elements)


def _fp8_mode() -> str:
    """Opt-in compressed wire transport mode.

    "ag" (also "1"): keep the saturated bf16 reduce-scatter ring and
    quantize only the allgather phase. Final values quantize exactly once
    at their owner and are forwarded verbatim around the ring, so the
    error cost is a single rounding while AG wire bytes halve.

    "ring": quantize every reduce-scatter hop and the allgather payload,
    keeping the saturated neighbor-only topology while halving both phases.

    "a2a": quantize-once all-to-all (two roundings, half the wire in both
    phases).

    "i8" / "i8_ring" / "i8_a2a": the matching topology with a symmetric
    signed-INT8 payload. Both codecs use the same layout: one payload byte
    per value plus one fp32 scale per 128 values.

    "mx" / "mx_ring" / "mx_a2a": standard MXFP8, with E4M3 payload values
    and one E8M0 scale per 32 values. Four scale bytes per 128 values retain
    the same wire footprint as the other compressed codecs.

    Every compressed mode materializes the locally owned reduced shard through
    the same wire payload as its peers. An all-reduce result must be
    rank-identical; retaining a pre-wire BF16 owner shard while peers dequantize
    that shard gives every TP rank a different replicated activation.
    """

    return _normalize_fp8_mode(os.getenv("B12X_PCIE_DMA_FP8", "0"))


def _normalize_fp8_mode(value: str | None) -> str:
    raw = (value or "").strip().lower()
    if raw in ("", "0", "false", "off", "no"):
        return ""
    if raw in ("a2a", "ring"):
        return raw
    if raw in (
        "i8",
        "int8",
        "i8_ag",
        "i8-ag",
        "ag_i8",
        "int8_ag",
        "int8-ag",
    ):
        return "i8"
    if raw in ("i8_ring", "i8-ring", "int8_ring", "int8-ring", "ring_i8"):
        return "i8_ring"
    if raw in ("i8_a2a", "i8-a2a", "int8_a2a", "int8-a2a", "a2a_i8"):
        return "i8_a2a"
    if raw in (
        "mx",
        "mxfp8",
        "mx_ag",
        "mx-ag",
        "mxfp8_ag",
        "mxfp8-ag",
        "ag_mx",
    ):
        return "mx"
    if raw in (
        "mx_ring",
        "mx-ring",
        "mxfp8_ring",
        "mxfp8-ring",
        "ring_mx",
    ):
        return "mx_ring"
    if raw in (
        "mx_a2a",
        "mx-a2a",
        "mxfp8_a2a",
        "mxfp8-a2a",
        "a2a_mx",
    ):
        return "mx_a2a"
    if raw in ("ag", "1"):
        return "ag"
    raise ValueError(f"unrecognized PCIe DMA wire mode: {value!r}")


def _load_kernels(ipc: CudaRTLibrary) -> DmaKernels:
    """Construct an unprepared transport façade for this IPC channel."""

    return DmaKernels(ipc)


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _normalize_piece_slice(
    piece_slice: Optional[tuple[int, int]],
    *,
    shard_bytes: int,
    pieces: int,
) -> tuple[int, int, int]:
    """Resolve ``(p_start, p_end, effective_pieces)`` for ``reduce_scatter``.

    When ``piece_slice`` is ``None``, returns ``(0, pieces, pieces)``.
    When ``piece_slice=(slice_index, num_slices)`` is supplied:
    - validates ``1 <= num_slices <= MAX_PIECES``, ``0 <= slice_index < num_slices``,
      and ``shard_bytes % (num_slices * 16) == 0``;
    - adjusts ``pieces`` to a valid multiple of ``num_slices`` in
      ``[num_slices, MAX_PIECES]`` so every piece stays 16-byte aligned;
    - returns ``(p_start, p_end, effective_pieces)`` covering the exact disjoint
      piece slice assigned to ``slice_index``.
    """
    if piece_slice is None:
        return 0, int(pieces), int(pieces)
    if not isinstance(piece_slice, (tuple, list)) or len(piece_slice) != 2:
        raise ValueError(
            f"piece_slice must be a (slice_index, num_slices) pair, got {piece_slice!r}"
        )
    s_idx, n_slices = piece_slice
    if (
        isinstance(s_idx, bool)
        or isinstance(n_slices, bool)
        or not isinstance(s_idx, int)
        or not isinstance(n_slices, int)
    ):
        raise TypeError(f"piece_slice elements must be integers, got {piece_slice!r}")
    if n_slices < 1 or n_slices > MAX_PIECES:
        raise ValueError(
            f"piece_slice num_slices={n_slices} must be in [1, {MAX_PIECES}]"
        )
    if not (0 <= s_idx < n_slices):
        raise ValueError(f"piece_slice slice_index={s_idx} must be in [0, {n_slices})")
    if shard_bytes <= 0 or shard_bytes % (n_slices * 16) != 0:
        raise ValueError(
            f"shard_bytes={shard_bytes} must be positive and divisible by "
            f"num_slices * 16 ({n_slices * 16}) for piece_slice={piece_slice!r}"
        )
    effective_pieces = int(pieces)
    if (
        effective_pieces < n_slices
        or effective_pieces > MAX_PIECES
        or effective_pieces % n_slices != 0
        or shard_bytes % (effective_pieces * 16) != 0
    ):
        valid = [
            cand
            for cand in range(n_slices, MAX_PIECES + 1, n_slices)
            if shard_bytes % (cand * 16) == 0
        ]
        # Prefer the largest valid multiple <= requested pieces; otherwise the smallest >= pieces.
        below = [cand for cand in valid if cand <= effective_pieces]
        effective_pieces = below[-1] if below else valid[0]
    per_slice = effective_pieces // n_slices
    return s_idx * per_slice, (s_idx + 1) * per_slice, effective_pieces


def _normalize_shard_bytes_per_rank(
    shard_bytes_per_rank: Optional[Sequence[int]],
    *,
    world_size: int,
    shard_bytes: int,
) -> tuple[int, ...]:
    if shard_bytes_per_rank is None:
        return (shard_bytes,) * world_size
    if len(shard_bytes_per_rank) != world_size:
        raise ValueError(
            f"shard_bytes_per_rank must have length {world_size}, "
            f"got {len(shard_bytes_per_rank)}"
        )
    normalized = tuple(int(v) for v in shard_bytes_per_rank)
    for r, nbytes in enumerate(normalized):
        if nbytes < 0 or nbytes > shard_bytes or (nbytes & 15) != 0:
            raise ValueError(
                f"shard_bytes_per_rank[{r}]={nbytes} must be 16-byte aligned and in [0, {shard_bytes}]"
            )
    return normalized


def _piece_span(active_bytes: int, piece: int, piece_bytes: int) -> tuple[int, int]:
    off = piece * piece_bytes
    if off >= active_bytes:
        return off, 0
    return off, min(piece_bytes, active_bytes - off)


def supports_segmented_all_gather() -> bool:
    """Return True when segmented ``dma_copy`` AllGather is supported."""
    return True


def _normalize_source_segments(
    segments: Optional[Sequence[torch.Tensor]],
    *,
    device: torch.device,
    local_bytes: int,
    shard_bytes: int,
) -> Optional[tuple[tuple[int, int], ...]]:
    """Validate and lower local source segments to ``((src_ptr, nbytes), ...)``."""
    if segments is None:
        return None
    segs = tuple(segments)
    if not segs:
        raise ValueError("segments must be a non-empty sequence of tensors")
    resolved: list[tuple[int, int]] = []
    total_bytes = 0
    for idx, seg in enumerate(segs):
        if not isinstance(seg, torch.Tensor):
            raise TypeError(
                f"segments[{idx}] must be a torch.Tensor, got {type(seg).__name__}"
            )
        if seg.device != device:
            raise ValueError(
                f"segments[{idx}] must be on channel device {device}, got {seg.device}"
            )
        if not seg.is_contiguous():
            raise ValueError(f"segments[{idx}] must be contiguous")
        nbytes = int(seg.numel()) * int(seg.element_size())
        total_bytes += nbytes
        if nbytes > 0:
            resolved.append((int(seg.data_ptr()), nbytes))
    if total_bytes < local_bytes or total_bytes > shard_bytes:
        raise ValueError(
            f"total segment bytes ({total_bytes}) must be in "
            f"[local_bytes={local_bytes}, shard_bytes={shard_bytes}]"
        )
    return tuple(resolved)


def _emit_segmented_dma_copy(
    copy_fn,
    dst_ptr: int,
    src_segments: Sequence[tuple[int, int]],
    logical_off: int,
    length: int,
) -> None:
    """Copy logical range ``[logical_off, logical_off + length)`` from disjoint
    source segments ``[(src_ptr, seg_bytes), ...]`` into contiguous ``dst_ptr``
    using back-to-back ``copy_fn`` transfers (zero intermediate pack buffer).
    """
    if length <= 0:
        return
    rem_skip = int(logical_off)
    rem_len = int(length)
    cur_dst = int(dst_ptr)
    for src_ptr, seg_bytes in src_segments:
        if rem_len <= 0:
            break
        if seg_bytes <= 0:
            continue
        if rem_skip >= seg_bytes:
            rem_skip -= seg_bytes
            continue
        take = min(rem_len, seg_bytes - rem_skip)
        copy_fn(cur_dst, int(src_ptr) + rem_skip, take)
        cur_dst += take
        rem_len -= take
        rem_skip = 0
    if rem_len != 0:
        raise ValueError(
            "segmented DMA source shorter than requested logical range "
            f"(logical_off={logical_off}, length={length}, remaining={rem_len})"
        )


class PCIeDmaAllReduce:
    """Single-channel ring allreduce over IPC scratch buffers.

    A channel is a single ordered stream context; concurrent use from
    multiple CUDA streams needs separate channels (same contract as the
    oneshot runtime).
    """

    def __init__(
        self,
        *,
        exchange_group: ProcessGroup,
        device: torch.device | int | str,
        max_bytes: int,
        ext_module=None,
        fp8: Optional[str] = None,
        ipc=None,
        all_reduce_capable: bool = True,
        scratch_slots: Optional[int] = None,
        use_memop_sync: bool = False,
        use_ag_1hop: Optional[bool] = None,
        use_rs_1hop: Optional[bool] = None,
        use_ag_phase_lock: Optional[bool] = None,
        half_slot_all_reduce: bool = True,
        use_a2a_dma_copy: bool = True,
        use_rs_p2p_done: bool = True,
        use_halfslot_direct_dst: bool = True,
        sym_ag_fast_mode: int = 1,
    ) -> None:
        # Kept only as a source-compatible keyword for callers that used to
        # inject the removed C++ extension.  Device work is always CuTe DSL.
        del ext_module
        self.group = exchange_group
        self.rank = dist.get_rank(group=exchange_group)
        self.world_size = dist.get_world_size(group=exchange_group)
        self.device = _normalize_device(device)
        if self.world_size not in SUPPORTED_WORLD_SIZES:
            raise ValueError(
                "PCIe DMA all-reduce supports only the reviewed world sizes "
                f"{SUPPORTED_WORLD_SIZES}, got {self.world_size}"
            )
        if self.device.type != "cuda":
            raise ValueError("PCIe ring allreduce requires a CUDA device")
        self.max_bytes = int(max_bytes)
        # Callers may supply the shared-memory allocator, e.g. VMM storage
        # that an exporter retains at recorded addresses.
        if ipc is None:
            ipc = CudaRTLibrary()
            ipc.cudaSetDevice(self.device.index or 0)
        self._ipc = ipc
        self._kernels = _load_kernels(self._ipc)
        self._closed = False
        self._capture_context_depth = 0
        self._eager_replays: dict[
            torch.dtype,
            tuple[tuple[torch.Tensor, torch.Tensor, torch.cuda.CUDAGraph], ...],
        ] = {}

        self.shard_capacity = _align_up(
            (self.max_bytes + self.world_size - 1) // self.world_size, SCRATCH_ALIGN
        )
        # Explicit argument wins over the environment so integrations can
        # plumb the mode through their own configuration.
        self._fp8 = _normalize_fp8_mode(fp8) if fp8 is not None else _fp8_mode()
        if self.world_size == 16 and self._fp8:
            raise ValueError(
                "TP16 4x4 PCIe DMA ring supports lossless BF16/FP16/FP32 only; "
                f"got compressed mode {self._fp8!r}"
            )
        self._owned_streams: list[torch.cuda.ExternalStream] = []
        self._copy_stream = None
        self._flag_stream = None
        self._ag_copy_stream = None
        self._ag_flag_stream = None
        self._local_accum: torch.Tensor | None = None
        self._flag_slots = FLAG_SLOTS
        flags_bytes = FLAG_SLOTS * FLAG_STRIDE
        if self.world_size == 16:
            self._scratch_slots = 16
            self.all_reduce_capable = True
            self.half_slot_all_reduce = False
            self._ar_slot_stride = self.shard_capacity
            self.all_reduce_max_bytes = self.max_bytes
            self._island, self._lane = divmod(self.rank, 4)
            self._intra_nxt = 4 * self._island + (self._lane + 1) % 4
            self._intra_prv = 4 * self._island + (self._lane - 1) % 4
            self._cross_nxt = 4 * ((self._island + 1) % 4) + self._lane
            self._cross_prv = 4 * ((self._island - 1) % 4) + self._lane
            peer_ranks = (
                self._intra_nxt,
                self._intra_prv,
                self._cross_nxt,
                self._cross_prv,
            )
            counters_bytes = _align_up(3 * FLAG_SLOTS * 4, SCRATCH_ALIGN)
            header_bytes = _align_up(flags_bytes + counters_bytes, SCRATCH_ALIGN)
            slab_bytes = header_bytes + 16 * self.shard_capacity
            self.slab_bytes = slab_bytes
            self._slab_nbytes = slab_bytes
            self._slab = PCIeOneshotAllReduce._allocate_shared_buffer(
                exchange_group,
                slab_bytes,
                zero_fill=True,
                ipc=self._ipc,
                peer_ranks=peer_ranks,
            )
            self._flags_base = list(self._slab.peer_ptrs)
            self._scratch_base = [
                ptr + header_bytes if ptr else 0 for ptr in self._slab.peer_ptrs
            ]
            self._scratch_u8_views: tuple[torch.Tensor, ...] = ()
            # Monotonic counters live inside the zero-initialized IPC slab so
            # exported cores retain zero-init semantics with no extra regions.
            self._send_counters = None
            self._wait_counters = None
            self._wait_done = None
            self._send_counters_base = self._slab.local_ptr + flags_bytes
            self._wait_counters_base = self._send_counters_base + FLAG_SLOTS * 4
            self._wait_done_base = self._wait_counters_base + FLAG_SLOTS * 4
            # Local-only ping-pong accumulators for RS (never IPC-exported).
            self._local_accum = torch.empty(
                8 * self.shard_capacity, dtype=torch.uint8, device=self.device
            )
            try:
                self._copy_stream = _create_high_priority_stream(self.device)
                self._owned_streams.append(self._copy_stream)
                self._flag_stream = _create_high_priority_stream(self.device)
                self._owned_streams.append(self._flag_stream)
                self._piece_events = [torch.cuda.Event() for _ in range(MAX_PIECES)]
                self._p2_piece_events = [torch.cuda.Event() for _ in range(MAX_PIECES)]
                self._copied_intra = [torch.cuda.Event() for _ in range(3 * MAX_PIECES)]
                self._copied_cross = [torch.cuda.Event() for _ in range(3 * MAX_PIECES)]
                self._sent_intra = [torch.cuda.Event() for _ in range(3 * MAX_PIECES)]
                self._sent_cross = [torch.cuda.Event() for _ in range(3 * MAX_PIECES)]
                self._copied_events = []
                self._sent_events = []
                self._input_ready = torch.cuda.Event()
                self._p1_done = torch.cuda.Event()
                self._p2p_done_event = torch.cuda.Event()
                self._ag_ready = None
                self._a2a_qdone = []
                self._a2a_ownq = []
            except BaseException:
                self._destroy_owned_streams()
                raise
        else:
            min_slots = self.world_size - 1
            full_slots = 2 * min_slots
            if scratch_slots is None:
                steps = full_slots if all_reduce_capable else min_slots
            else:
                steps = int(scratch_slots)
                if steps < min_slots:
                    raise ValueError(
                        f"PCIe DMA scratch_slots={steps} must be at least world_size - 1 ({min_slots})"
                    )
                if all_reduce_capable and steps < full_slots:
                    raise ValueError(
                        f"PCIe DMA all_reduce_capable=True requires at least {full_slots} scratch_slots, got {steps}"
                    )
            self._scratch_slots = steps
            self.all_reduce_capable = bool(all_reduce_capable) and steps >= full_slots
            self.half_slot_all_reduce = False
            self._ar_slot_stride = self.shard_capacity if self.all_reduce_capable else 0
            self.all_reduce_max_bytes = self.max_bytes if self.all_reduce_capable else 0
            counters_bytes = _align_up(3 * FLAG_SLOTS * 4, SCRATCH_ALIGN)
            header_bytes = _align_up(flags_bytes + counters_bytes, SCRATCH_ALIGN)
            slab_bytes = header_bytes + steps * self.shard_capacity
            self.slab_bytes = slab_bytes
            self._slab_nbytes = slab_bytes
            self._slab = PCIeOneshotAllReduce._allocate_shared_buffer(
                exchange_group, slab_bytes, zero_fill=True, ipc=self._ipc
            )
            self._flags_base = list(self._slab.peer_ptrs)
            self._scratch_base = [ptr + header_bytes for ptr in self._slab.peer_ptrs]
            # Pre-built zero-copy byte views over local scratch slots (allocated
            # once at channel init so consumer-direct all_gather is graph-capture safe).
            self._scratch_u8_views = tuple(
                torch.as_tensor(
                    _ScratchSlabView(
                        self._scratch_base[self.rank] + step * self.shard_capacity,
                        self.shard_capacity,
                        self._slab,
                    ),
                    device=self.device,
                )
                for step in range(self._scratch_slots)
            )
            # Monotonic counters live inside the zero-initialized IPC slab so
            # exported cores retain zero-init semantics with no extra regions.
            self._send_counters = None
            self._wait_counters = None
            self._wait_done = None
            self._send_counters_base = self._slab.local_ptr + flags_bytes
            self._wait_counters_base = self._send_counters_base + FLAG_SLOTS * 4
            self._wait_done_base = self._wait_counters_base + FLAG_SLOTS * 4
            try:
                self._copy_stream = _create_high_priority_stream(self.device)
                self._owned_streams.append(self._copy_stream)
                self._flag_stream = _create_high_priority_stream(self.device)
                self._owned_streams.append(self._flag_stream)
                # Separate CE/flag streams for the a2a broadcast phase (so allgather
                # traffic overlaps reduce-scatter traffic instead of queueing behind
                # it). Ring all_gather also reuses _ag_copy_stream for decoupled
                # local D2D output placement so main and copy_stream never stall
                # next-hop forwarding behind local copies.
                self._ag_copy_stream = _create_high_priority_stream(self.device)
                self._owned_streams.append(self._ag_copy_stream)
                self._ag_flag_stream = _create_high_priority_stream(self.device)
                self._owned_streams.append(self._ag_flag_stream)
                # Persistent cross-stream events: captured graphs keep references to
                # recorded events, so per-call temporaries must not be destroyed.
                self._piece_events = [torch.cuda.Event() for _ in range(MAX_PIECES)]
                self._phase_events = [torch.cuda.Event() for _ in range(2 * MAX_PIECES)]
                self._ag_local_events = [
                    torch.cuda.Event() for _ in range(2 * MAX_PIECES)
                ]
                self._copied_events = [
                    torch.cuda.Event()
                    for _ in range(2 * (self.world_size - 1) * MAX_PIECES)
                ]
                self._sent_events = [
                    torch.cuda.Event()
                    for _ in range(2 * (self.world_size - 1) * MAX_PIECES)
                ]
                self._input_ready = torch.cuda.Event()
                self._ag_ready = torch.cuda.Event()
                self._p2p_done_event = torch.cuda.Event()
                self._a2a_qdone = [torch.cuda.Event() for _ in range(MAX_PIECES)]
                self._a2a_ownq = [torch.cuda.Event() for _ in range(MAX_PIECES)]
            except BaseException:
                self._destroy_owned_streams()
                raise
        self._fp8_stage = None
        self._fp8_stage_stride = 0
        if self._fp8:
            max_shard_elems = self.max_bytes // 2 // self.world_size
            stride = _align_up(
                max_shard_elems + max_shard_elems // FP8_QUANT_BLOCK * 4,
                SCRATCH_ALIGN,
            )
            self._fp8_stage = torch.empty(
                self.world_size * stride, dtype=torch.uint8, device=self.device
            )
            self._fp8_stage_stride = stride
        # Persistent 4-byte device constant copied via CE to peer flag slots in
        # zero-SM stream-memop mode; kept outside zero-initialized peer storage
        # so exported checkpoints retain the constant value 1 across reload.
        self._const_one = torch.ones(1, dtype=torch.int32, device=self.device)
        memop_requested = (
            bool(use_memop_sync)
            and self.world_size != 16
            and self._fp8 not in ("a2a", "i8_a2a", "mx_a2a")
        )
        if memop_requested:
            local_supported = bool(supports_stream_mem_ops(self.device.index or 0))
            gathered = [False] * self.world_size
            dist.all_gather_object(gathered, local_supported, group=exchange_group)
            self._use_memop_sync = all(gathered)
        else:
            self._use_memop_sync = False
        self._use_ag_1hop: Optional[bool] = (
            None if use_ag_1hop is None else bool(use_ag_1hop)
        )
        self._use_rs_1hop: Optional[bool] = (
            None if use_rs_1hop is None else bool(use_rs_1hop)
        )
        self._last_ag_scratch_1hop: Optional[bool] = None
        self._ring_ag_scratch_pending: bool = False
        if sym_ag_fast_mode not in (0, 1, 2, 3):
            raise ValueError(
                f"sym_ag_fast_mode must be 0, 1, 2, or 3, got {sym_ag_fast_mode!r}"
            )
        self._use_a2a_dma_copy = bool(use_a2a_dma_copy)
        self._use_rs_p2p_done = bool(use_rs_p2p_done)
        self._use_halfslot_direct_dst = bool(use_halfslot_direct_dst)
        self._use_sym_ag_fast = int(sym_ag_fast_mode)
        if (
            self.world_size != 16
            and not self.all_reduce_capable
            and not self._fp8
            and bool(half_slot_all_reduce)
        ):
            full_slots = 2 * (self.world_size - 1)
            total_scratch_bytes = self._scratch_slots * self.shard_capacity
            half_slot_cap = (total_scratch_bytes // full_slots) & ~(SCRATCH_ALIGN - 1)
            if half_slot_cap >= SCRATCH_ALIGN:
                self.half_slot_all_reduce = True
                self._ar_slot_stride = half_slot_cap
                self.all_reduce_max_bytes = min(
                    self.max_bytes, self.world_size * half_slot_cap
                )
        self._use_ag_phase_lock: Optional[bool] = (
            None if use_ag_phase_lock is None else bool(use_ag_phase_lock)
        )
        self._pieces_override = 0
        self._a2a_chunks_override = 0
        self.min_bytes = 0
        wire_modes = {
            "i8": "int8-ag",
            "i8_ring": "int8-ring",
            "i8_a2a": "int8-a2a",
            "mx": "mxfp8-ag",
            "mx_ring": "mxfp8-ring",
            "mx_a2a": "mxfp8-a2a",
        }
        self.wire_mode = wire_modes.get(
            self._fp8, f"fp8-{self._fp8}" if self._fp8 else "bf16"
        )
        logger.debug("[PCIe DMA allreduce] wire mode: %s", self.wire_mode)

    def _flag_ptr(self, rank: int, slot: int) -> int:
        return self._flags_base[rank] + slot * FLAG_STRIDE

    def _send_counter_ptr(self, slot: int) -> int:
        return self._send_counters_base + slot * 4

    def _wait_counter_ptr(self, slot: int) -> int:
        return self._wait_counters_base + slot * 4

    def _wait_done_ptr(self, slot: int) -> int:
        return self._wait_done_base + slot * 4

    def _scratch_ptr(self, rank: int, step: int) -> int:
        return self._scratch_base[rank] + step * self.shard_capacity

    def _ar_scratch_ptr(self, rank: int, step: int) -> int:
        stride = (
            getattr(self, "_ar_slot_stride", self.shard_capacity) or self.shard_capacity
        )
        return self._scratch_base[rank] + step * stride

    @property
    def p2p_done_event(self) -> torch.cuda.Event:
        """Persistent CUDA event recorded after ReduceScatter P2P finishes (before dma_add3)."""
        return self._p2p_done_event

    @staticmethod
    def _done_slot_tp4(dst: int, src: int) -> int:
        return _MEMOP_DONE_TP4_FLAG_BASE + dst * 3 + (src - int(src > dst))

    def _wait_flags(self, slots: Sequence[int], use_memop: bool) -> None:
        if use_memop:
            self._kernels.dma_memop_wait_reset(
                [self._flag_ptr(self.rank, slot) for slot in slots]
            )
            return
        for slot in slots:
            self._kernels.dma_wait_flag(
                self._flag_ptr(self.rank, slot),
                self._wait_counter_ptr(slot),
            )

    def _tp3_phase_lock_step(
        self,
        *,
        main: torch.cuda.Stream,
        copy_stream: torch.cuda.Stream,
        k: int,
        p: int,
        use_memop: bool,
        const_one: int,
    ) -> None:
        """Align TP3 1-hop sub-round transitions to eliminate 2-to-1 PCIe RX incast.

        Invoked on ``main`` immediately after this rank receives its incoming
        sub-round ``(p, k)`` payload (so this rank's RX link is idle). Notifies
        the peer that will send to this rank in the next sub-round
        (``(rank + 1 + k) % 3``), waits for the matching ready signal from this
        rank's next destination, and gates ``copy_stream`` before issuing the
        next sub-round transfer.
        """
        kernels = self._kernels
        next_sender = (self.rank + 1 + k) % 3
        pslot = _TP3_PHASE_FLAG_BASE + k * MAX_PIECES + p
        if use_memop:
            kernels.dma_copy(self._flag_ptr(next_sender, pslot), const_one, 4)
        else:
            kernels.dma_set_flag(
                self._flag_ptr(next_sender, pslot),
                self._send_counter_ptr(pslot),
            )
        self._wait_flags((pslot,), use_memop)
        phase_events = getattr(self, "_phase_events", None)
        pev = (
            phase_events[k * MAX_PIECES + p]
            if phase_events is not None
            else self._piece_events[p]
        )
        pev.record(main)
        copy_stream.wait_event(pev)

    def _check_no_pending_ring_ag_scratch(self, op_name: str) -> None:
        if getattr(self, "_ring_ag_scratch_pending", False):
            raise RuntimeError(
                f"cannot start PCIe DMA {op_name} while a prior ring "
                "all_gather_to_scratch/all_gather_segments_to_scratch has not "
                "been released via release_all_gather_scratch()"
            )

    def _begin_done_barrier(self, *, use_memop: bool) -> None:
        """Complete the deferred done-flag wait from the prior ring collective.

        In non-memop mode, the trailing done-flag wait is deferred from
        ``_finish_done_barrier`` to the entry of the next ring collective so
        downstream compute overlaps the peer's flag round trip. On call 1
        (counter == 0, flag == 0), ``dma_wait_prev_flag`` returns immediately.
        """
        if use_memop:
            return
        done = FLAG_SLOTS - 2
        self._kernels.dma_wait_prev_flag(
            self._flag_ptr(self.rank, done),
            self._wait_counter_ptr(done),
        )

    def _finish_done_barrier(
        self,
        main: torch.cuda.Stream,
        *,
        use_memop: bool,
        extra_streams: Sequence[torch.cuda.Stream] = (),
    ) -> None:
        """Drain auxiliary streams and complete the end-of-collective credit handshake."""
        main.wait_stream(self._copy_stream)
        for stream in extra_streams:
            main.wait_stream(stream)
        if use_memop:
            # Flush all local scratch reads and 1 -> 0 flag resets at system
            # scope on `main` before signaling peers that scratch is reusable.
            self._kernels.dma_memop_barrier_sys()
            const_one = self._const_one.data_ptr()
            if self.world_size == 4:
                peers = tuple(p for p in range(4) if p != self.rank)
                for peer in peers:
                    self._kernels.dma_copy(
                        self._flag_ptr(peer, self._done_slot_tp4(peer, self.rank)),
                        const_one,
                        4,
                    )
                self._kernels.dma_memop_wait_reset(
                    [
                        self._flag_ptr(self.rank, self._done_slot_tp4(self.rank, peer))
                        for peer in peers
                    ]
                )
            else:
                done = FLAG_SLOTS - 2
                prv = (self.rank - 1) % self.world_size
                self._kernels.dma_copy(self._flag_ptr(prv, done), const_one, 4)
                self._kernels.dma_memop_wait_reset([self._flag_ptr(self.rank, done)])
            return
        main.wait_stream(self._flag_stream)
        done = FLAG_SLOTS - 2
        prv = (self.rank - 1) % self.world_size
        self._kernels.dma_set_flag(
            self._flag_ptr(prv, done), self._send_counter_ptr(done)
        )

    def _pick_pieces(self, shard_elems: int, shard_bytes: int) -> int:
        override = self._pieces_override
        # pieces=2 measured best at every size (deeper chunking pays an
        # extra wait+add launch chain per piece on the main stream).
        candidates = (override,) if 1 <= override <= MAX_PIECES else (2,)
        for pieces in candidates:
            if shard_elems % (pieces * 8) == 0 and shard_bytes // pieces >= 512 << 10:
                return pieces
        return 1

    def _pick_ag_pieces(self, shard_elems: int, shard_bytes: int) -> int:
        """Select piece count for all-gather: pieces=1 for <= 3 MiB (5 -> 3 CopyLaunches)."""
        override = self._pieces_override
        if 1 <= override <= MAX_PIECES:
            return self._pick_pieces(shard_elems, shard_bytes)
        if shard_bytes <= _AG_SINGLE_PIECE_MAX_BYTES:
            return 1
        return self._pick_pieces(shard_elems, shard_bytes)

    def _scratch_tensor_view(
        self, step: int, shape: tuple[int, ...], dtype: torch.dtype
    ) -> torch.Tensor:
        """Return a zero-copy CUDA tensor view of local scratch slot ``step``."""
        nbytes = 1
        for dim in shape:
            nbytes *= int(dim)
        nbytes *= dtype.itemsize
        if nbytes > self.shard_capacity:
            raise ValueError(
                f"requested scratch view ({nbytes} B) exceeds shard_capacity ({self.shard_capacity} B)"
            )
        views = getattr(self, "_scratch_u8_views", ())
        if step < len(views):
            raw = views[step]
        else:
            raw = torch.as_tensor(
                _ScratchSlabView(
                    self._scratch_ptr(self.rank, step),
                    self.shard_capacity,
                    getattr(self, "_slab", None),
                ),
                device=self.device,
            )
        return raw[:nbytes].view(dtype).view(shape)

    def scratch_slot_views(
        self, *, shape: tuple[int, ...], dtype: torch.dtype
    ) -> tuple[torch.Tensor, ...]:
        """Return zero-copy views for this rank's ``world_size - 1`` incoming AG scratch slots."""
        if self._closed:
            raise RuntimeError("PCIe DMA channel is closed")
        return tuple(
            self._scratch_tensor_view(k, tuple(shape), dtype)
            for k in range(self.world_size - 1)
        )

    def should_allreduce(self, inp: torch.Tensor) -> bool:
        ar_capable = bool(getattr(self, "all_reduce_capable", True))
        half_slot = bool(getattr(self, "half_slot_all_reduce", False))
        if (
            self._closed
            or (not ar_capable and not half_slot)
            or inp.device != self.device
        ):
            return False
        if inp.dtype not in SUPPORTED_DTYPES:
            return False
        numel = inp.numel()
        if numel <= 0 or numel % (self.world_size * 8) != 0:
            return False
        size_bytes = numel * inp.element_size()
        if size_bytes < self.min_bytes:
            return False
        return inp.is_contiguous() and size_bytes <= self.max_bytes

    def should_all_gather(self, inp: torch.Tensor) -> bool:
        if self._closed or inp.device != self.device:
            return False
        if inp.dtype not in SUPPORTED_DTYPES:
            return False
        numel = inp.numel()
        if numel <= 0 or numel % 8 != 0:
            return False
        size_bytes = numel * inp.element_size()
        return inp.is_contiguous() and size_bytes <= self.shard_capacity

    def should_reduce_scatter(self, inp: torch.Tensor) -> bool:
        if self._closed or inp.device != self.device:
            return False
        if inp.dtype not in SUPPORTED_DTYPES:
            return False
        if inp.ndim < 1 or inp.shape[0] % self.world_size != 0:
            return False
        numel = inp.numel()
        if numel <= 0 or numel % (self.world_size * 8) != 0:
            return False
        size_bytes = numel * inp.element_size()
        return inp.is_contiguous() and size_bytes <= self.max_bytes

    def _pick_a2a_pieces(self, slice_bytes: int) -> int:
        override = self._pieces_override
        candidates = (override,) if 1 <= override <= MAX_PIECES else (2,)
        for pieces in candidates:
            if slice_bytes % (pieces * 16) == 0 and slice_bytes // pieces >= 512 << 10:
                return pieces
        return 1

    def should_all_to_all(self, inp: torch.Tensor) -> bool:
        if (
            self._closed
            or self.world_size not in ALL_TO_ALL_WORLD_SIZES
            or inp.device != self.device
        ):
            return False
        if inp.dtype not in ALL_TO_ALL_DTYPES:
            return False
        if inp.ndim < 2 or inp.shape[0] != self.world_size:
            return False
        if not inp.is_contiguous():
            return False
        slice_elems = inp.numel() // self.world_size
        slice_bytes = slice_elems * inp.element_size()
        if slice_bytes <= 0 or slice_bytes % 16 != 0:
            return False
        if slice_bytes > self.shard_capacity:
            return False
        return slice_bytes * self.world_size <= self.max_bytes

    def prepare_eager_replay(
        self, dtype: torch.dtype, *, max_elements: int | None = None
    ) -> None:
        """Precapture bounded-capacity lossless rings for later eager calls.

        Call collectively before serving. Powers-of-two capacities, capped at
        max_bytes, bound padding traffic without capturing on a request path.
        Graphs borrow one private input/output allocation per dtype. Live sizes
        select a covering graph, not a compilation or allocation cache entry.
        The private output cannot alias a retained result.
        max_elements bounds this dtype independently of the ring byte capacity,
        so preparing FP32 reductions does not double BF16 replay storage.
        """
        if self._closed or self._fp8:
            raise ValueError("eager replay requires an open lossless DMA ring")
        if dtype not in SUPPORTED_DTYPES:
            raise TypeError(f"unsupported DMA replay dtype: {dtype}")
        if max_elements is None:
            elements = self.max_bytes // dtype.itemsize
        else:
            if isinstance(max_elements, bool) or not isinstance(max_elements, int):
                raise TypeError("DMA replay max_elements must be an integer")
            if max_elements * dtype.itemsize > self.max_bytes:
                raise ValueError(
                    f"DMA replay max_elements={max_elements} for {dtype} "
                    f"exceeds max_bytes={self.max_bytes}"
                )
            elements = max_elements
        alignment = self.world_size * 8
        elements -= elements % alignment
        if elements <= 0:
            raise ValueError(
                f"DMA replay capacity must contain at least {alignment} elements"
            )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("prepare DMA eager replay before CUDA graph capture")
        capacities = _eager_replay_capacities(
            self.max_bytes,
            self.min_bytes,
            dtype.itemsize,
            self.world_size,
            max_elements=max_elements,
        )
        if dtype in self._eager_replays:
            if capacities[-1] != self._eager_replays[dtype][-1][0].numel():
                raise ValueError(
                    "DMA dtype replay capacity cannot change after preparation"
                )
            return
        elements = capacities[-1]
        with torch.cuda.device(self.device):
            source = torch.zeros(elements, dtype=dtype, device=self.device)
            result = torch.empty_like(source)
            replays = []
            for capacity in capacities:
                source_view, result_view = source[:capacity], result[:capacity]
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    self._all_reduce_on_device(source_view, out=result_view)
                replays.append((source_view, result_view, graph))
        self._eager_replays[dtype] = tuple(replays)

    def all_reduce(
        self,
        inp: torch.Tensor,
        *,
        plan: Plan,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run only the already-prepared fixed DMA channel."""

        state = require_prepared(plan, "comm.pcie", self.device)
        if not hasattr(state, "require_runtime") or not hasattr(state, "run"):
            raise TypeError("plan does not contain a prepared DMA channel")
        state.require_runtime(self)
        if out is None:
            out = torch.empty_like(inp)
        return state.run(inp, out=out)

    def supports_segmented_all_gather(self) -> bool:
        """Return True: this channel supports multi-segment ``dma_copy`` AllGather."""
        return True

    def all_gather(
        self,
        inp: torch.Tensor,
        *,
        plan: Plan,
        out: Optional[torch.Tensor] = None,
        shard_bytes_per_rank: Optional[Sequence[int]] = None,
        segments: Optional[Sequence[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Experimental Copy-Engine all-gather `[shape] -> [world_size, *shape]`.

        Experimental API: opt in by preparing a DMA plan for this channel via
        ``b12x.comm.pcie.plan(query, runtime=channel)`` and passing the
        materialized ``plan`` here.

        Limitations:
            - Supported dtypes: ``torch.bfloat16``, ``torch.float16``, ``torch.float32``.
            - ``inp`` (and ``out`` when provided) must be contiguous on this
              channel's CUDA device, with ``inp.numel()`` nonzero and divisible by 8.
            - ``inp.nbytes`` must not exceed ``self.shard_capacity``.
            - ``out`` must have shape ``(world_size, *inp.shape)`` and storage
              strictly disjoint from ``inp`` (in-place / aliased outputs are rejected).
            - Optional ``shard_bytes_per_rank`` specifies per-rank live prefix byte
              lengths (each 16-byte aligned and ``<= inp.nbytes``) so asymmetric
              shards avoid transferring and copying zero-padded tails.
            - Optional ``segments`` supplies disjoint contiguous local source slices
              (e.g., ``(vals_slice, sc_slice)``) sent via back-to-back ``dma_copy``
              transfers into contiguous offsets on peers with zero pack buffer.
            - Channel submissions must be serialized across invocations and graphs.
        """

        state = require_prepared(plan, "comm.pcie", self.device)
        if not hasattr(state, "require_runtime") or not hasattr(
            state, "run_all_gather"
        ):
            raise TypeError("plan does not contain a prepared DMA channel")
        state.require_runtime(self)
        if not self.should_all_gather(inp):
            raise ValueError(
                "input does not satisfy ring allgather requirements "
                f"(shape={tuple(inp.shape)}, dtype={inp.dtype})"
            )
        if out is None:
            out = torch.empty(
                (self.world_size, *inp.shape), dtype=inp.dtype, device=inp.device
            )
        if shard_bytes_per_rank is None and segments is None:
            return state.run_all_gather(inp, out=out)
        kwargs = {}
        if shard_bytes_per_rank is not None:
            kwargs["shard_bytes_per_rank"] = shard_bytes_per_rank
        if segments is not None:
            kwargs["segments"] = segments
        return state.run_all_gather(inp, out=out, **kwargs)

    def all_gather_to_dst(
        self,
        inp: torch.Tensor,
        *,
        plan: Plan,
        out: Optional[torch.Tensor] = None,
        shard_bytes_per_rank: Optional[Sequence[int]] = None,
        segments: Optional[Sequence[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Zero-SM Copy-Engine all-gather directly into ``out`` (0 ``CopyLaunch`` SMs).

        Identical semantics and synchronization to :meth:`all_gather`, but uses
        Copy-Engine 1D D2D ``dma_copy`` (``cudaMemcpyAsync``) for own-shard and
        received-piece placement instead of SM-launched ``dma_sm_copy`` so
        concurrent saturated compute kernels never starve placement copies.
        """
        state = require_prepared(plan, "comm.pcie", self.device)
        if not hasattr(state, "require_runtime") or not hasattr(
            state, "run_all_gather"
        ):
            raise TypeError("plan does not contain a prepared DMA channel")
        state.require_runtime(self)
        if not self.should_all_gather(inp):
            raise ValueError(
                "input does not satisfy ring allgather requirements "
                f"(shape={tuple(inp.shape)}, dtype={inp.dtype})"
            )
        if out is None:
            out = torch.empty(
                (self.world_size, *inp.shape), dtype=inp.dtype, device=inp.device
            )
        return self._run_prepared_all_gather(
            inp,
            out=out,
            state=state,
            shard_bytes_per_rank=shard_bytes_per_rank,
            segments=segments,
            zero_sm_copy=True,
        )

    def all_gather_to_scratch(
        self,
        inp: torch.Tensor,
        *,
        plan: Plan,
        shard_bytes_per_rank: Optional[Sequence[int]] = None,
        segments: Optional[Sequence[torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, ...]:
        """Zero-copy all-gather returning rank-indexed views ``(r0, ..., r{W-1})``.

        Transfers peers' shards into this rank's pre-allocated DMA scratch slots
        with ZERO intermediate ``CopyLaunch``es and ZERO ``shared_raw`` output
        allocation. ``views[self.rank]`` is ``inp`` itself; remote rank
        ``(self.rank - 1 - k) % world_size`` is a zero-copy view of local
        scratch slot ``k``.

        The caller MUST invoke :meth:`release_all_gather_scratch` (or use the
        :meth:`all_gather_scratch_views` context manager) on the same stream
        after its consumer kernel finishes reading the returned views, before
        issuing any subsequent collective on this channel.
        """
        state = require_prepared(plan, "comm.pcie", self.device)
        if not hasattr(state, "require_runtime") or not hasattr(
            state, "run_all_gather_to_scratch"
        ):
            raise TypeError("plan does not contain a prepared DMA channel")
        state.require_runtime(self)
        if not self.should_all_gather(inp):
            raise ValueError(
                "input does not satisfy ring allgather requirements "
                f"(shape={tuple(inp.shape)}, dtype={inp.dtype})"
            )
        if segments is None:
            return state.run_all_gather_to_scratch(
                inp, shard_bytes_per_rank=shard_bytes_per_rank
            )
        return state.run_all_gather_to_scratch(
            inp, shard_bytes_per_rank=shard_bytes_per_rank, segments=segments
        )

    def all_gather_segments_to_scratch(
        self,
        segments: Sequence[torch.Tensor],
        *,
        shard_shape: Sequence[int],
        dtype: torch.dtype,
        plan: Plan,
        shard_bytes_per_rank: Optional[Sequence[int]] = None,
        local_view: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, ...]:
        """Zero-copy segmented all-gather directly from disjoint local ``segments``.

        Issues back-to-back ``dma_copy`` transfers directly from ``segments``
        into contiguous offsets in peer DMA scratch slots (0 B extra VRAM).
        Returns rank-indexed views ``(r0, ..., r{W-1})`` where remote peers have
        shape ``tuple(shard_shape)`` and ``dtype`` and ``views[self.rank]`` is
        ``local_view`` when provided (else ``segments[0]``).

        The caller MUST invoke :meth:`release_all_gather_scratch` on the same
        stream after its consumer kernel finishes reading the returned views,
        before issuing any subsequent collective on this channel.
        """
        state = require_prepared(plan, "comm.pcie", self.device)
        if not hasattr(state, "require_runtime") or not hasattr(
            state, "run_all_gather_segments_to_scratch"
        ):
            raise TypeError("plan does not contain a prepared DMA channel")
        state.require_runtime(self)
        return state.run_all_gather_segments_to_scratch(
            segments,
            shard_shape=tuple(int(d) for d in shard_shape),
            dtype=dtype,
            shard_bytes_per_rank=shard_bytes_per_rank,
            local_view=local_view,
        )

    def release_all_gather_scratch(self, *, plan: Plan) -> None:
        """Complete the all-peer exit barrier after consumer kernels read scratch views."""
        state = require_prepared(plan, "comm.pcie", self.device)
        if not hasattr(state, "require_runtime") or not hasattr(
            state, "release_all_gather_scratch"
        ):
            raise TypeError("plan does not contain a prepared DMA channel")
        state.require_runtime(self)
        state.release_all_gather_scratch()

    @contextmanager
    def all_gather_scratch_views(
        self,
        inp: torch.Tensor,
        *,
        plan: Plan,
        shard_bytes_per_rank: Optional[Sequence[int]] = None,
    ):
        """Context manager yielding rank-indexed zero-copy scratch views and releasing on exit."""
        views = self.all_gather_to_scratch(
            inp, plan=plan, shard_bytes_per_rank=shard_bytes_per_rank
        )
        try:
            yield views
        finally:
            self.release_all_gather_scratch(plan=plan)

    def reduce_scatter(
        self,
        inp: torch.Tensor,
        *,
        plan: Plan,
        out: Optional[torch.Tensor] = None,
        piece_slice: Optional[tuple[int, int]] = None,
        p2p_done_event: Optional[torch.cuda.Event] = None,
    ) -> torch.Tensor:
        """Experimental Copy-Engine ring reduce-scatter `[world_size * rows, *tail] -> [rows, *tail]`.

        Runs ``world_size - 1`` Copy-Engine peer-copy and ``dma_add`` reduction
        hops across the channel's preallocated IPC scratch slots and writes
        this rank's summed shard directly into ``out`` without a trailing
        all-gather phase.

        Optional ``piece_slice=(slice_index, num_slices)`` executes only the
        corresponding disjoint contiguous piece range of the unsplit ``inp``
        and writes directly into the matching slice of ``out`` with zero extra
        buffers or copies.

        Experimental API: opt in by preparing a DMA plan for this channel via
        ``b12x.comm.pcie.plan(query, runtime=channel)`` and passing the
        materialized ``plan`` here.

        Limitations:
            - Supported dtypes: ``torch.bfloat16``, ``torch.float16``, ``torch.float32``.
            - ``inp`` (and ``out`` when provided) must be contiguous on this
              channel's CUDA device, with ``inp.ndim >= 1``,
              ``inp.shape[0] % world_size == 0``, ``inp.numel()`` nonzero, and
              ``inp.numel() % (world_size * 8) == 0``.
            - ``inp.nbytes`` must not exceed ``self.max_bytes``.
            - ``out`` must have shape ``(inp.shape[0] // world_size, *inp.shape[1:])``
              and storage strictly disjoint from ``inp`` (in-place or aliased
              outputs are rejected).
            - Executes lossless ``dma_add`` ring reductions regardless of any
              compressed ``all_reduce`` wire mode configured on the channel.
            - Channel submissions must be serialized across invocations and graphs.
        """

        state = require_prepared(plan, "comm.pcie", self.device)
        if not hasattr(state, "require_runtime") or not hasattr(
            state, "run_reduce_scatter"
        ):
            raise TypeError("plan does not contain a prepared DMA channel")
        state.require_runtime(self)
        if not self.should_reduce_scatter(inp):
            raise ValueError(
                "input does not satisfy ring reduce_scatter requirements "
                f"(shape={tuple(inp.shape)}, dtype={inp.dtype}, device={inp.device})"
            )
        if out is None:
            out = torch.empty(
                (inp.shape[0] // self.world_size, *inp.shape[1:]),
                dtype=inp.dtype,
                device=self.device,
            )
        if piece_slice is None and p2p_done_event is None:
            return state.run_reduce_scatter(inp, out=out)
        kwargs = {}
        if piece_slice is not None:
            kwargs["piece_slice"] = piece_slice
        if p2p_done_event is not None:
            kwargs["p2p_done_event"] = p2p_done_event
        return state.run_reduce_scatter(inp, out=out, **kwargs)

    def all_to_all(
        self,
        inp: torch.Tensor,
        *,
        plan: Plan,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Experimental Copy-Engine all-to-all `[world_size, *slice] -> [world_size, *slice]`.

        Exchanges ``inp[peer]`` from this rank to ``out[self.rank]`` on ``peer``
        across the channel's preallocated IPC scratch slots without arithmetic.
        Each rank transfers ``(world_size - 1) * slice_bytes`` over PCIe.

        Experimental API: opt in by preparing a DMA plan for this channel via
        ``b12x.comm.pcie.plan(query, runtime=channel)`` and passing the
        materialized ``plan`` here.

        Limitations:
            - Supported dtypes: ``torch.bfloat16``, ``torch.float16``,
              ``torch.float32``, ``torch.float8_e4m3fn``, ``torch.uint8``.
            - ``inp`` (and ``out`` when provided) must be contiguous on this
              channel's CUDA device, with ``inp.ndim >= 2`` and
              ``inp.shape[0] == self.world_size``.
            - Each per-peer slice must be nonzero, 16-byte aligned, and at most
              ``self.shard_capacity`` bytes, with ``inp.nbytes <= self.max_bytes``.
            - ``out`` must match ``inp`` shape, dtype, and device, and be either
              storage-disjoint from ``inp`` or identical to ``inp`` (in-place);
              partially overlapping storage is rejected.
            - Channel submissions must be serialized across invocations and graphs.
        """

        state = require_prepared(plan, "comm.pcie", self.device)
        if not hasattr(state, "require_runtime") or not hasattr(
            state, "run_all_to_all"
        ):
            raise TypeError("plan does not contain a prepared DMA channel")
        state.require_runtime(self)
        if not self.should_all_to_all(inp):
            raise ValueError(
                "input does not satisfy PCIe DMA all_to_all requirements "
                f"(shape={tuple(inp.shape)}, dtype={inp.dtype}, device={inp.device})"
            )
        if out is None:
            out = torch.empty_like(inp)
        return state.run_all_to_all(inp, out=out)

    @contextmanager
    def capture(self, stream: torch.cuda.Stream | None = None):
        """Retain the ordered DMA channel while recording a CUDA graph.

        Persistent events join the auxiliary streams to the captured stream,
        and device counters advance during replay. Recording needs no counter
        reset or additional channel storage. Graphs sharing this owner must
        replay serially and drain before the owner closes.
        """
        if self._closed:
            raise RuntimeError("PCIe DMA channel is closed")
        if self._capture_context_depth:
            raise RuntimeError("overlapping PCIe DMA capture contexts are not allowed")
        if stream is not None and stream.device != self.device:
            raise ValueError(
                "PCIe DMA capture stream must belong to the channel device"
            )
        prev_ring_ag_scratch_pending = getattr(self, "_ring_ag_scratch_pending", False)
        prev_last_ag_scratch_1hop = getattr(self, "_last_ag_scratch_1hop", None)
        self._capture_context_depth = 1
        try:
            yield self
        except BaseException:
            self._ring_ag_scratch_pending = prev_ring_ag_scratch_pending
            self._last_ag_scratch_1hop = prev_last_ag_scratch_1hop
            raise
        finally:
            self._capture_context_depth = 0

    def _run_prepared(
        self, inp: torch.Tensor, *, out: Optional[torch.Tensor], state
    ) -> torch.Tensor:
        state.require_runtime(self)
        ar_capable = bool(getattr(self, "all_reduce_capable", True))
        half_slot = bool(getattr(self, "half_slot_all_reduce", False))
        if not ar_capable and not half_slot:
            raise ValueError(
                "PCIeDmaAllReduce channel was initialized with all_reduce_capable=False (RS/AG-only)"
            )
        torch.cuda.set_device(self.device)
        if not self.should_allreduce(inp):
            raise ValueError(
                "input does not satisfy ring allreduce requirements "
                f"(shape={tuple(inp.shape)}, dtype={inp.dtype})"
            )
        if out is None:
            raise ValueError(
                "prepared DMA all_reduce requires a caller-owned output tensor"
            )
        if (
            out.shape != inp.shape
            or out.dtype != inp.dtype
            or out.device != self.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                "output must match input shape/dtype/device and be contiguous"
            )
        self._check_no_pending_ring_ag_scratch("all_reduce")
        replays = self._eager_replays.get(inp.dtype)
        if replays is not None and not torch.cuda.is_current_stream_capturing():
            elements = inp.numel()
            replay = next(
                (item for item in replays if item[0].numel() >= elements), None
            )
            if replay is not None:
                source, result, graph = replay
                source[:elements].copy_(inp.view(-1))
                graph.replay()
                out.view(-1).copy_(result[:elements])
                return out
        if self.world_size == 16:
            return self._run_prepared_all_reduce_4x4(inp, out=out)
        world = self.world_size
        elem = inp.element_size()
        ar_slot_stride = (
            getattr(self, "_ar_slot_stride", self.shard_capacity) or self.shard_capacity
        )
        if not ar_capable and half_slot:
            shard_bytes_total = (inp.numel() // world) * elem
            if shard_bytes_total > ar_slot_stride:
                # Input exceeds single half-slot capacity: loop over contiguous
                # world*8-element-aligned chunks that each fit inside the half-slots.
                align = world * 8
                chunk_elems = ((world * ar_slot_stride) // elem // align) * align
                if chunk_elems <= 0:
                    raise ValueError(
                        f"half-slot stride ({ar_slot_stride} B) too small for world={world} dtype={inp.dtype}"
                    )
                inp_flat = inp.view(-1)
                out_flat = out.view(-1)
                total_elems = inp_flat.numel()
                for off in range(0, total_elems, chunk_elems):
                    end = min(off + chunk_elems, total_elems)
                    self._run_prepared_ring(inp_flat[off:end], out_flat[off:end])
                return out
        return self._run_prepared_ring(inp, out)

    def _run_prepared_ring(self, inp: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        self._check_no_pending_ring_ag_scratch("all_reduce")
        kernels = self._kernels
        world = self.world_size
        rank = self.rank
        nxt = (rank + 1) % world
        prv = (rank - 1) % world
        dtype_code = SUPPORTED_DTYPES[inp.dtype]
        elem = inp.element_size()
        shard_elems = inp.numel() // world
        shard_bytes = shard_elems * elem

        compressed_eligible = (
            bool(self._fp8)
            and inp.dtype == torch.bfloat16
            and shard_elems % FP8_QUANT_BLOCK == 0
        )
        int8_wire = compressed_eligible and self._fp8.startswith("i8")
        mxfp8_wire = compressed_eligible and self._fp8.startswith("mx")
        wire_codec = "i8" if int8_wire else "mx" if mxfp8_wire else "e4m3"
        if compressed_eligible and self._fp8 in ("a2a", "i8_a2a", "mx_a2a"):
            return self._all_reduce_fp8(inp, out, shard_elems, wire_codec=wire_codec)
        compressed_ring = compressed_eligible and self._fp8 in (
            "ring",
            "i8_ring",
            "mx_ring",
        )
        compressed_ag = compressed_eligible and self._fp8 in (
            "ag",
            "ring",
            "i8",
            "i8_ring",
            "mx",
            "mx_ring",
        )
        if wire_codec == "i8":
            quantize = kernels.dma_quant_i8
            dequantize_store = kernels.dma_dequant_store_i8
            dequantize_add_quant = kernels.dma_dequant_add_quant_i8
        elif wire_codec == "mx":
            quantize = kernels.dma_quant_mx
            dequantize_store = kernels.dma_dequant_store_mx
            dequantize_add_quant = kernels.dma_dequant_add_quant_mx
        else:
            quantize = kernels.dma_quant
            dequantize_store = kernels.dma_dequant_store
            dequantize_add_quant = kernels.dma_dequant_add_quant

        base = out.data_ptr()

        # Sub-chunking with a dedicated copy stream keeps the copy engine
        # busy: the CE never waits for a flag round trip or an add because
        # sub-chunk c+1's copy overlaps sub-chunk c's wait+reduce. Deeper
        # chunking amortizes the flag round trip further as long as each
        # piece's copy time dominates the ~5us sub-step overhead.
        pieces = self._pick_pieces(shard_elems, shard_bytes)
        if compressed_ag and (shard_elems // pieces) % FP8_QUANT_BLOCK != 0:
            pieces = 1
        piece_elems = shard_elems // pieces
        piece_bytes = piece_elems * elem
        # Compressed slices are piece-contiguous: [payload][scales] per piece.
        piece_slice_bytes = piece_elems + piece_elems // FP8_QUANT_BLOCK * 4
        steps = 2 * (world - 1)

        main = torch.cuda.current_stream(self.device)
        copy_stream = self._copy_stream

        # No upfront out.copy_(inp): the first send of each chunk reads the
        # caller's input directly and every reduce-scatter add is a first
        # touch (out = inp + scratch), so the accumulation base folds into
        # the add instead of a full-size copy on the critical path.
        use_memop = getattr(self, "_use_memop_sync", False)
        const_one = self._const_one.data_ptr() if use_memop else 0
        self._begin_done_barrier(use_memop=use_memop)
        in_base = inp.data_ptr()
        self._input_ready.record(main)
        copy_stream.wait_event(self._input_ready)

        def piece_ptr(chunk: int, piece: int) -> int:
            return base + chunk * shard_bytes + piece * piece_bytes

        def in_piece_ptr(chunk: int, piece: int) -> int:
            return in_base + chunk * shard_bytes + piece * piece_bytes

        def scratch_piece(owner: int, step: int, piece: int) -> int:
            return self._ar_scratch_ptr(owner, step) + piece * piece_bytes

        def slot(step: int, piece: int) -> int:
            return step * pieces + piece

        # Events gating each step's send on the previous step's reduce of
        # the same payload piece (persistent; re-recorded per step). In
        # stream-memop mode, a 4-byte CE copy on copy_stream publishes each flag
        # immediately after its payload copy with zero SM launches; otherwise
        # flag kernels run on their own stream, gated per copy by copied[] events.
        add_done = self._piece_events
        flag_stream = self._flag_stream
        copied = self._copied_events
        sent = self._sent_events
        if not use_memop:
            flag_stream.wait_event(self._input_ready)

        def fp8_scratch_piece(owner: int, step: int, piece: int) -> int:
            return self._ar_scratch_ptr(owner, step) + piece * piece_slice_bytes

        stage = self._fp8_stage.data_ptr() if compressed_ag else 0

        def fp8_stage_piece(chunk: int, piece: int) -> int:
            return stage + chunk * self._fp8_stage_stride + piece * piece_slice_bytes

        for k in range(steps):
            reduce_phase = k < world - 1
            if reduce_phase:
                send_chunk = (rank - k) % world
                recv_chunk = (rank - k - 1) % world
            else:
                send_chunk = (rank + 1 - (k - (world - 1))) % world
                recv_chunk = (rank - (k - (world - 1))) % world
            compressed_reduce = compressed_ring and reduce_phase
            compressed_step = compressed_reduce or (compressed_ag and not reduce_phase)
            if compressed_step and k == world - 1:
                # The AG-only mode quantizes the fully reduced owner chunk
                # here.  The FP8 ring's fused final reduce hop already
                # emitted the same payload.  Both modes forward those bytes
                # verbatim, with no additional all-gather rounding.
                if not compressed_ring:
                    for p in range(pieces):
                        ag_stage = fp8_stage_piece(send_chunk, p)
                        quantize(
                            piece_ptr(send_chunk, p),
                            ag_stage,
                            ag_stage + piece_elems,
                            piece_elems,
                        )
                # Publish the payload before the local materialization so the
                # CE broadcast can overlap this read-only dequant kernel.
                self._ag_ready.record(main)
                # The owner used to retain its pre-wire BF16 shard while the
                # other ranks materialized this same shard from FP8.  That
                # violates the replicated-output contract of all-reduce and
                # lets the next TP layer consume rank-dependent activations.
                # Round-trip the owner through the exact forwarded payload so
                # all ranks receive bit-identical BF16 values for every shard.
                for p in range(pieces):
                    owner_stage = fp8_stage_piece(send_chunk, p)
                    dequantize_store(
                        piece_ptr(send_chunk, p),
                        owner_stage,
                        owner_stage + piece_elems,
                        piece_elems,
                    )
            for p in range(pieces):
                if compressed_reduce:
                    send_src = fp8_stage_piece(send_chunk, p)
                    if k == 0:
                        quantize(
                            in_piece_ptr(send_chunk, p),
                            send_src,
                            send_src + piece_elems,
                            piece_elems,
                        )
                        self._a2a_qdone[p].record(main)
                    send_bytes = piece_slice_bytes
                    send_dst = fp8_scratch_piece(nxt, k, p)
                elif not compressed_step:
                    if k == 0:
                        send_src = in_piece_ptr(send_chunk, p)
                    elif k > world - 1:
                        # Forward directly from the received AG scratch buffer,
                        # overlapping the next hop's CE copy with local output copy.
                        send_src = scratch_piece(rank, k - 1, p)
                    else:
                        send_src = piece_ptr(send_chunk, p)
                    send_bytes = piece_bytes
                    send_dst = scratch_piece(nxt, k, p)
                elif k == world - 1:
                    send_src = fp8_stage_piece(send_chunk, p)
                    send_bytes = piece_slice_bytes
                    send_dst = fp8_scratch_piece(nxt, k, p)
                else:
                    send_src = fp8_scratch_piece(rank, k - 1, p)
                    send_bytes = piece_slice_bytes
                    send_dst = fp8_scratch_piece(nxt, k, p)
                s_idx = slot(k, p)
                with torch.cuda.stream(copy_stream):
                    if compressed_reduce:
                        copy_stream.wait_event(
                            self._a2a_qdone[p] if k == 0 else add_done[p]
                        )
                    elif compressed_step and k == world - 1:
                        copy_stream.wait_event(self._ag_ready)
                    elif k > 0:
                        copy_stream.wait_event(add_done[p])
                    kernels.dma_copy(send_dst, send_src, send_bytes)
                    if use_memop:
                        kernels.dma_copy(self._flag_ptr(nxt, s_idx), const_one, 4)
                        sent[s_idx].record(copy_stream)
                    else:
                        copied[s_idx].record(copy_stream)
                if not use_memop:
                    with torch.cuda.stream(flag_stream):
                        flag_stream.wait_event(copied[s_idx])
                        kernels.dma_set_flag(
                            self._flag_ptr(nxt, s_idx),
                            self._send_counter_ptr(s_idx),
                        )
                        sent[s_idx].record(flag_stream)
                main.wait_event(sent[s_idx])
                self._wait_flags((s_idx,), use_memop)
                if reduce_phase:
                    if compressed_reduce:
                        payload = fp8_scratch_piece(rank, k, p)
                        reduced = fp8_stage_piece(recv_chunk, p)
                        dequantize_add_quant(
                            piece_ptr(recv_chunk, p),
                            in_piece_ptr(recv_chunk, p),
                            payload,
                            payload + piece_elems,
                            reduced,
                            reduced + piece_elems,
                            piece_elems,
                            k == world - 2,
                        )
                    else:
                        kernels.dma_add(
                            piece_ptr(recv_chunk, p),
                            in_piece_ptr(recv_chunk, p),
                            scratch_piece(rank, k, p),
                            piece_elems,
                            dtype_code,
                        )
                elif compressed_step:
                    payload = fp8_scratch_piece(rank, k, p)
                    # Forwarding reads the received FP8 payload verbatim, so
                    # it only depends on the receive flag, not on the local
                    # BF16 materialization below.  Publish readiness before
                    # dequantization to overlap the next hop's CE copy with
                    # this rank's read-only dequant/store.
                    add_done[p].record(main)
                    dequantize_store(
                        piece_ptr(recv_chunk, p),
                        payload,
                        payload + piece_elems,
                        piece_elems,
                    )
                else:
                    # Forwarding reads scratch_piece(rank, k, p) verbatim, so
                    # publish readiness right after waiting to overlap the
                    # next hop's CE copy with this rank's local copy into out.
                    # On the final AG hop (k == steps - 1) there is no next hop:
                    # when direct-dst is enabled, skip the unused add_done event
                    # record and transfer directly into out via 0-SM Copy Engine
                    # dma_copy (eliminating 4x CopyLaunch per AR).
                    if k == steps - 1 and getattr(
                        self, "_use_halfslot_direct_dst", True
                    ):
                        kernels.dma_copy(
                            piece_ptr(recv_chunk, p),
                            scratch_piece(rank, k, p),
                            piece_bytes,
                        )
                    else:
                        add_done[p].record(main)
                        kernels.dma_sm_copy(
                            piece_ptr(recv_chunk, p),
                            scratch_piece(rank, k, p),
                            piece_bytes,
                        )
                if reduce_phase:
                    add_done[p].record(main)

        # Neighbor handshake so the next call (or graph replay) cannot
        # overwrite scratch a lagging neighbor still reads. The main stream
        # must also drain the copy and flag streams before the op is done.
        # Use a fixed slot below FLAG_SLOTS - 1 (reserved for priming) so
        # calls with different piece counts never alias done with data slots.
        rs_p2p_ev = getattr(self, "_p2p_done_event", None)
        if rs_p2p_ev is not None:
            rs_p2p_ev.record(main)
        self._finish_done_barrier(main, use_memop=use_memop)
        return out

    def _resolve_ag_1hop(self, active_bytes: Sequence[int]) -> bool:
        if self.world_size != 3:
            return False
        pref = getattr(self, "_use_ag_1hop", None)
        if pref is not None:
            return bool(pref)
        if not getattr(self, "all_reduce_capable", True):
            return True
        return not (active_bytes[0] == active_bytes[1] == active_bytes[2])

    def _resolve_rs_1hop(
        self, *, p2p_done_event: Optional[torch.cuda.Event] = None
    ) -> bool:
        if self.world_size != 3:
            return False
        pref = getattr(self, "_use_rs_1hop", None)
        if pref is not None:
            return bool(pref)
        return (
            not getattr(self, "all_reduce_capable", True)
            or getattr(self, "_scratch_slots", 2 * (self.world_size - 1))
            < 2 * self.world_size - 3
            or p2p_done_event is not None
        )

    def _run_prepared_all_gather(
        self,
        inp: torch.Tensor,
        *,
        out: Optional[torch.Tensor],
        state,
        shard_bytes_per_rank: Optional[Sequence[int]] = None,
        segments: Optional[Sequence[torch.Tensor]] = None,
        zero_sm_copy: bool = False,
    ) -> torch.Tensor:
        state.require_runtime(self)
        torch.cuda.set_device(self.device)
        if not self.should_all_gather(inp):
            raise ValueError(
                "input does not satisfy ring allgather requirements "
                f"(shape={tuple(inp.shape)}, dtype={inp.dtype})"
            )
        expected_shape = (self.world_size, *inp.shape)
        if (
            out is None
            or tuple(out.shape) != expected_shape
            or out.dtype != inp.dtype
            or out.device != self.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"DMA all_gather output must be contiguous {expected_shape} {inp.dtype}"
            )
        in_bytes = inp.numel() * inp.element_size()
        if (
            inp.data_ptr() < out.data_ptr() + out.nbytes
            and out.data_ptr() < inp.data_ptr() + in_bytes
        ):
            raise ValueError(
                "DMA all_gather requires disjoint input and output storage"
            )
        if self.world_size == 16:
            if segments is not None or shard_bytes_per_rank is not None or zero_sm_copy:
                raise ValueError(
                    "4x4 TP=16 DMA all_gather does not support segments, "
                    "shard_bytes_per_rank, or zero_sm_copy"
                )
            return self._run_prepared_all_gather_4x4(inp, out=out)
        kernels = self._kernels
        world = self.world_size
        rank = self.rank
        nxt = (rank + 1) % world
        elem = inp.element_size()
        shard_elems = inp.numel()
        shard_bytes = shard_elems * elem
        active_bytes = _normalize_shard_bytes_per_rank(
            shard_bytes_per_rank, world_size=world, shard_bytes=shard_bytes
        )
        local_bytes = active_bytes[rank]
        src_segments = _normalize_source_segments(
            segments,
            device=self.device,
            local_bytes=local_bytes,
            shard_bytes=shard_bytes,
        )
        pieces = self._pick_ag_pieces(shard_elems, shard_bytes)
        piece_elems = shard_elems // pieces
        piece_bytes = piece_elems * elem
        steps = world - 1

        base = out.data_ptr()
        in_base = inp.data_ptr()
        main = torch.cuda.current_stream(self.device)
        copy_stream = self._copy_stream
        flag_stream = self._flag_stream
        local_stream = self._ag_copy_stream
        add_done = self._piece_events
        copied = self._copied_events
        sent = self._sent_events

        def piece_ptr(chunk: int, piece: int) -> int:
            return base + chunk * shard_bytes + piece * piece_bytes

        def in_piece_ptr(piece: int) -> int:
            return in_base + piece * piece_bytes

        def scratch_piece(owner: int, step: int, piece: int) -> int:
            return self._scratch_ptr(owner, step) + piece * piece_bytes

        def slot(step: int, piece: int) -> int:
            return step * pieces + piece

        use_memop = getattr(self, "_use_memop_sync", False)
        const_one = self._const_one.data_ptr() if use_memop else 0
        use_1hop = self._resolve_ag_1hop(active_bytes)
        sym_ag_mode = int(getattr(self, "_use_sym_ag_fast", 1))
        is_sym_tp3 = use_1hop and active_bytes[0] == active_bytes[1] == active_bytes[2]
        sym_skip_phase_lock = is_sym_tp3 and sym_ag_mode in (1, 3)
        sym_ce_copy = is_sym_tp3 and sym_ag_mode in (2, 3)
        eff_zero_sm_copy = bool(zero_sm_copy or sym_ce_copy)
        local_copy = kernels.dma_copy if eff_zero_sm_copy else kernels.dma_sm_copy
        self._check_no_pending_ring_ag_scratch("all_gather")
        if not use_1hop:
            self._begin_done_barrier(use_memop=use_memop)
        self._input_ready.record(main)
        local_stream.wait_event(self._input_ready)
        # Copy local shard into output[rank] on local_stream via SM copy by default
        # (or Copy-Engine dma_copy when zero_sm_copy=True or sym_ag_fast_mode in (2, 3)).
        if local_bytes > 0:
            with torch.cuda.stream(local_stream):
                if src_segments is not None:
                    local_copy_fn = (
                        kernels.dma_copy
                        if eff_zero_sm_copy
                        else (
                            kernels.dma_sm_copy
                            if all(
                                ((ptr | nbytes) & 15) == 0
                                for ptr, nbytes in src_segments
                            )
                            else kernels.dma_copy
                        )
                    )
                    _emit_segmented_dma_copy(
                        local_copy_fn,
                        base + rank * shard_bytes,
                        src_segments,
                        0,
                        local_bytes,
                    )
                else:
                    local_copy(base + rank * shard_bytes, in_base, local_bytes)

        if use_1hop:
            ag_ready = getattr(self, "_ag_ready", self._input_ready)

            def slot_1hop(step: int, piece: int) -> int:
                return (
                    step * pieces + piece
                    if use_memop
                    else _A2A_DATA_FLAG_BASE + step * MAX_PIECES + piece
                )

            # All-peer entry handshake protects peer scratch/flags from any
            # preceding ring collective (which only synchronizes ring neighbors)
            # while overlapping with local_stream's own-shard SM copy.
            if use_memop:
                kernels.dma_memop_barrier_sys()
                for k in range(steps):
                    src_peer = (rank - 1 - k) % world
                    rslot = _MEMOP_DONE_TP4_FLAG_BASE + k
                    kernels.dma_copy(self._flag_ptr(src_peer, rslot), const_one, 4)
                kernels.dma_memop_wait_reset(
                    [
                        self._flag_ptr(rank, _MEMOP_DONE_TP4_FLAG_BASE + k)
                        for k in range(steps)
                    ]
                )
            else:
                for k in range(steps):
                    src_peer = (rank - 1 - k) % world
                    rslot = _A2A_READY_FLAG_BASE + k
                    kernels.dma_set_flag(
                        self._flag_ptr(src_peer, rslot),
                        self._send_counter_ptr(rslot),
                    )
                for k in range(steps):
                    rslot = _A2A_READY_FLAG_BASE + k
                    kernels.dma_wait_flag(
                        self._flag_ptr(rank, rslot),
                        self._wait_counter_ptr(rslot),
                    )

            ag_ready.record(main)
            copy_stream.wait_event(ag_ready)
            if not use_memop:
                flag_stream.wait_event(ag_ready)

            # Push local shard directly in 1 hop to both peers (k=0: +1, k=1: +2)
            # in piece-outer, step-inner order. With TP3 phase-lock enabled, each
            # sub-round waits for the destination's RX link to finish the previous
            # sub-round so asymmetric shards or rank skew cannot trigger 2-to-1
            # PCIe RX incast. When sym_ag_fast_mode in (1, 3) and all 3 ranks
            # transfer identical active_bytes, the all-peer entry handshake already
            # aligns symmetric sub-rounds without inter-step stalls.
            if getattr(self, "_use_ag_phase_lock", None) is not None:
                use_phase_lock = bool(self._use_ag_phase_lock)
            elif sym_skip_phase_lock:
                use_phase_lock = False
            else:
                use_phase_lock = True
            local_events = getattr(self, "_ag_local_events", None)
            if use_phase_lock:
                for p in range(pieces):
                    p_off, p_len = _piece_span(local_bytes, p, piece_bytes)
                    for k in range(steps):
                        dst_peer = (rank + 1 + k) % world
                        src_peer = (rank - 1 - k) % world
                        src_off, src_len = _piece_span(
                            active_bytes[src_peer], p, piece_bytes
                        )
                        fslot = slot_1hop(k, p)
                        ev_idx = k * pieces + p
                        ev = copied[ev_idx]
                        sent_ev = sent[ev_idx]
                        with torch.cuda.stream(copy_stream):
                            if p_len > 0:
                                if src_segments is not None:
                                    _emit_segmented_dma_copy(
                                        kernels.dma_copy,
                                        self._scratch_ptr(dst_peer, k) + p_off,
                                        src_segments,
                                        p_off,
                                        p_len,
                                    )
                                else:
                                    kernels.dma_copy(
                                        self._scratch_ptr(dst_peer, k) + p_off,
                                        in_base + p_off,
                                        p_len,
                                    )
                            if use_memop:
                                kernels.dma_copy(
                                    self._flag_ptr(dst_peer, fslot), const_one, 4
                                )
                                sent_ev.record(copy_stream)
                            else:
                                ev.record(copy_stream)
                        if not use_memop:
                            with torch.cuda.stream(flag_stream):
                                flag_stream.wait_event(ev)
                                kernels.dma_set_flag(
                                    self._flag_ptr(dst_peer, fslot),
                                    self._send_counter_ptr(fslot),
                                )
                                sent_ev.record(flag_stream)
                        main.wait_event(sent_ev)
                        self._wait_flags((fslot,), use_memop)
                        lev = (
                            local_events[k * MAX_PIECES + p]
                            if local_events is not None
                            else add_done[p]
                        )
                        lev.record(main)
                        if src_len > 0:
                            with torch.cuda.stream(local_stream):
                                local_stream.wait_event(lev)
                                local_copy(
                                    base + src_peer * shard_bytes + src_off,
                                    self._scratch_ptr(rank, k) + src_off,
                                    src_len,
                                )
                        if (k + 1 < steps) or (p + 1 < pieces):
                            self._tp3_phase_lock_step(
                                main=main,
                                copy_stream=copy_stream,
                                k=k,
                                p=p,
                                use_memop=use_memop,
                                const_one=const_one,
                            )
            else:
                for p in range(pieces):
                    p_off, p_len = _piece_span(local_bytes, p, piece_bytes)
                    for k in range(steps):
                        dst_peer = (rank + 1 + k) % world
                        fslot = slot_1hop(k, p)
                        ev_idx = k * pieces + p
                        ev = copied[ev_idx]
                        sent_ev = sent[ev_idx]
                        with torch.cuda.stream(copy_stream):
                            if p_len > 0:
                                if src_segments is not None:
                                    _emit_segmented_dma_copy(
                                        kernels.dma_copy,
                                        self._scratch_ptr(dst_peer, k) + p_off,
                                        src_segments,
                                        p_off,
                                        p_len,
                                    )
                                else:
                                    kernels.dma_copy(
                                        self._scratch_ptr(dst_peer, k) + p_off,
                                        in_base + p_off,
                                        p_len,
                                    )
                            if use_memop:
                                kernels.dma_copy(
                                    self._flag_ptr(dst_peer, fslot), const_one, 4
                                )
                                sent_ev.record(copy_stream)
                            else:
                                ev.record(copy_stream)
                        if not use_memop:
                            with torch.cuda.stream(flag_stream):
                                flag_stream.wait_event(ev)
                                kernels.dma_set_flag(
                                    self._flag_ptr(dst_peer, fslot),
                                    self._send_counter_ptr(fslot),
                                )
                                sent_ev.record(flag_stream)

                for p in range(pieces):
                    for k in range(steps):
                        src_peer = (rank - 1 - k) % world
                        src_bytes = active_bytes[src_peer]
                        p_off, p_len = _piece_span(src_bytes, p, piece_bytes)
                        fslot = slot_1hop(k, p)
                        main.wait_event(sent[k * pieces + p])
                        self._wait_flags((fslot,), use_memop)
                        lev = (
                            local_events[k * MAX_PIECES + p]
                            if local_events is not None
                            else add_done[p]
                        )
                        lev.record(main)
                        if p_len > 0:
                            with torch.cuda.stream(local_stream):
                                local_stream.wait_event(lev)
                                local_copy(
                                    base + src_peer * shard_bytes + p_off,
                                    self._scratch_ptr(rank, k) + p_off,
                                    p_len,
                                )

            # All-peer exit barrier guarantees both peers finished reading their
            # scratch slots and resetting data flags before any rank enters a
            # subsequent collective or graph replay.
            main.wait_stream(copy_stream)
            main.wait_stream(local_stream)
            if use_memop:
                kernels.dma_memop_barrier_sys()
                for k in range(steps):
                    src_peer = (rank - 1 - k) % world
                    dslot = _MEMOP_DONE_TP4_FLAG_BASE + 2 + k
                    kernels.dma_copy(self._flag_ptr(src_peer, dslot), const_one, 4)
                kernels.dma_memop_wait_reset(
                    [
                        self._flag_ptr(rank, _MEMOP_DONE_TP4_FLAG_BASE + 2 + k)
                        for k in range(steps)
                    ]
                )
            else:
                main.wait_stream(flag_stream)
                for k in range(steps):
                    src_peer = (rank - 1 - k) % world
                    dslot = _A2A_DONE_FLAG_BASE + k
                    kernels.dma_set_flag(
                        self._flag_ptr(src_peer, dslot),
                        self._send_counter_ptr(dslot),
                    )
                for k in range(steps):
                    dslot = _A2A_DONE_FLAG_BASE + k
                    kernels.dma_wait_flag(
                        self._flag_ptr(rank, dslot),
                        self._wait_counter_ptr(dslot),
                    )
            return out

        copy_stream.wait_event(self._input_ready)
        if not use_memop:
            flag_stream.wait_event(self._input_ready)

        for k in range(steps):
            send_chunk = (rank - k) % world
            recv_chunk = (rank - k - 1) % world
            send_chunk_bytes = active_bytes[send_chunk]
            recv_chunk_bytes = active_bytes[recv_chunk]
            for p in range(pieces):
                _, send_len = _piece_span(send_chunk_bytes, p, piece_bytes)
                _, recv_len = _piece_span(recv_chunk_bytes, p, piece_bytes)
                send_src = in_piece_ptr(p) if k == 0 else scratch_piece(rank, k - 1, p)
                send_dst = scratch_piece(nxt, k, p)
                s_idx = slot(k, p)
                with torch.cuda.stream(copy_stream):
                    if k > 0:
                        copy_stream.wait_event(add_done[p])
                    if send_len > 0:
                        if k == 0 and src_segments is not None:
                            _emit_segmented_dma_copy(
                                kernels.dma_copy,
                                send_dst,
                                src_segments,
                                p * piece_bytes,
                                send_len,
                            )
                        else:
                            kernels.dma_copy(send_dst, send_src, send_len)
                    if use_memop:
                        kernels.dma_copy(self._flag_ptr(nxt, s_idx), const_one, 4)
                        sent[s_idx].record(copy_stream)
                    else:
                        copied[s_idx].record(copy_stream)
                if not use_memop:
                    with torch.cuda.stream(flag_stream):
                        flag_stream.wait_event(copied[s_idx])
                        kernels.dma_set_flag(
                            self._flag_ptr(nxt, s_idx),
                            self._send_counter_ptr(s_idx),
                        )
                        sent[s_idx].record(flag_stream)
                main.wait_event(sent[s_idx])
                self._wait_flags((s_idx,), use_memop)
                # Forwarding reads the received scratch piece verbatim, so hop k + 1
                # depends only on the receive flag, not on local D2D output placement.
                add_done[p].record(main)
                if recv_len > 0:
                    with torch.cuda.stream(local_stream):
                        local_stream.wait_event(add_done[p])
                        local_copy(
                            piece_ptr(recv_chunk, p),
                            scratch_piece(rank, k, p),
                            recv_len,
                        )

        self._finish_done_barrier(
            main, use_memop=use_memop, extra_streams=(local_stream,)
        )
        return out

    def _run_prepared_all_gather_to_scratch(
        self,
        inp: Optional[torch.Tensor],
        *,
        state,
        shard_bytes_per_rank: Optional[Sequence[int]] = None,
        segments: Optional[Sequence[torch.Tensor]] = None,
        shard_shape: Optional[Sequence[int]] = None,
        dtype: Optional[torch.dtype] = None,
        local_view: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, ...]:
        state.require_runtime(self)
        torch.cuda.set_device(self.device)
        if self.world_size == 16:
            raise NotImplementedError(
                "all_gather_to_scratch is not supported on 4x4 TP=16 DMA channels"
            )
        if inp is not None:
            if not self.should_all_gather(inp):
                raise ValueError(
                    "input does not satisfy ring allgather requirements "
                    f"(shape={tuple(inp.shape)}, dtype={inp.dtype}, device={inp.device})"
                )
            shape = tuple(inp.shape)
            resolved_dtype = inp.dtype
            elem = inp.element_size()
            shard_elems = inp.numel()
            in_base = inp.data_ptr()
            resolved_local_view = inp if local_view is None else local_view
        else:
            if segments is None or shard_shape is None or dtype is None:
                raise ValueError(
                    "segmented all_gather_to_scratch without inp requires segments, shard_shape, and dtype"
                )
            if self._closed or dtype not in SUPPORTED_DTYPES:
                raise ValueError(
                    f"unsupported DMA all_gather dtype={dtype} (closed={self._closed})"
                )
            shape = tuple(int(d) for d in shard_shape)
            shard_elems = 1
            for d in shape:
                if d < 0:
                    raise ValueError(f"invalid shard_shape={shape}")
                shard_elems *= d
            resolved_dtype = dtype
            elem = int(torch.empty((), dtype=dtype).element_size())
            if shard_elems <= 0 or shard_elems % 8 != 0:
                raise ValueError(
                    f"shard_shape={shape} numel={shard_elems} must be positive and divisible by 8"
                )
            if shard_elems * elem > self.shard_capacity:
                raise ValueError(
                    f"shard bytes ({shard_elems * elem}) exceeds channel shard_capacity ({self.shard_capacity})"
                )
            in_base = 0
            resolved_local_view = local_view
        kernels = self._kernels
        world = self.world_size
        rank = self.rank
        nxt = (rank + 1) % world
        shard_bytes = shard_elems * elem
        active_bytes = _normalize_shard_bytes_per_rank(
            shard_bytes_per_rank, world_size=world, shard_bytes=shard_bytes
        )
        local_bytes = active_bytes[rank]
        src_segments = _normalize_source_segments(
            segments,
            device=self.device,
            local_bytes=local_bytes,
            shard_bytes=shard_bytes,
        )
        if inp is None and resolved_local_view is None:
            resolved_local_view = tuple(segments)[0]
        pieces = self._pick_ag_pieces(shard_elems, shard_bytes)
        piece_elems = shard_elems // pieces
        piece_bytes = piece_elems * elem
        steps = world - 1

        main = torch.cuda.current_stream(self.device)
        copy_stream = self._copy_stream
        flag_stream = self._flag_stream
        add_done = self._piece_events
        copied = self._copied_events
        sent = self._sent_events

        def in_piece_ptr(piece: int) -> int:
            return in_base + piece * piece_bytes

        def scratch_piece(owner: int, step: int, piece: int) -> int:
            return self._scratch_ptr(owner, step) + piece * piece_bytes

        def slot(step: int, piece: int) -> int:
            return step * pieces + piece

        use_memop = getattr(self, "_use_memop_sync", False)
        const_one = self._const_one.data_ptr() if use_memop else 0
        use_1hop = self._resolve_ag_1hop(active_bytes)
        self._check_no_pending_ring_ag_scratch("all_gather_to_scratch")
        if not use_1hop:
            self._begin_done_barrier(use_memop=use_memop)
            self._ring_ag_scratch_pending = True
        self._last_ag_scratch_1hop = use_1hop
        self._input_ready.record(main)

        if use_1hop:
            ag_ready = getattr(self, "_ag_ready", self._input_ready)

            def slot_1hop(step: int, piece: int) -> int:
                return (
                    step * pieces + piece
                    if use_memop
                    else _A2A_DATA_FLAG_BASE + step * MAX_PIECES + piece
                )

            if use_memop:
                kernels.dma_memop_barrier_sys()
                for k in range(steps):
                    src_peer = (rank - 1 - k) % world
                    rslot = _MEMOP_DONE_TP4_FLAG_BASE + k
                    kernels.dma_copy(self._flag_ptr(src_peer, rslot), const_one, 4)
                kernels.dma_memop_wait_reset(
                    [
                        self._flag_ptr(rank, _MEMOP_DONE_TP4_FLAG_BASE + k)
                        for k in range(steps)
                    ]
                )
            else:
                for k in range(steps):
                    src_peer = (rank - 1 - k) % world
                    rslot = _A2A_READY_FLAG_BASE + k
                    kernels.dma_set_flag(
                        self._flag_ptr(src_peer, rslot),
                        self._send_counter_ptr(rslot),
                    )
                for k in range(steps):
                    rslot = _A2A_READY_FLAG_BASE + k
                    kernels.dma_wait_flag(
                        self._flag_ptr(rank, rslot),
                        self._wait_counter_ptr(rslot),
                    )

            ag_ready.record(main)
            copy_stream.wait_event(ag_ready)
            if not use_memop:
                flag_stream.wait_event(ag_ready)

            # Piece-outer, step-inner ordering with conflict-free TP3 sub-round
            # phase locking prevents asymmetric shards from jumping ahead into
            # 2->1 while 0->1 is still in flight. When sym_ag_fast_mode in (1, 3)
            # and active_bytes are identical across all 3 ranks, the all-peer
            # entry barrier aligns symmetric transfers cleanly.
            sym_ag_mode_scratch = int(getattr(self, "_use_sym_ag_fast", 1))
            sym_skip_phase_lock_scratch = (
                sym_ag_mode_scratch in (1, 3)
                and active_bytes[0] == active_bytes[1] == active_bytes[2]
            )
            if getattr(self, "_use_ag_phase_lock", None) is not None:
                use_phase_lock = bool(self._use_ag_phase_lock)
            elif sym_skip_phase_lock_scratch:
                use_phase_lock = False
            else:
                use_phase_lock = True
            if use_phase_lock:
                for p in range(pieces):
                    p_off, p_len = _piece_span(local_bytes, p, piece_bytes)
                    for k in range(steps):
                        dst_peer = (rank + 1 + k) % world
                        fslot = slot_1hop(k, p)
                        ev_idx = k * pieces + p
                        ev = copied[ev_idx]
                        sent_ev = sent[ev_idx]
                        with torch.cuda.stream(copy_stream):
                            if p_len > 0:
                                if src_segments is not None:
                                    _emit_segmented_dma_copy(
                                        kernels.dma_copy,
                                        self._scratch_ptr(dst_peer, k) + p_off,
                                        src_segments,
                                        p_off,
                                        p_len,
                                    )
                                else:
                                    kernels.dma_copy(
                                        self._scratch_ptr(dst_peer, k) + p_off,
                                        in_base + p_off,
                                        p_len,
                                    )
                            if use_memop:
                                kernels.dma_copy(
                                    self._flag_ptr(dst_peer, fslot), const_one, 4
                                )
                                sent_ev.record(copy_stream)
                            else:
                                ev.record(copy_stream)
                        if not use_memop:
                            with torch.cuda.stream(flag_stream):
                                flag_stream.wait_event(ev)
                                kernels.dma_set_flag(
                                    self._flag_ptr(dst_peer, fslot),
                                    self._send_counter_ptr(fslot),
                                )
                                sent_ev.record(flag_stream)
                        main.wait_event(sent_ev)
                        self._wait_flags((fslot,), use_memop)
                        if (k + 1 < steps) or (p + 1 < pieces):
                            self._tp3_phase_lock_step(
                                main=main,
                                copy_stream=copy_stream,
                                k=k,
                                p=p,
                                use_memop=use_memop,
                                const_one=const_one,
                            )
            else:
                for p in range(pieces):
                    p_off, p_len = _piece_span(local_bytes, p, piece_bytes)
                    for k in range(steps):
                        dst_peer = (rank + 1 + k) % world
                        fslot = slot_1hop(k, p)
                        ev_idx = k * pieces + p
                        ev = copied[ev_idx]
                        sent_ev = sent[ev_idx]
                        with torch.cuda.stream(copy_stream):
                            if p_len > 0:
                                if src_segments is not None:
                                    _emit_segmented_dma_copy(
                                        kernels.dma_copy,
                                        self._scratch_ptr(dst_peer, k) + p_off,
                                        src_segments,
                                        p_off,
                                        p_len,
                                    )
                                else:
                                    kernels.dma_copy(
                                        self._scratch_ptr(dst_peer, k) + p_off,
                                        in_base + p_off,
                                        p_len,
                                    )
                            if use_memop:
                                kernels.dma_copy(
                                    self._flag_ptr(dst_peer, fslot), const_one, 4
                                )
                                sent_ev.record(copy_stream)
                            else:
                                ev.record(copy_stream)
                        if not use_memop:
                            with torch.cuda.stream(flag_stream):
                                flag_stream.wait_event(ev)
                                kernels.dma_set_flag(
                                    self._flag_ptr(dst_peer, fslot),
                                    self._send_counter_ptr(fslot),
                                )
                                sent_ev.record(flag_stream)

                for p in range(pieces):
                    for k in range(steps):
                        main.wait_event(sent[k * pieces + p])
                        self._wait_flags((slot_1hop(k, p),), use_memop)

            main.wait_stream(copy_stream)
            if not use_memop:
                main.wait_stream(flag_stream)
        else:
            copy_stream.wait_event(self._input_ready)
            if not use_memop:
                flag_stream.wait_event(self._input_ready)

            for k in range(steps):
                send_chunk = (rank - k) % world
                send_chunk_bytes = active_bytes[send_chunk]
                for p in range(pieces):
                    _, send_len = _piece_span(send_chunk_bytes, p, piece_bytes)
                    send_src = (
                        in_piece_ptr(p) if k == 0 else scratch_piece(rank, k - 1, p)
                    )
                    send_dst = scratch_piece(nxt, k, p)
                    s_idx = slot(k, p)
                    with torch.cuda.stream(copy_stream):
                        if k > 0:
                            copy_stream.wait_event(add_done[p])
                        if send_len > 0:
                            if k == 0 and src_segments is not None:
                                _emit_segmented_dma_copy(
                                    kernels.dma_copy,
                                    send_dst,
                                    src_segments,
                                    p * piece_bytes,
                                    send_len,
                                )
                            else:
                                kernels.dma_copy(send_dst, send_src, send_len)
                        if use_memop:
                            kernels.dma_copy(self._flag_ptr(nxt, s_idx), const_one, 4)
                            sent[s_idx].record(copy_stream)
                        else:
                            copied[s_idx].record(copy_stream)
                    if not use_memop:
                        with torch.cuda.stream(flag_stream):
                            flag_stream.wait_event(copied[s_idx])
                            kernels.dma_set_flag(
                                self._flag_ptr(nxt, s_idx),
                                self._send_counter_ptr(s_idx),
                            )
                            sent[s_idx].record(flag_stream)
                    main.wait_event(sent[s_idx])
                    self._wait_flags((s_idx,), use_memop)
                    add_done[p].record(main)

            main.wait_stream(copy_stream)
            if not use_memop:
                main.wait_stream(flag_stream)

        rank_views: list[torch.Tensor | None] = [None] * world
        rank_views[rank] = resolved_local_view
        for k in range(steps):
            src_peer = (rank - 1 - k) % world
            rank_views[src_peer] = self._scratch_tensor_view(k, shape, resolved_dtype)
        return tuple(v for v in rank_views if v is not None)

    def _release_prepared_all_gather_scratch(self, *, state) -> None:
        state.require_runtime(self)
        torch.cuda.set_device(self.device)
        kernels = self._kernels
        world = self.world_size
        rank = self.rank
        steps = world - 1
        main = torch.cuda.current_stream(self.device)
        use_memop = getattr(self, "_use_memop_sync", False)
        const_one = self._const_one.data_ptr() if use_memop else 0
        last_1hop = getattr(self, "_last_ag_scratch_1hop", None)
        if last_1hop is not None:
            use_1hop = world == 3 and bool(last_1hop)
        else:
            ag_pref = getattr(self, "_use_ag_1hop", None)
            use_1hop = world == 3 and (
                bool(ag_pref)
                if ag_pref is not None
                else not getattr(self, "all_reduce_capable", True)
            )
        if use_1hop:
            if use_memop:
                kernels.dma_memop_barrier_sys()
                for k in range(steps):
                    src_peer = (rank - 1 - k) % world
                    dslot = _MEMOP_DONE_TP4_FLAG_BASE + 2 + k
                    kernels.dma_copy(self._flag_ptr(src_peer, dslot), const_one, 4)
                kernels.dma_memop_wait_reset(
                    [
                        self._flag_ptr(rank, _MEMOP_DONE_TP4_FLAG_BASE + 2 + k)
                        for k in range(steps)
                    ]
                )
            else:
                for k in range(steps):
                    src_peer = (rank - 1 - k) % world
                    dslot = _A2A_DONE_FLAG_BASE + k
                    kernels.dma_set_flag(
                        self._flag_ptr(src_peer, dslot),
                        self._send_counter_ptr(dslot),
                    )
                for k in range(steps):
                    dslot = _A2A_DONE_FLAG_BASE + k
                    kernels.dma_wait_flag(
                        self._flag_ptr(rank, dslot),
                        self._wait_counter_ptr(dslot),
                    )
            return
        if not getattr(self, "_ring_ag_scratch_pending", False):
            raise RuntimeError(
                "release_all_gather_scratch() called without an active ring "
                "all_gather_to_scratch/all_gather_segments_to_scratch"
            )
        self._finish_done_barrier(main, use_memop=use_memop)
        self._ring_ag_scratch_pending = False

    def _run_prepared_reduce_scatter(
        self,
        inp: torch.Tensor,
        *,
        out: Optional[torch.Tensor],
        state,
        piece_slice: Optional[tuple[int, int]] = None,
        p2p_done_event: Optional[torch.cuda.Event] = None,
    ) -> torch.Tensor:
        state.require_runtime(self)
        torch.cuda.set_device(self.device)
        if not self.should_reduce_scatter(inp):
            raise ValueError(
                "input does not satisfy ring reduce_scatter requirements "
                f"(shape={tuple(inp.shape)}, dtype={inp.dtype}, device={inp.device})"
            )
        expected_shape = (inp.shape[0] // self.world_size, *inp.shape[1:])
        if (
            out is None
            or tuple(out.shape) != expected_shape
            or out.dtype != inp.dtype
            or out.device != self.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"DMA reduce_scatter output must be contiguous {expected_shape} {inp.dtype} on {self.device}"
            )
        in_ptr = inp.data_ptr()
        out_ptr = out.data_ptr()
        in_bytes = inp.numel() * inp.element_size()
        out_bytes = out.numel() * out.element_size()
        if in_ptr < out_ptr + out_bytes and out_ptr < in_ptr + in_bytes:
            raise ValueError(
                "DMA reduce_scatter requires disjoint input and output storage"
            )
        if self.world_size == 16:
            if piece_slice is not None or p2p_done_event is not None:
                raise ValueError(
                    "4x4 TP=16 DMA reduce_scatter does not support piece_slice "
                    "or p2p_done_event"
                )
            return self._run_prepared_reduce_scatter_4x4(inp, out=out)
        kernels = self._kernels
        world = self.world_size
        rank = self.rank
        nxt = (rank + 1) % world
        dtype_code = SUPPORTED_DTYPES[inp.dtype]
        elem = inp.element_size()
        shard_elems = inp.numel() // world
        shard_bytes = shard_elems * elem
        pieces = self._pick_pieces(shard_elems, shard_bytes)
        p_start, p_end, pieces = _normalize_piece_slice(
            piece_slice, shard_bytes=shard_bytes, pieces=pieces
        )
        piece_elems = shard_elems // pieces
        piece_bytes = piece_elems * elem
        steps = world - 1

        in_base = in_ptr
        out_base = out_ptr
        main = torch.cuda.current_stream(self.device)
        copy_stream = self._copy_stream
        flag_stream = self._flag_stream
        add_done = self._piece_events
        copied = self._copied_events
        sent = self._sent_events

        def in_piece_ptr(chunk: int, piece: int) -> int:
            return in_base + chunk * shard_bytes + piece * piece_bytes

        def out_piece_ptr(piece: int) -> int:
            return out_base + piece * piece_bytes

        def recv_scratch_piece(owner: int, step: int, piece: int) -> int:
            return self._scratch_ptr(owner, step) + piece * piece_bytes

        def accum_scratch_piece(owner: int, step: int, piece: int) -> int:
            # Slots [0 .. world - 2] receive peer payloads; slots
            # [world - 1 .. 2 * world - 4] hold intermediate partial sums when world > 2.
            return self._scratch_ptr(owner, (world - 1) + step) + piece * piece_bytes

        def slot(step: int, piece: int) -> int:
            return step * pieces + piece

        use_memop = getattr(self, "_use_memop_sync", False)
        const_one = self._const_one.data_ptr() if use_memop else 0
        use_1hop = self._resolve_rs_1hop(p2p_done_event=p2p_done_event)
        if (
            not use_1hop
            and world > 2
            and getattr(self, "_scratch_slots", 2 * (world - 1)) < 2 * world - 3
        ):
            raise ValueError(
                "ring reduce_scatter for world_size > 2 requires at least "
                f"{2 * world - 3} scratch slots (got {self._scratch_slots}); "
                "enable use_rs_1hop=True or allocate with all_reduce_capable=True"
            )
        self._check_no_pending_ring_ag_scratch("reduce_scatter")
        if not use_1hop:
            self._begin_done_barrier(use_memop=use_memop)
        self._input_ready.record(main)

        if use_1hop:
            rs_ready = getattr(self, "_ag_ready", self._input_ready)

            def slot_1hop(step: int, piece: int) -> int:
                return (
                    step * pieces + piece
                    if use_memop
                    else _A2A_DATA_FLAG_BASE + step * MAX_PIECES + piece
                )

            # All-peer entry handshake protects peer scratch/flags from any
            # preceding ring collective (which only synchronizes ring neighbors)
            # before any rank overwrites peer scratch slots 0..1.
            if use_memop:
                kernels.dma_memop_barrier_sys()
                for k in range(steps):
                    src_peer = (rank - 1 - k) % world
                    rslot = _MEMOP_DONE_TP4_FLAG_BASE + k
                    kernels.dma_copy(self._flag_ptr(src_peer, rslot), const_one, 4)
                kernels.dma_memop_wait_reset(
                    [
                        self._flag_ptr(rank, _MEMOP_DONE_TP4_FLAG_BASE + k)
                        for k in range(steps)
                    ]
                )
            else:
                for k in range(steps):
                    src_peer = (rank - 1 - k) % world
                    rslot = _A2A_READY_FLAG_BASE + k
                    kernels.dma_set_flag(
                        self._flag_ptr(src_peer, rslot),
                        self._send_counter_ptr(rslot),
                    )
                for k in range(steps):
                    rslot = _A2A_READY_FLAG_BASE + k
                    kernels.dma_wait_flag(
                        self._flag_ptr(rank, rslot),
                        self._wait_counter_ptr(rslot),
                    )

            rs_ready.record(main)
            copy_stream.wait_event(rs_ready)
            if not use_memop:
                flag_stream.wait_event(rs_ready)

            # Push each peer's shard directly in 1 hop (k=0: +1, k=1: +2) using
            # disjoint permutations per step, reading inp directly with zero
            # store-and-forward wait or intermediate accum_scratch writes.
            use_p2p_done = (
                getattr(self, "_use_rs_p2p_done", True) or p2p_done_event is not None
            )
            if use_p2p_done:
                for p in range(p_start, p_end):
                    for k in range(steps):
                        dst_peer = (rank + 1 + k) % world
                        fslot = slot_1hop(k, p)
                        ev_idx = k * pieces + p
                        ev = copied[ev_idx]
                        sent_ev = sent[ev_idx]
                        with torch.cuda.stream(copy_stream):
                            kernels.dma_copy(
                                recv_scratch_piece(dst_peer, k, p),
                                in_piece_ptr(dst_peer, p),
                                piece_bytes,
                            )
                            if use_memop:
                                kernels.dma_copy(
                                    self._flag_ptr(dst_peer, fslot), const_one, 4
                                )
                                sent_ev.record(copy_stream)
                            else:
                                ev.record(copy_stream)
                        if not use_memop:
                            with torch.cuda.stream(flag_stream):
                                flag_stream.wait_event(ev)
                                kernels.dma_set_flag(
                                    self._flag_ptr(dst_peer, fslot),
                                    self._send_counter_ptr(fslot),
                                )
                                sent_ev.record(flag_stream)
                for p in range(p_start, p_end):
                    main.wait_event(sent[0 * pieces + p])
                    main.wait_event(sent[1 * pieces + p])
                    self._wait_flags((slot_1hop(0, p), slot_1hop(1, p)), use_memop)
                main.wait_stream(copy_stream)
                # All outgoing and incoming PCIe P2P transfers are now complete:
                # record p2p_done_event BEFORE dma_add3 so downstream PCIe consumers
                # (e.g. Engram H2D lookup) start immediately without stalling on SM add3,
                # and launch dma_add3 on high-priority flag_stream to preempt W4A8 MoE.
                rs_p2p_ev = getattr(self, "_p2p_done_event", None)
                if rs_p2p_ev is not None:
                    rs_p2p_ev.record(main)
                if p2p_done_event is not None:
                    p2p_done_event.record(main)
                if rs_p2p_ev is not None:
                    flag_stream.wait_event(rs_p2p_ev)
                    with torch.cuda.stream(flag_stream):
                        for p in range(p_start, p_end):
                            own_ptr = in_piece_ptr(rank, p)
                            s0_ptr = recv_scratch_piece(rank, 0, p)
                            s1_ptr = recv_scratch_piece(rank, 1, p)
                            if rank == 0:
                                a_ptr, b_ptr, c_ptr = own_ptr, s1_ptr, s0_ptr
                            elif rank == 1:
                                a_ptr, b_ptr, c_ptr = s0_ptr, own_ptr, s1_ptr
                            else:
                                a_ptr, b_ptr, c_ptr = s1_ptr, s0_ptr, own_ptr
                            kernels.dma_add3(
                                out_piece_ptr(p),
                                a_ptr,
                                b_ptr,
                                c_ptr,
                                piece_elems,
                                dtype_code,
                            )
                    main.wait_stream(flag_stream)
                else:
                    for p in range(p_start, p_end):
                        own_ptr = in_piece_ptr(rank, p)
                        s0_ptr = recv_scratch_piece(rank, 0, p)
                        s1_ptr = recv_scratch_piece(rank, 1, p)
                        if rank == 0:
                            a_ptr, b_ptr, c_ptr = own_ptr, s1_ptr, s0_ptr
                        elif rank == 1:
                            a_ptr, b_ptr, c_ptr = s0_ptr, own_ptr, s1_ptr
                        else:
                            a_ptr, b_ptr, c_ptr = s1_ptr, s0_ptr, own_ptr
                        kernels.dma_add3(
                            out_piece_ptr(p),
                            a_ptr,
                            b_ptr,
                            c_ptr,
                            piece_elems,
                            dtype_code,
                        )
            else:
                for p in range(p_start, p_end):
                    for k in range(steps):
                        dst_peer = (rank + 1 + k) % world
                        fslot = slot_1hop(k, p)
                        ev_idx = k * pieces + p
                        ev = copied[ev_idx]
                        sent_ev = sent[ev_idx]
                        with torch.cuda.stream(copy_stream):
                            kernels.dma_copy(
                                recv_scratch_piece(dst_peer, k, p),
                                in_piece_ptr(dst_peer, p),
                                piece_bytes,
                            )
                            if use_memop:
                                kernels.dma_copy(
                                    self._flag_ptr(dst_peer, fslot), const_one, 4
                                )
                                sent_ev.record(copy_stream)
                            else:
                                ev.record(copy_stream)
                        if not use_memop:
                            with torch.cuda.stream(flag_stream):
                                flag_stream.wait_event(ev)
                                kernels.dma_set_flag(
                                    self._flag_ptr(dst_peer, fslot),
                                    self._send_counter_ptr(fslot),
                                )
                                sent_ev.record(flag_stream)

                    main.wait_event(sent[0 * pieces + p])
                    main.wait_event(sent[1 * pieces + p])
                    self._wait_flags((slot_1hop(0, p), slot_1hop(1, p)), use_memop)
                    # Reduce in canonical rank order (rank 0, rank 1, rank 2) in FP32
                    # with one final rounding: slot 0 holds (rank - 1) % 3 and slot 1
                    # holds (rank - 2) % 3.
                    own_ptr = in_piece_ptr(rank, p)
                    s0_ptr = recv_scratch_piece(rank, 0, p)
                    s1_ptr = recv_scratch_piece(rank, 1, p)
                    if rank == 0:
                        a_ptr, b_ptr, c_ptr = own_ptr, s1_ptr, s0_ptr
                    elif rank == 1:
                        a_ptr, b_ptr, c_ptr = s0_ptr, own_ptr, s1_ptr
                    else:
                        a_ptr, b_ptr, c_ptr = s1_ptr, s0_ptr, own_ptr
                    kernels.dma_add3(
                        out_piece_ptr(p),
                        a_ptr,
                        b_ptr,
                        c_ptr,
                        piece_elems,
                        dtype_code,
                    )
                rs_p2p_ev = getattr(self, "_p2p_done_event", None)
                if rs_p2p_ev is not None:
                    rs_p2p_ev.record(main)

            # All-peer exit barrier guarantees both peers finished reading their
            # scratch slots and resetting data flags before any rank enters a
            # subsequent collective or graph replay.
            main.wait_stream(copy_stream)
            if use_memop:
                kernels.dma_memop_barrier_sys()
                for k in range(steps):
                    src_peer = (rank - 1 - k) % world
                    dslot = _MEMOP_DONE_TP4_FLAG_BASE + 2 + k
                    kernels.dma_copy(self._flag_ptr(src_peer, dslot), const_one, 4)
                kernels.dma_memop_wait_reset(
                    [
                        self._flag_ptr(rank, _MEMOP_DONE_TP4_FLAG_BASE + 2 + k)
                        for k in range(steps)
                    ]
                )
            else:
                main.wait_stream(flag_stream)
                for k in range(steps):
                    src_peer = (rank - 1 - k) % world
                    dslot = _A2A_DONE_FLAG_BASE + k
                    kernels.dma_set_flag(
                        self._flag_ptr(src_peer, dslot),
                        self._send_counter_ptr(dslot),
                    )
                for k in range(steps):
                    dslot = _A2A_DONE_FLAG_BASE + k
                    kernels.dma_wait_flag(
                        self._flag_ptr(rank, dslot),
                        self._wait_counter_ptr(dslot),
                    )
            return out

        copy_stream.wait_event(self._input_ready)
        if not use_memop:
            flag_stream.wait_event(self._input_ready)

        for k in range(steps):
            # Offset starting chunk by -1 so the final hop (k = world - 2) reduces chunk rank.
            send_chunk = (rank - 1 - k) % world
            recv_chunk = (rank - 2 - k) % world
            final_step = k == steps - 1
            for p in range(p_start, p_end):
                send_src = (
                    in_piece_ptr(send_chunk, p)
                    if k == 0
                    else accum_scratch_piece(rank, k - 1, p)
                )
                send_dst = recv_scratch_piece(nxt, k, p)
                s_idx = slot(k, p)
                with torch.cuda.stream(copy_stream):
                    if k > 0:
                        copy_stream.wait_event(add_done[p])
                    kernels.dma_copy(send_dst, send_src, piece_bytes)
                    if use_memop:
                        kernels.dma_copy(self._flag_ptr(nxt, s_idx), const_one, 4)
                        sent[s_idx].record(copy_stream)
                    else:
                        copied[s_idx].record(copy_stream)
                if not use_memop:
                    with torch.cuda.stream(flag_stream):
                        flag_stream.wait_event(copied[s_idx])
                        kernels.dma_set_flag(
                            self._flag_ptr(nxt, s_idx),
                            self._send_counter_ptr(s_idx),
                        )
                        sent[s_idx].record(flag_stream)
                main.wait_event(sent[s_idx])
                self._wait_flags((s_idx,), use_memop)
                dst_ptr = (
                    out_piece_ptr(p) if final_step else accum_scratch_piece(rank, k, p)
                )
                kernels.dma_add(
                    dst_ptr,
                    in_piece_ptr(recv_chunk, p),
                    recv_scratch_piece(rank, k, p),
                    piece_elems,
                    dtype_code,
                )
                add_done[p].record(main)

        main.wait_stream(copy_stream)
        rs_p2p_ev = getattr(self, "_p2p_done_event", None)
        if rs_p2p_ev is not None:
            rs_p2p_ev.record(main)
        if p2p_done_event is not None:
            p2p_done_event.record(main)
        self._finish_done_barrier(main, use_memop=use_memop)
        return out

    def _run_prepared_all_to_all(
        self, inp: torch.Tensor, *, out: Optional[torch.Tensor], state
    ) -> torch.Tensor:
        state.require_runtime(self)
        torch.cuda.set_device(self.device)
        if not self.should_all_to_all(inp):
            raise ValueError(
                "input does not satisfy PCIe DMA all_to_all requirements "
                f"(shape={tuple(inp.shape)}, dtype={inp.dtype}, device={inp.device})"
            )
        if (
            out is None
            or out.shape != inp.shape
            or out.dtype != inp.dtype
            or out.device != self.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"DMA all_to_all output must be contiguous {tuple(inp.shape)} "
                f"{inp.dtype} on {self.device}"
            )
        in_base = inp.data_ptr()
        out_base = out.data_ptr()
        total_bytes = inp.numel() * inp.element_size()
        in_place = in_base == out_base
        if (
            not in_place
            and in_base < out_base + total_bytes
            and out_base < in_base + total_bytes
        ):
            raise ValueError(
                "DMA all_to_all requires disjoint or identical input and output storage"
            )
        self._check_no_pending_ring_ag_scratch("all_to_all")

        kernels = self._kernels
        world = self.world_size
        rank = self.rank
        steps = world - 1
        slice_bytes = total_bytes // world
        pieces = self._pick_a2a_pieces(slice_bytes)
        piece_bytes = slice_bytes // pieces

        main = torch.cuda.current_stream(self.device)
        copy_stream = self._copy_stream
        flag_stream = self._flag_stream
        copied = self._copied_events
        sent = self._sent_events

        use_memop = getattr(self, "_use_memop_sync", False)
        const_one = self._const_one.data_ptr() if use_memop else 0

        # Disjoint ready/done barrier slots in zero-SM stream-memop mode:
        # - For world <= 3 (steps <= 2), mirror 1-hop all_gather / reduce_scatter
        #   using _MEMOP_DONE_TP4_FLAG_BASE + step (ready) and + steps + step
        #   (done), staying disjoint from ring done (FLAG_SLOTS - 2) and data
        #   slots while matching the 1-hop TP3 layout (256..257 / 258..259).
        # - For world >= 4, use _A2A_READY_FLAG_BASE / _A2A_DONE_FLAG_BASE so
        #   all_to_all never collides with TP4's 12-slot _done_slot_tp4 ring
        #   barrier (256..267) and scales cleanly up to world=10.
        if use_memop and world <= 3:
            ready_base = _MEMOP_DONE_TP4_FLAG_BASE
            done_base = _MEMOP_DONE_TP4_FLAG_BASE + steps
        else:
            ready_base = _A2A_READY_FLAG_BASE
            done_base = _A2A_DONE_FLAG_BASE

        def data_slot(step: int, piece: int) -> int:
            return (
                step * pieces + piece
                if use_memop
                else _A2A_DATA_FLAG_BASE + step * MAX_PIECES + piece
            )

        # Entry handshake across every peer prevents overwriting peer scratch
        # slots still being read by a preceding ring collective or replay.
        # Use 0-SM Copy-Engine dma_copy by default so concurrent persistent
        # W4A8 Phase2 never starves all_to_all local/recv placement.
        use_dma_copy = getattr(self, "_use_a2a_dma_copy", True)
        a2a_local_copy = kernels.dma_copy if use_dma_copy else kernels.dma_sm_copy
        if use_memop:
            kernels.dma_memop_barrier_sys()
            for step in range(steps):
                src_peer = (rank - 1 - step) % world
                rslot = ready_base + step
                kernels.dma_copy(self._flag_ptr(src_peer, rslot), const_one, 4)
            if not in_place:
                a2a_local_copy(
                    out_base + rank * slice_bytes,
                    in_base + rank * slice_bytes,
                    slice_bytes,
                )
            kernels.dma_memop_wait_reset(
                [self._flag_ptr(rank, ready_base + step) for step in range(steps)]
            )
        else:
            for step in range(steps):
                src_peer = (rank - 1 - step) % world
                rslot = ready_base + step
                kernels.dma_set_flag(
                    self._flag_ptr(src_peer, rslot),
                    self._send_counter_ptr(rslot),
                )
            if not in_place:
                a2a_local_copy(
                    out_base + rank * slice_bytes,
                    in_base + rank * slice_bytes,
                    slice_bytes,
                )
            for step in range(steps):
                rslot = ready_base + step
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, rslot),
                    self._wait_counter_ptr(rslot),
                )

        self._input_ready.record(main)
        copy_stream.wait_event(self._input_ready)
        if not use_memop:
            flag_stream.wait_event(self._input_ready)

        for p in range(pieces):
            for step in range(steps):
                dst_peer = (rank + 1 + step) % world
                ev_idx = step * pieces + p
                ev = copied[ev_idx]
                sent_ev = sent[ev_idx]
                fslot = data_slot(step, p)
                with torch.cuda.stream(copy_stream):
                    kernels.dma_copy(
                        self._scratch_ptr(dst_peer, step) + p * piece_bytes,
                        in_base + dst_peer * slice_bytes + p * piece_bytes,
                        piece_bytes,
                    )
                    if use_memop:
                        kernels.dma_copy(self._flag_ptr(dst_peer, fslot), const_one, 4)
                        sent_ev.record(copy_stream)
                    else:
                        ev.record(copy_stream)
                if not use_memop:
                    with torch.cuda.stream(flag_stream):
                        flag_stream.wait_event(ev)
                        kernels.dma_set_flag(
                            self._flag_ptr(dst_peer, fslot),
                            self._send_counter_ptr(fslot),
                        )
                        sent_ev.record(flag_stream)

        if in_place:
            # All outgoing reads from inp must finish before main overwrites out.
            main.wait_stream(copy_stream)

        for p in range(pieces):
            for step in range(steps):
                src_peer = (rank - 1 - step) % world
                fslot = data_slot(step, p)
                main.wait_event(sent[step * pieces + p])
                self._wait_flags((fslot,), use_memop)
                a2a_local_copy(
                    out_base + src_peer * slice_bytes + p * piece_bytes,
                    self._scratch_ptr(rank, step) + p * piece_bytes,
                    piece_bytes,
                )

        main.wait_stream(copy_stream)
        if use_memop:
            kernels.dma_memop_barrier_sys()
            for step in range(steps):
                src_peer = (rank - 1 - step) % world
                dslot = done_base + step
                kernels.dma_copy(self._flag_ptr(src_peer, dslot), const_one, 4)
            kernels.dma_memop_wait_reset(
                [self._flag_ptr(rank, done_base + step) for step in range(steps)]
            )
        else:
            main.wait_stream(flag_stream)
            for step in range(steps):
                src_peer = (rank - 1 - step) % world
                dslot = done_base + step
                kernels.dma_set_flag(
                    self._flag_ptr(src_peer, dslot),
                    self._send_counter_ptr(dslot),
                )
            for step in range(steps):
                dslot = done_base + step
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, dslot),
                    self._wait_counter_ptr(dslot),
                )
        return out

    def _begin_4x4_handshake(self) -> None:
        kernels = self._kernels
        kernels.dma_wait_prev_flag(
            self._flag_ptr(self.rank, _DONE_INTRA_SLOT),
            self._wait_counter_ptr(_DONE_INTRA_SLOT),
        )
        kernels.dma_wait_prev_flag(
            self._flag_ptr(self.rank, _DONE_CROSS_SLOT),
            self._wait_counter_ptr(_DONE_CROSS_SLOT),
        )

    def _finish_4x4_handshake(self, main: torch.cuda.Stream) -> None:
        kernels = self._kernels
        main.wait_stream(self._copy_stream)
        main.wait_stream(self._flag_stream)
        kernels.dma_set_flag(
            self._flag_ptr(self._intra_prv, _DONE_INTRA_SLOT),
            self._send_counter_ptr(_DONE_INTRA_SLOT),
        )
        kernels.dma_set_flag(
            self._flag_ptr(self._cross_prv, _DONE_CROSS_SLOT),
            self._send_counter_ptr(_DONE_CROSS_SLOT),
        )

    def _run_prepared_reduce_scatter_4x4(
        self,
        inp: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        out_ptr_override: int | None = None,
    ) -> torch.Tensor | None:
        kernels = self._kernels
        rank = self.rank
        island, lane = self._island, self._lane
        intra_nxt = self._intra_nxt
        cross_nxt = self._cross_nxt
        dtype_code = SUPPORTED_DTYPES[inp.dtype]
        elem = inp.element_size()
        shard_elems = inp.numel() // 16
        shard_bytes = shard_elems * elem
        half_bytes = 2 * shard_bytes
        in_base = inp.data_ptr()
        out_base = out.data_ptr() if out_ptr_override is None else int(out_ptr_override)
        accum_a = self._local_accum.data_ptr()
        accum_b = accum_a + 4 * self.shard_capacity

        main = torch.cuda.current_stream(self.device)
        copy_stream = self._copy_stream
        flag_stream = self._flag_stream
        add_done = self._piece_events
        p2_add_done = self._p2_piece_events
        copied_intra = self._copied_intra
        copied_cross = self._copied_cross
        sent_intra = self._sent_intra
        sent_cross = self._sent_cross

        def in_shard_ptr(t_island: int, t_lane: int) -> int:
            return in_base + (4 * t_island + t_lane) * shard_bytes

        def p1_recv(owner: int, step: int) -> int:
            return self._scratch_base[owner] + step * 4 * self.shard_capacity

        def p2_recv(owner: int, step: int) -> int:
            return self._scratch_base[owner] + (12 + step) * self.shard_capacity

        self._begin_4x4_handshake()
        self._input_ready.record(main)
        copy_stream.wait_event(self._input_ready)
        flag_stream.wait_event(self._input_ready)

        # Phase 1: Intra-4 ring RS (3 hops x 4*S packed contiguously as 2 pieces of 2*S).
        for k in range(3):
            send_lane = (lane - 1 - k) % 4
            recv_lane = (lane - 2 - k) % 4
            dst_buf = accum_b if k == 1 else accum_a
            for p in range(2):
                slot = k * 2 + p
                t0, t1 = 2 * p, 2 * p + 1
                with torch.cuda.stream(copy_stream):
                    if k > 0:
                        copy_stream.wait_event(add_done[p])
                    if k == 0:
                        kernels.dma_copy(
                            p1_recv(intra_nxt, 0) + t0 * shard_bytes,
                            in_shard_ptr(t0, send_lane),
                            shard_bytes,
                        )
                        kernels.dma_copy(
                            p1_recv(intra_nxt, 0) + t1 * shard_bytes,
                            in_shard_ptr(t1, send_lane),
                            shard_bytes,
                        )
                    else:
                        src_buf = accum_a if k == 1 else accum_b
                        kernels.dma_copy(
                            p1_recv(intra_nxt, k) + p * half_bytes,
                            src_buf + p * half_bytes,
                            half_bytes,
                        )
                    copied_intra[slot].record(copy_stream)
                with torch.cuda.stream(flag_stream):
                    flag_stream.wait_event(copied_intra[slot])
                    kernels.dma_set_flag(
                        self._flag_ptr(intra_nxt, slot),
                        self._send_counter_ptr(slot),
                    )
                    sent_intra[slot].record(flag_stream)
                if k == 2:
                    # Wait for k=1 CE read of accum_a[p] before overwriting with intra_sum.
                    main.wait_event(copied_intra[2 + p])
                main.wait_event(sent_intra[slot])
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, slot),
                    self._wait_counter_ptr(slot),
                )
                kernels.dma_add(
                    dst_buf + t0 * shard_bytes,
                    in_shard_ptr(t0, recv_lane),
                    p1_recv(rank, k) + t0 * shard_bytes,
                    shard_elems,
                    dtype_code,
                )
                kernels.dma_add(
                    dst_buf + t1 * shard_bytes,
                    in_shard_ptr(t1, recv_lane),
                    p1_recv(rank, k) + t1 * shard_bytes,
                    shard_elems,
                    dtype_code,
                )
                add_done[p].record(main)

        # Ensure Phase 1 k=2 CE reads of accum_b have completed before Phase 2 reuses accum_b.
        main.wait_event(copied_intra[4])
        main.wait_event(copied_intra[5])

        # Phase 2: Cross-4 ring RS (3 hops x 1*S -> direct write into out on k=2).
        p2 = 2 if (shard_elems % 16 == 0 and shard_bytes >= (512 << 10)) else 1
        if (
            1 <= self._pieces_override <= 2
            and shard_elems % (self._pieces_override * 8) == 0
        ):
            p2 = self._pieces_override
        p2_elems = shard_elems // p2
        p2_bytes = p2_elems * elem
        cross_acc0 = accum_b
        cross_acc1 = accum_b + self.shard_capacity

        for k in range(3):
            send_island = (island - 1 - k) % 4
            recv_island = (island - 2 - k) % 4
            final_step = k == 2
            for p in range(p2):
                ev_idx = k * p2 + p
                slot = _CROSS_FLAG_BASE + ev_idx
                if k == 0:
                    send_src = accum_a + send_island * shard_bytes + p * p2_bytes
                elif k == 1:
                    send_src = cross_acc0 + p * p2_bytes
                else:
                    send_src = cross_acc1 + p * p2_bytes
                send_dst = p2_recv(cross_nxt, k) + p * p2_bytes
                with torch.cuda.stream(copy_stream):
                    if k == 0:
                        if p == 0:
                            copy_stream.wait_event(add_done[send_island // 2])
                    else:
                        copy_stream.wait_event(p2_add_done[p])
                    kernels.dma_copy(send_dst, send_src, p2_bytes)
                    copied_cross[ev_idx].record(copy_stream)
                with torch.cuda.stream(flag_stream):
                    flag_stream.wait_event(copied_cross[ev_idx])
                    kernels.dma_set_flag(
                        self._flag_ptr(cross_nxt, slot),
                        self._send_counter_ptr(slot),
                    )
                    sent_cross[ev_idx].record(flag_stream)
                dst_ptr = (
                    out_base + p * p2_bytes
                    if final_step
                    else (cross_acc0 if k == 0 else cross_acc1) + p * p2_bytes
                )
                main.wait_event(sent_cross[ev_idx])
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, slot),
                    self._wait_counter_ptr(slot),
                )
                kernels.dma_add(
                    dst_ptr,
                    accum_a + recv_island * shard_bytes + p * p2_bytes,
                    p2_recv(rank, k) + p * p2_bytes,
                    p2_elems,
                    dtype_code,
                )
                p2_add_done[p].record(main)

        self._finish_4x4_handshake(main)
        return out

    def _run_prepared_all_gather_4x4(
        self,
        inp: torch.Tensor | None,
        *,
        out: torch.Tensor,
        in_ptr_override: int | None = None,
        shard_elems_override: int | None = None,
        elem_size_override: int | None = None,
    ) -> torch.Tensor:
        kernels = self._kernels
        rank = self.rank
        island, lane = self._island, self._lane
        intra_nxt = self._intra_nxt
        cross_nxt = self._cross_nxt
        elem = (
            inp.element_size()
            if elem_size_override is None
            else int(elem_size_override)
        )
        shard_elems = (
            inp.numel() if shard_elems_override is None else int(shard_elems_override)
        )
        shard_bytes = shard_elems * elem
        half_bytes = 2 * shard_bytes
        in_base = inp.data_ptr() if in_ptr_override is None else int(in_ptr_override)
        out_base = out.data_ptr()

        main = torch.cuda.current_stream(self.device)
        copy_stream = self._copy_stream
        flag_stream = self._flag_stream
        p1_recv_done = self._p2_piece_events
        add_done = self._piece_events
        copied_cross = self._copied_cross
        copied_intra = self._copied_intra
        sent_cross = self._sent_cross
        sent_intra = self._sent_intra

        def out_shard_ptr(t_island: int, t_lane: int) -> int:
            return out_base + (4 * t_island + t_lane) * shard_bytes

        def p1_slot(owner: int, t_island: int) -> int:
            # Packed contiguously by shard_bytes within the first 4*shard_capacity region
            # so Phase 2 forwards [0..3] as two contiguous 2*shard_bytes pieces.
            return self._scratch_base[owner] + t_island * shard_bytes

        def p2_slot(owner: int, step: int) -> int:
            return self._scratch_base[owner] + (step + 1) * 4 * self.shard_capacity

        p1 = 2 if (shard_elems % 16 == 0 and shard_bytes >= (512 << 10)) else 1
        if (
            1 <= self._pieces_override <= 2
            and shard_elems % (self._pieces_override * 8) == 0
        ):
            p1 = self._pieces_override
        p1_elems = shard_elems // p1
        p1_bytes = p1_elems * elem

        self._begin_4x4_handshake()
        self._input_ready.record(main)
        copy_stream.wait_event(self._input_ready)
        flag_stream.wait_event(self._input_ready)

        # Copy own shard into p1_slot[island] and out[rank] on main while Phase 1 hop 0 runs.
        kernels.dma_sm_copy(p1_slot(rank, island), in_base, shard_bytes)
        kernels.dma_sm_copy(out_shard_ptr(island, lane), in_base, shard_bytes)

        # Phase 1: Cross-4 ring AG (3 hops x 1*S).
        for k in range(3):
            send_island = (island - k) % 4
            recv_island = (island - k - 1) % 4
            for p in range(p1):
                ev_idx = k * p1 + p
                slot = _CROSS_FLAG_BASE + ev_idx
                send_src = (
                    in_base if k == 0 else p1_slot(rank, send_island)
                ) + p * p1_bytes
                send_dst = p1_slot(cross_nxt, send_island) + p * p1_bytes
                with torch.cuda.stream(copy_stream):
                    if k > 0:
                        copy_stream.wait_event(p1_recv_done[p])
                    kernels.dma_copy(send_dst, send_src, p1_bytes)
                    copied_cross[ev_idx].record(copy_stream)
                with torch.cuda.stream(flag_stream):
                    flag_stream.wait_event(copied_cross[ev_idx])
                    kernels.dma_set_flag(
                        self._flag_ptr(cross_nxt, slot),
                        self._send_counter_ptr(slot),
                    )
                    sent_cross[ev_idx].record(flag_stream)
                main.wait_event(sent_cross[ev_idx])
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, slot),
                    self._wait_counter_ptr(slot),
                )
                # Publish readiness before local copy into out so next hop forwards immediately.
                p1_recv_done[p].record(main)
                kernels.dma_sm_copy(
                    out_shard_ptr(recv_island, lane) + p * p1_bytes,
                    p1_slot(rank, recv_island) + p * p1_bytes,
                    p1_bytes,
                )

        self._p1_done.record(main)

        # Phase 2: Intra-4 ring AG (3 hops x 4*S as 2 contiguous 2*S pieces).
        for k in range(3):
            recv_lane = (lane - k - 1) % 4
            for p in range(2):
                slot = k * 2 + p
                t0, t1 = 2 * p, 2 * p + 1
                send_src = (
                    p1_slot(rank, 0) if k == 0 else p2_slot(rank, k - 1)
                ) + p * half_bytes
                send_dst = p2_slot(intra_nxt, k) + p * half_bytes
                with torch.cuda.stream(copy_stream):
                    if k == 0:
                        if p == 0:
                            copy_stream.wait_event(self._p1_done)
                    else:
                        copy_stream.wait_event(add_done[p])
                    kernels.dma_copy(send_dst, send_src, half_bytes)
                    copied_intra[slot].record(copy_stream)
                with torch.cuda.stream(flag_stream):
                    flag_stream.wait_event(copied_intra[slot])
                    kernels.dma_set_flag(
                        self._flag_ptr(intra_nxt, slot),
                        self._send_counter_ptr(slot),
                    )
                    sent_intra[slot].record(flag_stream)
                main.wait_event(sent_intra[slot])
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, slot),
                    self._wait_counter_ptr(slot),
                )
                add_done[p].record(main)
                kernels.dma_sm_copy(
                    out_shard_ptr(t0, recv_lane),
                    p2_slot(rank, k) + t0 * shard_bytes,
                    shard_bytes,
                )
                kernels.dma_sm_copy(
                    out_shard_ptr(t1, recv_lane),
                    p2_slot(rank, k) + t1 * shard_bytes,
                    shard_bytes,
                )

        self._finish_4x4_handshake(main)
        return out

    def _run_prepared_all_reduce_4x4(
        self, inp: torch.Tensor, *, out: torch.Tensor
    ) -> torch.Tensor:
        # Slot 6 of _local_accum is unused by RS Phase 2 (which uses slots 0..5),
        # so RS writes the reduced shard there and AG gathers it into out cleanly.
        shard_ptr = self._local_accum.data_ptr() + 6 * self.shard_capacity
        self._run_prepared_reduce_scatter_4x4(inp, out_ptr_override=shard_ptr)
        self._run_prepared_all_gather_4x4(
            None,
            out=out,
            in_ptr_override=shard_ptr,
            shard_elems_override=inp.numel() // 16,
            elem_size_override=inp.element_size(),
        )
        return out

    def _prime_prepared(self, state) -> None:
        """Prime selected code using this channel's fixed IPC buffers only."""

        state.require_runtime(self)
        self._kernels.install(state.launchers)
        with torch.cuda.device(self.device):
            # Local probes must not overwrite an arriving peer flag or payload.
            # The final slot is beyond both transport layouts for supported worlds.
            slot = FLAG_SLOTS - 1
            flag = self._flag_ptr(self.rank, slot)
            # Load-bearing 2-publish balance: dma_wait_prev_flag consumes wait_c
            # (0 -> 1, expecting flag >= 0) and dma_wait_flag below consumes wait_c
            # (1 -> 2, expecting flag >= 2). Both dma_set_flag calls are required
            # so flag == send_c == wait_c stays in lockstep across repeat primes.
            self._kernels.dma_wait_prev_flag(flag, self._wait_counter_ptr(slot))
            self._kernels.dma_set_flag(flag, self._send_counter_ptr(slot))
            self._kernels.dma_set_flag(flag, self._send_counter_ptr(slot))
            use_memop = getattr(self, "_use_memop_sync", False)
            if use_memop:
                # Probe the 1 -> 0 stream-memop path on a dedicated word inside
                # the priming slot so repeat priming stays idempotent and does
                # not interfere with the monotonic SM counter at flag + 0.
                memop_flag = flag + 8
                self._kernels.dma_copy(memop_flag, self._const_one.data_ptr(), 4)
                self._kernels.dma_memop_wait_reset((memop_flag,))
                self._kernels.dma_memop_barrier_sys()
            self._kernels.dma_wait_flag(flag, self._wait_counter_ptr(slot))
            scratch = flag + 16
            self._kernels.dma_copy(scratch, scratch, 16)
            self._kernels.dma_sm_copy(scratch, scratch, 16)
            for dtype_code, elems in ((0, 8), (1, 8), (2, 4)):
                self._kernels.dma_add(scratch, scratch, scratch, elems, dtype_code)
                self._kernels.dma_add3(
                    scratch, scratch, scratch, scratch, elems, dtype_code
                )
                self._kernels.dma_set_flag(flag, self._send_counter_ptr(slot))
                self._kernels.dma_add(
                    scratch,
                    scratch,
                    scratch,
                    elems,
                    dtype_code,
                    wait=(
                        flag,
                        self._wait_counter_ptr(slot),
                        self._wait_done_ptr(slot),
                    ),
                )
            if self._fp8:
                if self._fp8_stage is None or self._fp8_stage.numel() < 512:
                    raise RuntimeError(
                        "compressed DMA stage buffer is too small to prime"
                    )
                codec = (
                    "i8"
                    if self._fp8.startswith("i8")
                    else "mx"
                    if self._fp8.startswith("mx")
                    else "e4m3"
                )
                stage = self._fp8_stage.data_ptr()
                source, payload, scales = stage, stage + 256, stage + 384
                self._kernels._quant(codec, source, payload, scales, FP8_QUANT_BLOCK)
                self._kernels._dequant_store(
                    codec, source, payload, scales, FP8_QUANT_BLOCK
                )
                self._kernels._dequant_add_quant(
                    codec,
                    source,
                    source,
                    payload,
                    scales,
                    payload,
                    scales,
                    FP8_QUANT_BLOCK,
                    False,
                )
                self._kernels._dequant_add_quant(
                    codec,
                    source,
                    source,
                    payload,
                    scales,
                    payload,
                    scales,
                    FP8_QUANT_BLOCK,
                    True,
                )
                if self._fp8 == "a2a" or self._fp8.endswith("a2a"):
                    sources = [payload] * (self.world_size - 1)
                    self._kernels._dequant_accum(
                        codec,
                        source,
                        source,
                        sources,
                        [scales] * len(sources),
                        FP8_QUANT_BLOCK,
                    )
            torch.cuda.current_stream(self.device).synchronize()

    def _pick_a2a_chunks(self, shard_elems: int) -> int:
        override = self._a2a_chunks_override
        candidates = (override,) if 1 <= override <= MAX_PIECES else (4, 3, 2)
        for chunks in candidates:
            if (
                shard_elems % (chunks * FP8_QUANT_BLOCK) == 0
                and shard_elems // chunks >= 384 << 10
            ):
                return chunks
        return 1

    def _all_reduce_fp8(
        self,
        inp: torch.Tensor,
        out: torch.Tensor,
        shard_elems: int,
        *,
        wire_codec: str = "e4m3",
    ) -> torch.Tensor:
        """Pipelined quantize-once compressed all-to-all.

        Slices are split into chunks; each chunk's quantize -> scatter ->
        fp32 dequant-accumulate -> quantize-once broadcast wave overlaps the
        next chunk's, with broadcast copies on their own CE stream so the
        two phases' wire time overlaps rather than queues.

        All-peer entry (ready) and exit (done) handshakes on the shared A2A
        barrier slots keep scratch buffers and monotonic flag slots race-free
        when interleaved on the same channel with ring collectives (whose
        neighbor-only exit handshake does not synchronize non-neighbor peers)
        or with differently chunked compressed all-reduce calls.
        """

        kernels = self._kernels
        if wire_codec == "i8":
            quantize = kernels.dma_quant_i8
            dequantize_accum = kernels.dma_dequant_accum_i8
            dequantize_store = kernels.dma_dequant_store_i8
        elif wire_codec == "mx":
            quantize = kernels.dma_quant_mx
            dequantize_accum = kernels.dma_dequant_accum_mx
            dequantize_store = kernels.dma_dequant_store_mx
        else:
            quantize = kernels.dma_quant
            dequantize_accum = kernels.dma_dequant_accum
            dequantize_store = kernels.dma_dequant_store
        world = self.world_size
        rank = self.rank
        shard_bytes = shard_elems * 2
        chunks = self._pick_a2a_chunks(shard_elems)
        chunk_elems = shard_elems // chunks
        chunk_bytes = chunk_elems * 2
        chunk_payload = chunk_elems
        chunk_slice = chunk_payload + chunk_elems // FP8_QUANT_BLOCK * 4
        in_base = inp.data_ptr()
        out_base = out.data_ptr()
        stage_base = self._fp8_stage.data_ptr()
        stride = self._fp8_stage_stride

        def stage_chunk(shard: int, c: int) -> int:
            return stage_base + shard * stride + c * chunk_slice

        def rs_chunk(owner: int, srcpos: int, c: int) -> int:
            return self._scratch_ptr(owner, srcpos) + c * chunk_slice

        def ag_chunk(owner: int, srcpos: int, c: int) -> int:
            return self._scratch_ptr(owner, (world - 1) + srcpos) + c * chunk_slice

        def rs_slot(srcpos: int, c: int) -> int:
            return srcpos * chunks + c

        def ag_slot(srcpos: int, c: int) -> int:
            return (world - 1) * chunks + srcpos * chunks + c

        main = torch.cuda.current_stream(self.device)
        copy_stream = self._copy_stream
        flag_stream = self._flag_stream
        ag_copy = self._ag_copy_stream
        ag_flag = self._ag_flag_stream
        copied = self._copied_events
        sent = self._sent_events
        half = len(copied) // 2
        peers = [(rank + 1 + i) % world for i in range(world - 1)]
        pos_at = [(rank - j - 1) % world for j in peers]
        steps = world - 1

        # Entry handshake across every peer prevents overwriting remote scratch
        # or flag slots still in use by a preceding collective on this channel
        # (e.g. ring all_gather's decoupled local_stream reads on a non-neighbor
        # rank, or a differently chunked collective). Uses the same all-peer
        # bijection as _run_prepared_all_to_all so monotonic counters stay in
        # lockstep across arbitrary call sequences, while overlapping chunk-0
        # quantization on main.
        for step in range(steps):
            src_peer = (rank - 1 - step) % world
            slot = _A2A_READY_FLAG_BASE + step
            kernels.dma_set_flag(
                self._flag_ptr(src_peer, slot),
                self._send_counter_ptr(slot),
            )
        # Quantize chunk 0 into local _fp8_stage while ready flags propagate;
        # later chunks remain pipelined behind chunk 0's scatter.
        for j in peers:
            quantize(
                in_base + j * shard_bytes,
                stage_chunk(j, 0),
                stage_chunk(j, 0) + chunk_payload,
                chunk_elems,
            )
        for step in range(steps):
            slot = _A2A_READY_FLAG_BASE + step
            kernels.dma_wait_flag(
                self._flag_ptr(rank, slot),
                self._wait_counter_ptr(slot),
            )
        self._a2a_qdone[0].record(main)
        for c in range(1, chunks):
            for j in peers:
                quantize(
                    in_base + j * shard_bytes + c * chunk_bytes,
                    stage_chunk(j, c),
                    stage_chunk(j, c) + chunk_payload,
                    chunk_elems,
                )
            self._a2a_qdone[c].record(main)

        # Scatter: reduce-scatter slices, chunk-pipelined.
        for c in range(chunks):
            with torch.cuda.stream(copy_stream):
                copy_stream.wait_event(self._a2a_qdone[c])
                for i, j in enumerate(peers):
                    kernels.dma_copy(
                        rs_chunk(j, pos_at[i], c), stage_chunk(j, c), chunk_slice
                    )
                    copied[i * chunks + c].record(copy_stream)
            with torch.cuda.stream(flag_stream):
                for i, j in enumerate(peers):
                    flag_stream.wait_event(copied[i * chunks + c])
                    slot = rs_slot(pos_at[i], c)
                    kernels.dma_set_flag(
                        self._flag_ptr(j, slot),
                        self._send_counter_ptr(slot),
                    )
                    sent[i * chunks + c].record(flag_stream)

        # Accumulate own shard chunk by chunk; broadcast each chunk as soon
        # as it is reduced and quantized (once).
        for c in range(chunks):
            for i in range(world - 1):
                slot = rs_slot(i, c)
                main.wait_event(sent[i * chunks + c])
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, slot),
                    self._wait_counter_ptr(slot),
                )
            payloads = [rs_chunk(rank, i, c) for i in range(world - 1)]
            scales = [ptr + chunk_payload for ptr in payloads]
            own = rank * shard_bytes + c * chunk_bytes
            dequantize_accum(
                out_base + own, in_base + own, payloads, scales, chunk_elems
            )
            quantize(
                out_base + own,
                stage_chunk(rank, c),
                stage_chunk(rank, c) + chunk_payload,
                chunk_elems,
            )
            # Publish the payload first so its CE broadcast can overlap the
            # local read-only materialization below.
            self._a2a_ownq[c].record(main)
            # Peers materialize this reduced shard from the broadcast FP8
            # payload.  The owner must do the same or every rank enters the
            # next TP layer with a different replicated activation.
            dequantize_store(
                out_base + own,
                stage_chunk(rank, c),
                stage_chunk(rank, c) + chunk_payload,
                chunk_elems,
            )
            with torch.cuda.stream(ag_copy):
                ag_copy.wait_event(self._a2a_ownq[c])
                for i, j in enumerate(peers):
                    kernels.dma_copy(
                        ag_chunk(j, pos_at[i], c), stage_chunk(rank, c), chunk_slice
                    )
                    copied[half + i * chunks + c].record(ag_copy)
            with torch.cuda.stream(ag_flag):
                for i, j in enumerate(peers):
                    ag_flag.wait_event(copied[half + i * chunks + c])
                    slot = ag_slot(pos_at[i], c)
                    kernels.dma_set_flag(
                        self._flag_ptr(j, slot),
                        self._send_counter_ptr(slot),
                    )
                    sent[half + i * chunks + c].record(ag_flag)

        # Place incoming reduced shards.
        for c in range(chunks):
            for i in range(world - 1):
                src = peers[i]
                slot = ag_slot(i, c)
                main.wait_event(sent[half + i * chunks + c])
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, slot),
                    self._wait_counter_ptr(slot),
                )
                payload = ag_chunk(rank, i, c)
                dequantize_store(
                    out_base + src * shard_bytes + c * chunk_bytes,
                    payload,
                    payload + chunk_payload,
                    chunk_elems,
                )
        main.wait_stream(copy_stream)
        main.wait_stream(flag_stream)
        main.wait_stream(ag_copy)
        main.wait_stream(ag_flag)
        # All-peer exit handshake guarantees every peer finished reading
        # ag_chunk scratch and waiting on ag_slot flags before any rank enters
        # a subsequent ring collective or differently chunked _all_reduce_fp8.
        for step in range(steps):
            src_peer = (rank - 1 - step) % world
            slot = _A2A_DONE_FLAG_BASE + step
            kernels.dma_set_flag(
                self._flag_ptr(src_peer, slot),
                self._send_counter_ptr(slot),
            )
        for step in range(steps):
            slot = _A2A_DONE_FLAG_BASE + step
            kernels.dma_wait_flag(
                self._flag_ptr(rank, slot),
                self._wait_counter_ptr(slot),
            )
        return out

    def _destroy_owned_streams(self) -> None:
        streams = getattr(self, "_owned_streams", None)
        self._copy_stream = None
        self._flag_stream = None
        self._ag_copy_stream = None
        self._ag_flag_stream = None
        if not streams:
            return
        self._owned_streams = []
        for stream in streams:
            with suppress(Exception):
                stream._b12x_release()

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        if getattr(self, "_capture_context_depth", 0) != 0:
            raise RuntimeError("cannot close PCIe DMA channel during capture")
        self._closed = True
        # Drain the main and four auxiliary streams before any rank unmaps a
        # peer allocation.  Every importer must unmap before its owner frees
        # the exported slab.
        torch.cuda.synchronize(self.device)
        self._eager_replays.clear()
        self._scratch_u8_views = ()
        dist.barrier(group=self.group)
        for ptr in self._slab.remote_ptrs:
            with suppress(Exception):
                self._ipc.cudaIpcCloseMemHandle(ptr)
        dist.barrier(group=self.group)
        with suppress(Exception):
            self._ipc.cudaFree(self._slab.local_ptr)
        self._destroy_owned_streams()
        dist.barrier(group=self.group)

    def __enter__(self) -> "PCIeDmaAllReduce":
        return self

    def __exit__(self, *_args) -> None:
        self.close()

    def __del__(self) -> None:
        # Distributed barriers are unsafe during asymmetric interpreter
        # teardown. Explicit/context-manager close owns coordinated IPC
        # release, while local unclosed raw CUDA stream handles can still be
        # released safely here (skipping while inside an active capture).
        if getattr(self, "_capture_context_depth", 0) != 0:
            return
        self._destroy_owned_streams()


__all__ = [
    "PCIE_DMA_A2A_SUPPORTS_MEMOP",
    "PCIE_DMA_A2A_SUPPORTS_SM_LOCAL_COPY",
    "PCIE_DMA_AG_SUPPORTS_1HOP",
    "PCIE_DMA_AG_SUPPORTS_ASYMMETRIC_SHARDS",
    "PCIE_DMA_AG_SUPPORTS_SCRATCH_VIEWS",
    "PCIE_DMA_AG_SUPPORTS_TO_DST",
    "PCIE_DMA_RS_SUPPORTS_1HOP",
    "PCIE_DMA_RS_SUPPORTS_PIECE_SLICE",
    "PCIE_DMA_SUPPORTS_PHASE_LOCK",
    "PCIE_DMA_SUPPORTS_RS_AG_SLOTS",
    "PCIeDmaAllReduce",
    "supports_segmented_all_gather",
]
