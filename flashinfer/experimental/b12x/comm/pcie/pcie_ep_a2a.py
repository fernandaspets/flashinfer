"""PCIe EP All-to-All runtime for DP-Attention + EP-MoE on SM120 multi-GPU boxes.

Provides ``PCIeEpAllToAll`` (exported as ``b12x.comm.pcie.EpAllToAll``):
- Zero-host-sync, 100% CUDA-graph-capturable token-deduplicated Dispatch and
  Combine over PCIe P2P BAR1 mapped IPC slabs (2 or 4 alternating banks).
- Two dispatch codecs: ``"mxfp8"`` (default; 5,312 B/tok @ H=5120, matching the
  block-32 E4M3+UE8M0 activation format of ``W4A8_MX`` MoE with zero
  re-quantization) and ``"bf16"`` (10,272 B/tok, lossless reference).
- Two combine codecs: ``"bf16"`` (default; 10,240 B/tok, lossless FP32
  accumulation) and ``"mxfp8"`` (opt-in; 5,280 B/tok).
- Split ``dispatch_start`` / ``dispatch_wait`` and ``combine_start`` /
  ``combine_wait`` entry points so callers can overlap PCIe transfers on an
  auxiliary stream with local compute on the main stream; cross-stream
  ``*_start`` -> ``*_wait`` handoffs on internal buffers are synchronized
  automatically via preallocated non-timing CUDA events.
- Includes ``ep_all_to_all_reference`` for exact multi-rank CPU/single-GPU
  correctness and wire-byte validation.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from threading import RLock
from typing import Optional

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import (
    cuda_stream_from_int_or_current,
    cuda_stream_to_int,
    current_cuda_stream,
    get_visible_sm_count,
    require_min_compute_sms,
)
from b12x._lib.utils.pointers import make_ptr
from cutlass.cutlass_dsl import (
    BFloat16,
    Float32,
    Int32,
    Int64,
    Uint8,
    Uint32,
)

from ._cuda_ipc import CudaRTLibrary
from ._ep_a2a_cute import (
    EpSlabLayout,
    SUPPORTED_COMBINE_CODECS,
    SUPPORTED_DISPATCH_CODECS,
    SUPPORTED_EP_WORLD_SIZES,
    SUPPORTED_EXPERT_LAYOUTS,
    _EpCombinePushLaunch,
    _EpCombineWaitReduceLaunch,
    _EpDispatchPushLaunch,
    _EpDispatchWaitUnpackLaunch,
    _EpRoutePlanLaunch,
)
from .pcie_oneshot import (
    _ABANDONED_PCIE_RUNTIME_QUARANTINE,
    PCIeOneshotAllReduce,
    _coordinated_close_channels,
    _cuda_device_index,
    _finish_collective_runtime_setup,
    _is_current_stream_capturing,
    _normalize_device,
    _OwnedSharedBuffer,
    _raise_local_cleanup_errors,
    _require_collective_contract,
)


_DEFAULT_PUSH_CTAS = 128
_DEFAULT_WAIT_CTAS = 128


def _cuda_device_context(device: torch.device):
    if device.type == "cuda" and torch.cuda.is_available():
        return torch.cuda.device(device)
    return nullcontext()


def _resolve_device_index(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    if device.type == "cuda" and torch.cuda.is_available():
        return int(_cuda_device_index(device))
    return 0


def _resolve_cu_stream(stream: object | None) -> cuda.CUstream:
    if stream is None:
        return current_cuda_stream()
    if isinstance(stream, cuda.CUstream):
        return stream
    return cuda_stream_from_int_or_current(cuda_stream_to_int(stream))


def _create_cuda_event() -> cuda.CUevent:
    err, event = cuda.cuEventCreate(cuda.CUevent_flags.CU_EVENT_DISABLE_TIMING.value)
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuEventCreate failed: {err}")
    return event


def _record_cuda_event(event: cuda.CUevent, cu_stream: cuda.CUstream) -> None:
    (err,) = cuda.cuEventRecord(event, cu_stream)
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuEventRecord failed: {err}")


def _wait_cuda_event(cu_stream: cuda.CUstream, event: cuda.CUevent) -> None:
    (err,) = cuda.cuStreamWaitEvent(cu_stream, event, 0)
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuStreamWaitEvent failed: {err}")


def _destroy_cuda_event(event: cuda.CUevent) -> None:
    (err,) = cuda.cuEventDestroy(event)
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuEventDestroy failed: {err}")


def _resolve_default_ctas(
    device: torch.device, requested: Optional[int], cap: int
) -> int:
    if requested is not None:
        ctas = int(requested)
        if ctas <= 0:
            raise ValueError(f"push_ctas and wait_ctas must be positive, got {ctas}")
        return ctas
    if device.type == "cuda" and torch.cuda.is_available():
        return max(1, min(cap, int(get_visible_sm_count(device))))
    return cap


@dataclass(frozen=True)
class EpDispatchResult:
    """Contiguous rank-local + received remote token buffers ready for EP MoE."""

    values: torch.Tensor
    scales: Optional[torch.Tensor]
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    num_valid_tokens: torch.Tensor
    recv_counts: torch.Tensor
    recv_offsets: torch.Tensor
    send_counts: torch.Tensor
    send_peer_slot: torch.Tensor
    dispatch_codec: str
    overflow_tokens: Optional[torch.Tensor] = None


class PCIeEpAllToAll:
    """Zero-sync PCIe P2P token-deduplicated EP All-to-All runtime.

    Each instance executes one lockstep round
    (``dispatch_start -> dispatch_wait -> combine_start -> combine_wait``) at a
    time per rank; multi-bank slabs permit cross-rank arrival skew, not
    overlapping ``dispatch_start(N+1)`` before ``combine_wait(N)`` completes on
    the same instance. After any mid-round failure once ``*_start`` has run, all
    ranks must call collective ``reset_state()`` or ``close()`` before issuing
    further rounds.
    """

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device | int,
        *,
        max_local_tokens: int,
        hidden_size: int,
        local_experts: int,
        topk: int,
        dispatch_codec: str = "mxfp8",
        combine_codec: str = "bf16",
        expert_layout: str = "interleaved",
        num_banks: int = 2,
        push_ctas: Optional[int] = None,
        wait_ctas: Optional[int] = None,
        ipc: Optional[CudaRTLibrary] = None,
    ) -> None:
        if expert_layout not in SUPPORTED_EXPERT_LAYOUTS:
            raise ValueError(
                f"expert_layout must be one of {SUPPORTED_EXPERT_LAYOUTS}, got {expert_layout!r}"
            )
        self.group = group
        self.world_size = int(dist.get_world_size(group=group))
        self.rank = int(dist.get_rank(group=group))
        self.device = _normalize_device(device)
        if self.device.type != "cuda":
            raise ValueError(
                f"PCIeEpAllToAll requires a CUDA device, got {self.device}"
            )
        self.local_experts = int(local_experts)
        if not 1 <= self.local_experts <= 32768:
            raise ValueError(
                f"local_experts must be in 1..32768, got {self.local_experts}"
            )
        self.total_experts = self.local_experts * self.world_size
        self.expert_layout = expert_layout
        self.interleaved = expert_layout == "interleaved"
        self.push_ctas = _resolve_default_ctas(
            self.device, push_ctas, _DEFAULT_PUSH_CTAS
        )
        self.wait_ctas = _resolve_default_ctas(
            self.device, wait_ctas, _DEFAULT_WAIT_CTAS
        )
        self.layout = EpSlabLayout.build(
            world_size=self.world_size,
            max_local_tokens=int(max_local_tokens),
            hidden_size=int(hidden_size),
            topk=int(topk),
            dispatch_codec=dispatch_codec,
            combine_codec=combine_codec,
            num_banks=int(num_banks),
        )
        self._ipc = ipc if ipc is not None else CudaRTLibrary()
        self._closed = False
        self._ipc_imports_closed = False
        self._ipc_exports_freed = False
        self._closed_ipc_imports: set[tuple[int, int]] = set()
        self._coordinated_close_complete = False
        self._owned_buffers: list[_OwnedSharedBuffer] = []
        self._shared_slab: Optional[_OwnedSharedBuffer] = None
        self._local_slab_ptr_int = 0
        self._last_dispatch_m_loc: Optional[int] = None
        self._dispatch_start_event: Optional[cuda.CUevent] = None
        self._combine_start_event: Optional[cuda.CUevent] = None
        self._dispatch_start_stream_int: Optional[int] = None
        self._combine_start_stream_int: Optional[int] = None

        _require_collective_contract(
            owner="PCIe EP all-to-all",
            exchange_group=group,
            contract=(
                "pcie_ep_a2a",
                self.world_size,
                self.layout.max_local_tokens,
                self.layout.hidden_size,
                self.local_experts,
                self.layout.topk,
                self.layout.dispatch_codec,
                self.layout.combine_codec,
                self.expert_layout,
                self.layout.num_banks,
            ),
        )

        with _cuda_device_context(self.device):
            self._shared_slab = PCIeOneshotAllReduce._allocate_shared_buffer(
                group,
                self.layout.total_slab_bytes,
                zero_fill=True,
                ipc=self._ipc,
            )
            self._owned_buffers = [self._shared_slab]
            local_error: BaseException | None = None
            try:
                self._init_runtime_tensors()
            except Exception as exc:
                local_error = exc

            def _detach_shared_ownership() -> None:
                self._destroy_sync_events()
                self._owned_buffers.clear()
                self._shared_slab = None
                self._local_slab_ptr_int = 0
                self._closed = True

            _finish_collective_runtime_setup(
                owner="PCIe EP all-to-all",
                exchange_group=group,
                ipc=self._ipc,
                shared=self._shared_slab,
                local_error=local_error,
                detach_shared_ownership=_detach_shared_ownership,
            )

    def _init_runtime_tensors(self) -> None:
        assert self._shared_slab is not None
        self._peer_ptrs = torch.tensor(
            [int(ptr) for ptr in self._shared_slab.peer_ptrs],
            dtype=torch.int64,
            device=self.device,
        )
        self._local_slab_ptr_int = int(self._shared_slab.local_ptr)

        # Device-side monotonic epoch counters [disp_push, disp_wait, comb_push, comb_wait]
        # initialized to 1 (0 is reserved as unarrived sentinel).
        self._epoch_state = torch.ones((4,), dtype=torch.uint32, device=self.device)
        self._arrived = torch.zeros(
            (4 * self.layout.num_banks,), dtype=torch.uint32, device=self.device
        )

        m_loc = self.layout.max_local_tokens
        max_ep = self.world_size * m_loc
        hidden_size = self.layout.hidden_size
        topk = self.layout.topk
        self._send_counts = torch.zeros(
            (self.world_size,), dtype=torch.int32, device=self.device
        )
        self._send_peer_slot = torch.full(
            (m_loc, self.world_size), -1, dtype=torch.int32, device=self.device
        )
        self._send_route_meta = torch.zeros(
            (self.world_size, m_loc, self.layout.route_words),
            dtype=torch.uint32,
            device=self.device,
        )
        self._recv_counts = torch.zeros(
            (self.world_size,), dtype=torch.int32, device=self.device
        )
        self._recv_offsets = torch.zeros(
            (self.world_size,), dtype=torch.int32, device=self.device
        )
        self._ep_valid_tokens = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self._ep_overflow = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self._default_live_table = torch.arange(
            m_loc + 1, dtype=torch.int32, device=self.device
        )

        if self.layout.dispatch_codec == "mxfp8":
            self._ep_values = torch.zeros(
                (max_ep, hidden_size), dtype=torch.float8_e4m3fn, device=self.device
            )
            self._ep_scales: Optional[torch.Tensor] = torch.zeros(
                (max_ep, hidden_size // 32), dtype=torch.uint8, device=self.device
            )
        else:
            self._ep_values = torch.zeros(
                (max_ep, hidden_size), dtype=torch.bfloat16, device=self.device
            )
            self._ep_scales = None

        self._ep_topk_ids = torch.full(
            (max_ep, topk), -1, dtype=torch.int32, device=self.device
        )
        self._ep_topk_weights = torch.zeros(
            (max_ep, topk), dtype=torch.float32, device=self.device
        )
        self._dummy_scale = torch.zeros((1,), dtype=torch.uint8, device=self.device)
        if self.device.type == "cuda" and torch.cuda.is_available():
            self._dispatch_start_event = _create_cuda_event()
            self._combine_start_event = _create_cuda_event()

    def _destroy_sync_events(self) -> None:
        device = getattr(self, "device", torch.device("cpu"))
        self._dispatch_start_stream_int = None
        self._combine_start_stream_int = None
        with _cuda_device_context(device):
            for attr in ("_dispatch_start_event", "_combine_start_event"):
                ev = getattr(self, attr, None)
                if ev is not None:
                    setattr(self, attr, None)
                    _destroy_cuda_event(ev)

    @property
    def slab_bytes(self) -> int:
        return self.layout.total_slab_bytes

    def reset_state(self) -> None:
        """Reset epoch counters, IPC flags, and scratch tensors collectively across ranks.

        Synchronizes the device and runs distributed barriers before and after
        zeroing so in-flight BAR1 writes drain first and no peer can publish
        ``gen=1`` before every rank's IPC slab is cleared.
        """
        if self._closed:
            raise RuntimeError("PCIeEpAllToAll has been closed")
        device = getattr(self, "device", torch.device("cpu"))
        if device.type == "cuda" and _is_current_stream_capturing(device):
            raise RuntimeError(
                "PCIeEpAllToAll.reset_state() cannot be called during CUDA graph capture"
            )
        group = getattr(self, "group", None)
        if (
            group is None
            and getattr(self, "world_size", 1) > 1
            and dist.is_initialized()
        ):
            group = dist.group.WORLD

        def _barrier() -> None:
            if group is None:
                return
            if device.type == "cuda":
                dist.barrier(group=group, device_ids=[_resolve_device_index(device)])
            else:
                dist.barrier(group=group)

        with _cuda_device_context(device):
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(device)
            _barrier()

            self._epoch_state.fill_(1)
            self._arrived.zero_()
            self._send_counts.zero_()
            self._send_peer_slot.fill_(-1)
            self._send_route_meta.zero_()
            self._recv_counts.zero_()
            self._recv_offsets.zero_()
            self._ep_valid_tokens.zero_()
            if hasattr(self, "_ep_overflow"):
                self._ep_overflow.zero_()
            self._ep_topk_ids.fill_(-1)
            self._ep_topk_weights.zero_()
            self._last_dispatch_m_loc = None
            self._dispatch_start_stream_int = None
            self._combine_start_stream_int = None
            if self._ipc is not None and self._shared_slab is not None:
                self._ipc.cudaMemset(
                    self._shared_slab.local_ptr, 0, self._shared_slab.nbytes
                )

            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(device)
            _barrier()

    def zero_ranges(self) -> tuple[tuple[int, int], ...]:
        """Return ``(address, nbytes)`` ranges of zero-initialized disposable scratch."""
        tensors = [
            self._arrived,
            self._send_counts,
            self._send_route_meta,
            self._recv_counts,
            self._recv_offsets,
            self._ep_valid_tokens,
            self._ep_values,
            self._ep_topk_weights,
            self._dummy_scale,
        ]
        if hasattr(self, "_ep_overflow"):
            tensors.append(self._ep_overflow)
        if self._ep_scales is not None:
            tensors.append(self._ep_scales)
        return tuple(
            (int(t.data_ptr()), int(t.numel() * t.element_size()))
            for t in tensors
            if t.numel() > 0
        )

    def _compile_all(self, *, has_addend: bool = False) -> None:
        with _cuda_device_context(self.device):
            _get_compiled_route_plan(
                world_size=self.world_size,
                my_rank=self.rank,
                local_experts=self.local_experts,
                topk=self.layout.topk,
                interleaved=self.interleaved,
                device=self.device,
            )
            _get_compiled_dispatch_push(
                layout=self.layout, my_rank=self.rank, device=self.device
            )
            _get_compiled_dispatch_wait(
                layout=self.layout, my_rank=self.rank, device=self.device
            )
            _get_compiled_combine_push(
                layout=self.layout, my_rank=self.rank, device=self.device
            )
            _get_compiled_combine_wait(
                layout=self.layout,
                my_rank=self.rank,
                has_addend=has_addend,
                device=self.device,
            )

    def prime(self, *, has_addend: bool = False) -> None:
        """Compile all five SM120 CuTe kernels ahead of CUDA graph capture."""
        self._compile_all(has_addend=has_addend)

    def _resolve_m_loc(self, max_local_tokens: Optional[int]) -> int:
        m_loc = (
            self.layout.max_local_tokens
            if max_local_tokens is None
            else int(max_local_tokens)
        )
        if not 0 <= m_loc <= self.layout.max_local_tokens:
            raise ValueError(
                f"max_local_tokens {m_loc} out of range [0, {self.layout.max_local_tokens}]"
            )
        return m_loc

    def _resolve_max_ep(self, max_ep_tokens: Optional[int], m_loc: int) -> int:
        max_cap = self.world_size * self.layout.max_local_tokens
        if max_ep_tokens is None:
            max_ep = self.world_size * m_loc if m_loc > 0 else max_cap
        else:
            max_ep = int(max_ep_tokens)
        if not 0 <= max_ep <= max_cap:
            raise ValueError(f"max_ep_tokens {max_ep} out of range [0, {max_cap}]")
        return max_ep

    def _validate_2d_tensor(
        self,
        tensor: torch.Tensor,
        *,
        name: str,
        dtype: torch.dtype,
        min_rows: int,
        cols: int,
        align: int,
    ) -> None:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor)!r}")
        if tensor.ndim != 2:
            raise ValueError(f"{name} must be 2D, got shape {tuple(tensor.shape)}")
        if tensor.dtype != dtype:
            raise ValueError(f"{name} must have dtype {dtype}, got {tensor.dtype}")
        if tensor.device != self.device:
            raise ValueError(
                f"{name} must be on device {self.device}, got {tensor.device}"
            )
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if int(tensor.shape[1]) != cols or int(tensor.shape[0]) < min_rows:
            raise ValueError(
                f"{name} must have shape (>={min_rows}, {cols}), got {tuple(tensor.shape)}"
            )
        if min_rows > 0 and tensor.data_ptr() % align != 0:
            raise ValueError(
                f"{name} data pointer must be {align}-byte aligned, got {hex(tensor.data_ptr())}"
            )

    def _validate_live_local_tokens(self, live_local_tokens: torch.Tensor) -> None:
        if not isinstance(live_local_tokens, torch.Tensor):
            raise TypeError(
                f"live_local_tokens must be a torch.Tensor, got {type(live_local_tokens)!r}"
            )
        if live_local_tokens.dtype != torch.int32:
            raise ValueError(
                f"live_local_tokens must have dtype torch.int32, got {live_local_tokens.dtype}"
            )
        if live_local_tokens.device != self.device:
            raise ValueError(
                f"live_local_tokens must be on device {self.device}, got {live_local_tokens.device}"
            )
        if not live_local_tokens.is_contiguous():
            raise ValueError("live_local_tokens must be contiguous")
        if live_local_tokens.ndim > 1 or live_local_tokens.numel() != 1:
            raise ValueError(
                f"live_local_tokens must be a 1-element tensor, got shape {tuple(live_local_tokens.shape)}"
            )
        if live_local_tokens.data_ptr() % 4 != 0:
            raise ValueError("live_local_tokens data pointer must be 4-byte aligned")

    def _resolve_live_local(
        self, m_loc: int, live_local_tokens: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if live_local_tokens is not None:
            self._validate_live_local_tokens(live_local_tokens)
            return live_local_tokens
        return self._default_live_table[m_loc : m_loc + 1]

    def _infer_combine_m_loc(
        self,
        ep_out: torch.Tensor,
        *,
        out: Optional[torch.Tensor],
        addend: Optional[torch.Tensor],
        max_local_tokens: Optional[int],
    ) -> int:
        if max_local_tokens is not None:
            return self._resolve_m_loc(max_local_tokens)
        if out is not None:
            return self._resolve_m_loc(int(out.shape[0]))
        if addend is not None:
            return self._resolve_m_loc(int(addend.shape[0]))
        last_m = getattr(self, "_last_dispatch_m_loc", None)
        if last_m is not None:
            return self._resolve_m_loc(last_m)
        inferred = (
            int(ep_out.shape[0]) // self.world_size
            if int(ep_out.shape[0]) % self.world_size == 0
            else self.layout.max_local_tokens
        )
        return self._resolve_m_loc(inferred)

    def dispatch_start(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        live_local_tokens: Optional[torch.Tensor] = None,
        max_local_tokens: Optional[int] = None,
        stream=None,
    ) -> None:
        """Plan deduplicated routes and push local tokens to peers on ``stream``."""
        if self._closed:
            raise RuntimeError("PCIeEpAllToAll has been closed")
        if not isinstance(x, torch.Tensor) or x.ndim != 2:
            raise ValueError(
                f"x must be a 2D tensor, got {type(x)!r} with shape {getattr(x, 'shape', None)}"
            )
        m_loc = self._resolve_m_loc(
            int(x.shape[0]) if max_local_tokens is None else max_local_tokens
        )
        self._validate_2d_tensor(
            x,
            name="x",
            dtype=torch.bfloat16,
            min_rows=m_loc,
            cols=self.layout.hidden_size,
            align=16,
        )
        self._validate_2d_tensor(
            topk_ids,
            name="topk_ids",
            dtype=torch.int32,
            min_rows=m_loc,
            cols=self.layout.topk,
            align=4,
        )
        self._validate_2d_tensor(
            topk_weights,
            name="topk_weights",
            dtype=torch.float32,
            min_rows=m_loc,
            cols=self.layout.topk,
            align=4,
        )
        live = self._resolve_live_local(m_loc, live_local_tokens)
        with _cuda_device_context(self.device):
            compiled_route = _get_compiled_route_plan(
                world_size=self.world_size,
                my_rank=self.rank,
                local_experts=self.local_experts,
                topk=self.layout.topk,
                interleaved=self.interleaved,
                device=self.device,
            )
            compiled_dispatch_push = _get_compiled_dispatch_push(
                layout=self.layout, my_rank=self.rank, device=self.device
            )
            cu_stream = _resolve_cu_stream(stream)
            compiled_route(
                make_ptr(
                    Int32, topk_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Float32,
                    topk_weights.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Int32, live.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Int32,
                    self._send_counts.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int32,
                    self._send_peer_slot.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int32,
                    self._ep_topk_ids.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Float32,
                    self._ep_topk_weights.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint32,
                    self._send_route_meta.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                Int32(m_loc),
                cu_stream,
            )
            scales_tensor = (
                self._ep_scales if self._ep_scales is not None else self._dummy_scale
            )
            push_grid = min(self.push_ctas, max(16, m_loc))
            compiled_dispatch_push(
                make_ptr(
                    BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    Int32, live.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Int32,
                    self._send_counts.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int32,
                    self._send_peer_slot.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint32,
                    self._send_route_meta.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint8,
                    self._ep_values.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint8,
                    scales_tensor.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int64,
                    self._peer_ptrs.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint32,
                    self._epoch_state.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint32,
                    self._arrived.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                Int32(m_loc),
                Int32(push_grid),
                cu_stream,
            )
            dispatch_event = getattr(self, "_dispatch_start_event", None)
            if dispatch_event is not None:
                _record_cuda_event(dispatch_event, cu_stream)
        self._last_dispatch_m_loc = m_loc
        self._dispatch_start_stream_int = int(cu_stream)

    def dispatch_wait(
        self,
        *,
        live_local_tokens: Optional[torch.Tensor] = None,
        max_local_tokens: Optional[int] = None,
        max_ep_tokens: Optional[int] = None,
        stream=None,
    ) -> EpDispatchResult:
        """Wait for remote peer dispatches and unpack into contiguous EP MoE inputs.

        ``max_ep_tokens`` decouples this rank's EP MoE receive capacity from its own
        ``max_local_tokens`` so heterogeneous per-rank CUDA graphs (e.g., one rank
        running ``prefill2048`` while peers run ``speculative16x4`` or idle ``0``)
        can synchronize lockstep through the shared slab without truncating peer tokens.

        Once ``dispatch_start`` has run (``_last_dispatch_m_loc is not None``),
        ``dispatch_wait`` intentionally reads the exact clamped local token count
        published into ``_send_counts[rank:rank+1]`` rather than a caller-supplied
        ``live_local_tokens`` tensor. When called on a different stream than
        ``dispatch_start``, ``dispatch_wait`` automatically waits on the internal
        non-timing ``_dispatch_start_event`` before unpacking.
        """
        if self._closed:
            raise RuntimeError("PCIeEpAllToAll has been closed")
        last_m = getattr(self, "_last_dispatch_m_loc", None)
        m_loc = self._resolve_m_loc(
            last_m
            if max_local_tokens is None and last_m is not None
            else max_local_tokens
        )
        max_ep = self._resolve_max_ep(max_ep_tokens, m_loc)
        if live_local_tokens is not None:
            self._validate_live_local_tokens(live_local_tokens)
        # Prefer the exact clamped local token count published by dispatch_start
        # into _send_counts[rank] so split-overlap dispatch_start/dispatch_wait
        # can never disagree on local token count.
        if last_m is None and live_local_tokens is not None:
            local_count = live_local_tokens
        else:
            local_count = self._send_counts[self.rank : self.rank + 1]
        with _cuda_device_context(self.device):
            compiled_dispatch_wait = _get_compiled_dispatch_wait(
                layout=self.layout, my_rank=self.rank, device=self.device
            )
            cu_stream = _resolve_cu_stream(stream)
            dispatch_event = getattr(self, "_dispatch_start_event", None)
            dispatch_stream = getattr(self, "_dispatch_start_stream_int", None)
            if (
                dispatch_event is not None
                and dispatch_stream is not None
                and int(cu_stream) != dispatch_stream
            ):
                _wait_cuda_event(cu_stream, dispatch_event)
            self._dispatch_start_stream_int = None
            scales_tensor = (
                self._ep_scales if self._ep_scales is not None else self._dummy_scale
            )
            wait_grid = min(self.wait_ctas, max(16, max_ep))
            require_min_compute_sms(
                wait_grid,
                device=self.device,
                stream=cu_stream,
                owner="PCIe ep_a2a.dispatch_wait",
            )
            compiled_dispatch_wait(
                make_ptr(
                    Uint8,
                    self._local_slab_ptr_int,
                    cute.AddressSpace.gmem,
                    assumed_align=256,
                ),
                make_ptr(
                    Int32,
                    local_count.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Uint8,
                    self._ep_values.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint8,
                    scales_tensor.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int32,
                    self._ep_topk_ids.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Float32,
                    self._ep_topk_weights.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int32,
                    self._recv_counts.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int32,
                    self._recv_offsets.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int32,
                    self._ep_valid_tokens.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Int32,
                    self._ep_overflow.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Uint32,
                    self._epoch_state.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint32,
                    self._arrived.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                Int32(max_ep),
                Int32(wait_grid),
                cu_stream,
            )
        self._last_dispatch_m_loc = m_loc
        return EpDispatchResult(
            values=self._ep_values[:max_ep],
            scales=None if self._ep_scales is None else self._ep_scales[:max_ep],
            topk_ids=self._ep_topk_ids[:max_ep],
            topk_weights=self._ep_topk_weights[:max_ep],
            num_valid_tokens=self._ep_valid_tokens,
            recv_counts=self._recv_counts,
            recv_offsets=self._recv_offsets,
            send_counts=self._send_counts,
            send_peer_slot=self._send_peer_slot[:m_loc],
            dispatch_codec=self.layout.dispatch_codec,
            overflow_tokens=self._ep_overflow,
        )

    def dispatch(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        live_local_tokens: Optional[torch.Tensor] = None,
        max_local_tokens: Optional[int] = None,
        max_ep_tokens: Optional[int] = None,
        stream=None,
    ) -> EpDispatchResult:
        """Run dispatch push + wait synchronously on ``stream``."""
        m_loc = int(x.shape[0]) if max_local_tokens is None else int(max_local_tokens)
        self.dispatch_start(
            x,
            topk_ids,
            topk_weights,
            live_local_tokens=live_local_tokens,
            max_local_tokens=m_loc,
            stream=stream,
        )
        return self.dispatch_wait(
            live_local_tokens=live_local_tokens,
            max_local_tokens=m_loc,
            max_ep_tokens=max_ep_tokens,
            stream=stream,
        )

    def combine_start(
        self,
        ep_out: torch.Tensor,
        *,
        max_ep_tokens: Optional[int] = None,
        stream=None,
    ) -> None:
        """Push remote expert outputs back to their owning peers on ``stream``."""
        if self._closed:
            raise RuntimeError("PCIeEpAllToAll has been closed")
        if not isinstance(ep_out, torch.Tensor) or ep_out.ndim != 2:
            raise ValueError(
                f"ep_out must be a 2D tensor, got {type(ep_out)!r} with shape {getattr(ep_out, 'shape', None)}"
            )
        max_ep = self._resolve_max_ep(
            int(ep_out.shape[0]) if max_ep_tokens is None else max_ep_tokens,
            self.layout.max_local_tokens,
        )
        self._validate_2d_tensor(
            ep_out,
            name="ep_out",
            dtype=torch.bfloat16,
            min_rows=max_ep,
            cols=self.layout.hidden_size,
            align=16,
        )
        with _cuda_device_context(self.device):
            compiled_combine_push = _get_compiled_combine_push(
                layout=self.layout, my_rank=self.rank, device=self.device
            )
            cu_stream = _resolve_cu_stream(stream)
            push_grid = min(self.push_ctas, max(16, max_ep))
            compiled_combine_push(
                make_ptr(
                    BFloat16,
                    ep_out.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int32,
                    self._recv_counts.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int32,
                    self._recv_offsets.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int64,
                    self._peer_ptrs.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint32,
                    self._epoch_state.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint32,
                    self._arrived.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                Int32(max_ep),
                Int32(push_grid),
                cu_stream,
            )
            combine_event = getattr(self, "_combine_start_event", None)
            if combine_event is not None:
                _record_cuda_event(combine_event, cu_stream)
        self._combine_start_stream_int = int(cu_stream)

    def combine_wait(
        self,
        ep_out: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        addend: Optional[torch.Tensor] = None,
        live_local_tokens: Optional[torch.Tensor] = None,
        max_local_tokens: Optional[int] = None,
        max_ep_tokens: Optional[int] = None,
        stream=None,
    ) -> torch.Tensor:
        """Wait for remote combine payloads and reduce local + remote (+ addend)."""
        if self._closed:
            raise RuntimeError("PCIeEpAllToAll has been closed")
        if not isinstance(ep_out, torch.Tensor) or ep_out.ndim != 2:
            raise ValueError(
                f"ep_out must be a 2D tensor, got {type(ep_out)!r} with shape {getattr(ep_out, 'shape', None)}"
            )
        m_loc = self._infer_combine_m_loc(
            ep_out, out=out, addend=addend, max_local_tokens=max_local_tokens
        )
        max_ep = self._resolve_max_ep(
            int(ep_out.shape[0]) if max_ep_tokens is None else max_ep_tokens,
            m_loc,
        )
        self._validate_2d_tensor(
            ep_out,
            name="ep_out",
            dtype=torch.bfloat16,
            min_rows=max_ep,
            cols=self.layout.hidden_size,
            align=16,
        )
        has_addend = addend is not None
        if addend is not None:
            self._validate_2d_tensor(
                addend,
                name="addend",
                dtype=torch.bfloat16,
                min_rows=m_loc,
                cols=self.layout.hidden_size,
                align=16,
            )
        if live_local_tokens is not None:
            self._validate_live_local_tokens(live_local_tokens)
            live = live_local_tokens
        elif getattr(self, "_last_dispatch_m_loc", None) is not None:
            live = self._send_counts[self.rank : self.rank + 1]
        else:
            live = self._resolve_live_local(m_loc, None)
        with _cuda_device_context(self.device):
            if out is None:
                if _is_current_stream_capturing(self.device):
                    raise RuntimeError(
                        "PCIeEpAllToAll.combine_wait CUDA graph capture requires a caller-owned `out` tensor"
                    )
                out = torch.empty(
                    (m_loc, self.layout.hidden_size),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
            else:
                self._validate_2d_tensor(
                    out,
                    name="out",
                    dtype=torch.bfloat16,
                    min_rows=m_loc,
                    cols=self.layout.hidden_size,
                    align=16,
                )
            compiled_combine_wait = _get_compiled_combine_wait(
                layout=self.layout,
                my_rank=self.rank,
                has_addend=has_addend,
                device=self.device,
            )
            cu_stream = _resolve_cu_stream(stream)
            combine_event = getattr(self, "_combine_start_event", None)
            combine_stream = getattr(self, "_combine_start_stream_int", None)
            if (
                combine_event is not None
                and combine_stream is not None
                and int(cu_stream) != combine_stream
            ):
                _wait_cuda_event(cu_stream, combine_event)
            self._combine_start_stream_int = None
            wait_grid = min(self.wait_ctas, max(16, m_loc))
            require_min_compute_sms(
                wait_grid,
                device=self.device,
                stream=cu_stream,
                owner="PCIe ep_a2a.combine_wait",
            )
            add_tensor = addend if addend is not None else out
            compiled_combine_wait(
                make_ptr(
                    Uint8,
                    self._local_slab_ptr_int,
                    cute.AddressSpace.gmem,
                    assumed_align=256,
                ),
                make_ptr(
                    BFloat16,
                    ep_out.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    BFloat16,
                    add_tensor.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    BFloat16, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    Int32, live.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Int32,
                    self._send_peer_slot.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint32,
                    self._epoch_state.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint32,
                    self._arrived.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                Int32(m_loc),
                Int32(max_ep),
                Int32(wait_grid),
                cu_stream,
            )
        return out

    def combine(
        self,
        ep_out: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        addend: Optional[torch.Tensor] = None,
        live_local_tokens: Optional[torch.Tensor] = None,
        max_local_tokens: Optional[int] = None,
        max_ep_tokens: Optional[int] = None,
        stream=None,
    ) -> torch.Tensor:
        """Push remote expert outputs back and reduce local + remote (+ addend)."""
        m_loc = self._infer_combine_m_loc(
            ep_out, out=out, addend=addend, max_local_tokens=max_local_tokens
        )
        max_ep = self._resolve_max_ep(
            int(ep_out.shape[0]) if max_ep_tokens is None else max_ep_tokens,
            m_loc,
        )
        self.combine_start(
            ep_out,
            max_ep_tokens=max_ep,
            stream=stream,
        )
        return self.combine_wait(
            ep_out,
            out=out,
            addend=addend,
            live_local_tokens=live_local_tokens,
            max_local_tokens=m_loc,
            max_ep_tokens=max_ep,
            stream=stream,
        )

    def _owned_slab_buffers(self) -> list[_OwnedSharedBuffer]:
        owned = getattr(self, "_owned_buffers", None)
        if owned is None:
            shared = getattr(self, "_shared_slab", None)
            owned = [] if shared is None else [shared]
            self._owned_buffers = owned
        return owned

    def _closed_import_indices(self) -> set[tuple[int, int]]:
        closed = getattr(self, "_closed_ipc_imports", None)
        if closed is None:
            closed = set()
            self._closed_ipc_imports = closed
        return closed

    def _all_python_ipc_imports_closed(self, closed: set[tuple[int, int]]) -> bool:
        return all(
            (buffer_index, remote_index) in closed
            for buffer_index, shared in enumerate(self._owned_slab_buffers())
            for remote_index, _ in enumerate(shared.remote_ptrs)
        )

    def _close_ipc_imports_strict(self) -> None:
        if getattr(self, "_ipc_imports_closed", False):
            return
        self._closed = True
        failures: list[tuple[str, Exception]] = []
        closed = self._closed_import_indices()
        owned = self._owned_slab_buffers()
        ipc = getattr(self, "_ipc", None)
        if ipc is not None:
            for buffer_index, shared in enumerate(owned):
                for remote_index, ptr in enumerate(shared.remote_ptrs):
                    key = (buffer_index, remote_index)
                    if key in closed:
                        continue
                    try:
                        ipc.cudaIpcCloseMemHandle(ptr)
                    except Exception as exc:
                        failures.append((f"CUDA IPC import {ptr}", exc))
                    else:
                        closed.add(key)
        elif any(shared.remote_ptrs for shared in owned):
            failures.append(
                (
                    "CUDA IPC imports",
                    RuntimeError("CUDA runtime is unavailable for IPC unmap"),
                )
            )
        if not failures and self._all_python_ipc_imports_closed(closed):
            self._ipc_imports_closed = True
        if failures:
            _raise_local_cleanup_errors(
                "PCIe EP all-to-all", "IPC import close", failures
            )

    def _free_ipc_exports_strict(self) -> None:
        if getattr(self, "_ipc_exports_freed", False):
            return
        self._close_ipc_imports_strict()
        failures: list[tuple[str, Exception]] = []
        remaining: list[_OwnedSharedBuffer] = []
        owned = self._owned_slab_buffers()
        ipc = getattr(self, "_ipc", None)
        if ipc is not None:
            for shared in owned:
                try:
                    ipc.cudaFree(shared.local_ptr)
                except Exception as exc:
                    remaining.append(shared)
                    failures.append((f"CUDA IPC export {shared.local_ptr}", exc))
        elif owned:
            remaining = list(owned)
            failures.append(
                (
                    "CUDA IPC exports",
                    RuntimeError("CUDA runtime is unavailable for export free"),
                )
            )
        self._owned_buffers = remaining
        if not remaining:
            self._shared_slab = None
            self._local_slab_ptr_int = 0
            self._ipc_exports_freed = True
            self._destroy_sync_events()
        if failures:
            _raise_local_cleanup_errors(
                "PCIe EP all-to-all", "IPC export free", failures
            )

    def close(self) -> None:
        if getattr(self, "_coordinated_close_complete", False):
            return
        exchange_group = getattr(self, "group", None)
        if (
            exchange_group is None
            and getattr(self, "world_size", 1) > 1
            and dist.is_initialized()
        ):
            exchange_group = dist.group.WORLD
        _coordinated_close_channels(
            (self,),
            exchange_group=exchange_group,
            device=getattr(self, "device", torch.device("cpu")),
        )

    def __enter__(self) -> "PCIeEpAllToAll":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def __del__(
        self,
        _quarantine: dict[int, object] = _ABANDONED_PCIE_RUNTIME_QUARANTINE,
    ) -> None:
        # GC cannot prove queued CUDA work is complete and must not synchronize
        # or enter a distributed barrier. Explicit close() owns coordinated IPC release.
        if getattr(self, "_coordinated_close_complete", False):
            return
        if getattr(self, "_owned_buffers", ()):
            _quarantine[id(self)] = self


# ---------------------------------------------------------------------------
# Program-cache helpers
# ---------------------------------------------------------------------------

_EP_A2A_CACHE: dict[tuple[object, ...], object] = {}
_EP_A2A_CACHE_LOCK = RLock()
register_program_cache(_EP_A2A_CACHE, lock=_EP_A2A_CACHE_LOCK)


def _get_compiled_route_plan(
    *,
    world_size: int,
    my_rank: int,
    local_experts: int,
    topk: int,
    interleaved: bool,
    device: torch.device,
):
    dev_idx = _resolve_device_index(device)
    disk_key = (
        "pcie_ep_route_plan",
        world_size,
        my_rank,
        local_experts,
        topk,
        interleaved,
    )
    cache_key = (*disk_key, dev_idx)
    with _EP_A2A_CACHE_LOCK:
        cached = _EP_A2A_CACHE.get(cache_key)
    if cached is not None:
        return cached
    raise_if_kernel_resolution_frozen("pcie_ep_route_plan")
    launcher = _EpRoutePlanLaunch(
        world_size=world_size,
        my_rank=my_rank,
        local_experts=local_experts,
        topk=topk,
        interleaved=interleaved,
    )
    with _cuda_device_context(device):
        compiled = b12x_compile(
            launcher,
            make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 0, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Float32, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint32, 0, cute.AddressSpace.gmem, assumed_align=16),
            Int32(1),
            cuda.CUstream(0),
            compile_spec=KernelCompileSpec.from_key(
                "comm.pcie_ep_route_plan", 3, disk_key
            ),
        )
    with _EP_A2A_CACHE_LOCK:
        _EP_A2A_CACHE[cache_key] = compiled
    return compiled


def _get_compiled_dispatch_push(
    *, layout: EpSlabLayout, my_rank: int, device: torch.device
):
    dev_idx = _resolve_device_index(device)
    disk_key = ("pcie_ep_dispatch_push", layout, my_rank)
    cache_key = (*disk_key, dev_idx)
    with _EP_A2A_CACHE_LOCK:
        cached = _EP_A2A_CACHE.get(cache_key)
    if cached is not None:
        return cached
    raise_if_kernel_resolution_frozen("pcie_ep_dispatch_push")
    launcher = _EpDispatchPushLaunch(layout=layout, my_rank=my_rank)
    with _cuda_device_context(device):
        compiled = b12x_compile(
            launcher,
            make_ptr(BFloat16, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint32, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int64, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint32, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint32, 0, cute.AddressSpace.gmem, assumed_align=16),
            Int32(layout.max_local_tokens),
            Int32(_DEFAULT_PUSH_CTAS),
            cuda.CUstream(0),
            compile_spec=KernelCompileSpec.from_key(
                "comm.pcie_ep_dispatch_push", 5, disk_key
            ),
        )
    with _EP_A2A_CACHE_LOCK:
        _EP_A2A_CACHE[cache_key] = compiled
    return compiled


def _get_compiled_dispatch_wait(
    *, layout: EpSlabLayout, my_rank: int, device: torch.device
):
    dev_idx = _resolve_device_index(device)
    disk_key = ("pcie_ep_dispatch_wait", layout, my_rank)
    cache_key = (*disk_key, dev_idx)
    with _EP_A2A_CACHE_LOCK:
        cached = _EP_A2A_CACHE.get(cache_key)
    if cached is not None:
        return cached
    raise_if_kernel_resolution_frozen("pcie_ep_dispatch_wait")
    launcher = _EpDispatchWaitUnpackLaunch(layout=layout, my_rank=my_rank)
    with _cuda_device_context(device):
        compiled = b12x_compile(
            launcher,
            make_ptr(Uint8, 0, cute.AddressSpace.gmem, assumed_align=256),
            make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint8, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Float32, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint32, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint32, 0, cute.AddressSpace.gmem, assumed_align=16),
            Int32(layout.world_size * layout.max_local_tokens),
            Int32(_DEFAULT_WAIT_CTAS),
            cuda.CUstream(0),
            compile_spec=KernelCompileSpec.from_key(
                "comm.pcie_ep_dispatch_wait", 5, disk_key
            ),
        )
    with _EP_A2A_CACHE_LOCK:
        _EP_A2A_CACHE[cache_key] = compiled
    return compiled


def _get_compiled_combine_push(
    *, layout: EpSlabLayout, my_rank: int, device: torch.device
):
    dev_idx = _resolve_device_index(device)
    disk_key = ("pcie_ep_combine_push", layout, my_rank)
    cache_key = (*disk_key, dev_idx)
    with _EP_A2A_CACHE_LOCK:
        cached = _EP_A2A_CACHE.get(cache_key)
    if cached is not None:
        return cached
    raise_if_kernel_resolution_frozen("pcie_ep_combine_push")
    launcher = _EpCombinePushLaunch(layout=layout, my_rank=my_rank)
    with _cuda_device_context(device):
        compiled = b12x_compile(
            launcher,
            make_ptr(BFloat16, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int64, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint32, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint32, 0, cute.AddressSpace.gmem, assumed_align=16),
            Int32(layout.world_size * layout.max_local_tokens),
            Int32(_DEFAULT_PUSH_CTAS),
            cuda.CUstream(0),
            compile_spec=KernelCompileSpec.from_key(
                "comm.pcie_ep_combine_push", 6, disk_key
            ),
        )
    with _EP_A2A_CACHE_LOCK:
        _EP_A2A_CACHE[cache_key] = compiled
    return compiled


def _get_compiled_combine_wait(
    *, layout: EpSlabLayout, my_rank: int, has_addend: bool, device: torch.device
):
    dev_idx = _resolve_device_index(device)
    disk_key = ("pcie_ep_combine_wait", layout, my_rank, has_addend)
    cache_key = (*disk_key, dev_idx)
    with _EP_A2A_CACHE_LOCK:
        cached = _EP_A2A_CACHE.get(cache_key)
    if cached is not None:
        return cached
    raise_if_kernel_resolution_frozen("pcie_ep_combine_wait")
    launcher = _EpCombineWaitReduceLaunch(
        layout=layout, my_rank=my_rank, has_addend=has_addend
    )
    with _cuda_device_context(device):
        compiled = b12x_compile(
            launcher,
            make_ptr(Uint8, 0, cute.AddressSpace.gmem, assumed_align=256),
            make_ptr(BFloat16, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(BFloat16, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(BFloat16, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint32, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint32, 0, cute.AddressSpace.gmem, assumed_align=16),
            Int32(layout.max_local_tokens),
            Int32(layout.world_size * layout.max_local_tokens),
            Int32(_DEFAULT_WAIT_CTAS),
            cuda.CUstream(0),
            compile_spec=KernelCompileSpec.from_key(
                "comm.pcie_ep_combine_wait", 7, disk_key
            ),
        )
    with _EP_A2A_CACHE_LOCK:
        _EP_A2A_CACHE[cache_key] = compiled
    return compiled


# ---------------------------------------------------------------------------
# Exact Multi-Rank CPU / Single-GPU Reference Implementation
# ---------------------------------------------------------------------------


def _quantize_dequant_mxfp8_ref(x: torch.Tensor) -> torch.Tensor:
    """Block-32 E4M3 + UE8M0 round-trip matching ``_quantize_mxfp8_group32``."""
    f32 = x.float().reshape(-1, 32)
    amax = f32.abs().amax(dim=-1, keepdim=True)
    needed = amax / 448.0
    exp = torch.where(
        needed > 0,
        torch.ceil(torch.log2(needed.clamp_min(2.0**-126))),
        torch.full_like(needed, -127.0),
    )
    ue8m0 = (exp + 127.0).clamp(0.0, 254.0)
    scale = torch.where(
        ue8m0 > 0, torch.pow(2.0, ue8m0 - 127.0), torch.zeros_like(ue8m0)
    )
    inv_scale = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
    q = (f32 * inv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * scale).reshape_as(x).to(x.dtype)


def ep_all_to_all_reference(
    rank_inputs: list[torch.Tensor],
    rank_topk_ids: list[torch.Tensor],
    rank_topk_weights: list[torch.Tensor],
    expert_fn,
    *,
    local_experts: int,
    expert_layout: str = "interleaved",
    dispatch_codec: str = "mxfp8",
    combine_codec: str = "bf16",
    rank_addends: Optional[list[torch.Tensor]] = None,
) -> tuple[list[torch.Tensor], dict[str, int]]:
    """Exact multi-rank token-deduplicated EP Dispatch -> Local MoE -> Combine reference.

    ``expert_fn(rank, ep_x, ep_topk_ids, ep_topk_weights)`` runs rank ``rank``'s
    ``local_experts`` experts (ignoring ``id == -1``) and returns ``[ep_tokens, H]``.
    Returns ``(rank_outputs, wire_stats)`` where ``wire_stats`` records exact
    deduplicated token sends and bytes moved across PCIe.
    """
    world = len(rank_inputs)
    if world not in SUPPORTED_EP_WORLD_SIZES:
        raise ValueError(f"unsupported world_size={world}")
    if expert_layout not in SUPPORTED_EXPERT_LAYOUTS:
        raise ValueError(f"unsupported expert_layout={expert_layout!r}")
    if dispatch_codec not in SUPPORTED_DISPATCH_CODECS:
        raise ValueError(f"unsupported dispatch_codec={dispatch_codec!r}")
    if combine_codec not in SUPPORTED_COMBINE_CODECS:
        raise ValueError(f"unsupported combine_codec={combine_codec!r}")

    total_experts = world * local_experts
    hidden = int(rank_inputs[0].shape[1])
    topk = int(rank_topk_ids[0].shape[1])
    interleaved = expert_layout == "interleaved"
    max_local = max(max(1, int(x.shape[0])) for x in rank_inputs)
    layout = EpSlabLayout.build(
        world_size=world,
        max_local_tokens=max_local,
        hidden_size=hidden,
        topk=topk,
        dispatch_codec=dispatch_codec,
        combine_codec=combine_codec,
    )

    def _quant_disp(t: torch.Tensor) -> torch.Tensor:
        if t.shape[0] == 0:
            return t
        if dispatch_codec == "mxfp8":
            return _quantize_dequant_mxfp8_ref(t)
        return t

    def _quant_comb(t: torch.Tensor) -> torch.Tensor:
        if t.shape[0] == 0:
            return t
        if combine_codec == "mxfp8":
            return _quantize_dequant_mxfp8_ref(t)
        return t

    # Phase 1: Route plan + quantize-once dispatch per rank.
    # sent[src][dst] = (tok_indices, quant_x, peer_local_ids, peer_weights)
    sent: list[list[tuple[list[int], torch.Tensor, torch.Tensor, torch.Tensor]]] = [
        [([], torch.empty(0), torch.empty(0), torch.empty(0)) for _ in range(world)]
        for _ in range(world)
    ]
    local_q_x: list[torch.Tensor] = []
    local_ids_list: list[torch.Tensor] = []
    local_w_list: list[torch.Tensor] = []
    total_remote_sends = 0

    for src in range(world):
        x = rank_inputs[src]
        ids = rank_topk_ids[src]
        weights = rank_topk_weights[src].float()
        n_live = int(x.shape[0])
        qx = _quant_disp(x)
        local_q_x.append(qx)

        ids_rows = ids.cpu().tolist()
        w_rows = weights.cpu().tolist()
        loc_rows: list[list[int]] = []
        per_peer_idx: list[list[int]] = [[] for _ in range(world)]
        per_peer_ids: list[list[list[int]]] = [[] for _ in range(world)]
        per_peer_w: list[list[list[float]]] = [[] for _ in range(world)]

        for t in range(n_live):
            row_ids = ids_rows[t]
            row_w = w_rows[t]
            peer_hit = [False] * world
            peer_slots = [[-1] * topk for _ in range(world)]
            for k_idx in range(topk):
                raw_e = int(row_ids[k_idx])
                if 0 <= raw_e < total_experts:
                    if interleaved:
                        owner = raw_e % world
                        loc_e = raw_e // world
                    else:
                        owner = raw_e // local_experts
                        loc_e = raw_e - owner * local_experts
                    peer_hit[owner] = True
                    peer_slots[owner][k_idx] = loc_e
            loc_rows.append(peer_slots[src])
            for dst in range(world):
                if dst != src and peer_hit[dst]:
                    per_peer_idx[dst].append(t)
                    per_peer_ids[dst].append(peer_slots[dst])
                    per_peer_w[dst].append(
                        [
                            float(torch.tensor(v, dtype=torch.float16).float())
                            for v in row_w
                        ]
                    )

        loc_ids = (
            torch.tensor(loc_rows, dtype=torch.int32, device=x.device)
            if loc_rows
            else torch.empty((0, topk), dtype=torch.int32, device=x.device)
        )
        local_ids_list.append(loc_ids)
        local_w_list.append(weights)
        for dst in range(world):
            if dst == src:
                continue
            idxs = per_peer_idx[dst]
            total_remote_sends += len(idxs)
            if idxs:
                idx_t = torch.tensor(idxs, dtype=torch.long, device=x.device)
                sent[src][dst] = (
                    idxs,
                    qx.index_select(0, idx_t),
                    torch.tensor(per_peer_ids[dst], dtype=torch.int32, device=x.device),
                    torch.tensor(per_peer_w[dst], dtype=torch.float32, device=x.device),
                )
            else:
                sent[src][dst] = (
                    [],
                    torch.empty((0, hidden), dtype=x.dtype, device=x.device),
                    torch.empty((0, topk), dtype=torch.int32, device=x.device),
                    torch.empty((0, topk), dtype=torch.float32, device=x.device),
                )

    # Phase 2: Assemble contiguous EP tensors & run local experts on each rank.
    ep_outputs: list[torch.Tensor] = []
    recv_slices: list[dict[int, tuple[int, int]]] = [{} for _ in range(world)]
    for dst in range(world):
        xs = [local_q_x[dst]]
        id_parts = [local_ids_list[dst]]
        w_parts = [local_w_list[dst]]
        offset = int(local_q_x[dst].shape[0])
        for src in range(world):
            if src == dst:
                continue
            _, rx, rids, rw = sent[src][dst]
            cnt = int(rx.shape[0])
            recv_slices[dst][src] = (offset, offset + cnt)
            if cnt > 0:
                xs.append(rx)
                id_parts.append(rids)
                w_parts.append(rw)
            offset += cnt
        ep_x = torch.cat(xs, dim=0)
        ep_ids = torch.cat(id_parts, dim=0)
        ep_w = torch.cat(w_parts, dim=0)
        ep_outputs.append(expert_fn(dst, ep_x, ep_ids, ep_w))

    # Phase 3: Combine back to owning ranks + optional fused addend.
    outputs: list[torch.Tensor] = []
    for src in range(world):
        n_live = int(rank_inputs[src].shape[0])
        acc = ep_outputs[src][:n_live].float().clone()
        if rank_addends is not None:
            acc = acc + rank_addends[src].float()
        for dst in range(world):
            if dst == src:
                continue
            idxs = sent[src][dst][0]
            if not idxs:
                continue
            start, stop = recv_slices[dst][src]
            remote_partial = _quant_comb(ep_outputs[dst][start:stop]).float()
            for slot, tok_i in enumerate(idxs):
                acc[tok_i] = acc[tok_i] + remote_partial[slot]
        outputs.append(acc.to(rank_inputs[src].dtype))

    total_global_tokens = sum(int(x.shape[0]) for x in rank_inputs)
    wire_stats = {
        "total_global_tokens": total_global_tokens,
        "total_remote_sends": total_remote_sends,
        "dispatch_bytes_total": total_remote_sends * layout.dispatch_record_bytes,
        "combine_bytes_total": total_remote_sends * layout.combine_record_bytes,
        "total_wire_bytes": total_remote_sends
        * (layout.dispatch_record_bytes + layout.combine_record_bytes),
        "dispatch_record_bytes": layout.dispatch_record_bytes,
        "combine_record_bytes": layout.combine_record_bytes,
        "slab_bytes_per_rank": layout.total_slab_bytes,
    }
    return outputs, wire_stats


__all__ = [
    "EpDispatchResult",
    "EpSlabLayout",
    "PCIeEpAllToAll",
    "SUPPORTED_COMBINE_CODECS",
    "SUPPORTED_DISPATCH_CODECS",
    "SUPPORTED_EP_WORLD_SIZES",
    "SUPPORTED_EXPERT_LAYOUTS",
    "ep_all_to_all_reference",
]
