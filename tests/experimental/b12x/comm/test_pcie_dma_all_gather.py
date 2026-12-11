"""Unit, CPU DAG simulation, and multi-GPU tests for PCIeDmaAllReduce.all_gather."""

from __future__ import annotations

import ctypes
import os
import socket
import time
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from b12x.comm.pcie._dma_preparation import (
    _DmaExecutionState,
    plan as dma_plan,
    prepared_call,
    query_from_metadata,
)
from b12x.comm.pcie._tuning import PcieQuery
from b12x.comm.pcie.pcie_dma import (
    FLAG_SLOTS,
    FLAG_STRIDE,
    FP8_QUANT_BLOCK,
    MAX_PIECES,
    PCIeDmaAllReduce,
    SUPPORTED_WORLD_SIZES,
    _A2A_DONE_FLAG_BASE,
    _A2A_READY_FLAG_BASE,
)
from b12x.preparation import FrozenMapping, Plan, PreparationSession


_skip_unless_pcie_dma_gpu = pytest.mark.skipif(
    os.getenv("B12X_RUN_PCIE_DMA_TEST") != "1",
    reason="set B12X_RUN_PCIE_DMA_TEST=1 to run PCIe ring DMA GPU tests",
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _configured_world_size(default: int = 4) -> int:
    raw = os.getenv("B12X_PCIE_DMA_WORLD_SIZE")
    if raw is None or not raw.strip():
        return default
    world_size = int(raw)
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"B12X_PCIE_DMA_WORLD_SIZE={world_size} is not in {SUPPORTED_WORLD_SIZES}"
        )
    return world_size


def _stub_channel(world_size: int = 4, max_bytes: int = 4096) -> PCIeDmaAllReduce:
    runtime = PCIeDmaAllReduce.__new__(PCIeDmaAllReduce)
    runtime.rank = 0
    runtime.world_size = world_size
    runtime.device = torch.device("cpu")
    runtime.max_bytes = max_bytes
    runtime.shard_capacity = max_bytes // world_size
    runtime.min_bytes = 0
    runtime._pieces_override = 0
    runtime._a2a_chunks_override = 0
    runtime._closed = False
    runtime._capture_context_depth = 0
    return runtime


def _stub_prepared_plan(runtime: PCIeDmaAllReduce) -> tuple[Plan, _DmaExecutionState]:
    query = PcieQuery(
        surface="DmaAllReduce.all_reduce",
        world_size=runtime.world_size,
        rank=runtime.rank,
        topology="pcie_ipc",
        call=FrozenMapping({"wire_mode": ""}),
        setup=FrozenMapping({}),
    )
    state = _DmaExecutionState(query=query, runtime=runtime, launchers=None)
    plan = SimpleNamespace(
        _prepared_state=state,
        contract=SimpleNamespace(component_id="comm.pcie"),
        device=runtime.device,
    )
    return plan, state


@pytest.mark.parametrize("world_size", [2, 4])
def test_should_all_gather_contract(world_size: int) -> None:
    runtime = _stub_channel(world_size=world_size, max_bytes=world_size * 512)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        valid = torch.zeros((4, 16), dtype=dtype)
        assert runtime.should_all_gather(valid)

    probe = torch.zeros((4, 16), dtype=torch.bfloat16)
    assert not runtime.should_all_gather(probe[:0])
    assert not runtime.should_all_gather(torch.zeros((1, 6), dtype=torch.bfloat16))
    assert not runtime.should_all_gather(probe.transpose(0, 1))
    assert not runtime.should_all_gather(
        torch.zeros((4, 16), dtype=torch.float8_e4m3fn)
    )
    assert not runtime.should_all_gather(torch.zeros((16, 16), dtype=torch.float32))
    runtime._closed = True
    assert not runtime.should_all_gather(probe)


def test_all_gather_rejects_invalid_and_aliased_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _stub_channel(world_size=4, max_bytes=4096)
    _, state = _stub_prepared_plan(runtime)
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_dma.require_prepared",
        lambda _plan, _component, _device: state,
    )
    monkeypatch.setattr(torch.cuda, "set_device", lambda _device: None)

    alloc_calls = 0
    orig_empty = torch.empty

    def counting_empty(*args, **kwargs):
        nonlocal alloc_calls
        alloc_calls += 1
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", counting_empty)

    # Invalid inputs with out=None must raise ValueError before allocating out.
    for bad_inp in (
        orig_empty((0, 16), dtype=torch.bfloat16),
        orig_empty((1, 6), dtype=torch.bfloat16),
        orig_empty((16, 4), dtype=torch.bfloat16).transpose(0, 1),
        orig_empty((4, 16), dtype=torch.float8_e4m3fn),
        orig_empty((64, 16), dtype=torch.float32),
    ):
        with pytest.raises(ValueError, match="allgather"):
            runtime.all_gather(bad_inp, plan=None)  # type: ignore[arg-type]
    assert alloc_calls == 0

    inp = torch.zeros((4, 16), dtype=torch.bfloat16)
    for bad_out in (
        orig_empty((3, 4, 16), dtype=torch.bfloat16),
        orig_empty((4, 4, 16), dtype=torch.float16),
        orig_empty((4, 16, 4), dtype=torch.bfloat16).transpose(1, 2),
    ):
        with pytest.raises(ValueError, match="contiguous"):
            runtime.all_gather(inp, plan=None, out=bad_out)  # type: ignore[arg-type]

    backing = torch.zeros((4, 4, 16), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="disjoint"):
        runtime.all_gather(backing[1], plan=None, out=backing)  # type: ignore[arg-type]


def _make_distinct_payload(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    rank: int,
    step: int,
    *,
    pieces: int = 1,
) -> torch.Tensor:
    generator = torch.Generator(device=device)
    generator.manual_seed((step << 16) + rank)
    # Bounded integers are represented exactly in all three tested dtypes.
    payload = torch.randint(
        -128, 128, shape, dtype=torch.int16, device=device, generator=generator
    ).to(dtype)
    # The shard is divisible by pieces in the explicit piece test. Stamp its
    # boundaries with unique rank/piece tags as well as the random payload.
    flat = payload.view(-1)
    for piece, chunk in enumerate(flat.chunk(pieces)):
        chunk[0] = rank * pieces + piece
    return payload


def _assert_gather_equal(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert torch.equal(actual, expected), "all-gather payload differs"


def test_four_piece_payload_detects_wrong_piece() -> None:
    shard = _make_distinct_payload(
        (2048, 5120), torch.bfloat16, torch.device("cpu"), 0, 204, pieces=4
    )
    pieces = shard.view(4, -1)
    for index, first in enumerate(pieces):
        for second in pieces[index + 1 :]:
            assert not torch.equal(first, second)
    wrong = pieces.clone()
    wrong[2].copy_(wrong[1])
    with pytest.raises(AssertionError, match="payload differs"):
        _assert_gather_equal(wrong, pieces)


class _FakeEvent:
    def __init__(self, name: str, log: list[tuple]) -> None:
        self.name = name
        self._log = log

    def record(self, stream: "_FakeStream") -> None:
        self._log.append(("record_event", stream.name, self.name))


class _FakeStream:
    def __init__(self, name: str, log: list[tuple]) -> None:
        self.name = name
        self._log = log

    def wait_event(self, event: _FakeEvent) -> None:
        self._log.append(("wait_event", self.name, event.name))

    def wait_stream(self, other: "_FakeStream") -> None:
        self._log.append(("wait_stream", self.name, other.name))


class _RecordedDmaKernels:
    """Capture-only stand-in for DmaKernels recording stream-ordered ops on CPU."""

    def __init__(self, current_stream_fn, ops: list[tuple]) -> None:
        self._current_stream = current_stream_fn
        self._ops = ops

    def dma_copy(self, dst: int, src: int, nbytes: int) -> None:
        self._ops.append(("copy", self._current_stream().name, dst, src, nbytes))

    def dma_set_flag(self, flag_ptr: int, counter_ptr: int) -> None:
        self._ops.append(
            ("set_flag", self._current_stream().name, flag_ptr, counter_ptr)
        )

    def dma_wait_flag(self, flag_ptr: int, counter_ptr: int) -> None:
        self._ops.append(
            ("wait_flag", self._current_stream().name, flag_ptr, counter_ptr)
        )

    def dma_wait_prev_flag(self, flag_ptr: int, counter_ptr: int) -> None:
        self._ops.append(
            ("wait_prev_flag", self._current_stream().name, flag_ptr, counter_ptr)
        )

    def dma_quant_mx(self, src: int, payload: int, scales: int, elems: int) -> None:
        self._ops.append(
            ("quant_mx", self._current_stream().name, src, payload, scales, elems)
        )

    def dma_dequant_accum_mx(
        self, dst: int, local: int, payloads: list[int], scales: list[int], elems: int
    ) -> None:
        self._ops.append(
            (
                "dequant_accum_mx",
                self._current_stream().name,
                dst,
                local,
                tuple(payloads),
                tuple(scales),
                elems,
            )
        )

    def dma_dequant_store_mx(
        self, dst: int, payload: int, scales: int, elems: int
    ) -> None:
        self._ops.append(
            (
                "dequant_store_mx",
                self._current_stream().name,
                dst,
                payload,
                scales,
                elems,
            )
        )


def _run_u32_publish(flag_ptr: int, counter_ptr: int) -> None:
    counter = ctypes.c_uint32.from_address(counter_ptr)
    flag = ctypes.c_uint32.from_address(flag_ptr)
    counter.value = (counter.value + 1) & 0xFFFFFFFF
    flag.value = counter.value


def _run_u32_wait(flag_ptr: int, counter_ptr: int) -> None:
    counter = ctypes.c_uint32.from_address(counter_ptr)
    flag = ctypes.c_uint32.from_address(flag_ptr)
    counter.value = (counter.value + 1) & 0xFFFFFFFF
    assert flag.value == counter.value, (
        f"flag mismatch at 0x{flag_ptr:x}: observed={flag.value}, expected={counter.value}"
    )


def _run_u32_wait_prev(flag_ptr: int, counter_ptr: int) -> None:
    counter = ctypes.c_uint32.from_address(counter_ptr)
    flag = ctypes.c_uint32.from_address(flag_ptr)
    expected = counter.value
    counter.value = (expected + 1) & 0xFFFFFFFF
    assert flag.value == expected, (
        f"prev-flag mismatch at 0x{flag_ptr:x}: observed={flag.value}, expected={expected}"
    )


@pytest.mark.parametrize("world_size", [2, 3, 4])
@pytest.mark.parametrize("pieces_override", [1, 2, 4])
def test_all_gather_direct_forward_cpu_dag_and_simulation(
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
    pieces_override: int,
) -> None:
    """Verify the direct-forward ring all_gather stream DAG and bit-exact payload flow on CPU."""
    # Ensure shard_bytes // pieces >= 512 KiB so _pick_pieces honors pieces_override.
    piece_bytes = (512 << 10) if pieces_override > 1 else 256
    shard_bytes = piece_bytes * pieces_override
    shard_elems = shard_bytes // 2
    shard_capacity = max(shard_bytes, 256)
    flags_bytes = FLAG_SLOTS * FLAG_STRIDE
    steps = 2 * (world_size - 1)
    slabs = [
        torch.zeros(flags_bytes + steps * shard_capacity, dtype=torch.uint8)
        for _ in range(world_size)
    ]
    flags_base = [slab.data_ptr() for slab in slabs]
    scratch_base = [slab.data_ptr() + flags_bytes for slab in slabs]

    channels: list[PCIeDmaAllReduce] = []
    states: list[_DmaExecutionState] = []
    active_stream: list[_FakeStream | None] = [None] * world_size
    per_rank_log: list[list[tuple]] = [[] for _ in range(world_size)]

    for r in range(world_size):
        ch = PCIeDmaAllReduce.__new__(PCIeDmaAllReduce)
        ch.rank = r
        ch.world_size = world_size
        ch.device = torch.device("cpu")
        ch.max_bytes = world_size * shard_capacity
        ch.shard_capacity = shard_capacity
        ch.min_bytes = 0
        ch._pieces_override = pieces_override
        ch._a2a_chunks_override = 0
        ch._closed = False
        ch._capture_context_depth = 0
        ch._flags_base = list(flags_base)
        ch._scratch_base = list(scratch_base)
        ch._send_counters = torch.zeros(FLAG_SLOTS, dtype=torch.int32)
        ch._wait_counters = torch.zeros(FLAG_SLOTS, dtype=torch.int32)
        ch._send_counters_base = ch._send_counters.data_ptr()
        ch._wait_counters_base = ch._wait_counters.data_ptr()
        ch._copy_stream = _FakeStream("copy", per_rank_log[r])
        ch._flag_stream = _FakeStream("flag", per_rank_log[r])
        ch._ag_copy_stream = _FakeStream("local", per_rank_log[r])
        ch._input_ready = _FakeEvent("input_ready", per_rank_log[r])
        ch._piece_events = [
            _FakeEvent(f"add_done_{p}", per_rank_log[r]) for p in range(MAX_PIECES)
        ]
        ch._copied_events = [
            _FakeEvent(f"copied_{idx}", per_rank_log[r])
            for idx in range(2 * (world_size - 1) * MAX_PIECES)
        ]
        ch._kernels = _RecordedDmaKernels(lambda r=r: active_stream[r], per_rank_log[r])
        _, st = _stub_prepared_plan(ch)
        channels.append(ch)
        states.append(st)

    current_rank = [0]

    @contextmanager
    def fake_stream_ctx(stream):
        r = current_rank[0]
        prev = active_stream[r]
        active_stream[r] = stream
        try:
            yield
        finally:
            active_stream[r] = prev

    monkeypatch.setattr(torch.cuda, "set_device", lambda _device: None)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda _device: active_stream[current_rank[0]]
    )
    monkeypatch.setattr(torch.cuda, "stream", fake_stream_ctx)

    ag_steps = world_size - 1
    for iteration in range(1, 4):
        inputs = [
            _make_distinct_payload(
                (shard_elems,),
                torch.bfloat16,
                torch.device("cpu"),
                r,
                iteration * 10 + pieces_override,
                pieces=pieces_override,
            )
            for r in range(world_size)
        ]
        outputs = [
            torch.empty((world_size, shard_elems), dtype=torch.bfloat16)
            for _ in range(world_size)
        ]
        for out in outputs:
            out.view(torch.uint8).fill_(0xFF)
        for slab in slabs:
            slab[flags_bytes:].fill_(0xFF)

        for r in range(world_size):
            per_rank_log[r].clear()
            current_rank[0] = r
            active_stream[r] = _FakeStream("main", per_rank_log[r])
            ret = states[r].run_all_gather(inputs[r], out=outputs[r])
            assert ret is outputs[r]

        for r in range(world_size):
            log = per_rank_log[r]
            in_lo = inputs[r].data_ptr()
            in_hi = in_lo + shard_bytes
            out_lo = outputs[r].data_ptr()
            out_hi = out_lo + world_size * shard_bytes
            scratch_lo = scratch_base[r]
            scratch_hi = scratch_lo + ag_steps * shard_capacity

            # 1. Deferred done-wait runs at entry before input-ready fanout to copy, flag, and local streams.
            assert log[0][0] == "wait_prev_flag" and log[0][1] == "main"
            assert log[1] == ("record_event", "main", "input_ready")
            assert ("wait_event", "copy", "input_ready") in log[:6]
            assert ("wait_event", "flag", "input_ready") in log[:6]
            assert ("wait_event", "local", "input_ready") in log[:6]

            # 2. Main stream never issues any dma_copy; local self-copy runs on local.
            assert not any(ev[0] == "copy" and ev[1] == "main" for ev in log)
            local_copies = [ev for ev in log if ev[0] == "copy" and ev[1] == "local"]
            assert len(local_copies) == 1 + ag_steps * pieces_override
            assert local_copies[0] == (
                "copy",
                "local",
                out_lo + r * shard_bytes,
                in_lo,
                shard_bytes,
            )

            # 3. Copy stream forwards k==0 from inp and k>=1 directly from scratch (never out!).
            p2p_copies = [ev for ev in log if ev[0] == "copy" and ev[1] == "copy"]
            assert len(p2p_copies) == ag_steps * pieces_override
            for idx, (_, _, _dst, src, nbytes) in enumerate(p2p_copies):
                k = idx // pieces_override
                assert nbytes == piece_bytes
                assert not (out_lo <= src < out_hi), (
                    "hop forwarded from out instead of scratch"
                )
                if k == 0:
                    assert in_lo <= src < in_hi
                else:
                    assert scratch_lo <= src < scratch_hi

            # 4. add_done[p] is recorded on main immediately after each recv wait_flag,
            #    before local's wait_event(add_done[p]) + local D2D copy.
            for idx, ev in enumerate(log):
                if ev[0] == "record_event" and ev[2].startswith("add_done_"):
                    assert ev[1] == "main"
                    assert log[idx - 1][0] == "wait_flag" and log[idx - 1][1] == "main"
                    assert log[idx + 1] == ("wait_event", "local", ev[2])
                    assert log[idx + 2][0] == "copy" and log[idx + 2][1] == "local"

            # 5. Main joins copy, flag, and local streams strictly before trailing done publish
            #    (no trailing wait_flag; the matching wait runs at entry of the next call).
            done_flag_idx = len(log) - 1
            assert (
                log[done_flag_idx][0] == "set_flag" and log[done_flag_idx][1] == "main"
            )
            drain_events = set(log[done_flag_idx - 3 : done_flag_idx])
            assert drain_events == {
                ("wait_stream", "main", "copy"),
                ("wait_stream", "main", "flag"),
                ("wait_stream", "main", "local"),
            }

        # Entry deferred done-wait (call 1 passes on zero-init; call k>=2 waits on call k-1's set_flag).
        for r in range(world_size):
            _, _, fptr, cptr = per_rank_log[r][0]
            _run_u32_wait_prev(fptr, cptr)

        # Execute simulated ring hops and decoupled local copies in valid cross-rank order.
        for r in range(world_size):
            # Local self-copy (independent of ring hops).
            local_copies = [
                ev for ev in per_rank_log[r] if ev[0] == "copy" and ev[1] == "local"
            ]
            _, _, dst, src, nbytes = local_copies[0]
            ctypes.memmove(dst, src, nbytes)

        for k in range(ag_steps):
            for p in range(pieces_override):
                hop_idx = k * pieces_override + p
                # All ranks send hop (k, p) P2P copy + publish flag.
                for r in range(world_size):
                    p2p_copies = [
                        ev
                        for ev in per_rank_log[r]
                        if ev[0] == "copy" and ev[1] == "copy"
                    ]
                    flag_sets = [
                        ev
                        for ev in per_rank_log[r]
                        if ev[0] == "set_flag" and ev[1] == "flag"
                    ]
                    _, _, dst, src, nbytes = p2p_copies[hop_idx]
                    ctypes.memmove(dst, src, nbytes)
                    _, _, fptr, cptr = flag_sets[hop_idx]
                    _run_u32_publish(fptr, cptr)
                # All ranks wait for recv flag; simulate local_stream running AFTER forwarding
                # by deferring local D2D copies until after all hops finish!
                for r in range(world_size):
                    main_waits = [
                        ev
                        for ev in per_rank_log[r]
                        if ev[0] == "wait_flag" and ev[1] == "main"
                    ]
                    _, _, fptr, cptr = main_waits[hop_idx]
                    _run_u32_wait(fptr, cptr)

        # Run deferred decoupled local_stream D2D copies before trailing done handshake.
        for r in range(world_size):
            local_copies = [
                ev for ev in per_rank_log[r] if ev[0] == "copy" and ev[1] == "local"
            ]
            for _, _, dst, src, nbytes in local_copies[1:]:
                ctypes.memmove(dst, src, nbytes)

        # Trailing neighbor done publish (consumed by next call's entry wait_prev_flag).
        for r in range(world_size):
            _, _, fptr, cptr = per_rank_log[r][-1]
            _run_u32_publish(fptr, cptr)

        expected = torch.stack(inputs, dim=0)
        for r in range(world_size):
            _assert_gather_equal(outputs[r], expected)

    for ch in channels:
        assert torch.equal(ch._send_counters, ch._wait_counters)
        assert int(ch._send_counters.max().item()) == 3


@pytest.mark.parametrize("world_size", [2, 3, 4])
@pytest.mark.parametrize("chunks_override", [1, 2])
def test_all_reduce_fp8_entry_exit_barrier_cpu_dag(
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
    chunks_override: int,
) -> None:
    """Verify _all_reduce_fp8 all-peer entry READY and exit DONE barrier ordering on CPU."""
    shard_elems = (
        chunks_override * (384 << 10) if chunks_override > 1 else FP8_QUANT_BLOCK * 4
    )
    shard_bytes = shard_elems * 2
    shard_capacity = max(shard_bytes, 256)
    flags_bytes = FLAG_SLOTS * FLAG_STRIDE
    steps = 2 * (world_size - 1)
    slabs = [
        torch.zeros(flags_bytes + steps * shard_capacity, dtype=torch.uint8)
        for _ in range(world_size)
    ]
    flags_base = [slab.data_ptr() for slab in slabs]
    scratch_base = [slab.data_ptr() + flags_bytes for slab in slabs]
    stage_stride = shard_elems + shard_elems // FP8_QUANT_BLOCK * 4

    channels: list[PCIeDmaAllReduce] = []
    active_stream: list[_FakeStream | None] = [None] * world_size
    per_rank_log: list[list[tuple]] = [[] for _ in range(world_size)]

    for r in range(world_size):
        ch = PCIeDmaAllReduce.__new__(PCIeDmaAllReduce)
        ch.rank = r
        ch.world_size = world_size
        ch.device = torch.device("cpu")
        ch.max_bytes = world_size * shard_capacity
        ch.shard_capacity = shard_capacity
        ch.min_bytes = 0
        ch._fp8 = "mx_a2a"
        ch._fp8_stage = torch.zeros(world_size * stage_stride, dtype=torch.uint8)
        ch._fp8_stage_stride = stage_stride
        ch._pieces_override = 0
        ch._a2a_chunks_override = chunks_override
        ch._closed = False
        ch._capture_context_depth = 0
        ch._flags_base = list(flags_base)
        ch._scratch_base = list(scratch_base)
        ch._send_counters = torch.zeros(FLAG_SLOTS, dtype=torch.int32)
        ch._wait_counters = torch.zeros(FLAG_SLOTS, dtype=torch.int32)
        ch._send_counters_base = ch._send_counters.data_ptr()
        ch._wait_counters_base = ch._wait_counters.data_ptr()
        ch._copy_stream = _FakeStream("copy", per_rank_log[r])
        ch._flag_stream = _FakeStream("flag", per_rank_log[r])
        ch._ag_copy_stream = _FakeStream("ag_copy", per_rank_log[r])
        ch._ag_flag_stream = _FakeStream("ag_flag", per_rank_log[r])
        ch._a2a_qdone = [
            _FakeEvent(f"qdone_{c}", per_rank_log[r]) for c in range(MAX_PIECES)
        ]
        ch._a2a_ownq = [
            _FakeEvent(f"ownq_{c}", per_rank_log[r]) for c in range(MAX_PIECES)
        ]
        ch._copied_events = [
            _FakeEvent(f"copied_{idx}", per_rank_log[r])
            for idx in range(2 * (world_size - 1) * MAX_PIECES)
        ]
        ch._kernels = _RecordedDmaKernels(lambda r=r: active_stream[r], per_rank_log[r])
        channels.append(ch)

    current_rank = [0]

    @contextmanager
    def fake_stream_ctx(stream):
        r = current_rank[0]
        prev = active_stream[r]
        active_stream[r] = stream
        try:
            yield
        finally:
            active_stream[r] = prev

    monkeypatch.setattr(torch.cuda, "set_device", lambda _device: None)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda _device: active_stream[current_rank[0]]
    )
    monkeypatch.setattr(torch.cuda, "stream", fake_stream_ctx)

    peer_steps = world_size - 1
    for _iteration in range(2):
        inputs = [
            torch.zeros(world_size * shard_elems, dtype=torch.bfloat16)
            for _ in range(world_size)
        ]
        outputs = [torch.empty_like(inp) for inp in inputs]
        for r in range(world_size):
            per_rank_log[r].clear()
            current_rank[0] = r
            active_stream[r] = _FakeStream("main", per_rank_log[r])
            ret = channels[r]._all_reduce_fp8(
                inputs[r], outputs[r], shard_elems, wire_codec="mx"
            )
            assert ret is outputs[r]

        ready_flag_ptrs: set[int] = set()
        done_flag_ptrs: set[int] = set()
        for r in range(world_size):
            log = per_rank_log[r]
            # Entry READY: peer_steps set_flags -> chunk-0 quantizes -> peer_steps wait_flags -> qdone_0.
            ready_sets = log[:peer_steps]
            chunk0_quants = log[peer_steps : 2 * peer_steps]
            ready_waits = log[2 * peer_steps : 3 * peer_steps]
            assert all(op == "set_flag" and s == "main" for op, s, *_ in ready_sets)
            assert all(op == "quant_mx" and s == "main" for op, s, *_ in chunk0_quants)
            assert all(op == "wait_flag" and s == "main" for op, s, *_ in ready_waits)
            assert log[3 * peer_steps] == ("record_event", "main", "qdone_0")

            # No remote P2P copy is emitted before qdone_0 is recorded and waited on by copy_stream.
            first_copy_idx = next(i for i, ev in enumerate(log) if ev[0] == "copy")
            qdone0_wait_idx = log.index(("wait_event", "copy", "qdone_0"))
            assert 3 * peer_steps < qdone0_wait_idx < first_copy_idx

            for step, (_, _, fptr, cptr) in enumerate(ready_sets):
                expected_peer = (r - 1 - step) % world_size
                expected_ptr = (
                    flags_base[expected_peer]
                    + (_A2A_READY_FLAG_BASE + step) * FLAG_STRIDE
                )
                assert fptr == expected_ptr
                assert fptr not in ready_flag_ptrs
                ready_flag_ptrs.add(fptr)
                _run_u32_publish(fptr, cptr)

            # Exit DONE: strictly after draining all 4 auxiliary streams.
            done_start = len(log) - 2 * peer_steps
            drain_events = set(log[done_start - 4 : done_start])
            assert drain_events == {
                ("wait_stream", "main", "copy"),
                ("wait_stream", "main", "flag"),
                ("wait_stream", "main", "ag_copy"),
                ("wait_stream", "main", "ag_flag"),
            }
            done_sets = log[done_start : done_start + peer_steps]
            done_waits = log[done_start + peer_steps :]
            assert all(op == "set_flag" and s == "main" for op, s, *_ in done_sets)
            assert all(op == "wait_flag" and s == "main" for op, s, *_ in done_waits)
            for step, (_, _, fptr, _cptr) in enumerate(done_sets):
                expected_peer = (r - 1 - step) % world_size
                expected_ptr = (
                    flags_base[expected_peer]
                    + (_A2A_DONE_FLAG_BASE + step) * FLAG_STRIDE
                )
                assert fptr == expected_ptr
                assert fptr not in done_flag_ptrs
                done_flag_ptrs.add(fptr)

        # Verify READY, RS, AG, and DONE counters stay in lockstep across all ranks.
        for r in range(world_size):
            for _, _, fptr, cptr in per_rank_log[r][2 * peer_steps : 3 * peer_steps]:
                _run_u32_wait(fptr, cptr)
        for r in range(world_size):
            for ev in per_rank_log[r]:
                if ev[0] == "set_flag" and ev[1] == "flag":
                    _run_u32_publish(ev[2], ev[3])
        for r in range(world_size):
            rs_waits = [
                ev
                for ev in per_rank_log[r][3 * peer_steps : -2 * peer_steps]
                if ev[0] == "wait_flag" and ev[1] == "main"
            ][: peer_steps * chunks_override]
            for _, _, fptr, cptr in rs_waits:
                _run_u32_wait(fptr, cptr)
        for r in range(world_size):
            for ev in per_rank_log[r]:
                if ev[0] == "set_flag" and ev[1] == "ag_flag":
                    _run_u32_publish(ev[2], ev[3])
        for r in range(world_size):
            ag_waits = [
                ev
                for ev in per_rank_log[r][3 * peer_steps : -2 * peer_steps]
                if ev[0] == "wait_flag" and ev[1] == "main"
            ][peer_steps * chunks_override :]
            for _, _, fptr, cptr in ag_waits:
                _run_u32_wait(fptr, cptr)
        for r in range(world_size):
            done_start = len(per_rank_log[r]) - 2 * peer_steps
            for _, _, fptr, cptr in per_rank_log[r][
                done_start : done_start + peer_steps
            ]:
                _run_u32_publish(fptr, cptr)
        for r in range(world_size):
            done_start = len(per_rank_log[r]) - 2 * peer_steps
            for _, _, fptr, cptr in per_rank_log[r][done_start + peer_steps :]:
                _run_u32_wait(fptr, cptr)

    for ch in channels:
        assert torch.equal(ch._send_counters, ch._wait_counters)
        assert int(ch._send_counters.max().item()) == 2


def _ref_all_gather(inp: torch.Tensor, world_size: int) -> torch.Tensor:
    inp_cpu = inp.detach().cpu()
    parts = [torch.empty_like(inp_cpu) for _ in range(world_size)]
    dist.all_gather(parts, inp_cpu)
    return torch.stack(parts, dim=0).to(inp.device)


def _poison_scratch(dma: PCIeDmaAllReduce, rank: int, world_size: int) -> None:
    steps = 16 if world_size == 16 else 2 * (world_size - 1)
    scratch_bytes = steps * dma.shard_capacity
    dma._ipc.cudaMemset(dma._scratch_base[rank], 0xFF, scratch_bytes)
    torch.cuda.synchronize(dma.device)
    dist.barrier()


def _assert_zero_allocs(before: dict[str, int], after: dict[str, int]) -> None:
    for counter in (
        "allocation.all.allocated",
        "allocation.all.freed",
        "segment.all.allocated",
        "segment.all.freed",
    ):
        assert before[counter] == after[counter], (
            f"unexpected CUDA allocator activity for {counter}: {before[counter]} -> {after[counter]}"
        )


def _worker(rank: int, world_size: int, port: int) -> None:
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    dma = None
    sess = None
    prep_result = None
    active_graphs: list[torch.cuda.CUDAGraph] = []
    try:
        max_bytes = world_size * 2048 * 5120 * 2
        dma = PCIeDmaAllReduce(
            exchange_group=dist.group.WORLD, max_bytes=max_bytes, device=device, fp8=""
        )
        probe_shape = (world_size * 64, 5120)
        probe_in = torch.zeros(probe_shape, dtype=torch.bfloat16, device=device)
        probe_out = torch.empty_like(probe_in)
        plan = dma_plan(
            query_from_metadata(dma, shape=probe_shape, dtype=torch.bfloat16),
            runtime=dma,
        )
        sess = PreparationSession(device=device, compile_workers=0, autotune=False)
        dist.barrier()
        prep_result = sess.prepare(
            (
                plan.request(
                    name="dma_ag",
                    prepare_call=lambda st: prepared_call(
                        st, inp=probe_in, out=probe_out
                    ),
                ),
            )
        )
        dist.barrier()
        dma_stream = torch.cuda.Stream(device=device, priority=-1)
        compute_a = torch.randn((1024, 1024), dtype=torch.bfloat16, device=device)
        compute_b = torch.randn((1024, 1024), dtype=torch.bfloat16, device=device)
        compute_c = torch.empty((1024, 1024), dtype=torch.bfloat16, device=device)
        torch.mm(compute_a, compute_b, out=compute_c)
        torch.cuda.synchronize(device)
        ev0, ev1 = torch.cuda.Event(), torch.cuda.Event()

        cases = [
            ((8, 5120), torch.bfloat16),
            ((512, 5120), torch.bfloat16),
            ((2048, 2688), torch.bfloat16),
            ((2048, 5120), torch.bfloat16),
            ((512, 5120), torch.float16),
            ((256, 5120), torch.float32),
        ]
        for shape, dtype in cases:
            inp = _make_distinct_payload(shape, dtype, device, rank, 1)
            out = torch.empty((world_size, *shape), dtype=dtype, device=device)
            ref = _ref_all_gather(inp, world_size)

            _poison_scratch(dma, rank, world_size)
            with torch.cuda.stream(dma_stream):
                out.view(torch.uint8).fill_(0xFF)
            torch.cuda.synchronize(device)
            dist.barrier()
            before_eager = torch.cuda.memory_stats(device)
            with torch.cuda.stream(dma_stream):
                dma.all_gather(inp, plan=plan, out=out)
            torch.cuda.synchronize(device)
            after_eager = torch.cuda.memory_stats(device)
            _assert_zero_allocs(before_eager, after_eager)
            _assert_gather_equal(out, ref)

            _poison_scratch(dma, rank, world_size)
            graph = torch.cuda.CUDAGraph()
            active_graphs.append(graph)
            dma_stream.wait_stream(torch.cuda.current_stream(device))
            with (
                sess.capture(),
                dma.capture(stream=dma_stream),
                torch.cuda.graph(graph, stream=dma_stream),
            ):
                dma.all_gather(inp, plan=plan, out=out)
            for step in range(2, 6):
                inp.copy_(_make_distinct_payload(shape, dtype, device, rank, step))
                out.view(torch.uint8).fill_(0xFF)
                ref = _ref_all_gather(inp, world_size)
                torch.cuda.synchronize(device)
                dist.barrier()
                before_replay = torch.cuda.memory_stats(device)
                with torch.cuda.stream(dma_stream):
                    graph.replay()
                torch.cuda.synchronize(device)
                after_replay = torch.cuda.memory_stats(device)
                _assert_zero_allocs(before_replay, after_replay)
                _assert_gather_equal(out, ref)
            graph.reset()
            active_graphs.remove(graph)

            g_ov = torch.cuda.CUDAGraph()
            active_graphs.append(g_ov)
            with sess.capture(), dma.capture(stream=dma_stream), torch.cuda.graph(g_ov):
                cap_stream = torch.cuda.current_stream(device)
                ev0.record(cap_stream)
                with torch.cuda.stream(dma_stream):
                    dma_stream.wait_event(ev0)
                    dma.all_gather(inp, plan=plan, out=out)
                    ev1.record(dma_stream)
                torch.mm(compute_a, compute_b, out=compute_c)
                cap_stream.wait_event(ev1)
            for step in range(10, 13):
                inp.copy_(_make_distinct_payload(shape, dtype, device, rank, step))
                out.view(torch.uint8).fill_(0xFF)
                ref = _ref_all_gather(inp, world_size)
                torch.cuda.synchronize(device)
                dist.barrier()
                before_ov = torch.cuda.memory_stats(device)
                g_ov.replay()
                torch.cuda.synchronize(device)
                after_ov = torch.cuda.memory_stats(device)
                _assert_zero_allocs(before_ov, after_ov)
                _assert_gather_equal(out, ref)
            g_ov.reset()
            active_graphs.remove(g_ov)

        # Back-to-back multi-shape graphs + explicit pieces=(1, 4) checks.
        saved_override = dma._pieces_override
        try:
            for pieces_override in (1, 4):
                dma._pieces_override = pieces_override
                inputs = [
                    _make_distinct_payload(
                        shape,
                        torch.bfloat16,
                        device,
                        rank,
                        step,
                        pieces=pieces_override,
                    )
                    for shape, step in zip(
                        ((2048, 5120), (512, 5120)),
                        (200 + pieces_override, 300 + pieces_override),
                        strict=True,
                    )
                ]
                outputs = [inp.new_empty((world_size, *inp.shape)) for inp in inputs]
                references = [_ref_all_gather(inp, world_size) for inp in inputs]
                _poison_scratch(dma, rank, world_size)
                gp = torch.cuda.CUDAGraph()
                active_graphs.append(gp)
                dma_stream.wait_stream(torch.cuda.current_stream(device))
                with (
                    sess.capture(),
                    dma.capture(stream=dma_stream),
                    torch.cuda.graph(gp, stream=dma_stream),
                ):
                    for inp, out in zip(inputs, outputs, strict=True):
                        dma.all_gather(inp, plan=plan, out=out)
                with torch.cuda.stream(dma_stream):
                    for out in outputs:
                        out.view(torch.uint8).fill_(0xFF)
                torch.cuda.synchronize(device)
                dist.barrier()
                before_gp = torch.cuda.memory_stats(device)
                with torch.cuda.stream(dma_stream):
                    gp.replay()
                torch.cuda.synchronize(device)
                after_gp = torch.cuda.memory_stats(device)
                _assert_zero_allocs(before_gp, after_gp)
                for out, ref in zip(outputs, references, strict=True):
                    _assert_gather_equal(out, ref)
                gp.reset()
                active_graphs.remove(gp)
        finally:
            dma._pieces_override = saved_override
        dist.barrier()
    finally:
        for graph in active_graphs:
            graph.reset()
        if prep_result is not None:
            prep_result.close()
        if sess is not None:
            sess.close()
        if dma is not None:
            dma.close()
        dist.destroy_process_group()


def _unbarriered_torture_worker(
    rank: int, world_size: int, port: int, wire_mode: str
) -> None:
    """Unbarriered multi-iteration CUDA-graph torture test on a shared DMA channel.

    Runs repeated all_gather and interleaved all_gather <-> all_reduce graphs
    with NO host synchronize() and NO dist.barrier() between replay iterations,
    under asymmetric GDDR7 bandwidth contention on a non-neighbor rank to
    aggressively stress local_stream D2D placement vs remote P2P writes.
    """
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    dma = None
    sess = None
    prep_result = None
    active_graphs: list[torch.cuda.CUDAGraph] = []
    try:
        max_bytes = world_size * 2048 * 5120 * 2
        dma = PCIeDmaAllReduce(
            exchange_group=dist.group.WORLD,
            max_bytes=max_bytes,
            device=device,
            fp8=wire_mode,
        )
        probe_shape = (world_size * 64, 5120)
        probe_in = torch.zeros(probe_shape, dtype=torch.bfloat16, device=device)
        probe_out = torch.empty_like(probe_in)
        plan = dma_plan(
            query_from_metadata(dma, shape=probe_shape, dtype=torch.bfloat16),
            runtime=dma,
        )
        sess = PreparationSession(device=device, compile_workers=0, autotune=False)
        dist.barrier()
        prep_result = sess.prepare(
            (
                plan.request(
                    name="dma_torture",
                    prepare_call=lambda st: prepared_call(
                        st, inp=probe_in, out=probe_out
                    ),
                ),
            )
        )
        dist.barrier()

        dma_stream = torch.cuda.Stream(device=device, priority=-1)
        stress_stream = torch.cuda.Stream(device=device, priority=-1)
        ev_start, ev_end = torch.cuda.Event(), torch.cuda.Event()
        slow_rank = world_size // 2

        # Heavy GDDR7-saturating elementwise traffic on slow_rank to widen the
        # local_stream D2D completion window behind ring forwarding.
        bw_a = torch.ones((64 << 20,), dtype=torch.bfloat16, device=device)
        bw_b = torch.ones((64 << 20,), dtype=torch.bfloat16, device=device)
        bw_c = torch.empty_like(bw_a)

        ag_shape = (2048, 2688)
        ag_in_even = torch.full(
            ag_shape, float(rank + 1), dtype=torch.bfloat16, device=device
        )
        ag_in_odd = torch.full(
            ag_shape, float(-(rank + 1)), dtype=torch.bfloat16, device=device
        )
        ag_in = ag_in_even.clone()
        ag_out = torch.empty(
            (world_size, *ag_shape), dtype=torch.bfloat16, device=device
        )
        exp_ag_even = torch.stack(
            [
                torch.full(ag_shape, float(r + 1), dtype=torch.bfloat16, device=device)
                for r in range(world_size)
            ],
            dim=0,
        )
        exp_ag_odd = -exp_ag_even

        # 1. Repeated unbarriered all_gather CUDA-graph replay (60 iterations).
        iters = 60
        ag_bad = torch.zeros(iters, dtype=torch.int64, device=device)
        torch.cuda.synchronize(device)
        dist.barrier()
        g_ag = torch.cuda.CUDAGraph()
        active_graphs.append(g_ag)
        dma_stream.wait_stream(torch.cuda.current_stream(device))
        with (
            sess.capture(),
            dma.capture(stream=dma_stream),
            torch.cuda.graph(g_ag, stream=dma_stream),
        ):
            ev_start.record(dma_stream)
            if rank == slow_rank:
                with torch.cuda.stream(stress_stream):
                    stress_stream.wait_event(ev_start)
                    for _ in range(4):
                        torch.add(bw_a, bw_b, out=bw_c)
                    ev_end.record(stress_stream)
            dma.all_gather(ag_in, plan=plan, out=ag_out)
            if rank == slow_rank:
                dma_stream.wait_event(ev_end)
        torch.cuda.synchronize(device)
        dist.barrier()

        # Verify zero CUDA allocator activity across unbarriered graph replays.
        torch.cuda.synchronize(device)
        dist.barrier()
        before_ag_stats = torch.cuda.memory_stats(device)
        with torch.cuda.stream(dma_stream):
            for it in range(16):
                ag_in.copy_(ag_in_even if it % 2 == 0 else ag_in_odd)
                ag_out.view(torch.uint8).fill_(0xFF)
                g_ag.replay()
        torch.cuda.synchronize(device)
        after_ag_stats = torch.cuda.memory_stats(device)
        _assert_zero_allocs(before_ag_stats, after_ag_stats)

        # Full 60-iteration unbarriered torture loop validating every iteration on device.
        dist.barrier()
        with torch.cuda.stream(dma_stream):
            for it in range(iters):
                even = it % 2 == 0
                ag_in.copy_(ag_in_even if even else ag_in_odd)
                ag_out.view(torch.uint8).fill_(0xFF)
                g_ag.replay()
                ag_bad[it] = (ag_out != (exp_ag_even if even else exp_ag_odd)).sum()
        torch.cuda.synchronize(device)
        assert int(ag_bad.sum().item()) == 0, (
            f"rank {rank} mode={wire_mode!r}: repeated unbarriered all_gather corrupted "
            f"{int((ag_bad > 0).sum().item())}/{iters} iters (max={int(ag_bad.max().item())})"
        )
        g_ag.reset()
        active_graphs.remove(g_ag)

        # 2. Unbarriered interleaved all_gather -> all_reduce on the same channel
        #    (60 iterations, NO sync/barrier between replays).
        ar_shape = (world_size * 1024, 2688)
        ar_in_even = torch.full(
            ar_shape, float(rank + 1), dtype=torch.bfloat16, device=device
        )
        ar_in_odd = torch.full(
            ar_shape, float(2 * (rank + 1)), dtype=torch.bfloat16, device=device
        )
        ar_in = ar_in_even.clone()
        ar_out = torch.empty_like(ar_in)
        even_sum = float(sum(r + 1 for r in range(world_size)))
        odd_sum = 2.0 * even_sum
        # Compressed codecs (E4M3 / MXFP8) may round sums above 16 slightly;
        # a small absolute band catches any scratch/flag corruption while
        # accommodating valid quantization rounding on any supported world size.
        ar_tol = 0.0 if not wire_mode else max(0.5, 0.0625 * odd_sum)

        ag_bad.zero_()
        ar_bad = torch.zeros(iters, dtype=torch.int64, device=device)
        torch.cuda.synchronize(device)
        dist.barrier()
        g_mix = torch.cuda.CUDAGraph()
        active_graphs.append(g_mix)
        dma_stream.wait_stream(torch.cuda.current_stream(device))
        with (
            sess.capture(),
            dma.capture(stream=dma_stream),
            torch.cuda.graph(g_mix, stream=dma_stream),
        ):
            ev_start.record(dma_stream)
            if rank == slow_rank:
                with torch.cuda.stream(stress_stream):
                    stress_stream.wait_event(ev_start)
                    for _ in range(4):
                        torch.add(bw_a, bw_b, out=bw_c)
                    ev_end.record(stress_stream)
            dma.all_gather(ag_in, plan=plan, out=ag_out)
            dma.all_reduce(ar_in, plan=plan, out=ar_out)
            if rank == slow_rank:
                dma_stream.wait_event(ev_end)
        torch.cuda.synchronize(device)
        dist.barrier()

        # Verify zero CUDA allocator activity across unbarriered interleaved replays.
        torch.cuda.synchronize(device)
        dist.barrier()
        before_mix_stats = torch.cuda.memory_stats(device)
        with torch.cuda.stream(dma_stream):
            for it in range(16):
                even = it % 2 == 0
                ag_in.copy_(ag_in_even if even else ag_in_odd)
                ar_in.copy_(ar_in_even if even else ar_in_odd)
                ag_out.view(torch.uint8).fill_(0xFF)
                ar_out.view(torch.uint8).fill_(0xFF)
                g_mix.replay()
        torch.cuda.synchronize(device)
        after_mix_stats = torch.cuda.memory_stats(device)
        _assert_zero_allocs(before_mix_stats, after_mix_stats)

        # Full 60-iteration unbarriered interleaved AG->AR validation loop.
        dist.barrier()
        with torch.cuda.stream(dma_stream):
            for it in range(iters):
                even = it % 2 == 0
                ag_in.copy_(ag_in_even if even else ag_in_odd)
                ar_in.copy_(ar_in_even if even else ar_in_odd)
                ag_out.view(torch.uint8).fill_(0xFF)
                ar_out.view(torch.uint8).fill_(0xFF)
                g_mix.replay()
                ag_bad[it] = (ag_out != (exp_ag_even if even else exp_ag_odd)).sum()
                ar_bad[it] = (
                    (ar_out - (even_sum if even else odd_sum)).abs() > ar_tol
                ).sum()
        torch.cuda.synchronize(device)
        assert int(ag_bad.sum().item()) == 0, (
            f"rank {rank} mode={wire_mode!r}: interleaved AG->AR corrupted AG in "
            f"{int((ag_bad > 0).sum().item())}/{iters} iters (max={int(ag_bad.max().item())})"
        )
        assert int(ar_bad.sum().item()) == 0, (
            f"rank {rank} mode={wire_mode!r}: interleaved AG->AR corrupted AR in "
            f"{int((ar_bad > 0).sum().item())}/{iters} iters (max={int(ar_bad.max().item())})"
        )
        g_mix.reset()
        active_graphs.remove(g_mix)

        # 3. Reverse direction with mismatched chunk/piece counts:
        #    all_reduce(chunks=1 -> ag_slot overlaps AG slots) -> all_gather(pieces=4)
        #    back-to-back without sync/barrier to verify exit DONE prevents flag clobber/hang.
        if wire_mode in ("a2a", "i8_a2a", "mx_a2a"):
            saved_pieces = dma._pieces_override
            saved_chunks = dma._a2a_chunks_override
            try:
                dma._pieces_override = 4
                dma._a2a_chunks_override = 1
                rev_iters = 40
                rev_ag_shape = (256, 5120)
                rev_ag_in_even = torch.full(
                    rev_ag_shape, float(rank + 1), dtype=torch.bfloat16, device=device
                )
                rev_ag_in_odd = -rev_ag_in_even
                rev_ag_in = rev_ag_in_even.clone()
                rev_ag_out = torch.empty(
                    (world_size, *rev_ag_shape), dtype=torch.bfloat16, device=device
                )
                exp_rev_ag_even = torch.stack(
                    [
                        torch.full(
                            rev_ag_shape,
                            float(r + 1),
                            dtype=torch.bfloat16,
                            device=device,
                        )
                        for r in range(world_size)
                    ],
                    dim=0,
                )
                exp_rev_ag_odd = -exp_rev_ag_even

                rev_ag_bad = torch.zeros(rev_iters, dtype=torch.int64, device=device)
                rev_ar_bad = torch.zeros(rev_iters, dtype=torch.int64, device=device)
                torch.cuda.synchronize(device)
                dist.barrier()
                g_rev = torch.cuda.CUDAGraph()
                active_graphs.append(g_rev)
                dma_stream.wait_stream(torch.cuda.current_stream(device))
                with (
                    sess.capture(),
                    dma.capture(stream=dma_stream),
                    torch.cuda.graph(g_rev, stream=dma_stream),
                ):
                    ev_start.record(dma_stream)
                    if rank == slow_rank:
                        with torch.cuda.stream(stress_stream):
                            stress_stream.wait_event(ev_start)
                            for _ in range(4):
                                torch.add(bw_a, bw_b, out=bw_c)
                            ev_end.record(stress_stream)
                    dma.all_reduce(ar_in, plan=plan, out=ar_out)
                    dma.all_gather(rev_ag_in, plan=plan, out=rev_ag_out)
                    if rank == slow_rank:
                        dma_stream.wait_event(ev_end)
                torch.cuda.synchronize(device)
                dist.barrier()
                with torch.cuda.stream(dma_stream):
                    for it in range(rev_iters):
                        even = it % 2 == 0
                        ar_in.copy_(ar_in_even if even else ar_in_odd)
                        rev_ag_in.copy_(rev_ag_in_even if even else rev_ag_in_odd)
                        ar_out.view(torch.uint8).fill_(0xFF)
                        rev_ag_out.view(torch.uint8).fill_(0xFF)
                        g_rev.replay()
                        rev_ar_bad[it] = (
                            (ar_out - (even_sum if even else odd_sum)).abs() > ar_tol
                        ).sum()
                        rev_ag_bad[it] = (
                            rev_ag_out != (exp_rev_ag_even if even else exp_rev_ag_odd)
                        ).sum()
                torch.cuda.synchronize(device)
                assert int(rev_ar_bad.sum().item()) == 0, (
                    f"rank {rank} mode={wire_mode!r}: AR(chunks=1)->AG(pieces=4) corrupted AR"
                )
                assert int(rev_ag_bad.sum().item()) == 0, (
                    f"rank {rank} mode={wire_mode!r}: AR(chunks=1)->AG(pieces=4) corrupted AG"
                )
                g_rev.reset()
                active_graphs.remove(g_rev)
            finally:
                dma._pieces_override = saved_pieces
                dma._a2a_chunks_override = saved_chunks

        dist.barrier()
    finally:
        for graph in active_graphs:
            graph.reset()
        if prep_result is not None:
            prep_result.close()
        if sess is not None:
            sess.close()
        if dma is not None:
            dma.close()
        dist.destroy_process_group()


def _spawn_with_timeout(fn, args: tuple, nprocs: int, timeout_s: float = 90.0) -> None:
    workers = mp.spawn(fn, args=args, nprocs=nprocs, join=False)
    finished = False
    deadline = time.monotonic() + timeout_s
    try:
        while time.monotonic() < deadline:
            if workers.join(timeout=1.0):
                finished = True
                return
        raise TimeoutError(
            f"PCIe DMA multi-GPU test timed out after {timeout_s:.0f}s (possible hang)"
        )
    finally:
        if not finished:
            for process in workers.processes:
                if process.is_alive():
                    process.kill()
            for process in workers.processes:
                process.join(timeout=5)


@_skip_unless_pcie_dma_gpu
def test_pcie_dma_all_gather_gpu() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    world_size = _configured_world_size(default=4)
    if torch.cuda.device_count() < world_size:
        pytest.skip(
            f"need {world_size} CUDA devices, found {torch.cuda.device_count()}"
        )
    _spawn_with_timeout(_worker, (world_size, _free_port()), nprocs=world_size)


@_skip_unless_pcie_dma_gpu
@pytest.mark.parametrize("wire_mode", ["", "a2a", "mx_a2a"])
def test_pcie_dma_all_gather_unbarriered_torture_gpu(wire_mode: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    world_size = _configured_world_size(default=4)
    if torch.cuda.device_count() < world_size:
        pytest.skip(
            f"need {world_size} CUDA devices, found {torch.cuda.device_count()}"
        )
    if world_size == 16 and wire_mode:
        pytest.skip("TP16 4x4 ring supports lossless wire mode only")
    _spawn_with_timeout(
        _unbarriered_torture_worker,
        (world_size, _free_port(), wire_mode),
        nprocs=world_size,
    )
