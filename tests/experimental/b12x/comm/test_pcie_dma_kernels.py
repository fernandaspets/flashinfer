"""CPU-only dispatch tests for the CuTe PCIe-DMA kernel facade."""

from __future__ import annotations

import pytest
import torch

from b12x.comm.pcie import _dma_kernels as dma_kernels
from b12x.comm.pcie import pcie_dma


@pytest.mark.parametrize("world_size", [1, 5, 7, 9, 11, 12, 14])
def test_dma_rejects_unreviewed_world_sizes_before_backend_setup(
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
) -> None:
    monkeypatch.setattr(pcie_dma.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(pcie_dma.dist, "get_world_size", lambda group: world_size)

    def unexpected_backend_setup(*_args, **_kwargs):
        raise AssertionError("backend setup must not run for an unreviewed world size")

    monkeypatch.setattr(pcie_dma, "_load_kernels", unexpected_backend_setup)

    with pytest.raises(ValueError, match="reviewed world sizes"):
        pcie_dma.PCIeDmaAllReduce(
            exchange_group=object(),
            device="cuda:0",
            max_bytes=4096,
        )


def test_dma_reviewed_world_sizes_match_tp10_accumulator_limit() -> None:
    assert pcie_dma.SUPPORTED_WORLD_SIZES == (2, 3, 4, 6, 8, 10, 16)
    ring_fp8_worlds = tuple(w for w in pcie_dma.SUPPORTED_WORLD_SIZES if w != 16)
    assert max(ring_fp8_worlds) - 1 == 9


def test_dequant_accum_nine_sources_uses_a_separate_abi(monkeypatch) -> None:
    compiled: list[tuple[str, tuple[object, ...], object, tuple[object, ...]]] = []

    def fake_compile(kernel_id, key, launch, *args):
        compiled.append((kernel_id, key, launch, args))
        return object()

    monkeypatch.setattr(dma_kernels, "_compile", fake_compile)
    dma_kernels._compiled_dequant_accum.cache_clear()
    try:
        dma_kernels._compiled_dequant_accum("e4m3", 8)
        dma_kernels._compiled_dequant_accum("e4m3", 9)
    finally:
        dma_kernels._compiled_dequant_accum.cache_clear()

    legacy_id, legacy_key, legacy_launch, legacy_args = compiled[0]
    tp10_id, tp10_key, tp10_launch, tp10_args = compiled[1]
    assert legacy_id == tp10_id == "comm.pcie_dma.dequant_accum"
    assert legacy_key == ("e4m3", 8)
    assert tp10_key == ("e4m3", 9)
    assert type(legacy_launch) is dma_kernels._DequantAccumLaunch
    assert type(tp10_launch) is dma_kernels._DequantAccum9Launch
    # out + input + N payloads + N scales + blocks + grid_x
    assert len(legacy_args) == 20
    assert len(tp10_args) == 22


def test_dequant_accum_dispatch_preserves_legacy_padding_and_accepts_nine(
    monkeypatch,
) -> None:
    launches: list[tuple[str, int, tuple[object, ...]]] = []

    def fake_legacy(*args):
        launches.append(("e4m3", 7, args))

    def fake_tp10(*args):
        launches.append(("mx", 9, args))

    monkeypatch.setattr(
        dma_kernels, "_ptr", lambda _dtype, address, _align: int(address)
    )
    monkeypatch.setattr(dma_kernels, "current_cuda_stream", lambda: 99)
    legacy = dma_kernels.DmaKernels(ipc=None)
    legacy.install(
        dma_kernels.DmaLaunchers(
            set_flag=object(),
            wait_flag=object(),
            add=(),
            wait_add=(),
            dequant_accum=fake_legacy,
        )
    )
    tp10 = dma_kernels.DmaKernels(ipc=None)
    tp10.install(
        dma_kernels.DmaLaunchers(
            set_flag=object(),
            wait_flag=object(),
            add=(),
            wait_add=(),
            dequant_accum=fake_tp10,
        )
    )
    legacy._dequant_accum(
        "e4m3",
        1,
        2,
        list(range(100, 107)),
        list(range(200, 207)),
        256,
    )
    tp10._dequant_accum(
        "mx",
        3,
        4,
        list(range(300, 309)),
        list(range(400, 409)),
        256,
    )

    legacy_codec, legacy_nsrc, legacy_args = launches[0]
    assert (legacy_codec, legacy_nsrc) == ("e4m3", 7)
    assert legacy_args[2:10] == (*range(100, 107), 100)
    assert legacy_args[10:18] == (*range(200, 207), 200)
    assert legacy_args[18:] == (2, 1, 99)

    tp10_codec, tp10_nsrc, tp10_args = launches[1]
    assert (tp10_codec, tp10_nsrc) == ("mx", 9)
    assert tp10_args[2:11] == tuple(range(300, 309))
    assert tp10_args[11:20] == tuple(range(400, 409))
    assert tp10_args[20:] == (2, 1, 99)


@pytest.mark.parametrize("nsrc", [0, 10])
def test_dequant_accum_rejects_source_counts_outside_tp10(nsrc: int) -> None:
    payloads = list(range(100, 100 + nsrc))
    scales = list(range(200, 200 + nsrc))
    with pytest.raises(ValueError, match="requires 1..9 sources"):
        dma_kernels.DmaKernels(ipc=None)._dequant_accum(
            "e4m3", 1, 2, payloads, scales, 128
        )


def test_dequant_accum_rejects_mismatched_pointer_counts() -> None:
    with pytest.raises(ValueError, match="source counts must match"):
        dma_kernels.DmaKernels(ipc=None)._dequant_accum(
            "e4m3", 1, 2, [100] * 9, [200] * 8, 128
        )


def test_dma_sm_copy_dispatches_aligned_and_falls_back_unaligned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sm_calls: list[tuple[object, ...]] = []
    ce_calls: list[tuple[int, int, int, int]] = []

    class FakeIpc:
        def cudaMemcpyAsync(self, dst: int, src: int, nbytes: int, stream: int) -> None:
            ce_calls.append((dst, src, nbytes, stream))

    monkeypatch.setattr(
        dma_kernels, "_ptr", lambda _dtype, address, _align: int(address)
    )
    monkeypatch.setattr(dma_kernels, "current_cuda_stream", lambda: 77)

    kernels = dma_kernels.DmaKernels(ipc=FakeIpc())
    kernels.install(
        dma_kernels.DmaLaunchers(
            set_flag=object(),
            wait_flag=object(),
            add=(),
            wait_add=(),
            sm_copy=lambda *args: sm_calls.append(args),
        )
    )

    # 16-byte aligned pointers & size dispatch to the SM copy launcher.
    kernels.dma_sm_copy(0x1000, 0x2000, 65536)
    assert len(sm_calls) == 1
    assert sm_calls[0] == (0x1000, 0x2000, 4096, 16, 77)
    assert not ce_calls

    # Unaligned size or pointer falls back transparently to cudaMemcpyAsync.
    kernels.dma_sm_copy(0x1000, 0x2000, 24)
    kernels.dma_sm_copy(0x1008, 0x2000, 64)
    assert ce_calls == [(0x1000, 0x2000, 24, 77), (0x1008, 0x2000, 64, 77)]

    # Missing sm_copy launcher also falls back cleanly.
    fallback = dma_kernels.DmaKernels(ipc=FakeIpc())
    fallback.install(
        dma_kernels.DmaLaunchers(
            set_flag=object(),
            wait_flag=object(),
            add=(),
            wait_add=(),
        )
    )
    fallback.dma_sm_copy(0x3000, 0x4000, 128)
    assert ce_calls[-1] == (0x3000, 0x4000, 128, 77)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_dma_wait_prev_flag_zero_init_blocking_wraparound_and_graph_replay() -> None:
    import time

    launchers = dma_kernels.compile_launchers(world_size=4, wire_mode="")
    assert launchers.wait_prev_flag is not None
    assert launchers.wait_prev_flag in launchers.__b12x_dependencies__

    kernels = dma_kernels.DmaKernels(ipc=None)
    kernels.install(launchers)

    flag = torch.zeros(4, dtype=torch.int32, device="cuda")
    send_c = torch.zeros(4, dtype=torch.int32, device="cuda")
    wait_c = torch.zeros(4, dtype=torch.int32, device="cuda")

    # Call 1 passes immediately on zero-initialized flag & counter.
    kernels.dma_wait_prev_flag(flag.data_ptr(), wait_c.data_ptr())
    torch.cuda.synchronize()
    assert int(wait_c[0].item()) == 1
    assert int(flag[0].item()) == 0

    # Call 1 publish -> Call 2 wait_prev consumes 1.
    kernels.dma_set_flag(flag.data_ptr(), send_c.data_ptr())
    kernels.dma_wait_prev_flag(flag.data_ptr(), wait_c.data_ptr())
    torch.cuda.synchronize()
    assert int(send_c[0].item()) == 1 and int(wait_c[0].item()) == 2

    # Call 3 wait_prev (expects 2) must block until publish writes 2.
    s_wait = torch.cuda.Stream()
    s_pub = torch.cuda.Stream()
    done_ev = torch.cuda.Event()
    with torch.cuda.stream(s_wait):
        kernels.dma_wait_prev_flag(flag.data_ptr(), wait_c.data_ptr())
        done_ev.record(s_wait)
    time.sleep(0.015)
    assert not done_ev.query()
    with torch.cuda.stream(s_pub):
        kernels.dma_set_flag(flag.data_ptr(), send_c.data_ptr())
    s_wait.synchronize()
    s_pub.synchronize()
    assert done_ev.query()
    assert int(send_c[0].item()) == 2 and int(wait_c[0].item()) == 3

    # Signed 32-bit wraparound across 0xFFFFFFFF -> 0 -> 1.
    flag_u = flag.view(torch.uint32)
    send_u = send_c.view(torch.uint32)
    wait_u = wait_c.view(torch.uint32)
    flag_u[1] = 0xFFFFFFFE
    send_u[1] = 0xFFFFFFFE
    wait_u[1] = 0xFFFFFFFE
    for _ in range(5):
        kernels.dma_wait_prev_flag(flag.data_ptr() + 4, wait_c.data_ptr() + 4)
        kernels.dma_set_flag(flag.data_ptr() + 4, send_c.data_ptr() + 4)
    torch.cuda.synchronize()
    assert int(send_u[1].item()) == 3
    assert int(wait_u[1].item()) == 3
    assert int(flag_u[1].item()) == 3

    # Self-contained CUDAGraph capture + 50 replays starting from zero-init.
    g_flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    g_send = torch.zeros(1, dtype=torch.int32, device="cuda")
    g_wait = torch.zeros(1, dtype=torch.int32, device="cuda")
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        kernels.dma_wait_prev_flag(g_flag.data_ptr(), g_wait.data_ptr())
        kernels.dma_set_flag(g_flag.data_ptr(), g_send.data_ptr())
    g_flag.zero_()
    g_send.zero_()
    g_wait.zero_()
    for _ in range(50):
        g.replay()
    torch.cuda.synchronize()
    assert int(g_flag[0].item()) == 50
    assert int(g_send[0].item()) == 50
    assert int(g_wait[0].item()) == 50


def test_ring_deferred_done_wait_interleaved_ops_cpu_dag(monkeypatch) -> None:
    """Verify deferred done-wait across interleaved AG -> RS -> AR -> A2A -> AG on 4 ranks."""
    import ctypes
    from contextlib import contextmanager
    from types import SimpleNamespace

    from b12x.comm.pcie._dma_preparation import _DmaExecutionState
    from b12x.comm.pcie.pcie_dma import (
        FLAG_SLOTS,
        FLAG_STRIDE,
        MAX_PIECES,
        PCIeDmaAllReduce,
    )

    world = 4
    shard_elems = 128
    shard_bytes = shard_elems * 2
    shard_capacity = max(shard_bytes, 256)
    flags_bytes = FLAG_SLOTS * FLAG_STRIDE
    slabs = [
        torch.zeros(flags_bytes + 2 * (world - 1) * shard_capacity, dtype=torch.uint8)
        for _ in range(world)
    ]
    flags_base = [s.data_ptr() for s in slabs]
    scratch_base = [s.data_ptr() + flags_bytes for s in slabs]

    class _Ev:
        def __init__(self, name, log):
            self.name, self.log = name, log

        def record(self, stream):
            self.log.append(("record_event", stream.name, self.name))

    class _St:
        def __init__(self, name, log):
            self.name, self.log = name, log

        def wait_event(self, ev):
            self.log.append(("wait_event", self.name, ev.name))

        def wait_stream(self, other):
            self.log.append(("wait_stream", self.name, other.name))

    class _RecKernels:
        def __init__(self, cur, log):
            self.cur, self.log = cur, log

        def dma_copy(self, dst, src, n):
            self.log.append(("copy", self.cur().name, dst, src, n))

        def dma_sm_copy(self, dst, src, n):
            self.log.append(("sm_copy", self.cur().name, dst, src, n))

        def dma_set_flag(self, f, c):
            self.log.append(("set_flag", self.cur().name, f, c))

        def dma_wait_flag(self, f, c):
            self.log.append(("wait_flag", self.cur().name, f, c))

        def dma_wait_prev_flag(self, f, c):
            self.log.append(("wait_prev_flag", self.cur().name, f, c))

        def dma_add(self, dst, a, b, elems, dtype_code, **kw):
            self.log.append(("add", self.cur().name, dst, a, b, elems, dtype_code))

        dma_quant = dma_dequant_store = dma_dequant_add_quant = None

    channels, states, logs = [], [], [[] for _ in range(world)]
    active = [None] * world
    for r in range(world):
        ch = PCIeDmaAllReduce.__new__(PCIeDmaAllReduce)
        ch.rank, ch.world_size = r, world
        ch.device = torch.device("cpu")
        ch.max_bytes = world * shard_capacity
        ch.shard_capacity = shard_capacity
        ch.min_bytes = 0
        ch._fp8 = ""
        ch._fp8_stage = None
        ch._fp8_stage_stride = 0
        ch._pieces_override = 1
        ch._a2a_chunks_override = 0
        ch._closed = False
        ch._capture_context_depth = 0
        ch._eager_replays = {}
        ch._flags_base = list(flags_base)
        ch._scratch_base = list(scratch_base)
        ch._scratch_u8_views = [
            slabs[r][
                flags_bytes + s * shard_capacity : flags_bytes
                + (s + 1) * shard_capacity
            ]
            for s in range(world - 1)
        ]
        ch._send_counters = torch.zeros(FLAG_SLOTS, dtype=torch.int32)
        ch._wait_counters = torch.zeros(FLAG_SLOTS, dtype=torch.int32)
        ch._wait_done = torch.zeros(FLAG_SLOTS, dtype=torch.int32)
        ch._send_counters_base = ch._send_counters.data_ptr()
        ch._wait_counters_base = ch._wait_counters.data_ptr()
        ch._wait_done_base = ch._wait_done.data_ptr()
        ch._copy_stream = _St("copy", logs[r])
        ch._flag_stream = _St("flag", logs[r])
        ch._ag_copy_stream = _St("local", logs[r])
        ch._ag_flag_stream = _St("ag_flag", logs[r])
        ch._input_ready = _Ev("input_ready", logs[r])
        ch._ag_ready = _Ev("ag_ready", logs[r])
        ch._piece_events = [_Ev(f"add_{p}", logs[r]) for p in range(MAX_PIECES)]
        ch._copied_events = [
            _Ev(f"cp_{i}", logs[r]) for i in range(2 * (world - 1) * MAX_PIECES)
        ]
        ch._sent_events = [
            _Ev(f"sent_{i}", logs[r]) for i in range(2 * (world - 1) * MAX_PIECES)
        ]
        ch._kernels = _RecKernels(lambda r=r: active[r], logs[r])

        st = _DmaExecutionState(
            query=SimpleNamespace(rank=r, world_size=world), runtime=ch, launchers=None
        )
        channels.append(ch)
        states.append(st)

    cur_rank = [0]

    @contextmanager
    def _fake_ctx(stream):
        r = cur_rank[0]
        prev = active[r]
        active[r] = stream
        try:
            yield
        finally:
            active[r] = prev

    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d: active[cur_rank[0]])
    monkeypatch.setattr(torch.cuda, "stream", _fake_ctx)

    def _exec_flag(op, fptr, cptr):
        c = ctypes.c_uint32.from_address(cptr)
        f = ctypes.c_uint32.from_address(fptr)
        if op == "set_flag":
            c.value = (c.value + 1) & 0xFFFFFFFF
            f.value = c.value
        elif op == "wait_flag":
            c.value = (c.value + 1) & 0xFFFFFFFF
            assert f.value == c.value
        elif op == "wait_prev_flag":
            exp = c.value
            c.value = (exp + 1) & 0xFFFFFFFF
            assert f.value == exp

    done_slot = FLAG_SLOTS - 2
    ring_ops_run = 0
    for op_kind in ("ag", "rs", "ar", "a2a", "ag_scratch", "ag", "rs"):
        for r in range(world):
            logs[r].clear()
            cur_rank[0] = r
            active[r] = _St("main", logs[r])
            if op_kind == "ag":
                states[r].run_all_gather(
                    torch.zeros(shard_elems, dtype=torch.bfloat16),
                    out=torch.zeros(world, shard_elems, dtype=torch.bfloat16),
                )
            elif op_kind == "ag_scratch":
                states[r].run_all_gather_to_scratch(
                    torch.zeros(shard_elems, dtype=torch.bfloat16),
                )
                # Before release, gather must NOT have published done_slot yet.
                assert not any(
                    ev[0] == "set_flag"
                    and ev[2] == channels[r]._flag_ptr((r - 1) % world, done_slot)
                    for ev in logs[r]
                )
                states[r].release_all_gather_scratch()
            elif op_kind == "rs":
                states[r].run_reduce_scatter(
                    torch.zeros(world, shard_elems, dtype=torch.bfloat16),
                    out=torch.zeros(1, shard_elems, dtype=torch.bfloat16),
                )
            elif op_kind == "ar":
                states[r].run(
                    torch.zeros(world * shard_elems, dtype=torch.bfloat16),
                    out=torch.zeros(world * shard_elems, dtype=torch.bfloat16),
                )
            else:
                states[r].run_all_to_all(
                    torch.zeros(world, shard_elems, dtype=torch.bfloat16),
                    out=torch.zeros(world, shard_elems, dtype=torch.bfloat16),
                )
        if op_kind == "a2a":
            # A2A must NOT touch any rank's ring done slot and must keep its own exit wait_flag barrier.
            done_ptrs = {
                channels[peer]._flag_ptr(peer, done_slot) for peer in range(world)
            }
            for r in range(world):
                assert not any(ev[0] == "wait_prev_flag" for ev in logs[r])
                assert logs[r][-1][0] == "wait_flag"
                assert not any(
                    ev[0] in ("set_flag", "wait_flag") and ev[2] in done_ptrs
                    for ev in logs[r]
                )
        else:
            ring_ops_run += 1
            for r in range(world):
                assert logs[r][0] == (
                    "wait_prev_flag",
                    "main",
                    channels[r]._flag_ptr(r, done_slot),
                    channels[r]._wait_counter_ptr(done_slot),
                )
                assert logs[r][1] == ("record_event", "main", "input_ready")
                assert logs[r][-1] == (
                    "set_flag",
                    "main",
                    channels[r]._flag_ptr((r - 1) % world, done_slot),
                    channels[r]._send_counter_ptr(done_slot),
                )
                _exec_flag("wait_prev_flag", logs[r][0][2], logs[r][0][3])
            for r in range(world):
                _exec_flag("set_flag", logs[r][-1][2], logs[r][-1][3])
            for r in range(world):
                assert int(channels[r]._send_counters[done_slot].item()) == ring_ops_run
                assert int(channels[r]._wait_counters[done_slot].item()) == ring_ops_run


def test_ring_reduce_scatter_insufficient_scratch_does_not_advance_done_counter(
    monkeypatch,
) -> None:
    """Validation failure on insufficient _scratch_slots must not launch dma_wait_prev_flag."""
    from types import SimpleNamespace

    from b12x.comm.pcie._dma_preparation import _DmaExecutionState
    from b12x.comm.pcie.pcie_dma import FLAG_SLOTS, FLAG_STRIDE, PCIeDmaAllReduce

    world = 4
    shard_elems = 128
    shard_capacity = 256
    flags_bytes = FLAG_SLOTS * FLAG_STRIDE
    slab = torch.zeros(flags_bytes + (world - 1) * shard_capacity, dtype=torch.uint8)

    ch = PCIeDmaAllReduce.__new__(PCIeDmaAllReduce)
    ch.rank, ch.world_size = 0, world
    ch.device = torch.device("cpu")
    ch.max_bytes = world * shard_capacity
    ch.shard_capacity = shard_capacity
    ch.min_bytes = 0
    ch._scratch_slots = world - 1  # all_reduce_capable=False -> 3 < 2*4 - 3 = 5
    ch._fp8 = ""
    ch._fp8_stage = None
    ch._fp8_stage_stride = 0
    ch._pieces_override = 1
    ch._closed = False
    ch._capture_context_depth = 0
    ch._eager_replays = {}
    ch._flags_base = [slab.data_ptr()] * world
    ch._scratch_base = [slab.data_ptr() + flags_bytes] * world
    ch._send_counters = torch.zeros(FLAG_SLOTS, dtype=torch.int32)
    ch._wait_counters = torch.zeros(FLAG_SLOTS, dtype=torch.int32)
    ch._wait_done = torch.zeros(FLAG_SLOTS, dtype=torch.int32)
    ch._send_counters_base = ch._send_counters.data_ptr()
    ch._wait_counters_base = ch._wait_counters.data_ptr()
    ch._wait_done_base = ch._wait_done.data_ptr()
    ch._copy_stream = object()
    ch._flag_stream = object()
    ch._piece_events = []
    ch._copied_events = []
    ch._sent_events = []
    ch._input_ready = SimpleNamespace(record=lambda _s: calls.append("record"))
    calls: list[str] = []
    ch._kernels = SimpleNamespace(
        dma_wait_prev_flag=lambda *_a: calls.append("wait_prev_flag"),
        dma_set_flag=lambda *_a: calls.append("set_flag"),
    )
    st = _DmaExecutionState(
        query=SimpleNamespace(rank=0, world_size=world), runtime=ch, launchers=None
    )

    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d: object())

    with pytest.raises(ValueError, match="requires at least 5 scratch slots"):
        st.run_reduce_scatter(
            torch.zeros(world, shard_elems, dtype=torch.bfloat16),
            out=torch.zeros(1, shard_elems, dtype=torch.bfloat16),
        )
    assert calls == []
    assert int(ch._wait_counters[FLAG_SLOTS - 2].item()) == 0


def test_prime_prepared_double_invocation_balances_flag_counters(monkeypatch) -> None:
    """Calling _prime_prepared twice keeps flag == send_counter == wait_counter on slot FLAG_SLOTS - 1."""
    import ctypes
    from contextlib import nullcontext
    from types import SimpleNamespace

    from b12x.comm.pcie._dma_preparation import _DmaExecutionState
    from b12x.comm.pcie.pcie_dma import FLAG_SLOTS, FLAG_STRIDE, PCIeDmaAllReduce

    flags_bytes = FLAG_SLOTS * FLAG_STRIDE
    slab = torch.zeros(flags_bytes + 256, dtype=torch.uint8)

    ch = PCIeDmaAllReduce.__new__(PCIeDmaAllReduce)
    ch.rank, ch.world_size = 0, 4
    ch.device = torch.device("cpu")
    ch._use_memop_sync = False
    ch._fp8 = ""
    ch._flags_base = [slab.data_ptr()] * 4
    ch._send_counters = torch.zeros(FLAG_SLOTS, dtype=torch.int32)
    ch._wait_counters = torch.zeros(FLAG_SLOTS, dtype=torch.int32)
    ch._wait_done = torch.zeros(FLAG_SLOTS, dtype=torch.int32)
    ch._send_counters_base = ch._send_counters.data_ptr()
    ch._wait_counters_base = ch._wait_counters.data_ptr()
    ch._wait_done_base = ch._wait_done.data_ptr()

    class _SimKernels:
        def install(self, _launchers):
            pass

        def dma_wait_prev_flag(self, fptr, cptr):
            c = ctypes.c_uint32.from_address(cptr)
            f = ctypes.c_uint32.from_address(fptr)
            exp = c.value
            c.value = (exp + 1) & 0xFFFFFFFF
            assert f.value == exp

        def dma_set_flag(self, fptr, cptr):
            c = ctypes.c_uint32.from_address(cptr)
            f = ctypes.c_uint32.from_address(fptr)
            c.value = (c.value + 1) & 0xFFFFFFFF
            f.value = c.value

        def dma_wait_flag(self, fptr, cptr):
            c = ctypes.c_uint32.from_address(cptr)
            f = ctypes.c_uint32.from_address(fptr)
            c.value = (c.value + 1) & 0xFFFFFFFF
            assert f.value == c.value

        def dma_copy(self, *_a):
            pass

        def dma_sm_copy(self, *_a):
            pass

        def dma_add(self, *_a, wait=None):
            if wait is not None:
                self.dma_wait_flag(wait[0], wait[1])

        def dma_add3(self, *_a, **_kw):
            pass

    ch._kernels = _SimKernels()
    st = _DmaExecutionState(
        query=SimpleNamespace(rank=0, world_size=4), runtime=ch, launchers=None
    )
    monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda _d=None: SimpleNamespace(synchronize=lambda: None),
    )

    slot = FLAG_SLOTS - 1
    flag_val = ctypes.c_uint32.from_address(ch._flag_ptr(0, slot))
    ch._prime_prepared(st)
    assert flag_val.value == 5
    assert int(ch._send_counters[slot].item()) == 5
    assert int(ch._wait_counters[slot].item()) == 5

    ch._prime_prepared(st)
    assert flag_val.value == 10
    assert int(ch._send_counters[slot].item()) == 10
    assert int(ch._wait_counters[slot].item()) == 10


def test_4x4_deferred_done_wait_cpu_dag(monkeypatch) -> None:
    """Verify TP16 4x4 RS/AG/AR deferred done-wait on _DONE_INTRA_SLOT and _DONE_CROSS_SLOT."""
    import ctypes
    from contextlib import contextmanager
    from types import SimpleNamespace

    from b12x.comm.pcie.pcie_dma import (
        FLAG_SLOTS,
        FLAG_STRIDE,
        PCIeDmaAllReduce,
        _DONE_CROSS_SLOT,
        _DONE_INTRA_SLOT,
    )

    world = 16
    shard_elems = 64
    shard_bytes = shard_elems * 2
    shard_capacity = max(shard_bytes, 256)
    flags_bytes = FLAG_SLOTS * FLAG_STRIDE
    slabs = [
        torch.zeros(flags_bytes + 20 * shard_capacity, dtype=torch.uint8)
        for _ in range(world)
    ]
    flags_base = [s.data_ptr() for s in slabs]
    scratch_base = [s.data_ptr() + flags_bytes for s in slabs]

    class _Ev:
        def __init__(self, name, log):
            self.name, self.log = name, log

        def record(self, stream):
            self.log.append(("record_event", stream.name, self.name))

    class _St:
        def __init__(self, name, log):
            self.name, self.log = name, log

        def wait_event(self, ev):
            self.log.append(("wait_event", self.name, ev.name))

        def wait_stream(self, other):
            self.log.append(("wait_stream", self.name, other.name))

    class _RecKernels:
        def __init__(self, cur, log):
            self.cur, self.log = cur, log

        def dma_copy(self, dst, src, n):
            self.log.append(("copy", self.cur().name, dst, src, n))

        def dma_sm_copy(self, dst, src, n):
            self.log.append(("sm_copy", self.cur().name, dst, src, n))

        def dma_set_flag(self, f, c):
            self.log.append(("set_flag", self.cur().name, f, c))

        def dma_wait_flag(self, f, c):
            self.log.append(("wait_flag", self.cur().name, f, c))

        def dma_wait_prev_flag(self, f, c):
            self.log.append(("wait_prev_flag", self.cur().name, f, c))

        def dma_add(self, dst, a, b, elems, dtype_code, **kw):
            self.log.append(("add", self.cur().name, dst, a, b, elems, dtype_code))

    channels, logs = [], [[] for _ in range(world)]
    active = [None] * world
    for r in range(world):
        ch = PCIeDmaAllReduce.__new__(PCIeDmaAllReduce)
        ch.rank, ch.world_size = r, world
        ch.device = torch.device("cpu")
        ch.shard_capacity = shard_capacity
        ch._island, ch._lane = r // 4, r % 4
        ch._intra_nxt = 4 * ch._island + (ch._lane + 1) % 4
        ch._intra_prv = 4 * ch._island + (ch._lane - 1) % 4
        ch._cross_nxt = 4 * ((ch._island + 1) % 4) + ch._lane
        ch._cross_prv = 4 * ((ch._island - 1) % 4) + ch._lane
        ch._pieces_override = 1
        ch._flags_base = list(flags_base)
        ch._scratch_base = list(scratch_base)
        ch._scratch_u8_views = [
            slabs[r][
                flags_bytes + s * shard_capacity : flags_bytes
                + (s + 1) * shard_capacity
            ]
            for s in range(world - 1)
        ]
        ch._local_accum = torch.zeros(8 * shard_capacity, dtype=torch.uint8)
        ch._send_counters = torch.zeros(FLAG_SLOTS, dtype=torch.int32)
        ch._wait_counters = torch.zeros(FLAG_SLOTS, dtype=torch.int32)
        ch._send_counters_base = ch._send_counters.data_ptr()
        ch._wait_counters_base = ch._wait_counters.data_ptr()
        ch._copy_stream = _St("copy", logs[r])
        ch._flag_stream = _St("flag", logs[r])
        ch._input_ready = _Ev("input_ready", logs[r])
        ch._p1_done = _Ev("p1_done", logs[r])
        ch._piece_events = [_Ev(f"p_{i}", logs[r]) for i in range(4)]
        ch._p2_piece_events = [_Ev(f"p2_{i}", logs[r]) for i in range(4)]
        ch._copied_intra = [_Ev(f"ci_{i}", logs[r]) for i in range(8)]
        ch._copied_cross = [_Ev(f"cc_{i}", logs[r]) for i in range(8)]
        ch._sent_intra = [_Ev(f"si_{i}", logs[r]) for i in range(8)]
        ch._sent_cross = [_Ev(f"sc_{i}", logs[r]) for i in range(8)]
        ch._kernels = _RecKernels(lambda r=r: active[r], logs[r])
        channels.append(ch)

    cur_rank = [0]

    @contextmanager
    def _fake_ctx(stream):
        r = cur_rank[0]
        prev = active[r]
        active[r] = stream
        try:
            yield
        finally:
            active[r] = prev

    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d: active[cur_rank[0]])
    monkeypatch.setattr(torch.cuda, "stream", _fake_ctx)

    def _exec_flag(op, fptr, cptr):
        c = ctypes.c_uint32.from_address(cptr)
        f = ctypes.c_uint32.from_address(fptr)
        if op == "set_flag":
            c.value = (c.value + 1) & 0xFFFFFFFF
            f.value = c.value
        elif op == "wait_prev_flag":
            exp = c.value
            c.value = (exp + 1) & 0xFFFFFFFF
            assert f.value == exp

    expected_rounds = 0
    for op_kind in ("rs", "ag", "ar", "rs", "ag"):
        rounds_in_op = 2 if op_kind == "ar" else 1
        for r in range(world):
            logs[r].clear()
            cur_rank[0] = r
            active[r] = _St("main", logs[r])
            if op_kind == "rs":
                channels[r]._run_prepared_reduce_scatter_4x4(
                    torch.zeros(world * shard_elems, dtype=torch.bfloat16),
                    out=torch.zeros(shard_elems, dtype=torch.bfloat16),
                )
            elif op_kind == "ag":
                channels[r]._run_prepared_all_gather_4x4(
                    torch.zeros(shard_elems, dtype=torch.bfloat16),
                    out=torch.zeros(world * shard_elems, dtype=torch.bfloat16),
                )
            else:
                channels[r]._run_prepared_all_reduce_4x4(
                    torch.zeros(world * shard_elems, dtype=torch.bfloat16),
                    out=torch.zeros(world * shard_elems, dtype=torch.bfloat16),
                )
        # Replay all 4x4 done-slot wait_prev_flag / set_flag events in wave lockstep across ranks.
        for wave in range(rounds_in_op):
            expected_rounds += 1
            for r in range(world):
                waits = [ev for ev in logs[r] if ev[0] == "wait_prev_flag"]
                assert len(waits) == 2 * rounds_in_op
                w_intra, w_cross = waits[2 * wave], waits[2 * wave + 1]
                assert w_intra == (
                    "wait_prev_flag",
                    "main",
                    channels[r]._flag_ptr(r, _DONE_INTRA_SLOT),
                    channels[r]._wait_counter_ptr(_DONE_INTRA_SLOT),
                )
                assert w_cross == (
                    "wait_prev_flag",
                    "main",
                    channels[r]._flag_ptr(r, _DONE_CROSS_SLOT),
                    channels[r]._wait_counter_ptr(_DONE_CROSS_SLOT),
                )
                _exec_flag("wait_prev_flag", w_intra[2], w_intra[3])
                _exec_flag("wait_prev_flag", w_cross[2], w_cross[3])
            for r in range(world):
                done_sets = [
                    ev
                    for ev in logs[r]
                    if ev[0] == "set_flag"
                    and ev[3]
                    in (
                        channels[r]._send_counter_ptr(_DONE_INTRA_SLOT),
                        channels[r]._send_counter_ptr(_DONE_CROSS_SLOT),
                    )
                ]
                assert len(done_sets) == 2 * rounds_in_op
                s_intra, s_cross = done_sets[2 * wave], done_sets[2 * wave + 1]
                assert s_intra == (
                    "set_flag",
                    "main",
                    channels[r]._flag_ptr(channels[r]._intra_prv, _DONE_INTRA_SLOT),
                    channels[r]._send_counter_ptr(_DONE_INTRA_SLOT),
                )
                assert s_cross == (
                    "set_flag",
                    "main",
                    channels[r]._flag_ptr(channels[r]._cross_prv, _DONE_CROSS_SLOT),
                    channels[r]._send_counter_ptr(_DONE_CROSS_SLOT),
                )
                _exec_flag("set_flag", s_intra[2], s_intra[3])
                _exec_flag("set_flag", s_cross[2], s_cross[3])
            for r in range(world):
                for slot in (_DONE_INTRA_SLOT, _DONE_CROSS_SLOT):
                    assert (
                        int(channels[r]._send_counters[slot].item()) == expected_rounds
                    )
                    assert (
                        int(channels[r]._wait_counters[slot].item()) == expected_rounds
                    )


def test_dma_launchers_appends_wait_prev_flag_preserving_positional_fields() -> None:
    """Appending wait_prev_flag at the end preserves pre-existing positional fields."""
    from dataclasses import fields

    from b12x.comm.pcie._dma_kernels import DmaLaunchers

    names = [f.name for f in fields(DmaLaunchers)]
    assert names == [
        "set_flag",
        "wait_flag",
        "add",
        "wait_add",
        "add3",
        "sm_copy",
        "quant",
        "dequant_store",
        "dequant_accum",
        "dequant_add_quant_false",
        "dequant_add_quant_true",
        "wait_prev_flag",
    ]


def test_ring_ag_scratch_pending_state_guard_and_capture_abort(monkeypatch) -> None:
    """Missing/duplicate release_all_gather_scratch fails closed and capture abort restores state."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    from b12x.comm.pcie._dma_preparation import _DmaExecutionState
    from b12x.comm.pcie.pcie_dma import (
        FLAG_SLOTS,
        FLAG_STRIDE,
        MAX_PIECES,
        PCIeDmaAllReduce,
    )

    world = 3
    shard_elems = 128
    shard_capacity = 256
    flags_bytes = FLAG_SLOTS * FLAG_STRIDE
    slab = torch.zeros(
        flags_bytes + 2 * (world - 1) * shard_capacity, dtype=torch.uint8
    )

    ch = PCIeDmaAllReduce.__new__(PCIeDmaAllReduce)
    ch.rank, ch.world_size = 0, world
    ch.device = torch.device("cpu")
    ch.max_bytes = world * shard_capacity
    ch.shard_capacity = shard_capacity
    ch.min_bytes = 0
    ch.all_reduce_capable = True
    ch.half_slot_all_reduce = False
    ch._scratch_slots = 2 * (world - 1)
    ch._fp8 = ""
    ch._fp8_stage = None
    ch._fp8_stage_stride = 0
    ch._use_memop_sync = False
    ch._use_ag_1hop = None
    ch._use_rs_1hop = False
    ch._last_ag_scratch_1hop = None
    ch._ring_ag_scratch_pending = False
    ch._use_sym_ag_fast = 0
    ch._use_ag_phase_lock = False
    ch._use_a2a_dma_copy = False
    ch._use_rs_p2p_done = False
    ch._use_halfslot_direct_dst = False
    ch._pieces_override = 1
    ch._a2a_chunks_override = 0
    ch._closed = False
    ch._capture_context_depth = 0
    ch._eager_replays = {}
    ch._flags_base = [slab.data_ptr()] * world
    ch._scratch_base = [slab.data_ptr() + flags_bytes] * world
    ch._send_counters = torch.zeros(FLAG_SLOTS, dtype=torch.int32)
    ch._wait_counters = torch.zeros(FLAG_SLOTS, dtype=torch.int32)
    ch._wait_done = torch.zeros(FLAG_SLOTS, dtype=torch.int32)
    ch._send_counters_base = ch._send_counters.data_ptr()
    ch._wait_counters_base = ch._wait_counters.data_ptr()
    ch._wait_done_base = ch._wait_done.data_ptr()
    ch._scratch_raw = slab[flags_bytes:]
    ch._const_one = torch.ones(1, dtype=torch.int32)

    class _NoopEvent:
        def record(self, _s):
            pass

    class _NoopStream:
        def wait_event(self, _ev):
            pass

        def wait_stream(self, _s):
            pass

    ch._copy_stream = _NoopStream()
    ch._flag_stream = _NoopStream()
    ch._ag_copy_stream = _NoopStream()
    ch._input_ready = _NoopEvent()
    ch._piece_events = [_NoopEvent() for _ in range(MAX_PIECES)]
    ch._copied_events = [_NoopEvent() for _ in range(MAX_PIECES)]
    ch._sent_events = [_NoopEvent() for _ in range(MAX_PIECES)]

    calls: list[str] = []
    ch._kernels = SimpleNamespace(
        dma_wait_prev_flag=lambda *_a: calls.append("wait_prev_flag"),
        dma_set_flag=lambda *_a: calls.append("set_flag"),
        dma_wait_flag=lambda *_a: calls.append("wait_flag"),
        dma_copy=lambda *_a: calls.append("copy"),
        dma_sm_copy=lambda *_a: calls.append("sm_copy"),
        dma_add=lambda *_a, **_kw: calls.append("add"),
    )
    st = _DmaExecutionState(
        query=SimpleNamespace(rank=0, world_size=world), runtime=ch, launchers=None
    )

    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d: _NoopStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        ch,
        "_scratch_tensor_view",
        lambda step, shape, dtype: torch.zeros(shape, dtype=dtype),
    )

    shard = torch.zeros(1, shard_elems, dtype=torch.bfloat16)
    full = torch.zeros(world, shard_elems, dtype=torch.bfloat16)

    # 1. Spurious release before any all_gather_to_scratch fails closed with 0 launches.
    with pytest.raises(RuntimeError, match="without an active ring"):
        st.release_all_gather_scratch()
    assert calls == []

    # 2. Ring all_gather_to_scratch marks pending=True; all subsequent collectives fail closed.
    st.run_all_gather_to_scratch(shard)
    assert ch._ring_ag_scratch_pending is True
    assert ch._last_ag_scratch_1hop is False
    assert "wait_prev_flag" in calls
    calls.clear()

    # Subsequent all_reduce / all_gather / reduce_scatter / all_to_all all fail closed.
    with pytest.raises(RuntimeError, match="release_all_gather_scratch"):
        st.run(full, out=torch.zeros_like(full))
    with pytest.raises(RuntimeError, match="release_all_gather_scratch"):
        st.run_all_gather(
            shard, out=torch.zeros((world, *shard.shape), dtype=torch.bfloat16)
        )
    with pytest.raises(RuntimeError, match="release_all_gather_scratch"):
        st.run_reduce_scatter(full, out=torch.zeros_like(shard))
    with pytest.raises(RuntimeError, match="release_all_gather_scratch"):
        st.run_all_to_all(full, out=torch.zeros_like(full))
    # Even a TP3 asymmetric 1-hop all_gather_to_scratch must not overwrite _last_ag_scratch_1hop.
    with pytest.raises(RuntimeError, match="release_all_gather_scratch"):
        st.run_all_gather_to_scratch(
            shard, shard_bytes_per_rank=(shard_capacity, 0, shard_capacity)
        )
    assert calls == []
    assert ch._last_ag_scratch_1hop is False
    assert ch._ring_ag_scratch_pending is True

    # 3. Single matching release succeeds and clears pending; duplicate release fails closed.
    st.release_all_gather_scratch()
    assert ch._ring_ag_scratch_pending is False
    assert calls == ["set_flag"]
    calls.clear()

    with pytest.raises(RuntimeError, match="without an active ring"):
        st.release_all_gather_scratch()
    assert calls == []

    # 4. Aborting capture() restores pre-capture pending and _last_ag_scratch_1hop state.
    ch._last_ag_scratch_1hop = None
    with pytest.raises(ValueError, match="boom"):
        with ch.capture():
            st.run_all_gather_to_scratch(shard)
            assert ch._ring_ag_scratch_pending is True
            assert ch._last_ag_scratch_1hop is False
            raise ValueError("boom")
    assert ch._ring_ag_scratch_pending is False
    assert ch._last_ag_scratch_1hop is None
