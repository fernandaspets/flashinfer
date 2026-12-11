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
        ch.device = torch.device("cpu")
        ch._pieces_override = 1
        ch._a2a_chunks_override = 0
        ch._closed = False
        ch._capture_context_depth = 0
        ch._eager_replays = {}
        ch._flags_base = list(flags_base)
        ch._scratch_base = list(scratch_base)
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
        ch._kernels = _RecKernels(lambda r=r: active[r], logs[r])
        from types import SimpleNamespace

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
    for op_kind in ("ag", "rs", "ar", "a2a", "ag", "rs"):
        for r in range(world):
            logs[r].clear()
            cur_rank[0] = r
            active[r] = _St("main", logs[r])
            if op_kind == "ag":
                states[r].run_all_gather(
                    torch.zeros(shard_elems, dtype=torch.bfloat16),
                    out=torch.zeros(world, shard_elems, dtype=torch.bfloat16),
                )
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


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_non_16_world_counters_live_in_ipc_slab_and_reset_with_slab(
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
) -> None:
    """Non-TP16 monotonic counters must live in the IPC slab so zeroing peer
    storage resets flags and counters together for entry dma_wait_prev_flag."""
    import ctypes
    from contextlib import contextmanager
    from types import SimpleNamespace

    from b12x.comm.pcie._dma_preparation import _DmaExecutionState
    from b12x.comm.pcie.pcie_dma import (
        FLAG_SLOTS,
        FLAG_STRIDE,
        SCRATCH_ALIGN,
        PCIeDmaAllReduce,
        _align_up,
    )

    shard_elems = 16
    max_bytes = world_size * shard_elems * 2
    flags_bytes = FLAG_SLOTS * FLAG_STRIDE
    counters_bytes = _align_up(3 * FLAG_SLOTS * 4, SCRATCH_ALIGN)
    header_bytes = _align_up(flags_bytes + counters_bytes, SCRATCH_ALIGN)
    slabs: list[torch.Tensor] = []
    channels: list[PCIeDmaAllReduce] = []
    states: list[_DmaExecutionState] = []
    logs: list[list[tuple]] = [[] for _ in range(world_size)]
    active: list[object | None] = [None] * world_size

    class _Ev:
        def record(self, _stream):
            pass

    class _St:
        def wait_event(self, _ev):
            pass

        def wait_stream(self, _other):
            pass

    class _RecKernels:
        dma_quant = None
        dma_dequant_store = None
        dma_dequant_add_quant = None

        def __init__(self, log):
            self._log = log

        def dma_copy(self, *_args):
            pass

        def dma_set_flag(self, fptr, cptr):
            self._log.append(("set_flag", fptr, cptr))

        def dma_wait_flag(self, fptr, cptr):
            self._log.append(("wait_flag", fptr, cptr))

        def dma_wait_prev_flag(self, fptr, cptr):
            self._log.append(("wait_prev_flag", fptr, cptr))

        def dma_add(self, *_args, wait=None):
            if wait is not None:
                self._log.append(("wait_flag", wait[0], wait[1]))

    expected_shard_cap = _align_up(
        (max_bytes + world_size - 1) // world_size, SCRATCH_ALIGN
    )
    expected_slab_bytes = header_bytes + 2 * (world_size - 1) * expected_shard_cap
    slabs = [
        torch.zeros(expected_slab_bytes, dtype=torch.uint8) for _ in range(world_size)
    ]
    peer_ptrs = [s.data_ptr() for s in slabs]

    cur_rank = [0]
    monkeypatch.setattr(pcie_dma.dist, "get_rank", lambda group: cur_rank[0])
    monkeypatch.setattr(pcie_dma.dist, "get_world_size", lambda group: world_size)
    monkeypatch.setattr(
        pcie_dma, "_load_kernels", lambda _ipc: _RecKernels(logs[cur_rank[0]])
    )
    monkeypatch.setattr(pcie_dma, "_create_high_priority_stream", lambda _dev: _St())
    monkeypatch.setattr(torch.cuda, "Event", lambda: _Ev())

    def _alloc_shared(_grp, nbytes, zero_fill=True, ipc=None):
        assert nbytes == expected_slab_bytes
        return SimpleNamespace(
            local_ptr=peer_ptrs[cur_rank[0]],
            peer_ptrs=list(peer_ptrs),
            nbytes=nbytes,
        )

    monkeypatch.setattr(
        pcie_dma.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        staticmethod(_alloc_shared),
    )

    for r in range(world_size):
        cur_rank[0] = r
        ch = PCIeDmaAllReduce(
            exchange_group=object(),
            device=f"cuda:{r}",
            max_bytes=max_bytes,
            fp8="",
            ipc=object(),
        )
        assert ch._slab_nbytes == expected_slab_bytes
        assert header_bytes % SCRATCH_ALIGN == 0
        assert ch._send_counters is None
        assert ch._wait_counters is None
        assert ch._wait_done is None
        local = peer_ptrs[r]
        counter_lo = local + flags_bytes
        counter_hi = local + header_bytes
        assert ch._scratch_base == [ptr + header_bytes for ptr in peer_ptrs]
        seen_addrs: set[int] = set()
        for slot in range(FLAG_SLOTS):
            for addr in (
                ch._send_counter_ptr(slot),
                ch._wait_counter_ptr(slot),
                ch._wait_done_ptr(slot),
            ):
                assert counter_lo <= addr <= counter_hi - 4
                assert addr not in seen_addrs
                seen_addrs.add(addr)
        ch.device = torch.device("cpu")
        ch._pieces_override = 1
        channels.append(ch)
        states.append(
            _DmaExecutionState(
                query=SimpleNamespace(rank=r, world_size=world_size),
                runtime=ch,
                launchers=None,
            )
        )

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

    def _run_one_all_reduce(expected_done: int) -> None:
        for r in range(world_size):
            logs[r].clear()
            cur_rank[0] = r
            active[r] = _St()
            states[r].run(
                torch.zeros(world_size * shard_elems, dtype=torch.bfloat16),
                out=torch.zeros(world_size * shard_elems, dtype=torch.bfloat16),
            )
        for r in range(world_size):
            op, fptr, cptr = logs[r][0]
            assert op == "wait_prev_flag"
            c = ctypes.c_uint32.from_address(cptr)
            f = ctypes.c_uint32.from_address(fptr)
            assert c.value == expected_done
            assert f.value == expected_done
            c.value += 1
        for r in range(world_size):
            op, fptr, cptr = logs[r][-1]
            assert op == "set_flag"
            c = ctypes.c_uint32.from_address(cptr)
            f = ctypes.c_uint32.from_address(fptr)
            c.value += 1
            f.value = c.value

    _run_one_all_reduce(expected_done=0)
    _run_one_all_reduce(expected_done=1)
    # Simulate export-time peer storage reset (zeroing each rank's IPC slab).
    for slab in slabs:
        slab.zero_()
    _run_one_all_reduce(expected_done=0)
