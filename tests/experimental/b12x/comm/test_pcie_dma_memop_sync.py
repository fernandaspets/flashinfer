"""Unit and single-GPU tests for zero-SM PCIe DMA stream-memop sync and launcher wrapper contracts."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.comm.pcie import _dma_kernels, pcie_dma


def _make_stub_runtime(*, rank: int, world_size: int = 4, use_memop: bool = True):
    events: list[tuple[object, ...]] = []
    active_stream = ["main"]

    class _FakeStream:
        def __init__(self, name: str) -> None:
            self.name = name

        def __enter__(self):
            self._prev = active_stream[0]
            active_stream[0] = self.name
            events.append(("enter", self.name))
            return self

        def __exit__(self, *args):
            events.append(("exit", self.name))
            active_stream[0] = self._prev

        def wait_event(self, ev) -> None:
            events.append(("wait_event", self.name, ev.name))

        def wait_stream(self, other) -> None:
            events.append(("wait_stream", self.name, other.name))

    class _FakeEvent:
        def __init__(self, name: str) -> None:
            self.name = name

        def record(self, stream) -> None:
            events.append(("record", self.name, stream.name))

    class _FakeKernels:
        def dma_copy(self, dst: int, src: int, nbytes: int) -> None:
            events.append(("dma_copy", active_stream[0], dst, src, nbytes))

        def dma_sm_copy(self, dst: int, src: int, nbytes: int) -> None:
            events.append(("dma_sm_copy", active_stream[0], dst, src, nbytes))

        def dma_set_flag(self, flag_ptr: int, counter_ptr: int) -> None:
            events.append(("dma_set_flag", active_stream[0], flag_ptr))

        def dma_wait_flag(self, flag_ptr: int, counter_ptr: int) -> None:
            events.append(("dma_wait_flag", active_stream[0], flag_ptr))

        def dma_wait_prev_flag(self, flag_ptr: int, counter_ptr: int) -> None:
            events.append(("dma_wait_prev_flag", active_stream[0], flag_ptr))

        def dma_memop_wait_reset(self, flag_ptrs) -> None:
            events.append(("dma_memop_wait_reset", active_stream[0], tuple(flag_ptrs)))

        def dma_memop_barrier_sys(self) -> None:
            events.append(("dma_memop_barrier_sys", active_stream[0]))

        def dma_add(self, dst, a, b, elems, dtype_code) -> None:
            events.append(("dma_add", active_stream[0], dst, a, b, elems, dtype_code))

        def dma_quant(self, *args) -> None:
            events.append(("dma_quant", active_stream[0]))

        def dma_dequant_store(self, *args) -> None:
            events.append(("dma_dequant_store", active_stream[0]))

        def dma_dequant_add_quant(self, *args) -> None:
            events.append(("dma_dequant_add_quant", active_stream[0]))

        def dma_dequant_add(self, *args) -> None:
            events.append(("dma_dequant_add", active_stream[0]))

    runtime = object.__new__(pcie_dma.PCIeDmaAllReduce)
    runtime.device = torch.device("cpu")
    runtime.world_size = world_size
    runtime.rank = rank
    runtime.max_bytes = 64 << 20
    runtime.min_bytes = 0
    runtime.shard_capacity = 16 << 20
    runtime.all_reduce_capable = True
    runtime.half_slot_all_reduce = False
    runtime._ar_slot_stride = runtime.shard_capacity
    runtime.all_reduce_max_bytes = runtime.max_bytes
    runtime._closed = False
    runtime._fp8 = ""
    runtime._fp8_stage = None
    runtime._fp8_stage_stride = 0
    runtime._eager_replays = {}
    runtime._pieces_override = 2
    runtime._use_memop_sync = use_memop
    runtime._use_ag_1hop = False
    runtime._use_rs_1hop = False
    runtime._use_rs_p2p_done = False
    runtime._use_halfslot_direct_dst = False
    runtime._use_sym_ag_fast = 0
    runtime._const_one = torch.ones(1, dtype=torch.int32)
    runtime._const_one_ptr = runtime._const_one.data_ptr()
    runtime._kernels = _FakeKernels()
    runtime._copy_stream = _FakeStream("copy")
    runtime._flag_stream = _FakeStream("flag")
    runtime._ag_copy_stream = _FakeStream("ag_copy")
    runtime._ag_flag_stream = _FakeStream("ag_flag")
    runtime._input_ready = _FakeEvent("input_ready")
    runtime._piece_events = [_FakeEvent(f"add_done_{i}") for i in range(8)]
    runtime._a2a_qdone = [_FakeEvent(f"ready2_{i}") for i in range(8)]
    runtime._copied_events = [_FakeEvent(f"copied_{i}") for i in range(64)]
    runtime._sent_events = [_FakeEvent(f"sent_{i}") for i in range(64)]
    runtime._scratch_base = [0x1000_0000 * (r + 1) for r in range(world_size)]
    runtime._flags_base = [0x9000_0000 + 0x10000 * r for r in range(world_size)]
    runtime._send_counters = torch.zeros(pcie_dma.FLAG_SLOTS, dtype=torch.int32)
    runtime._wait_counters = torch.zeros(pcie_dma.FLAG_SLOTS, dtype=torch.int32)
    runtime._wait_done = torch.zeros(pcie_dma.FLAG_SLOTS, dtype=torch.int32)
    runtime._send_counters_base = runtime._send_counters.data_ptr()
    runtime._wait_counters_base = runtime._wait_counters.data_ptr()
    runtime._wait_done_base = runtime._wait_done.data_ptr()
    return runtime, _FakeStream("main"), events


@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_memop_ring_rs_zero_sm_sync_and_dma_add(monkeypatch, rank: int) -> None:
    runtime, main_stream, events = _make_stub_runtime(
        rank=rank, world_size=4, use_memop=True
    )
    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d: main_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: s)

    # Shard size >= 1 MiB so pieces=2 activates cleanly.
    inp = torch.empty((2048, 1024), dtype=torch.bfloat16)
    out = torch.empty((512, 1024), dtype=torch.bfloat16)
    state = SimpleNamespace(require_runtime=lambda _r: None)
    runtime._run_prepared_reduce_scatter(inp, out=out, state=state)

    # Zero SM spin kernels, zero flag_stream entries, zero copied[] events.
    assert not any(
        ev[0] in ("dma_set_flag", "dma_wait_flag", "dma_wait_prev_flag")
        for ev in events
    )
    assert not any(ev[0] == "enter" and ev[1] == "flag" for ev in events)
    assert not any(
        ev[0] == "record" and str(ev[1]).startswith("copied_") for ev in events
    )

    const_one_ptr = runtime._const_one.data_ptr()
    # Check 4-byte flag signals on copy_stream vs done signals on main.
    flag_copies_copy = [
        ev
        for ev in events
        if ev[0] == "dma_copy"
        and ev[1] == "copy"
        and ev[3] == const_one_ptr
        and ev[4] == 4
    ]
    flag_copies_main = [
        ev
        for ev in events
        if ev[0] == "dma_copy"
        and ev[1] == "main"
        and ev[3] == const_one_ptr
        and ev[4] == 4
    ]
    assert len(flag_copies_copy) == 6  # 3 sends * 2 pieces per rank
    assert len(flag_copies_main) == 3  # TP4 all-peer done signals on main

    # All-peer done barrier strictly ordered on main: wait_stream(copy) -> barrier_sys -> 3x 4B copy -> 1x 3-flag wait_reset.
    bar_idx = next(
        i for i, ev in enumerate(events) if ev == ("dma_memop_barrier_sys", "main")
    )
    wait_copy_idx = next(
        i for i, ev in enumerate(events) if ev == ("wait_stream", "main", "copy")
    )
    assert wait_copy_idx < bar_idx
    done_copy_indices = [
        i
        for i, ev in enumerate(events)
        if ev[0] == "dma_copy"
        and ev[1] == "main"
        and ev[3] == const_one_ptr
        and ev[4] == 4
    ]
    assert all(idx > bar_idx for idx in done_copy_indices)
    final_wait_idx, final_wait = max(
        (i, ev) for i, ev in enumerate(events) if ev[0] == "dma_memop_wait_reset"
    )
    assert final_wait_idx > max(done_copy_indices)
    assert final_wait[1] == "main"
    assert len(final_wait[2]) == 3

    # Verify standard ring reduce_scatter uses 3 hops * 2 pieces = 6 dma_add calls with zero SM flag kernels.
    add_calls = [ev for ev in events if ev[0] == "dma_add"]
    assert len(add_calls) == 6


def test_memop_sym_ag_and_rs_all_peer_tp4_done_barrier(monkeypatch) -> None:
    for op in ("ag", "rs", "ar"):
        runtime, main_stream, events = _make_stub_runtime(
            rank=1, world_size=4, use_memop=True
        )
        monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda _d: main_stream)
        monkeypatch.setattr(torch.cuda, "stream", lambda s: s)
        state = SimpleNamespace(require_runtime=lambda _r: None)
        if op == "ag":
            inp = torch.empty((512, 1024), dtype=torch.bfloat16)
            out = torch.empty((4, 512, 1024), dtype=torch.bfloat16)
            runtime._run_prepared_all_gather(inp, out=out, state=state)
        elif op == "rs":
            inp = torch.empty((2048, 1024), dtype=torch.bfloat16)
            out = torch.empty((512, 1024), dtype=torch.bfloat16)
            runtime._run_prepared_reduce_scatter(inp, out=out, state=state)
        else:
            inp = torch.empty((2048, 1024), dtype=torch.bfloat16)
            out = torch.empty_like(inp)
            runtime._run_prepared(inp, out=out, state=state)

        assert not any(
            ev[0] in ("dma_set_flag", "dma_wait_flag", "dma_wait_prev_flag")
            for ev in events
        )
        assert not any(ev[0] == "enter" and ev[1] == "flag" for ev in events)
        const_one_ptr = runtime._const_one.data_ptr()
        done_copies = [
            ev
            for ev in events
            if ev[0] == "dma_copy"
            and ev[1] == "main"
            and ev[3] == const_one_ptr
            and ev[4] == 4
        ]
        assert len(done_copies) == 3
        expected_done_dsts = {
            runtime._flag_ptr(p, runtime._done_slot_tp4(p, 1)) for p in (0, 2, 3)
        }
        assert {ev[2] for ev in done_copies} == expected_done_dsts


def test_legacy_ring_rs_uses_sm_flags(monkeypatch) -> None:
    runtime, main_stream, events = _make_stub_runtime(
        rank=2, world_size=4, use_memop=False
    )
    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d: main_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: s)

    inp = torch.empty((2048, 1024), dtype=torch.bfloat16)
    out = torch.empty((512, 1024), dtype=torch.bfloat16)
    state = SimpleNamespace(require_runtime=lambda _r: None)
    runtime._run_prepared_reduce_scatter(inp, out=out, state=state)

    assert any(ev[0] == "dma_set_flag" for ev in events)
    assert any(ev[0] == "dma_wait_flag" for ev in events)
    assert any(ev[0] == "dma_wait_prev_flag" for ev in events)
    assert not any(ev[0] == "dma_memop_wait_reset" for ev in events)
    assert not any(ev[0] == "dma_memop_barrier_sys" for ev in events)


def test_pcie_launcher_wrappers_preserve_cache_protocol_and_wrapped() -> None:
    from b12x.comm.pcie._oneshot_cute import (
        get_fused_oneshot_launcher,
        get_oneshot_launcher,
    )
    from b12x.comm.pcie._twoshot_bf16_cute import get_twoshot_bf16_allreduce_launcher

    for fn in (
        get_oneshot_launcher,
        get_fused_oneshot_launcher,
        get_twoshot_bf16_allreduce_launcher,
    ):
        assert callable(fn.cache_clear)
        assert callable(fn.cache_info)
        assert callable(fn.__wrapped__)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dma_memop_wait_reset_100_graph_replays_varying_payload() -> None:
    import cuda.bindings.driver as cuda
    from b12x.comm.pcie._cuda_ipc import CudaRTLibrary

    device = torch.device("cuda:0")
    if not _dma_kernels.supports_stream_mem_ops(0):
        pytest.skip("stream memory ops unsupported on device 0")
    ipc = CudaRTLibrary()
    ipc.cudaSetDevice(0)
    launchers = _dma_kernels.compile_launchers(world_size=4, wire_mode="")
    kernels = _dma_kernels.DmaKernels(ipc=ipc)
    kernels.install(launchers)

    elems = 256 * 5120
    const_one = torch.ones(1, dtype=torch.int32, device=device)
    flag_a = torch.zeros(1, dtype=torch.int32, device=device)
    flag_b = torch.zeros(1, dtype=torch.int32, device=device)
    src_a = torch.zeros(elems, dtype=torch.bfloat16, device=device)
    src_b = torch.zeros(elems, dtype=torch.bfloat16, device=device)
    local = torch.zeros(elems, dtype=torch.bfloat16, device=device)
    scratch_a = torch.zeros_like(src_a)
    scratch_b = torch.zeros_like(src_b)
    out = torch.zeros_like(src_a)

    copy_stream = torch.cuda.Stream(device=device)
    main_stream = torch.cuda.Stream(device=device)
    ev_start = torch.cuda.Event()

    def body() -> None:
        cur = torch.cuda.current_stream(device)
        ev_start.record(cur)
        copy_stream.wait_event(ev_start)
        with torch.cuda.stream(copy_stream):
            kernels.dma_copy(scratch_a.data_ptr(), src_a.data_ptr(), src_a.nbytes)
            kernels.dma_copy(flag_a.data_ptr(), const_one.data_ptr(), 4)
            kernels.dma_copy(scratch_b.data_ptr(), src_b.data_ptr(), src_b.nbytes)
            kernels.dma_copy(flag_b.data_ptr(), const_one.data_ptr(), 4)
        kernels.dma_memop_wait_reset((flag_a.data_ptr(), flag_b.data_ptr()))
        kernels.dma_add(
            out.data_ptr(), local.data_ptr(), scratch_a.data_ptr(), elems, 0
        )
        kernels.dma_add(out.data_ptr(), out.data_ptr(), scratch_b.data_ptr(), elems, 0)
        cur.wait_stream(copy_stream)
        kernels.dma_memop_barrier_sys()

    # Warmup then capture graph
    main_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(main_stream):
        body()
    torch.cuda.synchronize(device)
    assert flag_a.item() == 0 and flag_b.item() == 0

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=main_stream):
        body()
    torch.cuda.synchronize(device)

    # Verify raw graph contains CU_GRAPH_NODE_TYPE_BATCH_MEM_OP (12) and zero flag spin kernels.
    raw = graph.raw_cuda_graph()
    rc, _, count = cuda.cuGraphGetNodes(raw, 0)
    assert rc == cuda.CUresult.CUDA_SUCCESS
    rc, nodes, count = cuda.cuGraphGetNodes(raw, count)
    assert rc == cuda.CUresult.CUDA_SUCCESS
    kinds = [int(cuda.cuGraphNodeGetType(n)[1]) for n in nodes]
    assert 12 in kinds  # CU_GRAPH_NODE_TYPE_BATCH_MEM_OP
    assert kinds.count(0) == 2  # Two dma_add kernels (0 SM flag kernels!)

    # 100 replays with changing payloads every iteration (checks BARRIER_SYS visibility & 1->0 reset).
    for it in range(1, 101):
        local.fill_(float(it % 7))
        src_a.fill_(float((it * 3) % 11))
        src_b.fill_(float((it * 5) % 13))
        graph.replay()
        torch.cuda.synchronize(device)
        expected_val = float((it % 7) + ((it * 3) % 11) + ((it * 5) % 13))
        assert flag_a.item() == 0 and flag_b.item() == 0
        assert out[0].item() == expected_val
        assert out[-1].item() == expected_val
    graph.reset()


def test_dma_preparation_query_uses_runtime_flag_slots() -> None:
    """_dma_preparation query setup uses FLAG_SLOTS (272), FLAG_STRIDE (128), and slab counters."""
    from b12x.comm.pcie._dma_preparation import query_from_runtime

    stub = SimpleNamespace(
        world_size=4,
        rank=0,
        max_bytes=1 << 20,
        shard_capacity=1 << 18,
        _fp8="",
        _pieces_override=0,
        _a2a_chunks_override=0,
        _fp8_stage=None,
        _fp8_stage_stride=0,
    )
    query = query_from_runtime(stub, surface="DmaAllReduce.all_reduce", call={})
    assert query.setup["flag_slots"] == pcie_dma.FLAG_SLOTS == 272
    assert query.setup["flag_stride"] == pcie_dma.FLAG_STRIDE == 128
    assert query.setup["counter_bytes"] == 0
    counters_bytes = ((3 * pcie_dma.FLAG_SLOTS * 4 + 255) // 256) * 256
    header_bytes = (
        (pcie_dma.FLAG_SLOTS * pcie_dma.FLAG_STRIDE + counters_bytes + 255) // 256
    ) * 256
    assert query.setup["slab_nbytes"] == header_bytes + 6 * stub.shard_capacity
