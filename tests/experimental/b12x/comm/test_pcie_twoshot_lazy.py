"""CPU unit tests for lazy allocation and post-race reclamation of PCIeTwoShotBF16."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from b12x.comm.pcie import _twoshot_preparation as preparation
from b12x.comm.pcie import pcie_allreduce as dispatch
from b12x.comm.pcie import pcie_twoshot_bf16 as twoshot_mod
from b12x.comm.pcie.pcie_oneshot import _OwnedSharedBuffer
from b12x.comm.pcie.pcie_twoshot_bf16 import PCIeTwoShotBF16, _make_layout
from b12x.preparation import FrozenMapping, _collective as collective
from b12x.preparation.types import CollectiveRequirement, _plan_scope


class _FakeIpc:
    def __init__(self):
        self.set_devices = []
        self.closed_imports = []
        self.freed_exports = []

    def cudaSetDevice(self, index: int) -> None:
        self.set_devices.append(int(index))

    def cudaIpcCloseMemHandle(self, ptr: int) -> None:
        self.closed_imports.append(int(ptr))

    def cudaFree(self, ptr: int) -> None:
        self.freed_exports.append(int(ptr))


def _make_lazy_runtime(monkeypatch, *, world_size: int = 3, max_rows: int = 131072):
    layout = _make_layout(max_rows, 8, world_size)
    ipc = _FakeIpc()
    alloc_calls = []

    def fake_alloc(group, nbytes, *, zero_fill, ipc):
        alloc_calls.append((nbytes, zero_fill))
        base = 0x10000000 + len(alloc_calls) * 0x1000000
        peers = tuple(base + r * 0x100000 for r in range(world_size))
        return _OwnedSharedBuffer(
            local_ptr=peers[0],
            peer_ptrs=peers,
            remote_ptrs=peers[1:],
            nbytes=nbytes,
        )

    monkeypatch.setattr(
        twoshot_mod.PCIeOneshotAllReduce, "_allocate_shared_buffer", fake_alloc
    )
    monkeypatch.setattr(twoshot_mod, "_device_guard", lambda _: nullcontext())
    monkeypatch.setattr(twoshot_mod, "_cuda_device_index", lambda _: 0)
    monkeypatch.setattr(
        twoshot_mod, "_finish_collective_runtime_setup", lambda **kwargs: None
    )
    monkeypatch.setattr(twoshot_mod, "_is_current_stream_capturing", lambda _: False)

    close_calls = []

    def fake_close(channels, *, exchange_group, device):
        close_calls.append(tuple(channels))
        for ch in channels:
            ch._close_ipc_imports_strict()
            ch._free_ipc_exports_strict()
            ch._coordinated_close_complete = True

    monkeypatch.setattr(twoshot_mod, "_coordinated_close_channels", fake_close)
    monkeypatch.setattr(
        twoshot_mod,
        "_broadcast_gather_object",
        lambda local_obj, _group: [local_obj] * world_size,
    )

    runtime = PCIeTwoShotBF16._from_prepared_factory(
        rank=0,
        world_size=world_size,
        device=torch.device("cpu"),
        signal_ptrs=(),
        staging_ptrs=((), ()),
        owned_buffers=(),
        ipc=ipc,
        exchange_group=object(),
        max_rows=max_rows,
        row_elems=8,
        pack_stride=layout.pack_stride,
        reduced_offset=layout.reduced_offset,
        slot_bytes=layout.slot_bytes,
        signal_bytes=layout.signal_bytes,
        slab_bytes=layout.slab_bytes,
        lazy=True,
        allocated=False,
    )
    return runtime, layout, ipc, alloc_calls, close_calls


def test_allreduce_factory_provisions_twoshot_eagerly(monkeypatch):
    runtime = SimpleNamespace(rank=0, world_size=3, device=torch.device("cpu"))
    provisioned = []
    monkeypatch.setattr(dispatch.dist, "get_world_size", lambda group: 3)
    monkeypatch.setattr(
        dispatch.PCIeOneshotAllReducePool,
        "from_exchange_group",
        lambda **kwargs: runtime,
    )
    monkeypatch.setattr(
        dispatch.PCIeAllReduce, "_maybe_island_rs", lambda **kwargs: None
    )
    monkeypatch.setattr(dispatch, "_bf16_twoshot_supported", lambda **kwargs: True)
    monkeypatch.setattr(
        dispatch.PCIeTwoShotBF16,
        "from_exchange_group",
        lambda **kwargs: provisioned.append(kwargs) or object(),
    )

    dispatch.PCIeAllReduce.from_exchange_group(
        exchange_group=object(),
        device="cpu",
        single_channel=True,
        max_size=2 << 20,
    )
    assert len(provisioned) == 1
    assert provisioned[0].get("lazy", False) is False


def test_lazy_twoshot_queries_and_memory_match_eager(monkeypatch):
    runtime, layout, _, alloc_calls, close_calls = _make_lazy_runtime(monkeypatch)
    assert not runtime._allocated
    assert runtime._owned_buffers == []
    assert runtime._push_shard is None
    assert alloc_calls == []

    inp = torch.empty(32768, dtype=torch.bfloat16)
    query_lazy = preparation.query_from_runtime(
        runtime,
        surface="PCIeTwoShotBF16.all_reduce",
        call={"inp": inp, "transport": "push"},
    )
    meta_lazy = preparation.query_from_metadata(
        runtime,
        surface="PCIeTwoShotBF16.all_reduce",
        shape=tuple(inp.shape),
        dtype=inp.dtype,
        transport="push",
    )
    assert query_lazy.setup == meta_lazy.setup
    assert query_lazy.setup["slab_nbytes"] == layout.slab_bytes
    assert query_lazy.setup["signal_ptr_count"] == 16
    assert query_lazy.setup["staging_ptr_count"] == (16, 16)

    plan = preparation.plan(query_lazy, runtime=runtime)
    with _plan_scope(plan):
        mem_before = plan._memory_requirements(None, None)
    assert all(entry.resident_nbytes == 0 for entry in mem_before.persistent)
    assert sorted(entry.required_nbytes for entry in mem_before.persistent) == sorted(
        [layout.pack_stride * 16, layout.slab_bytes]
    )

    runtime.ensure_allocated()
    assert runtime._allocated
    assert len(alloc_calls) == 1
    assert runtime._push_shard is not None
    assert not runtime._push_shard.is_inference()

    query_alloc = preparation.query_from_runtime(
        runtime,
        surface="PCIeTwoShotBF16.all_reduce",
        call={"inp": inp, "transport": "push"},
    )
    assert query_alloc == query_lazy

    with _plan_scope(plan):
        mem_after = plan._memory_requirements(None, None)
    assert all(
        entry.resident_nbytes == entry.required_nbytes for entry in mem_after.persistent
    )

    runtime.release_storage()
    assert not runtime._allocated
    assert not runtime._closed
    assert runtime._owned_buffers == []
    assert runtime._push_shard is None
    assert len(close_calls) == 1

    with _plan_scope(plan):
        mem_released = plan._memory_requirements(None, None)
    assert all(entry.resident_nbytes == 0 for entry in mem_released.persistent)


def test_lazy_twoshot_allocates_on_first_launch_and_rejects_unallocated_capture(
    monkeypatch,
):
    runtime, _, _, alloc_calls, _ = _make_lazy_runtime(monkeypatch, max_rows=1024)
    payload = torch.empty(1024, dtype=torch.bfloat16)
    out = torch.empty_like(payload)
    launches = []
    state = SimpleNamespace(
        query=SimpleNamespace(
            call={
                "operation": "all_reduce",
                "transport": "push",
                "threads": 512,
                "block_limit": 64,
            }
        ),
        launcher=lambda *key: lambda *args: launches.append((key, args)),
    )

    monkeypatch.setattr(twoshot_mod, "_is_current_stream_capturing", lambda _: True)
    runtime._capture_context_depth = 1
    with pytest.raises(RuntimeError, match="cannot lazily allocate"):
        runtime._launch_prepared(
            payload, None, out, state=state, threads=512, block_limit=64
        )
    assert alloc_calls == []
    assert launches == []

    monkeypatch.setattr(twoshot_mod, "_is_current_stream_capturing", lambda _: False)
    runtime._capture_context_depth = 0
    with torch.inference_mode():
        runtime._launch_prepared(
            payload, None, out, state=state, threads=512, block_limit=64
        )
    assert len(alloc_calls) == 1
    assert runtime._allocated
    assert runtime._push_shard is not None
    assert not runtime._push_shard.is_inference()
    assert len(launches) == 2

    # Release and re-allocate on next eager launch.
    runtime.release_storage()
    assert not runtime._allocated
    runtime._launch_prepared(
        payload, None, out, state=state, threads=512, block_limit=64
    )
    assert len(alloc_calls) == 2
    assert runtime._allocated


def test_lazy_twoshot_close_without_allocation_skips_ipc(monkeypatch):
    runtime, _, ipc, alloc_calls, close_calls = _make_lazy_runtime(monkeypatch)
    runtime.close()
    assert runtime._closed
    assert runtime._coordinated_close_complete
    assert alloc_calls == []
    assert close_calls == []
    assert ipc.closed_imports == []
    assert ipc.freed_exports == []


def test_lazy_twoshot_close_and_release_coordinate_asymmetric_allocation(monkeypatch):
    runtime, _, ipc, _, close_calls = _make_lazy_runtime(monkeypatch, world_size=3)
    # Local rank is unallocated, but a peer reports allocated=True -> must enter
    # _coordinated_close_channels collectively instead of returning early and deadlocking.
    monkeypatch.setattr(
        twoshot_mod,
        "_broadcast_gather_object",
        lambda local_obj, _group: [local_obj, True, False],
    )
    runtime.release_storage()
    assert len(close_calls) == 1
    assert not runtime._closed
    assert not runtime._allocated
    assert ipc.closed_imports == []
    assert ipc.freed_exports == []

    runtime.close()
    assert len(close_calls) == 2
    assert runtime._closed
    assert runtime._coordinated_close_complete
    assert not runtime._allocated


@pytest.mark.parametrize(
    "winner_index,prior_session_uses_twoshot,expect_release",
    [
        (0, False, True),  # oneshot wins, no prior twoshot plan -> release
        (1, False, False),  # twoshot wins -> keep
        (0, True, False),  # oneshot wins, but prior plan uses twoshot -> keep
    ],
)
def test_collective_race_releases_losing_lazy_twoshot(
    monkeypatch, winner_index, prior_session_uses_twoshot, expect_release
):
    from b12x.preparation.session import _Trial

    twoshot_rt, _, _, _, _ = _make_lazy_runtime(monkeypatch, max_rows=1024)
    oneshot_rt = SimpleNamespace()
    released = []
    orig_release = twoshot_rt.release_storage

    def track_release():
        released.append(True)
        orig_release()

    twoshot_rt.release_storage = track_release

    prior_plans = []
    if prior_session_uses_twoshot:
        prior_plans.append(
            SimpleNamespace(
                prepared=SimpleNamespace(
                    closed=False, state=SimpleNamespace(runtime=twoshot_rt)
                )
            )
        )

    class _FakeLedger:
        def __init__(self, *args, **kwargs):
            self.phase_seconds = {}

        def prepared(self, *args, **kwargs):
            pass

        def observer(self, *args, **kwargs):
            return None

        def batch(self, *args, **kwargs):
            pass

        def commit(self, *args, **kwargs):
            pass

    monkeypatch.setattr(collective, "RaceLedger", _FakeLedger)

    def fake_prepare_trial(job, obligation, index, assignment, config, live, **kwargs):
        if False:
            yield
        rt = oneshot_rt if index == 0 else twoshot_rt
        if index == 1:
            twoshot_rt.ensure_allocated()
        call = SimpleNamespace(benchmark_repetitions=1)
        guard = SimpleNamespace(finish=lambda: None)
        trial = _Trial(
            index,
            assignment,
            config,
            call,
            guard,
            (),
            SimpleNamespace(runtime=rt),
        )
        trial.close = lambda: None
        live.append(trial)
        return trial

    monkeypatch.setattr(collective, "_prepare_trial", fake_prepare_trial)

    def fake_measure(trials, **kwargs):
        if False:
            yield
        latencies = tuple(
            10.0 if item.index == winner_index else 20.0 for item in trials
        )
        return SimpleNamespace(latencies_us=latencies)

    from contextlib import nullcontext

    session = SimpleNamespace(
        _synchronize=lambda: None,
        _plans=prior_plans,
        _race_progress_cache=None,
        _stop=SimpleNamespace(is_set=lambda: False),
        compile_workers=0,
        cache_only=False,
        reclaim_programs_enabled=True,
    )
    job = SimpleNamespace(
        session=session,
        _candidate_sharded=False,
        _candidate_count=0,
        _candidates_prepared=0,
        _batch_index=0,
        _batch_candidates=0,
        _benchmarked=0,
        _timing=SimpleNamespace(
            record=lambda *a, **k: None, span=lambda *a, **k: nullcontext()
        ),
        _program_cache={},
        _maybe_reclaim_device_pressure=lambda: None,
        _measure=fake_measure,
        _selection=lambda ob, cfg, src, asgn: SimpleNamespace(
            config=cfg, source=src, assignment=asgn
        ),
    )
    obligation = SimpleNamespace(
        request=SimpleNamespace(
            name="ar",
            collective=CollectiveRequirement(key="ar", ranks=(0, 1, 2)),
            finalist_policy=None,
            plan=SimpleNamespace(contract=SimpleNamespace()),
        ),
        candidates=[
            (FrozenMapping({"impl": "oneshot"}), "cfg_oneshot"),
            (FrozenMapping({"impl": "twoshot"}), "cfg_twoshot"),
        ],
        coverage={},
        key=None,
        cache_pending=False,
    )

    gen = collective.race(job, obligation)
    req = next(gen)
    assert req.step == "selected"
    if winner_index == 0:
        req = gen.send((SimpleNamespace(payload=req.payload),))
        assert req.step == "release_lazy"
        assert req.payload["releasable"] == (expect_release,)
    with pytest.raises(StopIteration) as stop:
        gen.send((SimpleNamespace(payload=req.payload),))
    assert stop.value.value.config == (
        "cfg_oneshot" if winner_index == 0 else "cfg_twoshot"
    )
    assert bool(released) == expect_release
    assert twoshot_rt._allocated == (not expect_release)


def test_lazy_storage_protocol_methods(monkeypatch):
    runtime, _, _, _, _ = _make_lazy_runtime(monkeypatch, world_size=3, max_rows=1024)
    assert runtime.lazy_storage_key() == "pcie_twoshot_bf16:3:1024:8"
    assert runtime.can_release_storage() is False

    runtime.ensure_allocated()
    assert runtime.can_release_storage() is True

    runtime._capture_context_depth = 1
    assert runtime.can_release_storage() is False
    runtime._capture_context_depth = 0
    assert runtime.can_release_storage() is True

    runtime.release_storage()
    assert runtime.can_release_storage() is False

    runtime.ensure_allocated()
    runtime.close()
    assert runtime.can_release_storage() is False

    # Eager runtimes opt out of lazy storage reclamation.
    runtime._lazy = False
    assert runtime.lazy_storage_key() is None
    assert runtime.can_release_storage() is False


def test_collective_race_lazy_protocol_multi_rank_agreement_and_mismatch(monkeypatch):
    from b12x.preparation.session import _Trial

    class _ProtocolLazyRuntime:
        def __init__(self, key, *, releasable=True):
            self._key = key
            self._releasable = releasable
            self.released = 0

        def lazy_storage_key(self):
            return self._key

        def can_release_storage(self):
            return self._releasable

        def release_storage(self):
            self.released += 1
            self._releasable = False

    class _FakeLedger:
        def __init__(self, *args, **kwargs):
            self.phase_seconds = {}

        def prepared(self, *args, **kwargs):
            pass

        def observer(self, *args, **kwargs):
            return None

        def batch(self, *args, **kwargs):
            pass

        def commit(self, *args, **kwargs):
            pass

    monkeypatch.setattr(collective, "RaceLedger", _FakeLedger)

    def _run_race(loser_rt, peer_selected_payload_fn, peer_release_payload_fn=None):
        winner_rt = SimpleNamespace()

        def fake_prepare_trial(
            job, obligation, index, assignment, config, live, **kwargs
        ):
            if False:
                yield
            rt = winner_rt if index == 0 else loser_rt
            call = SimpleNamespace(benchmark_repetitions=1)
            guard = SimpleNamespace(finish=lambda: None)
            trial = _Trial(
                index,
                assignment,
                config,
                call,
                guard,
                (),
                SimpleNamespace(runtime=rt),
            )
            trial.close = lambda: None
            live.append(trial)
            return trial

        monkeypatch.setattr(collective, "_prepare_trial", fake_prepare_trial)

        def fake_measure(trials, **kwargs):
            if False:
                yield
            return SimpleNamespace(
                latencies_us=tuple(10.0 if item.index == 0 else 20.0 for item in trials)
            )

        session = SimpleNamespace(
            _synchronize=lambda: None,
            _plans=(),
            _race_progress_cache=None,
            _stop=SimpleNamespace(is_set=lambda: False),
            compile_workers=0,
            cache_only=False,
            reclaim_programs_enabled=True,
        )
        job = SimpleNamespace(
            session=session,
            _candidate_sharded=False,
            _candidate_count=0,
            _candidates_prepared=0,
            _batch_index=0,
            _batch_candidates=0,
            _benchmarked=0,
            _timing=SimpleNamespace(
                record=lambda *a, **k: None, span=lambda *a, **k: nullcontext()
            ),
            _program_cache={},
            _maybe_reclaim_device_pressure=lambda: None,
            _measure=fake_measure,
            _selection=lambda ob, cfg, src, asgn: SimpleNamespace(
                config=cfg, source=src, assignment=asgn
            ),
        )
        obligation = SimpleNamespace(
            request=SimpleNamespace(
                name="ar",
                collective=CollectiveRequirement(key="ar", ranks=(0, 1)),
                plan=SimpleNamespace(contract=SimpleNamespace()),
            ),
            candidates=[
                (FrozenMapping({"impl": "fast"}), "cfg_fast"),
                (FrozenMapping({"impl": "lazy"}), "cfg_lazy"),
            ],
            coverage={},
            key=None,
            cache_pending=False,
        )
        gen = collective.race(job, obligation)
        req = next(gen)
        assert req.step == "selected"
        assert req.payload["lazy_keys"] == ("custom-lazy",)
        peers = (
            SimpleNamespace(payload=req.payload),
            SimpleNamespace(payload=peer_selected_payload_fn(req.payload)),
        )
        req = gen.send(peers)
        if peer_release_payload_fn is not None:
            assert req.step == "release_lazy"
            rel_peers = (
                SimpleNamespace(payload=req.payload),
                SimpleNamespace(payload=peer_release_payload_fn(req.payload)),
            )
            with pytest.raises(StopIteration):
                gen.send(rel_peers)

    # Disagreement on lazy_keys across ranks fails closed.
    rt_mismatch = _ProtocolLazyRuntime("custom-lazy")
    with pytest.raises(ValueError, match="disagree on lazy_keys"):
        _run_race(
            rt_mismatch,
            lambda p: FrozenMapping({**p.to_dict(), "lazy_keys": ("other-lazy",)}),
        )
    assert rt_mismatch.released == 0

    # If a peer reports releasable=False, local rank does not release either.
    rt_veto = _ProtocolLazyRuntime("custom-lazy", releasable=True)
    _run_race(
        rt_veto,
        lambda p: p,
        lambda p: FrozenMapping({**p.to_dict(), "releasable": (False,)}),
    )
    assert rt_veto.released == 0

    # When every rank reports releasable=True, release_storage() is invoked once.
    rt_ok = _ProtocolLazyRuntime("custom-lazy", releasable=True)
    _run_race(rt_ok, lambda p: p, lambda p: p)
    assert rt_ok.released == 1


def test_collective_race_releases_losing_restored_lazy_champion(monkeypatch):
    """Restored lazy champion defeated by a pending challenger must still be released."""
    from b12x.preparation import _collective as collective
    from b12x.preparation.types import CollectiveRequirement, FrozenMapping

    class _ProtocolLazyRuntime:
        def __init__(self, key: str):
            self._key = key
            self.released = 0

        def lazy_storage_key(self):
            return self._key

        def can_release_storage(self):
            return True

        def release_storage(self):
            self.released += 1

    rt_lazy = _ProtocolLazyRuntime("restored-lazy-champ")
    non_lazy_rt = SimpleNamespace()

    def fake_prepare_trial(
        _job, _obligation, index, assignment, config, live, **_kwargs
    ):
        if False:
            yield
        rt = rt_lazy if index == 0 else non_lazy_rt
        trial = SimpleNamespace(
            index=index,
            assignment=assignment,
            config=config,
            state=SimpleNamespace(runtime=rt),
            call=SimpleNamespace(benchmark_repetitions=1),
            latency_us=None,
            close=lambda: None,
        )
        live.append(trial)
        return trial

    def fake_measure(trials, **_kwargs):
        if False:
            yield
        return SimpleNamespace(
            latencies_us=(10.0, 2.0),
            winner_index=1,
            samples_us=((10.0,), (2.0,)),
            champion_samples_us=(10.0,),
            challenger_samples_us=(2.0,),
            decisive=True,
        )

    monkeypatch.setattr(collective, "_prepare_trial", fake_prepare_trial)
    monkeypatch.setattr(
        collective,
        "RaceLedger",
        lambda **_kwargs: SimpleNamespace(
            phase_seconds={},
            add_phase=lambda *_a, **_k: None,
            prepared=lambda *_a, **_k: None,
            compared=lambda *_a, **_k: None,
            finished=lambda *_a, **_k: None,
            commit=lambda *_a, **_k: None,
            observer=lambda *_a, **_k: None,
            batch=lambda *_a, **_k: None,
        ),
    )

    def fake_restore_after_publish(_ob, _cache, _idx):
        if False:
            yield
        return {}

    job = SimpleNamespace(
        session=SimpleNamespace(
            _race_progress_cache=lambda: None,
            device=SimpleNamespace(ordinal=0, identity=None),
            _cache=None,
            _autotune_effort="default",
            _scratch_limit=None,
            _synchronize=lambda: None,
            _plans=(),
            reclaim_programs_enabled=False,
            rounds=1,
            compile_workers=0,
        ),
        _timing=SimpleNamespace(
            record=lambda *a, **k: None, span=lambda *a, **k: nullcontext()
        ),
        _program_cache={},
        _maybe_reclaim_device_pressure=lambda: None,
        _measure=fake_measure,
        _restored=0,
        _benchmarked=0,
        _candidates_prepared=0,
        _batch_index=0,
        _batch_candidates=0,
        _restored_measurements=lambda _ob, _cache, _idx: {0: 10.0},
        _restore_after_publish=fake_restore_after_publish,
        _selection=lambda ob, cfg, src, asgn: SimpleNamespace(
            config=cfg, source=src, assignment=asgn
        ),
    )
    obligation = SimpleNamespace(
        request=SimpleNamespace(
            name="ar",
            collective=CollectiveRequirement(key="ar", ranks=(0, 1)),
            finalist_policy=None,
            plan=SimpleNamespace(contract=SimpleNamespace()),
        ),
        candidates=[
            (FrozenMapping({"impl": "lazy"}), "cfg_lazy"),
            (FrozenMapping({"impl": "fast"}), "cfg_fast"),
        ],
        coverage={},
        key="non-none-key",
        cache_pending=False,
    )
    gen = collective.race(job, obligation)
    req = next(gen)
    assert req.step == "restored"
    req = gen.send(
        (SimpleNamespace(payload=req.payload), SimpleNamespace(payload=req.payload))
    )
    assert req.step == "selected"
    assert req.payload["lazy_keys"] == ("restored-lazy-champ",)
    req = gen.send(
        (SimpleNamespace(payload=req.payload), SimpleNamespace(payload=req.payload))
    )
    assert req.step == "release_lazy"
    assert req.payload["releasable"] == (True,)
    with pytest.raises(StopIteration) as stop:
        gen.send(
            (SimpleNamespace(payload=req.payload), SimpleNamespace(payload=req.payload))
        )
    assert stop.value.value.config == "cfg_fast"
    assert rt_lazy.released == 1
