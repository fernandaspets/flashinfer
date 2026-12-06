"""Per-candidate measurements survive candidate-contract and program changes."""

import json
import sqlite3
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import struct

from b12x._lib.compile_plan import ProgramKey
from b12x.preparation import CollectiveRequirement, PreparedCall
from b12x.preparation import _artifact, _collective, _race_cache, _restore
from b12x.preparation import session as session_module
from b12x.preparation._race_cache import RaceCache, RaceCheckpoint
from b12x.preparation.session import PreparationJob, _Obligation
from b12x.preparation.types import FrozenMapping

from .test_defaults import Config, contract
from .test_session import _cuda_error, _deterministic_timer, request, session

PROTOCOL = {
    "rounds": 3,
    "samples": 2,
    "race_batch": 4,
    "cache_policy": "cold",
    "elimination_margin": 1.1,
    "survivor_rounds": 3,
    "round_budget_us": 256.0,
}


def _context(**changes):
    context = dict(
        kind="local",
        component_id="test.arithmetic",
        query={"rows": 3},
        invocation={"mode": "a"},
        pin=None,
        dependencies=[],
        protocol=PROTOCOL,
    )
    context.update(changes)
    return context


def _record(
    candidates,
    *,
    fingerprint="f1",
    dependencies=(),
    dependency_selections=None,
    rejected=(),
    **context,
):
    """A ledger record with ``candidates`` as (width, programs, latency, local)."""
    base = _context(**context)
    return {
        "ledger_version": 1,
        "kind": base["kind"],
        "key": fingerprint,
        "component_id": base["component_id"],
        "query": base["query"],
        "invocation": base["invocation"],
        "pin": base["pin"],
        "dependencies": list(dependencies),
        **(
            {}
            if dependency_selections is None
            else {"dependency_selections": dependency_selections}
        ),
        "protocol": base["protocol"],
        "candidates": [
            {
                "index": index,
                "config": {"width": width},
                "programs": [list(program) for program in programs],
                "local": local,
                "latency_us": latency,
            }
            for index, (width, programs, latency, local) in enumerate(candidates)
        ],
        "rejected": [{"index": index} for index in rejected],
    }


def _programs(width, version=1):
    return [("triton", f"w{width}-v{version}")]


def test_restore_identity_ignores_contract_and_tracks_timing_context():
    identity = _restore.restore_identity(**_context())
    record = _record([])
    assert _restore.record_identity(record) == identity
    assert (
        _restore.record_identity(
            {
                **record,
                "key": "other",
                "candidate_contract_version": 2,
                "candidate_programs": "x",
                "effort": "audit",
            }
        )
        == identity
    )
    changes = (
        {"query": {"rows": 4}},
        {"invocation": {"mode": "b"}},
        {"pin": {"width": 2}},
        {"protocol": {**PROTOCOL, "race_batch": 8}},
        {"protocol": {**PROTOCOL, "cache_policy": "warm"}},
        {"dependencies": [{"component": "x", "config": {"width": 1}}]},
        {"component_id": "test.other"},
    )
    for change in changes:
        assert _restore.restore_identity(**_context(**change)) != identity
    dependency = [{"component": "x", "config": {"width": 1}}]
    assert _restore.restore_identity(
        **_context(dependencies=dependency)
    ) != _restore.restore_identity(
        **_context(dependencies=[{"component": "x", "config": {"width": 2}}])
    )
    # Collective identities require and digest their members.
    assert _restore.restore_identity(**_context(kind="collective")) is None
    members = {"measurement": "m", "ranks": [0, 1], "devices": ["a", "b"]}
    collective = _restore.restore_identity(
        **_context(kind="collective", members=members)
    )
    assert collective not in (None, identity)
    assert collective != _restore.restore_identity(
        **_context(kind="collective", members={**members, "devices": ["a", "c"]})
    )


def test_legacy_dependency_names_are_strict_by_default():
    legacy = _record([], dependencies=["weights"])
    assert _restore.record_identity(legacy) is None
    names = _restore.record_identity(legacy, dependency_policy=_restore.NAMES)
    assert names == _restore.restore_identity(**_context(dependencies=["weights"]))
    payload = [{"component": "w", "config": {"width": 1}}]
    current = _record([], dependencies=["weights"], dependency_selections=payload)
    assert _restore.record_identity(current) == _restore.restore_identity(
        **_context(dependencies=payload)
    )
    # Without dependencies both policies agree.
    plain = _record([])
    assert _restore.record_identity(plain) == _restore.record_identity(
        plain, dependency_policy=_restore.NAMES
    )


def test_candidate_identity_requires_programs_and_ignores_null_fields():
    assert _restore.candidate_identity({"width": 1}, []) is None
    identity = _restore.candidate_identity(
        {"width": 1}, [("triton", "b"), ("cute", "a")]
    )
    assert identity == _restore.candidate_identity(
        {"width": 1}, [["cute", "a"], ["triton", "b"]]
    )
    # A config field added with a null default keeps old configs equal.
    assert identity == _restore.candidate_identity(
        {"width": 1, "split": None}, [("cute", "a"), ("triton", "b")]
    )
    assert identity != _restore.candidate_identity(
        {"width": 1, "split": 0}, [("cute", "a"), ("triton", "b")]
    )
    assert identity != _restore.candidate_identity({"width": 1}, [("cute", "a")])
    assert identity != _restore.candidate_identity(
        {"width": 2}, [("triton", "b"), ("cute", "a")]
    )


def test_match_latency_prefers_exact_programs_then_artifact_digests():
    a1, a2 = (
        _restore.program_list([("cute", "a1")]),
        _restore.program_list([("cute", "a2")]),
    )
    b = _restore.program_list([("cute", "b")])
    rows = [(a1, 4.0, 1), (b, 9.0, 3)]
    assert _restore.match_latency(rows, a1) == 4.0
    assert _restore.match_latency(rows, a2) is None
    digests = {"a1": "x", "a2": "x", "b": "y"}

    def lookup(programs):
        return _restore.program_digests(programs, digests.get)

    assert _restore.match_latency(rows, a2, lookup) == 4.0
    # The newest live row with equal digests wins; an exact tombstone decides.
    assert _restore.match_latency(rows + [(a2, None, 5)], a2, lookup) is None
    newer = rows + [(_restore.program_list([("cute", "a3")]), 2.0, 4)]
    digests["a3"] = "x"
    assert _restore.match_latency(newer, a2, lookup) == 2.0
    # Programs without digests (other dialects, missing objects) never match.
    triton = _restore.program_list([("triton", "a1"), ("cute", "a2")])
    assert _restore.match_latency(rows, triton, lookup) is None
    del digests["a1"], digests["a3"]
    assert _restore.match_latency(rows, a2, lookup) is None


def _section_headers(sections, names_offset):
    return b"".join(
        struct.pack(
            "<IIQQQQIIQQ", name, kind, flags, 0, offset, len(body), 0, info, 1, 0
        )
        for (name, kind, flags, info, body), offset in sections
    )


def _elf(machine, sections):
    """Little-endian ELF64 with ``sections`` as (name, type, flags, info, body)."""
    names = b"\0"
    named = []
    for name, kind, flags, info, body in sections:
        named.append((len(names), kind, flags, info, body))
        names += name.encode() + b"\0"
    named.append((len(names), 3, 0, 0, names + b".shstrtab\0"))
    entries = [(0, 0, 0, 0, b"")] + named
    data = bytearray(64)
    placed = []
    for entry in entries:
        placed.append((entry, len(data)))
        data += entry[4]
    shoff = len(data)
    data += _section_headers(placed, 0)
    header = bytearray(64)
    header[0:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<HH", header, 16, 1, machine)
    struct.pack_into("<Q", header, 40, shoff)
    struct.pack_into("<HHH", header, 58, 64, len(entries), len(entries) - 1)
    data[0:64] = header
    return bytes(data)


def _cubin(key, code=b"\x01\x02", registers=32, shared=1024):
    return _elf(
        _artifact.EM_CUDA,
        [
            (f".text.b12x_cute_{key}_kernel", 1, 6, (registers << 24) | 3, code),
            (f".nv.info.b12x_cute_{key}_kernel", 0x70000000, 0, 0, b"\x04\x11"),
            (f".nv.shared.b12x_cute_{key}_kernel", 8, 3, 0, b"\0" * shared),
            (f".nv.constant0.b12x_cute_{key}_kernel", 1, 2, 0, b"\0" * 64),
            (".strtab", 3, 0, 0, f"b12x_cute_{key}_kernel\0".encode()),
        ],
    )


def _host_object(key, cubin):
    """A host relocatable embedding ``cubin`` as ``<prefix>_cubin`` data."""
    return _elf(
        62,
        [
            (".text", 1, 6, 0, f"host launch b12x_cute_{key}".encode()),
            (".rodata", 1, 2, 0, b"pad" + cubin + b"tail"),
            (".strtab", 3, 0, 0, f"b12x_cute_{key}_cubin\0".encode()),
        ],
    )


def test_artifact_digest_ignores_names_and_tracks_code(tmp_path):
    digest = _artifact.artifact_digest(_host_object("a" * 64, _cubin("a" * 64)))
    assert digest is not None
    assert digest == _artifact.artifact_digest(_host_object("b" * 64, _cubin("b" * 64)))
    for changed in (
        _cubin("a" * 64, code=b"\x01\x03"),
        _cubin("a" * 64, registers=40),
        _cubin("a" * 64, shared=2048),
    ):
        assert _artifact.artifact_digest(_host_object("a" * 64, changed)) != digest
    # No embedded cubin (e.g. a compressed fatbin): no digest.
    assert (
        _artifact.artifact_digest(_host_object("a" * 64, b"\x50\xed\x55\xba")) is None
    )
    assert _artifact.artifact_digest(b"not an object") is None
    path = _artifact.object_path(tmp_path, "c" * 64)
    path.parent.mkdir()
    path.write_bytes(_host_object("c" * 64, _cubin("c" * 64)))
    assert _artifact.file_digest(path) == digest
    assert _artifact.file_digest(tmp_path / "missing.o") is None


def _legacy_ledger(path, records):
    """Write ``ledger_v1`` rows the way a pre-restore build did."""
    connection = sqlite3.connect(path)
    connection.execute(
        "CREATE TABLE ledger_v1 (id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "key TEXT NOT NULL, shard_index INTEGER NOT NULL, "
        "shard_count INTEGER NOT NULL, session TEXT NOT NULL, "
        "wall_time REAL NOT NULL, payload TEXT NOT NULL)"
    )
    connection.executemany(
        "INSERT INTO ledger_v1 (key, shard_index, shard_count, session, "
        "wall_time, payload) VALUES (?, 0, 1, 's', 0, ?)",
        [(record.get("key", "x"), json.dumps(record)) for record in records],
    )
    connection.commit()
    connection.close()


def test_backfill_is_idempotent_and_latest_record_wins(tmp_path, monkeypatch):
    path = tmp_path / "progress.sqlite3"
    _legacy_ledger(
        path,
        [
            _record(
                [
                    (1, _programs(1), 5.0, True),
                    (2, _programs(2), 3.0, True),
                    (4, [], 2.0, True),
                    (8, _programs(8), 9.0, False),
                ],
                fingerprint="v16",
            ),
            _record(
                [
                    (1, _programs(1), 4.0, True),
                    (2, _programs(2), None, True),
                ],
                fingerprint="v17",
                rejected=(1,),
            ),
            _record([(1, _programs(1), 1.0, True)], dependencies=["weights"]),
            {"not": "a ledger record"},
        ],
    )
    identity = _restore.restore_identity(**_context())
    one, one_programs = _restore.candidate_identity({"width": 1}, _programs(1))
    two, two_programs = _restore.candidate_identity({"width": 2}, _programs(2))
    parsed = []
    original = _race_cache.restore_rows
    monkeypatch.setattr(
        _race_cache,
        "restore_rows",
        lambda record: (parsed.append(record), original(record))[1],
    )
    cache = RaceCache(path)
    try:
        # Width 2 was rejected by the newer record; width 4 has no programs and
        # width 8 belongs to another shard; the dependent legacy row is strict.
        assert cache.restore_candidates(identity) == {
            one: [(one_programs, 4.0, 2)],
            two: [(two_programs, None, 2)],
        }
        assert len(parsed) == 4
    finally:
        cache.close()
    for _ in range(2):
        cache = RaceCache(path)
        try:
            assert cache.restore_candidates(identity)[one] == [(one_programs, 4.0, 2)]
        finally:
            cache.close()
    assert len(parsed) == 4
    cache = RaceCache(path)
    try:
        cache.append_ledger(
            "v18",
            shard_index=0,
            shard_count=1,
            session="s",
            record=_record(
                [(1, _programs(1), 6.0, True), (2, _programs(2), 2.5, True)]
            ),
        )
        assert cache.restore_candidates(identity) == {
            one: [(one_programs, 6.0, 5)],
            two: [(two_programs, 2.5, 5)],
        }
        assert cache._high_water() == 5
    finally:
        cache.close()
    cache = RaceCache(path)
    cache.close()
    assert len(parsed) == 5


def test_synthesized_checkpoint_covers_only_the_local_shard(tmp_path):
    path = tmp_path / "progress.sqlite3"
    cache = RaceCache(path)
    cache.append_ledger(
        "old",
        shard_index=0,
        shard_count=1,
        session="s",
        record=_record(
            [
                (width, _programs(width), latency, True)
                for width, latency in ((1, 4.0), (2, 1.0), (4, 3.0), (8, 2.0))
            ]
        ),
    )
    job = PreparationJob.__new__(PreparationJob)
    job._timing = SimpleNamespace(span=lambda name: nullcontext())
    configs = [Config(width) for width in (1, 2, 4, 8)]
    obligation = _Obligation(
        request=None,
        configuration=None,
        candidates=[(FrozenMapping({"width": c.width}), c) for c in configs],
        payloads={id(c): FrozenMapping({"width": c.width}) for c in configs},
        programs={
            FrozenMapping({"width": c.width}): frozenset(
                ProgramKey(*program) for program in _programs(c.width)
            )
            for c in configs
        },
        restore_identity=_restore.restore_identity(**_context()),
    )
    try:
        # Rank 1 of 2 owns indices 1 and 3; index 1 has the lower latency.
        checkpoint, synthesized = job._load_checkpoint(obligation, cache, "k", [1, 3])
        assert synthesized
        assert checkpoint == RaceCheckpoint({1: 1.0, 3: 2.0}, 1)
        # Rank 0 owns 0 and 2: argmin among them only.
        obligation.restore_checkpoint = None
        checkpoint, _ = job._load_checkpoint(obligation, cache, "k0", [0, 2])
        assert checkpoint == RaceCheckpoint({0: 4.0, 2: 3.0}, 2)
        # A same-key checkpoint is preferred over restore rows.
        cache.save("k0", RaceCheckpoint({0: 9.0}, 0))
        assert job._load_checkpoint(obligation, cache, "k0", [0, 2]) == (
            RaceCheckpoint({0: 9.0}, 0),
            False,
        )
        obligation.restore_disabled = True
        obligation.restore_checkpoint = None
        assert job._load_checkpoint(obligation, cache, "k1", [1, 3]) == (None, False)
    finally:
        cache.close()


def _fake_programs(monkeypatch, versions, dialect="triton"):
    """Give each width program keys that change with ``versions[width]``."""

    def describe(job, obligation, config):
        payload = job._payload(obligation, config)
        programs = frozenset(
            {ProgramKey(dialect, f"w{config.width}-v{versions.get(config.width, 1)}")}
        )
        obligation.programs[payload] = programs
        return programs
        yield

    monkeypatch.setattr(PreparationJob, "_describe_programs", describe)
    monkeypatch.setattr(PreparationJob, "_programs_available", lambda job, p: True)


def _race_request(attempted, rejected=(), tuning=None, **kwargs):
    def benchmark(state):
        attempted.append(state.value)

        def run():
            if state.value in rejected:
                raise rejected[state.value]
            return state.value

        return PreparedCall(run=run, produce=lambda: None)

    return request(
        name="race",
        tuning=contract(values=(1, 2, 4, 8)) if tuning is None else tuning,
        benchmark=benchmark,
        **kwargs,
    )


def test_race_restores_unchanged_candidates_and_retimes_the_champion(
    tmp_path, monkeypatch
):
    # Latency is |3 * width - 6| + 1: widths 1, 2, 4, 8 take 4, 1, 7, 19 us.
    batches, attempted, versions = [], [], {}
    _deterministic_timer(monkeypatch, batches=batches)
    _fake_programs(monkeypatch, versions)
    with session(tmp_path, race_batch=2) as engine:
        result = engine.prepare((_race_request(attempted),))
        assert result.benchmarked_candidates == 4
        assert result.selections["race"].config.width == 2
    assert batches == [(3, 6), (6, 12, 24)]

    # Width 4's programs change: its race key changes and only it is measured,
    # against the re-timed restored champion.
    versions[4] = 2
    batches.clear()
    attempted.clear()
    with session(tmp_path, race_batch=2) as engine:
        result = engine.prepare((_race_request(attempted),))
        assert result.selections["race"].source == "tuned"
        assert result.selections["race"].config.width == 2
        assert result.benchmarked_candidates == 1
        assert result.restored_candidates == 3
        assert result.coverage["race"]["measured_count"] == 4
        records = engine._race_progress_cache().ledger_records()
    assert batches == [(6, 12)]
    assert attempted == [6, 12]
    restored = {c["index"]: c["restored"] for c in records[-1]["record"]["candidates"]}
    assert restored == {0: True, 1: True, 2: False, 3: True}

    # The champion's programs change: the best unchanged candidate carries.
    versions[2] = 2
    batches.clear()
    with session(tmp_path, race_batch=2) as engine:
        result = engine.prepare((_race_request([]),))
        assert result.benchmarked_candidates == 1
        assert result.restored_candidates == 3
        assert result.selections["race"].config.width == 2
    assert batches == [(3, 6)]

    # Only the candidate contract changes: every timing restores, none re-run.
    batches.clear()
    attempted.clear()
    tuning = replace(contract(values=(1, 2, 4, 8)), candidate_contract_version=2)
    with session(tmp_path, race_batch=2) as engine:
        result = engine.prepare((_race_request(attempted, tuning=tuning),))
        assert result.selections["race"].source == "tuned"
        assert result.selections["race"].config.width == 2
        assert result.benchmarked_candidates == 0
        assert result.restored_candidates == 4
    assert batches == []
    assert attempted == []


def test_race_restores_rekeyed_programs_with_equal_artifacts(tmp_path, monkeypatch):
    batches, versions, reads = [], {}, []
    _deterministic_timer(monkeypatch, batches=batches)
    _fake_programs(monkeypatch, versions, dialect="cute")

    def file_digest(path):
        # Width 8's rebuilt object differs; every other rebuild is identical.
        key = Path(path).stem
        reads.append(key)
        return "changed" if key == "w8-v2" else key.split("-v")[0]

    monkeypatch.setattr(session_module, "file_digest", file_digest)
    with session(tmp_path, race_batch=2) as engine:
        engine.prepare((_race_request([]),))
    # Digests of measured candidates are recorded with the ledger record.
    assert sorted(reads) == ["w1-v1", "w2-v1", "w4-v1", "w8-v1"]
    versions.update({1: 2, 2: 2, 4: 2, 8: 2})
    batches.clear()
    reads.clear()
    attempted = []
    with session(tmp_path, race_batch=2) as engine:
        result = engine.prepare((_race_request(attempted),))
        assert result.selections["race"].config.width == 2
        assert result.restored_candidates == 3
        assert result.benchmarked_candidates == 1
    assert attempted == [6, 24]
    # Recorded digests are not recomputed.
    assert not {"w1-v1", "w2-v1", "w4-v1", "w8-v1"} & set(reads)


def test_rejected_restored_champion_disables_restore_for_the_race(
    tmp_path, monkeypatch
):
    batches, versions = [], {}
    _deterministic_timer(monkeypatch, batches=batches)
    _fake_programs(monkeypatch, versions)
    with session(tmp_path, race_batch=2) as engine:
        engine.prepare((_race_request([]),))
    versions[4] = 2
    batches.clear()
    attempted = []
    error = _cuda_error(monkeypatch)
    with session(tmp_path, race_batch=2) as engine:
        result = engine.prepare((_race_request(attempted, rejected={6: error}),))
        assert result.restored_candidates == 0
        assert result.rejected_candidates == 1
        assert result.benchmarked_candidates == 3
        assert result.selections["race"].config.width == 1
    assert attempted == [6, 3, 6, 12, 24]
    assert batches == [(3, 12), (3, 24)]


def test_collective_race_skips_restored_losers_and_remeasures_the_champion(
    tmp_path, monkeypatch
):
    batches, versions = [], {}
    _deterministic_timer(monkeypatch, batches=batches)
    _fake_programs(monkeypatch, versions)
    monkeypatch.setattr(
        _collective, "capture_benchmark_call", lambda call, **kwargs: call
    )

    def requests(attempted):
        tuning = replace(
            contract(values=(1, 2, 4, 8)), collective_signature=lambda q: q.rows
        )
        return (
            _race_request(
                attempted,
                tuning=tuning,
                collective=CollectiveRequirement("group/restore", (0, 1)),
            ),
        )

    def coordinate(progress):
        if progress.ready_collective_tuning is not None:
            exchange = progress.ready_collective_tuning
            return (exchange, exchange)
        if progress.ready_collectives:
            return progress.ready_collectives[0].key
        return None

    with session(tmp_path) as engine:
        result = engine.prepare(requests([]), coordinator=coordinate)
        assert result.benchmarked_candidates == 4
        assert result.selections["race"].config.width == 2
    versions[8] = 2
    batches.clear()
    attempted = []
    with session(tmp_path) as engine:
        result = engine.prepare(requests(attempted), coordinator=coordinate)
        assert result.selections["race"].source == "tuned"
        assert result.selections["race"].config.width == 2
        assert result.benchmarked_candidates == 1
        assert result.restored_candidates == 3
        assert result.coverage["race"]["measured_count"] == 4
    assert batches == [(6, 24)]
    assert attempted == [6, 24]


def _write_progress(path, records):
    cache = RaceCache(path)
    try:
        for shard, record in records:
            cache.append_ledger(
                record["key"],
                shard_index=shard,
                shard_count=2,
                session="s",
                record=record,
            )
    finally:
        cache.close()


def test_replay_classifies_requests_against_older_databases(tmp_path):
    old, new = tmp_path / "old.progress.sqlite3", tmp_path / "new.progress.sqlite3"
    rows = (3, 5, 7)

    def shards(
        key, row, versions, *, component="test.arithmetic", deps=None, names=False
    ):
        latencies = {1: 4.0, 2: 1.0, 4: 7.0, 8: 19.0}
        result = []
        for shard in (0, 1):
            candidates = [
                (
                    width,
                    _programs(width, versions.get(width, 1)),
                    latencies[width] if index % 2 == shard else None,
                    index % 2 == shard,
                )
                for index, width in enumerate((1, 2, 4, 8))
            ]
            record = _record(
                candidates,
                fingerprint=key,
                query={"rows": row},
                component_id=component,
                dependencies=["weights"] if deps is not None or names else (),
                dependency_selections=deps,
            )
            local = [i for i in range(4) if i % 2 == shard]
            best = min(local, key=lambda i: candidates[i][2])
            record["champion"] = {"index": best, "latency_us": candidates[best][2]}
            result.append((shard, record))
        return result

    _write_progress(
        old,
        shards("o3", 3, {})
        + shards("o5", 5, {})
        + shards("o9", 9, {}, component="test.other")
        + shards("od", 11, {}, names=True),
    )
    _write_progress(
        new,
        shards("n3", 3, {})  # every candidate unchanged
        + shards("n5", 5, {2: 2})  # champion changed
        + shards("n7", 7, {})  # query absent from the old database
        + shards("n9", 9, {w: 2 for w in (1, 2, 4, 8)}, component="test.other")
        + shards("nd", 11, {}, deps=[{"component": "w"}]),
    )
    cache = RaceCache(new)
    cache.save("unfinished", RaceCheckpoint({0: 1.0}, 0))
    cache.close()
    root = Path(__file__).resolve().parents[4]
    output = tmp_path / "replay.json"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "b12x.tools.restore_replay",
            "--new",
            str(new),
            "--old",
            str(old),
            "--json",
            str(output),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "strict" in completed.stdout
    report = json.loads(output.read_text())
    strict, names = report["policies"]["strict"], report["policies"]["names"]
    overall = strict["overall"]
    assert overall["requests"] == 5
    assert overall["by_class"] == {"full": 1, "partial": 1, "none": 3}
    assert overall["candidates"] == 20
    assert overall["restorable"] == 7
    assert overall["champion_unchanged"] == 1
    assert strict["components"]["test.other"]["by_class"] == {"none": 1}
    # Names-only matching restores the dependent request's legacy rows.
    assert names["overall"]["by_class"] == {"full": 2, "partial": 1, "none": 2}
    assert report["unfinished_requests"] == 1
    # Old databases are opened read-only and stay untouched.
    connection = sqlite3.connect(old)
    assert connection.execute("SELECT COUNT(*) FROM ledger_v1").fetchone() == (8,)
    connection.close()
