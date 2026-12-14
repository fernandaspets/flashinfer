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

import pytest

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
        query_schema_version=1,
        config_schema_version=1,
        semantic_version=1,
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
        "query_schema_version": base["query_schema_version"],
        "config_schema_version": base["config_schema_version"],
        "semantic_version": base["semantic_version"],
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
        {"query_schema_version": 2},
        {"config_schema_version": 2},
        {"semantic_version": 2},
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
    # compile_workers does not perturb restore identity for either current or legacy rows.
    assert (
        _restore.restore_identity(
            **_context(protocol={**PROTOCOL, "compile_workers": 8})
        )
        == identity
    )
    assert (
        _restore.record_identity(
            _record([], protocol={**PROTOCOL, "compile_workers": 4})
        )
        == identity
    )
    # Missing contract version fields fail closed under STRICT but remain readable under NAMES.
    for field in ("query_schema_version", "config_schema_version", "semantic_version"):
        unversioned = dict(record)
        del unversioned[field]
        assert _restore.record_identity(unversioned) is None
        assert (
            _restore.record_identity(unversioned, dependency_policy=_restore.NAMES)
            is not None
        )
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
    # Exact and artifact-digest matches share descending ledger_id precedence,
    # including None rejection tombstones.
    assert _restore.match_latency(rows + [(a2, None, 5)], a2, lookup) is None
    a3 = _restore.program_list([("cute", "a3")])
    digests["a3"] = "x"
    newer = rows + [(a3, 2.0, 4)]
    assert _restore.match_latency(newer, a2, lookup) == 2.0
    assert _restore.match_latency(newer, a1, lookup) == 2.0
    tombstoned = newer + [(a2, None, 5)]
    assert _restore.match_latency(tombstoned, a3, lookup) is None
    assert _restore.match_latency(tombstoned, a1, lookup) is None
    # Other dialects' keys must be equal themselves; CuTe ones by digest.
    mixed = _restore.program_list([("triton", "t1"), ("cute", "a1")])
    rows_mixed = rows + [(mixed, 3.0, 6)]
    rekeyed = _restore.program_list([("triton", "t1"), ("cute", "a2")])
    assert _restore.match_latency(rows_mixed, rekeyed, lookup) == 3.0
    other = _restore.program_list([("triton", "t2"), ("cute", "a2")])
    assert _restore.match_latency(rows_mixed, other, lookup) is None
    # Missing objects never match.
    del digests["a1"], digests["a3"]
    assert _restore.match_latency(rows, a2, lookup) is None


def _section_headers(sections, names_offset):
    return b"".join(
        struct.pack(
            "<IIQQQQIIQQ",
            name,
            kind,
            flags,
            0,
            offset,
            len(body),
            link,
            info,
            1,
            entsize,
        )
        for (name, kind, flags, link, info, entsize, body), offset in sections
    )


def _elf(machine, sections, *, e_flags=0):
    """Little-endian ELF64 with ``sections`` tuples of 5 or 7 header fields."""
    names = b"\0"
    named = []
    for section in sections:
        if len(section) == 5:
            name, kind, flags, info, body = section
            link = entsize = 0
        else:
            name, kind, flags, link, info, entsize, body = section
        named.append((len(names), kind, flags, link, info, entsize, body))
        names += name.encode() + b"\0"
    named.append((len(names), 3, 0, 0, 0, 0, names + b".shstrtab\0"))
    entries = [(0, 0, 0, 0, 0, 0, b"")] + named
    data = bytearray(64)
    placed = []
    for entry in entries:
        placed.append((entry, len(data)))
        data += entry[6]
    shoff = len(data)
    data += _section_headers(placed, 0)
    header = bytearray(64)
    header[0:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<HH", header, 16, 1, machine)
    struct.pack_into("<Q", header, 40, shoff)
    struct.pack_into("<I", header, 48, e_flags)
    struct.pack_into("<HHH", header, 58, 64, len(entries), len(entries) - 1)
    data[0:64] = header
    return bytes(data)


def _cubin(
    key,
    code=b"\x01\x02",
    registers=32,
    shared=1024,
    *,
    e_flags=0,
    nv_info=b"\x04\x11",
    const_bank="constant2",
    const_data=b"\xaa\xbb",
    extra_sections=(),
):
    return _elf(
        _artifact.EM_CUDA,
        [
            (f".text.b12x_cute_{key}_kernel", 1, 6, (registers << 24) | 3, code),
            (f".nv.info.b12x_cute_{key}_kernel", 0x70000000, 0, 0, nv_info),
            (f".nv.shared.b12x_cute_{key}_kernel", 8, 3, 0, b"\0" * shared),
            (f".nv.constant0.b12x_cute_{key}_kernel", 1, 2, 0, b"\0" * 64),
            (f".nv.{const_bank}.b12x_cute_{key}_kernel", 1, 2, 0, const_data),
            (".strtab", 3, 0, 0, f"b12x_cute_{key}_kernel\0".encode()),
            *extra_sections,
        ],
        e_flags=e_flags,
    )


def _symtab(symbols):
    """Build (.strtab, .symtab) bytes for ``symbols`` as iterable of names."""
    strtab = bytearray(b"\0")
    symtab = bytearray(24)
    for name in symbols:
        offset = len(strtab)
        strtab.extend(name.encode() + b"\0")
        symtab.extend(struct.pack("<IBBHQQ", offset, 0x12, 0, 1, 0, 8))
    return bytes(strtab), bytes(symtab)


def _host_object(
    key,
    cubin,
    *,
    host_text=None,
    rodata_tail=b"tail",
    data_bytes=b"\x10\x20",
    reloc_symbol=None,
    reloc_addend=0,
    extra_symbols=(),
):
    """A host relocatable embedding ``cubin`` alongside launch stub sections."""
    target = f"b12x_cute_{key}_kernel" if reloc_symbol is None else reloc_symbol
    symbols = (*extra_symbols, target)
    sym_index = len(symbols)
    strtab, symtab = _symtab(symbols)
    rela = struct.pack("<QQq", 4, (sym_index << 32) | 2, reloc_addend)
    text = f"host launch b12x_cute_{key}".encode() if host_text is None else host_text
    return _elf(
        62,
        [
            (".text", 1, 6, 0, text),
            (".rodata", 1, 2, 0, b"pad" + cubin + rodata_tail),
            (".data", 1, 3, 0, data_bytes),
            (".strtab", 3, 0, 0, strtab),
            (".symtab", 2, 0, 4, 1, 24, symtab),
            (".rela.text", 4, 0, 5, 1, 24, rela),
        ],
    )


def test_artifact_digest_ignores_names_and_tracks_code(tmp_path):
    key_a, key_b, key_c = "a" * 64, "b" * 64, "c" * 64
    digest = _artifact.artifact_digest(_host_object(key_a, _cubin(key_a)), key_a)
    assert digest is not None
    assert digest == _artifact.artifact_digest(
        _host_object(key_b, _cubin(key_b)), key_b
    )
    # Reordering symtab entries while keeping the scrubbed symbol name matches.
    assert digest == _artifact.artifact_digest(
        _host_object(key_b, _cubin(key_b), extra_symbols=("unused_helper",)),
        key_b,
    )
    for changed in (
        _host_object(key_a, _cubin(key_a, code=b"\x01\x03")),
        _host_object(key_a, _cubin(key_a, registers=40)),
        _host_object(key_a, _cubin(key_a, shared=2048)),
        _host_object(key_a, _cubin(key_a, e_flags=0x00010078)),
        _host_object(key_a, _cubin(key_a, nv_info=b"\x04\x22")),
        _host_object(key_a, _cubin(key_a, const_bank="constant3")),
        _host_object(
            key_a, _cubin(key_a), host_text=f"grid=2 b12x_cute_{key_a}".encode()
        ),
        _host_object(key_a, _cubin(key_a), rodata_tail=b"TAIL"),
        _host_object(key_a, _cubin(key_a), data_bytes=b"\x10\x21"),
        _host_object(key_a, _cubin(key_a), reloc_symbol="cuLaunchKernelEx"),
        _host_object(key_a, _cubin(key_a), reloc_addend=8),
    ):
        assert _artifact.artifact_digest(changed, key_a) != digest
    # Out-of-range sh_info in a corrupt cubin relocation fails closed.
    bad_reloc = _cubin(key_a, extra_sections=[(".rela.bad", 4, 0, 99, b"\0" * 24)])
    assert _artifact.artifact_digest(_host_object(key_a, bad_reloc), key_a) is None
    # No embedded cubin (e.g. a compressed fatbin): no digest.
    assert (
        _artifact.artifact_digest(_host_object(key_a, b"\x50\xed\x55\xba"), key_a)
        is None
    )
    assert _artifact.artifact_digest(b"not an object", key_a) is None
    path = _artifact.object_path(tmp_path, key_c)
    path.parent.mkdir()
    path.write_bytes(_host_object(key_c, _cubin(key_c)))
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


def _publish_on_compile(monkeypatch, changed=()):
    """CuTe objects exist only once compiled; ``changed`` keys rebuild new code."""
    published = set()
    compile_ = PreparationJob._compile

    def compile(job, obligation, config, *, required):
        programs = yield from compile_(job, obligation, config, required=required)
        published.update(program.key for program in programs)
        return programs

    def file_digest(path):
        key = Path(path).stem
        if key not in published:
            return None
        return "changed" if key in changed else key.split("-v")[0]

    monkeypatch.setattr(PreparationJob, "_compile", compile)
    monkeypatch.setattr(
        PreparationJob,
        "_programs_available",
        lambda job, programs: {program.key for program in programs} <= published,
    )
    monkeypatch.setattr(session_module, "file_digest", file_digest)


def test_race_restores_rekeyed_programs_once_their_objects_are_published(
    tmp_path, monkeypatch
):
    # Every program key changes, as after a compiler or key-code bump, so no
    # rebuilt object exists when the race looks up its restore rows.
    batches, versions = [], {}
    _deterministic_timer(monkeypatch, batches=batches)
    _fake_programs(monkeypatch, versions, dialect="cute")
    _publish_on_compile(monkeypatch, changed={"w8-v2"})
    with session(tmp_path, race_batch=2) as engine:
        assert engine.prepare((_race_request([]),)).benchmarked_candidates == 4
    versions.update({1: 2, 2: 2, 4: 2, 8: 2})
    batches.clear()
    attempted = []
    with session(tmp_path, race_batch=2) as engine:
        result = engine.prepare((_race_request(attempted),))
        assert result.selections["race"].source == "tuned"
        assert result.selections["race"].config.width == 2
        assert result.restored_candidates == 3
        assert result.benchmarked_candidates == 1
        records = engine._race_progress_cache().ledger_records()
    # Only width 8, whose rebuilt object differs, races the restored champion.
    assert batches == [(6, 24)]
    assert attempted == [6, 24]
    restored = {c["index"]: c["restored"] for c in records[-1]["record"]["candidates"]}
    assert restored == {0: True, 1: True, 2: True, 3: False}


def test_collective_race_restores_rekeyed_programs_once_published(
    tmp_path, monkeypatch
):
    batches, versions = [], {}
    _deterministic_timer(monkeypatch, batches=batches)
    _fake_programs(monkeypatch, versions, dialect="cute")
    _publish_on_compile(monkeypatch, changed={"w8-v2"})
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
                collective=CollectiveRequirement("group/publish", (0, 1)),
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
    versions.update({1: 2, 2: 2, 4: 2, 8: 2})
    batches.clear()
    attempted = []
    with session(tmp_path) as engine:
        result = engine.prepare(requests(attempted), coordinator=coordinate)
        assert result.selections["race"].config.width == 2
        assert result.restored_candidates == 3
        assert result.benchmarked_candidates == 1
    assert batches == [(6, 24)]
    assert attempted == [6, 24]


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


@pytest.mark.parametrize(
    "version_field",
    ("query_schema_version", "config_schema_version", "semantic_version"),
)
def test_race_does_not_restore_across_contract_version_bumps(
    tmp_path, monkeypatch, version_field
):
    versions = {}
    _deterministic_timer(monkeypatch)
    _fake_programs(monkeypatch, versions)
    base_tuning = contract(values=(1, 2, 4, 8))
    with session(tmp_path, race_batch=2) as engine:
        first = engine.prepare((_race_request([], tuning=base_tuning),))
        assert first.benchmarked_candidates == 4
        assert first.restored_candidates == 0
    bumped_tuning = replace(base_tuning, **{version_field: 2})
    with session(tmp_path, race_batch=2) as engine:
        second = engine.prepare((_race_request([], tuning=bumped_tuning),))
        assert second.restored_candidates == 0
        assert second.benchmarked_candidates == 4


def test_partial_restore_normalizes_latencies_under_clock_drift(tmp_path, monkeypatch):
    from b12x.preparation import _measurement

    # Map output = width * 3 for widths (1, 2, 4) -> base latencies A=10, B=12, C=15 us.
    table = {3: 10.0, 6: 12.0, 12: 15.0}
    versions = {}
    _fake_programs(monkeypatch, versions)

    def fake_measure(self, trials, *, champion=False, sample_observer=None, **kwargs):
        latencies = tuple(float(table[trial.call.invoke()]) for trial in trials)
        if sample_observer is not None:
            for pos, latency in enumerate(latencies):
                sample_observer(pos, 0, 1, (latency,))
        return _measurement.RaceMeasurements(
            latencies_us=latencies,
            scoring_start_round=0,
            overlapped_samples=0,
        )
        yield

    monkeypatch.setattr(PreparationJob, "_measure", fake_measure)
    base_tuning = contract(values=(1, 2, 4))
    with session(tmp_path, race_batch=4) as engine:
        first = engine.prepare((_race_request([], tuning=base_tuning),))
        assert first.selections["race"].config.width == 1

    # Run 2 is 1.5x slower with only C (width=4) changed: raw A=15.0 beats C=21.0.
    versions[4] = 2
    table.update({3: 15.0, 12: 21.0})
    with session(tmp_path, race_batch=4) as engine:
        second = engine.prepare((_race_request([], tuning=base_tuning),))
        assert second.selections["race"].config.width == 1
        assert second.restored_candidates == 2
        assert second.benchmarked_candidates == 1
        record = engine._race_progress_cache().ledger_records()[-1]["record"]
    assert record["batches"][0]["latencies_us"] == [15.0, 21.0]
    by_width = {c["config"]["width"]: c for c in record["candidates"]}
    assert by_width[1]["latency_us"] == pytest.approx(10.0)
    assert by_width[2]["latency_us"] == pytest.approx(12.0)
    assert by_width[4]["latency_us"] == pytest.approx(14.0)
    assert by_width[1]["rounds"][0]["mean_us"] == pytest.approx(15.0)
    assert by_width[4]["rounds"][0]["mean_us"] == pytest.approx(21.0)

    # Run 3 performs a full restore and keeps A (10.0) ahead of B (12.0) and C (14.0).
    rekeyed = replace(base_tuning, candidate_contract_version=2)
    with session(tmp_path, race_batch=4) as engine:
        third = engine.prepare((_race_request([], tuning=rekeyed),))
        assert third.benchmarked_candidates == 0
        assert third.restored_candidates == 3
        assert third.selections["race"].config.width == 1

    # Guard non-positive champion latency without division by zero.
    t0, t1 = SimpleNamespace(index=0), SimpleNamespace(index=1)
    assert _restore.normalize_batch_latencies([t0, t1], (0.0, 5.0), {0: 10.0}, t0) == [
        0.0,
        5.0,
    ]


def test_post_publish_restore_normalizes_latencies_under_clock_drift(
    tmp_path, monkeypatch
):
    """Post-publish artifact-digest restore with checkpoint=None must still rescale drift."""
    from b12x.preparation import _measurement

    table = {3: 10.0, 6: 12.0, 12: 15.0}
    versions = {}
    _fake_programs(monkeypatch, versions, dialect="cute")
    _publish_on_compile(monkeypatch, changed={"w4-v2"})

    def fake_measure(self, trials, *, champion=False, sample_observer=None, **kwargs):
        latencies = tuple(float(table[trial.call.invoke()]) for trial in trials)
        if sample_observer is not None:
            for pos, latency in enumerate(latencies):
                sample_observer(pos, 0, 1, (latency,))
        return _measurement.RaceMeasurements(
            latencies_us=latencies,
            scoring_start_round=0,
            overlapped_samples=0,
        )
        yield

    monkeypatch.setattr(PreparationJob, "_measure", fake_measure)
    base_tuning = contract(values=(1, 2, 4))
    with session(tmp_path, race_batch=4) as engine:
        first = engine.prepare((_race_request([], tuning=base_tuning),))
        assert first.selections["race"].config.width == 1

    # Every candidate's CuTe program key changes (checkpoint is None); widths 1 & 2
    # restore via _restore_after_publish(), while width 4 changes digest and is timed
    # under 1.5x slowdown drift (raw A=15.0 vs C=21.0 -> normalized C=14.0, A=10.0).
    versions.update({1: 2, 2: 2, 4: 2})
    table.update({3: 15.0, 12: 21.0})
    with session(tmp_path, race_batch=4) as engine:
        second = engine.prepare((_race_request([], tuning=base_tuning),))
        assert second.selections["race"].config.width == 1
        assert second.restored_candidates == 2
        assert second.benchmarked_candidates == 1
        record = engine._race_progress_cache().ledger_records()[-1]["record"]
    by_width = {c["config"]["width"]: c for c in record["candidates"]}
    assert by_width[1]["latency_us"] == pytest.approx(10.0)
    assert by_width[2]["latency_us"] == pytest.approx(12.0)
    assert by_width[4]["latency_us"] == pytest.approx(14.0)

    # A subsequent full restore must keep A (10.0) ahead of B (12.0) and C (14.0).
    rekeyed = replace(base_tuning, candidate_contract_version=2)
    with session(tmp_path, race_batch=4) as engine:
        third = engine.prepare((_race_request([], tuning=rekeyed),))
        assert third.benchmarked_candidates == 0
        assert third.restored_candidates == 3
        assert third.selections["race"].config.width == 1


def test_race_cache_donors_accept_relative_cache_dir(tmp_path, monkeypatch):
    """Relative cache_dir must not fail with ValueError when opening read-only donor DBs."""
    from b12x.preparation._race_cache import RaceCache

    monkeypatch.chdir(tmp_path)
    rel_dir = Path("rel_cache")
    rel_dir.mkdir()
    donor_db = rel_dir / "donor.progress.sqlite3"
    primary_db = rel_dir / "primary.progress.sqlite3"
    donor = RaceCache(donor_db)
    try:
        donor.connection.execute(
            "INSERT INTO restore_v1 (identity, config, programs, latency_us, ledger_id) "
            "VALUES (?, ?, ?, ?, ?)",
            ("ctx-1", "cfg-a", "cute:abc", 7.5, 1),
        )
    finally:
        donor.close()
    primary = RaceCache(primary_db, donor_paths=(donor_db,))
    try:
        restored = primary.restore_candidates("ctx-1")
    finally:
        primary.close()
    assert restored == {"cfg-a": [("cute:abc", 7.5, -1)]}


def test_artifact_digest_and_post_publish_restore_real_cute_object_sm120(
    tmp_path, monkeypatch
):
    """Verify artifact_digest() and _restore_after_publish() on real dump_to_object .o files."""
    import cutlass.cute as cute
    from cutlass import Int32
    from cutlass.cute.runtime import from_dlpack
    import torch

    from b12x.preparation import _measurement
    from tests.experimental.b12x.conftest import require_b12x

    device = require_b12x()

    class _AddConstKernel:
        def __init__(self, delta: int):
            self.delta = delta

        @cute.jit
        def __call__(self, out_t):
            self.kernel(out_t).launch(grid=(1, 1, 1), block=(32, 1, 1))

        @cute.kernel
        def kernel(self, out_t):
            tid = Int32(cute.arch.thread_idx()[0])
            out_t[tid] = tid + Int32(self.delta)

    buf = torch.empty((32,), dtype=torch.int32, device=device)
    buf_dl = from_dlpack(buf, assumed_align=16)
    c1 = cute.compile(_AddConstKernel(1), buf_dl)
    c2 = cute.compile(_AddConstKernel(2), buf_dl)
    assert hasattr(c1, "dump_to_object")

    key_a1 = "1" * 64
    key_a2 = "2" * 64
    key_b1 = "3" * 64
    key_b2 = "4" * 64
    key_c1 = "5" * 64
    key_c2 = "6" * 64

    obj_a1 = c1.dump_to_object(f"b12x_cute_{key_a1}")
    obj_a2 = c1.dump_to_object(f"b12x_cute_{key_a2}")
    obj_b1 = c2.dump_to_object(f"b12x_cute_{key_b1}")
    obj_b2 = c2.dump_to_object(f"b12x_cute_{key_b2}")
    # Width 4 changes kernel implementation (c1 -> c2) in Run 2.
    obj_c1 = c1.dump_to_object(f"b12x_cute_{key_c1}")
    obj_c2 = c2.dump_to_object(f"b12x_cute_{key_c2}")

    da1 = _artifact.artifact_digest(obj_a1, key_a1)
    da2 = _artifact.artifact_digest(obj_a2, key_a2)
    db1 = _artifact.artifact_digest(obj_b1, key_b1)
    assert da1 is not None and db1 is not None
    assert da1 == da2
    assert da1 != db1

    obj_root = tmp_path / "cute_objs"
    obj_root.mkdir()
    monkeypatch.setattr(
        session_module,
        "_cache_object_path",
        lambda key: _artifact.object_path(obj_root, key),
    )
    key_def = "7" * 64
    obj_def = c1.dump_to_object(f"b12x_cute_{key_def}")
    blobs = {
        key_a1: obj_a1,
        key_a2: obj_a2,
        key_b1: obj_b1,
        key_b2: obj_b2,
        key_c1: obj_c1,
        key_c2: obj_c2,
        key_def: obj_def,
    }
    key_map = {1: key_a1, 2: key_b1, 4: key_c1, 7: key_def}
    published = set()

    def describe(job, obligation, config):
        payload = job._payload(obligation, config)
        programs = frozenset({ProgramKey("cute", key_map[config.width])})
        obligation.programs[payload] = programs
        return programs
        yield

    compile_ = PreparationJob._compile

    def compile_and_write(job, obligation, config, *, required):
        programs = yield from compile_(job, obligation, config, required=required)
        for program in programs:
            path = _artifact.object_path(obj_root, program.key)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blobs[program.key])
            published.add(program.key)
        return programs

    monkeypatch.setattr(PreparationJob, "_describe_programs", describe)
    monkeypatch.setattr(PreparationJob, "_compile", compile_and_write)
    monkeypatch.setattr(
        PreparationJob,
        "_programs_available",
        lambda job, programs: {p.key for p in programs} <= published,
    )

    table = {3: 10.0, 6: 12.0, 12: 15.0}

    def fake_measure(self, trials, *, champion=False, sample_observer=None, **kwargs):
        latencies = tuple(float(table[trial.call.invoke()]) for trial in trials)
        return _measurement.RaceMeasurements(
            latencies_us=latencies, scoring_start_round=0, overlapped_samples=0
        )
        yield

    monkeypatch.setattr(PreparationJob, "_measure", fake_measure)
    base_tuning = contract(values=(1, 2, 4))
    with session(tmp_path / "sess", race_batch=4) as engine:
        first = engine.prepare((_race_request([], tuning=base_tuning),))
        assert first.benchmarked_candidates == 3

    # Rekey all three widths: widths 1 & 2 keep identical real .o cubins, width 4 changes cubin.
    key_map.update({1: key_a2, 2: key_b2, 4: key_c2})
    attempted = []
    with session(tmp_path / "sess", race_batch=4) as engine:
        second = engine.prepare((_race_request(attempted, tuning=base_tuning),))
        assert second.restored_candidates == 2
        assert second.benchmarked_candidates == 1
        assert second.selections["race"].config.width == 1
    assert attempted == [3, 12]
