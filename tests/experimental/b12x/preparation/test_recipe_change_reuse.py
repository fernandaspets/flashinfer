"""Tuning selections and progress survive recipe flag and subset changes."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace

import pytest

from b12x.comm.pcie._collective_tuning import (
    CollectiveConfig,
    CollectiveQuery,
    TUNING as COLLECTIVE_PCIE_TUNING,
    _bucket as pcie_bucket,
)
from b12x.comm.pcie._tuning import (
    PcieQuery,
    TUNING as NATIVE_PCIE_TUNING,
)
from b12x.preparation import (
    CollectiveRequirement,
    DetectedDevice,
    DeviceIdentity,
    FrozenMapping,
    MemoryRequirements,
    Plan,
    PreparedCall,
    PreparationSession,
    TuningCacheRequirement,
    _collective,
)
from b12x.preparation._cache import SelectionCache, cache_identity, digest
from b12x.preparation._race_cache import RaceCache
from .test_collective_buckets import coordinate, grid_declarations
from .test_defaults import Config, contract
from .test_selection_cache import _save_choice, cache_device  # noqa: F401
from .test_session import _deterministic_timer, request, session


def _workload_session(
    tmp_path,
    checkpoint,
    *,
    workload_schema="dsv41_v2",
    numerical_policy="fp4_v1",
    **extra,
):
    ns = {
        "checkpoint": checkpoint,
        "workload_schema": workload_schema,
        "numerical_policy": numerical_policy,
        **extra,
    }
    engine = PreparationSession(
        device=DetectedDevice(None, None),
        cache_dir=tmp_path,
        compile_workers=0,
        namespace=ns,
    )
    engine._cache = SelectionCache(
        tmp_path,
        cache_identity(engine.namespace.to_dict(), 0, cache_policy=engine.cache_policy),
        selection_checkpoint=engine._selection_checkpoint,
    )
    return engine


def _bench_request(name="gemm", *, tuning=None):
    return request(
        name=name,
        tuning=tuning or contract(),
        benchmark=lambda state: PreparedCall(
            run=lambda: state.value, produce=lambda: None
        ),
    )


def test_checkpoint_change_shares_selection_and_progress_but_keeps_strict_agreement(
    cache_device,
    tmp_path,
    monkeypatch,  # noqa: F811
):
    _deterministic_timer(monkeypatch)
    with _workload_session(tmp_path, "u245-narrow24") as u245:
        assert u245.namespace["checkpoint"] == "u245-narrow24"
        r1 = u245.prepare((_bench_request("gemm"),))
        assert r1.benchmarked_candidates == 3
        assert r1.selections["gemm"].source == "tuned"
        u245_cache = u245.selection_cache()
        u245_progress = u245._race_progress_cache().path

    with _workload_session(tmp_path, "n32p256-narrow32") as n32:
        assert n32.namespace["checkpoint"] == "n32p256-narrow32"
        r2 = n32.prepare((_bench_request("gemm"),))
        assert r2.benchmarked_candidates == 0
        assert r2.cache_hits == 1
        assert r2.selections["gemm"].source == "cached"
        assert r2.selections["gemm"].config == r1.selections["gemm"].config
        n32_cache = n32.selection_cache()
        assert n32_cache.path == u245_cache.path
        assert n32._race_progress_cache().path == u245_progress
        # Cross-rank reconciliation still fails closed on mismatched checkpoint.
        with pytest.raises(ValueError, match="identities differ"):
            n32_cache.reconcile(
                (TuningCacheRequirement((0, 1), u245_cache.agreement_identity, {}),)
            )

    # Different workload_schema or numerical_policy still isolates completely.
    with _workload_session(
        tmp_path, "n32p256-narrow32", workload_schema="dsv41_v3"
    ) as other_schema:
        assert other_schema.selection_cache().path != u245_cache.path
        assert other_schema.prepare((_bench_request("gemm"),)).cache_hits == 0

    with _workload_session(
        tmp_path, "n32p256-narrow32", numerical_policy="fp4_v2"
    ) as other_policy:
        assert other_policy.selection_cache().path != u245_cache.path
        assert other_policy.prepare((_bench_request("gemm"),)).cache_hits == 0


def test_explicit_selection_checkpoint_scopes_strictly_and_isolates_progress(
    cache_device,
    tmp_path,  # noqa: F811
):
    seed = _workload_session(tmp_path, "model-a", b12x_selection_checkpoint="shared-a")
    _save_choice(seed.selection_cache())
    assert "b12x_selection_checkpoint" not in seed.namespace
    assert seed.namespace["checkpoint"] == "model-a"

    same = _workload_session(
        tmp_path, "model-a+flag", b12x_selection_checkpoint="shared-a"
    )
    other = _workload_session(
        tmp_path, "model-b+flag", b12x_selection_checkpoint="shared-b"
    )
    assert same.selection_cache().get("shape") == seed.selection_cache().get("shape")
    assert other.selection_cache().get("shape") is None
    assert same.selection_cache().progress_path != seed.selection_cache().progress_path
    with pytest.raises(ValueError, match="identities differ"):
        same.selection_cache().reconcile(
            (
                TuningCacheRequirement(
                    (0, 1), seed.selection_cache().agreement_identity, {}
                ),
            )
        )

    # Reloading via SelectionCache(root, cache.identity) must stay idempotent
    # even when both checkpoint and workload_schema are present.
    reloaded = SelectionCache(tmp_path, seed.selection_cache().identity)
    assert reloaded.identity == seed.selection_cache().identity
    assert reloaded.path == seed.selection_cache().path
    assert reloaded._shared_checkpoint is False
    assert reloaded.get("shape") == seed.selection_cache().get("shape")


def test_legacy_checkpoint_sibling_hydrates_readonly_and_promotes(
    cache_device,
    tmp_path,
    monkeypatch,  # noqa: F811
):
    _deterministic_timer(monkeypatch)
    # Seed a legacy checkpoint-partitioned cache file on disk (as produced
    # before checkpoint-agnostic partitioning).
    with _workload_session(tmp_path, "u245-legacy") as u245:
        r1 = u245.prepare((_bench_request("op"),))
        assert r1.benchmarked_candidates == 3
        canonical_path = u245.selection_cache().path
        canonical_progress = u245.selection_cache().progress_path
        canonical_payload = json.loads(canonical_path.read_text())

    legacy_identity = cache_identity(
        {
            "checkpoint": "u245-legacy",
            "workload_schema": "dsv41_v2",
            "numerical_policy": "fp4_v1",
        },
        0,
    )
    legacy_path = tmp_path / f"{digest(legacy_identity)}.json"
    legacy_progress = legacy_path.with_suffix(".progress.sqlite3")
    legacy_bytes = json.dumps(
        {"identity": legacy_identity, "records": canonical_payload["records"]},
        sort_keys=True,
        separators=(",", ":"),
    )
    legacy_path.write_text(legacy_bytes)
    legacy_progress.write_bytes(canonical_progress.read_bytes())
    # Remove canonical files so only the legacy sibling exists on disk.
    canonical_path.unlink()
    canonical_progress.unlink()

    # Also drop an incompatible legacy sibling (different numerical_policy)
    # to confirm it is never hydrated.
    bad_identity = cache_identity(
        {
            "checkpoint": "bad-policy",
            "workload_schema": "dsv41_v2",
            "numerical_policy": "other_policy",
        },
        0,
    )
    bad_path = tmp_path / f"{digest(bad_identity)}.json"
    bad_path.write_text(
        json.dumps(
            {
                "identity": bad_identity,
                "records": {"should_not_appear": {"assignment": {"width": 9}}},
            }
        )
    )

    with _workload_session(tmp_path, "n32p256-new") as n32:
        cache = n32.selection_cache()
        assert cache.get("should_not_appear") is None
        assert legacy_progress in cache.donor_progress_paths
        r2 = n32.prepare((_bench_request("op"),))
        assert r2.benchmarked_candidates == 0
        assert r2.cache_hits == 1
        assert r2.selections["op"].source == "cached"
        assert r2.selections["op"].config == r1.selections["op"].config

    # Legacy file was never mutated, and the reused record was promoted into
    # the canonical file so removing the legacy file still hits 100%.
    assert legacy_path.read_text() == legacy_bytes
    assert canonical_path.is_file()
    legacy_path.unlink()
    legacy_progress.unlink()

    with _workload_session(tmp_path, "n32p256-after-prune") as after:
        r3 = after.prepare((_bench_request("op"),))
        assert r3.benchmarked_candidates == 0
        assert r3.cache_hits == 1
        assert r3.selections["op"].config == r1.selections["op"].config


def test_race_cache_reads_donor_progress_without_mutating_it(tmp_path):
    from b12x.preparation._restore import (
        LEDGER_VERSION,
        config_identity,
        record_identity,
    )

    donor_path = tmp_path / "donor.progress.sqlite3"
    primary_path = tmp_path / "primary.progress.sqlite3"

    def make_record(latency_us):
        return {
            "ledger_version": LEDGER_VERSION,
            "kind": "local",
            "component_id": "test.op",
            "query_schema_version": 1,
            "config_schema_version": 1,
            "semantic_version": 1,
            "query": {"rows": 8},
            "invocation": {},
            "pin": None,
            "dependencies": [],
            "dependency_selections": [],
            "protocol": {"rounds": 1, "samples": 1},
            "candidates": [
                {
                    "index": 0,
                    "local": True,
                    "config": {"width": 2},
                    "programs": [["cute", "prog-1"]],
                    "latency_us": latency_us,
                }
            ],
        }

    donor_record = make_record(12.5)
    rid = record_identity(donor_record)
    cid = config_identity({"width": 2})

    donor = RaceCache(donor_path)
    donor.append_ledger(
        "key-1",
        shard_index=0,
        shard_count=1,
        session="sess-donor",
        record=donor_record,
    )
    donor.save_artifact_digests({"prog-1": "dig-1"})
    donor.save_discovery("disc-1", {"programs": ["prog-1"]})
    donor.close()
    before_bytes = donor_path.read_bytes()

    primary = RaceCache(primary_path, donor_paths=(donor_path,))
    try:
        rows = primary.restore_candidates(rid)
        assert cid in rows
        assert rows[cid][0][1] == pytest.approx(12.5)
        assert rows[cid][0][2] < 0
        assert primary.artifact_digests(("prog-1",)) == {"prog-1": "dig-1"}
        assert primary.load_discovery("disc-1") == {"programs": ["prog-1"]}
        # Primary ledger rows strictly outrank donor rows for the same config.
        primary.append_ledger(
            "key-2",
            shard_index=0,
            shard_count=1,
            session="sess-primary",
            record=make_record(9.0),
        )
        merged = primary.restore_candidates(rid)[cid]
        assert max(merged, key=lambda item: item[2])[1] == pytest.approx(9.0)
    finally:
        primary.close()
    assert donor_path.read_bytes() == before_bytes


def test_pcie_encoded_queries_and_buckets_ignore_channel_capacity():
    # 1. OneshotAllReduce + PCIeTwoShot (e.g. narrow_pcie_all_reduce_tokens 640 -> 960)
    def make_allreduce_query(cap_tokens, *, has_addend=False):
        packs = (cap_tokens * 5120) // 8
        oneshot = dict(
            surface="OneshotAllReduce.all_reduce",
            world_size=4,
            rank=0,
            topology="pcie_ipc",
            call=dict(
                transport="remote_push_rsag",
                dtype="bfloat16",
                stage_input=True,
                size_packs=(32 * 5120) // 8,
                threads=256,
                blocks=16,
                remote_push_region_packs=packs,
                payload_ready_region_packs=packs * 2,
                has_addend=has_addend,
            ),
            setup=dict(
                shape=(32, 5120),
                payload_ready_max_blocks=64,
                rank_data_bytes=cap_tokens * 5120 * 2,
                rank_data_nbytes=cap_tokens * 5120 * 2,
                owned_slab_nbytes=cap_tokens * 5120 * 8,
                owned_slab_count=4,
                eager_buffer_bytes=cap_tokens * 1024,
                eager_storage_shards=1,
                registered=True,
            ),
        )
        twoshot = dict(
            surface="PCIeTwoShotBF16.all_reduce",
            world_size=4,
            rank=0,
            topology="pcie_ipc",
            call=dict(
                dtype="bfloat16",
                shape=(32, 5120),
                threads=128,
                block_limit=64,
                row_elems=5120,
                transport="push",
                has_addend=has_addend,
            ),
            setup=dict(
                max_rows=cap_tokens,
                pack_stride=packs,
                slot_bytes=cap_tokens * 5120 * 2,
                push_shard_nbytes=cap_tokens * 5120 * 2,
                slab_nbytes=cap_tokens * 5120 * 8,
                slots=2,
            ),
        )
        return CollectiveQuery(
            operation="all_reduce",
            world_size=4,
            rank=0,
            alternatives=FrozenMapping(
                {"remote_push_rsag": oneshot, "twoshot": twoshot}
            ),
            default=CollectiveConfig(
                implementation="remote_push_rsag", threads=256, blocks=16
            ),
        )

    q640 = make_allreduce_query(640)
    q960 = make_allreduce_query(960)
    q960_add = make_allreduce_query(960, has_addend=True)
    # Raw query retains capacity metadata; encoded query & bucket strip it.
    assert (
        q640.alternatives["remote_push_rsag"]["setup"]["rank_data_bytes"]
        != q960.alternatives["remote_push_rsag"]["setup"]["rank_data_bytes"]
    )
    assert COLLECTIVE_PCIE_TUNING.encode_query(
        q640
    ) == COLLECTIVE_PCIE_TUNING.encode_query(q960)
    assert pcie_bucket(q640).identity == pcie_bucket(q960).identity
    assert COLLECTIVE_PCIE_TUNING.encode_query(
        q640
    ) != COLLECTIVE_PCIE_TUNING.encode_query(q960_add)
    assert pcie_bucket(q640).identity != pcie_bucket(q960_add).identity

    # 2. DcpAllToAll.all_gather_heads (e.g. vocab_rows 128 -> 256)
    def make_dcp_query(max_batch, offset):
        return PcieQuery(
            surface="DcpAllToAll.all_gather_heads",
            world_size=4,
            rank=0,
            topology="pcie_ipc",
            call=FrozenMapping({"batch_size": 16, "dtype": "bfloat16"}),
            setup=FrozenMapping(
                {
                    "max_batch_size": max_batch,
                    "slot_bytes": max_batch * 4096,
                    "exchange_offset": offset,
                    "exchange_counter_offset": offset + 4096,
                    "num_heads": 32,
                }
            ),
        )

    dcp128 = make_dcp_query(128, 1024)
    dcp256 = make_dcp_query(256, 8192)
    assert dcp128.setup["max_batch_size"] == 128
    assert dcp256.setup["max_batch_size"] == 256
    assert NATIVE_PCIE_TUNING.encode_query(dcp128) == NATIVE_PCIE_TUNING.encode_query(
        dcp256
    )

    # 3. DmaAllReduce (e.g. max_tokens 2048 -> 4096)
    def make_dma_query(max_tokens):
        return PcieQuery(
            surface="DmaAllReduce.all_reduce",
            world_size=4,
            rank=0,
            topology="pcie_ipc",
            call=FrozenMapping(
                {
                    "nbytes": 16 * 5120 * 2,
                    "dtype": "bfloat16",
                    "max_bytes": max_tokens * 5120 * 2,
                }
            ),
            setup=FrozenMapping(
                {
                    "shard_capacity": max_tokens * 2560,
                    "slab_nbytes": max_tokens * 10240,
                    "local_accum_nbytes": max_tokens * 5120,
                    "stage_nbytes": max_tokens * 2048,
                    "stage_stride": max_tokens * 512,
                    "num_stages": 2,
                }
            ),
        )

    dma2048 = make_dma_query(2048)
    dma4096 = make_dma_query(4096)
    assert NATIVE_PCIE_TUNING.encode_query(dma2048) == NATIVE_PCIE_TUNING.encode_query(
        dma4096
    )


def test_collective_grid_full_dominates_refined_and_shape_alias_serves_subsets(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    monkeypatch.setattr(_collective, "capture_benchmark_call", lambda call, **kw: call)

    # 1. Full export calibrates (16, 17, 19, 21, 22, 24):
    #    16 & 24 are full anchors, 19 is refined, 17/21/22 are reused.
    with session(tmp_path, prime=False) as engine:
        full_res = engine.prepare(
            grid_declarations((16, 17, 19, 21, 22, 24), []), coordinator=coordinate
        )
        assert full_res.benchmarked_candidates == 16

    # 2. Subset debug-serve with a single previously-refined (19) or
    #    previously-reused (17) shape promoted to "full" hits via shape_key
    #    with 0 measurements in both normal and cache_only modes.
    for subset in ((19,), (17,), (17, 21)):
        for cache_only in (False, True):
            validated = []
            with session(tmp_path, prime=False, cache_only=cache_only) as engine:
                sub_res = engine.prepare(
                    grid_declarations(subset, validated), coordinator=coordinate
                )
            assert sub_res.benchmarked_candidates == 0
            assert sub_res.cache_hits == len(subset)
            assert validated == []
            for row in subset:
                assert (
                    sub_res.selections[f"rows-{row}"].config
                    == full_res.selections[f"rows-{row}"].config
                )

    # 3. Subset that drops upper anchor 24 so 19 has shifted parents (16, 22)
    #    succeeds with 100% cache hits under cache_only=True.
    with session(tmp_path, prime=False, cache_only=True) as engine:
        sub_shifted = engine.prepare(
            grid_declarations((16, 17, 19, 22), []), coordinator=coordinate
        )
    assert sub_shifted.benchmarked_candidates == 0
    assert sub_shifted.cache_hits == 4

    # 4. Adding a larger band anchor (40) demotes previous full anchor (24)
    #    from "full" to "refined"; 24 still hits its full_key with 0 measurements!
    validated = []
    with session(tmp_path, prime=False) as engine:
        expanded = engine.prepare(
            grid_declarations((16, 24, 40), validated), coordinator=coordinate
        )
    assert expanded.selections["rows-16"].source == "cached"
    assert expanded.selections["rows-24"].source == "cached"
    assert (
        expanded.selections["rows-24"].config == full_res.selections["rows-24"].config
    )
    assert expanded.selections["rows-40"].source == "tuned"
    # Only the genuinely new anchor 40 (6 candidates) was benchmarked.
    assert expanded.benchmarked_candidates == 6


def test_preparation_package_import_keeps_orchestration_modules_lazy():
    code = (
        "import sys, b12x.preparation as p\n"
        "loaded = [m for m in ("
        "'b12x.preparation.session',"
        "'b12x.preparation._cache',"
        "'b12x.preparation._collective',"
        "'b12x.preparation._race_cache',"
        "'b12x.preparation._restore',"
        ") if m in sys.modules]\n"
        "assert not loaded, f'eagerly imported: {loaded}'\n"
        "assert p.PreparationSession is not None\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_require_prepared_lazily_registers_session_preparer():
    code = (
        "import sys\n"
        "from types import SimpleNamespace\n"
        "from b12x.preparation import Plan, require_prepared, types as prep_types\n"
        "assert 'b12x.preparation.session' not in sys.modules\n"
        "assert prep_types._LAZY_PREPARER is None\n"
        "plan = object.__new__(Plan)\n"
        "object.__setattr__(plan, 'contract', SimpleNamespace(component_id='test.lazy'))\n"
        "object.__setattr__(plan, '_prepared', None)\n"
        "try:\n"
        "    require_prepared(plan, 'test.lazy')\n"
        "except RuntimeError as exc:\n"
        "    assert 'plan is not prepared' not in str(exc), str(exc)\n"
        "except Exception:\n"
        "    pass\n"
        "assert 'b12x.preparation.session' in sys.modules\n"
        "assert prep_types._LAZY_PREPARER is not None\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_race_cache_donor_restore_preserves_recency_without_stride_cap(tmp_path):
    from b12x.preparation._restore import match_latency, program_digests, program_list

    donor_new = tmp_path / "donor_new.progress.sqlite3"
    donor_old = tmp_path / "donor_old.progress.sqlite3"
    primary_path = tmp_path / "primary.progress.sqlite3"
    identity = "ctx-recency"
    config = "cfg-1"
    p_old = program_list([("cute", "old")])
    p_new = program_list([("cute", "new")])
    p_older_donor = program_list([("cute", "older-donor")])
    p_primary = program_list([("cute", "primary")])
    p_query = program_list([("cute", "query")])

    def seed(path, entries):
        cache = RaceCache(path)
        try:
            with cache.connection:
                cache.connection.executemany(
                    "INSERT INTO restore_v1 "
                    "(identity, config, programs, latency_us, ledger_id) "
                    "VALUES (?, ?, ?, ?, ?)",
                    [(identity, config, prog, lat, lid) for prog, lat, lid in entries],
                )
        finally:
            cache.close()

    seed(donor_new, [(p_old, 9.0, 1), (p_new, 4.0, 2_000_000_005)])
    seed(donor_old, [(p_older_donor, 1.0, 9_000_000_000)])

    digests = {k: "same" for k in ("old", "new", "older-donor", "primary", "query")}

    def lookup(programs):
        return program_digests(programs, digests.get)

    primary = RaceCache(primary_path, donor_paths=(donor_new, donor_old))
    try:
        rows = primary.restore_candidates(identity)[config]
        by_program = {prog: lid for prog, _, lid in rows}
        assert 0 > by_program[p_new] > by_program[p_old] > by_program[p_older_donor]
        assert match_latency(rows, p_query, lookup) == pytest.approx(4.0)
        with primary.connection:
            primary.connection.execute(
                "INSERT INTO restore_v1 "
                "(identity, config, programs, latency_us, ledger_id) "
                "VALUES (?, ?, ?, ?, ?)",
                (identity, config, p_primary, 7.0, 1),
            )
        rows_with_primary = primary.restore_candidates(identity)[config]
        by_program_primary = {prog: lid for prog, _, lid in rows_with_primary}
        assert by_program_primary[p_primary] > by_program_primary[p_new]
        assert match_latency(rows_with_primary, p_query, lookup) == pytest.approx(7.0)
    finally:
        primary.close()
