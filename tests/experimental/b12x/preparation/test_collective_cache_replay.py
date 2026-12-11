"""Conditional CPU replay of completed TP4 collective cache lookups. No CUDA launches or timing estimates.

The P5 receipts record rank-zero configs/coverage, not KC files, rank-local
queries/programs, whole catalogs, allocations or calibration parents. We seed
real completed records at keys produced by select() for *constructed* matching
TP4 inputs. A hit proves the lookup rule, not which historical misses it fixes.
Set B12X_P5_RECEIPTS to the directory containing both compressed attachments to
exercise every distinct visible pair, rather than the embedded representative.
"""

from contextlib import ExitStack
from dataclasses import replace
import gzip
import hashlib
import json
import os
from pathlib import Path

import pytest

from b12x._lib.compile_plan import ProgramKey
from b12x.preparation import (
    CollectiveBucket,
    CollectiveGrid,
    CollectiveRequirement,
    DeviceIdentity,
    FrozenMapping,
    Knob,
)
from b12x.preparation import _collective
from b12x.preparation.session import _Obligation
from .test_defaults import Query, contract
from .test_session import declaration, session


_RANKS = (0, 1, 2, 3)


def _cases():
    root = os.environ.get("B12X_P5_RECEIPTS")
    if root is None:
        config = dict(
            implementation="remote_push_full",
            threads=64,
            blocks=32,
            submode="",
            active_blocks=0,
        )
        coverage = dict(
            bucket_choices=[config],
            bucket_pruned_count=190,
            cartesian_count=280,
            effective_count=191,
            legal_count=221,
            measured_count=0,
            scratch_ineligible_count=0,
        )
        return [
            (
                "prefill16384.generation.validation",
                config,
                coverage,
                dict(config, blocks=36),
            )
        ]

    def read(name, sha):
        with gzip.open(Path(root) / (name + ".json.gz"), "rb") as stream:
            data = stream.read()
        assert hashlib.sha256(data).hexdigest() == sha
        receipt = json.loads(data)
        assert receipt["rank"] == 0
        return {
            s["name"]: s
            for s in receipt["report"]["selections"]
            if s["component"] == "comm.pcie"
        }

    old = read(
        "export7t",
        "42cfb2fc6f7ac8a9d65fa872c0aa223cba961bb768c4aab9787570751249e1da",
    )
    new = read(
        "c128b",
        "56a2085e6512be687dd505e4981282d7edf3d4575ca569256944e71e959b94eb",
    )
    pairs = [
        (name, row, new[name])
        for name, row in old.items()
        if row["source"] == "cached" and new[name]["source"] == "tuned"
    ]
    assert len(pairs) == 1097
    assert sum(a["config"] != b["config"] for _, a, b in pairs) == 435
    cases = {}
    for name, a, b in pairs:
        fields = a["config"], a["coverage"], b["config"]
        cases.setdefault(json.dumps(fields, sort_keys=True), (name, *fields))
    return cases.values()


def _bucket(query):
    return CollectiveBucket(
        identity={"surface": "replay"},
        size_bytes=16,
        limit=8,
        grid=CollectiveGrid(upper_bytes=16, band=0),
    )


def _query_catalog(item, stage, rank, configs, job, tuning):
    board = rank if stage == "seed" else (0, 2, 1, 3)[rank]
    sm_count = 120 if stage == "hardware" and rank == 3 else 188
    engine = job.session
    engine.device = replace(
        engine.device,
        uuid=f"board-{board}",
        identity=DeviceIdentity("nvidia", (12, 0), sm_count, "test"),
    )
    plan = replace(
        declaration(tuning=tuning),
        query=Query(rank + 1),
        invocation=FrozenMapping({"case": item}),
    )
    req = plan.request(
        name=item,
        collective=CollectiveRequirement(item, _RANKS),
        prepare_call=lambda state: None,
    )
    configuration = tuning.configure(plan.query, device=engine.device.identity)
    catalog = tuple((c, c) for c in configs)
    ob = _Obligation(
        req,
        configuration,
        catalog=catalog,
        candidates=list(catalog),
        admitted=tuple(range(len(catalog))),
    )
    ob.programs = {
        c: (ProgramKey("cute", f"fixture-{rank}-{i}"),) for i, c in enumerate(configs)
    }
    if stage == "program" and rank == 2:
        ob.programs[configs[-1]] = (ProgramKey("cute", "changed-kernel"),)
    ob.candidate_program_identity = job._program_identity(ob, ob.admitted)
    return ob, _collective.select(job, ob, {})


def test_export7t_c128b_completed_collective_lookup(tmp_path):
    with ExitStack() as stack:
        engines = [
            stack.enter_context(
                session(tmp_path / str(i), cache_only=True, compile_workers=0)
            )
            for i in _RANKS
        ]
        jobs = [engine.begin(()) for engine in engines]
        for case, (name, old, coverage, new) in enumerate(_cases()):
            configs = tuple(
                dict.fromkeys(
                    FrozenMapping(c)
                    for c in (old, new, *coverage.get("bucket_choices", ()))
                )
            )
            knobs = tuple(
                Knob(name=k, values=tuple(dict.fromkeys(c[k] for c in configs)))
                for k in old
            )
            tuning = replace(
                contract(),
                component_id="comm.pcie",
                knobs=knobs,
                config_fields=frozenset(old),
                encode_config=dict,
                decode_config=FrozenMapping,
                validate_config=lambda q, c, d: None,
                default_config=lambda q, d: configs[0],
                collective_signature=lambda q: {"world_size": 4},
                collective_bucket=_bucket if "bucket_choices" in coverage else None,
            )
            stages = ("seed", "moved")
            if case == 0:
                stages += ("order", "hardware", "program")
            for stage in stages:
                ranks = [
                    _query_catalog(name, stage, r, configs, jobs[r], tuning)
                    for r in _RANKS
                ]
                catalogs = tuple(next(steps) for _, steps in ranks)
                if stage == "order":
                    catalogs = catalogs[::-1]
                offers = tuple(steps.send(catalogs) for _, steps in ranks)
                assert all(offer.step == "cache" for offer in offers)
                if stage == "seed":
                    assert all(p.payload["record"] is None for p in offers)
                    (key,) = {ob.key for ob, _ in ranks}
                    engines[0]._cache.save(
                        key, assignment=old, config=old, coverage=coverage, programs=()
                    )
                    for _, steps in ranks:
                        steps.close()
                elif stage == "moved":
                    for _, steps in ranks:
                        with pytest.raises(StopIteration) as end:
                            steps.send(offers)
                        assert end.value.value.source == "cached"
                        assert end.value.value.config.to_dict() == old
                else:
                    for _, steps in ranks:
                        with pytest.raises(
                            LookupError, match="no completed collective selection"
                        ):
                            steps.send(offers)
