"""Group-coordinated candidate races using the preparation sampler.

Completed choices depend on the ordered rank queries, hardware, program
catalogs and calibration parents. A different board UUID or scratch budget is
not itself a miss: the winner and any exported shortlist must fit every rank.
Measurement restore still requires the original placement. Older, opaque
selection keys can be promoted at their exact placement when the old catalog
digest matches the complete current catalog; there is no cross-placement
migration from those hashes alone.
"""

from __future__ import annotations

import gc
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from ._cache import digest
from ._efficiency import AutotuneEffort
from ._ledger import RaceLedger
from ._measurement import (
    capture_benchmark_call,
    effective_collective_rounds,
    no_compilation,
)
from ._restore import best_restored, normalize_batch_latencies
from .tuning import CollectiveBucket
from . import types as _types
from .types import (
    CandidateResourceIneligibleError,
    CollectiveTuningRequirement,
    FrozenMapping,
    call_scope,
)


if TYPE_CHECKING:
    from .session import _Obligation


COLLECTIVE_MEASUREMENT = (
    "collective_max_stream_gated_graph_v7_aligned_sample_token_scaled"
)


@dataclass(frozen=True)
class _CollectiveCalibration:
    role: Literal["full", "refined", "reused"]
    parents: tuple[_Obligation, ...] = ()


@dataclass(frozen=True)
class _CollectiveCalibrationRecord:
    bucket: CollectiveBucket
    ranks: tuple[int, ...]
    key: str
    coverage: FrozenMapping
    role: Literal["full", "refined", "reused"]
    parents: tuple[tuple[str, tuple[FrozenMapping, ...]], ...]
    admission: tuple
    legacy_key: str | None


def _parent_records(calibration):
    return tuple(
        (
            parent.key,
            tuple(
                FrozenMapping(choice) for choice in parent.coverage["bucket_choices"]
            ),
        )
        for parent in calibration.parents
    )


def validate_retained_calibration(obligation):
    calibration = obligation.collective_calibration
    if calibration is None:
        return
    record = obligation.collective_record
    if record.role == "full":
        return
    if any(parent.selection.source == "default" for parent in calibration.parents):
        return
    if calibration.role != record.role or record.parents != _parent_records(
        calibration
    ):
        raise ValueError(
            f"retained collective {obligation.request.name} has a {record.role} calibration "
            f"that cannot supply the declared {calibration.role} calibration"
        )


class _Cancelled(Exception):
    pass


def _bucket_eligible(obligation):
    """Return the structural legal assignments that define bucket compatibility.

    Size-varying efficiency pruning and equivalence deduplication change the
    enumerated candidate list across payload sizes without changing which
    configurations are structurally legal. Scratch is checked separately, on
    every rank, before using a cached selection or its shortlist.
    """
    space = obligation.configuration.space
    contract = obligation.request.plan.contract
    if not space.efficiency_predicates and contract.equivalence_key is None:
        return tuple(
            sorted((assignment for assignment, _ in obligation.catalog), key=digest)
        )
    query = obligation.configuration.query
    device = obligation.configuration.device
    legal = []
    for raw in space._product(0, {}):
        if not all(predicate(raw) for predicate in space.predicates):
            continue
        assignment = FrozenMapping(raw)
        try:
            contract._lower(query, device, assignment)
        except ValueError:
            continue
        legal.append(assignment)
    return tuple(sorted(legal, key=digest))


def tuning_bucket(obligation):
    request = obligation.request
    contract = request.plan.contract
    callback = contract.collective_bucket
    if request.collective is None or callback is None:
        return None
    space = obligation.configuration.space
    if (
        space is None
        or space.autotune_effort is not AutotuneEffort.DEFAULT
        or obligation.configuration.pinned is not None
        or request.dependencies
        or request.benchmark_call is not request.plan._benchmark_call
    ):
        return None
    if obligation.ready:
        record = obligation.collective_record
        return None if record is None else record.bucket
    if obligation.collective_bucket is not None:
        return obligation.collective_bucket
    bucket = callback(request.plan.query)
    if bucket is None:
        return None
    if not isinstance(bucket, CollectiveBucket):
        raise TypeError("collective_bucket must return a CollectiveBucket or None")
    eligible = _bucket_eligible(obligation)
    obligation.collective_bucket = replace(
        bucket,
        identity=FrozenMapping(
            dict(
                contract=(
                    contract.component_id,
                    contract.query_schema_version,
                    contract.config_schema_version,
                    contract.semantic_version,
                    contract.candidate_contract_version,
                    contract.source_fingerprint,
                ),
                invocation=request.plan.invocation.to_dict(),
                bucket=bucket.identity,
                parameters=tuple(knob.name for knob in contract.knobs),
                limit=bucket.limit,
                eligible=eligible,
            )
        ),
    )
    return obligation.collective_bucket


def calibration_order(obligations):
    """Order full calibrations, refined intervals, and exact-query validation."""
    grids = {}
    for index, obligation in enumerate(obligations):
        if obligation.selection is not None and not obligation.ready:
            continue
        bucket = tuning_bucket(obligation)
        if bucket is None:
            continue
        key = digest(
            FrozenMapping(
                dict(
                    ranks=obligation.request.collective.ranks,
                    identity=bucket.identity,
                )
            )
        )
        grids.setdefault(key, []).append((index, obligation, bucket))

    ordered = {"full": [], "refined": [], "reused": []}
    grid_indices = set()
    for family, members in sorted(grids.items()):
        intervals = {}
        for member in members:
            intervals.setdefault(member[2].grid.upper_bytes, []).append(member)
        fine = [
            min(
                group,
                key=lambda item: (-item[2].size_bytes, item[1].request.collective.key),
            )
            for group in intervals.values()
        ]
        fine.sort(key=lambda item: (item[2].size_bytes, item[1].request.collective.key))
        bands = {}
        for member in fine:
            bands[member[2].grid.band] = member
        anchors = {member[0]: member for member in (fine[0], *bands.values())}
        full = sorted(anchors.values(), key=lambda item: item[2].size_bytes)
        for position, representative, bucket in fine:
            if position in anchors:
                calibration = _CollectiveCalibration("full")
            else:
                lower = max(
                    (item for item in full if item[2].size_bytes < bucket.size_bytes),
                    key=lambda item: item[2].size_bytes,
                )
                upper = min(
                    (item for item in full if item[2].size_bytes > bucket.size_bytes),
                    key=lambda item: item[2].size_bytes,
                )
                calibration = _CollectiveCalibration("refined", (lower[1], upper[1]))
            representative.collective_calibration = calibration
            ordered[calibration.role].append(
                (family, bucket.size_bytes, representative)
            )
            for index, obligation, member_bucket in intervals[bucket.grid.upper_bytes]:
                grid_indices.add(index)
                if obligation is not representative:
                    obligation.collective_calibration = _CollectiveCalibration(
                        "reused", (representative,)
                    )
                    ordered["reused"].append(
                        (family, member_bucket.size_bytes, obligation)
                    )
    result = [
        item
        for role in ("full", "refined", "reused")
        for _, _, item in sorted(
            ordered[role],
            key=lambda entry: (entry[0], entry[1], entry[2].request.collective.key),
        )
    ]
    result.extend(
        item for index, item in enumerate(obligations) if index not in grid_indices
    )
    return result


def exchange(requirement, step, **payload):
    peers = yield CollectiveTuningRequirement(
        requirement.key, requirement.ranks, step, FrozenMapping(payload)
    )
    return tuple(item.payload for item in peers)


def _same(peers, field):
    value = peers[0][field]
    if any(peer[field] != value for peer in peers[1:]):
        raise ValueError(f"collective tuning ranks disagree on {field}")
    return value


def _load(job, obligation, record, *, allow_efficiency_bypass: bool = False):
    contract = obligation.request.plan.contract
    configuration = obligation.configuration
    assignment = FrozenMapping(record["assignment"])
    space = (
        replace(configuration.space, autotune_effort=AutotuneEffort.AUDIT)
        if allow_efficiency_bypass
        else configuration.space
    )
    space.validate(assignment)
    config = contract._lower(configuration.query, configuration.device, assignment)
    if contract.config_payload(config) != record["config"]:
        raise ValueError("collective cached assignment differs from its configuration")
    obligation.coverage = record["coverage"].to_dict()
    job._cache_hits += 1
    return job._selection(obligation, config, "cached", assignment)


def _validate_bucket_choices(bucket, choices, assignment, parent_choices):
    if not isinstance(choices, (tuple, list)) or not 0 < len(choices) <= bucket.limit:
        raise ValueError(
            "collective bucket choices must be nonempty and within the limit"
        )
    if any(not isinstance(choice, Mapping) for choice in choices):
        raise ValueError("collective bucket choices must be complete assignments")
    choices = tuple(FrozenMapping(choice) for choice in choices)
    unique = set(choices)
    if not unique.issubset(bucket.identity["eligible"]):
        raise ValueError("collective bucket choice is outside its eligible assignments")
    if len(unique) != len(choices):
        raise ValueError("collective bucket choices must be unique")
    if choices[0] != FrozenMapping(assignment):
        raise ValueError("cached collective grid winner differs from its first choice")
    if parent_choices is not None and not unique.issubset(parent_choices):
        raise ValueError("cached collective choices differ from its grid parents")


def _hardware(device):
    silicon = device.identity
    if silicon is None:
        return None
    return (
        silicon.vendor,
        silicon.compute_capability,
        silicon.sm_count,
        device.max_shared_memory_per_block,
        device.max_shared_memory_per_multiprocessor,
    )


def _choices_fit_local(job, obligation, choices, admitted):
    if job.session.scratch_limit is None:
        return True
    configuration = obligation.configuration
    for choice in choices:
        assignment = FrozenMapping(choice)
        if assignment in admitted:
            continue
        # Equivalence/efficiency pruning can omit a legal choice from this
        # size's catalog. Check its own allocation, not the allocation of its
        # equivalent representative.
        config = configuration.contract._lower(
            configuration.query, configuration.device, assignment
        )
        try:
            job.session._candidate_memory(obligation.memory_requests, config)
        except CandidateResourceIneligibleError:
            return False
        admitted.add(assignment)
    return True


def _parents_fit(job, obligation, grid):
    if grid is None or not grid.parents or job.session.scratch_limit is None:
        return True
    admitted = {assignment for assignment, _ in obligation.candidates}
    for parent in grid.parents:
        if parent.selection.source == "default":
            continue
        choices = parent.coverage["bucket_choices"]
        if grid.role == "reused":
            choices = choices[:1]
        if not _choices_fit_local(job, obligation, choices, admitted):
            return False
    return True


_HIT_PRIORITY = {
    "exact": 0,
    "full_dominates": 1,
    "legacy": 2,
    "shape_alias": 3,
    "restricted": 4,
}


def select(job, obligation, selections):
    requirement = obligation.request.collective
    contract = obligation.request.plan.contract
    if contract.collective_signature is None:
        raise ValueError(
            "collective tuning requires a group-consistent query signature"
        )
    bucket = tuning_bucket(obligation)
    bucket_payload = None
    grid = None
    if bucket is not None:
        grid = obligation.collective_calibration or _CollectiveCalibration("full")
        bucket_payload = dict(
            identity=bucket.identity.to_dict(),
            size_bytes=bucket.size_bytes,
            parameters=bucket.identity["parameters"],
            limit=bucket.limit,
            grid=dict(upper_bytes=bucket.grid.upper_bytes, band=bucket.grid.band),
        )
    grid_payload = (
        None
        if grid is None
        else dict(
            role=grid.role,
            parents=tuple(parent.request.collective.key for parent in grid.parents),
        )
    )
    candidates = tuple(
        (assignment.to_dict(), contract.config_payload(config).to_dict())
        for assignment, config in obligation.catalog
    )
    restricted = len(obligation.admitted) != len(candidates)
    admission_family = (
        digest(sorted(digest(a) for a, _ in obligation.candidates))
        if bucket is not None and restricted
        else None
    )
    effective_rounds = effective_collective_rounds(job.session.rounds)
    peers = yield from exchange(
        requirement,
        "catalog",
        candidates=candidates,
        signature=contract.collective_signature(obligation.request.plan.query),
        local_key=job._choice_key(obligation, selections),
        admitted=obligation.admitted if restricted else None,
        admission_family=admission_family,
        parents_fit=_parents_fit(job, obligation, grid),
        has_scratch_limit=job.session.scratch_limit is not None,
        hardware=_hardware(job.session.device),
        cache_policy=job.session.cache_policy,
        device=job.session.device.uuid,
        cache_only=job.session.cache_only,
        rounds=effective_rounds,
        samples=job.session.samples,
        cancel=job.session._stop.is_set(),
        bucket=bucket_payload,
        grid=grid_payload,
    )
    for field in (
        "signature",
        "candidates",
        "cache_only",
        "cache_policy",
        "rounds",
        "samples",
        "bucket",
        "grid",
    ):
        _same(peers, field)
    if any(peer["cancel"] for peer in peers):
        return job._selection(obligation, obligation.configuration.default, "default")
    # Catalog order is agreed; admissibility is rank-local. Race only the
    # common indices in that order. The same intersection gates cache hits.
    limits = [peer["admitted"] for peer in peers if peer["admitted"] is not None]
    restricted_common = None
    if limits:
        common = set(limits[0]).intersection(*limits[1:])
        obligation.candidates = [
            pair for i, pair in enumerate(obligation.catalog) if i in common
        ]
        if not obligation.candidates:
            raise CandidateResourceIneligibleError(
                "no collective configuration fits the scratch limit on every rank"
            )
        obligation.coverage["scratch_ineligible_count"] = len(candidates) - len(common)
        if len(common) != len(candidates):
            restricted_common = tuple(sorted(common))
    admission = tuple(peer["admission_family"] for peer in peers)
    grid_parents = ()
    grid_choices = None
    if grid is not None:
        if any(parent.selection.source == "default" for parent in grid.parents):
            return job._selection(
                obligation, obligation.configuration.default, "default"
            )
        if not all(peer["parents_fit"] for peer in peers) or any(
            parent.collective_record.admission != admission for parent in grid.parents
        ):
            # Don't apply a calibration over a different execution family, or
            # lower an oversize parent option just because it is structurally legal.
            grid = _CollectiveCalibration("full")
            obligation.collective_calibration = grid
        grid_parents = tuple(
            (key, tuple(choice.to_dict() for choice in choices))
            for key, choices in _parent_records(grid)
        )
        if grid.role == "refined":
            grid_choices = {
                FrozenMapping(choice)
                for _, choices in grid_parents
                for choice in choices
            }
        elif grid.role == "reused":
            grid_choices = (FrozenMapping(grid_parents[0][1][0]),)
    obligation.dependency_selections = job._dependency_selections(
        obligation.request, selections
    )
    obligation.restore_members = {
        "measurement": COLLECTIVE_MEASUREMENT,
        "ranks": list(requirement.ranks),
        "devices": [peer["device"] for peer in peers],
    }
    obligation.restore_identity = job._restore_identity(
        obligation, "collective", obligation.restore_members
    )
    base_identity = {
        "measurement": COLLECTIVE_MEASUREMENT,
        "repetitions": {"reduction_token_target": 100, "default": 1},
        "rounds": effective_rounds,
        "samples": job.session.samples,
        "members": tuple((peer["hardware"], peer["local_key"]) for peer in peers),
        "ranks": requirement.ranks,
        "cache_policy": job.session.cache_policy,
    }
    full_key = None
    shape_key = None
    if bucket is not None:
        base_identity["collective_bucket"] = (2, bucket_payload)
        base_identity["bucket_calibration"] = None
        identity = {
            **base_identity,
            "collective_grid": (1, grid.role, grid_parents),
        }
        full_key = digest({**base_identity, "collective_grid": (1, "full", ())})
        shape_key = digest({**base_identity, "collective_grid": (2, "shape")})
    else:
        identity = base_identity
    # This key is only for completed selections, never measurement restore.
    completed_key = digest(identity)
    restricted_key = (
        None
        if restricted_common is None
        else digest({**identity, "admitted": restricted_common})
    )
    save_key = restricted_key if restricted_key is not None else completed_key
    obligation.key = save_key
    cache = job.session._selection_cache()
    any_scratch_limit = any(peer["has_scratch_limit"] for peer in peers)
    admitted_set = (
        {assignment for assignment, _ in obligation.candidates}
        if any_scratch_limit
        else None
    )

    def _record_choices(candidate_record):
        return (
            (candidate_record["assignment"],)
            if bucket is None
            else candidate_record["coverage"].get("bucket_choices")
        )

    def _parent_grid_certified(source_kind):
        return (
            source_kind in ("exact", "legacy", "restricted")
            and grid_choices is not None
        )

    def _admitted_record(candidate_record, source_kind):
        if candidate_record is None:
            return False
        if not any_scratch_limit or _parent_grid_certified(source_kind):
            return True
        choices = _record_choices(candidate_record)
        if not isinstance(choices, (tuple, list)) or any(
            not isinstance(choice, Mapping) for choice in choices
        ):
            return True
        wrapped = tuple(FrozenMapping(choice) for choice in choices)
        if bucket is not None and not set(wrapped).issubset(
            bucket.identity["eligible"]
        ):
            return True
        missing = tuple(choice for choice in wrapped if choice not in admitted_set)
        if not missing:
            return True
        # Pruned/deduplicated legal choices absent from obligation.candidates
        # may still satisfy every rank's scratch limit; check locally here and
        # verify across ranks after the cache exchange.
        return _choices_fit_local(job, obligation, missing, set(admitted_set))

    record = None
    hit_kind = None
    probe_order = [("exact", completed_key)]
    if bucket is not None:
        if grid.role != "full":
            probe_order.append(("full_dominates", full_key))
        if grid.role == "full" or job.session.cache_only:
            probe_order.append(("shape_alias", shape_key))
    for source_kind, probe_key in probe_order:
        candidate = cache.get(probe_key)
        if _admitted_record(candidate, source_kind):
            record = candidate
            hit_kind = source_kind
            break
    legacy_key = None
    if record is None or (grid is not None and grid.role != "reused"):
        # Legacy keys are opaque. Probe only the exact old placement and full
        # catalog; a pruned old digest cannot certify the omitted programs.
        legacy = dict(
            identity, members=tuple((p["device"], p["local_key"]) for p in peers)
        )
        del legacy["cache_policy"], legacy["ranks"]
        if grid is not None:
            legacy["collective_grid"] = (
                1,
                grid.role,
                tuple(
                    (parent.collective_record.legacy_key, choices)
                    for parent, (_, choices) in zip(
                        grid.parents, grid_parents, strict=True
                    )
                ),
            )
        legacy_key = digest(legacy)
        if record is None:
            candidate = cache.get(legacy_key)
            if _admitted_record(candidate, "legacy"):
                record = candidate
                hit_kind = "legacy"
    if record is None and restricted_key is not None:
        candidate = cache.get(restricted_key)
        if _admitted_record(candidate, "restricted"):
            record = candidate
            hit_kind = "restricted"
    records = yield from exchange(
        requirement,
        "cache",
        record=record,
        hit_kind=hit_kind,
        grid_parents=grid_parents,
    )
    _same(records, "grid_parents")
    ranked_records = sorted(
        (source for source in records if source["record"] is not None),
        key=lambda source: _HIT_PRIORITY.get(source["hit_kind"], 99),
    )
    matched_kind = None
    record = None
    for idx, source in enumerate(ranked_records):
        candidate_record = source["record"]
        source_kind = source["hit_kind"]
        choices = _record_choices(candidate_record)
        if bucket is not None:
            expected_parent_choices = (
                grid_choices
                if source_kind in ("exact", "legacy", "restricted")
                else None
            )
            _validate_bucket_choices(
                bucket,
                choices,
                candidate_record["assignment"],
                expected_parent_choices,
            )
        if any_scratch_limit and not _parent_grid_certified(source_kind):
            missing = tuple(
                FrozenMapping(choice)
                for choice in choices
                if FrozenMapping(choice) not in admitted_set
            )
            if missing:
                local_fits = _choices_fit_local(
                    job, obligation, missing, set(admitted_set)
                )
                fit_peers = yield from exchange(
                    requirement, f"cache_fit/{idx}", fits=local_fits
                )
                if not all(peer["fits"] for peer in fit_peers):
                    continue
        record = candidate_record
        matched_kind = source_kind
        break
    if record is not None:
        alias = shape_key if grid is not None and grid.role != "full" else None
        if matched_kind == "legacy":
            save_keys = tuple(k for k in (completed_key, alias) if k is not None)
        elif not job.session.cache_only:
            if matched_kind == "exact":
                save_keys = tuple(
                    k
                    for k in (completed_key, alias)
                    if k is not None and not cache.has_own(k)
                )
            elif matched_kind == "full_dominates":
                save_keys = () if cache.has_own(full_key) else (full_key,)
            elif matched_kind == "shape_alias":
                save_keys = () if cache.has_own(shape_key) else (shape_key,)
            elif matched_kind == "restricted":
                save_keys = () if cache.has_own(restricted_key) else (restricted_key,)
            else:
                save_keys = ()
        else:
            save_keys = ()
        if save_keys:
            obligation.cache_pending = True
            obligation.cache_save_keys = save_keys
        allow_efficiency_bypass = bucket is not None and (
            matched_kind == "shape_alias"
            or (
                matched_kind in ("exact", "legacy", "restricted")
                and (
                    grid.role == "reused"
                    or (
                        grid.role == "refined"
                        and not any(
                            obligation.configuration.space._passes_efficiency(choice)
                            for choice in grid_choices
                        )
                    )
                )
            )
        )
        selection = _load(
            job,
            obligation,
            record,
            allow_efficiency_bypass=allow_efficiency_bypass,
        )
    else:
        if job.session.cache_only:
            raise LookupError(
                f"no completed collective selection for {obligation.request.name}"
            )
        if obligation.request.benchmark_call is None:
            raise ValueError(
                "collective tuning requires a representative benchmark call"
            )
        if grid is not None and grid.role == "refined":
            before = len(obligation.candidates)
            by_assignment = {
                assignment: (assignment, config)
                for assignment, config in obligation.candidates
            }
            ordered_choices = tuple(sorted(grid_choices, key=digest))

            def _select_refined(*, apply_efficiency: bool):
                selected = []
                seen_equiv = set()
                for choice in ordered_choices:
                    pair = by_assignment.get(choice)
                    if pair is None:
                        if (
                            apply_efficiency
                            and not obligation.configuration.space._passes_efficiency(
                                choice
                            )
                        ):
                            continue
                        config = contract._lower(
                            obligation.configuration.query,
                            obligation.configuration.device,
                            choice,
                        )
                        pair = (choice, config)
                    if contract.equivalence_key is not None:
                        ekey = contract.equivalence_key(
                            obligation.configuration.query,
                            obligation.configuration.device,
                            pair[1],
                        )
                        ekey_id = digest(ekey)
                        if ekey_id in seen_equiv:
                            continue
                        seen_equiv.add(ekey_id)
                    selected.append(pair)
                return selected

            refined = _select_refined(apply_efficiency=True)
            if not refined:
                refined = _select_refined(apply_efficiency=False)
            if not refined:
                raise ValueError(
                    "collective bucket choices have no eligible configurations"
                )
            obligation.candidates = refined
            obligation.coverage["bucket_pruned_count"] = max(
                0, before - len(obligation.candidates)
            )
        # Ledger entries describe actual timings, including placement and
        # admission. The restore reader also requires exact member UUIDs.
        obligation.key = digest(
            (
                completed_key,
                obligation.restore_members,
                tuple(p["admitted"] for p in peers),
            )
        )
        try:
            if grid is not None and grid.role == "reused":
                selection = yield from _reuse_calibration(
                    job, obligation, grid_choices[0]
                )
            else:
                selection = yield from race(job, obligation, bucket=bucket)
        except _Cancelled:
            return job._selection(
                obligation, obligation.configuration.default, "default"
            )
    obligation.key = (
        completed_key
        if matched_kind in ("exact", "full_dominates", "legacy", "shape_alias")
        else save_key
    )
    if obligation.cache_pending and not obligation.cache_save_keys:
        if restricted_key is not None:
            obligation.cache_save_keys = (restricted_key,)
        elif grid is not None and grid.role != "full":
            obligation.cache_save_keys = (completed_key, shape_key)
    if grid is not None:
        obligation.collective_record = _CollectiveCalibrationRecord(
            bucket,
            requirement.ranks,
            obligation.key,
            FrozenMapping(obligation.coverage),
            grid.role,
            _parent_records(grid),
            admission,
            legacy_key,
        )
    return selection


def _prepare_trial(
    job, obligation, index, assignment, config, live, *, ledger=None, capture=True
):
    from .session import _CallGuard, _Trial

    requirement = obligation.request.collective
    contract = obligation.request.plan.contract
    job._phase = "preparing candidates"
    if ledger is not None and index not in ledger.precompiled:
        ledger.note_precompiled(
            index,
            obligation.programs.get(contract.config_payload(config), frozenset()),
        )
    compile_started = time.perf_counter()
    try:
        programs = yield from job._compile(obligation, config, required=True)
        yield from job._wait_programs(programs, obligation)
    finally:
        if ledger is not None:
            ledger.add_phase("compile", time.perf_counter() - compile_started)
    compile_assignment = obligation.configuration.space.compile_assignment(assignment)
    previous = obligation.compile_assignments.setdefault(compile_assignment, programs)
    if previous != programs:
        raise ValueError("collective runtime parameter changed actual compile keys")
    selected = job._selection(obligation, config, "tuned", assignment)
    state, call, guard, retained = job._call(
        obligation,
        selected,
        obligation.request.benchmark_call,
        synchronize=False,
        prime=False,
    )
    trial = _Trial(index, assignment, config, call, guard, retained, state)
    live.append(trial)
    job._temporaries.remove(guard.finish)
    peers = yield from exchange(
        requirement,
        f"bound/{index}",
        cancel=job.session._stop.is_set(),
        producers=len(call.benchmark_producers) or 1,
        has_producer=call.produce is not None,
        repetitions=call.benchmark_repetitions,
    )
    _same(peers, "producers")
    repetitions = _same(peers, "repetitions")
    if type(repetitions) is not int or repetitions <= 0:
        raise ValueError("benchmark repetitions must be a positive integer")
    if not all(peer["has_producer"] for peer in peers):
        raise ValueError(
            "collective benchmark requires an input producer on every rank"
        )
    if any(peer["cancel"] for peer in peers):
        raise _Cancelled
    # Every rank has bound its operands before collective priming starts.
    for producer_index, producer in enumerate(
        call.benchmark_producers or (call.produce,)
    ):
        if producer is None:
            raise ValueError("collective benchmark requires an input producer")
        with job.session._gpu_scope(), no_compilation():
            with call_scope():
                if call.reset is not None:
                    call.reset()
                producer()
                call.invoke()
            job.session._synchronize()
            validation_error = None
            try:
                if call.validate is not None:
                    call.validate()
            except BaseException as error:
                validation_error = error
        peers = yield from exchange(
            requirement,
            f"validated/{index}/{producer_index}",
            error=None
            if validation_error is None
            else f"{type(validation_error).__name__}: {validation_error}",
            cancel=job.session._stop.is_set(),
        )
        if validation_error is not None:
            raise validation_error
        failures = [
            f"rank {rank}: {peer['error']}"
            for rank, peer in zip(requirement.ranks, peers, strict=True)
            if peer["error"] is not None
        ]
        if failures:
            raise RuntimeError("collective validation failed; " + "; ".join(failures))
        if any(peer["cancel"] for peer in peers):
            raise _Cancelled
    if capture:
        with job.session._gpu_scope(), no_compilation():
            captured = capture_benchmark_call(
                replace(call, restore=guard.restore, close=guard.close, validate=None),
                repetitions=repetitions,
            )
            trial.call = captured
            trial.guard = _CallGuard(captured)
    peers = yield from exchange(
        requirement, f"validated/{index}", cancel=job.session._stop.is_set()
    )
    if any(peer["cancel"] for peer in peers):
        raise _Cancelled
    return trial


def _reuse_calibration(job, obligation, choice):
    live = []
    try:
        match = next(
            (
                (index, candidate)
                for index, candidate in enumerate(obligation.candidates)
                if candidate[0] == choice
            ),
            None,
        )
        if match is None:
            contract = obligation.request.plan.contract
            index = 0
            assignment = choice
            config = contract._lower(
                obligation.configuration.query,
                obligation.configuration.device,
                assignment,
            )
        else:
            index, (assignment, config) = match
        yield from _prepare_trial(
            job, obligation, index, assignment, config, live, capture=False
        )
        obligation.coverage.update(
            measured_count=0,
            bucket_pruned_count=max(0, len(obligation.candidates) - 1),
            bucket_choices=(choice.to_dict(),),
        )
        obligation.cache_pending = True
        return job._selection(obligation, config, "tuned", assignment)
    finally:
        job.session._synchronize()
        for trial in reversed(live):
            trial.close()


def _restored(job, obligation):
    """Restored collective latencies that every member holds.

    Each member reads its own progress database; only candidates restored on
    every member are skipped, at the slowest member's latency, so all members
    run the same pairs.
    """
    if obligation.key is None:
        return {}
    cache = job.session._race_progress_cache()
    indices = range(len(obligation.candidates))
    local = job._restored_measurements(obligation, cache, indices)
    local.update(
        (
            yield from job._restore_after_publish(
                obligation,
                cache,
                [index for index in indices if index not in local],
            )
        )
    )
    peers = yield from exchange(
        obligation.request.collective,
        "restored",
        measurements=tuple(sorted(local.items())),
    )
    tables = [dict(peer["measurements"]) for peer in peers]
    common = set(tables[0]).intersection(*tables[1:])
    return {index: max(table[index] for table in tables) for index in sorted(common)}


def race(job, obligation, *, bucket=None):
    requirement = obligation.request.collective
    contract = obligation.request.plan.contract
    champion = None
    champion_index = None
    live = []
    measurements = {}
    raced_lazy_runtimes: dict[str, object] = {}
    raced_lazy_by_id: dict[int, str] = {}

    def record_lazy_runtime(trial) -> None:
        """Track a lazy collective runtime for post-race storage reclamation.

        Runtimes implementing ``lazy_storage_key()`` (and returning a non-None
        key) must also implement both ``can_release_storage()`` and
        ``release_storage()``; partial implementations fail loudly with
        ``TypeError``.
        """
        runtime = getattr(trial.state, "runtime", None)
        key_fn = getattr(runtime, "lazy_storage_key", None)
        if not callable(key_fn):
            return
        runtime_key = key_fn()
        if runtime_key is None:
            return
        if not isinstance(runtime_key, str) or not runtime_key:
            raise ValueError("lazy_storage_key() must return a non-empty str or None")
        if not (
            callable(getattr(runtime, "can_release_storage", None))
            and callable(getattr(runtime, "release_storage", None))
        ):
            raise TypeError(
                "lazy collective runtime must implement "
                "can_release_storage() and release_storage()"
            )
        rt_id = id(runtime)
        if rt_id not in raced_lazy_by_id:
            if runtime_key in raced_lazy_runtimes:
                runtime_key = f"{runtime_key}@{trial.index}"
            raced_lazy_by_id[rt_id] = runtime_key
            raced_lazy_runtimes[runtime_key] = runtime

    job._candidate_sharded = False
    job._candidate_count = len(obligation.candidates)
    restored = yield from _restored(job, obligation)
    ledger = RaceLedger(
        job=job,
        obligation=obligation,
        kind="collective",
        shard_index=0,
        shard_count=1,
        local_indices=range(len(obligation.candidates)),
        restored=restored,
    )

    def sample_exchange(indices, turn, repetition, groups):
        peers = yield from exchange(
            requirement,
            f"samples/{job._batch_index}/{turn}/{repetition}",
            indices=indices,
            samples=groups,
            cancel=job.session._stop.is_set(),
        )
        _same(peers, "indices")
        if any(peer["cancel"] for peer in peers):
            raise _Cancelled
        if any(
            len(peer["samples"]) != len(groups)
            or any(
                len(values) != len(expected)
                for values, expected in zip(peer["samples"], groups, strict=True)
            )
            for peer in peers
        ):
            raise ValueError("collective ranks measured different sample counts")
        if any(
            not math.isfinite(value) or value <= 0
            for peer in peers
            for values in peer["samples"]
            for value in values
        ):
            raise ValueError("collective rank produced an invalid latency")
        result = tuple(
            tuple(
                max(peer["samples"][i][j] for peer in peers) for j in range(len(values))
            )
            for i, values in enumerate(groups)
        )
        if any(
            not math.isfinite(value) or value <= 0 for row in result for value in row
        ):
            raise ValueError("collective race produced an invalid latency")
        return result

    def launch_exchange(indices, turn, repetition, sample):
        peers = yield from exchange(
            requirement,
            f"queued/{job._batch_index}/{turn}/{repetition}/{sample}",
            indices=indices,
        )
        _same(peers, "indices")

    completed = False
    try:
        pending = [
            (index, candidate)
            for index, candidate in enumerate(obligation.candidates)
            if index not in restored
        ]
        if (
            pending
            and job.session.compile_workers > 0
            and not job.session.cache_only
            and not job.session._stop.is_set()
        ):
            compile_targets = list(pending)
            if restored:
                restored_best = best_restored(restored)
                compile_targets.insert(
                    0, (restored_best, obligation.candidates[restored_best])
                )
            compile_started = time.perf_counter()
            try:
                for index, (_, config) in compile_targets:
                    if job.session._stop.is_set():
                        break
                    ledger.note_precompiled(
                        index,
                        obligation.programs.get(
                            contract.config_payload(config),
                            frozenset(),
                        ),
                    )
                    yield from job._compile(obligation, config, required=False)
            finally:
                ledger.add_phase("compile", time.perf_counter() - compile_started)
        if restored:
            # Restored losers are never prepared; the restored champion is
            # re-measured in every pair against the remaining candidates.
            measurements.update(restored)
            champion_index = best_restored(restored)
            job._restored += len(restored)
            job._candidates_prepared += len(restored)
            if pending:
                assignment, config = obligation.candidates[champion_index]
                champion = yield from _prepare_trial(
                    job,
                    obligation,
                    champion_index,
                    assignment,
                    config,
                    live,
                    ledger=ledger,
                )
                record_lazy_runtime(champion)
                champion.latency_us = restored[champion_index]
        for index, (assignment, config) in pending:
            compile_before = ledger.phase_seconds.get("compile", 0.0)
            trial_started = time.perf_counter()
            trial = yield from _prepare_trial(
                job, obligation, index, assignment, config, live, ledger=ledger
            )
            record_lazy_runtime(trial)
            compile_delta = ledger.phase_seconds.get("compile", 0.0) - compile_before
            repetitions = trial.call.benchmark_repetitions
            job._candidates_prepared += 1
            job._batch_index += 1
            ledger.prepared(
                trial,
                seconds=max(0.0, time.perf_counter() - trial_started - compile_delta),
                batch=job._batch_index,
            )
            trials = ([] if champion is None else [champion]) + [trial]
            if any(item.call.benchmark_repetitions != repetitions for item in trials):
                raise ValueError(
                    "collective candidates require the same repetition count"
                )
            job._batch_candidates = len(trials)
            measure_started = time.perf_counter()
            measurement = yield from job._measure(
                trials,
                champion=len(trials) == 2,
                adaptive_collective_pair=len(trials) == 2,
                repetitions=repetitions,
                sample_exchange=sample_exchange,
                launch_exchange=launch_exchange,
                sample_observer=ledger.observer(trials),
            )
            best = min(
                range(len(trials)),
                key=lambda i: (measurement.latencies_us[i], trials[i].index),
            )
            batch_latencies = (
                normalize_batch_latencies(
                    trials, measurement.latencies_us, measurements, champion
                )
                if restored
                else [float(latency) for latency in measurement.latencies_us]
            )
            measurements.update(
                (item.index, latency)
                for item, latency in zip(trials, batch_latencies, strict=True)
            )
            ledger.batch(
                job._batch_index,
                trials,
                measurement,
                champion=champion,
                winner=trials[best].index,
                seconds=time.perf_counter() - measure_started,
            )
            for position, item in enumerate(trials):
                if position != best:
                    item.close()
                    live.remove(item)
            champion = trials[best]
            champion_index = champion.index
            champion.latency_us = batch_latencies[best]
            with job._timing.span("trial_reclamation"):
                job._program_cache.clear()
                if job.session.reclaim_programs_enabled:
                    from b12x._lib.program_cache import evict_unretained

                    evict_unretained(())
            job._benchmarked += 1
            job._timing.record(
                "collective_batch_end",
                request=obligation.request.name,
                candidates=[item.index for item in trials],
                latencies_us=measurement.latencies_us,
                winner=champion.index,
            )
        if champion_index is None:
            raise ValueError("collective race has no eligible candidates")
        champion_assignment, champion_config = obligation.candidates[champion_index]
        champion_runtime = (
            getattr(champion.state, "runtime", None) if champion is not None else None
        )
        lazy_release_keys = tuple(
            sorted(
                key
                for key, runtime in raced_lazy_runtimes.items()
                if runtime is not champion_runtime
            )
        )
        peers = yield from exchange(
            requirement,
            "selected",
            assignment=champion_assignment,
            lazy_keys=lazy_release_keys,
        )
        _same(peers, "assignment")
        agreed_lazy_keys = _same(peers, "lazy_keys")
        # Release benchmark trials before potentially releasing lazy collective
        # storage so no captured benchmark graph retains pointers into freed slabs.
        job.session._synchronize()
        for trial in reversed(live):
            trial.close()
        live.clear()
        trials = None
        trial = None
        item = None
        champion = None
        if agreed_lazy_keys:
            gc.collect()
            live_plans = (
                *getattr(job.session, "_plans", ()),
                *_types._PLANS.values(),
            )
            local_releasable = tuple(
                bool(runtime.can_release_storage())
                and not any(
                    plan.prepared is not None
                    and not plan.prepared.closed
                    and getattr(plan.prepared.state, "runtime", None) is runtime
                    for plan in live_plans
                )
                for runtime in (raced_lazy_runtimes[k] for k in agreed_lazy_keys)
            )
            peers = yield from exchange(
                requirement,
                "release_lazy",
                keys=agreed_lazy_keys,
                releasable=local_releasable,
            )
            _same(peers, "keys")
            if any(len(peer["releasable"]) != len(agreed_lazy_keys) for peer in peers):
                raise ValueError(
                    "collective ranks reported mismatched lazy storage releasable counts"
                )
            for idx, key in enumerate(agreed_lazy_keys):
                if all(peer["releasable"][idx] for peer in peers):
                    raced_lazy_runtimes[key].release_storage()
        obligation.coverage["measured_count"] = len(measurements)
        if bucket is not None:
            ranked = sorted(
                measurements,
                key=lambda index: (
                    index != champion_index,
                    measurements[index],
                    digest(obligation.candidates[index][0]),
                ),
            )
            obligation.coverage["bucket_choices"] = tuple(
                obligation.candidates[index][0].to_dict()
                for index in ranked[: bucket.limit]
            )
        obligation.cache_pending = True
        if obligation.key is not None:
            ledger.commit(
                job.session._race_progress_cache,
                measurements=measurements,
                champion_index=champion_index,
                rejected_count=0,
            )
        result = job._selection(
            obligation, champion_config, "tuned", champion_assignment
        )
        completed = True
        return result
    finally:
        job.session._synchronize()
        for trial in reversed(live):
            trial.close()
        if completed:
            job._maybe_reclaim_device_pressure()
