"""Per-candidate measurement restore across candidate-contract changes.

A race's choice key digests the contract's source fingerprint and every
candidate's program keys, so any change to a component's source closure or to
one candidate's programs rekeys the whole request. A candidate's measurement
stays valid while its timing context and its own code are unchanged:

- the *restore identity* digests the timing context: race kind, component,
  encoded query, invocation, pin, dependency selections, measurement protocol,
  and for collective races the member ranks, devices and collective
  measurement. It omits the contract source fingerprint, the candidate
  contract version, the candidate program set and the autotune effort.
- a *candidate* is its config payload, with ``None``-valued fields dropped so
  a field added with a null default keeps old configs equal, and its sorted
  ``[dialect, key]`` program list. A candidate without programs is never
  restored. Two candidates with equal configs match when their program lists
  are equal or, failing that, when every program on both sides has an
  artifact digest (``_artifact``) and the sorted digests are equal: program
  keys digest whole source closures and move on unrelated edits.

Ledger records (``_ledger``) carry every field of both, so restore rows are
recomputed from the record alone. Records written before dependency
selections and collective members were recorded name dependencies only and
lack members; the ``strict`` policy restores nothing from such a record when
the race has dependencies or is collective. The ``names`` policy (analysis
only) compares dependency names and collective ranks instead, on both sides.
"""

from __future__ import annotations

import json

from ._cache import _json, digest
from ._ledger import LEDGER_VERSION

RESTORE_VERSION = 1
STRICT = "strict"
NAMES = "names"
DEPENDENCY_POLICIES = (STRICT, NAMES)


def restore_identity(
    *,
    kind,
    component_id,
    query,
    invocation,
    pin,
    dependencies,
    protocol,
    members=None,
):
    """Digest one race's timing context; ``None`` when it is incomplete."""
    if dependencies is None or (kind == "collective") != (members is not None):
        return None
    return digest(
        {
            "restore": RESTORE_VERSION,
            "kind": kind,
            "component": component_id,
            "query": query,
            "invocation": invocation,
            "pin": pin,
            "dependencies": dependencies,
            "protocol": protocol,
            "members": members,
        }
    )


def config_identity(config):
    """Digest of a config payload without its ``None``-valued fields."""
    return digest({name: value for name, value in config.items() if value is not None})


def program_list(programs):
    """Canonical text of a sorted ``[dialect, key]`` list; ``None`` when empty."""
    if not programs:
        return None
    return _json(sorted([str(dialect), str(key)] for dialect, key in programs))


def candidate_identity(config, programs):
    """``(config identity, program list)``; ``None`` without programs."""
    programs = program_list(programs)
    return None if programs is None else (config_identity(config), programs)


def program_digests(programs, digest_of):
    """Sorted artifact digests of a program list, or ``None`` unless all exist.

    ``programs`` is a ``program_list`` text; ``digest_of(key)`` returns a CuTe
    program's artifact digest or ``None``. Other dialects have no digest.
    """
    digests = []
    for dialect, key in json.loads(programs):
        value = digest_of(key) if dialect == "cute" else None
        if value is None:
            return None
        digests.append(value)
    return tuple(sorted(digests))


def match_latency(rows, programs, digests=None):
    """The restored latency of one candidate among same-config restore rows.

    ``rows`` are ``(program list, latency or None, ledger id)``. An equal
    program list decides, including a rejection (``None``). Otherwise the
    latest live row whose artifact digests equal the candidate's matches;
    ``digests(program list)`` returns them or ``None``.
    """
    for row_programs, latency, _ in rows:
        if row_programs == programs:
            return latency
    if digests is None:
        return None
    wanted = digests(programs)
    if wanted is None:
        return None
    for row_programs, latency, _ in sorted(rows, key=lambda row: -row[2]):
        if latency is not None and digests(row_programs) == wanted:
            return latency
    return None


def record_identity(record, *, dependency_policy=STRICT):
    """The restore identity of a ledger record under a dependency policy."""
    if record.get("ledger_version") != LEDGER_VERSION:
        return None
    names = list(record.get("dependencies") or ())
    members = record.get("members")
    if dependency_policy == NAMES:
        dependencies = names
        if record["kind"] == "collective":
            members = {"ranks": list(record["shard"]["ranks"])}
    elif dependency_policy == STRICT:
        dependencies = record.get("dependency_selections")
        if dependencies is None and not names:
            dependencies = []
    else:
        raise ValueError(f"unknown dependency policy: {dependency_policy!r}")
    return restore_identity(
        kind=record["kind"],
        component_id=record["component_id"],
        query=record["query"],
        invocation=record["invocation"],
        pin=record["pin"],
        dependencies=dependencies,
        protocol=record["protocol"],
        members=members,
    )


def record_candidates(record):
    """``(index, config identity, program list, latency)`` per local candidate.

    A rejected local candidate reports latency ``None``, which retires an older
    measurement of the same candidate.
    """
    rejected = {item["index"] for item in record.get("rejected", ())}
    result = []
    for candidate in record["candidates"]:
        if not candidate.get("local"):
            continue
        identity = candidate_identity(candidate["config"], candidate["programs"])
        if identity is None:
            continue
        latency = candidate.get("latency_us")
        if latency is None and candidate["index"] not in rejected:
            continue
        result.append(
            (candidate["index"], *identity, None if latency is None else float(latency))
        )
    return result


def restore_rows(record):
    """The strict restore identity and ``(config, programs, latency)`` rows."""
    try:
        identity = record_identity(record)
        if identity is None:
            return None, ()
        return identity, tuple(row[1:] for row in record_candidates(record))
    except (KeyError, TypeError, ValueError, AttributeError):
        # A malformed historical record restores nothing.
        return None, ()


def best_restored(measurements):
    """The restored champion: lowest latency, enumeration order breaking ties."""
    return min(measurements, key=lambda index: (measurements[index], index))
