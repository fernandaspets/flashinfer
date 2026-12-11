"""Replay per-candidate restore of one tuning ledger against older ledgers.

For every race recorded in the NEW progress database this tool asks: had the
OLD databases' ledger rows been restore sources, how many of the race's
candidates would have kept their measurement? It uses the restore identity
and candidate matching of ``b12x.preparation._restore``, the same functions a
preparation session uses, under both dependency policies:

- ``strict`` (the session's policy): legacy records that name dependencies
  without their selections, or collective records without members, restore
  nothing.
- ``names``: dependency names and collective ranks stand in for selections
  and members, on both sides.

A request is one ledger key; its candidates are the local candidates of every
shard's record (the latest record per shard wins). A request is ``full`` when
every candidate restores, ``partial`` when some do and ``none`` otherwise. It
also reports whether the best old measurement of the request's timing context
is among the restorable candidates, per-row measured-candidate match counts
(exact config and programs, and config alone), and race checkpoints
(``races_v1``) of the NEW database that no ledger record completes: those
races are unfinished and their candidate sets are unknown.

    python -m b12x.tools.restore_replay --new NEW.progress.sqlite3
        --old OLD.progress.sqlite3 [--old ...] [--split-wall-time T]
        [--since T] [--new-cache-dir DIR] [--old-cache-dir DIR ...]
        [--json PATH]

``--split-wall-time T`` treats NEW rows written before ``T`` as one more old
source (a seeded cache that kept an older build's rows); ``--since T`` ignores
them instead. With cache dirs,
CuTe program keys that differ are compared by artifact digest
(``b12x.preparation._artifact``) of their published objects. Databases are
opened read-only and immutable.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from b12x.preparation._artifact import file_digest, object_path
from b12x.preparation._cache import digest
from b12x.preparation._restore import (
    DEPENDENCY_POLICIES,
    best_restored,
    config_identity,
    match_latency,
    program_digests,
    record_candidates,
    record_identity,
)


def _connect(path):
    return sqlite3.connect(f"file:{Path(path).resolve()}?immutable=1", uri=True)


def _rows(path, where="", parameters=()):
    connection = _connect(path)
    try:
        for row in connection.execute(
            "SELECT id, key, shard_index, wall_time, payload FROM ledger_v1 "
            + where
            + " ORDER BY id",
            parameters,
        ):
            yield row[0], row[1], row[2], row[3], json.loads(row[4])
    finally:
        connection.close()


def _identities(record):
    result = {}
    for policy in DEPENDENCY_POLICIES:
        try:
            result[policy] = record_identity(record, dependency_policy=policy)
        except (KeyError, TypeError, ValueError):
            result[policy] = None
    return result


class _OldIndex:
    """Restore rows by policy: identity -> config -> {programs: (latency, seq)}."""

    def __init__(self):
        self.tables = {policy: defaultdict(dict) for policy in DEPENDENCY_POLICIES}
        self.raw = {policy: defaultdict(set) for policy in DEPENDENCY_POLICIES}
        self.sequence = 0
        self.rows = 0

    def add(self, record):
        self.rows += 1
        self.sequence += 1
        try:
            candidates = record_candidates(record)
        except (KeyError, TypeError, ValueError):
            return
        raw = set()
        for candidate in record.get("candidates", ()):
            if candidate.get("latency_us") is None or not candidate.get("programs"):
                continue
            raw.add(_raw_candidate(candidate))
            raw.add(("config", config_identity(candidate["config"])))
        for policy, identity in _identities(record).items():
            if identity is None:
                continue
            table = self.tables[policy][identity]
            for _, config, programs, latency in candidates:
                table.setdefault(config, {})[programs] = (latency, self.sequence)
            self.raw[policy][identity].update(raw)

    def rows_for(self, policy, identity, config):
        entries = self.tables[policy].get(identity, {}).get(config)
        if not entries:
            return None
        return [(programs, value[0], value[1]) for programs, value in entries.items()]

    def best(self, policy, identity):
        """``(config, programs)`` of the lowest live old latency of a context."""
        live = {
            (config, programs): value[0]
            for config, entries in self.tables[policy].get(identity, {}).items()
            for programs, value in entries.items()
            if value[0] is not None
        }
        return best_restored(live) if live else None


def _raw_candidate(candidate):
    programs = candidate.get("programs")
    if not programs:
        return None
    return json.dumps(
        [candidate.get("config"), sorted(map(tuple, programs))],
        sort_keys=True,
        separators=(",", ":"),
    )


def _digest_lookup(cache_dirs):
    memo = {}

    def digest_of(key):
        if key not in memo:
            memo[key] = None
            for root in cache_dirs:
                value = file_digest(object_path(root, key))
                if value is not None:
                    memo[key] = value
                    break
        return memo[key]

    if not cache_dirs:
        return None
    programs_memo = {}

    def digests(programs):
        if programs not in programs_memo:
            programs_memo[programs] = program_digests(programs, digest_of)
        return programs_memo[programs]

    return digests


def _checkpoint_key(key, shard_index, shard_count, record):
    protocol = record.get("protocol", {})
    return digest(
        {
            "race": key,
            "shard_index": shard_index,
            "shard_count": shard_count,
            "rounds": protocol.get("rounds"),
            "samples": protocol.get("samples"),
        }
    )


def replay(
    new,
    olds,
    *,
    split_wall_time=None,
    since=None,
    new_cache_dir=None,
    old_cache_dirs=(),
):
    started = time.perf_counter()
    index = _OldIndex()
    for path in olds:
        for _, _, _, _, record in _rows(path):
            index.add(record)
    requests = {}
    completed = set()
    measured = {policy: Counter() for policy in DEPENDENCY_POLICIES}
    measured_components = {
        policy: defaultdict(Counter) for policy in DEPENDENCY_POLICIES
    }
    new_rows = []
    for row_id, key, shard_index, wall_time, record in _rows(new):
        try:
            completed.add(
                _checkpoint_key(key, shard_index, record["shard"]["count"], record)
            )
        except (KeyError, TypeError):
            pass
        if since is not None and wall_time < since:
            continue
        if split_wall_time is not None and wall_time < split_wall_time:
            index.add(record)
        else:
            new_rows.append((row_id, key, shard_index, record))
    roots = [root for root in (new_cache_dir, *old_cache_dirs) if root]
    digests = _digest_lookup(roots)

    def restorable(policy, identity, config, programs):
        rows = index.rows_for(policy, identity, config)
        return rows is not None and (match_latency(rows, programs, digests) is not None)

    for _, key, shard_index, record in new_rows:
        request = requests.setdefault(
            key,
            {
                "component": record.get("component_id"),
                "kind": record.get("kind"),
                "dependencies": bool(record.get("dependencies")),
                "identities": _identities(record),
                "shards": {},
            },
        )
        try:
            candidates = {
                candidate["index"]: (
                    config_identity(candidate["config"]),
                    record_candidates({**record, "candidates": [candidate]}),
                )
                for candidate in record["candidates"]
                if candidate.get("local")
            }
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        request["shards"][shard_index] = candidates
        # Measured candidates of every new row, as recorded.
        raw_rows = {
            policy: index.raw[policy].get(identity, ())
            for policy, identity in request["identities"].items()
        }
        for candidate in record["candidates"]:
            if candidate.get("latency_us") is None or not candidate.get("programs"):
                continue
            config = config_identity(candidate["config"])
            programs = record_candidates({**record, "candidates": [candidate]})
            programs = programs[0][2] if programs else None
            for policy, identity in request["identities"].items():
                counts = measured[policy]
                component = measured_components[policy][request["component"]]
                hits = {
                    "measured": True,
                    "exact_raw_config": _raw_candidate(candidate) in raw_rows[policy],
                    "config_only": ("config", config) in raw_rows[policy],
                    "restorable": identity is not None
                    and programs is not None
                    and restorable(policy, identity, config, programs),
                }
                for name, hit in hits.items():
                    counts[name] += hit
                    component[name] += hit

    policies = {}
    for policy in DEPENDENCY_POLICIES:
        components = defaultdict(Counter)
        for request in requests.values():
            identity = request["identities"][policy]
            candidates = {}
            for shard in request["shards"].values():
                candidates.update(shard)
            total = len(candidates)
            hit = 0
            matched = set()
            for config, rows in candidates.values():
                if identity is None or not rows:
                    continue
                _, _, programs, _ = rows[0]
                if restorable(policy, identity, config, programs):
                    hit += 1
                    matched.add((config, programs))
            best = None if identity is None else index.best(policy, identity)
            champion = best is not None and (
                best in matched
                or any(
                    config == best[0]
                    and digests is not None
                    and digests(best[1]) is not None
                    and digests(best[1]) == digests(programs)
                    for config, programs in matched
                )
            )
            kind = "full" if total and hit == total else "partial" if hit else "none"
            for group in (request["component"], None):
                counts = components[group]
                counts["requests"] += 1
                counts["candidates"] += total
                counts["restorable"] += hit
                counts["class_" + kind] += 1
                counts["champion_unchanged"] += champion
                counts["identity_found"] += (
                    identity is not None and identity in index.tables[policy]
                )
                counts["with_dependencies"] += request["dependencies"]
        policies[policy] = {
            "overall": _summary(components.pop(None, Counter())),
            "components": {
                name: _summary(counts) for name, counts in sorted(components.items())
            },
            "measured": dict(measured[policy]),
            "measured_components": {
                name: dict(counts)
                for name, counts in sorted(measured_components[policy].items())
            },
        }
    connection = _connect(new)
    try:
        checkpoints = connection.execute(
            "SELECT key, measured_count FROM races_v1"
        ).fetchall()
    except sqlite3.OperationalError:
        checkpoints = []
    finally:
        connection.close()
    unfinished = [count for key, count in checkpoints if key not in completed]
    return {
        "new": str(new),
        "old": [str(path) for path in olds],
        "split_wall_time": split_wall_time,
        "since": since,
        "digests": bool(roots),
        "old_rows": index.rows,
        "new_rows": len(new_rows),
        "policies": policies,
        "unfinished_requests": len(unfinished),
        "unfinished_measured_candidates": sum(unfinished),
        "seconds": time.perf_counter() - started,
    }


def _summary(counts):
    return {
        "requests": counts["requests"],
        "by_class": {
            name: counts["class_" + name]
            for name in ("full", "partial", "none")
            if counts["class_" + name]
        },
        "candidates": counts["candidates"],
        "restorable": counts["restorable"],
        "champion_unchanged": counts["champion_unchanged"],
        "identity_found": counts["identity_found"],
        "with_dependencies": counts["with_dependencies"],
    }


def _share(part, whole):
    return f"{part / whole:.1%}" if whole else "-"


def render(report, out=sys.stdout):
    print(
        f"new rows {report['new_rows']}, old rows {report['old_rows']}, "
        f"artifact digests {'on' if report['digests'] else 'off'}, "
        f"{report['seconds']:.1f}s",
        file=out,
    )
    for policy, data in report["policies"].items():
        print(f"\n## {policy}", file=out)
        print(
            "|component|requests|identity in old|full|partial|none|candidates|"
            "restorable|share|old champion unchanged|with deps|",
            file=out,
        )
        print("|---" * 11 + "|", file=out)
        rows = list(data["components"].items()) + [("ALL", data["overall"])]
        for name, item in rows:
            classes = item["by_class"]
            print(
                f"|{name}|{item['requests']}|{item['identity_found']}|"
                f"{classes.get('full', 0)}|{classes.get('partial', 0)}|"
                f"{classes.get('none', 0)}|{item['candidates']}|"
                f"{item['restorable']}|"
                f"{_share(item['restorable'], item['candidates'])}|"
                f"{item['champion_unchanged']}|{item['with_dependencies']}|",
                file=out,
            )
        measured = data["measured"]
        print(
            f"\nmeasured new candidates {measured.get('measured', 0)}: "
            f"restorable {measured.get('restorable', 0)}, "
            f"exact config+programs {measured.get('exact_raw_config', 0)}, "
            f"config only (null fields dropped) {measured.get('config_only', 0)}",
            file=out,
        )
    print(
        f"\nunfinished races (checkpoint without ledger record, candidate set "
        f"unknown): {report['unfinished_requests']} "
        f"({report['unfinished_measured_candidates']} measured candidates)",
        file=out,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--new", required=True, type=Path)
    parser.add_argument("--old", action="append", default=[], type=Path)
    parser.add_argument("--split-wall-time", type=float)
    parser.add_argument("--since", type=float)
    parser.add_argument("--new-cache-dir", type=Path)
    parser.add_argument("--old-cache-dir", action="append", default=[], type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    if not args.old and args.split_wall_time is None:
        parser.error("give --old or --split-wall-time")
    report = replay(
        args.new,
        args.old,
        split_wall_time=args.split_wall_time,
        since=args.since,
        new_cache_dir=args.new_cache_dir,
        old_cache_dirs=args.old_cache_dir,
    )
    render(report)
    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
