"""Durable tournament checkpoints for independently progressing tuning ranks."""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from filelock import FileLock

from ._restore import restore_rows

# Legacy ledger rows are converted to restore rows in transactions of this size.
RESTORE_BACKFILL_CHUNK = 256
_HIGH_WATER = "ledger_high_water"


@dataclass
class RaceCheckpoint:
    measurements: dict[int, float]
    champion: int


class RaceCache:
    """Commit one rank's completed batches without a tuning collective."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        try:
            # Serialize WAL/schema initialization across simultaneous rank startups.
            with FileLock(str(self.path) + ".lock", timeout=30):
                self.connection.execute("PRAGMA journal_mode=WAL")
                self.connection.execute("PRAGMA synchronous=FULL")
                self.connection.execute(
                    "CREATE TABLE IF NOT EXISTS races_v1 ("
                    "key TEXT PRIMARY KEY, measured_count INTEGER NOT NULL, "
                    "payload TEXT NOT NULL)"
                )
                self.connection.execute(
                    "CREATE TABLE IF NOT EXISTS discoveries_v1 ("
                    "key TEXT PRIMARY KEY, payload TEXT NOT NULL)"
                )
                self.connection.execute(
                    "CREATE TABLE IF NOT EXISTS ledger_v1 ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT NOT NULL, "
                    "shard_index INTEGER NOT NULL, shard_count INTEGER NOT NULL, "
                    "session TEXT NOT NULL, wall_time REAL NOT NULL, "
                    "payload TEXT NOT NULL)"
                )
                self.connection.execute(
                    "CREATE INDEX IF NOT EXISTS ledger_v1_key ON ledger_v1 (key)"
                )
                # One measurement per (timing context, config, program list);
                # the latest ledger record wins. NULL latency retires a
                # rejected candidate.
                self.connection.execute(
                    "CREATE TABLE IF NOT EXISTS restore_v1 ("
                    "identity TEXT NOT NULL, config TEXT NOT NULL, "
                    "programs TEXT NOT NULL, latency_us REAL, "
                    "ledger_id INTEGER NOT NULL, "
                    "PRIMARY KEY (identity, config, programs)) WITHOUT ROWID"
                )
                # Name-independent digests of published CuTe objects.
                self.connection.execute(
                    "CREATE TABLE IF NOT EXISTS artifacts_v1 ("
                    "program TEXT PRIMARY KEY, digest TEXT NOT NULL)"
                )
                self.connection.execute(
                    "CREATE TABLE IF NOT EXISTS restore_meta_v1 ("
                    "name TEXT PRIMARY KEY, value INTEGER NOT NULL)"
                )
                self.connection.execute(
                    "INSERT OR IGNORE INTO restore_meta_v1 (name, value) VALUES (?, 0)",
                    (_HIGH_WATER,),
                )
            self._backfill_restore()
        except BaseException:
            self.connection.close()
            raise

    def _high_water(self):
        return self.connection.execute(
            "SELECT value FROM restore_meta_v1 WHERE name = ?", (_HIGH_WATER,)
        ).fetchone()[0]

    def _backfill_restore(self):
        """Convert ledger rows above the high-water id into restore rows.

        Each ledger row is parsed once per database. Ranks opening the database
        together serialize on a dedicated lock without a deadline, so a long
        first backfill never times out a waiting rank's schema lock; a waiting
        rank then finds nothing left to convert.
        """
        with FileLock(str(self.path) + ".restore.lock"):
            while True:
                connection = self.connection
                connection.execute("BEGIN IMMEDIATE")
                try:
                    rows = connection.execute(
                        "SELECT id, payload FROM ledger_v1 WHERE id > ? "
                        "ORDER BY id LIMIT ?",
                        (self._high_water(), RESTORE_BACKFILL_CHUNK),
                    ).fetchall()
                    for ledger_id, payload in rows:
                        try:
                            record = json.loads(payload)
                        except ValueError:
                            continue
                        self._write_restore(ledger_id, record)
                    if rows:
                        connection.execute(
                            "UPDATE restore_meta_v1 SET value = MAX(value, ?) "
                            "WHERE name = ?",
                            (rows[-1][0], _HIGH_WATER),
                        )
                    connection.execute("COMMIT")
                except BaseException:
                    connection.execute("ROLLBACK")
                    raise
                if len(rows) < RESTORE_BACKFILL_CHUNK:
                    return

    def _write_restore(self, ledger_id, record):
        identity, rows = restore_rows(record)
        if identity is None or not rows:
            return
        self.connection.executemany(
            "INSERT INTO restore_v1 "
            "(identity, config, programs, latency_us, ledger_id) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(identity, config, programs) DO UPDATE SET "
            "latency_us=excluded.latency_us, ledger_id=excluded.ledger_id "
            "WHERE excluded.ledger_id >= restore_v1.ledger_id",
            [
                (identity, config, programs, latency, ledger_id)
                for config, programs, latency in rows
            ],
        )

    def restore_candidates(self, identity):
        """Restore rows of one timing context: config -> [(programs, latency, id)]."""
        result = {}
        for config, programs, latency, ledger_id in self.connection.execute(
            "SELECT config, programs, latency_us, ledger_id FROM restore_v1 "
            "WHERE identity = ?",
            (identity,),
        ):
            result.setdefault(config, []).append((programs, latency, ledger_id))
        return result

    def artifact_digests(self, programs):
        """Recorded artifact digests of the given CuTe program keys."""
        programs = list(programs)
        result = {}
        for start in range(0, len(programs), 500):
            chunk = programs[start : start + 500]
            result.update(
                self.connection.execute(
                    "SELECT program, digest FROM artifacts_v1 WHERE program IN ("
                    + ",".join("?" * len(chunk))
                    + ")",
                    chunk,
                ).fetchall()
            )
        return result

    def save_artifact_digests(self, digests):
        if digests:
            self.connection.executemany(
                "INSERT OR REPLACE INTO artifacts_v1 (program, digest) VALUES (?, ?)",
                sorted(digests.items()),
            )

    def load(self, key: str) -> RaceCheckpoint | None:
        row = self.connection.execute(
            "SELECT payload FROM races_v1 WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        payload = json.loads(row[0])
        return RaceCheckpoint(dict(payload["measurements"]), payload["champion"])

    def save(self, key: str, checkpoint: RaceCheckpoint):
        payload = json.dumps(
            {
                "measurements": sorted(checkpoint.measurements.items()),
                "champion": checkpoint.champion,
            },
            separators=(",", ":"),
            allow_nan=False,
        )
        # Concurrent identical exports may have different progress. A slower writer
        # must not replace a checkpoint containing more completed candidates.
        self.connection.execute(
            "INSERT INTO races_v1 (key, measured_count, payload) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET "
            "measured_count=excluded.measured_count, payload=excluded.payload "
            "WHERE excluded.measured_count >= races_v1.measured_count",
            (key, len(checkpoint.measurements), payload),
        )

    def delete(self, key: str):
        self.connection.execute("DELETE FROM races_v1 WHERE key = ?", (key,))

    def discovery_lock(self, key: str):
        directory = self.path.with_suffix(".discovery-locks")
        directory.mkdir(exist_ok=True)
        return FileLock(directory / (key + ".lock"))

    def load_discovery(self, key: str):
        row = self.connection.execute(
            "SELECT payload FROM discoveries_v1 WHERE key = ?", (key,)
        ).fetchone()
        return None if row is None else json.loads(row[0])

    def save_discovery(self, key: str, record):
        self.connection.execute(
            "INSERT INTO discoveries_v1 (key, payload) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET payload=excluded.payload",
            (key, json.dumps(record, separators=(",", ":"), allow_nan=False)),
        )

    def append_ledger(self, key, *, shard_index, shard_count, session, record):
        """Append one completed race record and its restore rows atomically.

        Records are never replaced. The restore high-water id advances only
        over a contiguous prefix; rows appended by writers without restore rows
        stay above it for the next backfill.
        """
        payload = json.dumps(record, separators=(",", ":"), allow_nan=False)
        connection = self.connection
        connection.execute("BEGIN IMMEDIATE")
        try:
            ledger_id = connection.execute(
                "INSERT INTO ledger_v1 "
                "(key, shard_index, shard_count, session, wall_time, payload) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    key,
                    int(shard_index),
                    int(shard_count),
                    session,
                    time.time(),
                    payload,
                ),
            ).lastrowid
            self._write_restore(ledger_id, record)
            connection.execute(
                "UPDATE restore_meta_v1 SET value = ? WHERE name = ? AND value = ?",
                (ledger_id, _HIGH_WATER, ledger_id - 1),
            )
            connection.execute("COMMIT")
        except BaseException:
            connection.execute("ROLLBACK")
            raise

    def ledger_records(self, key=None):
        """Return appended race records in insertion order."""
        query = (
            "SELECT id, key, shard_index, shard_count, session, wall_time, payload "
            "FROM ledger_v1"
        )
        parameters = ()
        if key is not None:
            query += " WHERE key = ?"
            parameters = (key,)
        rows = self.connection.execute(query + " ORDER BY id", parameters).fetchall()
        return [
            {
                "id": row[0],
                "key": row[1],
                "shard_index": row[2],
                "shard_count": row[3],
                "session": row[4],
                "wall_time": row[5],
                "record": json.loads(row[6]),
            }
            for row in rows
        ]

    def close(self):
        self.connection.close()
