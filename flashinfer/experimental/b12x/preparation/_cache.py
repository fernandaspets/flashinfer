"""Versioned tuning decisions indexed by candidate program identities."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path

import _flashinfer_filelock as filelock

from .types import FrozenMapping


def _json(value):
    if isinstance(value, FrozenMapping):
        value = value.to_dict()
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def cache_identity(
    namespace: Mapping[str, object], device_ordinal: int, *, cache_policy: str = "cold"
):
    import torch

    if cache_policy not in ("cold", "warm"):
        raise ValueError("cache_policy must be cold or warm")
    raw_version = os.environ.get("B12X_TUNING_CACHE_VERSION", "1")
    try:
        version = int(raw_version)
    except ValueError:
        raise ValueError(
            "B12X_TUNING_CACHE_VERSION must be a positive integer"
        ) from None
    if version <= 0:
        raise ValueError("B12X_TUNING_CACHE_VERSION must be a positive integer")
    with torch.cuda.device(device_ordinal):
        name = torch.cuda.get_device_name(device_ordinal).strip()
        if not name:
            raise RuntimeError("CUDA device name is unavailable")
        properties = torch.cuda.get_device_properties(device_ordinal)
        # Key on the silicon, not the product label. One part ships under
        # several names (for example RTX PRO 6000 Blackwell "Workstation
        # Edition" and "Max-Q Workstation Edition"), so a tensor-parallel group
        # that mixes those labels would otherwise fail reconcile() across ranks
        # even though every rank can reuse the same decisions. Reported total
        # memory is excluded for the same reason: those two labels report it
        # several MiB apart. The name is still read above so an unusable device
        # fails closed.
        return {
            "schema_version": 23,
            "tuning_cache_version": version,
            "measurement": "stream_gated_events_v3"
            if cache_policy == "cold"
            else "stream_gated_events_v3_warm",
            "namespace": dict(namespace),
            "compute_capability": [int(properties.major), int(properties.minor)],
            "sm_count": int(properties.multi_processor_count),
        }


class SelectionCache:
    """Locked reload/merge/atomic publication prevents concurrent lost updates."""

    def __init__(
        self,
        root: str | Path,
        identity: Mapping[str, object],
        *,
        selection_checkpoint: str | None = None,
    ):
        strict_identity = json.loads(_json(identity))
        if strict_identity.get("schema_version") != 23:
            raise ValueError("preparation selection cache requires schema 23")
        version = strict_identity.get("tuning_cache_version")
        if type(version) is not int or version <= 0:
            raise ValueError("selection cache requires a positive tuning_cache_version")
        strict_path = Path(root) / f"{digest(strict_identity)}.json"
        self.agreement_identity = strict_identity
        file_namespace = dict(strict_identity.get("namespace") or {})
        self._shared_checkpoint = False
        if selection_checkpoint is not None:
            # A shared file does not authorize ranks in mismatched sessions
            # to prepare together. Keep both checkpoints in the handshake,
            # while partial timings stay under the strict run namespace.
            self.agreement_identity = {
                **strict_identity,
                "selection_checkpoint": selection_checkpoint,
            }
            file_namespace["checkpoint"] = selection_checkpoint
            self.identity = {**strict_identity, "namespace": file_namespace}
            self.path = Path(root) / f"{digest(self.identity)}.json"
            self.progress_path = strict_path.with_suffix(".progress.sqlite3")
        elif "checkpoint" in file_namespace and "workload_schema" in file_namespace:
            # Recipe flags are folded into the caller's opaque checkpoint digest
            # for forward caches and exported cores, while individual kernel
            # choice keys already carry query, program, dependency and protocol
            # identity. Partitioning the selection file by silicon, measurement
            # policy and workload/numerical contract lets recipe edits reuse
            # unchanged kernel choices automatically.
            file_namespace.pop("checkpoint")
            self._shared_checkpoint = True
            self.identity = {**strict_identity, "namespace": file_namespace}
            self.path = Path(root) / f"{digest(self.identity)}.json"
            self.progress_path = self.path.with_suffix(".progress.sqlite3")
        else:
            self.identity = (
                {**strict_identity, "namespace": file_namespace}
                if "namespace" in strict_identity
                else strict_identity
            )
            self.path = strict_path
            self.progress_path = self.path.with_suffix(".progress.sqlite3")
        self._content_sha256 = None
        self._records_len_at_digest = 0
        self._own_records = self._read()
        self._donor_records, self.donor_progress_paths = self._read_donors()
        if self._donor_records:
            self._content_sha256 = None
            self._records_len_at_digest = 0
        self.records = {**self._donor_records, **self._own_records}
        self._agreed_records = None
        self._pending = {}
        # Deferred saves accumulate in memory and reach the file in one locked
        # merge per flush instead of one per record.
        self.deferred = False

    def _read(self):
        if not self.path.exists():
            self._content_sha256 = hashlib.sha256(
                _json({"identity": self.identity, "records": {}}).encode("utf-8")
            ).hexdigest()
            self._records_len_at_digest = 0
            return {}
        raw = self.path.read_bytes()
        content_sha256 = hashlib.sha256(raw).hexdigest()
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict) or set(payload) != {"identity", "records"}:
            raise ValueError("invalid preparation selection cache")
        if payload["identity"] != self.identity:
            raise ValueError("selection identity differs from its cache key")
        records = payload["records"]
        self._content_sha256 = content_sha256
        self._records_len_at_digest = len(records)
        return records

    def snapshot_digest(self) -> dict[str, object]:
        """Return a compact content digest for cross-rank cache sync skip."""
        records = self.records if self._agreed_records is None else self._agreed_records
        if (
            self._agreed_records is None
            and self._content_sha256 is not None
            and not self._pending
            and len(records) == self._records_len_at_digest
        ):
            content_sha256 = self._content_sha256
        else:
            content_sha256 = hashlib.sha256(
                _json({"identity": self.identity, "records": records}).encode("utf-8")
            ).hexdigest()
            if self._agreed_records is None and not self._pending:
                self._content_sha256 = content_sha256
                self._records_len_at_digest = len(records)
        return {
            "version": 1,
            "sha256": content_sha256,
            "record_count": len(records),
        }

    def reconcile_if_matching_digests(self, snapshots) -> bool:
        """Skip full JSON reconciliation when every rank already sees identical records."""
        if not snapshots:
            return False
        local_digest = self.snapshot_digest()
        for snapshot in snapshots:
            if snapshot.identity.to_dict() != self.agreement_identity:
                raise ValueError("tuning cache identities differ across ranks")
        if any(snapshot.digest is None for snapshot in snapshots):
            return False
        first = snapshots[0].digest
        if any(
            snapshot.digest.get("version") != local_digest["version"]
            or snapshot.digest.get("sha256") != local_digest["sha256"]
            or snapshot.digest.get("record_count") != local_digest["record_count"]
            or snapshot.digest.get("sha256") != first.get("sha256")
            for snapshot in snapshots
        ):
            return False
        source = self.records if self._agreed_records is None else self._agreed_records
        self._agreed_records = dict(source)
        return True

    def _read_donors(self):
        """Read-only hydration from compatible checkpoint-partitioned sibling files."""
        if not self._shared_checkpoint or not self.path.parent.is_dir():
            return {}, ()
        expected_ns = {
            k: v for k, v in self.identity["namespace"].items() if k != "checkpoint"
        }
        donor_records = {}
        donor_progress = []
        matched = []
        for candidate in self.path.parent.glob("*.json"):
            if candidate == self.path or not candidate.is_file():
                continue
            stem = candidate.stem
            if len(stem) != 64 or any(c not in "0123456789abcdef" for c in stem):
                continue
            try:
                mtime = candidate.stat().st_mtime_ns
                payload = json.loads(candidate.read_text())
            except (OSError, ValueError):
                continue
            if not isinstance(payload, dict) or set(payload) != {"identity", "records"}:
                continue
            sib_id = payload["identity"]
            sib_records = payload["records"]
            if not isinstance(sib_id, dict) or not isinstance(sib_records, dict):
                continue
            if any(
                sib_id.get(field) != self.identity.get(field)
                for field in (
                    "schema_version",
                    "tuning_cache_version",
                    "measurement",
                    "compute_capability",
                    "sm_count",
                )
            ):
                continue
            sib_ns = sib_id.get("namespace")
            if not isinstance(sib_ns, dict) or "checkpoint" not in sib_ns:
                continue
            if {k: v for k, v in sib_ns.items() if k != "checkpoint"} != expected_ns:
                continue
            matched.append((mtime, stem, candidate, sib_records))
        # Load oldest donors first so newer donor records win on collision, while
        # checking newest donor progress databases first.
        matched.sort(key=lambda item: (item[0], item[1]))
        for _, _, _, sib_records in matched:
            for key, record in sib_records.items():
                if key not in self._own_records:
                    donor_records[key] = record
        for _, _, candidate, _ in reversed(matched):
            progress = candidate.with_suffix(".progress.sqlite3")
            if progress.is_file() and progress != self.progress_path:
                donor_progress.append(progress)
        return donor_records, tuple(donor_progress)

    def has_own(self, key) -> bool:
        return key in self._own_records

    def get(self, key):
        records = self.records if self._agreed_records is None else self._agreed_records
        record = records.get(key)
        return None if record is None else FrozenMapping(record)

    def reconcile(self, snapshots):
        """Use the first completed record in rank order for this session.

        Executable artifacts remain local. Only selection metadata is shared;
        preparation still compiles and primes each selected configuration locally.
        """
        agreed = {}
        for snapshot in snapshots:
            if snapshot.identity.to_dict() != self.agreement_identity:
                raise ValueError("tuning cache identities differ across ranks")
            records = snapshot.records.to_dict()
            for key, record in records.items():
                agreed.setdefault(key, record)
        self._agreed_records = agreed

    def set_agreed_records(self, records: Mapping[str, object]) -> None:
        """Install pre-reconciled selection records for cross-rank agreement."""
        self._agreed_records = dict(records)

    def flush(self):
        """Merge pending records into the file under its lock."""
        if not self._pending:
            return
        pending, self._pending = self._pending, {}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.with_suffix(".lock").open("a") as lock:
                filelock.lock(lock.fileno())
                records = self._read()
                records.update(pending)
                encoded = _json({"identity": self.identity, "records": records}).encode(
                    "utf-8"
                )
                content_sha256 = hashlib.sha256(encoded).hexdigest()
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(
                        mode="wb",
                        dir=self.path.parent,
                        suffix=".tmp",
                        delete=False,
                    ) as stream:
                        temporary = stream.name
                        stream.write(encoded)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temporary, self.path)
                finally:
                    if temporary is not None and os.path.exists(temporary):
                        os.unlink(temporary)
                self._own_records = records
                self.records = {**self._donor_records, **records}
                if self._donor_records:
                    self._content_sha256 = None
                    self._records_len_at_digest = 0
                else:
                    self._content_sha256 = content_sha256
                    self._records_len_at_digest = len(records)
        except BaseException:
            pending.update(self._pending)
            self._pending = pending
            raise

    def save(self, key, *, assignment, config, coverage, programs):
        """Record a completed selection; it reaches the file at the next flush."""
        record = {
            "assignment": FrozenMapping(assignment).to_dict(),
            "config": FrozenMapping(config).to_dict(),
            "coverage": dict(coverage),
            "programs": [
                list(item)
                for item in sorted(
                    {(program.dialect, program.key) for program in programs}
                )
            ],
        }
        update = {key: record}
        self._own_records.update(update)
        self.records.update(update)
        if self._agreed_records is not None:
            self._agreed_records.update(update)
        self._pending.update(update)
        self._content_sha256 = None
        if not self.deferred or len(self._pending) >= 64:
            self.flush()
