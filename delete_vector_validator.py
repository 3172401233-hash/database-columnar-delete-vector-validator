"""Delete-vector state machine and query validator for a simulated columnar store.

This module is a pure in-memory model. It does NOT connect to any real
columnar database; it only simulates the metadata lifecycle of row groups,
delete vectors, snapshots, compactions and updates so that visibility and
compaction-safety rules can be validated and tested.

Core rules enforced here:

* A delete vector is always bound to a (row_group_id, version) pair.
* A query reads through the vector bound to the version pinned by its
  snapshot; using a vector whose version does not match the row group
  version is a conflict (it may read back deleted values or miss deletes).
* During compaction, rows are physically moved and re-indexed. If any
  active snapshot still pins a source row group, the merge is unsafe:
  an old index could point at a new row.
* Version rollback orphans every vector bound to a newer version.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Set, Tuple


@dataclass
class RowGroup:
    row_group_id: str
    row_count: int
    version: int = 1


@dataclass(frozen=True)
class DeleteVector:
    """Immutable delete vector bound to exactly one row-group version."""

    row_group_id: str
    version: int
    deleted: FrozenSet[int]

    def key(self) -> Tuple[str, int]:
        return (self.row_group_id, self.version)


@dataclass
class Snapshot:
    snapshot_id: str
    # row_group_id -> pinned version
    pinned: Dict[str, int]


@dataclass
class Conflict:
    kind: str                 # e.g. "stale_vector", "version_mismatch", ...
    row_group_id: str
    detail: str
    vector: Optional[DeleteVector] = None


@dataclass
class UnsafeMerge:
    target_id: str
    source_ids: List[str]
    reason: str
    blocking_snapshots: List[str] = field(default_factory=list)


@dataclass
class QueryResult:
    snapshot_id: Optional[str]
    visible_rows: Dict[str, List[int]]   # row_group_id -> visible row indices
    conflicts: List[Conflict] = field(default_factory=list)


class DeleteVectorStateMachine:
    """Applies delete / compaction / snapshot / update events and tracks
    every delete vector ever created, keyed by (row_group_id, version)."""

    def __init__(self) -> None:
        self.row_groups: Dict[str, RowGroup] = {}
        # (row_group_id, version) -> delete vector valid for that version
        self.vectors: Dict[Tuple[str, int], DeleteVector] = {}
        self.snapshots: Dict[str, Snapshot] = {}
        self.conflicts: List[Conflict] = []
        self.unsafe_merges: List[UnsafeMerge] = []
        self.duplicate_deletes: List[Tuple[str, int, int]] = []  # (rg, ver, idx)
        self.event_log: List[str] = []
        self._update_seq = itertools.count(1)

    # -- row group lifecycle ------------------------------------------------

    def add_row_group(self, row_group_id: str, row_count: int,
                      version: int = 1) -> RowGroup:
        if row_count < 0:
            raise ValueError("row_count must be >= 0")
        rg = RowGroup(row_group_id, row_count, version)
        self.row_groups[row_group_id] = rg
        self.vectors[(row_group_id, version)] = DeleteVector(
            row_group_id, version, frozenset())
        self.event_log.append(
            "add_row_group %s rows=%d version=%d"
            % (row_group_id, row_count, version))
        return rg

    def _require_group(self, row_group_id: str) -> RowGroup:
        try:
            return self.row_groups[row_group_id]
        except KeyError:
            raise KeyError("unknown row group: %s" % row_group_id)

    def current_vector(self, row_group_id: str) -> DeleteVector:
        rg = self._require_group(row_group_id)
        return self.vectors[(row_group_id, rg.version)]

    # -- deletes --------------------------------------------------------------

    def apply_delete(self, row_group_id: str, indices,
                     base_version: Optional[int] = None) -> Optional[DeleteVector]:
        """Apply a delete against the current row-group version.

        If ``base_version`` is supplied it must equal the row group's current
        version; otherwise the delete was issued against a stale vector and is
        rejected as a conflict (this is the "old vector deletes a new row"
        failure mode).
        """
        rg = self._require_group(row_group_id)
        if base_version is not None and base_version != rg.version:
            vector = self.vectors.get((row_group_id, base_version))
            self.conflicts.append(Conflict(
                kind="stale_vector",
                row_group_id=row_group_id,
                detail=("delete issued against version %d but row group is "
                        "at version %d; applying it could delete the wrong "
                        "rows" % (base_version, rg.version)),
                vector=vector))
            self.event_log.append(
                "reject_delete %s base_version=%s current=%d"
                % (row_group_id, base_version, rg.version))
            return None

        current = self.vectors[(row_group_id, rg.version)]
        deleted: Set[int] = set(current.deleted)
        for idx in indices:
            if idx < 0 or idx >= rg.row_count:
                self.conflicts.append(Conflict(
                    kind="index_out_of_range",
                    row_group_id=row_group_id,
                    detail="row index %d outside [0, %d)" % (idx, rg.row_count),
                    vector=current))
                continue
            if idx in deleted:
                # Duplicate delete: idempotent, recorded but not an error.
                self.duplicate_deletes.append((row_group_id, rg.version, idx))
                continue
            deleted.add(idx)

        if deleted == set(current.deleted):
            # Nothing new was deleted; the version chain is untouched.
            self.event_log.append(
                "delete_noop %s version=%d indices=%s"
                % (row_group_id, rg.version, sorted(indices)))
            return current

        # A delete that adds rows commits a new row-group version; the new
        # delete vector is bound to that version, the old vector stays
        # immutable for snapshots that still pin the old version.
        rg.version += 1
        vector = DeleteVector(row_group_id, rg.version, frozenset(deleted))
        self.vectors[(row_group_id, rg.version)] = vector
        self.event_log.append(
            "delete %s new_version=%d indices=%s"
            % (row_group_id, rg.version, sorted(indices)))
        return vector

    # -- updates --------------------------------------------------------------

    def apply_update(self, row_group_id: str, index: int) -> Optional[int]:
        """Model an update as delete-of-old-row + append-of-new-row.

        Returns the index of the appended replacement row, or None if the
        delete half was rejected.
        """
        rg = self._require_group(row_group_id)
        if index < 0 or index >= rg.row_count:
            self.conflicts.append(Conflict(
                kind="index_out_of_range",
                row_group_id=row_group_id,
                detail="update index %d outside [0, %d)" % (index, rg.row_count)))
            return None
        if index in self.current_vector(row_group_id).deleted:
            self.conflicts.append(Conflict(
                kind="update_of_deleted_row",
                row_group_id=row_group_id,
                detail="row %d is already deleted" % index))
            return None
        self.apply_delete(row_group_id, [index])
        new_index = rg.row_count
        rg.row_count += 1
        self.event_log.append(
            "update %s old_index=%d new_index=%d seq=%d"
            % (row_group_id, index, new_index, next(self._update_seq)))
        return new_index

    # -- snapshots ------------------------------------------------------------

    def take_snapshot(self, snapshot_id: str) -> Snapshot:
        snap = Snapshot(snapshot_id, {
            rg_id: rg.version for rg_id, rg in self.row_groups.items()})
        self.snapshots[snapshot_id] = snap
        self.event_log.append("snapshot %s pinned=%s" % (snapshot_id, snap.pinned))
        return snap

    def release_snapshot(self, snapshot_id: str) -> None:
        self.snapshots.pop(snapshot_id, None)
        self.event_log.append("release_snapshot %s" % snapshot_id)

    # -- compaction -----------------------------------------------------------

    def compact(self, target_id: str, source_ids) -> Optional[RowGroup]:
        """Merge source row groups into a new row group.

        Deleted rows are dropped; surviving rows are packed in source order
        and receive new contiguous indices. The merge is recorded as unsafe
        if any active snapshot still pins a source row group: queries on that
        snapshot would resolve old indices against the new layout and could
        read back deleted values or point at the wrong (new) rows.
        """
        sources = [self._require_group(s) for s in source_ids]
        blocking = sorted(
            snap_id for snap_id, snap in self.snapshots.items()
            if any(s in snap.pinned for s in source_ids))

        survivors: List[int] = []
        for rg in sources:
            vector = self.vectors[(rg.row_group_id, rg.version)]
            survivors.extend(
                idx for idx in range(rg.row_count) if idx not in vector.deleted)

        if blocking:
            self.unsafe_merges.append(UnsafeMerge(
                target_id=target_id,
                source_ids=list(source_ids),
                reason=("active snapshot(s) still pin source row group "
                        "version(s); old delete-vector indices would point "
                        "at relocated rows"),
                blocking_snapshots=blocking))

        target = RowGroup(target_id, len(survivors), version=1)
        self.row_groups[target_id] = target
        self.vectors[(target_id, 1)] = DeleteVector(target_id, 1, frozenset())
        for rg in sources:
            del self.row_groups[rg.row_group_id]
        self.event_log.append(
            "compact %s <- %s survivors=%d unsafe=%s"
            % (target_id, list(source_ids), len(survivors), bool(blocking)))
        return target

    def safe_compaction_range(self) -> List[str]:
        """Row groups that may be compacted right now: not pinned by any
        active snapshot."""
        pinned = set()
        for snap in self.snapshots.values():
            pinned.update(snap.pinned)
        return sorted(rg_id for rg_id in self.row_groups if rg_id not in pinned)

    # -- version rollback -----------------------------------------------------

    def rollback(self, row_group_id: str, to_version: int) -> None:
        """Roll a row group back to an earlier version.

        Every delete vector bound to a newer version becomes orphaned: any
        query still holding it is now reading a vector that does not match
        the row-group version, which is reported as a conflict.
        """
        rg = self._require_group(row_group_id)
        if to_version >= rg.version:
            raise ValueError("rollback target must be an older version")
        if (row_group_id, to_version) not in self.vectors:
            raise ValueError("no delete vector recorded for version %d"
                             % to_version)
        orphaned = [v for (rg_id, ver), v in self.vectors.items()
                    if rg_id == row_group_id and ver > to_version]
        for vector in orphaned:
            self.conflicts.append(Conflict(
                kind="orphaned_by_rollback",
                row_group_id=row_group_id,
                detail=("vector bound to version %d orphaned by rollback to "
                        "version %d" % (vector.version, to_version)),
                vector=vector))
        rg.version = to_version
        self.event_log.append(
            "rollback %s to version=%d orphaned=%d"
            % (row_group_id, to_version, len(orphaned)))


class QueryValidator:
    """Computes visible rows for queries and validates them against the
    delete-vector state machine."""

    def __init__(self, state: DeleteVectorStateMachine) -> None:
        self.state = state

    def visible_rows(self, snapshot_id: Optional[str] = None,
                     row_group_ids=None) -> QueryResult:
        """Compute the visible (non-deleted) row indices per row group.

        With a snapshot, each row group is read at the version pinned by the
        snapshot; without one, the current version is used. A pinned version
        whose row group has since been compacted away, or whose delete vector
        is missing, is reported as a conflict instead of silently reading
        through a mismatched vector.
        """
        state = self.state
        result = QueryResult(snapshot_id=snapshot_id, visible_rows={})
        pinned: Dict[str, int] = {}
        if snapshot_id is not None:
            snap = state.snapshots.get(snapshot_id)
            if snap is None:
                result.conflicts.append(Conflict(
                    kind="unknown_snapshot",
                    row_group_id="",
                    detail="snapshot %s does not exist" % snapshot_id))
                return result
            pinned = snap.pinned

        ids = list(row_group_ids) if row_group_ids is not None else (
            sorted(pinned) if snapshot_id is not None
            else sorted(state.row_groups))

        for rg_id in ids:
            version = pinned.get(rg_id)
            rg = state.row_groups.get(rg_id)
            if rg is None:
                if snapshot_id is not None and rg_id in pinned:
                    result.conflicts.append(Conflict(
                        kind="compacted_away",
                        row_group_id=rg_id,
                        detail=("snapshot pins version %d but the row group "
                                "was compacted; reading old indices now "
                                "would hit relocated rows" % version)))
                continue
            if version is None:
                version = rg.version
            vector = state.vectors.get((rg_id, version))
            if vector is None:
                result.conflicts.append(Conflict(
                    kind="missing_vector",
                    row_group_id=rg_id,
                    detail="no delete vector bound to version %d" % version))
                continue
            if rg.version != version and snapshot_id is None:
                result.conflicts.append(Conflict(
                    kind="version_mismatch",
                    row_group_id=rg_id,
                    detail=("vector bound to version %d but row group is at "
                            "version %d" % (version, rg.version)),
                    vector=vector))
            result.visible_rows[rg_id] = [
                idx for idx in range(rg.row_count)
                if idx not in vector.deleted]
        return result

    def validate_merge(self, target_id: str, source_ids) -> List[UnsafeMerge]:
        """Dry-run merge safety check without mutating state."""
        blocking = sorted(
            snap_id for snap_id, snap in self.state.snapshots.items()
            if any(s in snap.pinned for s in source_ids))
        if not blocking:
            return []
        return [UnsafeMerge(
            target_id=target_id,
            source_ids=list(source_ids),
            reason="active snapshot(s) pin source row group version(s)",
            blocking_snapshots=blocking)]

    def report(self) -> dict:
        return {
            "conflicting_vectors": list(self.state.conflicts),
            "unsafe_merges": list(self.state.unsafe_merges),
            "duplicate_deletes": list(self.state.duplicate_deletes),
            "safe_compaction_range": self.state.safe_compaction_range(),
        }
