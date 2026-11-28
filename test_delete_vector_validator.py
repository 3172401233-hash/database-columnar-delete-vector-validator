"""Unit tests for the delete-vector state machine and query validator.

Run with:  python -m unittest
Compatible with Python 3.8.2 (no third-party dependencies).
"""

import unittest

from delete_vector_validator import (
    DeleteVectorStateMachine,
    QueryValidator,
)


def make_state():
    state = DeleteVectorStateMachine()
    state.add_row_group("rg1", 5)
    state.add_row_group("rg2", 4)
    return state, QueryValidator(state)


class TestVisibility(unittest.TestCase):
    def test_visible_rows_without_deletes(self):
        state, validator = make_state()
        result = validator.visible_rows()
        self.assertEqual(result.visible_rows["rg1"], [0, 1, 2, 3, 4])
        self.assertEqual(result.visible_rows["rg2"], [0, 1, 2, 3])
        self.assertEqual(result.conflicts, [])

    def test_delete_hides_rows_and_bumps_version(self):
        state, validator = make_state()
        vector = state.apply_delete("rg1", [1, 3])
        self.assertEqual(vector.version, 2)
        self.assertEqual(vector.deleted, frozenset({1, 3}))
        result = validator.visible_rows(row_group_ids=["rg1"])
        self.assertEqual(result.visible_rows["rg1"], [0, 2, 4])

    def test_delete_vector_bound_to_row_group_version(self):
        state, _ = make_state()
        v1 = state.apply_delete("rg1", [0])
        v2 = state.apply_delete("rg1", [2])
        self.assertEqual((v1.row_group_id, v1.version), ("rg1", 2))
        self.assertEqual((v2.row_group_id, v2.version), ("rg1", 3))
        # Old vector stays immutable for snapshots pinned to version 2.
        self.assertEqual(state.vectors[("rg1", 2)].deleted, frozenset({0}))
        self.assertEqual(state.vectors[("rg1", 3)].deleted, frozenset({0, 2}))

    def test_snapshot_reads_pinned_version(self):
        state, validator = make_state()
        state.apply_delete("rg1", [1])
        state.take_snapshot("snap1")          # pins rg1 @ version 2
        state.apply_delete("rg1", [2])        # rg1 now at version 3
        result = validator.visible_rows(snapshot_id="snap1",
                                        row_group_ids=["rg1"])
        # Snapshot still sees the row deleted after it was taken.
        self.assertEqual(result.visible_rows["rg1"], [0, 2, 3, 4])
        current = validator.visible_rows(row_group_ids=["rg1"])
        self.assertEqual(current.visible_rows["rg1"], [0, 3, 4])

    def test_update_is_delete_plus_append(self):
        state, validator = make_state()
        new_index = state.apply_update("rg1", 2)
        self.assertEqual(new_index, 5)
        result = validator.visible_rows(row_group_ids=["rg1"])
        self.assertEqual(result.visible_rows["rg1"], [0, 1, 3, 4, 5])

    def test_update_of_deleted_row_rejected(self):
        state, _ = make_state()
        state.apply_delete("rg1", [1])
        self.assertIsNone(state.apply_update("rg1", 1))
        kinds = [c.kind for c in state.conflicts]
        self.assertIn("update_of_deleted_row", kinds)


class TestDuplicateDeletes(unittest.TestCase):
    def test_duplicate_delete_is_idempotent(self):
        state, validator = make_state()
        state.apply_delete("rg1", [1])
        version_after_first = state.row_groups["rg1"].version
        state.apply_delete("rg1", [1])        # duplicate
        state.apply_delete("rg1", [1, 1, 1])  # more duplicates
        self.assertEqual(state.row_groups["rg1"].version, version_after_first)
        self.assertEqual(len(state.duplicate_deletes), 4)
        result = validator.visible_rows(row_group_ids=["rg1"])
        self.assertEqual(result.visible_rows["rg1"], [0, 2, 3, 4])
        self.assertEqual(result.conflicts, [])

    def test_out_of_range_delete_recorded_as_conflict(self):
        state, _ = make_state()
        state.apply_delete("rg1", [9])
        kinds = [c.kind for c in state.conflicts]
        self.assertIn("index_out_of_range", kinds)


class TestStaleVectors(unittest.TestCase):
    def test_delete_with_stale_base_version_rejected(self):
        state, validator = make_state()
        state.apply_delete("rg1", [0])        # rg1 -> version 2
        rejected = state.apply_delete("rg1", [1], base_version=1)
        self.assertIsNone(rejected)
        stale = [c for c in state.conflicts if c.kind == "stale_vector"]
        self.assertEqual(len(stale), 1)
        # Row 1 must NOT have been deleted by the stale delete.
        result = validator.visible_rows(row_group_ids=["rg1"])
        self.assertEqual(result.visible_rows["rg1"], [1, 2, 3, 4])

    def test_unknown_snapshot_reported(self):
        _, validator = make_state()
        result = validator.visible_rows(snapshot_id="nope")
        self.assertEqual([c.kind for c in result.conflicts],
                         ["unknown_snapshot"])


class TestCompactionRace(unittest.TestCase):
    def test_compaction_with_active_snapshot_is_unsafe(self):
        state, validator = make_state()
        state.apply_delete("rg1", [1])
        state.take_snapshot("snap1")          # query in flight pins rg1
        target = state.compact("rg3", ["rg1", "rg2"])
        # rg1 had 5 rows, 1 deleted -> 4 survivors; rg2 intact -> 4.
        self.assertEqual(target.row_count, 8)
        self.assertEqual(len(state.unsafe_merges), 1)
        merge = state.unsafe_merges[0]
        self.assertEqual(merge.blocking_snapshots, ["snap1"])
        self.assertEqual(merge.source_ids, ["rg1", "rg2"])

    def test_query_on_snapshot_after_unsafe_compaction_conflicts(self):
        state, validator = make_state()
        state.apply_delete("rg1", [0])
        state.take_snapshot("snap1")
        state.compact("rg3", ["rg1", "rg2"])
        result = validator.visible_rows(snapshot_id="snap1")
        kinds = {c.kind for c in result.conflicts}
        # Old indices would now point at relocated rows: must be flagged,
        # never silently resolved against the new layout.
        self.assertIn("compacted_away", kinds)
        self.assertNotIn("rg1", result.visible_rows)

    def test_compaction_without_snapshots_is_safe(self):
        state, validator = make_state()
        state.apply_delete("rg1", [0, 4])
        state.apply_delete("rg2", [2])
        target = state.compact("rg3", ["rg1", "rg2"])
        self.assertEqual(state.unsafe_merges, [])
        self.assertEqual(target.row_count, 3 + 3)
        result = validator.visible_rows(row_group_ids=["rg3"])
        self.assertEqual(result.visible_rows["rg3"], [0, 1, 2, 3, 4, 5])

    def test_safe_compaction_range_excludes_pinned_groups(self):
        state, _ = make_state()
        state.add_row_group("rg3", 2)
        state.take_snapshot("snap1")          # pins rg1, rg2, rg3
        self.assertEqual(state.safe_compaction_range(), [])
        state.release_snapshot("snap1")
        self.assertEqual(state.safe_compaction_range(),
                         ["rg1", "rg2", "rg3"])

    def test_validate_merge_dry_run(self):
        state, validator = make_state()
        state.take_snapshot("snap1")
        problems = validator.validate_merge("rgX", ["rg1"])
        self.assertEqual(len(problems), 1)
        self.assertEqual(problems[0].blocking_snapshots, ["snap1"])
        # Dry run must not mutate state.
        self.assertIn("rg1", state.row_groups)
        self.assertEqual(state.unsafe_merges, [])


class TestVersionRollback(unittest.TestCase):
    def test_rollback_orphans_newer_vectors(self):
        state, validator = make_state()
        state.apply_delete("rg1", [0])        # version 2
        state.apply_delete("rg1", [1])        # version 3
        state.rollback("rg1", 1)
        self.assertEqual(state.row_groups["rg1"].version, 1)
        orphaned = [c for c in state.conflicts
                    if c.kind == "orphaned_by_rollback"]
        self.assertEqual(len(orphaned), 2)
        self.assertEqual({c.vector.version for c in orphaned}, {2, 3})
        # After rollback the visible set is the pre-delete one again.
        result = validator.visible_rows(row_group_ids=["rg1"])
        self.assertEqual(result.visible_rows["rg1"], [0, 1, 2, 3, 4])

    def test_rollback_to_unknown_version_fails(self):
        state, _ = make_state()
        state.apply_delete("rg1", [0])
        with self.assertRaises(ValueError):
            state.rollback("rg1", 7)
        with self.assertRaises(ValueError):
            state.rollback("rg1", 2)          # not older than current


class TestReport(unittest.TestCase):
    def test_report_aggregates_everything(self):
        state, validator = make_state()
        state.apply_delete("rg1", [1])
        state.apply_delete("rg1", [1])        # duplicate
        state.take_snapshot("snap1")
        state.compact("rg3", ["rg1", "rg2"])  # unsafe merge
        report = validator.report()
        self.assertEqual(len(report["unsafe_merges"]), 1)
        self.assertEqual(len(report["duplicate_deletes"]), 1)
        self.assertEqual(report["safe_compaction_range"], ["rg3"])
        self.assertIsInstance(report["conflicting_vectors"], list)


if __name__ == "__main__":
    unittest.main()
