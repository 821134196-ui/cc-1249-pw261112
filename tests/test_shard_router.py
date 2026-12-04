"""Shard and router unit tests: versioning, CAS, epochs, crash recovery."""

import unittest

from kvmerge import (APPLIED, JOURNALED, UNKNOWN, LOCKED, OK, STALE,
                     Router, RoutingEntry, RoutingFault, Shard)


class ShardTest(unittest.TestCase):
    def setUp(self):
        self.shard = Shard("B")

    def test_unconditional_newer_write_wins_stale_is_rejected(self):
        self.assertEqual(self.shard.put("k", "v1", 1)[0], OK)
        self.assertEqual(self.shard.put("k", "v2", 2)[0], OK)
        self.assertEqual(self.shard.read("k").value, "v2")
        status, kv = self.shard.put("k", "old", 2)   # equal -> stale
        self.assertEqual(status, STALE)
        self.assertEqual(kv.value, "v2")

    def test_cas_absent_and_matching(self):
        self.assertEqual(self.shard.put("k", "v1", 1, expect_cts=None)[0], OK)
        self.assertEqual(self.shard.put("k", "x", 2, expect_cts=None)[0],
                         "conflict")
        self.assertEqual(self.shard.put("k", "v2", 2, expect_cts=1)[0], OK)
        self.assertEqual(self.shard.put("k", "v3", 3, expect_cts=1)[0],
                         "conflict")

    def test_snapshot_isolation_from_later_writes(self):
        self.shard.put("k", "v1", 1)
        snap = self.shard.snapshot(epoch=0)
        self.shard.put("k", "v2", 2)
        self.assertEqual(snap.read("k").value, "v1")

    def test_prepare_conflict_leaves_no_locks(self):
        self.shard.put("k1", "a", 1)
        self.shard.put("k2", "b", 2)
        status, key = self.shard.prepare(
            "tx", [("k1", "x", 1), ("k2", "y", 99)])
        self.assertEqual((status, key), ("conflict", "k2"))
        # k1 was validated before k2 failed but must not stay locked.
        self.assertEqual(self.shard.put("k1", "z", 3)[0], OK)

    def test_second_transaction_is_locked_out(self):
        self.assertEqual(self.shard.prepare("tx1", [("k", "x", None)])[0], OK)
        self.assertEqual(self.shard.prepare("tx2", [("k", "y", None)])[0],
                         LOCKED)
        self.shard.commit_staged("tx1", 5)
        # tx1 wrote k with cts=5, so an absent-key CAS now conflicts.
        self.assertEqual(self.shard.prepare("tx2", [("k", "y", None)])[0],
                         "conflict")
        self.assertEqual(
            self.shard.prepare("tx2", [("k", "y", 5)])[0], OK)

    def test_changes_since_is_suffix_of_log(self):
        for i, key in enumerate(["a", "b", "a", "c"]):
            self.shard.put(key, i, i + 1)
        tail = self.shard.changes_since(2)
        self.assertEqual([r.key for r in tail], ["a", "c"])


class RouterTest(unittest.TestCase):
    def make(self):
        return Router([("a", "m", "A"), ("m", "z", "B")])

    def test_owner_before_and_after_epoch(self):
        r = self.make()
        self.assertEqual(r.owner("p"), "B")
        self.assertEqual(r.owner("c"), "A")
        r.append(RoutingEntry(1, "p", "z", "B", "A", "m1"))
        self.assertEqual(r.owner("p"), "A")
        self.assertEqual(r.owner_at("p", 0), "B")   # pinned old view
        self.assertEqual(r.owner("n"), "B")          # outside moved range

    def test_did_change_take_effect_after_journal_fault(self):
        r = self.make()
        with self.assertRaises(RoutingFault):
            r.append(RoutingEntry(1, "p", "z", "B", "A", "m1"),
                     fault="after_journal")
        self.assertEqual(r.epoch_status(1), JOURNALED)
        self.assertFalse(r.did_change_take_effect(1))
        self.assertEqual(r.recover(), r.journal())
        self.assertEqual(r.epoch_status(1), APPLIED)
        self.assertTrue(r.did_change_take_effect(1))
        self.assertEqual(r.owner("p"), "A")

    def test_before_journal_fault_leaves_change_unknown(self):
        r = self.make()
        with self.assertRaises(RoutingFault):
            r.append(RoutingEntry(1, "p", "z", "B", "A", "m1"),
                     fault="before_journal")
        self.assertEqual(r.epoch_status(1), UNKNOWN)
        self.assertFalse(r.did_change_take_effect(1))
        self.assertEqual(r.recover(), [])          # nothing to replay
        self.assertEqual(r.owner("p"), "B")        # still old route

    def test_after_apply_fault_reports_effect(self):
        r = self.make()
        with self.assertRaises(RoutingFault):
            r.append(RoutingEntry(1, "p", "z", "B", "A", "m1"),
                     fault="after_apply")
        self.assertTrue(r.did_change_take_effect(1))
        self.assertEqual(r.owner("p"), "A")

    def test_non_contiguous_epoch_rejected(self):
        r = self.make()
        with self.assertRaises(ValueError):
            r.append(RoutingEntry(5, "p", "z", "B", "A", "m1"))

    def test_cts_monotonic(self):
        r = self.make()
        seq = [r.next_cts() for _ in range(5)]
        self.assertEqual(seq, [1, 2, 3, 4, 5])


if __name__ == "__main__":
    unittest.main()
