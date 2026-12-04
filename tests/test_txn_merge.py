"""Integration tests: long transactions, point updates, cutover faults, 2PC gate."""

import unittest

from kvmerge import (APPLIED, COMPLETE, CUTOVER_PENDING, JOURNALED, OK, UNSET,
                     Merger, Router, RoutingFault, Shard, Transaction,
                     TxnConflict, recover_decision)


def cluster(key_lo="m", key_hi="z"):
    router = Router([("a", key_lo, "A"), (key_lo, key_hi, "B")],
                    shard_ids={"A", "B"})
    shards = {"A": Shard("A"), "B": Shard("B")}
    return router, shards


def merger_for(router, shards, merge_id="m1", key_lo="m", key_hi="z"):
    return Merger(merge_id, router, shards["B"], shards["A"], key_lo, key_hi)


class LongTransactionTest(unittest.TestCase):
    def test_txn_reads_old_view_and_writes_after_cutover(self):
        router, shards = cluster()
        m = merger_for(router, shards)
        shards["B"].put("n", 10, router.next_cts())         # cts 1

        txn = Transaction(router, shards, "long")
        seen = txn.read("n")
        self.assertEqual(seen.version.value, 10)
        self.assertEqual(seen.shard_id, "B")
        txn.set_if_unchanged("n", 11)                       # expects cts 1

        m.copy_pass()
        m.cutover()                                         # dest now owner
        self.assertEqual(router.owner("n"), "A")

        cts = txn.commit()                                  # pinned epoch 0
        self.assertEqual(shards["B"].read("n").value, 11)   # written on old route
        self.assertEqual(shards["B"].read("n").cts, cts)

        m.pin("long")
        m.tail_drain()
        ok, blockers = m.try_complete()
        self.assertFalse(ok)
        self.assertTrue(any("long" in b for b in blockers))

        m.unpin("long")
        m.tail_drain()
        self.assertTrue(m.try_complete()[0])
        self.assertEqual(shards["A"].read("n").value, 11)   # replicated

    def test_cas_loses_when_written_between_read_and_commit(self):
        router, shards = cluster()
        m = merger_for(router, shards)
        shards["B"].put("n", 1, router.next_cts())          # cts 1

        txn = Transaction(router, shards, "cas")
        txn.set_if_unchanged("n", 2)                        # expects cts 1
        status, _ = m.point_update("n", 99)                 # cts 2, concurrent
        self.assertEqual(status, OK)

        with self.assertRaises(TxnConflict):
            txn.commit()
        self.assertEqual(shards["B"].read("n").value, 99)   # nothing applied

    def test_cross_shard_txn_routes_each_key_to_its_owner(self):
        router, shards = cluster()
        shards["A"].put("c", "a0", router.next_cts())
        shards["B"].put("n", "b0", router.next_cts())
        txn = Transaction(router, shards, "x")
        txn.set("c", "a1").set("n", "b1")
        cts = txn.commit()
        self.assertEqual(shards["A"].read("c").value, "a1")
        self.assertEqual(shards["B"].read("n").value, "b1")
        self.assertEqual(shards["A"].read("c").cts, cts)


class PointUpdateTest(unittest.TestCase):
    def test_point_update_follows_ownership(self):
        router, shards = cluster()
        m = merger_for(router, shards)
        m.copy_pass()
        self.assertEqual(m.point_update("n", "before-cut")[0], OK)
        self.assertEqual(shards["B"].read("n").value, "before-cut")
        m.cutover()
        self.assertEqual(m.point_update("n", "after-cut")[0], OK)
        self.assertEqual(shards["A"].read("n").value, "after-cut")
        self.assertEqual(shards["B"].read("n").value, "before-cut")
        m.tail_drain()
        self.assertEqual(shards["A"].read("n").value, "after-cut")

    def test_late_copy_cannot_clobber_newer_new_route_update(self):
        router, shards = cluster()
        m = merger_for(router, shards)
        shards["B"].put("n", "old", router.next_cts())       # cts 1
        shards["A"].put("n", "new", router.next_cts() + 1)   # cts 3, new route
        m.copy_pass()                                        # copies cts 1
        self.assertEqual(shards["A"].read("n").value, "new")
        self.assertEqual(m.stats.stale_skipped, 1)

    def test_deferred_key_retried_after_lock_released(self):
        router, shards = cluster()
        m = merger_for(router, shards)
        shards["B"].put("n", "v", router.next_cts())
        shards["A"].prepare("holder", [("n", "tmp", UNSET)])
        m.copy_pass()
        self.assertIn("n", m.deferred)
        shards["A"].abort_staged("holder")
        m.tail_drain()
        self.assertNotIn("n", m.deferred)
        self.assertEqual(shards["A"].read("n").value, "v")


class CutoverFaultTest(unittest.TestCase):
    def test_fault_after_journal_is_reconciled(self):
        router, shards = cluster()
        m = merger_for(router, shards)
        shards["B"].put("n", "v", router.next_cts())
        m.copy_pass()
        m.cutover(fault="after_journal")
        self.assertEqual(m.ownership_status(), JOURNALED)
        self.assertFalse(m.cutover_effective())
        self.assertEqual(m.phase, CUTOVER_PENDING)
        self.assertFalse(m.try_complete()[0])

        self.assertTrue(m.reconcile_routing())
        self.assertTrue(m.cutover_effective())
        self.assertEqual(router.owner("n"), "A")

        m.tail_drain()
        self.assertTrue(m.try_complete()[0])
        self.assertEqual(m.phase, COMPLETE)

    def test_fault_before_journal_is_retryable(self):
        router, shards = cluster()
        m = merger_for(router, shards)
        shards["B"].put("n", "v", router.next_cts())
        m.copy_pass()
        m.cutover(fault="before_journal")
        self.assertEqual(m.ownership_status(), "unknown")
        self.assertFalse(m.cutover_effective())
        self.assertFalse(m.reconcile_routing())
        self.assertEqual(router.owner("n"), "B")            # still old route
        epoch = m.cutover()
        self.assertTrue(m.cutover_effective())
        self.assertEqual(epoch, 1)

    def test_fault_after_apply_still_effective(self):
        router, shards = cluster()
        m = merger_for(router, shards)
        shards["B"].put("n", "v", router.next_cts())
        m.copy_pass()
        epoch = m.cutover(fault="after_apply")
        self.assertTrue(m.cutover_effective())
        self.assertEqual(m.ownership_status(), APPLIED)
        self.assertEqual(router.owner("n"), "A")
        self.assertEqual(epoch, 1)

    def test_run_with_fault_recovers_and_completes(self):
        router, shards = cluster()
        m = merger_for(router, shards)
        shards["B"].put("n", "v", router.next_cts())
        status = m.run(fault="after_journal")
        self.assertTrue(status.complete)
        self.assertEqual(shards["A"].read("n").value, "v")


class CrossShardCommitGateTest(unittest.TestCase):
    def _pending_decision(self, router, shards, txn_id="x1"):
        # Stage on both shards but stop before applying: decision durable,
        # participants unacked -- a crash in the 2PC window.
        kv_b = shards["B"].put("n", "b0", router.next_cts())[1]
        kv_a = shards["A"].put("c", "a0", router.next_cts())[1]
        ops_b = [("n", "b1", kv_b.cts)]
        ops_a = [("c", "a1", kv_a.cts)]
        self.assertEqual(shards["B"].prepare(txn_id, ops_b)[0], OK)
        self.assertEqual(shards["A"].prepare(txn_id, ops_a)[0], OK)
        cts = router.next_cts()
        router.record_decision(txn_id, cts,
                               {"B": ops_b, "A": ops_a})
        return router.decision(txn_id)

    def test_copier_cannot_complete_ahead_of_pending_commit(self):
        router, shards = cluster()
        m = merger_for(router, shards)
        self._pending_decision(router, shards)
        m.copy_pass()
        m.cutover()
        m.tail_drain()

        ok, blockers = m.try_complete()
        self.assertFalse(ok)
        self.assertTrue(any("pending cross-shard commits" in b
                            for b in blockers))

        for dec in list(router.pending_decisions()):
            recover_decision(router, shards, dec.txn_id)
        m.tail_drain()                   # B's cts write now reaches A
        ok, blockers = m.try_complete()
        self.assertTrue(ok, blockers)
        self.assertEqual(shards["A"].read("n").value, "b1")
        self.assertEqual(shards["A"].read("c").value, "a1")

    def test_pending_decision_outside_moved_range_does_not_block(self):
        router, shards = cluster()
        m = merger_for(router, shards)
        shards["A"].put("c", "a0", router.next_cts())
        cts_d = router.next_cts()
        shards["A"].put("d", "d0", cts_d)
        ops = [("c", "a1", router.current_cts - 1), ("d", "d1", cts_d)]
        self.assertEqual(shards["A"].prepare("x2", ops)[0], OK)
        router.record_decision("x2", router.next_cts(), {"A": ops})

        m.copy_pass()
        m.cutover()
        m.tail_drain()
        ok, blockers = m.try_complete()
        self.assertTrue(ok, blockers)


if __name__ == "__main__":
    unittest.main()
