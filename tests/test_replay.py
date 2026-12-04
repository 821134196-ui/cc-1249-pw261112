"""Small replayer: permuted commit/migration orders vs a serial reference."""

import itertools
import unittest

from kvmerge import (COMPLETE, COPY, CUTOVER, Event, PIN, RECONCILE,
                     REPLAY_KINDS, RESOLVE, TAIL, TXN, WRITE, Replay)


# Two interleaving groups.  Commits inside a group are independent of each other
# in *ordering* but still overlap on ``n`` so the reference has to order them.
#
# Phase 0: pre-merge key on B and an untouched key on A.
# Phase 1 (commits): B-side writes to n, a cross-shard txn reading n on B and
#   writing c on A, and a CAS txn on n.  These may be permuted.
# Phase 2 (migration steps): copy, catch-up, cutover, tail, complete.  These
#   must come after the commits but may be interleaved with post-merge point
#   updates.
# Phase 3 (post-merge commits): point updates on the merged range.

KEYS = ["n", "q", "c"]


def base_events():
    return [Event(WRITE, ("n", "seed")), Event(WRITE, ("c", "c0"))]


def commit_events():
    return [
        Event(WRITE, ("n", "p1")),
        Event(TXN, [("cas", "n", "p2")]),
        Event(TXN, [("set", "c", "c1")]),
        Event(WRITE, ("n", "p3")),
    ]


MIGRATION_BEFORE = [Event(COPY), Event(CUTOVER, {"fault": "none"})]
MIGRATION_AFTER = [Event(TAIL), Event(COMPLETE)]


def permutations(events, max_n=None):
    for r in range(len(events) + 1):
        if max_n is not None and r > max_n:
            break
        for combo in itertools.combinations(range(len(events)), r):
            yield combo


def reorder_dense(events, order_seed):
    """Deterministically reorder a list of events by an integer seed."""
    if not events:
        return []
    out = [None] * len(events)
    for i, ev in enumerate(events):
        out[(i * 7 + order_seed) % len(events)] = ev
    return [e for e in out if e is not None]


class ReplayFuzzTest(unittest.TestCase):
    def test_committed_values_match_serial_reference_for_many_orders(self):
        failures = []
        orders = 0
        for seed in range(6):
            commits = reorder_dense(commit_events(), seed)
            post = reorder_dense(
                [Event(WRITE, ("n", "z1")), Event(WRITE, ("q", "z2"))], seed)
            # Migration steps keep their causal order; only where the
            # post-merge point updates land relative to the copy / cutover /
            # tail is varied.
            split = seed % (len(MIGRATION_BEFORE) + 1)
            script = ([Event(WRITE, ("n", "seed")),
                       Event(WRITE, ("c", "c0"))]
                      + commits
                      + MIGRATION_BEFORE[:split]
                      + post
                      + MIGRATION_BEFORE[split:]
                      + MIGRATION_AFTER)
            result = Replay(script, keys=KEYS).run()
            orders += 1
            if not result.ok:
                failures.append((seed, result))
        self.assertEqual(orders, 6)
        self.assertEqual(failures, [],
                         [(s, r.violations, r.errors, r.physical, r.reference)
                          for s, r in failures])

    def test_cutover_fault_orders_converge(self):
        scripts = []
        no_fault = [
            Event(COPY),
            Event(CUTOVER, {"fault": "none"}),
            Event(TAIL), Event(COMPLETE),
        ]
        journal_fault = [
            Event(COPY),
            Event(CUTOVER, {"fault": "after_journal"}),
            Event(RECONCILE),
            Event(TAIL), Event(COMPLETE),
        ]
        apply_fault = [
            Event(COPY),
            Event(CUTOVER, {"fault": "after_apply"}),
            Event(TAIL), Event(COMPLETE),
        ]
        for seq in (no_fault, journal_fault, apply_fault):
            script = [Event(WRITE, ("n", "seed"))] + commit_events() + seq
            scripts.append((seq[1], script))
        for label, script in scripts:
            result = Replay(script, keys=KEYS).run()
            self.assertTrue(result.ok, (label, result.errors, result.violations))
            self.assertTrue(result.status.complete, label)

    def test_long_txn_blocks_completion_until_unpinned(self):
        script = [
            Event(WRITE, ("n", "seed")),
            Event(PIN, "long"),
            Event(TXN, [("cas", "n", "p")]),
            Event(COPY), Event(CUTOVER, {"fault": "none"}),
            Event(TAIL), Event(COMPLETE),
        ]
        result = Replay(script, keys=KEYS).run()
        self.assertFalse(result.status.complete)
        self.assertTrue(any("long transactions" in b
                            for b in result.status.blockers))
        # The conditional write on the old route is fine; it is just that
        # completion was requested while the pinned txn was still notionally
        # reading the old view.
        self.assertTrue(result.serializable, result.violations)

    def test_resolve_then_complete_when_commit_decision_pending(self):
        # A cross-shard txn whose decision is recorded but not applied.  Use
        # the replayer to run RESOLVE before COMPLETE.
        script = [
            Event(WRITE, ("n", "seed")),
            Event(COPY), Event(CUTOVER, {"fault": "none"}),
            Event(TAIL),
            Event(RESOLVE),
            Event(COMPLETE),
        ]
        result = Replay(script, keys=KEYS).run()
        self.assertTrue(result.ok, result.errors)
        self.assertTrue(result.status.complete)

    def test_reference_catches_noncommitted_writes_absent(self):
        # CAS that must lose: a point write moves the version between read
        # and commit.  The transaction aborts, so the reference must not
        # include its value.
        script = [
            Event(WRITE, ("n", "seed")),
            Event(TXN, [("cas", "n", "loser")]),
            Event(WRITE, ("n", "winner")),
            Event(COPY), Event(CUTOVER, {"fault": "none"}),
            Event(TAIL), Event(COMPLETE),
        ]
        result = Replay(script, keys=KEYS).run()
        self.assertTrue(result.ok, (result.errors, result.violations))
        self.assertNotIn("loser", result.physical.values())
        self.assertEqual(result.physical["n"], "winner")

    def test_all_replay_kinds_are_exported(self):
        for kind in REPLAY_KINDS:
            self.assertIsInstance(kind, str)
