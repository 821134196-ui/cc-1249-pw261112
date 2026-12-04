"""Transactions: snapshot reads on the old route, then conditional writes.

A transaction pins the routing epoch it started at.  Reads resolve through
``router.owner_at(key, epoch)`` and return the value as of the shard's state
when the txn began (pinned snapshots), so a txn that started before cutover
keeps reading the old view even after the destination becomes authoritative.

Writes are compare-and-swap: each op carries ``expect_cts`` (``UNSET`` = no
condition, ``None`` = key must be absent, ``int`` = value must be that
version).  If any participant rejects, every participant is aborted and no
write is applied.

Two-phase commit goes through the router:
1. ``prepare_all`` locks and validates on every shard;
2. the router durably records the commit decision (the atomic point);
3. each participant applies; the router tracks who has acked.

A crash between 2 and 3 leaves a pending decision; recovery applies it to the
remaining participants.  The merge's copier may not declare completion while
a decision is pending -- that is the cross-shard result the task forbids it to
race ahead of.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .router import Router
from .shard import CONFLICT, OK, Shard, Snapshot, UNSET, KeyVersion


class TxnAborted(RuntimeError):
    """The transaction's write set was rejected; nothing was applied."""


class TxnConflict(TxnAborted):
    """A compare-and-swap condition was violated."""


@dataclass(frozen=True)
class ReadResult:
    key: str
    version: Optional[KeyVersion]
    shard_id: str


class Transaction:
    def __init__(self, router: Router, shards: Dict[str, Shard], txn_id: str):
        self.router = router
        self.shards = shards
        self.txn_id = txn_id
        self.epoch = router.last_applied_epoch()
        self._snapshots: Dict[str, Snapshot] = {}
        for sid, shard in shards.items():
            self._snapshots[sid] = shard.snapshot(self.epoch)
        self._ops: List[Tuple[str, Any, Any]] = []
        self._closed = False

    # -- reads (old view) --------------------------------------------------

    def read(self, key: str) -> ReadResult:
        owner = self.router.owner_at(key, self.epoch)
        kv = self._snapshots[owner].read(key)
        return ReadResult(key, kv, owner)

    def current(self, key: str) -> Optional[KeyVersion]:
        """Current version on the pinned snapshot, used to build conditions."""
        return self.read(key).version

    # -- conditional writes ------------------------------------------------

    def set(self, key: str, value: Any,
            expect_cts: Any = UNSET) -> "Transaction":
        self._ops.append((key, value, expect_cts))
        return self

    def set_if_unchanged(self, key: str, value: Any) -> "Transaction":
        """CAS against whatever this transaction read -> optimistic update."""
        kv = self.current(key)
        return self.set(key, value, kv.cts if kv is not None else None)

    def compare_set(self, key: str, expected_value: Any,
                    value: Any) -> "Transaction":
        kv = self.current(key)
        if kv is None or kv.value != expected_value:
            raise TxnConflict(f"{key!r} does not hold {expected_value!r}")
        return self.set(key, value, kv.cts)

    # -- commit ------------------------------------------------------------

    def commit(self) -> int:
        """Run 2PC across routed shards.  Returns the commit timestamp."""
        if self._closed:
            raise RuntimeError("transaction already finished")
        self._closed = True
        if not self._ops:
            return self.router.current_cts

        by_shard: Dict[str, List[Tuple[str, Any, Any]]] = {}
        for key, value, expect in self._ops:
            owner = self.router.owner_at(key, self.epoch)
            by_shard.setdefault(owner, []).append((key, value, expect))

        for sid, ops in by_shard.items():
            status, key = self.shards[sid].prepare(self.txn_id, ops)
            if status != OK:
                self._abort_all(by_shard)
                if status == CONFLICT:
                    raise TxnConflict(
                        f"{key!r} on {sid} changed since snapshot")
                raise TxnAborted(f"{key!r} on {sid} is locked by another txn")

        cts = self.router.next_cts()
        decision = self.router.record_decision(
            self.txn_id, cts,
            {sid: [(k, v, e) for k, v, e in ops]
             for sid, ops in by_shard.items()})
        for sid in by_shard:
            self.shards[sid].commit_staged(self.txn_id, cts)
            decision.applied.add(sid)
        return cts

    def _abort_all(self, by_shard: Dict[str, List[Any]]) -> None:
        for sid in by_shard:
            self.shards[sid].abort_staged(self.txn_id)

    def abort(self) -> None:
        if self._closed:
            return
        self._closed = True
        by_shard = {}
        for key, _v, _e in self._ops:
            by_shard[self.router.owner_at(key, self.epoch)] = True
        for sid in by_shard:
            self.shards[sid].abort_staged(self.txn_id)


def recover_decision(router: Router, shards: Dict[str, Shard],
                     txn_id: str) -> Optional[int]:
    """Finish a decision that was durable but not fully applied."""
    decision = router.decision(txn_id)
    if decision is None:
        return None
    for sid in decision.pending_shards():
        shard = shards[sid]
        # If the participant still holds staged ops, commit them; otherwise
        # the write likely landed and the shard just did not ack.
        if shard._staged.get(txn_id) is not None:
            shard.commit_staged(txn_id, decision.cts)
        decision.applied.add(sid)
    return decision.cts
