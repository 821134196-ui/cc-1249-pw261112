"""Online merge driver: copy, catch up, cut over, serve the tail, complete.

Phases
------
``INIT`` -> ``COPYING`` -> ``COPY_DONE`` -> ``TAILING`` -> ``COMPLETE``

``CUTOVER_PENDING`` appears when a control-plane fault interrupted the routing
append; ``reconcile_routing`` resolves it (re-applying journaled entries), and
``cutover_effective()`` always answers whether the last ownership change is in
force.  Until it is, writes keep resolving to the old owner.

Completion is a *claim about cross-shard commit results*, not just about the
copy: ``blockers()`` refuses to declare the merge complete while

* source changes after the last replication point have not reached the
  destination (tail drain), or a destination key was locked and skipped;
* a commit decision touching the moved range has not been applied by all of
  its participants (the copier thread must not race ahead of 2PC);
* a pinned long transaction that reads the old view is still active.

New-route point updates arrive through ``point_update`` and are ordered by the
globally monotonic commit timestamp, so a late copy can never clobber a newer
point update: ``Shard.put`` rejects stale commits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Set, Tuple

from .router import APPLIED, UNKNOWN, RoutingFault, Router, RoutingEntry
from .shard import LOCKED, OK, STALE, Shard

INIT = "init"
COPYING = "copying"
COPY_DONE = "copy_done"
CUTOVER_PENDING = "cutover_pending"
TAILING = "tailing"
COMPLETE = "complete"


class MergeIncomplete(RuntimeError):
    """``complete()`` was called while blockers remain."""


@dataclass(frozen=True)
class MergeStatus:
    merge_id: str
    phase: str
    copy_seq: int
    cutover_epoch: int
    cutover_effective: bool
    replicated_seq: int
    deferred_keys: Tuple[str, ...]
    blockers: Tuple[str, ...]
    complete: bool


@dataclass
class _Stats:
    copied: int = 0
    replicated: int = 0
    stale_skipped: int = 0
    deferred: int = 0


class Merger:
    def __init__(self, merge_id: str, router: Router, source: Shard,
                 dest: Shard, key_lo: str, key_hi: str):
        self.merge_id = merge_id
        self.router = router
        self.source = source
        self.dest = dest
        self.key_lo = key_lo
        self.key_hi = key_hi

        self.phase = INIT
        self.copy_seq = 0
        self.replicated_seq = 0
        self.cutover_epoch = 0
        self.cutover_seq = 0
        self._fault: str = "none"
        self.deferred: Set[str] = set()
        self.pinned_txns: Set[str] = set()
        self.stats = _Stats()

    # -- helpers ----------------------------------------------------------

    def _in_range(self, key: str) -> bool:
        return self.key_lo <= key < self.key_hi

    def _try_apply(self, key: str, value: Any, cts: int) -> str:
        status, _ = self.dest.put(key, value, cts)
        if status == LOCKED:
            self.deferred.add(key)
            self.stats.deferred += 1
        else:
            self.deferred.discard(key)
        if status == STALE:
            self.stats.stale_skipped += 1
        return status

    def pin(self, txn_id: str) -> None:
        """Keep the old view alive: completion waits for this transaction."""
        self.pinned_txns.add(txn_id)

    def unpin(self, txn_id: str) -> None:
        self.pinned_txns.discard(txn_id)

    # -- phase 1: initial copy -------------------------------------------

    def copy_pass(self) -> int:
        self.phase = COPYING
        snap = self.source.snapshot(self.router.last_applied_epoch())
        self.copy_seq = snap.seq
        self.replicated_seq = snap.seq
        for key, kv in list(snap.items()):
            if not self._in_range(key):
                continue
            status = self._try_apply(key, kv.value, kv.cts)
            if status in (OK, STALE):
                self.stats.copied += 1
        self.phase = COPY_DONE
        return self.stats.copied

    # -- phase 2/4: catch-up and tail drain -------------------------------

    def _replicate_since(self, seq: int) -> int:
        """Replicate source writes committed after ``seq``; return new fence.

        Deferred destination-locked keys are retried on every pass, even when
        the source has no new writes, so a released lock does not stall the
        merge until the next unrelated write.
        """
        end = self.source.write_seq
        if seq < end:
            changed = {rec.key for rec in self.source.changes_since(seq)
                       if self._in_range(rec.key)}
            for key in changed:
                kv = self.source.read(key)
                if kv is None:
                    continue
                if self._try_apply(key, kv.value, kv.cts) in (OK, STALE):
                    self.stats.replicated += 1
        for key in list(self.deferred):
            kv = self.source.read(key)
            if kv is None:
                self.deferred.discard(key)
                continue
            if self._try_apply(key, kv.value, kv.cts) in (OK, STALE):
                self.stats.replicated += 1
        return max(seq, end)

    def catch_up(self) -> int:
        self.replicated_seq = self._replicate_since(self.replicated_seq)
        return self.replicated_seq

    def tail_drain(self) -> int:
        self.replicated_seq = self._replicate_since(self.replicated_seq)
        if self.cutover_effective():
            self.phase = TAILING
        return self.replicated_seq

    # -- phase 3: cutover under control-plane faults ----------------------

    def cutover(self, *, fault: str = "none") -> int:
        """Journal the ownership change; tolerate and record faults."""
        if self.phase < COPY_DONE:
            raise MergeIncomplete("copy must finish before cutover")
        self._fault = fault
        epoch = self.router.epoch + 1
        entry = RoutingEntry(
            epoch=epoch, key_lo=self.key_lo, key_hi=self.key_hi,
            from_shard=self.source.shard_id, to_shard=self.dest.shard_id,
            merge_id=self.merge_id)
        try:
            self.router.append(entry, fault=fault)
        except RoutingFault:
            # The entry may or may not be journaled.  Do not touch the routing
            # table: the client asks ``ownership_status`` / ``cutover_effective``.
            self.cutover_epoch = epoch
            entry_in_journal = self.router.entry(epoch) is not None
            if fault == "after_apply" or (
                    entry_in_journal and epoch in self._applied_epochs()):
                self._enter_tailing()
            else:
                self.phase = CUTOVER_PENDING
            return epoch
        self.cutover_epoch = epoch
        self._enter_tailing()
        return epoch

    def _applied_epochs(self) -> Set[int]:
        return {e for e in range(1, self.router.epoch + 1)
                if self.router.epoch_status(e) == APPLIED}

    def _enter_tailing(self) -> None:
        if self.cutover_seq == 0:
            self.cutover_seq = self.source.write_seq
            self.replicated_seq = min(self.replicated_seq, self.cutover_seq)
        self.phase = TAILING

    def ownership_status(self) -> str:
        """``applied`` / ``journaled`` / ``unknown`` for the cutover epoch."""
        if self.cutover_epoch == 0:
            return UNKNOWN
        return self.router.epoch_status(self.cutover_epoch)

    def cutover_effective(self) -> bool:
        """Did the last ownership adjustment take effect?"""
        return (self.cutover_epoch != 0
                and self.router.did_change_take_effect(self.cutover_epoch))

    def reconcile_routing(self) -> bool:
        """Recover journaled entries; safe to call after any RoutingFault."""
        self.router.recover()
        if self.cutover_epoch and self.router.entry(self.cutover_epoch):
            if self.cutover_effective():
                self._enter_tailing()
            return self.cutover_effective()
        # ``before_journal``: nothing was written, retry is allowed.
        self.cutover_epoch = 0
        self.cutover_seq = 0
        self.phase = COPY_DONE
        return False

    # -- new-route point updates ------------------------------------------

    def point_update(self, key: str, value: Any, *,
                     cts: int | None = None) -> Tuple[str, Any]:
        """Apply a point update on whichever route currently owns ``key``.

        Before cutover that is the source; afterwards the destination.  A
        newer point update on the destination makes a later stale copy a no-op.
        """
        owner = self.router.owner(key)
        shard = self.source if owner == self.source.shard_id else (
            self.dest if owner == self.dest.shard_id else None)
        if shard is None:
            raise KeyError(f"key {key!r} owned by unrelated shard {owner!r}")
        if cts is None:
            cts = self.router.next_cts()
        return shard.put(key, value, cts)

    # -- completion gates -------------------------------------------------

    def _pending_decisions_in_range(self) -> List[str]:
        blocked = []
        for dec in self.router.pending_decisions():
            keys = {op[0] for ops in dec.ops_by_shard.values() for op in ops}
            if any(self._in_range(k) for k in keys):
                blocked.append(dec.txn_id)
        return blocked

    def blockers(self) -> List[str]:
        out: List[str] = []
        if self.phase < COPY_DONE:
            out.append("copy not finished")
        if self.cutover_epoch == 0 or not self.cutover_effective():
            out.append(f"cutover {self.ownership_status()}: not effective")
        if self.source.write_seq > self.replicated_seq:
            out.append("source changes beyond replication fence")
        if self.deferred:
            out.append(f"deferred locked keys: {sorted(self.deferred)}")
        pending = self._pending_decisions_in_range()
        if pending:
            out.append(f"pending cross-shard commits: {pending}")
        if self.pinned_txns:
            out.append(f"long transactions still on old view: "
                       f"{sorted(self.pinned_txns)}")
        return out

    def try_complete(self) -> Tuple[bool, List[str]]:
        blockers = self.blockers()
        if blockers:
            return False, blockers
        self.phase = COMPLETE
        return True, []

    def complete(self) -> MergeStatus:
        ok, blockers = self.try_complete()
        if not ok:
            raise MergeIncomplete("; ".join(blockers))
        return self.status()

    # -- convenience -------------------------------------------------------

    def run(self, *, fault: str = "none", retry_cutover: bool = True) -> MergeStatus:
        self.copy_pass()
        self.catch_up()
        self.cutover(fault=fault)
        if self.phase == CUTOVER_PENDING or self.cutover_epoch == 0:
            self.reconcile_routing()
            if not self.cutover_effective() and retry_cutover:
                self.cutover()
        self.tail_drain()
        if self.try_complete()[0]:
            self.phase = COMPLETE
        return self.status()

    def status(self) -> MergeStatus:
        return MergeStatus(
            merge_id=self.merge_id,
            phase=self.phase,
            copy_seq=self.copy_seq,
            cutover_epoch=self.cutover_epoch,
            cutover_effective=self.cutover_effective(),
            replicated_seq=self.replicated_seq,
            deferred_keys=tuple(sorted(self.deferred)),
            blockers=tuple(self.blockers()),
            complete=self.phase == COMPLETE,
        )
