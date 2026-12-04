"""Control plane: ownership table, epochs, and a fault-tolerant journal.

Routing epochs
--------------
Every ownership change is a single journal entry carrying a monotonically
increasing ``epoch``.  The journal is *write-ahead*: the entry is durable
before the change is applied, and the current route is resolved from the
applied journal, not from a mutable side table.  A control-plane fault may:

* crash before the entry is journaled      -> ``epoch_status`` == ``unknown``;
* crash after journaling but before apply  -> ``journaled``; recovery makes it
  effective, so the change is guaranteed to take effect;
* crash after apply but before the caller  -> ``applied``; the caller saw an
  error yet the change did take effect.

``did_change_take_effect(epoch)`` answers the recovery question directly.

Cross-shard commit decisions are journaled here too.  A decision is the
atomic commit point: once durable, every participant will apply it, and a
merge may not report completion until a decision's participants have all
applied it (see ``Merge``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

UNKNOWN = "unknown"
JOURNALED = "journaled"
APPLIED = "applied"


class RoutingFault(RuntimeError):
    """Simulated control-plane failure (entry refused / node unreachable)."""


class CommitFault(RuntimeError):
    """Simulated failure between commit decision and participant apply."""


@dataclass(frozen=True)
class RoutingEntry:
    epoch: int
    key_lo: str          # inclusive
    key_hi: str          # exclusive
    from_shard: str
    to_shard: str
    merge_id: str


@dataclass
class CommitDecision:
    """Durable outcome of a (possibly cross-shard) commit."""

    txn_id: str
    cts: int
    ops_by_shard: Dict[str, List[Tuple[str, object, object]]]
    applied: set = field(default_factory=set)

    @property
    def fully_applied(self) -> bool:
        return len(self.applied) == len(self.ops_by_shard)

    def pending_shards(self) -> List[str]:
        return [s for s in self.ops_by_shard if s not in self.applied]


class Router:
    """Journaled ownership table with a fence per key range."""

    def __init__(self,
                 initial_ranges: Iterable[Tuple[str, str, str]],
                 *,
                 shard_ids: Optional[Iterable[str]] = None):
        # initial_ranges: (key_lo, key_hi, shard_id), disjoint.
        self._initial: List[Tuple[str, str, str]] = list(initial_ranges)
        self.shard_ids = tuple(
            shard_ids if shard_ids is not None
            else sorted({sid for _, _, sid in self._initial}))
        self._journal: List[RoutingEntry] = []
        self._entries: Dict[int, RoutingEntry] = {}
        self._applied: set = set()
        self._cts = 0
        self._decisions: Dict[str, CommitDecision] = {}

    # -- ownership --------------------------------------------------------

    def owner(self, key: str) -> str:
        """Current (applied) owner of a key."""
        return self._owner_for(key, self._applied)

    def owner_at(self, key: str, epoch: int) -> str:
        """Owner as observed at routing epoch ``epoch`` (snapshot reads)."""
        return self._owner_for(key, {e for e in self._applied if e <= epoch})

    def _owner_for(self, key: str, applied: set) -> str:
        best: Optional[Tuple[int, str]] = None
        for lo, hi, sid in self._initial:
            if lo <= key < hi:
                best = (0, sid)
                break
        for epoch in applied:
            entry = self._entries[epoch]
            if entry.key_lo <= key < entry.key_hi:
                if best is None or entry.epoch > best[0]:
                    best = (entry.epoch, entry.to_shard)
        if best is None:
            raise KeyError(f"no shard owns key {key!r}")
        return best[1]

    # -- epochs / journal --------------------------------------------------

    @property
    def epoch(self) -> int:
        """Epoch of the last journaled entry (whether or not applied)."""
        return self._journal[-1].epoch if self._journal else 0

    def last_applied_epoch(self) -> int:
        return max(self._applied) if self._applied else 0

    def epoch_status(self, epoch: int) -> str:
        if epoch in self._applied:
            return APPLIED
        if epoch in self._entries:
            return JOURNALED
        return UNKNOWN

    def did_change_take_effect(self, epoch: int) -> bool:
        """True when the ownership change at ``epoch`` is in force."""
        return self.epoch_status(epoch) == APPLIED

    def entry(self, epoch: int) -> Optional[RoutingEntry]:
        return self._entries.get(epoch)

    def journal(self) -> List[RoutingEntry]:
        return list(self._journal)

    def append(self, entry: RoutingEntry, *, fault: str = "none") -> int:
        """Durably record an ownership change, then apply it.

        ``fault``:
          * ``"none"``          -- normal;
          * ``"before_journal"``-- refuse before anything is written;
          * ``"after_journal"`` -- write the entry, crash before applying;
          * ``"after_apply"``   -- apply, crash before acknowledging.
        """
        expected = self.epoch + 1
        if entry.epoch != expected:
            raise ValueError(
                f"non-contiguous epoch {entry.epoch} (expected {expected})")
        if fault == "before_journal":
            raise RoutingFault(
                f"append refused before journaling epoch {entry.epoch}")

        self._journal.append(entry)
        self._entries[entry.epoch] = entry

        if fault == "after_journal":
            raise RoutingFault(
                f"fault after journaling epoch {entry.epoch}, before apply")

        self._apply(entry)

        if fault == "after_apply":
            raise RoutingFault(
                f"fault after applying epoch {entry.epoch}")
        return entry.epoch

    def _apply(self, entry: RoutingEntry) -> None:
        self._entries[entry.epoch] = entry
        self._applied.add(entry.epoch)

    def recover(self) -> List[RoutingEntry]:
        """Replay journaled-but-unapplied entries; returns newly applied."""
        recovered: List[RoutingEntry] = []
        for entry in self._journal:
            if entry.epoch not in self._applied:
                self._apply(entry)
                recovered.append(entry)
        return recovered

    # -- commit timestamps / cross-shard decisions -----------------------

    def next_cts(self) -> int:
        self._cts += 1
        return self._cts

    @property
    def current_cts(self) -> int:
        return self._cts

    def record_decision(self, txn_id: str, cts: int, ops_by_shard) -> CommitDecision:
        if txn_id in self._decisions:
            raise ValueError(f"duplicate commit decision {txn_id!r}")
        decision = CommitDecision(txn_id, cts, ops_by_shard)
        self._decisions[txn_id] = decision
        return decision

    def decision(self, txn_id: str) -> Optional[CommitDecision]:
        return self._decisions.get(txn_id)

    def pending_decisions(self) -> List[CommitDecision]:
        return [d for d in self._decisions.values() if not d.fully_applied]
