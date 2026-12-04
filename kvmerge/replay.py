"""Deterministic mini-replayer: interleaved commits + migrations vs serial.

The replayer runs a script of events (point writes, snapshot-read/conditional
commits, and merge steps) in whatever order it is given, against a fresh
two-shard cluster.  It then does two independent checks:

1. **Convergence.**  The physical post-merge state, read through the current
   owner of each key, must equal a plain serial reference that applies every
   *committed* write in commit-timestamp (``cts``) order.  Migrations are
   logically invisible, so any interleaving of them must leave the reference
   value untouched.

2. **Serializability.**  For every committed conditional write, no committed
   write to the same key may land with a ``cts`` after the version the
   transaction read (and before its own ``cts``).  This is the "read old view
   then conditionally write" guarantee, checked against the observed order
   rather than trusted.

Commit timestamps are handed out by the router in commit order, so the
reference order is derived from the actual execution -- which is what makes
reordered scripts comparable: different interleavings may abort different
transactions, but whatever committed must serialise identically.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Tuple

from .merge import Merger
from .router import Router
from .shard import UNSET, Shard
from .txn import Transaction, TxnAborted

# Event kinds.
WRITE = "write"          # point update on the current route
TXN = "txn"              # snapshot read(s) then conditional/plain writes
COPY = "copy"
CATCHUP = "catchup"
CUTOVER = "cutover"      # payload: {"fault": "none"|...}
RECONCILE = "reconcile"
TAIL = "tail"
COMPLETE = "complete"
PIN = "pin"
UNPIN = "unpin"
RESOLVE = "resolve"      # finish pending commit decisions

REPLAY_KINDS = (WRITE, TXN, COPY, CATCHUP, CUTOVER, RECONCILE, TAIL,
                COMPLETE, PIN, UNPIN, RESOLVE)


@dataclass(frozen=True)
class Event:
    kind: str
    payload: Any = None

    def __repr__(self) -> str:
        return f"{self.kind}({self.payload!r})"


@dataclass
class CommitRecord:
    txn_id: str
    cts: int
    writes: List[Tuple[str, Any]]          # (key, value)
    conditions: List[Tuple[str, Any]]      # (key, expect_cts)


@dataclass
class ReplayResult:
    physical: Dict[str, Any]
    reference: Dict[str, Any]
    converged: bool
    serializable: bool
    violations: List[str]
    aborted: List[str]
    status: Any
    errors: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.converged and self.serializable and not self.errors


class Replay:
    """Run an event script against a fresh cluster and audit the outcome."""

    def __init__(self, script: Iterable[Event], *,
                 keys: Iterable[str],
                 key_lo: str = "m", key_hi: str = "z",
                 merge_id: str = "m1"):
        # ``keys`` lists every key the script may touch, so the reference
        # knows which keys to compare (the physical store is sparse).
        self.script = list(script)
        self.keys = list(keys)
        self.key_lo = key_lo
        self.key_hi = key_hi
        self.merge_id = merge_id

    # -- cluster construction ---------------------------------------------

    def _build(self) -> Tuple[Router, Dict[str, Shard], Merger]:
        router = Router([("a", self.key_lo, "A"),
                         (self.key_lo, self.key_hi, "B")],
                        shard_ids={"A", "B"})
        shards = {"A": Shard("A"), "B": Shard("B")}
        merger = Merger(self.merge_id, router, shards["B"], shards["A"],
                        self.key_lo, self.key_hi)
        return router, shards, merger

    # -- execution ---------------------------------------------------------

    def run(self) -> ReplayResult:
        router, shards, merger = self._build()
        commits: List[CommitRecord] = []
        aborted: List[str] = []
        errors: List[str] = []
        status = None
        txn_seq = 0

        for event in self.script:
            try:
                if event.kind == WRITE:
                    key, value = event.payload
                    res, kv = merger.point_update(key, value)
                    if res == "ok":
                        commits.append(CommitRecord(
                            f"w{len(commits)}", kv.cts, [(key, value)], []))
                elif event.kind == TXN:
                    txn_seq += 1
                    txn_id = f"t{txn_seq}"
                    spec = event.payload
                    txn = Transaction(router, shards, txn_id)
                    conditions = []
                    for op in spec:
                        mode, key, value = op[0], op[1], op[2]
                        if mode == "set":
                            txn.set(key, value)
                        elif mode == "cas":
                            current = txn.current(key)
                            expect = current.cts if current else None
                            txn.set(key, value, expect)
                            conditions.append((key, expect))
                        else:
                            raise ValueError(f"bad txn op {op!r}")
                    try:
                        cts = txn.commit()
                    except TxnAborted:
                        aborted.append(txn_id)
                        continue
                    commits.append(CommitRecord(
                        txn_id, cts,
                        [(k, v) for k, v in self._txn_writes(spec)],
                        conditions))
                elif event.kind == COPY:
                    merger.copy_pass()
                elif event.kind == CATCHUP:
                    merger.catch_up()
                elif event.kind == CUTOVER:
                    merger.cutover(fault=(event.payload or {}).get("fault", "none"))
                elif event.kind == RECONCILE:
                    merger.reconcile_routing()
                elif event.kind == TAIL:
                    merger.tail_drain()
                elif event.kind == COMPLETE:
                    ok, blockers = merger.try_complete()
                    if not ok:
                        errors.append("complete blocked: " + "; ".join(blockers))
                elif event.kind == PIN:
                    merger.pin(event.payload)
                elif event.kind == UNPIN:
                    merger.unpin(event.payload)
                elif event.kind == RESOLVE:
                    from .txn import recover_decision
                    for dec in list(router.pending_decisions()):
                        recover_decision(router, shards, dec.txn_id)
                else:
                    raise ValueError(f"unknown event kind {event.kind!r}")
            except Exception as exc:  # keep auditing after a step fails
                errors.append(f"{event!r}: {type(exc).__name__}: {exc}")
            status = merger.status()

        physical = self._physical_state(router, shards)
        reference = self._reference_state(commits)
        violations = self._isolation_violations(commits)
        return ReplayResult(
            physical=physical, reference=reference,
            converged=physical == reference,
            serializable=not violations, violations=violations,
            aborted=aborted, status=status, errors=errors)

    @staticmethod
    def _txn_writes(spec) -> List[Tuple[str, Any]]:
        return [(op[1], op[2]) for op in spec]

    # -- checks ------------------------------------------------------------

    def _physical_state(self, router: Router, shards: Dict[str, Shard]) -> Dict[str, Any]:
        state = {}
        for key in self.keys:
            owner = router.owner(key)
            kv = shards[owner].read(key)
            if kv is not None:
                state[key] = kv.value
        return state

    def _reference_state(self, commits: List[CommitRecord]) -> Dict[str, Any]:
        view: Dict[str, Tuple[int, Any]] = {}
        for rec in sorted(commits, key=lambda r: r.cts):
            for key, value in rec.writes:
                # Same cts in one record: last write in the record wins.
                prev = view.get(key)
                if prev is None or prev[0] <= rec.cts:
                    view[key] = (rec.cts, value)
        return {k: v for k, (_, v) in view.items()}

    def _isolation_violations(self, commits: List[CommitRecord]) -> List[str]:
        by_key: Dict[str, List[CommitRecord]] = {}
        for rec in commits:
            for key, _v in rec.writes:
                by_key.setdefault(key, []).append(rec)
        problems = []
        for rec in commits:
            cts = rec.cts
            for key, expect in rec.conditions:
                if expect is UNSET:
                    continue
                lo = -1 if expect is None else expect
                for other in by_key[key]:
                    if other is rec:
                        continue
                    if lo < other.cts <= cts:
                        problems.append(
                            f"{rec.txn_id} conditioned {key} at cts>{lo} "
                            f"but {other.txn_id} wrote it at cts={other.cts} "
                            f"before commit cts={cts}")
        return problems
