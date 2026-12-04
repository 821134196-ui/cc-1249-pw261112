# kvmerge — online two-shard merge, cross-shard transactions, replay checker

A compact, deterministic model of the hard part of an online key-range
migration: two key-value shards, a control plane that owns the key→shard
routing table, cross-shard transactions, and a merge that moves a range from
shard `B` to shard `A` while both stay up.

Everything is in memory and runs in microseconds, so the guarantees are
exercised directly by tests instead of by argument.

## Layout

| File | Role |
| --- | --- |
| `kvmerge/shard.py` | Versioned KV store. Commit timestamps (`cts`) are globally monotonic; `put` applies a write only if it is newer than what is stored (`STALE` otherwise). Supports conditional (CAS) writes, key locks, and staged two-phase writes. |
| `kvmerge/router.py` | Journaled ownership table and epoch counter. Also journals cross-shard commit decisions. Answers recovery questions: did the last ownership change take effect? |
| `kvmerge/txn.py` | Transactions that read a pinned **old** snapshot and write conditionally; 2PC across routed shards with a durable commit decision. |
| `kvmerge/merge.py` | The online merge driver: copy → catch-up → cutover → tail drain → complete, with completion gates. |
| `kvmerge/replay.py` | Small replayer: run an event script in any order, then compare the physical result with a serial reference and check every conditional write against the observed commit order. |
| `tests/` | 30 unit + integration + fuzz/replay tests (`python3 -m unittest discover -s tests`). |

## The four guarantees

### 1. Long transactions keep the old route, new route keeps receiving point updates

A `Transaction` pins the routing epoch it started at. Reads go through
`router.owner_at(key, epoch)` and a frozen `Snapshot`, so after cutover the
transaction still sees the pre-merge view. Conditional writes
(`set_if_unchanged`, `compare_set`) are validated **at prepare time** against
that pinned version — a concurrent writer that moved the version between read
and commit makes the transaction abort (`TxnConflict`), and an aborted
transaction applies nothing.

New-route point updates (`Merger.point_update`) go to whichever shard owns the
key *right now*. Because `cts` is globally monotonic and copy/catch-up writes
are unconditional-with-version-check, a late copy of an old source value can
never overwrite a newer point update written on the destination — the shard
rejects it as `STALE`.

### 2. The copier cannot announce completion ahead of the cross-shard commit result

`Merger.blockers()`/`try_complete()` refuse completion while any **pending
commit decision** touching the moved range exists (`Router.pending_decisions()`
and `CommitDecision.applied`). A decision is journaled by the router before any
participant applies it; if the process dies in that window, `recover_decision`
finishes the unacked shards. Until that happens the merge is not complete, no
matter how much data the copy thread has moved. Other gates: copy done, cutover
effective, tail drained past the source write fence, no destination-locked key
deferred, and no pinned long transaction.

### 3. Control-plane faults are recoverable and answerable

`Router.append` journals the entry first, then applies it. Three simulated
faults:

* `before_journal` — nothing written; `epoch_status == unknown`, not effective;
* `after_journal` — entry durable, not applied; `epoch_status == journaled`,
  `recover()` applies it, so the change is *guaranteed* to take effect;
* `after_apply` — applied but caller saw an error; `epoch_status == applied`,
  so the change **did** take effect.

After recovery, `router.did_change_take_effect(epoch)` and
`Merger.cutover_effective()` / `ownership_status()` tell the client exactly
which of those happened. `Merger.reconcile_routing()` is the safe response to
any routing fault; it re-applies journaled entries or reports that the append
never landed.

### 4. A small replayer compares reordered commit/migration events to a serial reference

`Replay(script, keys=...)` builds a fresh cluster, executes the events, then:

* **converges** the physical post-merge state (read through the *current*
  owner) against a serial reference that applies every committed write in
  `cts` order — migrations are logically invisible, so any interleaving must
  agree;
* **checks serializability**: for every committed conditional write, no
  committed write to that key may have a `cts` between the version the
  transaction read and its own commit — i.e. the "read old view, then
  conditionally write" contract held in the observed order.

Tests run several permutations of the commit group and varied placement of
post-merge updates relative to copy/cutover/tail, plus the three cutover-fault
orders, and require identical committed state and no isolation violations.

## Example

```python
from kvmerge import Event, WRITE, TXN, COPY, CUTOVER, TAIL, COMPLETE, Replay

script = [
    Event(WRITE, ("n", "seed")),
    Event(TXN, [("cas", "n", "p1")]),   # read old view, conditional write
    Event(COPY),
    Event(CUTOVER, {"fault": "none"}),
    Event(TAIL),
    Event(COMPLETE),
]
result = Replay(script, keys=["n"]).run()
assert result.ok            # converged + serializable + completed
```

## Run

```bash
python3 -m unittest discover -s tests -v
```
