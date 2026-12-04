"""CMS-style two-shard online merge with cross-shard transactions.

See ``kvmerge/__init__.py`` for the model overview.  The four guarantees the
implementation targets:

1. Long transactions on the old route keep a pinned snapshot and conditional
   writes still validate against that view (``txn.py``).
2. New-route point updates and late copy/replication writes are ordered by
   globally monotonic commit timestamps, so the merge only ever moves
   forward (``shard.py``, ``merge.py``).
3. ``Merger.try_complete`` refuses while any cross-shard commit decision
   that touches the merged range is still pending -- the replication thread
   cannot declare completion ahead of the 2PC result (``merge.py``).
4. Control-plane faults are journaled before apply, and
   ``Router.did_change_take_effect(epoch)`` / ``Merger.cutover_effective()``
   answer whether the last ownership adjustment took effect
   (``router.py``).
"""

from .merge import (COPY_DONE, COPYING, COMPLETE, CUTOVER_PENDING, INIT,
                    TAILING, MergeIncomplete, MergeStatus, Merger)
from .replay import (CATCHUP, COMPLETE as EV_COMPLETE, COPY, CUTOVER, Event,
                     PIN, RECONCILE, REPLAY_KINDS, RESOLVE, TAIL, TXN, UNPIN,
                     WRITE, CommitRecord, Replay, ReplayResult)
from .router import (APPLIED, JOURNALED, UNKNOWN, CommitDecision, CommitFault,
                     Router, RoutingEntry, RoutingFault)
from .shard import (CONFLICT, LOCKED, OK, STALE, UNSET, KeyVersion, Shard,
                    ShardClosed, Snapshot, WriteRecord)
from .txn import (ReadResult, Transaction, TxnAborted, TxnConflict,
                  recover_decision)
