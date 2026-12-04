"""A single shard: versioned key-value store with staged (two-phase) writes.

Versions are *commit timestamps* (``cts``) handed out by the router.  They are
globally monotonic, so a write produced anywhere -- a point update on the new
route, a replay of an old-route write, or a cross-shard commit -- can be
ordered deterministically against every other write without consulting any
other shard.  That is what lets the merge copy and catch-up loops be dumb:
applying a value with ``cts`` only succeeds if it is newer than the value
already present.

Snapshots are logical, immutable views used by long-running transactions that
must keep reading the old route while a merge is in flight.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Tuple

# Result codes for Shard.put / Shard.prepare.
OK = "ok"
CONFLICT = "conflict"   # conditional write failed: version changed
STALE = "stale"         # unconditionally older than what is already stored
LOCKED = "locked"       # key is reserved by another in-flight transaction

UNSET = object()        # "no condition" sentinel for expect_cts


class ShardClosed(RuntimeError):
    """Raised when writing to a shard that has been retired."""


@dataclass(frozen=True)
class KeyVersion:
    value: Any
    cts: int
    txn: Optional[str] = None


@dataclass(frozen=True)
class WriteRecord:
    """One durable write on a shard, used by the merge catch-up loop."""

    seq: int
    key: str
    cts: int


class Snapshot:
    """Immutable view of a shard taken at a given routing epoch."""

    __slots__ = ("shard_id", "epoch", "seq", "_data")

    def __init__(self, shard_id: str, epoch: int, seq: int,
                 data: Dict[str, KeyVersion]):
        self.shard_id = shard_id
        self.epoch = epoch
        self.seq = seq
        self._data = data

    def read(self, key: str) -> Optional[KeyVersion]:
        return self._data.get(key)

    def keys(self) -> Iterable[str]:
        return self._data.keys()

    def items(self) -> Iterable[Tuple[str, KeyVersion]]:
        return self._data.items()


class Shard:
    def __init__(self, shard_id: str):
        self.shard_id = shard_id
        self._data: Dict[str, KeyVersion] = {}
        self._seq = 0
        self._log: list[WriteRecord] = []
        self._locks: Dict[str, str] = {}
        self._staged: Dict[str, Tuple[str, Any, Any]] = {}
        self._closed = False

    # -- reads -----------------------------------------------------------

    def read(self, key: str) -> Optional[KeyVersion]:
        return self._data.get(key)

    def snapshot(self, epoch: int) -> Snapshot:
        return Snapshot(self.shard_id, epoch, self._seq,
                        copy.deepcopy(self._data))

    @property
    def write_seq(self) -> int:
        return self._seq

    @property
    def closed(self) -> bool:
        return self._closed

    def keys(self) -> Iterable[str]:
        return self._data.keys()

    def items(self) -> Iterable[Tuple[str, KeyVersion]]:
        return self._data.items()

    # -- plain writes (point updates, copy, catch-up) ---------------------

    def put(self, key: str, value: Any, cts: int, *,
            txn: Optional[str] = None,
            expect_cts: Any = UNSET) -> Tuple[str, Optional[KeyVersion]]:
        """Apply an unconditional or conditional write.

        ``expect_cts``:
          * ``UNSET``     -- no condition;
          * ``None``      -- key must be absent;
          * ``int``       -- key's current version must have exactly this cts.

        Returns ``(result, current_or_written_version)``.
        """
        if self._closed:
            raise ShardClosed(f"shard {self.shard_id} is closed")
        holder = self._locks.get(key)
        if holder is not None and holder != txn:
            return LOCKED, self._data.get(key)

        cur = self._data.get(key)
        if expect_cts is not UNSET:
            cur_cts = cur.cts if cur is not None else None
            if cur_cts != expect_cts:
                return CONFLICT, cur

        if cur is not None and cur.cts >= cts:
            # An equal or newer commit is already visible: this one is late.
            return STALE, cur

        self._seq += 1
        kv = KeyVersion(value, cts, txn)
        self._data[key] = kv
        self._log.append(WriteRecord(self._seq, key, cts))
        return OK, kv

    # -- staged writes (two-phase transaction participants) ---------------

    def prepare(self, txn_id: str,
                ops: Iterable[Tuple[str, Any, Any]]) -> Tuple[str, Optional[str]]:
        """Validate conditions, reserve keys, stage values.

        All keys are locked before any value is staged so that a conflict on
        one participant never leaves locks installed on another.  Returns
        ``(OK, None)`` or ``(CONFLICT|LOCKED, key)``.
        """
        if self._closed:
            raise ShardClosed(f"shard {self.shard_id} is closed")
        staged: Dict[str, Tuple[str, Any, Any]] = {}
        for key, value, expect_cts in ops:
            if key in staged:
                raise ValueError(f"duplicate key {key!r} in one transaction")
            holder = self._locks.get(key)
            if holder is not None and holder != txn_id:
                return LOCKED, key
            cur = self._data.get(key)
            cur_cts = cur.cts if cur is not None else None
            if expect_cts is not UNSET and cur_cts != expect_cts:
                return CONFLICT, key
            staged[key] = (value, expect_cts, cur)
        for key in staged:
            self._locks[key] = txn_id
        self._staged[txn_id] = staged
        return OK, None

    def commit_staged(self, txn_id: str, cts: int) -> None:
        """Apply a prepared transaction's writes and release its locks."""
        staged = self._staged.pop(txn_id, None)
        if staged is None:
            raise KeyError(f"no staged writes for {txn_id!r}")
        for key, (value, _expect, _old) in staged.items():
            self._seq += 1
            kv = KeyVersion(value, cts, txn_id)
            self._data[key] = kv
            self._log.append(WriteRecord(self._seq, key, cts))
            self._locks.pop(key, None)

    def abort_staged(self, txn_id: str) -> None:
        staged = self._staged.pop(txn_id, None)
        if staged is None:
            return
        for key in staged:
            if self._locks.get(key) == txn_id:
                self._locks.pop(key, None)

    def restore_locks(self) -> None:
        """Release every lock (used when a participant failed to ack)."""
        self._locks.clear()
        self._staged.clear()

    # -- merge support -----------------------------------------------------

    def changes_since(self, seq: int) -> list[WriteRecord]:
        """Write log entries with ``seq > seq`` (log is append-only)."""
        if seq >= self._seq:
            return []
        # Log entries are monotonic; binary search keeps catch-up cheap.
        lo, hi = 0, len(self._log)
        while lo < hi:
            mid = (lo + hi) // 2
            if self._log[mid].seq <= seq:
                lo = mid + 1
            else:
                hi = mid
        return self._log[lo:]

    def close(self) -> None:
        """Retire the shard: no further writes are accepted."""
        self._closed = True
