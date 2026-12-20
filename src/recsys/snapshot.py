"""One segment at a time. Local column i is monotonic in signed catalog item_id."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq

from .config import CONTACT, HOUR, Config

Array = np.ndarray
Columns = dict[str, Array]


@dataclass
class Segment:
    """Static catalog, ordered events and original requests for one microcategory/region."""

    key: int
    items: Columns
    events: Columns
    requests: Columns


def _read(cfg: Config, shard: int, name: str, order: list[str]) -> dict[int, Columns]:
    """Recover sort order even when DuckDB emits parallel parquet parts."""
    path = cfg.out / name / f"shard={shard}"
    if not path.exists():
        return {}
    table = pq.ParquetDataset(path, partitioning=None).read()
    cols = {k: table[k].combine_chunks().to_numpy() for k in table.column_names}
    keys = [cols[k] for k in ["seg", *order]]
    tied = np.ones(len(keys[0]) - 1, dtype=bool)
    for key in keys:
        if np.any(tied & (key[1:] < key[:-1])):
            perm = np.lexsort(tuple(reversed(keys)))
            cols = {k: v[perm] for k, v in cols.items()}
            break
        tied &= key[1:] == key[:-1]
    seg = cols.pop("seg")
    bounds = np.r_[0, np.flatnonzero(seg[1:] != seg[:-1]) + 1, len(seg)]
    return {
        int(seg[left]): {k: v[left:r] for k, v in cols.items()}
        for left, r in zip(bounds[:-1], bounds[1:])
    }


def segments(cfg: Config, shard: int) -> Iterator[Segment]:
    """Yield only complete catalog segments. Unknown users are valid at inference."""
    items = _read(cfg, shard, "items", ["i"])
    events = _read(cfg, shard, "events", ["user_id", "t", "i", "kind"])
    queries = _read(cfg, shard, "queries", ["user_id", "t", "i"])
    for key, cat in items.items():
        if not np.array_equal(cat["i"], np.arange(len(cat["i"]))) or np.any(
            cat["item_id"][1:] <= cat["item_id"][:-1]
        ):
            raise ValueError(f"Corrupt item mapping for segment {key}")
        empty = {k: np.empty(0, np.int64) for k in ("user_id", "i", "t", "kind")}
        yield Segment(key, cat, events.get(key, empty), queries.get(key, {}))


@dataclass
class Snapshot:
    """All arrays are local to segment and cutoff. Only truth may reference future events."""

    segment: Segment
    cutoff: int
    users: Array
    ptr: Array
    item: Array
    age: Array
    kind: Array
    q_user: Array
    anchor: Array
    anchor_age: Array
    rows: Array
    truth: list[set[int]]

    def history(self, u: int) -> slice:
        """Return half-open offsets in the time-ordered user history."""
        return slice(self.ptr[u], self.ptr[u + 1])

    def banned(self, q: int) -> set[int]:
        """Exclude only the anchor and this user's past contacts."""
        s = self.history(self.q_user[q])
        return {int(self.anchor[q]), *self.item[s][self.kind[s] == CONTACT].tolist()}


def build(seg: Segment, cfg: Config, stage: str) -> Snapshot | None:
    """Reconstruct last views per user before sampling. No target-dependent evaluation filter."""
    t = cfg.split()[stage]
    h = seg.events
    mask = h["t"] <= t
    user = h["user_id"][mask]
    item = h["i"][mask]
    kind = h["kind"][mask]
    times = h["t"][mask]
    if stage == "serve":
        if not seg.requests:
            return None
        qid, anchor, at, rows = (seg.requests[k] for k in ("user_id", "i", "t", "idx"))
    else:
        views = np.flatnonzero((kind == 0) & (times >= t - cfg.anchor_us))
        if not len(views):
            return None
        ids = user[views]
        last = views[np.r_[ids[1:] != ids[:-1], True]]
        if stage in ("validation", "holdout"):
            rng = np.random.default_rng([cfg.seed, seg.key, abs(t)])
            last = last[rng.integers(cfg.validation_mod, size=len(last)) == 0]
        qid, anchor, at, rows = user[last], item[last], times[last], last
    if not len(qid):
        return None
    if np.any(at > t):
        raise ValueError("Anchor in the future")
    users = np.union1d(user, qid)
    ptr = np.searchsorted(user, users)
    snap = Snapshot(
        seg,
        t,
        users,
        np.r_[ptr, len(user)],
        item,
        ((t - times) / HOUR).astype("f"),
        kind,
        np.searchsorted(users, qid),
        anchor,
        ((t - at) / HOUR).astype("f"),
        rows,
        [set() for _ in qid],
    )
    if stage != "serve":
        future = (~mask) & (h["t"] <= t + cfg.horizon_us) & (h["kind"] == CONTACT)
        target: dict[int, set[int]] = {}
        for uid, i in zip(h["user_id"][future].tolist(), h["i"][future].tolist()):
            target.setdefault(uid, set()).add(i)
        for q, uid in enumerate(qid.tolist()):
            if uid in target:
                snap.truth[q] = target[uid] - snap.banned(q)
    return snap
