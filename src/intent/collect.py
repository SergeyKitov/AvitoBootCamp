"""Segment-wise feature assembly, proposal generation and conditional sampling."""

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from catboost import CatBoostRegressor

from recsys.als import als
from recsys.config import Config
from recsys.snapshot import Array, Snapshot, build, segments

from .demand import ROOT, historical, item_matrix
from .scan import PAIR, exhaustive, invert

STATIC = (
    "demand",
    "contact_rate",
    "favorites",
    "messages",
    "buyers",
    "age",
    "last",
    "views_6h",
    "messages_day",
    "recent_buyers",
)
LIGHT = STATIC + PAIR
GUESS = {
    "demand": 0.85,
    "seen": 3.0,
    "saved": 1.5,
    "repeat": 1.0,
    "recency": 1.0,
    "within_day": 1.0,
    "last_pos": 1.0,
    "dwell": 0.12,
    "shared": 1.2,
    "near": 0.6,
    "anchor_link": 0.7,
    "other_messages": 1.0,
    "other_favorites": 0.5,
    "same_loc": 0.35,
    "loc_share": 0.8,
    "als_cos": 0.35,
}
PROPOSAL = np.array([GUESS.get(name, 0.0) for name in LIGHT])


@dataclass
class CandidateBlock:
    """One segment. ids are warm-only offsets mapped to original local ids by active."""

    s: Snapshot
    qs: Array
    active: Array
    item_x: Array
    static: Array
    ids: Array
    scores: Array
    pairs: Array
    counts: Array
    positive: list[set[int]]


Rank = Callable[[Array], tuple[Array, Array, Array, Array]]
Probe = Callable[[Snapshot, Array, Array, Rank], None]


def collect(
    s: Snapshot,
    cfg: Config,
    demand: CatBoostRegressor,
    w: Array,
    mode: str,
    probe: Probe | None = None,
    *,
    candidate_k: int | None = None,
) -> CandidateBlock | None:
    """Map all historical item indices to the signed-ID ordered warm subcatalog.

    Labels decide only which groups to keep for supervised training. No validation
    or serving request is dropped for being empty or having only cold positives.
    """
    return next(collect_batches(s, cfg, demand, w, mode, probe, candidate_k=candidate_k), None)


def collect_batches(
    s: Snapshot,
    cfg: Config,
    demand: CatBoostRegressor,
    w: Array,
    mode: str,
    probe: Probe | None = None,
    *,
    candidate_k: int | None = None,
    batch_size: int | None = None,
) -> Iterator[CandidateBlock]:
    """Reuse the item features and ALS factors across bounded batches within a segment."""
    k = cfg.candidate_k if candidate_k is None else candidate_k
    if batch_size is not None and batch_size < 1:
        raise ValueError("batch_size must be positive")
    if k < 1:
        raise ValueError("candidate_k must be positive")
    active, x = item_matrix(s)
    remap = np.full(len(s.segment.items["i"]), -1, np.int32)
    remap[active] = np.arange(len(active), dtype=np.int32)
    positive = [{int(remap[i]) for i in truth if remap[i] >= 0} for truth in s.truth]
    qs = np.arange(len(s.q_user))
    if mode in ("fusion", "heavy"):
        qs = qs[[bool(p) for p in positive]]
    if not len(qs):
        return
    raw = demand.predict(x, prediction_type="RawFormulaVal", thread_count=1)
    static = np.column_stack([raw, x[:, 21], np.log1p(x[:, [1, 2, 3, 4, 5, 7, 11, 14]])]).astype(
        "f"
    )
    if w.shape != (len(LIGHT),) or not np.isfinite(w).all() or not np.isfinite(static).all():
        raise ValueError("Invalid feature contract")
    items = remap[s.item]
    anchors = remap[s.anchor[qs]]
    if (items < 0).any() or (anchors < 0).any():
        raise ValueError("Warm replay requires a recorded view of each anchor")
    _, loc = np.unique(s.segment.items["location_id"][active], return_inverse=True)
    loc = loc.astype(np.int32)
    ip, owners, events = invert(len(active), s.ptr, items)
    user, factors = als(s, cfg)
    v = factors[active]
    unit = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    if mode == "fusion":
        rng = np.random.default_rng([s.segment.key, cfg.seed, abs(s.cutoff)])
        extra = np.full((len(qs), max(len(p) for p in positive) + 128), -1, np.int32)
        for r, q in enumerate(qs):
            gold = sorted(positive[q])
            extra[r, : len(gold)] = gold
            extra[r, -128:] = rng.choice(len(active), 128, replace=len(active) < 128)
    else:
        extra = np.empty((len(qs), 0), np.int32)

    size = batch_size if batch_size is not None else len(qs)
    support = x[:, 3].copy()
    base = static @ w[: len(STATIC)]
    for left in range(0, len(qs), size):
        sl = slice(left, left + size)
        batch = qs[sl]

        def rank(coef: Array, batch=batch, sl=sl) -> tuple[Array, Array, Array, Array]:
            return exhaustive(
                s.ptr,
                items,
                s.kind,
                s.age,
                loc,
                support,
                ip,
                owners,
                events,
                s.q_user[batch],
                anchors[sl],
                v,
                unit,
                user[s.q_user[batch]],
                base if coef is w else static @ coef[: len(STATIC)],
                coef[len(STATIC) :],
                extra[sl],
                k,
                cfg.threads,
            )

        if probe is not None:
            probe(s, batch, active, rank)
        ids, scores, pairs, counts = rank(w)
        if not np.isfinite(scores).all() or not np.array_equal(
            (ids[:, :k] >= 0).sum(1), np.minimum(counts, k)
        ):
            raise ValueError("Incomplete candidate list")
        yield CandidateBlock(s, batch, active, x, static, ids, scores, pairs, counts, positive)


def blocks(
    cfg: Config, day: int, w: Array, mode: str, probe: Probe | None = None
) -> Iterator[CandidateBlock]:
    """Build snapshots at T=-day days, using all requests for evaluation or serving."""
    demand = CatBoostRegressor()
    demand.load_model(str(ROOT / "demand.cbm"))
    snapshot_cfg = historical(cfg, day) if day else cfg
    if mode == "validation":
        snapshot_cfg = replace(snapshot_cfg, validation_mod=cfg.validation_mod)
    started = perf_counter()
    total = volume = 0
    for j in range(cfg.shards):
        for seg in segments(cfg, j):
            s = build(seg, snapshot_cfg, "holdout" if day else "serve")
            if s is None:
                continue
            b = collect(s, cfg, demand, w, mode, probe)
            if b is None:
                continue
            total += len(b.qs)
            volume += int(b.counts.sum())
            yield b
        if j % 6 == 0 or j + 1 == cfg.shards:
            logging.info(
                "%s T-%dd shard=%d queries=%d pairs=%d %.1fs",
                mode,
                day,
                j + 1,
                total,
                volume,
                perf_counter() - started,
            )


def sampling_rows(b: CandidateBlock) -> tuple[Array, Array, Array, Array]:
    """Exact proposal head + all positives + uniform tail with inverse inclusion factors."""
    records = []
    for r, q in enumerate(b.qs):
        ids = b.ids[r]
        cols = np.sort(np.unique(ids, return_index=True)[1])
        cols = cols[ids[cols] >= 0]
        unique = ids[cols]
        y = np.isin(unique, list(b.positive[q]))
        if y.sum() != len(b.positive[q]):
            raise ValueError("Lost positive")
        # Drawn tail indices outside the exact head and known positives are exchangeable.
        tail = (cols >= b.scores.shape[1]) & ~y
        mass = np.zeros(len(cols))
        if tail.any():
            mass[tail] = np.log((b.counts[r] - (~tail).sum()) / tail.sum())
        records.append((cols, unique, y / y.sum(), mass))
    cols, items, y, mass = (np.concatenate(parts) for parts in zip(*records))
    lengths = np.array([len(row[0]) for row in records])
    rows = np.repeat(np.arange(len(lengths)), lengths)
    x = np.column_stack((b.static[items], b.pairs[rows, cols]))
    return x, y, mass, lengths


def save_training(cfg: Config, day: int) -> None:
    """Write sampled grouped likelihood rows. Feature construction cannot see later snapshots."""
    data = [sampling_rows(b) for b in blocks(cfg, day, PROPOSAL, "fusion")]
    x, y, mass, lengths = (np.concatenate(parts) for parts in zip(*data))
    logging.info("sampling %d groups, %d rows", len(lengths), len(y))
    np.savez(ROOT / f"training_{day}.npz", x=x, y=y, mass=mass, lengths=lengths)


if __name__ == "__main__":
    import numba
    from threadpoolctl import threadpool_limits

    logging.basicConfig(level=logging.INFO)
    cfg = Config()
    numba.set_num_threads(cfg.threads)
    with threadpool_limits(limits=1, user_api="blas"):
        save_training(cfg, 5)
