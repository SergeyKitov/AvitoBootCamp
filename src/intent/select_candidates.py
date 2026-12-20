"""Train a candidate selector over the union of the exhaustive scan and iKNN lists."""

import json
import logging
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor

from recsys.config import Config
from recsys.snapshot import Snapshot, build, segments

from .collect import ROOT, CandidateBlock, collect
from .covisitation import CoVisitation, matrix, seeds
from .demand import historical

OUT = Path("artifacts/recall")
LIMIT = 500
ITEM_COLS = (0, 1, 2, 3, 5, 6, 8, 11, 14, 16, 20, 25)
PAIR_COLS = (8, 10, 11, 12, 14, 16, 21, 22)
COLUMNS = (
    "base_rank",
    "base_score",
    "anchor7_rank",
    "profile7_rank",
    "profile28_rank",
    "same_location",
    "personal_views",
    "personal_favorite",
    "personal_last_hours",
    "demand",
    "segment_size",
    "user_events",
    *(f"item_{i}" for i in ITEM_COLS),
    *(f"pair_{i}" for i in PAIR_COLS),
)


def build_graphs(s: Snapshot) -> tuple[CoVisitation, CoVisitation]:
    return CoVisitation(matrix(s, 7)), CoVisitation(matrix(s, 28))


def pool_features(b: CandidateBlock, graphs=None, fast_threads: int = 0):
    """Assemble a compact feature matrix for a union of at most 800 candidates."""
    if b.scores.shape[1] != LIMIT or b.ids.shape[1] != LIMIT:
        raise ValueError(f"Expected {LIMIT} candidates from the exhaustive scan")
    s = b.s
    recent, long = graphs if graphs is not None else build_graphs(s)
    remap = np.full(len(s.segment.items["i"]), -1, np.int32)
    remap[b.active] = np.arange(len(b.active), dtype=np.int32)
    loc = s.segment.items["location_id"]
    profiles = [seeds(s, q) for q in b.qs]
    buyers = s.q_user[b.qs]
    banned_lists = [s.banned(q) for q in b.qs]
    if fast_threads:
        anchors = [(i[:1], w[:1]) for i, w in profiles]
        source_rows = zip(
            recent.batch(anchors, buyers, banned_lists, fast_threads),
            recent.batch(profiles, buyers, banned_lists, fast_threads),
            long.batch(profiles, buyers, banned_lists, fast_threads),
            strict=True,
        )
    else:
        source_rows = (
            (
                recent.recommend(i[:1], w[:1], u, banned),
                recent.recommend(i, w, u, banned),
                long.recommend(i, w, u, banned),
            )
            for (i, w), u, banned in zip(profiles, buyers, banned_lists, strict=True)
        )
    for r, q in enumerate(b.qs):
        n = min(LIMIT, int(b.counts[r]))
        base = b.active[b.ids[r, :n]]
        u = int(s.q_user[q])
        history = s.history(u)
        parts = [base.tolist(), *next(source_rows)]
        ids = np.array(list(dict.fromkeys(i for part in parts for i in part)), np.int32)
        pos = {i: p for p, i in enumerate(ids.tolist())}
        x = np.full((len(ids), len(COLUMNS)), np.nan, np.float32)
        x[:n, 0] = np.arange(1, n + 1)
        x[:n, 1] = b.scores[r, :n]
        for j, part in enumerate(parts[1:], 2):
            x[[pos[i] for i in part], j] = np.arange(1, len(part) + 1)
        x[:, 5] = loc[ids] == loc[s.anchor[q]]
        x[:, 6:8] = 0
        for i, t, kind in zip(s.item[history], s.age[history], s.kind[history], strict=True):
            where = pos.get(int(i))
            if where is not None:
                x[where, 6] += kind == 0
                x[where, 7] = max(x[where, 7], kind == 1)
                x[where, 8] = t
        compact = remap[ids]
        if (compact < 0).any():
            raise ValueError("The candidate pool includes a cold item")
        x[:, 9] = b.static[compact, 0]
        x[:, 10] = len(b.active)
        x[:, 11] = history.stop - history.start
        x[:, 12 : 12 + len(ITEM_COLS)] = b.item_x[compact][:, ITEM_COLS]
        x[:n, 12 + len(ITEM_COLS) :] = b.pairs[r, :n][:, PAIR_COLS]
        yield q, parts, ids, x


def eligible_queries(s: Snapshot) -> Snapshot:
    qs = np.flatnonzero([bool(t) for t in s.truth])
    return replace(
        s,
        q_user=s.q_user[qs],
        anchor=s.anchor[qs],
        anchor_age=s.anchor_age[qs],
        rows=s.rows[qs],
        truth=[s.truth[q] for q in qs],
    )


def replay(cfg: Config, day: int, sample: bool):
    cutoff = historical(cfg, day)
    if sample:
        cutoff = replace(cutoff, validation_mod=cfg.validation_mod)
    demand = CatBoostRegressor()
    demand.load_model(str(ROOT / "demand.cbm"))
    w = np.load(ROOT / "choice.npy")
    start = perf_counter()
    for shard in range(cfg.shards):
        for seg in segments(cfg, shard):
            s = build(seg, cutoff, "holdout")
            if s is None:
                continue
            if not any(s.truth):
                yield len(s.truth), None
                continue
            b = collect(eligible_queries(s), cfg, demand, w, "holdout", candidate_k=LIMIT)
            yield len(s.truth), b
        if shard % 8 == 0:
            logging.info("T-%dd shard=%d elapsed=%.1fs", day, shard + 1, perf_counter() - start)


def fit(cfg: Config):
    """Learn before validation on lists produced without injecting missed positives."""
    rows = []
    ys = []
    weights = []
    for day in (4, 3):
        for _, b in replay(cfg, day, False):
            if b is None:
                continue
            for q, _, ids, x in pool_features(b):
                truth = b.s.truth[q]
                y = np.isin(ids, list(truth))
                if not y.any():
                    continue
                rows.append(x)
                ys.append(y)
                weights.append(np.full(len(ids), 1 / len(truth), np.float32))
        logging.info("train T-%dd total=%d candidates", day, sum(map(len, rows)))
    x = np.concatenate(rows)
    y = np.concatenate(ys)
    w = np.concatenate(weights)
    model = CatBoostClassifier(
        depth=6,
        iterations=220,
        learning_rate=0.1,
        thread_count=cfg.threads,
        random_seed=cfg.seed,
        allow_writing_files=False,
        verbose=55,
    )
    model.fit(x, y, sample_weight=w)
    model.save_model(str(OUT / "selector.cbm"))
    (OUT / "selector_columns.json").write_text(json.dumps(COLUMNS, indent=2))


def load_selector() -> CatBoostClassifier:
    model = CatBoostClassifier()
    model.load_model(str(OUT / "selector.cbm"))
    if json.loads((OUT / "selector_columns.json").read_text()) != list(COLUMNS):
        raise ValueError("Unexpected selector features")
    return model


def score_pools(
    b: CandidateBlock, model: CatBoostClassifier, threads: int, graphs=None, *, fast: bool = False
):
    """Score each union using the frozen selector."""
    pools = list(pool_features(b, graphs, threads if fast else 0))
    lengths = [len(p[-1]) for p in pools]
    features = np.concatenate([p[-1] for p in pools])
    logits = (
        model.predict(features, prediction_type="RawFormulaVal", thread_count=threads)
        if len(features)
        else np.empty(0)
    )
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite selector score")
    offsets = np.r_[0, np.cumsum(lengths)]
    for pool, start, end in zip(pools, offsets[:-1], offsets[1:], strict=True):
        yield (*pool, logits[start:end])
