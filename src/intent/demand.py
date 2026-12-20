"""Estimate expected contact volume from the history available at one snapshot."""

import logging
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor
from numba import njit

from recsys.config import DAY, Config
from recsys.snapshot import Array, Snapshot, build, segments

ROOT = Path("artifacts/intent")
ITEM_NAMES = (
    "views",
    "favorite",
    "messages",
    "buyers",
    "age",
    "last",
    "views_1h",
    "views_6h",
    "views_24h",
    "views_week",
    "fav_24h",
    "msg_24h",
    "msg_week",
    "buyers_6h",
    "buyers_24h",
    "long_views",
    "events_15m",
    "events_48h",
    "buyers_week",
    "events",
    "duration",
    "msg_per_buyer",
    "fav_per_buyer",
    "velocity",
    "size",
    "loc_fraction",
)


def historical(cfg: Config, day: int) -> Config:
    """Map the holdout window to the specified day before collection, with all queries."""
    from dataclasses import replace

    return replace(cfg, cutoff_us=cfg.cutoff_us - (day - 1) * DAY, validation_mod=1)


@njit(cache=True)
def aggregate(ptr: Array, item: Array, kind: Array, age: Array, n: int) -> Array:
    """Item features in chronological user order, including distinct users and short dwell proxy."""
    x = np.zeros((n, 26), np.float32)
    last_user = np.full((n, 4), -1, np.int32)
    for u in range(len(ptr) - 1):
        for j in range(ptr[u], ptr[u + 1]):
            i = item[j]
            t = age[j]
            k = kind[j]
            row = x[i]
            row[k] += 1
            if row[19] == 0 or t < row[5]:
                row[5] = t
            row[4] = max(row[4], t)
            if last_user[i, 0] != u:
                row[3] += 1
                last_user[i, 0] = u
            if t <= 6 and last_user[i, 1] != u:
                row[13] += 1
                last_user[i, 1] = u
            if t <= 24 and last_user[i, 2] != u:
                row[14] += 1
                last_user[i, 2] = u
            if t <= 168 and last_user[i, 3] != u:
                row[18] += 1
                last_user[i, 3] = u
            if k == 0:
                row[6] += t <= 1
                row[7] += t <= 6
                row[8] += t <= 24
                row[9] += t <= 168
                if j + 1 < ptr[u + 1]:
                    seconds = (t - age[j + 1]) * 3600.0
                    row[15] += 20 <= seconds <= 600
            elif k == 1:
                row[10] += t <= 24
            else:
                row[11] += t <= 24
                row[12] += t <= 168
            row[16] += t <= 0.25
            row[17] += t <= 48
            row[19] += 1
    for i in range(n):
        row = x[i]
        row[20] = row[4] - row[5]
        row[21] = row[2] / (row[3] + 3.0)
        row[22] = row[1] / (row[3] + 3.0)
        row[23] = row[14] / (1.0 + row[18])
        row[24] = n
    return x


def item_matrix(s: Snapshot) -> tuple[Array, Array]:
    """Only materialize learned scores on observed items. Preserve original sorted local IDs."""
    loc = s.segment.items["location_id"]
    raw = aggregate(s.ptr, s.item, s.kind, s.age, len(loc))
    active = np.flatnonzero(raw[:, 19] > 0).astype(np.int32)
    features = raw[active]
    _, inverse, count = np.unique(loc[active], return_inverse=True, return_counts=True)
    features[:, 25] = count[inverse] / max(1, len(active))
    return active, features


def train_demand(cfg: Config) -> CatBoostRegressor:
    """Fit one day before the fusion snapshot. Zero-count rows are sampled with IPW."""
    xs = []
    ys = []
    start = historical(cfg, 6)
    for shard in range(cfg.shards):
        for seg in segments(cfg, shard):
            s = build(seg, start, "holdout")
            if s is None:
                continue
            active, x = item_matrix(s)
            h = seg.events
            mask = (h["t"] > s.cutoff) & (h["t"] <= s.cutoff + DAY) & (h["kind"] == 2)
            # Unique user-item contacts in the next day, excluding repeated contacts.
            n = len(seg.items["i"])
            labels = np.zeros(n, np.float32)
            future = set(zip(h["user_id"][mask].tolist(), h["i"][mask].tolist()))
            prior = (h["t"] <= s.cutoff) & (h["kind"] == 2)
            future.difference_update(zip(h["user_id"][prior].tolist(), h["i"][prior].tolist()))
            for _, i in future:
                labels[i] += 1
            y = labels[active]
            keep = (y > 0) | (np.random.default_rng([cfg.seed, seg.key]).random(len(y)) < 0.1)
            xs.append(x[keep])
            ys.append(y[keep])
        if shard % 10 == 0:
            logging.info("demand shard %d", shard)
    y = np.concatenate(ys)
    model = CatBoostRegressor(
        loss_function="Poisson",
        iterations=220,
        learning_rate=0.1,
        depth=7,
        thread_count=cfg.threads,
        random_seed=cfg.seed,
        allow_writing_files=False,
        verbose=False,
    )
    logging.info("demand rows=%d contacts=%d", len(y), y.sum())
    model.fit(np.vstack(xs), y, sample_weight=np.where(y > 0, 1.0, 10.0))
    model.save_model(str(ROOT / "demand.cbm"))
    return model


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ROOT.mkdir(exist_ok=True, parents=True)
    train_demand(Config())
