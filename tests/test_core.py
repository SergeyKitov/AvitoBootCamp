"""Temporal boundaries, ranking metrics and sparse ALS consistency."""

from dataclasses import replace

import numpy as np
import pytest

from recsys.als import als
from recsys.config import DAY, HOUR, Config
from recsys.evaluation import metrics
from recsys.snapshot import Segment, build


def segment(n: int = 130) -> Segment:
    cat = {"item_id": np.arange(n) - 5, "i": np.arange(n), "location_id": np.arange(n) % 3}
    t = -DAY
    events = np.array(
        [
            [-3, 3, t - 3 * HOUR, 0],
            [-3, 4, t - 2 * HOUR, 1],
            [-3, 3, t - HOUR, 0],
            [-3, 2, t - 1, 2],
            [-3, 0, t, 0],
            [-3, 1, t + 1, 2],
            [-3, 1, t + 2, 2],
            [-3, 2, t + 3, 2],
            [-3, 0, t + 4, 2],
            [-3, 4, t + DAY, 2],
            [-3, 5, t + DAY + 1, 2],
            [9, 3, t, 2],
        ]
    )
    requests = {
        "user_id": np.array([-3, 100]),
        "i": np.array([0, 5]),
        "idx": np.arange(2),
        "t": np.array([t, t]),
    }
    return Segment(1, cat, dict(zip(("user_id", "i", "t", "kind"), events.T)), requests)


def test_boundary_truth_and_future() -> None:
    cfg = Config(validation_mod=1)
    seg = segment()
    s = build(seg, cfg, "holdout")
    assert s.truth == [{1, 4}] and s.banned(0) == {0, 2}
    assert s.anchor_age[0] == 0
    seg.events["i"][seg.events["t"] > -DAY] = 3
    changed = build(seg, cfg, "holdout")
    assert changed.truth == [{3}]
    for key in ("item", "kind", "age", "anchor", "ptr"):
        np.testing.assert_array_equal(getattr(s, key), getattr(changed, key))
    for a, b in zip(als(s, cfg), als(changed, cfg)):
        np.testing.assert_array_equal(a, b)


def test_metrics_and_missed_positives() -> None:
    truth = {3, 4}
    recall, ndcg, oracle = metrics([2, 4, 0], truth)
    assert recall == 0.5
    assert ndcg == pytest.approx((1 / np.log2(3)) / (1 + 1 / np.log2(3)))
    assert oracle == pytest.approx(1 / (1 + 1 / np.log2(3)))
    assert metrics([], truth) == metrics([2], set()) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        metrics([3, 3], truth)


def test_separated_windows() -> None:
    cfg = Config()
    stages = list(cfg.split().values())
    assert all(t + cfg.horizon_us <= u for t, u in zip(stages, stages[1:]))
    with pytest.raises(ValueError):
        replace(cfg, horizon_us=HOUR)


def test_implicit_als_matches_dense_reference() -> None:
    """Compare the sparse normal equations, including repeats, to a tiny dense solve."""
    cfg = Config(validation_mod=1, als_steps=1)
    s = build(segment(6), cfg, "holdout")
    user, items = als(s, cfg)
    strength = np.zeros((len(s.users), 6))
    for u in range(len(s.users)):
        h = s.history(u)
        np.add.at(strength[u], s.item[h], (1 + 2 * s.kind[h]) * np.exp(-s.age[h] / 168))

    def solve(x: np.ndarray, fixed: np.ndarray) -> np.ndarray:
        result = []
        for row in x:
            c = np.diag(row + 1)
            result.append(
                np.linalg.solve(fixed.T @ c @ fixed + 0.2 * np.eye(4), fixed.T @ c @ (row > 0))
            )
        return np.array(result)

    init = np.random.default_rng([cfg.seed, s.segment.key]).normal(0, 0.01, (6, 4))
    ref = solve(strength, init)
    np.testing.assert_allclose(user, ref, atol=2e-6)
    np.testing.assert_allclose(items, solve(strength.T, ref), atol=2e-6)
