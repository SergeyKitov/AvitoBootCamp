"""Small deterministic replay including unreachable positives, contacts and signed IDs."""

import numpy as np
import pytest

from intent.choice import conditional_fit
from intent.collect import LIGHT, PROPOSAL, collect, sampling_rows
from recsys.config import DAY, HOUR, Config
from recsys.snapshot import Segment, build


class Demand:
    def predict(self, x, **kwargs):
        return np.log1p(x[:, 0])


CFG = Config(validation_mod=1, threads=2)


def replay(n, target):
    # Item 1 has no history. Buyer 0 contacted 2 and last viewed 3.
    events = [
        (0, -DAY - HOUR, 0, 0),
        (0, -DAY - 20, 2, 2),
        (0, -DAY, 3, 0),
        (0, -DAY + 1, target, 2),
    ]
    events.extend((1, -DAY - 8 * HOUR, i, 0) for i in range(4, n))
    seg = Segment(
        1,
        dict(i=np.arange(n), item_id=np.arange(n) - 10, location_id=np.arange(n) % 2),
        dict(zip(("user_id", "t", "i", "kind"), np.array(events).T)),
        {},
    )
    return build(seg, CFG, "holdout")


def test_cutoff_and_exact_ties():
    cold = replay(150, 1)
    warm = replay(150, 149)
    assert cold.truth == [{1}] and warm.truth == [{149}]
    w = np.zeros(len(LIGHT))
    a, b = [collect(s, CFG, Demand(), w, "holdout") for s in (cold, warm)]
    assert a.counts.tolist() == [147]
    np.testing.assert_array_equal(a.active[a.ids[0]], [0, *range(4, 103)])
    for key in ("active", "ids", "scores", "pairs", "counts"):
        np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
    assert not a.pairs[0, 0, 8:18].any()


def test_sampling_and_scoring():
    s = replay(400, 399)
    b = collect(s, CFG, Demand(), PROPOSAL, "fusion")
    x, y, mass, lengths = sampling_rows(b)
    assert y.sum() == 1 and np.exp(mass).sum() == pytest.approx(397)
    assert lengths.tolist() == [len(y)]
    np.testing.assert_allclose(x[:100] @ PROPOSAL, b.scores[0], atol=1e-5)
    assert np.isfinite(conditional_fit(x, y, mass, lengths)).all()
    with pytest.raises(ValueError, match="sum"):
        conditional_fit(x, y * 0, mass, lengths)


def test_short_segment():
    b = collect(replay(4, 0), CFG, Demand(), PROPOSAL, "holdout")
    assert b.counts.tolist() == [1]
    assert (b.ids >= 0).sum() == 1


def test_expanded_pool_keeps_original_prefix():
    s = replay(170, 169)
    w = np.zeros(len(LIGHT))
    base = collect(s, CFG, Demand(), w, "holdout")
    expanded = collect(s, CFG, Demand(), w, "holdout", candidate_k=150)
    assert expanded.counts.tolist() == [167]
    np.testing.assert_array_equal(expanded.ids[:, :100], base.ids)
    np.testing.assert_array_equal(expanded.scores[:, :100], base.scores)
    np.testing.assert_array_equal(expanded.pairs[:, :100], base.pairs)


def test_covisitation_excludes_buyer_and_banned_items():
    from scipy.sparse import csr_matrix

    from intent.covisitation import CoVisitation

    # Only the query buyer interacted with item 1. Another buyer supplies items 2 and 3.
    mat = csr_matrix([[1, 1, 0, 0, 0], [1, 0, 2, 1, 0], [0, 0, 0, 0, 2]], dtype="f")
    covis = CoVisitation(mat)
    assert covis.recommend(np.array([0]), np.array([1.0]), 0, {0, 2}) == [3]


def test_new_reranker_features_do_not_depend_on_future_contacts():
    from intent.rerank import FEATURES, top_groups

    class Selector:
        def predict(self, x, **kwargs):
            return np.nan_to_num(x[:, 1])

    groups = []
    for target in (1, 169):
        s = replay(170, target)
        b = collect(s, CFG, Demand(), PROPOSAL, "holdout", candidate_k=500)
        groups.append(next(top_groups(b, Selector(), CFG.threads)))
    (qa, ia, xa), (qb, ib, xb) = groups
    assert qa == qb
    assert xa.shape == xb.shape == (100, len(FEATURES))
    assert {1, 2, 3}.isdisjoint(ia)
    np.testing.assert_array_equal(ia, ib)
    np.testing.assert_array_equal(xa, xb)


def test_sparse_graph_batch_matches_reference():
    from scipy.sparse import csr_matrix

    from intent.covisitation import CoVisitation

    rng = np.random.default_rng(7)
    values = rng.choice([0, 0, 0, 0, 1, 2, 4], (41, 560)).astype("f")
    covis = CoVisitation(csr_matrix(values))
    users = np.array([3, 10, 4, 27])
    profiles = [(np.array([550, 13, 30]), np.array([1.0, 0.21, 0.6], dtype="f")) for _ in users]
    blocked = [{550, 17, 319}, {550}, {550, 30}, {550, 13, 49}]
    assert covis.batch(profiles, users, blocked, 2) == [
        covis.recommend(*profile, u, banned)
        for profile, u, banned in zip(profiles, users, blocked, strict=True)
    ]


def test_batches_preserve_full_snapshot_and_ranks():
    from dataclasses import replace

    from intent.collect import collect_batches

    s = replay(170, 169)
    s = replace(
        s,
        q_user=np.repeat(s.q_user, 3),
        anchor=np.repeat(s.anchor, 3),
        anchor_age=np.repeat(s.anchor_age, 3),
        rows=np.arange(3),
        truth=s.truth * 3,
    )
    whole = collect(s, CFG, Demand(), PROPOSAL, "holdout", candidate_k=150)
    batches = list(
        collect_batches(s, CFG, Demand(), PROPOSAL, "holdout", candidate_k=150, batch_size=2)
    )
    assert [len(b.qs) for b in batches] == [2, 1]
    for key in ("ids", "scores", "pairs", "counts"):
        np.testing.assert_array_equal(
            np.concatenate([getattr(b, key) for b in batches]), getattr(whole, key)
        )
