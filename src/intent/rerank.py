"""Pairwise training and temporal replay for the final ranker."""

import numpy as np
from catboost import CatBoostRanker, Pool

from recsys.config import Config
from recsys.evaluation import Report

from .collect import CandidateBlock
from .select_candidates import COLUMNS, OUT, replay, score_pools

TRAIN_DAY, TEST_DAY = 2, 1
TOP = 100
FOLDER = OUT / "rerank"
FEATURES = COLUMNS + (
    "selector_score",
    "selector_rank",
    "selector_gap",
    "demand_gap",
    "anchor_age_hours",
    "n_contacts_in_segment",
    "n_favorites_in_segment",
)


def top_groups(b: CandidateBlock, selector, threads: int, graphs=None, *, fast: bool = False):
    """Construct features for exact selector output without reading any target."""
    for r, (q, _, ids, features, scores) in enumerate(
        score_pools(b, selector, threads, graphs, fast=fast)
    ):
        order = np.lexsort((ids, -scores))[:TOP]
        if len(order) != min(TOP, b.counts[r]):
            raise ValueError("Incomplete selector Top-100")
        top = ids[order]
        if len(np.unique(top)) != len(top) or b.s.banned(q).intersection(top):
            raise ValueError("Ineligible selector output")
        if not len(top):
            yield q, top, np.empty((0, len(FEATURES)), np.float32)
            continue
        x = features[order]
        logit = scores[order]
        history = b.s.history(b.s.q_user[q])
        kind = b.s.kind[history]
        demand = x[:, COLUMNS.index("demand")]
        yield (
            q,
            top,
            np.column_stack(
                (
                    x,
                    logit,
                    np.arange(1, len(top) + 1),
                    logit[0] - logit,
                    demand.max() - demand,
                    np.full(len(top), b.s.anchor_age[q]),
                    np.full(len(top), (kind == 2).sum()),
                    np.full(len(top), (kind == 1).sum()),
                )
            ).astype(np.float32),
        )


def train(cfg: Config, selector) -> dict:
    by_query = []
    queries = positive = 0
    for total, b in replay(cfg, TRAIN_DAY, False):
        queries += total
        if b is None:
            continue
        positive += len(b.qs)
        for q, ids, x in top_groups(b, selector, cfg.threads):
            y = np.isin(ids, list(b.s.truth[q]))
            if y.any() and not y.all():
                by_query.append((x, y))
    lengths = [len(y) for _, y in by_query]
    x = np.concatenate([x for x, _ in by_query])
    y = np.concatenate([y for _, y in by_query])
    pool = Pool(
        x,
        y.astype(np.int8),
        group_id=np.repeat(np.arange(len(lengths)), lengths),
        feature_names=list(FEATURES),
        thread_count=cfg.threads,
    )
    model = CatBoostRanker(
        loss_function="PairLogit",
        iterations=160,
        depth=6,
        learning_rate=0.07,
        random_seed=cfg.seed,
        thread_count=cfg.threads,
        allow_writing_files=False,
        verbose=40,
    )
    model.fit(pool)
    model.save_model(str(FOLDER / "pair.cbm"))
    return {
        "day": TRAIN_DAY,
        "queries": queries,
        "positive": positive,
        "train_groups": len(lengths),
        "candidate_rows": len(y),
        "hits": int(y.sum()),
    }


def evaluate_new(cfg: Config, selector) -> dict:
    """Evaluate the trained cascade with its complete target set on the final day."""
    model = CatBoostRanker()
    model.load_model(str(FOLDER / "pair.cbm"))
    if model.feature_names_ != list(FEATURES):
        raise ValueError("Unexpected reranker features")
    report = Report()
    total_queries = targets = 0
    for total, b in replay(cfg, TEST_DAY, False):
        total_queries += total
        if b is None:
            continue
        lists = list(top_groups(b, selector, cfg.threads))
        features = np.concatenate([x for _, _, x in lists])
        scores = model.predict(features, thread_count=cfg.threads) if len(features) else np.empty(0)
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite reranker scores")
        cold = np.ones(len(b.s.segment.items["i"]), dtype=bool)
        cold[b.active] = False
        start = 0
        for r, (q, ids, _) in enumerate(lists):
            end = start + len(ids)
            order = np.lexsort((ids, -scores[start:end]))
            report.update(b.s, q, ids[order].tolist(), int(b.counts[r]), cold)
            targets += len(b.s.truth[q])
            start = end
    result = report.summary()
    result["queries_scored"] = result.pop("queries")
    result["ndcg10_all"] = result["ndcg10"] * result["positive"] / total_queries
    return {"day": TEST_DAY, "queries": total_queries, "targets": targets, "reranked": result}
