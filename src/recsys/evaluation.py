"""Query-level binary relevance, with the denominator fixed before retrieval."""

from dataclasses import dataclass, field

import numpy as np

from .snapshot import Array, Snapshot

DISCOUNT = 1 / np.log2(np.arange(2, 12))
IDEAL = np.r_[0, np.cumsum(DISCOUNT)]


def metrics(ranking: list[int], truth: set[int]) -> tuple[float, float, float]:
    """Return Recall@100, NDCG@10, oracle NDCG. An empty truth contributes zero."""
    if len(set(ranking)) != len(ranking):
        raise ValueError("Duplicate candidate")
    if not truth:
        return 0.0, 0.0, 0.0
    hits = len(truth.intersection(ranking[:100]))
    best = IDEAL[min(len(truth), 10)]
    dcg = sum(DISCOUNT[k] for k, i in enumerate(ranking[:10]) if i in truth)
    return hits / len(truth), float(dcg / best), float(IDEAL[min(10, hits)] / best)


@dataclass
class Report:
    """Accumulate comparable query samples with and without empty targets."""

    total: int = 0
    positive: int = 0
    pairs: int = 0
    short: int = 0
    sums: Array = field(default_factory=lambda: np.zeros(3))
    slices: dict[str, list] = field(default_factory=dict)

    def update(self, s: Snapshot, q: int, ranking: list[int], count: int, cold: Array) -> None:
        """Track sensitivity to historical availability, segment size and prior exposure."""
        self.total += 1
        self.pairs += count
        self.short += int(count < 10)
        truth = s.truth[q]
        if truth:
            self.positive += 1
            values = np.array(metrics(ranking, truth))
            self.sums += values
            seen = set(s.item[s.history(s.q_user[q])].tolist())
            groups = [
                "small" if count < 1000 else "large",
                "seen" if truth & seen else "unseen",
                "cold_target" if any(cold[i] for i in truth) else "warm_targets",
                "anchor_1h" if s.anchor_age[q] <= 1 else "older_anchor",
            ]
            for name in groups:
                group = self.slices.setdefault(name, [0, np.zeros(3)])
                group[0] += 1
                group[1] += values

    def summary(self) -> dict:
        """Average nonempty queries separately and retain the zero-filled convention."""
        r, n, o = self.sums / max(1, self.positive)
        return dict(
            queries=self.total,
            positive=self.positive,
            short=self.short,
            pairs=self.pairs,
            recall100=r,
            ndcg10=n,
            oracle10=o,
            ndcg10_all=self.sums[1] / max(1, self.total),
            slices={
                name: dict(n=count, recall100=values[0] / count, ndcg10=values[1] / count)
                for name, (count, values) in self.slices.items()
            },
        )
