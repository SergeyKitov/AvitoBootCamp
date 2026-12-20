"""Point-in-time co-visitation with sparse user and item indexes."""

import numpy as np
from scipy.sparse import csr_matrix

from recsys.snapshot import Snapshot

from .fast_covis import ranked_neighbors


def matrix(s: Snapshot, days: int) -> csr_matrix:
    """One user-item weight per pair, with action and freshness weights."""
    hours = days * 24
    keep = s.age <= hours
    users = np.repeat(np.arange(len(s.users)), np.diff(s.ptr))
    weights = np.array([1.0, 2.0, 4.0], np.float32)[s.kind[keep]]
    weights *= np.exp(-s.age[keep] / hours)
    mat = csr_matrix(
        (weights, (users[keep], s.item[keep])),
        shape=(len(s.users), len(s.segment.items["i"])),
        dtype=np.float32,
    )
    mat.data = np.log1p(mat.data)
    return mat


class CoVisitation:
    """Accumulate a normalized item-item kernel for each seed profile on demand."""

    def __init__(self, mat: csr_matrix):
        self.by_user = mat
        self.by_item = mat.T.tocsr()
        degree = np.diff(mat.indptr)
        self.user_weight = 1 / np.log2(2 + degree)
        support = np.diff(self.by_item.indptr)
        self.item_weight = 1 / np.sqrt(3 + support)

    def batch(self, profiles, buyers, banned, threads: int):
        """Use the same kernel and deterministic tie-break as the scalar reference."""
        ids, weights = [], []
        for items, values in profiles:
            order = np.argsort(items)
            ids.append(items[order])
            weights.append(values[order])
        seed_ptr = np.r_[0, np.cumsum([len(x) for x in ids])]
        ban_ptr = np.r_[0, np.cumsum([len(x) for x in banned])]
        matrix = ranked_neighbors(
            self.by_item.indptr,
            self.by_item.indices,
            self.by_item.data,
            self.by_user.indptr,
            self.by_user.indices,
            self.by_user.data,
            self.item_weight,
            self.user_weight,
            seed_ptr,
            np.concatenate(ids),
            np.concatenate(weights),
            buyers,
            ban_ptr,
            np.fromiter((i for row in banned for i in row), np.int32),
            threads,
        )
        return [row[row >= 0].tolist() for row in matrix]

    def recommend(self, seeds: np.ndarray, weights: np.ndarray, user: int, banned: set) -> list:
        profile = csr_matrix(
            (weights * self.item_weight[seeds], (np.zeros(len(seeds)), seeds)),
            shape=(1, self.by_user.shape[1]),
        )
        neighbors = profile @ self.by_item
        neighbors.data *= self.user_weight[neighbors.indices]
        neighbors.data[neighbors.indices == user] = 0
        neighbors.eliminate_zeros()
        result = neighbors @ self.by_user
        ids = result.indices
        values = result.data * self.item_weight[ids]
        keep = ~np.isin(ids, list(banned))
        ids, values = ids[keep], values[keep]
        # Partial selection can discard a tied item. Retain all at the threshold
        # and break ties with the same signed-ID ordering as the main scanner.
        if len(ids) > 100:
            cutoff = np.partition(values, -100)[-100]
            keep = values >= cutoff
            ids, values = ids[keep], values[keep]
        return ids[np.lexsort((ids, -values))[:100]].tolist()


def seeds(s: Snapshot, q: int) -> tuple[np.ndarray, np.ndarray]:
    """Anchor plus up to twenty other recent distinct interests, with recency weighting."""
    anchor = int(s.anchor[q])
    profile = {anchor: 1.0}
    history = s.history(s.q_user[q])
    for i, t, kind in zip(
        s.item[history][::-1], s.age[history][::-1], s.kind[history][::-1], strict=True
    ):
        if len(profile) == 21 or t > 168:
            break
        if int(i) not in profile:
            profile[int(i)] = [1.0, 1.5, 1.2][kind] * float(np.exp(-t / 48))
    return np.fromiter(profile, np.int32), np.fromiter(profile.values(), np.float32)
