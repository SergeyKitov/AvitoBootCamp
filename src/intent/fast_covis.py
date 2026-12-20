"""Parallel sparse co-visitation, with exact Top-100 per profile."""

import heapq

import numpy as np
from numba import njit, prange


@njit(cache=True, parallel=True)
def ranked_neighbors(
    item_ptr,
    item_users,
    item_values,
    user_ptr,
    user_items,
    user_values,
    item_weight,
    user_weight,
    seed_ptr,
    seed_items,
    seed_weights,
    buyers,
    ban_ptr,
    bans,
    workers,
):
    nq = len(buyers)
    nitems, nusers = len(item_weight), len(user_weight)
    output = np.full((nq, 100), -1, np.int32)
    for worker in prange(min(workers, nq)):
        user_score = np.zeros(nusers, np.float64)
        item_score = np.zeros(nitems, np.float64)
        visited_users = np.empty(nusers, np.int32)
        visited_items = np.empty(nitems, np.int32)
        blocked = np.zeros(nitems, np.bool_)
        for q in range(worker, nq, workers):
            nu = ni = 0
            buyer = buyers[q]
            for t in range(ban_ptr[q], ban_ptr[q + 1]):
                blocked[bans[t]] = True
            for t in range(seed_ptr[q], seed_ptr[q + 1]):
                seed = seed_items[t]
                w = seed_weights[t] * item_weight[seed]
                for h in range(item_ptr[seed], item_ptr[seed + 1]):
                    u = item_users[h]
                    if u == buyer:
                        continue
                    if user_score[u] == 0:
                        visited_users[nu] = u
                        nu += 1
                    user_score[u] += w * item_values[h]
            # SciPy's CSR product writes row entries in reverse encounter order.
            for j in range(nu - 1, -1, -1):
                u = visited_users[j]
                w = user_score[u] * user_weight[u]
                user_score[u] = 0.0
                for h in range(user_ptr[u], user_ptr[u + 1]):
                    i = user_items[h]
                    if blocked[i]:
                        continue
                    if item_score[i] == 0:
                        visited_items[ni] = i
                        ni += 1
                    item_score[i] += w * user_values[h]
            heap = [(0.0, 0) for _ in range(0)]
            for j in range(ni):
                i = visited_items[j]
                key = (item_score[i] * item_weight[i], -i)
                item_score[i] = 0.0
                if len(heap) < 100:
                    heapq.heappush(heap, key)
                elif key > heap[0]:
                    heapq.heapreplace(heap, key)
            for k in range(len(heap) - 1, -1, -1):
                _, i = heapq.heappop(heap)
                output[q, k] = -i
            for t in range(ban_ptr[q], ban_ptr[q + 1]):
                blocked[bans[t]] = False
    return output
