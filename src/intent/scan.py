"""One exact pass over warm candidates with user-neighbour features and ALS factors."""

import heapq

import numpy as np
from numba import njit, prange

from recsys.snapshot import Array

PAIR = (
    "seen",
    "saved",
    "repeat",
    "recency",
    "within_day",
    "last_pos",
    "dwell",
    "revisited",
    "anchor_link",
    "anchor_near",
    "anchor_after",
    "shared",
    "near",
    "forward",
    "other_messages",
    "other_favorites",
    "strongest",
    "rare",
    "same_loc",
    "loc_share",
    "loc_recent",
    "als_dot",
    "als_cos",
)
WIDTH = len(PAIR)
BLOCKED = WIDTH


@njit(cache=True)
def invert(n: int, ptr: Array, items: Array) -> tuple[Array, Array, Array]:
    """Event index by item, grouped by neighbour with reverse chronological times per user."""
    counts = np.zeros(n + 1, np.int32)
    for i in items:
        counts[i + 1] += 1
    for i in range(n):
        counts[i + 1] += counts[i]
    positions = counts.copy()
    owners = np.empty(len(items), np.int32)
    events = np.empty(len(items), np.int32)
    for u in range(len(ptr) - 1):
        for j in range(ptr[u + 1] - 1, ptr[u] - 1, -1):
            pos = positions[items[j]]
            positions[items[j]] += 1
            owners[pos] = u
            events[pos] = j
    return counts, owners, events


@njit(cache=True)
def history_signals(
    u: int,
    anchor: int,
    ptr: Array,
    items: Array,
    kind: Array,
    age: Array,
    locations: Array,
    x: Array,
    loc_state: Array,
    loc_last: Array,
    seeds: Array,
) -> int:
    """Recent distinct seeds, continuing interest, viewing depth and location preference."""
    x[anchor, BLOCKED] = 1.0
    seeds[0] = anchor
    nseeds = 1
    position = 0
    for j in range(ptr[u + 1] - 1, ptr[u] - 1, -1):
        i = items[j]
        loc = locations[i]
        t = age[j]
        loc_state[loc] += 1.0
        loc_last[loc] = max(loc_last[loc], np.exp(-t / 24.0))
        if x[i, 0] == 0.0:
            x[i, 0] = 1.0
            x[i, 3] = np.exp(-t / 6.0)
            x[i, 4] = np.exp(-t / 72.0)
            x[i, 5] = 1.0 / (1 + position)
            x[i, 7] = t
            position += 1
            if i != anchor and nseeds < len(seeds) and t < 168.0:
                seeds[nseeds] = i
                nseeds += 1
        if kind[j] == 2:
            x[i, BLOCKED] = 1.0
        elif kind[j] == 1:
            x[i, 1] = 1.0
        else:
            x[i, 2] += 1
            if j + 1 < ptr[u + 1]:
                seconds = (t - age[j + 1]) * 3600.0
                if 1.0 < seconds < 1800.0:
                    x[i, 6] = max(x[i, 6], np.log1p(min(300.0, seconds)))
    for j in range(ptr[u], ptr[u + 1]):
        i = items[j]
        if x[i, 0] == 1:
            x[i, 7] = np.log1p(max(0.0, age[j] - x[i, 7]))
            x[i, 2] = np.log1p(x[i, 2])
            x[i, 0] = 2.0
    for j in range(ptr[u], ptr[u + 1]):
        x[items[j], 0] = 1.0
    return nseeds


@njit(cache=True)
def neighbours(
    u: int,
    ptr: Array,
    items: Array,
    kind: Array,
    age: Array,
    seeds: Array,
    nseeds: int,
    ip: Array,
    owners: Array,
    events: Array,
    support: Array,
    x: Array,
    marked: Array,
) -> None:
    """Aggregate interactions near shared items. Exclude self and bound long histories.

    Each neighbour contributes once per seed and distinct destination item. The temporal
    kernel favours events near the shared interaction in that neighbour's own timeline.
    """
    for k in range(nseeds):
        a = seeds[k]
        source_weight = (1.0 if k == 0 else 0.7 / np.sqrt(k)) / np.sqrt(support[a] + 4.0)
        prev = -1
        # Deterministic stride for widely viewed seeds, without dropping any eligible destination.
        step = max(1, (ip[a + 1] - ip[a]) // 600)
        for p in range(ip[a], ip[a + 1], step):
            v = owners[p]
            if v == prev or v == u:
                continue
            prev = v
            event = events[p]
            t = age[event]
            if t > 336:
                continue
            degree = ptr[v + 1] - ptr[v]
            strength = source_weight * np.exp(-t / 240.0) / np.sqrt(5.0 + degree)
            left = max(ptr[v], event - 40)
            right = min(ptr[v + 1], event + 41)
            # Unique marker is the source event within a query. Reset after processing it.
            for j in range(right - 1, left - 1, -1):
                i = items[j]
                if i == a:
                    continue
                gap = t - age[j]
                if abs(gap) > 48:
                    continue
                w = 100 * strength / np.sqrt(support[i] + 4.0)
                near = w * np.exp(-abs(gap) * 2.0)
                if kind[j] == 2:
                    x[i, 14] += w
                if kind[j] == 1:
                    x[i, 15] += w
                if marked[i]:
                    continue
                marked[i] = True
                if k == 0:
                    x[i, 8] += w
                    x[i, 9] += near
                    if gap > 0:
                        x[i, 10] += w
                x[i, 11] += w
                x[i, 12] += near
                if gap > 0:
                    x[i, 13] += w
                x[i, 16] = max(x[i, 16], w)
                x[i, 17] += strength
            for j in range(left, right):
                marked[items[j]] = False


@njit(cache=True, parallel=True)
def exhaustive(
    ptr: Array,
    items: Array,
    kind: Array,
    age: Array,
    locations: Array,
    support: Array,
    ip: Array,
    owners: Array,
    events: Array,
    users: Array,
    anchors: Array,
    factors: Array,
    unit: Array,
    user_vec: Array,
    base: Array,
    coef: Array,
    extra: Array,
    k: int,
    workers: int,
) -> tuple[Array, Array, Array, Array]:
    """Top-k over the entire warm segment, plus requested training rows (never in retrieval).

    Indices follow signed item order. Any forbidden extra is masked, including a prior
    contact. Space is linear in workers times segment size, plus retained rows.
    """
    nq = len(users)
    n = len(base)
    ids = np.full((nq, k + extra.shape[1]), -1, np.int32)
    scores = np.zeros((nq, k), np.float64)
    data = np.zeros((nq, k + extra.shape[1], WIDTH), np.float32)
    counts = np.zeros(nq, np.int32)
    nloc = locations.max() + 1
    for worker in prange(min(workers, nq)):
        x = np.empty((n, WIDTH + 1), np.float32)
        state = np.empty(nloc, np.float32)
        recent = np.empty(nloc, np.float32)
        marked = np.zeros(n, np.bool_)
        seeds = np.empty(8, np.int32)
        for r in range(worker, nq, workers):
            x.fill(0.0)
            state.fill(0.0)
            recent.fill(0.0)
            u = users[r]
            a = anchors[r]
            ns = history_signals(u, a, ptr, items, kind, age, locations, x, state, recent, seeds)
            neighbours(u, ptr, items, kind, age, seeds, ns, ip, owners, events, support, x, marked)
            heap = [(0.0, 0) for _ in range(0)]
            cnt = 0
            for i in range(n):
                if x[i, BLOCKED] != 0.0:
                    continue
                cnt += 1
                loc = locations[i]
                x[i, 18] = loc == locations[a]
                x[i, 19] = state[loc] / max(1, ptr[u + 1] - ptr[u])
                x[i, 20] = recent[loc]
                dot = 0.0
                cos = 0.0
                for d in range(4):
                    dot += user_vec[r, d] * factors[i, d]
                    cos += unit[a, d] * unit[i, d]
                x[i, 21] = dot
                x[i, 22] = cos
                score = base[i]
                if x[i, 0]:
                    for j in range(8):
                        score += x[i, j] * coef[j]
                if x[i, 11] > 0:
                    for j in range(8, 18):
                        x[i, j] = np.log1p(x[i, j])
                        score += x[i, j] * coef[j]
                for j in range(18, WIDTH):
                    score += x[i, j] * coef[j]
                if len(heap) < k:
                    heapq.heappush(heap, (score, -i))
                elif score > heap[0][0]:
                    heapq.heapreplace(heap, (score, -i))
            counts[r] = cnt
            for pos in range(len(heap) - 1, -1, -1):
                score, neg = heapq.heappop(heap)
                ids[r, pos] = -neg
                scores[r, pos] = score
            for j in range(extra.shape[1]):
                i = extra[r, j]
                if i >= 0 and x[i, BLOCKED] == 0:
                    ids[r, k + j] = i
            for j in range(ids.shape[1]):
                i = ids[r, j]
                if i >= 0:
                    for col in range(WIDTH):
                        data[r, j, col] = x[i, col]
    return ids, scores, data, counts
