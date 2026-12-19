"""Hierarchical Navigable Small World graphs (HNSW), Numba implementation.

Follows Malkov and Yashunin, "Efficient and robust approximate nearest
neighbor search using Hierarchical Navigable Small World graphs"
(arXiv:1603.09320), Algorithms 1 to 5:

    Alg. 1  INSERT                       -> _insert
    Alg. 2  SEARCH-LAYER                 -> _search_layer
    Alg. 4  SELECT-NEIGHBORS-HEURISTIC   -> _select_heuristic
            (extendCandidates = false, keepPrunedConnections = false)
    Alg. 5  K-NN-SEARCH                  -> _knn

(Alg. 3, SELECT-NEIGHBORS-SIMPLE, is not used.)

Parameters: M links per node on layers >= 1, M0 = 2M on layer 0, level
multiplier mL = 1/ln(M). A new node is connected to M neighbours on every
layer (Alg. 1); a neighbour whose list overflows (more than M0 on layer 0, M
above) is shrunk by re-running the heuristic on its links plus the new node.

Conventions (see common.py): squared Euclidean distances; ordering is by
(distance, id) lexicographically everywhere (heaps, sorting, eviction), so ties
are broken by the smaller id and every result is deterministic.

Storage (flat arrays only, capacity `cap` >= n):
    levels  (cap,)    int8   level of each point (deterministic in (seed, id))
    links0  (cap, M0) int32  layer-0 adjacency, -1 in unused slots
    deg0    (cap,)    int32  layer-0 degree
    uoff    (cap,)    int32  row of point i's layer-1 list in `lup`, -1 if level 0;
                             layer l >= 1 of point i is row uoff[i] + l - 1
    lup     (rows, M) int32  upper-layer adjacency (only points with level >= 1)
    dup     (rows,)   int32  upper-layer degrees
    vis     (cap,)    uint16 visited stamps (reused; reset only on wrap-around)
    state   [entry point, max level, n inserted, current stamp]  int64

Incremental building: `add(X, upto)` inserts points [n, upto) of the SAME full
array X. Capacity grows to exactly `upto` when the step is large (the checkpoint
schedule 10k -> 30k -> ... always is), geometrically (x1.5, capped at len(X))
for small steps. Insertion order is strictly by id and every random choice is a
function of (seed, id), so add(X, n1); add(X, n2) yields exactly the graph of
build(X[:n2]). `index_bytes` counts the arrays trimmed to the n inserted
points (what an index over n points needs); `allocated_bytes` the capacity.

Single-threaded; one Numba call per query; the whole insertion loop runs in
Numba (in chunks, so progress can be reported between chunks). Once X no
longer fits in cache, the cost is the latency of fetching random rows of X;
SEARCH-LAYER therefore scans a neighbourhood in two passes (collect unvisited
neighbours and prefetch their rows, then compute distances in the same order)
via an llvm.prefetch intrinsic. This changes speed only, never results.
The float32 distance kernel and the prefetch intrinsic live in kernel.py and
are shared with the KD-forest and LSH.

Deviations from the paper's pseudo-code, all following the reference
implementations (hnswlib, faiss):
  * Alg. 4 keeps all candidates when there are fewer than M of them.
  * The ef = 1 descent moves to the closest neighbour while that improves
    (identical result to SEARCH-LAYER with ef = 1, fewer distance evaluations).

Known property (not a bug): shrinking a full neighbour list can remove a
node's last in-link on layer 0, making it unreachable from the entry point
(see reachable_layer0()). This happens for points whose back-links were all
pruned, typically later copies in large groups of exact-duplicate vectors
(all at distance 0, so the smallest ids are kept) and outliers whose
heuristic kept a single neighbour. ef = n is exact only for queries whose
true neighbours are reachable.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
from numba import njit

from .common import SEED, ANNIndex
# The distance kernel and the prefetch helper are shared with kdtree.py and
# lsh.py (one kernel for all methods); imported under their historical names.
from .kernel import PF_HEAD as _PF_HEAD
from .kernel import l2 as _l2
from .kernel import prefetch as _prefetch
from .kernel import row_lines as _row_lines

_NB = dict(cache=True, nogil=True)
_FORMAT_VERSION = 1


# --------------------------------------------------------------------------- #
# binary heaps on preallocated arrays, keyed by (distance, id)
# --------------------------------------------------------------------------- #
@njit(**_NB)
def _less(d1, i1, d2, i2):
    return d1 < d2 or (d1 == d2 and i1 < i2)


# ---- W: max-heap (root = furthest element) -------------------------------- #
@njit(**_NB)
def _wpush(Wd, Wi, n, d, i):
    k = n
    while k > 0:
        p = (k - 1) >> 1
        if _less(Wd[p], Wi[p], d, i):
            Wd[k] = Wd[p]
            Wi[k] = Wi[p]
            k = p
        else:
            break
    Wd[k] = d
    Wi[k] = i
    return n + 1


@njit(**_NB)
def _wsift(Wd, Wi, n, d, i):
    """Put (d, i) at the root of a max-heap of size n and sift it down."""
    k = 0
    while True:
        c = 2 * k + 1
        if c >= n:
            break
        if c + 1 < n and _less(Wd[c], Wi[c], Wd[c + 1], Wi[c + 1]):
            c += 1
        if _less(d, i, Wd[c], Wi[c]):
            Wd[k] = Wd[c]
            Wi[k] = Wi[c]
            k = c
        else:
            break
    Wd[k] = d
    Wi[k] = i


@njit(**_NB)
def _wpop(Wd, Wi, n):
    n -= 1
    if n > 0:
        _wsift(Wd, Wi, n, Wd[n], Wi[n])
    return n


# ---- C: min-heap (root = nearest candidate) -------------------------------- #
@njit(**_NB)
def _cpush(Cd, Ci, n, d, i):
    k = n
    while k > 0:
        p = (k - 1) >> 1
        if _less(d, i, Cd[p], Ci[p]):
            Cd[k] = Cd[p]
            Ci[k] = Ci[p]
            k = p
        else:
            break
    Cd[k] = d
    Ci[k] = i
    return n + 1


@njit(**_NB)
def _csift(Cd, Ci, n, k, d, i):
    """Put (d, i) at position k of a min-heap of size n and sift it down."""
    while True:
        c = 2 * k + 1
        if c >= n:
            break
        if c + 1 < n and _less(Cd[c + 1], Ci[c + 1], Cd[c], Ci[c]):
            c += 1
        if _less(Cd[c], Ci[c], d, i):
            Cd[k] = Cd[c]
            Ci[k] = Ci[c]
            k = c
        else:
            break
    Cd[k] = d
    Ci[k] = i


@njit(**_NB)
def _cpop(Cd, Ci, n):
    n -= 1
    if n > 0:
        _csift(Cd, Ci, n, 0, Cd[n], Ci[n])
    return n


@njit(**_NB)
def _ccompact(Cd, Ci, n, wd, wi):
    """Drop candidates that are further than the furthest element of W.

    Such candidates can never be expanded (popping one ends SEARCH-LAYER), and
    every remaining candidate is still in W, so at most ef remain. This keeps
    the candidate heap within a fixed 2*ef + O(M0) array.
    """
    m = 0
    for t in range(n):
        if not _less(wd, wi, Cd[t], Ci[t]):
            Cd[m] = Cd[t]
            Ci[m] = Ci[t]
            m += 1
    for k in range(m // 2 - 1, -1, -1):
        _csift(Cd, Ci, m, k, Cd[k], Ci[k])
    return m


@njit(**_NB)
def _next_stamp(state, vis):
    """New visited-set id; O(1) except one O(cap) reset per 65,535 searches."""
    s = state[3] + 1
    if s > 65535:
        vis[:] = 0
        s = 1
    state[3] = s
    return s


# --------------------------------------------------------------------------- #
# Alg. 2  SEARCH-LAYER
# --------------------------------------------------------------------------- #
@njit(**_NB)
def _search_layer(X, Q, qi, lc, links0, deg0, uoff, lup, dup,
                  ep_d, ep_i, n_ep, ef, vis, stamp, Cd, Ci, Wd, Wi, B, cnt):
    """SEARCH-LAYER(q, ep, ef, lc) of Alg. 2.

    q = Q[qi]; ep = (ep_d, ep_i)[:n_ep] with their distances to q already known
    (distances to q do not depend on the layer, so they are never recomputed).
    Returns |W|; W is left as a max-heap in (Wd, Wi). cnt[0] += distance
    computations, cnt[1] += expanded nodes (hops). B: scratch of size >= M0.

    The neighbourhood of c is scanned in two passes: first the unvisited
    neighbours are collected (and marked visited) and their vectors
    prefetched, then their distances are computed in the same order. This is
    exactly the order of Alg. 2, so results are unchanged.
    """
    nlines = _row_lines(X)
    head = min(_PF_HEAD, nlines)
    nC = 0
    nW = 0
    for t in range(n_ep):                       # v <- ep; C <- ep; W <- ep
        e = ep_i[t]
        de = ep_d[t]
        vis[e] = stamp
        nC = _cpush(Cd, Ci, nC, de, e)
        if nW < ef:
            nW = _wpush(Wd, Wi, nW, de, e)
        elif _less(de, e, Wd[0], Wi[0]):
            _wsift(Wd, Wi, nW, de, e)
    capC = Cd.shape[0]
    nd = 0
    hops = 0
    while nC > 0:
        cd = Cd[0]                              # c <- nearest element of C
        ci = Ci[0]
        nC = _cpop(Cd, Ci, nC)
        if _less(Wd[0], Wi[0], cd, ci):         # c further than furthest of W
            break
        hops += 1
        if lc == 0:
            dg = deg0[ci]
            nb = links0[ci]
        else:
            r = uoff[ci] + lc - 1
            dg = dup[r]
            nb = lup[r]
        m = 0
        for j in range(dg):                     # for each e in neighbourhood(c)
            e = nb[j]
            if vis[e] != stamp:                 # if e not in v: v <- v + e
                vis[e] = stamp
                B[m] = e
                m += 1
                for t in range(head):
                    _prefetch(X, e, t)
        for t in range(m):
            e = B[t]
            if t + 1 < m:
                for ln in range(head, nlines):
                    _prefetch(X, B[t + 1], ln)
            de = _l2(X, e, Q, qi)
            nd += 1
            if nW < ef or _less(de, e, Wd[0], Wi[0]):
                if nC == capC:
                    nC = _ccompact(Cd, Ci, nC, Wd[0], Wi[0])
                nC = _cpush(Cd, Ci, nC, de, e)
                if nW < ef:
                    nW = _wpush(Wd, Wi, nW, de, e)
                else:                           # add e, remove furthest of W
                    _wsift(Wd, Wi, nW, de, e)
        if lc == 0 and nC > 0:                  # adjacency of the next c
            _prefetch(links0, Ci[0], 0)
            _prefetch(links0, Ci[0], 1)
    cnt[0] += nd
    cnt[1] += hops
    return nW


@njit(**_NB)
def _greedy_upper(X, Q, qi, cur, curd, top, bottom, uoff, lup, dup, vis, stamp, cnt):
    """Greedy descent = SEARCH-LAYER with ef = 1 on layers top, ..., bottom.

    Moves to the closest neighbour while that improves (as the reference
    implementation does). One visited stamp serves all these layers: a node
    evaluated on a higher layer is no closer than the node the descent
    continues from, so it could never improve the walk and skipping it changes
    nothing but the number of distance computations.
    """
    nd = 0
    hops = 0
    for lc in range(top, bottom - 1, -1):
        changed = True
        while changed:
            changed = False
            r = uoff[cur] + lc - 1
            hops += 1
            for j in range(dup[r]):
                e = lup[r, j]
                if vis[e] == stamp:
                    continue
                vis[e] = stamp
                de = _l2(X, e, Q, qi)
                nd += 1
                if _less(de, e, curd, cur):
                    curd = de
                    cur = e
                    changed = True
    cnt[0] += nd
    cnt[1] += hops
    return cur, curd


# --------------------------------------------------------------------------- #
# Alg. 4  SELECT-NEIGHBORS-HEURISTIC
# --------------------------------------------------------------------------- #
@njit(**_NB)
def _select_heuristic(X, Cd, Ci, nc, Mlim, Sd, Si, cnt):
    """Alg. 4 with extendCandidates = false, keepPrunedConnections = false.

    Candidates (Cd, Ci)[:nc] must be sorted ascending by (distance to base, id).
    A candidate e is kept iff it is closer to the base element than to every
    element already kept. Stops at Mlim kept. As in hnswlib and faiss, when
    there are fewer than Mlim candidates all of them are kept.
    Writes the result (ascending) to (Sd, Si) and returns its size.
    """
    if nc < Mlim:
        for t in range(nc):
            Sd[t] = Cd[t]
            Si[t] = Ci[t]
        return nc
    nsel = 0
    nd = 0
    for t in range(nc):
        if nsel >= Mlim:
            break
        e = Ci[t]
        de = Cd[t]
        good = True
        for s in range(nsel):
            dd = _l2(X, e, X, Si[s])
            nd += 1
            if dd < de:
                good = False
                break
        if good:
            Sd[nsel] = de
            Si[nsel] = e
            nsel += 1
    cnt[0] += nd
    return nsel


@njit(**_NB)
def _shrink(X, e, row, dg, q, dqe, Mmax, Td, Ti, Ud, Ui, cnt):
    """Alg. 1 lines 12-15: neighbourhood(e) = row[:dg] + {q} has Mmax + 1
    elements; replace it with SELECT-NEIGHBORS-HEURISTIC(e, eConn, Mmax).
    dqe = distance(q, e), already known from the search."""
    nlines = _row_lines(X)
    head = min(_PF_HEAD, nlines)
    for j in range(dg):
        for t in range(head):
            _prefetch(X, row[j], t)
    for j in range(dg):
        x = row[j]
        if j + 1 < dg:
            for ln in range(head, nlines):
                _prefetch(X, row[j + 1], ln)
        Td[j] = _l2(X, x, X, e)
        Ti[j] = x
    cnt[0] += dg
    Td[dg] = dqe
    Ti[dg] = q
    n = dg + 1
    for a in range(1, n):                       # insertion sort, n <= M0 + 1
        d = Td[a]
        i = Ti[a]
        b = a - 1
        while b >= 0 and _less(d, i, Td[b], Ti[b]):
            Td[b + 1] = Td[b]
            Ti[b + 1] = Ti[b]
            b -= 1
        Td[b + 1] = d
        Ti[b + 1] = i
    nd0 = cnt[0]
    nsel = _select_heuristic(X, Td, Ti, n, Mmax, Ud, Ui, cnt)
    cnt[3] += dg + (cnt[0] - nd0)
    for s in range(nsel):
        row[s] = Ui[s]
    for s in range(nsel, row.shape[0]):
        row[s] = -1
    return nsel


# --------------------------------------------------------------------------- #
# Alg. 1  INSERT
# --------------------------------------------------------------------------- #
@njit(**_NB)
def _insert(q, X, levels, links0, deg0, uoff, lup, dup, M, M0, efc, state, vis,
            Cd, Ci, Wd, Wi, Ed, Ei, Sd, Si, Td, Ti, Ud, Ui, B, cnt):
    lq = np.int64(levels[q])                    # l <- floor(-ln(U) mL), pre-drawn
    entry = state[0]
    L = state[1]
    if entry < 0:                               # first element
        state[0] = q
        state[1] = lq
        return
    # lines 5-7: greedy descent (ef = 1) from layer L to l + 1
    stamp = _next_stamp(state, vis)
    vis[entry] = stamp
    cur = entry
    curd = _l2(X, entry, X, q)
    cnt[0] += 1
    if L > lq:
        cur, curd = _greedy_upper(X, X, q, cur, curd, L, lq + 1, uoff, lup, dup, vis, stamp, cnt)
    Ed[0] = curd
    Ei[0] = cur
    nE = 1
    # lines 8-17: layers min(L, l) .. 0
    for lc in range(min(L, lq), -1, -1):
        stamp = _next_stamp(state, vis)
        nW = _search_layer(X, X, q, lc, links0, deg0, uoff, lup, dup,
                           Ed, Ei, nE, efc, vis, stamp, Cd, Ci, Wd, Wi, B, cnt)
        # W sorted ascending into (Ed, Ei); it is also ep for layer lc - 1 (line 17)
        nE = nW
        for t in range(nW - 1, -1, -1):
            Ed[t] = Wd[0]
            Ei[t] = Wi[0]
            nW = _wpop(Wd, Wi, nW)
        # line 10: neighbors <- SELECT-NEIGHBORS(q, W, M, lc)
        nd0 = cnt[0]
        nsel = _select_heuristic(X, Ed, Ei, nE, M, Sd, Si, cnt)
        cnt[2] += cnt[0] - nd0
        Mmax = M0 if lc == 0 else M
        # line 11: connections q -> neighbors ...
        if lc == 0:
            for s in range(nsel):
                links0[q, s] = Si[s]
            deg0[q] = nsel
        else:
            rq = uoff[q] + lc - 1
            for s in range(nsel):
                lup[rq, s] = Si[s]
            dup[rq] = nsel
        # ... and neighbors -> q, shrinking overflowing lists (lines 12-16)
        for s in range(nsel):
            e = Si[s]
            r = 0
            if lc == 0:
                row = links0[e]
                dg = deg0[e]
            else:
                r = uoff[e] + lc - 1
                row = lup[r]
                dg = dup[r]
            if dg < Mmax:
                row[dg] = q
                newdg = dg + 1
            else:
                newdg = _shrink(X, e, row, dg, q, Sd[s], Mmax, Td, Ti, Ud, Ui, cnt)
            if lc == 0:
                deg0[e] = newdg
            else:
                dup[r] = newdg
    if lq > L:                                  # line 18-19: new enter point
        state[0] = q
        state[1] = lq


@njit(**_NB)
def _add_range(X, start, stop, levels, links0, deg0, uoff, lup, dup, M, M0, efc,
               state, vis, cnt):
    """Insert points start, ..., stop-1 in id order (scratch allocated once)."""
    capC = 2 * efc + 2 * M0 + 8
    Cd = np.empty(capC, np.float32)
    Ci = np.empty(capC, np.int32)
    Wd = np.empty(efc + 1, np.float32)
    Wi = np.empty(efc + 1, np.int32)
    Ed = np.empty(efc + 1, np.float32)
    Ei = np.empty(efc + 1, np.int32)
    Sd = np.empty(M0 + 2, np.float32)
    Si = np.empty(M0 + 2, np.int32)
    Td = np.empty(M0 + 2, np.float32)
    Ti = np.empty(M0 + 2, np.int32)
    Ud = np.empty(M0 + 2, np.float32)
    Ui = np.empty(M0 + 2, np.int32)
    B = np.empty(M0 + 2, np.int32)
    for q in range(start, stop):
        _insert(q, X, levels, links0, deg0, uoff, lup, dup, M, M0, efc, state, vis,
                Cd, Ci, Wd, Wi, Ed, Ei, Sd, Si, Td, Ti, Ud, Ui, B, cnt)
        state[2] = q + 1


# --------------------------------------------------------------------------- #
# Alg. 5  K-NN-SEARCH
# --------------------------------------------------------------------------- #
@njit(**_NB)
def _knn(X, Q, K, ef, links0, deg0, uoff, lup, dup, state, vis, cnt):
    """K-NN-SEARCH(q, K, ef) of Alg. 5 for q = Q[0]; cnt = [ndist, hops]."""
    out_i = np.full(K, -1, np.int64)
    out_d = np.full(K, np.inf, np.float32)
    n = state[2]
    if n == 0:
        return out_i, out_d
    entry = state[0]
    L = state[1]
    stamp = _next_stamp(state, vis)
    vis[entry] = stamp
    cur = entry
    curd = _l2(X, entry, Q, 0)
    cnt[0] += 1
    if L >= 1:                                  # lines 4-6: ef = 1 down to layer 1
        cur, curd = _greedy_upper(X, Q, 0, cur, curd, L, 1, uoff, lup, dup, vis, stamp, cnt)
    M0 = links0.shape[1]
    capC = 2 * ef + 2 * M0 + 8
    Cd = np.empty(capC, np.float32)
    Ci = np.empty(capC, np.int32)
    Wd = np.empty(ef + 1, np.float32)
    Wi = np.empty(ef + 1, np.int32)
    Ed = np.empty(1, np.float32)
    Ei = np.empty(1, np.int32)
    B = np.empty(M0 + 2, np.int32)
    Ed[0] = curd
    Ei[0] = cur
    stamp = _next_stamp(state, vis)             # line 7: SEARCH-LAYER on layer 0
    nW = _search_layer(X, Q, 0, 0, links0, deg0, uoff, lup, dup,
                       Ed, Ei, 1, ef, vis, stamp, Cd, Ci, Wd, Wi, B, cnt)
    m = nW                                      # line 8: K nearest of W
    for t in range(m - 1, -1, -1):
        d = Wd[0]
        i = Wi[0]
        nW = _wpop(Wd, Wi, nW)
        if t < K:
            out_d[t] = d
            out_i[t] = i
    return out_i, out_d


@njit(**_NB)
def _search_layer_sorted(X, Q, lc, ep_i, ef, links0, deg0, uoff, lup, dup, state, vis, cnt):
    """Test hook: SEARCH-LAYER(Q[0], ep, ef, lc) with W returned sorted."""
    n_ep = ep_i.shape[0]
    Ed = np.empty(n_ep, np.float32)
    Ei = np.empty(n_ep, np.int32)
    for t in range(n_ep):
        Ei[t] = ep_i[t]
        Ed[t] = _l2(X, ep_i[t], Q, 0)
    cnt[0] += n_ep
    M0 = links0.shape[1]
    capC = 2 * max(ef, n_ep) + 2 * M0 + 8
    Cd = np.empty(capC, np.float32)
    Ci = np.empty(capC, np.int32)
    Wd = np.empty(ef + 1, np.float32)
    Wi = np.empty(ef + 1, np.int32)
    B = np.empty(M0 + 2, np.int32)
    stamp = _next_stamp(state, vis)
    nW = _search_layer(X, Q, 0, lc, links0, deg0, uoff, lup, dup,
                       Ed, Ei, n_ep, ef, vis, stamp, Cd, Ci, Wd, Wi, B, cnt)
    od = np.empty(nW, np.float32)
    oi = np.empty(nW, np.int64)
    m = nW
    for t in range(m - 1, -1, -1):
        od[t] = Wd[0]
        oi[t] = Wi[0]
        nW = _wpop(Wd, Wi, nW)
    return oi, od


@njit(**_NB)
def _greedy_layer(X, Q, lc, ep, links0, deg0, uoff, lup, dup, cnt):
    """Test hook: pure greedy walk (ef = 1, no visited set) on layer lc."""
    cur = ep
    curd = _l2(X, ep, Q, 0)
    cnt[0] += 1
    changed = True
    while changed:
        changed = False
        if lc == 0:
            dg = deg0[cur]
            nb = links0[cur]
        else:
            r = uoff[cur] + lc - 1
            dg = dup[r]
            nb = lup[r]
        for j in range(dg):
            e = nb[j]
            de = _l2(X, e, Q, 0)
            cnt[0] += 1
            if _less(de, e, curd, cur):
                curd = de
                cur = e
                changed = True
    return cur, curd


@njit(**_NB)
def _reachable0(links0, deg0, n, start):
    """Nodes of layer 0 reachable from `start` along out-links (BFS)."""
    seen = np.zeros(n, np.bool_)
    queue = np.empty(n, np.int64)
    if n == 0:
        return seen
    seen[start] = True
    queue[0] = start
    head = 0
    tail = 1
    while head < tail:
        c = queue[head]
        head += 1
        for j in range(deg0[c]):
            e = links0[c, j]
            if not seen[e]:
                seen[e] = True
                queue[tail] = e
                tail += 1
    return seen


# --------------------------------------------------------------------------- #
# deterministic levels
# --------------------------------------------------------------------------- #
def draw_levels(seed: int, start: int, stop: int, mL: float) -> np.ndarray:
    """Levels of points start..stop-1: floor(-ln(U) * mL), U uniform in (0, 1].

    U for point i is a counter-based hash (SplitMix64) of (seed, i), so the
    level of a point depends only on (seed, id), never on how many points are
    inserted or in what chunks. P(level >= l) = exp(-l / mL) = M^-l.
    """
    with np.errstate(over="ignore"):
        i = np.arange(start, stop, dtype=np.uint64)
        z = np.uint64(int(seed) & 0xFFFFFFFFFFFFFFFF) + (i + np.uint64(1)) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    u = ((z >> np.uint64(11)).astype(np.float64) + 1.0) * (1.0 / 9007199254740992.0)  # (0, 1]
    lev = np.floor(-np.log(u) * mL)
    return lev.astype(np.int8)


# --------------------------------------------------------------------------- #
# the index
# --------------------------------------------------------------------------- #
class HNSW(ANNIndex):
    """HNSW index (Malkov and Yashunin, Alg. 1-5). budget = efSearch."""

    name = "hnsw"
    budget_name = "ef_search"

    def __init__(self, M: int = 16, ef_construction: int = 200, seed: int = SEED):
        if int(M) < 2:
            raise ValueError("M must be >= 2 (mL = 1/ln M)")
        if int(ef_construction) < 1:
            raise ValueError("ef_construction must be >= 1")
        self.M = int(M)
        self.M0 = 2 * self.M
        self.ef_construction = int(ef_construction)
        self.seed = int(seed)
        self.mL = 1.0 / math.log(self.M)
        self._reset()

    # ------------------------------------------------------------------ state
    def _reset(self):
        self.X = None
        self.d = None
        self.n = 0
        self.cap = 0
        self.rows = 0                                   # used rows of lup/dup
        self.levels = np.zeros(0, np.int8)
        self.links0 = np.full((0, self.M0), -1, np.int32)
        self.deg0 = np.zeros(0, np.int32)
        self.uoff = np.full(0, -1, np.int32)
        self.lup = np.full((0, self.M), -1, np.int32)
        self.dup = np.zeros(0, np.int32)
        self.vis = np.zeros(0, np.uint16)
        self.state = np.array([-1, -1, 0, 0], np.int64)  # entry, max level, n, stamp
        self._cnt = np.zeros(2, np.int64)
        self.build_ndist = 0
        self.build_ndist_select = 0     # part of build_ndist spent in Alg. 4 for new nodes
        self.build_ndist_shrink = 0     # part of build_ndist spent shrinking neighbour lists
        self.build_seconds = 0.0
        self.ndist_total = 0
        self.last_ndist = 0
        self.last_hops = 0

    @property
    def entry_point(self) -> int:
        return int(self.state[0])

    @property
    def max_level(self) -> int:
        return int(self.state[1])

    def params(self) -> dict:
        return {"M": self.M, "M0": self.M0, "ef_construction": self.ef_construction,
                "mL": self.mL, "seed": self.seed}

    @staticmethod
    def _as_data(X):
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("X must be 2-D (n, d)")
        if X.dtype != np.float32 or not X.flags.c_contiguous:
            X = np.ascontiguousarray(X, dtype=np.float32)
        return X

    def _fingerprint_idx(self, n):
        return np.unique(np.linspace(0, n - 1, num=min(n, 33)).astype(np.int64)) if n > 0 else np.zeros(0, np.int64)

    def _check_same_data(self, X):
        if self.d is not None and X.shape[1] != self.d:
            raise ValueError(f"X has d={X.shape[1]}, index has d={self.d}")
        if X.shape[0] < self.n:
            raise ValueError(f"X has {X.shape[0]} rows but {self.n} points are indexed")
        if self.X is not None and X is not self.X and self.n > 0:
            idx = self._fingerprint_idx(self.n)
            if not np.array_equal(X[idx], self.X[idx]):
                raise ValueError("add() must be called with the same full array X each time "
                                 "(rows of the indexed prefix differ)")

    def _grow(self, upto, N):
        """Capacity for at least `upto` points: exactly `upto` for large steps,
        x1.5 (capped at N = len(X)) for small ones."""
        if upto <= self.cap:
            return
        new_cap = upto if self.cap == 0 else max(upto, min(N, int(self.cap * 1.5)))
        n = self.n

        def grow(a, shape, fill):
            b = np.full(shape, fill, a.dtype)
            b[:n] = a[:n]
            return b

        self.levels = grow(self.levels, new_cap, 0)
        self.links0 = grow(self.links0, (new_cap, self.M0), -1)
        self.deg0 = grow(self.deg0, new_cap, 0)
        self.uoff = grow(self.uoff, new_cap, -1)
        self.vis = np.zeros(new_cap, np.uint16)
        self.state[3] = 0
        self.cap = new_cap

    def _grow_rows(self, need):
        if need <= self.lup.shape[0]:
            return
        new_rows = max(need, int(self.lup.shape[0] * 1.5))
        lup = np.full((new_rows, self.M), -1, np.int32)
        dup = np.zeros(new_rows, np.int32)
        lup[: self.rows] = self.lup[: self.rows]
        dup[: self.rows] = self.dup[: self.rows]
        self.lup, self.dup = lup, dup

    # ---------------------------------------------------------------- building
    def build(self, X) -> None:
        """Build from scratch over all rows of X: exactly add(X, len(X))."""
        self._reset()
        self.add(X, None)

    def add(self, X, upto=None, progress=None, chunk: int = 20_000) -> None:
        """Insert points [self.n, upto) of X (Alg. 1, in id order).

        X must be the same full array on every call (a different object with
        identical rows is accepted; a few rows of the indexed prefix are
        compared). upto=None means len(X).
        progress: None, True (print to stderr) or a callable f(n_inserted,
        elapsed_seconds) called after every `chunk` insertions.
        """
        X = self._as_data(X)
        self._check_same_data(X)
        N = X.shape[0]
        upto = N if upto is None else int(upto)
        if upto > N:
            raise ValueError(f"upto={upto} > len(X)={N}")
        if upto < self.n:
            raise ValueError(f"upto={upto} < already inserted n={self.n}")
        self.X = X
        self.d = X.shape[1]
        if upto == self.n:
            return
        n0 = self.n
        self._grow(upto, N)
        lev = draw_levels(self.seed, n0, upto, self.mL)
        self.levels[n0:upto] = lev
        lev64 = lev.astype(np.int64)
        need = int(lev64.sum())
        self._grow_rows(self.rows + need)
        off = self.rows + np.cumsum(lev64) - lev64
        self.uoff[n0:upto] = np.where(lev64 > 0, off, -1).astype(np.int32)
        self.rows += need

        cnt = np.zeros(4, np.int64)
        t0 = time.perf_counter()
        start = n0
        chunk = max(1, int(chunk))
        while start < upto:
            stop = min(upto, start + chunk)
            _add_range(X, start, stop, self.levels, self.links0, self.deg0, self.uoff,
                       self.lup, self.dup, self.M, self.M0, self.ef_construction,
                       self.state, self.vis, cnt)
            self.n = stop
            start = stop
            if progress is not None:
                el = time.perf_counter() - t0
                if callable(progress):
                    progress(self.n, el)
                elif progress:
                    print(f"[hnsw] inserted {self.n:,}/{upto:,}  {el:,.1f} s  "
                          f"build_ndist {self.build_ndist + int(cnt[0]):,}", file=sys.stderr, flush=True)
        self.build_seconds += time.perf_counter() - t0
        self.build_ndist += int(cnt[0])
        self.build_ndist_select += int(cnt[2])
        self.build_ndist_shrink += int(cnt[3])
        assert int(self.state[2]) == self.n

    # ---------------------------------------------------------------- querying
    def query(self, q, K: int, budget=None):
        K = int(K)
        if K < 1:
            raise ValueError("K must be >= 1")
        n = self.n
        if budget is None:
            ef = max(n, K, 1)
        else:
            ef = max(int(budget), K)
        if self.X is None:
            return np.full(K, -1, np.int64), np.full(K, np.inf, np.float32)
        Q = np.ascontiguousarray(q, dtype=np.float32).reshape(1, -1)
        cnt = self._cnt
        cnt[0] = 0
        cnt[1] = 0
        ids, dists = _knn(self.X, Q, K, ef, self.links0, self.deg0, self.uoff,
                          self.lup, self.dup, self.state, self.vis, cnt)
        nd = int(cnt[0])
        self.last_ndist = nd
        self.last_hops = int(cnt[1])
        self.ndist_total += nd
        return ids, dists

    # ---------------------------------------------------------- introspection
    def neighbors(self, i: int, layer: int = 0) -> np.ndarray:
        """Adjacency list of point i on `layer` (empty if level(i) < layer)."""
        i = int(i)
        if layer == 0:
            return self.links0[i, : self.deg0[i]].copy()
        if self.levels[i] < layer:
            return np.zeros(0, np.int32)
        r = self.uoff[i] + layer - 1
        return self.lup[r, : self.dup[r]].copy()

    def search_layer(self, q, ep_ids, ef: int, layer: int = 0):
        """Test hook: SEARCH-LAYER(q, ep, ef, layer) -> (ids, dists) sorted ascending."""
        Q = np.ascontiguousarray(q, dtype=np.float32).reshape(1, -1)
        ep = np.asarray(ep_ids, dtype=np.int64).reshape(-1)
        cnt = np.zeros(2, np.int64)
        return _search_layer_sorted(self.X, Q, int(layer), ep, int(ef), self.links0, self.deg0,
                                    self.uoff, self.lup, self.dup, self.state, self.vis, cnt)

    def greedy_layer(self, q, ep: int, layer: int = 0):
        """Test hook: plain greedy walk on one layer from ep -> (id, dist)."""
        Q = np.ascontiguousarray(q, dtype=np.float32).reshape(1, -1)
        cnt = np.zeros(2, np.int64)
        i, d = _greedy_layer(self.X, Q, int(layer), int(ep), self.links0, self.deg0,
                             self.uoff, self.lup, self.dup, cnt)
        return int(i), float(d)

    def descend(self, q):
        """Entry point of layer 0 for q: the greedy descent of Alg. 5, lines 4-6."""
        Q = np.ascontiguousarray(q, dtype=np.float32).reshape(1, -1)
        e = self.entry_point
        for lc in range(self.max_level, 0, -1):
            e, _ = self.greedy_layer(Q[0], e, lc)
        return e

    def reachable_layer0(self) -> np.ndarray:
        """Boolean mask of points reachable from the entry point on layer 0."""
        if self.n == 0:
            return np.zeros(0, bool)
        return _reachable0(self.links0, self.deg0, self.n, self.entry_point)

    def stats(self) -> dict:
        n, rows = self.n, self.rows
        owned = [self.levels[:n], self.links0[:n], self.deg0[:n], self.uoff[:n],
                 self.lup[:rows], self.dup[:rows], self.vis[:n], self.state]
        allocated = [self.levels, self.links0, self.deg0, self.uoff, self.lup, self.dup,
                     self.vis, self.state]
        lev = self.levels[:n].astype(np.int64)
        exact = np.bincount(lev) if n else np.zeros(0, np.int64)
        on_layer = np.cumsum(exact[::-1])[::-1] if n else exact
        return {
            "index_bytes": int(sum(a.nbytes for a in owned)),
            "allocated_bytes": int(sum(a.nbytes for a in allocated)),
            "params": self.params(),
            "n": int(n),
            "d": None if self.d is None else int(self.d),
            "max_level": self.max_level,
            "entry_point": self.entry_point,
            "points_with_level": [int(c) for c in exact],      # level == l
            "points_on_layer": [int(c) for c in on_layer],     # level >= l
            "mean_degree0": float(self.deg0[:n].mean()) if n else 0.0,
            "mean_degree_upper": float(self.dup[:rows].mean()) if rows else 0.0,
            "build_ndist": int(self.build_ndist),
            "build_ndist_select": int(self.build_ndist_select),
            "build_ndist_shrink": int(self.build_ndist_shrink),
            "build_seconds": float(self.build_seconds),
            "ndist_total": int(self.ndist_total),
            "last_ndist": int(self.last_ndist),
            "last_hops": int(self.last_hops),
        }

    # ------------------------------------------------------------ persistence
    def save(self, path) -> None:
        """Write the index (not X) to a single .npz, atomically (tmp + rename)."""
        path = os.fspath(path)
        n, rows = self.n, self.rows
        fp_idx = self._fingerprint_idx(n)
        fp_rows = self.X[fp_idx] if (self.X is not None and n) else np.zeros((0, self.d or 0), np.float32)
        meta = {"format_version": _FORMAT_VERSION, "params": self.params(), "n": n,
                "d": self.d, "rows": rows, "build_ndist": int(self.build_ndist),
                "build_seconds": float(self.build_seconds)}
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            np.savez(f, meta=np.array(json.dumps(meta)), state=self.state,
                     levels=self.levels[:n], links0=self.links0[:n], deg0=self.deg0[:n],
                     uoff=self.uoff[:n], lup=self.lup[:rows], dup=self.dup[:rows],
                     fp_idx=fp_idx, fp_rows=fp_rows)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    @classmethod
    def load(cls, path, X) -> "HNSW":
        """Load an index saved by save(); X must be the array it was built on
        (or any array whose first n rows are identical, e.g. the full corpus)."""
        with np.load(os.fspath(path), allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            if meta["format_version"] != _FORMAT_VERSION:
                raise ValueError(f"unsupported format version {meta['format_version']}")
            p = meta["params"]
            self = cls(M=p["M"], ef_construction=p["ef_construction"], seed=p["seed"])
            n, rows = int(meta["n"]), int(meta["rows"])
            X = cls._as_data(X)
            if meta["d"] is not None and X.shape[1] != meta["d"]:
                raise ValueError(f"X has d={X.shape[1]}, saved index has d={meta['d']}")
            if X.shape[0] < n:
                raise ValueError(f"X has {X.shape[0]} rows, saved index has n={n}")
            fp_idx = z["fp_idx"]
            if fp_idx.size and not np.array_equal(X[fp_idx], z["fp_rows"]):
                raise ValueError("X does not match the data the index was built on")
            self.levels = np.array(z["levels"], np.int8)
            self.links0 = np.ascontiguousarray(z["links0"], np.int32)
            self.deg0 = np.array(z["deg0"], np.int32)
            self.uoff = np.array(z["uoff"], np.int32)
            self.lup = np.ascontiguousarray(z["lup"], np.int32).reshape(-1, self.M)
            self.dup = np.array(z["dup"], np.int32)
            self.state = np.array(z["state"], np.int64)
        self.n = n
        self.cap = n
        self.rows = rows
        self.d = meta["d"]
        self.X = X
        self.vis = np.zeros(n, np.uint16)
        self.state[3] = 0
        self.build_ndist = int(meta["build_ndist"])
        self.build_seconds = float(meta["build_seconds"])
        return self
