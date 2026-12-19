"""Approximate randomized KD-trees (Silpa-Anan & Hartley, CVPR 2008).

Several randomized KD-trees are built over the same data. Each node splits on
a dimension drawn uniformly at random from the ``top_dims`` dimensions of
highest variance (computed over ALL points of the node), at the median, so the
children have floor(m/2) and ceil(m/2) points. A query descends every tree and
then keeps popping the most promising unexplored branch from ONE priority
queue shared by all trees, until ``budget`` leaves (over all trees together)
have been examined.

Heap key / lower bound
----------------------
The key of a branch is the squared distance from q to that branch's cell
(the axis-aligned box defined by the splits on the path from the root). It is
maintained incrementally as in Arya & Mount: when the far child of a split on
dimension j is pushed, its key is

    bound(parent) - off_j^2 + (q_j - split)^2

where off_j is q's current offset from the parent's cell along j. This is the
sum of squared distances to the splitting hyperplanes crossed, except that a
dimension crossed several times on the path counts only once (with its
largest offset). Plainly adding every crossed hyperplane (as FLANN does) can
overestimate the distance when a dimension is split twice on one path, which
would make budget=None search inexact. When a branch is popped, the per-dim
offsets of its cell are rebuilt by walking up the parent pointers
(O(depth) work).

Storage
-------
All trees are stored in one set of flat node arrays (global node ids, tree t
occupies nodes [node_offset[t], node_offset[t+1])), plus one concatenated
permutation of point ids ``perm`` of length n_trees * n; a node owns
perm[start:end]. Children of a node are allocated consecutively
(right = left + 1). Leaves have child == -1 and split_dim == -1.

Point distances use the float32 kernel shared by all methods (kernel.l2);
results are ordered by (float32 distance, id), ties broken by smaller id.
Cell bounds / heap keys stay in float64.

Pruning with float32 distances
------------------------------
A branch is skipped (not pushed, or ends the search when popped) only if its
float64 key exceeds  kprune = kth * (1 + 2 gamma) + 2 d 2^-126,  where kth is
the float32 K-th best distance and gamma = kernel.l2_rel_error(d) (2.3e-5 for
d = 384) bounds the relative error of the float32 kernel for ANY summation
order. For a point p in the cell, l2(p) >= exact(p) (1 - gamma) - 2 d 2^-126
(the last term covers underflow: d squares and d - 1 additions, each losing
less than 2^-126 even with flush-to-zero) and exact(p) >= key
up to a float64 rounding of ~1e-15 relative, so key > kprune implies
l2(p) > kth: the cell cannot hold a better or tied point. The factor 2 absorbs
1 / (1 - gamma) and all float64 roundings of the key and of kprune itself.

The per-index stamp array used to deduplicate points across trees makes
query() NOT thread-safe on a shared index object.
"""
from __future__ import annotations

import time

import numpy as np
from numba import njit

from .common import SEED, ANNIndex
from .kernel import PF_HEAD, l2, l2_rel_error, prefetch, row_lines

_INF = np.inf


# --------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------
@njit(cache=True)
def _select_kth(keys, ids, lo, hi, k):
    """Rearrange keys[lo:hi] (and ids alongside) so keys[k] is the value of
    rank k, keys[lo:k] <= keys[k] <= keys[k+1:hi]. Expected linear time:
    random pivot (Numba's seeded generator) and 3-way partition, so many equal
    keys are handled in linear time too."""
    l = lo
    r = hi - 1
    while r > l:
        pivot = keys[l + np.random.randint(0, r - l + 1)]
        lt = l
        i = l
        gt = r
        while i <= gt:
            v = keys[i]
            if v < pivot:
                keys[i] = keys[lt]
                keys[lt] = v
                t = ids[i]
                ids[i] = ids[lt]
                ids[lt] = t
                lt += 1
                i += 1
            elif v > pivot:
                keys[i] = keys[gt]
                keys[gt] = v
                t = ids[i]
                ids[i] = ids[gt]
                ids[gt] = t
                gt -= 1
            else:
                i += 1
        # [l, lt) < pivot, [lt, gt] == pivot, (gt, r] > pivot
        if k < lt:
            r = lt - 1
        elif k > gt:
            l = gt + 1
        else:
            return


@njit(cache=True)
def _build_tree(X, leaf_size, top_dims, seed):
    """Build one randomized KD-tree. Nodes are processed in allocation (BFS)
    order, so no recursion and no explicit stack are needed."""
    np.random.seed(seed)
    n, d = X.shape
    min_leaf = max(1, (leaf_size + 1) // 2)
    cap = 2 * (n // min_leaf + 1) + 1
    split_dim = np.full(cap, -1, np.int32)
    split_val = np.zeros(cap, np.float32)
    child = np.full(cap, -1, np.int32)
    start = np.zeros(cap, np.int32)
    end = np.zeros(cap, np.int32)
    parent = np.full(cap, -1, np.int32)
    depth = np.zeros(cap, np.int32)

    perm = np.arange(n).astype(np.int32)
    keys = np.empty(n, np.float32)
    s1 = np.zeros(d, np.float64)
    s2 = np.zeros(d, np.float64)
    tv = min(top_dims, d)
    top_val = np.empty(tv, np.float64)
    top_idx = np.empty(tv, np.int64)

    start[0] = 0
    end[0] = n
    n_alloc = 1
    coord_ops = 0
    i = 0
    while i < n_alloc:
        st = start[i]
        en = end[i]
        m = en - st
        if m <= leaf_size:
            i += 1
            continue
        # ---- variance of every dimension over all m points (shifted sums)
        for j in range(d):
            s1[j] = 0.0
            s2[j] = 0.0
        ref = perm[st]
        for p in range(st, en):
            row = perm[p]
            for j in range(d):
                v = np.float64(X[row, j]) - np.float64(X[ref, j])
                s1[j] += v
                s2[j] += v * v
        coord_ops += m * d
        # ---- top `tv` dimensions by variance (ties -> smaller dim index)
        nt = 0
        for j in range(d):
            mu = s1[j] / m
            var = s2[j] / m - mu * mu
            if nt < tv:
                pos = nt
                nt += 1
            elif var > top_val[tv - 1]:
                pos = tv - 1
            else:
                continue
            while pos > 0 and top_val[pos - 1] < var:
                top_val[pos] = top_val[pos - 1]
                top_idx[pos] = top_idx[pos - 1]
                pos -= 1
            top_val[pos] = var
            top_idx[pos] = j
        dim = top_idx[np.random.randint(0, tv)]
        # ---- median split
        for p in range(st, en):
            keys[p] = X[perm[p], dim]
        k = st + m // 2
        _select_kth(keys, perm, st, en, k)
        left_max = keys[st]
        for p in range(st + 1, k):
            if keys[p] > left_max:
                left_max = keys[p]
        # midpoint of the gap; lies in [left_max, keys[k]] (monotone rounding)
        split = np.float32((np.float64(left_max) + np.float64(keys[k])) * 0.5)
        c = n_alloc
        n_alloc += 2
        split_dim[i] = dim
        split_val[i] = split
        child[i] = c
        start[c] = st
        end[c] = k
        start[c + 1] = k
        end[c + 1] = en
        parent[c] = i
        parent[c + 1] = i
        depth[c] = depth[i] + 1
        depth[c + 1] = depth[i] + 1
        i += 1

    dmin = 1 << 30
    dmax = 0
    for v in range(n_alloc):
        if child[v] < 0:
            if depth[v] < dmin:
                dmin = depth[v]
            if depth[v] > dmax:
                dmax = depth[v]
    return (split_dim[:n_alloc].copy(), split_val[:n_alloc].copy(),
            child[:n_alloc].copy(), start[:n_alloc].copy(), end[:n_alloc].copy(),
            parent[:n_alloc].copy(), perm, coord_ops, dmin, dmax)


# --------------------------------------------------------------------------
# query
# --------------------------------------------------------------------------
@njit(cache=True)
def _rebuild_off(node, qd, split_dim, split_val, child, parent,
                 lo, hi, off2, mark, touched, ntouched):
    """Reset the previous cell, then compute q's squared per-dimension offsets
    from the cell of `node` (walk up the parent pointers). Returns
    (new ntouched, bound = sum of off2)."""
    for t in range(ntouched):
        j = touched[t]
        off2[j] = 0.0
        lo[j] = -_INF
        hi[j] = _INF
        mark[j] = False
    ntouched = 0
    c = node
    p = parent[c]
    while p >= 0:
        j = split_dim[p]
        s = np.float64(split_val[p])
        if not mark[j]:
            mark[j] = True
            touched[ntouched] = j
            ntouched += 1
        if c == child[p]:  # left child: x_j <= s
            if s < hi[j]:
                hi[j] = s
        else:  # right child: x_j >= s
            if s > lo[j]:
                lo[j] = s
        c = p
        p = parent[p]
    bound = 0.0
    for t in range(ntouched):
        j = touched[t]
        v = qd[j]
        o = 0.0
        if v < lo[j]:
            o = lo[j] - v
        elif v > hi[j]:
            o = v - hi[j]
        off2[j] = o * o
        bound += o * o
    return ntouched, bound


@njit(cache=True)
def _cell_lower_bound(q, node, split_dim, split_val, child, parent):
    """Squared distance from q to the cell of `node` (testing helper; same
    computation the query uses when it pops a branch)."""
    d = q.shape[0]
    qd = q.astype(np.float64)
    lo = np.full(d, -_INF)
    hi = np.full(d, _INF)
    off2 = np.zeros(d)
    mark = np.zeros(d, np.bool_)
    touched = np.empty(d, np.int64)
    _, b = _rebuild_off(node, qd, split_dim, split_val, child, parent,
                        lo, hi, off2, mark, touched, 0)
    return b


@njit(cache=True)
def _query(X, q, K, budget, roots, split_dim, split_val, child, start, end,
           parent, perm, stamp, sval, rec_nodes, rec_bounds, buf):
    n, d = X.shape
    nlines = row_lines(X)
    head = min(PF_HEAD, nlines)
    n_trees = roots.shape[0]
    qd = q.astype(np.float64)   # cell bounds / heap keys: float64
    Q = q.reshape((1, d))       # point distances: shared float32 kernel
    # conservative pruning threshold kprune >= kth (see module docstring)
    slack_rel = 1.0 + 2.0 * l2_rel_error(d)
    slack_abs = 2.0 * d * 1.1754943508222875e-38      # 2 d 2^-126

    # K-best bounded max-heap on (float32 dist, id)
    kd = np.full(K, np.inf, np.float32)
    ki = np.full(K, -1, np.int64)
    ksize = 0
    kth = _INF  # current K-th best distance (inf until K points seen)
    kprune = _INF

    # shared min-heap of branches: (key, node)
    cap = 256
    hb = np.empty(cap, np.float64)
    hn = np.empty(cap, np.int32)
    hsize = 0
    # roots get negative keys so every tree is descended first, in order
    for t in range(n_trees):
        hb[hsize] = -np.float64(n_trees - t)
        hn[hsize] = roots[t]
        hsize += 1  # increasing keys: already a valid heap

    lo = np.full(d, -_INF)
    hi = np.full(d, _INF)
    off2 = np.zeros(d)
    mark = np.zeros(d, np.bool_)
    touched = np.empty(d, np.int64)
    ntouched = 0

    leaves = 0
    nd = 0
    nrec = 0
    rec_cap = rec_nodes.shape[0]
    done = False
    while hsize > 0 and not done:
        # ---- pop min
        key = hb[0]
        node = hn[0]
        hsize -= 1
        if hsize > 0:
            lk = hb[hsize]
            ln = hn[hsize]
            pos = 0
            while True:
                cpos = 2 * pos + 1
                if cpos >= hsize:
                    break
                if cpos + 1 < hsize and hb[cpos + 1] < hb[cpos]:
                    cpos += 1
                if hb[cpos] < lk:
                    hb[pos] = hb[cpos]
                    hn[pos] = hn[cpos]
                    pos = cpos
                else:
                    break
            hb[pos] = lk
            hn[pos] = ln
        if key > kprune:  # no unexplored cell can improve the result
            break
        # rebuild q's offsets from this cell; bound = exact cell distance
        ntouched, bound = _rebuild_off(node, qd, split_dim, split_val, child,
                                       parent, lo, hi, off2, mark, touched,
                                       ntouched)
        # ---- descend to a leaf, pushing far children
        while child[node] >= 0:
            j = split_dim[node]
            diff = qd[j] - np.float64(split_val[node])
            c = child[node]
            if diff < 0.0:
                near = c
                far = c + 1
            else:
                near = c + 1
                far = c
            fb = bound - off2[j] + diff * diff
            if fb <= kprune:
                if hsize == cap:
                    cap *= 2
                    nb = np.empty(cap, np.float64)
                    nn = np.empty(cap, np.int32)
                    nb[:hsize] = hb[:hsize]
                    nn[:hsize] = hn[:hsize]
                    hb = nb
                    hn = nn
                pos = hsize
                hsize += 1
                while pos > 0:
                    pp = (pos - 1) >> 1
                    if hb[pp] > fb:
                        hb[pos] = hb[pp]
                        hn[pos] = hn[pp]
                        pos = pp
                    else:
                        break
                hb[pos] = fb
                hn[pos] = far
                if nrec < rec_cap:
                    rec_nodes[nrec] = far
                    rec_bounds[nrec] = fb
                    nrec += 1
            node = near
        # ---- examine leaf
        if budget >= 0 and leaves >= budget:
            done = True
            break
        leaves += 1
        # pass 1: the leaf's points not seen yet (in leaf order); prefetch
        # the first lines of their rows. pass 2: distances in the same order,
        # prefetching the rest of the next row (as SEARCH-LAYER in hnsw.py).
        # Speed only: the same points are evaluated in the same order.
        m = 0
        for p in range(start[node], end[node]):
            pid = perm[p]
            if stamp[pid] != sval:
                stamp[pid] = sval
                buf[m] = pid
                m += 1
                for t in range(head):
                    prefetch(X, pid, t)
        for b in range(m):
            pid = np.int64(buf[b])
            if b + 1 < m:
                for ln in range(head, nlines):
                    prefetch(X, buf[b + 1], ln)
            dist = l2(X, pid, Q, 0)
            nd += 1
            if ksize < K:
                pos = ksize
                ksize += 1
            elif dist < kd[0] or (dist == kd[0] and pid < ki[0]):
                # replace the root, sift down
                pos = 0
                while True:
                    cpos = 2 * pos + 1
                    if cpos >= K:
                        break
                    if cpos + 1 < K and (kd[cpos + 1] > kd[cpos] or (
                            kd[cpos + 1] == kd[cpos] and ki[cpos + 1] > ki[cpos])):
                        cpos += 1
                    if kd[cpos] > dist or (kd[cpos] == dist and ki[cpos] > pid):
                        kd[pos] = kd[cpos]
                        ki[pos] = ki[cpos]
                        pos = cpos
                    else:
                        break
                kd[pos] = dist
                ki[pos] = pid
                if ksize == K:
                    kth = np.float64(kd[0])
                    kprune = kth * slack_rel + slack_abs
                continue
            else:
                continue
            # sift up (heap not yet full)
            while pos > 0:
                pp = (pos - 1) >> 1
                if kd[pp] < dist or (kd[pp] == dist and ki[pp] < pid):
                    kd[pos] = kd[pp]
                    ki[pos] = ki[pp]
                    pos = pp
                else:
                    break
            kd[pos] = dist
            ki[pos] = pid
            if ksize == K:
                kth = np.float64(kd[0])
                kprune = kth * slack_rel + slack_abs
        if budget >= 0 and leaves >= budget:
            done = True

    # ---- heap-sort the K best into ascending (dist, id) order
    out_i = np.full(K, -1, np.int64)
    out_d = np.full(K, np.inf, np.float32)
    m = ksize
    while m > 0:
        out_i[m - 1] = ki[0]
        out_d[m - 1] = kd[0]
        m -= 1
        if m == 0:
            break
        ld = kd[m]
        li = ki[m]
        pos = 0
        while True:
            cpos = 2 * pos + 1
            if cpos >= m:
                break
            if cpos + 1 < m and (kd[cpos + 1] > kd[cpos] or (
                    kd[cpos + 1] == kd[cpos] and ki[cpos + 1] > ki[cpos])):
                cpos += 1
            if kd[cpos] > ld or (kd[cpos] == ld and ki[cpos] > li):
                kd[pos] = kd[cpos]
                ki[pos] = ki[cpos]
                pos = cpos
            else:
                break
        kd[pos] = ld
        ki[pos] = li
    return out_i, out_d, leaves, nd, nrec


# --------------------------------------------------------------------------
# index class
# --------------------------------------------------------------------------
class RandomizedKDForest(ANNIndex):
    """Forest of randomized KD-trees searched with one shared priority queue.

    budget = maximum number of leaves examined over all trees together;
    budget=None searches until the queue is empty or its smallest key exceeds
    the current K-th best distance, which returns the exact top-K.
    """

    name = "kdtree"
    budget_name = "leaf_budget"

    def __init__(self, n_trees: int = 8, leaf_size: int = 16, top_dims: int = 5,
                 seed: int = SEED):
        if n_trees < 1 or leaf_size < 1 or top_dims < 1:
            raise ValueError("n_trees, leaf_size and top_dims must be >= 1")
        self.n_trees = int(n_trees)
        self.leaf_size = int(leaf_size)
        self.top_dims = int(top_dims)
        self.seed = int(seed)
        self.ndist_total = 0
        self.last_leaves = 0
        self.last_ndist = 0
        self.X = None

    # ---------------------------------------------------------------- build
    def build(self, X) -> None:
        X = np.asarray(X)
        if X.dtype != np.float32 or not X.flags.c_contiguous or X.ndim != 2:
            raise ValueError("X must be a C-contiguous float32 (n, d) array")
        n, d = X.shape
        if n < 1:
            raise ValueError("empty data")
        if self.n_trees * n >= 2**31:
            raise ValueError("n_trees * n must fit in int32")
        t0 = time.perf_counter()
        parts = []
        coord_ops = 0
        dmins, dmaxs = [], []
        for t in range(self.n_trees):
            tseed = (self.seed * 1_000_003 + 7919 * t + 17) % (2**32)
            res = _build_tree(X, self.leaf_size, self.top_dims, tseed)
            parts.append(res[:7])
            coord_ops += int(res[7])
            dmins.append(int(res[8]))
            dmaxs.append(int(res[9]))
        sizes = [p[0].shape[0] for p in parts]
        node_offset = np.zeros(self.n_trees + 1, np.int64)
        node_offset[1:] = np.cumsum(sizes)
        if node_offset[-1] >= 2**31:
            raise ValueError("too many nodes for int32")
        split_dim, split_val, child, start, end, parent = [], [], [], [], [], []
        for t, (sd, sv, ch, st, en, pa, pe) in enumerate(parts):
            off = np.int32(node_offset[t])
            split_dim.append(sd)
            split_val.append(sv)
            child.append(np.where(ch >= 0, ch + off, -1).astype(np.int32))
            parent.append(np.where(pa >= 0, pa + off, -1).astype(np.int32))
            start.append((st + np.int32(t * n)).astype(np.int32))
            end.append((en + np.int32(t * n)).astype(np.int32))
        self.split_dim = np.concatenate(split_dim)
        self.split_val = np.concatenate(split_val)
        self.child = np.concatenate(child)
        self.parent = np.concatenate(parent)
        self.start = np.concatenate(start)
        self.end = np.concatenate(end)
        self.perm = np.concatenate([p[6] for p in parts])
        del parts, split_dim, split_val, child, parent, start, end
        self.node_offset = node_offset
        self.roots = node_offset[:-1].astype(np.int32)
        self.stamp = np.zeros(n, np.int32)
        self._sval = 0
        leaf = self.child < 0       # scratch for one leaf's unseen points
        self._leafbuf = np.empty(int((self.end[leaf] - self.start[leaf]).max()), np.int32)
        self.X = X
        self.n, self.d = n, d
        self.build_coord_ops = coord_ops
        self.depth_min = min(dmins)
        self.depth_max = max(dmaxs)
        self.build_seconds = time.perf_counter() - t0
        self.n_nodes = int(node_offset[-1])
        self.n_leaves = int(np.count_nonzero(self.child < 0))
        self._empty_rec_n = np.empty(0, np.int32)
        self._empty_rec_b = np.empty(0, np.float64)

    # ---------------------------------------------------------------- query
    def _next_stamp(self) -> int:
        self._sval += 1
        if self._sval >= 2**31 - 1:
            self.stamp[:] = 0
            self._sval = 1
        return self._sval

    def query(self, q, K: int, budget=None, _record: int = 0):
        if self.X is None:
            raise RuntimeError("build() first")
        K = int(K)
        if K < 1:
            raise ValueError("K must be >= 1")
        q = np.ascontiguousarray(q, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.d:
            raise ValueError("query dimension mismatch")
        b = -1 if budget is None else max(0, int(budget))
        if _record:
            rec_n = np.empty(_record, np.int32)
            rec_b = np.empty(_record, np.float64)
        else:
            rec_n, rec_b = self._empty_rec_n, self._empty_rec_b
        ids, dists, leaves, nd, nrec = _query(
            self.X, q, K, b, self.roots, self.split_dim, self.split_val,
            self.child, self.start, self.end, self.parent, self.perm,
            self.stamp, np.int32(self._next_stamp()), rec_n, rec_b, self._leafbuf)
        self.last_leaves = int(leaves)
        self.last_ndist = int(nd)
        self.ndist_total += int(nd)
        if _record:
            self._last_rec = (rec_n[:nrec].copy(), rec_b[:nrec].copy())
        return ids, dists

    def cell_lower_bound(self, q, node: int) -> float:
        """Squared distance from q to the cell of global node `node`."""
        q = np.ascontiguousarray(q, dtype=np.float32).reshape(-1)
        return float(_cell_lower_bound(q, int(node), self.split_dim,
                                       self.split_val, self.child, self.parent))

    # ---------------------------------------------------------------- stats
    def stats(self) -> dict:
        arrays = [self.split_dim, self.split_val, self.child, self.start,
                  self.end, self.parent, self.perm, self.roots,
                  self.node_offset, self.stamp]
        return {
            "index_bytes": int(sum(a.nbytes for a in arrays)),
            "params": {"n_trees": self.n_trees, "leaf_size": self.leaf_size,
                       "top_dims": self.top_dims, "seed": self.seed},
            "n_nodes": self.n_nodes,
            "n_leaves": self.n_leaves,
            "depth_min": self.depth_min,
            "depth_max": self.depth_max,
            "build_coord_ops": int(self.build_coord_ops),
            "build_seconds": float(self.build_seconds),
        }
