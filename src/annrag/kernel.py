"""Shared distance kernel and software prefetch for the approximate methods.

Every point-to-query squared Euclidean distance computed by hnsw.py,
kdtree.py and lsh.py (and every build-time distance in hnsw.py) goes through
the ONE function `l2` below, so differences in queries per second between the
methods are not differences in how fast a single distance is computed.

l2 accumulates in float32 with fastmath: LLVM may reassociate the sum, so the
loop is vectorised with FMA on 512/256-bit registers (on AVX-512 hardware,
16-lane vectors with several independent accumulators). The result is
deterministic for given inputs: identical rows give bit-identical distances,
so exact duplicates always tie and are ordered by id.

Accuracy: all n = d terms are non-negative, so for ANY summation order the
computed value satisfies |l2 - exact| <= gamma(d + 2) * exact with
gamma(m) = m u / (1 - m u), u = 2^-24 (one rounding for each difference, one
for each square, at most d - 1 additions per term); see l2_rel_error().
For d = 384 that is 2.3e-5 relative, typically ~1e-7.

Caveat (Numba on-disk cache): callers in hnsw.py / kdtree.py / lsh.py inline
l2, and Numba's cache is invalidated only by changes to the caller's OWN
source file. After editing this file, delete src/annrag/__pycache__/*.nbi and
*.nbc, or the callers keep running the old kernel.
"""
from __future__ import annotations

import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.core import cgutils
from numba.extending import intrinsic

_NB = dict(cache=True, nogil=True)

#: cache lines of a vector prefetched as soon as it is known to be needed
PF_HEAD = 4


# --------------------------------------------------------------------------- #
# distance kernel
# --------------------------------------------------------------------------- #
@njit(fastmath=True, **_NB)
def l2(A, i, B, j):
    """Squared Euclidean distance between rows A[i] and B[j] (float32).

    A and B are 2-D float32 arrays with the same number of columns (B is
    typically the (1, d) query). fastmath lets LLVM reassociate the sum, so
    the loop is vectorised with FMA on 512/256-bit registers. Deterministic
    for given inputs.
    """
    s = np.float32(0.0)
    for k in range(A.shape[1]):
        t = A[i, k] - B[j, k]
        s += t * t
    return s


@njit(**_NB)
def l2_rel_error(d):
    """Rigorous relative error bound gamma(d + 2) of l2() in dimension d
    (callable from Python and from Numba code)."""
    m = (d + 2) * 5.9604644775390625e-08          # u = 2^-24
    return m / (1.0 - m)


# --------------------------------------------------------------------------- #
# software prefetch (pure Python source: an LLVM intrinsic emitted by Numba)
# --------------------------------------------------------------------------- #
@intrinsic
def prefetch(typingctx, arr, row, line):
    """Prefetch the 64-byte line `line` of row `row` of a 2-D array into cache.

    Emits llvm.prefetch (read, high locality); no effect on results. Random
    rows of X are the dominant memory latency once X is larger than the L3
    cache, and the methods often know which rows they need next in advance.
    """
    if not isinstance(arr, types.Array) or arr.ndim != 2:
        return None
    sig = types.void(arr, row, line)

    def codegen(context, builder, signature, args):
        aryty = signature.args[0]
        ary = context.make_array(aryty)(context, builder, args[0])
        r = context.cast(builder, args[1], signature.args[1], types.intp)
        ln = context.cast(builder, args[2], signature.args[2], types.intp)
        stride0 = cgutils.unpack_tuple(builder, ary.strides)[0]
        i64 = ir.IntType(64)
        addr = builder.add(builder.ptrtoint(ary.data, i64),
                           builder.add(builder.mul(r, stride0), builder.mul(ln, ir.Constant(i64, 64))))
        ptr = builder.inttoptr(addr, ir.PointerType())
        i32 = ir.IntType(32)
        fnty = ir.FunctionType(ir.VoidType(), [ir.PointerType(), i32, i32, i32])
        fn = cgutils.get_or_insert_function(builder.module, fnty, "llvm.prefetch.p0")
        builder.call(fn, [ptr, ir.Constant(i32, 0), ir.Constant(i32, 3), ir.Constant(i32, 1)])
        return context.get_dummy_value()

    return sig, codegen


@njit(**_NB)
def row_lines(X):
    """Cache lines spanned by one row of X (+1 in case rows are not 64-B aligned)."""
    return (X.shape[1] * X.itemsize + 63) // 64 + 1
