"""Burt's structural holes, by products of the mutual weights `M = A + A.T`.

NetworkX computes these two ways. With `nodes=None` (and SciPy) it runs sparse matrix
products; given `nodes` it loops over each node's neighbors in Python. The two differ in
which nodes they call isolated (nan), so each function here takes `ids`: None for the sparse
path on every node, or the ids to answer with the loop's rules. Both are computed in one
arithmetic, a row scaled by multiplying it by a reciprocal and a square by multiplying, so a
value may differ from NetworkX's in its last bits.
"""

import numpy as np
from graphblas import Vector, binary, dtypes, monoid, unary
from graphblas.semiring import any_times, plus_pair, plus_times

__all__ = [
    "constraint",
    "effective_size",
    "effective_size_unweighted",
    "mutual_weight",
]


def mutual_weight(G, u, v):
    key_to_id = G._key_to_id
    if u not in key_to_id or v not in key_to_id:
        return 0
    u = key_to_id[u]
    v = key_to_id[v]
    A = G._A
    return A.get(u, v, 0) + A.get(v, u, 0)


def _mutual(G):
    """`M = A + A.T` in floats (weight 1 per edge if `G` has no values), and its row sums.

    Integer weights are added in floats too, so a large one cannot wrap.
    """
    A = G._A if G._weight is not None else unary.one[dtypes.INT64](G._A).new()
    M = binary.plus[dtypes.FP64](A | A.T).new(dtype=dtypes.FP64)
    sums = M.reduce_rowwise(monoid.plus).new().to_dense(fill_value=0.0)
    return M, sums


def _scaled(M, by, *, rows=True):
    """Each entry of `M` times the reciprocal of `by` at its row (or column).

    A row with no entries has nothing to scale, so its sum of 0 is not divided by.
    """
    with np.errstate(divide="ignore"):
        D = Vector.from_dense(np.divide(1, by), dtype=dtypes.FP64).diag()
    return (any_times(D @ M) if rows else any_times(M @ D)).new()


def _row_sums(X):
    # A copy: `to_dense` may hand back a read-only view.
    return X.reduce_rowwise(monoid.plus).new().to_dense(fill_value=0.0).copy()


def _rows(X, ids):
    return X if ids is None else X[ids, :].new()


def _diagonal(X):
    return X.diag().to_dense(fill_value=0.0)


def _successors(G, ids, *, other_than_self=False):
    """Whether each of `ids` has a successor (a neighbor if undirected), itself counted or not."""
    A = G.get_property("offdiag") if other_than_self else G._A
    counts = unary.one[dtypes.INT64](A).new().reduce_rowwise(monoid.plus).new()
    return counts.to_dense(fill_value=0)[ids] > 0


def _constraint_terms(P, M, ids):
    """Each requested node's sum over its neighbors v of (P[u, v] + (P @ P)[u, v]) ** 2."""
    P_rows = _rows(P, ids)
    indirect = plus_times(P_rows @ P).new(mask=_rows(M, ids).S)
    local = binary.plus(P_rows | indirect).new()
    return _row_sums(binary.times(local & local).new())


def constraint(G, ids=None):
    """Burt's constraint of each node, by id (`ids=None`), or of each of `ids`."""
    M, sums = _mutual(G)
    P = _scaled(M, sums)
    if ids is None:
        rv = _constraint_terms(P, M, None)
        # NetworkX's test, with the diagonal taken after the row is scaled: an isolated node,
        # or one whose only weight is a self-loop of weight 1.
        rv[sums - 2 * _diagonal(P) == 0] = np.nan
        return rv
    rv = _constraint_terms(P, M, ids)
    rv[~_successors(G, ids)] = np.nan  # `len(G[v]) == 0`: no successor, on a directed graph
    return rv


def _redundancy_terms(P, Q, M, ids):
    """Each requested node's sum over its neighbors v of 1 - (P @ Q.T)[u, v]."""
    P_rows = _rows(P, ids)
    pattern = _rows(M, ids)
    overlap = plus_times(P_rows @ Q.T).new(mask=pattern.S)
    ones = unary.one[dtypes.FP64](pattern).new()
    return _row_sums(binary.minus(ones | overlap).new())


def effective_size(G, ids=None, *, by_row_max=True):
    """Burt's effective size of each node, by id (`ids=None`), or of each of `ids`.

    NetworkX's sparse path scales each row of `M` by its largest weight; before
    networkx/networkx#8906 it scaled each column by that column's largest instead
    (`by_row_max=False`), which differs on a weighted or directed graph.
    """
    M, sums = _mutual(G)
    largest = M.reduce_rowwise(monoid.max).new().to_dense(fill_value=0.0)
    P = _scaled(M, sums)
    if ids is None:
        Q = _scaled(M, largest, rows=by_row_max)
        rv = _redundancy_terms(P, Q, M, None)
        # NetworkX's test, on the scaled rows: the sum less the diagonal is 0 for a node with
        # no weight but a self-loop's.
        rv[_row_sums(P) - _diagonal(P) == 0] = np.nan
        return rv
    Q = _scaled(M, largest)
    rv = _redundancy_terms(P, Q, M, ids)
    rv[~_successors(G, ids, other_than_self=True)] = np.nan
    return rv


def effective_size_unweighted(G, ids):
    """Borgatti's count for each of `ids` in an undirected graph read without weights.

    NetworkX answers `n - 2 * t / n` for a node with `n` neighbors other than itself and `t`
    edges among them, a neighbor's self-loop counted as an edge.
    """
    U = unary.one[dtypes.INT64](G.get_property("offdiag")).new()
    loops = unary.one[dtypes.INT64](G._A.diag()).new()  # the nodes with a self-loop
    U_rows = U[ids, :].new()
    n = U_rows.reduce_rowwise(monoid.plus).new().to_dense(fill_value=0)
    pairs = plus_pair[dtypes.INT64](U_rows @ U).new(mask=U_rows.S)
    triangles = pairs.reduce_rowwise(monoid.plus).new().to_dense(fill_value=0)
    looped = plus_times[dtypes.INT64](U_rows @ loops).new().to_dense(fill_value=0)
    t = triangles // 2 + looped
    with np.errstate(divide="ignore", invalid="ignore"):
        rv = n - (2 * t) / n
    rv[n == 0] = np.nan
    return rv
