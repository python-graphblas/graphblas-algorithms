from itertools import product
from math import isnan

import numpy as np
from graphblas import Matrix, binary, monoid, select, unary

from graphblas_algorithms.classes._values import joint_dtype

from .._bfs import walk_each
from .._chunks import check_memory
from .._helpers import as_graph
from ..exceptions import GraphBlasAlgorithmException
from .binary import _shared_weight, _weighed

__all__ = [
    "cartesian_product",
    "lexicographic_product",
    "power",
    "strong_product",
    "tensor_product",
]


def cartesian_product(G, H):
    """The graph on the pairs of nodes, with an edge where one follows an edge and the other stays.

    `(u, x)` joins `(v, x)` for each edge `u`-`v` of G, and `(u, x)` joins `(u, y)` for each
    edge `x`-`y` of H, each with that edge's weight. If only one graph has weights, the edges of
    the other get 1. Where self-loops give an edge twice, H's weight is kept, or G's if only G has
    weights.

    The nodes are `(u, x)` for each `u` of G and, within it, each `x` of H, so rows `i` and `j`
    make row `i * len(H) + j`. A node attribute is the pair of the two nodes' values, None for one
    that has none.

    Raises GraphBlasAlgorithmException if only one graph is directed, NotImplementedError if their
    weights have different names, OverflowError if these are integers that neither int64 nor uint64
    holds, and MemoryError if the result cannot fit.
    """
    G, H, weight = _factors(G, H, "cartesian_product")
    n, m = len(G), len(H)
    check_memory("cartesian_product", n * m, G._A.nvals * m + n * H._A.nvals)
    A, B = _weighed(G, (G, H), weight), _weighed(H, (G, H), weight)
    parts = [_along_g(A, m), _along_h(n, B)]
    if H._weight is None and G._weight is not None:
        parts.reverse()  # a bare edge does not replace a weight
    return _result(G, H, _last_wins(*parts), weight)


def lexicographic_product(G, H):
    """The graph on the pairs of nodes, with an edge where G has one, or else where H has one.

    `(u, x)` joins `(v, y)` for each edge `u`-`v` of G, whatever `x` and `y` are, and `(u, x)`
    joins `(u, y)` for each edge `x`-`y` of H, each with that edge's weight. The rest is as in
    `cartesian_product`.
    """
    G, H, weight = _factors(G, H, "lexicographic_product")
    n, m = len(G), len(H)
    check_memory("lexicographic_product", n * m, G._A.nvals * m * m + n * H._A.nvals)
    A, B = _weighed(G, (G, H), weight), _weighed(H, (G, H), weight)
    full = Matrix.from_scalar(True, m, m)
    parts = [A.kronecker(full, binary.first).new(), _along_h(n, B)]
    if H._weight is None and G._weight is not None:
        parts.reverse()
    return _result(G, H, _last_wins(*parts), weight)


def tensor_product(G, H):
    """The graph with an edge from `(u, x)` to `(v, y)` where G has `u`-`v` and H has `x`-`y`.

    Weights are not read, and the result has none. The nodes are those of `cartesian_product`.
    """
    G, H, _ = _factors(G, H, "tensor_product", values=False)
    n, m = len(G), len(H)
    check_memory("tensor_product", n * m, G._A.nvals * H._A.nvals)
    return _result(G, H, G._A.kronecker(H._A, binary.pair[int]).new(), None)


def strong_product(G, H):
    """The graph with the edges of both `cartesian_product` and `tensor_product`.

    `(u, x)` joins `(v, y)` where each of the two follows an edge or stays, and not both stay.
    Weights are not read, and the result has none.
    """
    G, H, _ = _factors(G, H, "strong_product", values=False)
    n, m = len(G), len(H)
    nvals = G._A.nvals * m + n * H._A.nvals + G._A.nvals * H._A.nvals
    # Of complete graphs it is a bitmap, with 1 byte for an entry
    check_memory("strong_product", n * m, nvals, entry_bytes=1)
    A, B = unary.one[bool](G._A).new(), unary.one[bool](H._A).new()
    # A self-loop at each node of both is for staying. Of those in the product, the ones that come
    # from a self-loop of G or H are edges.
    loops = np.flatnonzero(np.logical_or.outer(A.diag().to_dense(False), B.diag().to_dense(False)))
    A, B = monoid.lor(A | _identity(n)).new(), monoid.lor(B | _identity(m)).new()
    C = select.offdiag(A.kronecker(B, binary.pair[int])).new()
    if loops.size:
        C = monoid.any(C | Matrix.from_coo(loops, loops, 1, nrows=n * m, ncols=n * m)).new()
    return _result(G, H, C, None)


def power(G, k):
    """The graph with an edge from each node to the others within `k` steps of it.

    The result has no weights, no self-loops and no node or graph data.
    """
    G = as_graph(G)
    if k <= 0:
        raise ValueError("k must be a positive integer")
    # As NetworkX, which stops where `k <= level`, a NaN `k` never stops
    level, _ = walk_each(G, None, max_level=None if isnan(k) else k)
    A = select.valuene(level, 0).new(name="power")
    return G._of(A, None, G._key_to_id)


def _factors(G, H, name, *, values=True):
    G, H = as_graph(G), as_graph(H)
    if G.is_directed() != H.is_directed():
        raise GraphBlasAlgorithmException("G and H must be both directed or both undirected")
    return G, H, _shared_weight((G, H), name) if values else None


def _identity(n):
    ids = np.arange(n, dtype=np.uint64)
    return Matrix.from_coo(ids, ids, True, nrows=n, ncols=n)


def _along_g(A, m):
    return A.kronecker(_identity(m), binary.first).new()


def _along_h(n, B):
    return _identity(n).kronecker(B, binary.second).new()


def _last_wins(first, second):
    """The entries of both, with the value of `second` where both have one."""
    # A matrix with no entries is often FP64, which would make floats of ints
    if not first.nvals:
        return second
    if not second.nvals:
        return first
    return first.ewise_add(second, binary.second[joint_dtype(first, second)]).new()


def _result(G, H, C, weight):
    keys = list(product(G, H))
    rv = type(G)(C, id_to_key=keys, weight=weight, assume_symmetric=True)
    for name in G._node_attrs | H._node_attrs:  # not a set, whose order is not fixed
        in_g, in_h = G._node_attrs.get(name, {}), H._node_attrs.get(name, {})
        column = {(u, v): (in_g.get(u), in_h.get(v)) for u, v in keys if u in in_g or v in in_h}
        if column:
            rv._node_attrs[name] = column
    return rv
