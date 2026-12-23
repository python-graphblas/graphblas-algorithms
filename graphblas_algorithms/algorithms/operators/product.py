import ctypes
import os
from contextlib import suppress
from itertools import product
from math import isnan

import numpy as np
from graphblas import Matrix, binary, monoid, select, unary

from .._bfs import walk_each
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
    the other get 1. Where self-loops give an edge twice, H's weight is kept.

    The nodes are `(u, x)` for each `u` of G and, within it, each `x` of H, so rows `i` and `j`
    make row `i * len(H) + j`. A node attribute is the pair of the two nodes' values, None for one
    that has none.

    Raises GraphBlasAlgorithmException if only one graph is directed, NotImplementedError if their
    weights have different names, and MemoryError if the result cannot fit.
    """
    G, H, weight = _factors(G, H, "cartesian_product")
    n, m = len(G), len(H)
    _check_size("cartesian_product", n * m, G._A.nvals * m + n * H._A.nvals)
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
    _check_size("lexicographic_product", n * m, G._A.nvals * m * m + n * H._A.nvals)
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
    _check_size("tensor_product", n * m, G._A.nvals * H._A.nvals)
    return _result(G, H, G._A.kronecker(H._A, binary.pair[bool]).new(), None)


def strong_product(G, H):
    """The graph with the edges of both `cartesian_product` and `tensor_product`.

    `(u, x)` joins `(v, y)` where each of the two follows an edge or stays, and not both stay.
    Weights are not read, and the result has none.
    """
    G, H, _ = _factors(G, H, "strong_product", values=False)
    n, m = len(G), len(H)
    nvals = G._A.nvals * m + n * H._A.nvals + G._A.nvals * H._A.nvals
    _check_size("strong_product", n * m, nvals)
    A, B = unary.one[bool](G._A).new(), unary.one[bool](H._A).new()
    # A self-loop at each node of both is for staying. Of those in the product, the ones that come
    # from a self-loop of G or H are edges.
    loops = np.flatnonzero(np.logical_or.outer(A.diag().to_dense(False), B.diag().to_dense(False)))
    A, B = monoid.lor(A | _identity(n)).new(), monoid.lor(B | _identity(m)).new()
    C = select.offdiag(A.kronecker(B, binary.pair[bool])).new()
    if loops.size:
        C = monoid.lor(C | Matrix.from_coo(loops, loops, True, nrows=n * m, ncols=n * m)).new()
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
    return type(G)(A, key_to_id=G._key_to_id, weight=None, assume_symmetric=True)


def _factors(G, H, name, *, values=True):
    G, H = as_graph(G), as_graph(H)
    if G.is_directed() != H.is_directed():
        raise GraphBlasAlgorithmException("G and H must be both directed or both undirected")
    return G, H, _shared_weight((G, H), name) if values else None


def _memory():
    """The bytes of memory in this machine, or 1 TiB if it does not say."""
    with suppress(AttributeError, ValueError, OSError):  # Windows has no `sysconf`
        if (pages := os.sysconf("SC_PHYS_PAGES")) > 0:  # -1 if unknown
            return pages * os.sysconf("SC_PAGE_SIZE")
    kib = ctypes.c_ulonglong(0)
    with suppress(AttributeError, OSError):
        ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kib))
    return 1024 * kib.value or 2**40


def _check_size(name, nnodes, nvals):
    """Refuse a product that cannot be built, before anything is allocated for it."""
    # A node costs its pair of labels and an entry in the dict of ids; an edge an index and a value
    if (need := 200 * nnodes + 16 * nvals) > _memory():
        raise MemoryError(
            f"{name} would have {nnodes} nodes and up to {nvals} entries, which needs about "
            f"{need / 2**30:.0f} GiB"
        )


def _identity(n):
    ids = np.arange(n, dtype=np.uint64)
    return Matrix.from_coo(ids, ids, True, nrows=n, ncols=n)


def _along_g(A, m):
    return A.kronecker(_identity(m), binary.first).new()


def _along_h(n, B):
    return _identity(n).kronecker(B, binary.second).new()


def _last_wins(first, *others):
    """All the entries, a later matrix's value for an entry replacing an earlier one's."""
    rv = first
    for other in others:
        if not rv.nvals:  # an empty matrix is often FP64, which would make floats of ints
            rv = other
        elif other.nvals:
            rv = rv.ewise_add(other, binary.second).new()
    return rv


def _result(G, H, C, weight):
    keys = list(product(G, H))
    rv = type(G)(C, id_to_key=keys, weight=weight, assume_symmetric=True)
    for name in {*G._node_attrs, *H._node_attrs}:
        in_g, in_h = G._node_attrs.get(name, {}), H._node_attrs.get(name, {})
        column = {(u, v): (in_g.get(u), in_h.get(v)) for u, v in keys if u in in_g or v in in_h}
        if column:
            rv._node_attrs[name] = column
    return rv
