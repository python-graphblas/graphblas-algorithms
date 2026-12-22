import numpy as np
from graphblas import Matrix, Vector, binary, monoid, replace, select, semiring, unary

from graphblas_algorithms import Graph

__all__ = [
    "core_number",
    "k_core",
    "k_corona",
    "k_crust",
    "k_shell",
    "k_truss",
    "onion_layers",
]


def _peel(G):
    """Remove every node of degree at most k, round by round, raising k when none is left.

    Returns two arrays by node id: the k at which each node goes, its core number, and the round
    in which it goes, from 1. Nodes without edges are round 1. Self-loops are ignored. A round
    reads only the edges of the nodes it removes, so many small rounds stay cheap.
    """
    A = unary.one[np.int64](G.get_property("offdiag")).new()
    # The number of edges joining each pair: a directed degree counts edges out and in.
    S = binary.plus(A | A.T).new() if G.is_directed() else A
    n = S.nrows
    degrees = S.reduce_rowwise(monoid.plus).new().to_dense(fill_value=0)
    core = np.zeros(n, np.int64)
    layer = np.ones(n, np.int64)
    present = degrees > 0
    left = np.flatnonzero(present)
    number = 1 if len(left) == n else 2
    while len(left):
        k = degrees[left].min()
        ids = left[degrees[left] == k]
        while len(ids):
            core[ids] = k
            layer[ids] = number
            number += 1
            present[ids] = False
            peeled = Vector.from_coo(ids, True, size=n)
            touched, lost = semiring.plus_second(peeled @ S).new().to_coo()
            still = present[touched]
            touched = touched[still]
            degrees[touched] -= lost[still]
            ids = touched[degrees[touched] <= k]
        left = left[present[left]]
    return core, layer


def core_number(G):
    """The largest k for which each node is in the k-core."""
    core, _layer = _peel(G)
    return Vector.from_dense(core, name="core_number")


def onion_layers(G):
    """The round, from 1, in which peeling the graph core by core removes each node."""
    _core, layer = _peel(G)
    return Vector.from_dense(layer, name="onion_layers")


# The functions below take `core`, the result of `core_number(G)`, to save computing it again.
# A node without an entry in it is left out.


def _numbers(G, core):
    return (core_number(G) if core is None else core).to_coo()


def _induced(G, ids):
    rv = type(G)(
        G._A[ids, ids].new(name="core_subgraph"),
        key_to_id=G.renumber_key_to_id(ids.tolist()),
        weight=G._weight,
    )
    rv.graph.update(G.graph)
    return rv


def k_core(G, k=None, core=None):
    """The subgraph of nodes with core number at least `k`, by default the largest."""
    ids, numbers = _numbers(G, core)
    if k is None:
        k = numbers.max()
    return _induced(G, ids[numbers >= k])


def k_shell(G, k=None, core=None):
    """The subgraph of nodes with core number `k`, by default the largest."""
    ids, numbers = _numbers(G, core)
    if k is None:
        k = numbers.max()
    return _induced(G, ids[numbers == k])


def k_crust(G, k=None, core=None):
    """The subgraph of nodes with core number at most `k`, by default all but the largest."""
    ids, numbers = _numbers(G, core)
    if k is None:
        k = numbers.max() - 1
    return _induced(G, ids[numbers <= k])


def k_corona(G, k, core=None):
    """The subgraph of nodes with core number `k` and exactly `k` neighbors in the k-core.

    In a directed graph a node's neighbors are its successors.
    """
    ids, numbers = _numbers(G, core)
    inside = Vector.from_coo(ids[numbers >= k], True, size=len(G))
    neighbors = semiring.plus_pair(G._A @ inside).new().to_dense(fill_value=0)
    return _induced(G, ids[(numbers == k) & (neighbors[ids] == k)])


def k_truss(G: Graph, k) -> Graph:
    """The largest subgraph of an undirected graph with every edge in `k - 2` triangles or more.

    The triangles are those of the subgraph. It is a new Graph of the nodes that still have an edge,
    with their labels and the weights of `G`, and without self-loops. A `k` below 3 asks for no
    triangles.
    """
    # TODO: should we have an option to keep the output matrix the same size?
    # Ignore self-edges
    A = S = G.get_property("offdiag")

    if k < 3:
        # Most implementations consider k < 3 invalid,
        # but networkx leaves the graph unchanged
        C = S
    else:
        # Remove edges not in k-truss
        nvals_last = S.nvals
        # TODO: choose dtype based on max number of triangles
        plus_pair = semiring.plus_pair["int32"]
        C = Matrix("int32", S.nrows, S.ncols)
        while True:
            C(S.S, replace) << plus_pair(S @ S.T)
            C << select.value(k - 2 <= C)
            if C.nvals == nvals_last:
                break
            nvals_last = C.nvals
            S = C

    # Remove isolate nodes
    indices, _ = C.reduce_rowwise(monoid.any).to_coo(values=False)
    # Values from the input, a subgraph's: for k >= 3 the loop leaves triangle counts in C.
    Ktruss = A[indices, indices].new(mask=C[indices, indices].new().S, name="k_truss")

    # Convert back to networkx graph with correct node ids
    key_to_id = G.renumber_key_to_id(indices.tolist())
    rv = Graph(Ktruss, key_to_id=key_to_id, weight=G._weight)
    rv.graph.update(G.graph)  # NetworkX's k_truss is a copy of G with edges removed
    return rv
