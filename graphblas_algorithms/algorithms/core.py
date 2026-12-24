import math

import numpy as np
from graphblas import Matrix, Vector, agg, binary, monoid, select, semiring, unary

from ._helpers import (
    as_graph,
    as_sparse,
    as_undirected_graph,
    axb_options,
    check_argument,
    new_sparse,
    offdiag_as_stored,
)
from .cluster import edge_triangles

__all__ = [
    "core_number",
    "k_core",
    "k_corona",
    "k_crust",
    "k_shell",
    "k_truss",
    "onion_layers",
    "truss_number",
]


def _peel(G):
    """Remove every node of degree at most k, round by round, raising k when none is left.

    Returns two arrays by row number: the k at which each node goes, its core number, and the round
    in which it goes, from 1. Nodes without edges are round 1. Self-loops are ignored. A round
    reads only the edges of the nodes it removes, so many small rounds stay cheap.
    """
    A = unary.one[np.int64](G.get_property("offdiag")).new()
    # The number of edges joining each pair: a directed degree counts edges out and in.
    S = new_sparse(binary.plus(A | A.T)) if G.is_directed() else as_sparse(A)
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
    """The largest k for which each node is in the k-core.

    An integer Vector with an entry for every node. Self-loops are ignored. In a directed graph a
    node's degree counts its edges both in and out.

    A Matrix is read as directed, even if symmetric. For an undirected graph pass `Graph(A)`.

    Examples
    --------
    Ann, Bob and Cat have at least two friends each among themselves. Dan has two friends too, but
    is in no group where everybody has two:

    >>> import graphblas_algorithms as ga
    >>> one, other = ["ann", "ann", "bob", "cat", "dan"], ["bob", "cat", "cat", "dan", "eve"]
    >>> friends = ga.Graph.from_edges(one, other)
    >>> friends.vector_to_dict(ga.core_number(friends))
    {'ann': 2, 'bob': 2, 'cat': 2, 'dan': 1, 'eve': 1}
    """
    G = as_graph(G)
    core, _layer = _peel(G)
    return Vector.from_dense(core, name="core_number")


def onion_layers(G):
    """The round, from 1, in which peeling the graph core by core removes each node.

    An integer Vector with an entry for every node. Self-loops and directions are as for
    `core_number`.
    """
    G = as_graph(G)
    _core, layer = _peel(G)
    return Vector.from_dense(layer, name="onion_layers")


def _numbers(G, core):
    """The rows of the nodes that have an entry in `core`, and those entries."""
    if core is None:
        core = core_number(G)
    check_argument(G, core, "core")
    return core.to_coo()


def _induced(G, ids):
    return G.subgraph_of(G._A[ids, ids].new(name="core_subgraph"), ids.tolist())


def _compared(G, core, compare, k, less=0):
    """The subgraph of nodes whose core number compares so with `k`.

    By default `k` is the largest core number, `less` this much.
    """
    G = as_graph(G)
    ids, numbers = _numbers(G, core)
    if k is None:
        if len(numbers) == 0:
            raise ValueError("Without nodes there is no largest core number. Give a `k`")
        k = numbers.max().item() - less
    return _induced(G, ids[compare(numbers, k)])


def k_core(G, k=None, core=None):
    """The subgraph of nodes with core number at least `k`, by default the largest.

    Row `i` of its matrix is node `list(result)[i]`, not row `i` of `G`.
    `core` is the result of `core_number(G)`, if you have it already.

    A Matrix is read as directed, even if symmetric. For an undirected graph pass `Graph(A)`.
    """
    return _compared(G, core, np.greater_equal, k)


def k_shell(G, k=None, core=None):
    """The subgraph of nodes with core number `k`, by default the largest.

    Row `i` of its matrix is node `list(result)[i]`, not row `i` of `G`.
    `core` is the result of `core_number(G)`, if you have it already.

    A Matrix is read as directed, even if symmetric. For an undirected graph pass `Graph(A)`.
    """
    return _compared(G, core, np.equal, k)


def k_crust(G, k=None, core=None):
    """The subgraph of nodes with core number at most `k`, by default 1 less than the largest.

    Row `i` of its matrix is node `list(result)[i]`, not row `i` of `G`.
    `core` is the result of `core_number(G)`, if you have it already.

    A Matrix is read as directed, even if symmetric. For an undirected graph pass `Graph(A)`.
    """
    return _compared(G, core, np.less_equal, k, less=1)


def k_corona(G, k, core=None):
    """The subgraph of nodes with core number `k` and exactly `k` neighbors in the k-core.

    In a directed graph a node's neighbors are its successors. A self-loop makes a node its own
    neighbor here, though not for its core number. Row `i` of the subgraph's matrix is node
    `list(result)[i]`, not row `i` of `G`.
    `core` is the result of `core_number(G)`, if you have it already.

    A Matrix is read as directed, even if symmetric. For an undirected graph pass `Graph(A)`.
    """
    G = as_graph(G)
    ids, numbers = _numbers(G, core)
    inside = Vector.from_coo(ids[numbers >= k], True, size=len(G))
    neighbors = semiring.plus_pair(G._A @ inside).new().to_dense(fill_value=0)
    return _induced(G, ids[(numbers == k) & (neighbors[ids] == k)])


def _edges_in_triangles(S):
    """How many triangles each edge is in; one that is in none is left out."""
    L = select.tril(S).new()
    half = Matrix(np.int64, S.nrows, S.ncols)
    half(L.S, **axb_options(L.S, "dot")) << semiring.plus_pair[np.int64](S @ S.T)
    return as_sparse(binary.any(half | half.T).new())


def _subtract_lost(triangles, weak, left):
    """Take from `left`, the `triangles` of the edges that stay, those that go with `weak` edges.

    A triangle is lost with one weak edge or two, so count on each edge left the triangles whose
    second edge is weak, and those whose third edge is weak but not the second.
    """
    plus_pair = semiring.plus_pair[np.int64]
    second = plus_pair(weak @ triangles).new(mask=left.S, **axb_options(left.S))
    third = plus_pair(weak @ left).new(mask=left.S, **axb_options(left.S))
    left(binary.minus) << binary.plus(second | third.T)
    return left


def k_truss(G, k):
    """The largest subgraph of an undirected graph with every edge in `k - 2` triangles or more.

    The triangles are those of the subgraph. It is a new Graph of the nodes that still have an edge,
    with their labels and the weights of `G`, and without self-loops. A `k` of 2 or less asks for no
    triangles. Row `i` of its matrix is node `list(result)[i]`, not row `i` of `G`.
    """
    G = as_undirected_graph(G)
    S = left = offdiag_as_stored(G)
    nodes = np.arange(len(G))
    if k > 2:
        least = math.ceil(min(k, len(G) + 2)) - 2
        degrees = G.get_property("degrees-").to_dense(0)
        # An edge in `least` triangles joins nodes with more neighbors than that. Leave out the
        # others only if they have an eighth of the edges: else it takes longer than it saves.
        while degrees[enough := np.flatnonzero(degrees > least)].sum() < S.nvals * 7 / 8:
            nodes = nodes[enough]
            S = S[enough, enough].new()
            degrees = S.reduce_rowwise(agg.count).new().to_dense(0)
        triangles = _edges_in_triangles(S)
        while 0 < (left := new_sparse(select.valuege(triangles, least))).nvals < triangles.nvals:
            if left.nvals < triangles.nvals * 3 / 4:  # Quicker to count again
                triangles = _edges_in_triangles(left)
            else:
                weak = select.valuelt(triangles, least).new()
                triangles = _subtract_lost(triangles, weak, left)
    ids, _ = left.reduce_rowwise(monoid.any).to_coo(values=False)
    # The weights of `G`: `left` has numbers of triangles
    truss = S[ids, ids].new(mask=left[ids, ids].new().S, name="k_truss")
    return G.subgraph_of(truss, nodes[ids].tolist())


def truss_number(G):
    """How tightly knit the surroundings of each edge are: the largest k of a k-truss it is in.

    The k-truss is what is left after removing, again and again, every edge that is in fewer than
    k - 2 triangles. Selecting the edges with a number of at least k gives the k-truss, for every k.
    The time is up to the number of edges times the number of rounds of removal, so a graph that
    comes apart a few edges at a time, such as a long tube of triangles, is slow.

    Parameters
    ----------
    G : Graph
        Edge weights and self-loops are ignored.

    Returns
    -------
    Matrix
        An integer for every edge, in both directions, and 2 for an edge in no triangle. A
        self-loop has no value.
    """
    G = as_undirected_graph(G)
    n = len(G)
    triangles = as_sparse(edge_triangles(G))  # of the edges that are left
    k = 2
    numbers = []
    while triangles.nvals:
        k = max(k, triangles.reduce_scalar(monoid.min).get() + 2)
        weak = select.valuele(triangles, k - 2).new()
        rows, cols, _ = weak.to_coo(values=False)
        numbers.append((rows, cols, np.full(rows.size, k)))
        left = new_sparse(select.valuegt(triangles, k - 2))
        triangles = _subtract_lost(triangles, weak, left)
    if not numbers:
        return Matrix(np.int64, n, n, name="truss_number")
    return Matrix.from_coo(
        *map(np.concatenate, zip(*numbers, strict=True)), nrows=n, ncols=n, name="truss_number"
    )
