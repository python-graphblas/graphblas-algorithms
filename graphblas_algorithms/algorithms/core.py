import numpy as np
from graphblas import Matrix, Vector, binary, monoid, replace, select, semiring, unary

from graphblas_algorithms import Graph

from .components._labels import _keys_by_id

__all__ = [
    "core_number",
    "k_core",
    "k_corona",
    "k_crust",
    "k_shell",
    "k_truss",
    "onion_layers",
]


def _edge_counts(G):
    """The number of edges joining each pair of nodes, whose row sums are the degrees.

    A directed graph's degree is its in-degree plus its out-degree, so a pair with an edge each
    way counts twice there.
    """
    A = unary.one[np.int64](G._A).new()
    if G.is_directed():
        return binary.plus(A | A.T).new(name="edge_counts")
    return A


def _peel(G, *, layers=False):
    """Remove every node of degree at most k, round by round, raising k when none is left.

    A node's core number is the k at which it goes. With `layers`, also each node's round,
    numbered from 1 (from 2 when there are isolated nodes, which are round 1), and the ids in
    the order NetworkX's onion decomposition takes them: by round, then by degree in that round.
    """
    S = _edge_counts(G)
    n = S.nrows
    degrees = S.reduce_rowwise(monoid.plus).new(name="degrees")  # isolated nodes are absent
    core = Vector(np.int64, n, name="core_number")
    removed = Vector(bool, n)
    if layers:
        # NetworkX takes nodes in its node order, which ids need not follow.
        place = np.empty(n, np.int64)
        place[np.fromiter(G._key_to_id.values(), np.int64, n)] = np.arange(n)
        present = np.zeros(n, bool)
        present[degrees.to_coo(values=False)[0]] = True
        isolated = np.flatnonzero(~present)
        order = [isolated[np.argsort(place[isolated])]]
        layer = np.zeros(n, np.int64)
        layer[isolated] = 1
        number = 2 if len(isolated) else 1
    k = 0
    while degrees.nvals:
        # Every node left has a degree above k, so the smallest is the next k.
        k = degrees.reduce(monoid.min).get()
        core(degrees.S) << k
        peel = select.valuele(degrees, k).new()
        while peel.nvals:
            if layers:
                ids, current = peel.to_coo()
                ids = ids.astype(np.int64)
                layer[ids] = number
                order.append(ids[np.lexsort((place[ids], current))])
                number += 1
            removed(peel.S) << True
            lost = semiring.plus_second(peel @ S).new()
            degrees(~removed.S, replace) << binary.minus(degrees | lost)
            peel = select.valuele(degrees, k).new()
    if layers:
        return core, layer, np.concatenate(order)
    return core


def core_number(G):
    """Each node's core number; a node without edges, whose core number is 0, has no entry."""
    return _peel(G)


def onion_layers(G):
    """Each node's onion layer as an int64 array, and the ids in the order layers take them."""
    _core, layer, order = _peel(G, layers=True)
    return layer, order


def _dense(core, n):
    rv = np.zeros(n, np.int64)
    ids, values = core.to_coo()
    rv[ids] = values
    return rv


def _induced(G, keep):
    """The subgraph of `G` on the nodes where `keep` is True, with `G`'s values and attributes.

    Its nodes come in the order of NetworkX's `G.subgraph(nodes).copy()`: `G`'s order, or, when
    fewer than half the nodes stay, the order of the set of them its subgraph view iterates.
    """
    keys, place = G._cacheit("keys_by_id", _keys_by_id, G)
    indices = np.flatnonzero(keep)
    A = G._A[indices, indices].new(name="core_subgraph")
    kept = indices if place is None else indices[np.argsort(place[indices])]
    ordered = keys[kept].tolist()
    if 2 * len(ordered) < len(G):
        ordered = list(set(ordered))
    position = dict(zip(keys[indices].tolist(), range(len(indices)), strict=True))
    key_to_id = {key: position[key] for key in ordered}
    rv = type(G)(A, key_to_id=key_to_id, weight=G._weight)
    rv.graph.update(G.graph)
    return rv


def _largest(core):
    return core.reduce(monoid.max).get(0)


def k_core(G, k=None, core=None):
    if core is None:
        core = core_number(G)
    if k is None:
        k = _largest(core)
    return _induced(G, _dense(core, len(G)) >= k)


def k_shell(G, k=None, core=None):
    if core is None:
        core = core_number(G)
    if k is None:
        k = _largest(core)
    return _induced(G, _dense(core, len(G)) == k)


def k_crust(G, k=None, core=None):
    if core is None:
        core = core_number(G)
    if k is None:
        k = _largest(core) - 1
    return _induced(G, _dense(core, len(G)) <= k)


def k_corona(G, k, core=None):
    """The nodes of core number k with exactly k neighbors in the k-core; successors if directed.

    A `k` of None is the largest core number, as NetworkX takes it.
    """
    if core is None:
        core = core_number(G)
    if k is None:
        k = _largest(core)
    n = len(G)
    numbers = _dense(core, n)
    inside = Vector.from_coo(np.flatnonzero(numbers >= k), True, size=n)
    neighbors = _dense(semiring.plus_pair(G._A @ inside).new(), n)
    return _induced(G, (numbers == k) & (neighbors == k))


def k_truss(G: Graph, k) -> Graph:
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
