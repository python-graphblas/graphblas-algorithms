from itertools import repeat, starmap

import numpy as np
from graphblas import Matrix, select

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.components._labels import _keys_by_id
from graphblas_algorithms.classes._utils import PRESERVE
from graphblas_algorithms.classes.digraph import to_directed_graph, to_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import can_run
from .exception import NetworkXError, NetworkXUnfeasible

__all__ = [
    "ancestors",
    "descendants",
    "transitive_closure",
    "transitive_closure_dag",
    "transitive_reduction",
]

# The most edges a closure is built with, an undirected edge counting twice. Past it the call
# is declined (NotImplementedError) before the NetworkX graph is built. The call peaks at about
# 215 bytes an edge (NetworkX's own loop at about 180 to 205), so about 3.6 GB at the bound.
_MOST_CLOSURE_EDGES = 2**24


def descendants(G, source):
    G = to_graph(G)
    try:
        result = algorithms.descendants(G, source)
    except KeyError as e:
        raise NetworkXError(*e.args) from e
    else:
        return G.vector_to_nodeset(result)


def ancestors(G, source):
    G = to_graph(G)
    try:
        result = algorithms.ancestors(G, source)
    except KeyError as e:
        raise NetworkXError(*e.args) from e
    else:
        return G.vector_to_nodeset(result)


def _too_many_edges(name):
    return NotImplementedError(
        f"{name} would have more than {_MOST_CLOSURE_EDGES} edges, past the bound this "
        "backend keeps its memory under; networkx serves it"
    )


def transitive_closure(G, reflexive=False):
    if reflexive not in {None, True, False}:
        raise NetworkXError("Incorrect value for the parameter `reflexive`")
    G = to_graph(G, weight=PRESERVE)
    if reflexive is None or reflexive is True or reflexive is False:
        E = algorithms.transitive_closure(G, reflexive, limit=_MOST_CLOSURE_EDGES)
        if E is None:
            raise _too_many_edges("transitive_closure")
    else:
        # A value that only equals one of them, such as 1 or numpy's True: NetworkX adds no edge.
        E = G._A.dup(dtype=bool)
    return _networkx_graph(G, E, weight=G._weight, keep_graph=True)


def _ordered_by(G, topo_order):
    """Whether `topo_order` lists each node of `G` once, every edge's tail before its head."""
    key_to_id = G._key_to_id
    n = len(key_to_id)
    if len(topo_order) != n:
        return False
    try:
        ids = np.fromiter((key_to_id[node] for node in topo_order), np.int64, n)
    except (KeyError, TypeError):
        return False
    place = np.full(n, -1, np.int64)
    place[ids] = np.arange(n)
    if (place < 0).any():
        return False  # a node listed twice, so another not at all
    rows, cols, _values = G._A.to_coo(values=False)
    return bool((place[rows] < place[cols]).all())


def _own_order(bound):
    topo_order = bound.get("topo_order")
    if topo_order is not None and not isinstance(topo_order, list | tuple):
        return (
            "transitive_closure_dag reads a `topo_order` other than a list or tuple as "
            "NetworkX's loop does; networkx serves it"
        )
    return None


@can_run(_own_order)
@not_implemented_for("undirected")
def transitive_closure_dag(G, topo_order=None):
    G = to_directed_graph(G, weight=PRESERVE)
    if topo_order is None:
        if not algorithms.is_acyclic(G):
            raise NetworkXUnfeasible("Graph contains a cycle or graph changed during iteration")
    elif not _ordered_by(G, topo_order):
        # NetworkX does not check it: its answer follows the order given.
        raise NotImplementedError(
            "transitive_closure_dag with a `topo_order` that is not a topological order of "
            "every node once is NetworkX's to answer; networkx serves it"
        )
    E = algorithms.transitive_closure(G, limit=_MOST_CLOSURE_EDGES)
    if E is None:
        raise _too_many_edges("transitive_closure_dag")
    return _networkx_graph(G, E, weight=G._weight, keep_graph=True)


@not_implemented_for("undirected")
def transitive_reduction(G):
    G = to_directed_graph(G)
    if not algorithms.is_acyclic(G):
        raise NetworkXError("Directed Acyclic Graph required for transitive_reduction")
    return _networkx_graph(G, algorithms.transitive_reduction(G))


def _networkx_graph(G, E, *, weight=None, keep_graph=False):
    """The NetworkX graph with `G`'s nodes, in order, and the edges `E` holds over `G`'s ids.

    An edge of `G` carries its value under `weight`; with None, or for any other edge, an edge
    carries no data. A directed edge's data is one dict in both of its adjacencies, and an
    undirected edge's in both directions, as NetworkX keeps them. The adjacency is written a row
    at a time, several times faster than `add_edges_from`, which checks each edge in Python; a
    closure may have millions. `E` is emptied, its arrays taken rather than copied.
    """
    import networkx as nx

    directed = G.is_directed()
    H = nx.DiGraph() if directed else nx.Graph()
    if keep_graph:
        H.graph.update(G.graph)
    H.add_nodes_from(G._key_to_id)
    if E.nvals == 0:
        return H
    n = E.nrows
    keys, _places = G._cacheit("keys_by_id", _keys_by_id, G)
    if not directed:
        E = select.triu(E).new()  # each edge once; its two directions share its data
    indptr, cols, _values = _csr(E)
    count = len(cols)
    # A new dict each: faster than a list display, which also leaves a list behind.
    data = np.fromiter(starmap(dict, repeat((), count)), object, count)
    _fill(H._adj, G._key_to_id, keys, indptr, cols, data)
    # Each edge's place in `data`, read from its other end: the predecessors, or the lower
    # triangle (a self-loop is written again, with the same dict).
    places = Matrix.ss.import_csr(
        nrows=n,
        ncols=n,
        indptr=indptr,
        col_indices=cols,
        values=np.arange(count, dtype=np.int64),
        sorted_cols=True,
        take_ownership=True,
    )
    del indptr, cols
    other = places.T.new()
    del places
    indptr, cols, at = _csr(other)
    del other
    _fill(H._pred if directed else H._adj, G._key_to_id, keys, indptr, cols, data[at])
    if weight is not None:
        A = G._A if directed else select.triu(G._A).new()
        rows, cols, values = A.to_coo()
        adj = H._adj
        # `tolist()` gives Python scalars; NetworkX rejects a numpy scalar in a result.
        edges = zip(keys[rows].tolist(), keys[cols].tolist(), values.tolist(), strict=True)
        for u, v, value in edges:
            adj[u][v][weight] = value
    return H


def _csr(M):
    """`M`'s CSR arrays, sorted, taken from it."""
    exported = M.ss.export("csr", sort=True, give_ownership=True)
    return exported["indptr"], exported["col_indices"], exported["values"]


def _fill(adj, key_to_id, keys, indptr, cols, data):
    """Each node's row of `cols` and `data` into its dict in `adj`."""
    neighbors = keys[cols]
    indptr = indptr.tolist()
    for key, i in key_to_id.items():
        start, stop = indptr[i], indptr[i + 1]
        if start < stop:
            adj[key].update(
                zip(neighbors[start:stop].tolist(), data[start:stop].tolist(), strict=True)
            )
