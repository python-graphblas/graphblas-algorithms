from math import isnan

import numpy as np
from graphblas import monoid, select, unary

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes._utils import source_of
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import can_run, should_run

__all__ = [
    "maximum_spanning_edges",
    "maximum_spanning_tree",
    "minimum_spanning_edges",
    "minimum_spanning_tree",
]

# NetworkX's choices. Each gives a spanning forest; where weights tie they may give different
# ones, and this backend gives its own whichever is named. It takes equal weights by their ends
# in node order, as Kruskal takes them in `G.edges()` order, so the two forests are the same
# where each node's neighbors were added in node order.
_ALGORITHMS = frozenset({"boruvka", "bor\u016fvka", "kruskal", "prim"})
_BORUVKA = frozenset({"boruvka", "bor\u016fvka"})

# Below these many edges NetworkX's Kruskal is faster than converting the graph (Indicative).
# A conversion that carries the edge data, as the trees' and `data=True`'s do, costs more.
_FEWEST_EDGES = 200_000
_FEWEST_EDGES_WITH_DATA = 800_000


def _unhashable_weight(bound):
    # NetworkX looks the weight up in each edge's dict, which raises on an unhashable name.
    try:
        hash(bound["weight"])
    except TypeError:
        return "an unhashable `weight` is left to networkx, which raises on it"
    return None


def _few_edges(bound):
    adj = getattr(bound["G"], "_adj", None)
    if adj is None:
        return None
    fewest = _FEWEST_EDGES_WITH_DATA if bound.get("data", True) else _FEWEST_EDGES
    if sum(map(len, adj.values())) < 2 * fewest:  # each edge is in two nodes' adjacencies
        return f"networkx is faster below {fewest} edges, with no conversion to pay"
    return None


def _decline(reason):
    raise NotImplementedError(f"{reason}; networkx serves it")


def _source(G, algorithm):
    """The NetworkX graph whose data the answer carries, once the call is known to be served."""
    import networkx as nx

    if algorithm not in _ALGORITHMS:
        raise ValueError(f"{algorithm} is not a valid choice for an algorithm.")
    if G.is_multigraph():
        _decline("graphblas-algorithms does not support multigraphs")
    if isinstance(G, nx.Graph):
        return G  # a direct call
    if (source := source_of(G)) is None:
        _decline(
            "A spanning tree carries the edge data of the NetworkX graph it is taken from, "
            "and this graph was not converted from one that is still alive"
        )
    return source


def _with_data(adj, pairs):
    """Each edge `(u, v)` with the data dict the NetworkX graph holds for it."""
    try:
        return [(u, v, adj[u][v]) for u, v in pairs]
    except KeyError:
        # A view's conversion is not dropped when the graph under it changes.
        _decline("The graph has changed since it was converted")


def _nan_self_loops(adj, nodes, weight):
    """The nodes among `nodes` whose self-loop weighs NaN in the NetworkX graph.

    The conversion counts a self-loop's weight in twice and out once, so on the matrix's
    diagonal a loop of weight inf or -inf is NaN too (inf + inf - inf). The graph's own weight,
    read as NetworkX reads it, tells the two apart.
    """
    try:
        return [u for u in nodes if isnan(adj[u][u].get(weight, 1))]
    except KeyError:
        _decline("The graph has changed since it was converted")


def _forest(source, B, algorithm, ignore_nan, maximum, weight):
    """The forest's edges with the data dicts `source` holds, or the error to raise for a NaN.

    `B` is the graph with the weights the call reads. The edges are `(u, v, datadict)`,
    lightest first (heaviest for `maximum`). Where NetworkX raises on a NaN weight, the edges
    are None and the error is NetworkX's ValueError, raised when the edges are first asked
    for, as NetworkX's is.
    """
    A = B._A
    kind = A.dtype.np_type.kind
    if kind == "c":
        _decline("Complex weights have no order, and NetworkX raises TypeError on them")
    id_to_key = B.id_to_key
    adj = source._adj
    if kind == "f":
        nans = unary.isnan(select.triu(A)).new()
        nans = nans.select(select.valueeq, True).new()
        if nans.nvals and not ignore_nan:
            rows, cols, _ = nans.to_coo(values=False)
            between = np.flatnonzero(rows != cols)
            # Every algorithm reads the weight of each edge between two nodes, and Kruskal each
            # self-loop's too. NetworkX names the first NaN it meets; any one is named here.
            if between.size:
                pair = (id_to_key[int(rows[between[0]])], id_to_key[int(cols[between[0]])])
            elif loops := _nan_self_loops(adj, [id_to_key[i] for i in rows.tolist()], weight):
                if algorithm == "prim":
                    _decline(
                        "NetworkX's Prim reads a self-loop's weight only at a node it starts a "
                        "tree from, so whether a NaN there raises depends on that choice"
                    )
                # Boruvka reads no self-loop's weight.
                pair = (loops[0], loops[0]) if algorithm == "kruskal" else None
            else:
                pair = None  # self-loops of weight inf or -inf, which no algorithm raises on
            if pair is not None:
                [edge] = _with_data(adj, [pair])
                return None, ValueError(f"NaN found as an edge weight. Edge {edge}")
        between = select.triu(A, 1).new()
        if algorithm in _BORUVKA:
            # Boruvka takes an edge lighter than infinity, so an infinite one never joins two
            # components (a minus-infinite one for a maximum tree).
            worst = between.reduce_scalar(monoid.min if maximum else monoid.max).new().value
            if worst is not None and worst == (-np.inf if maximum else np.inf):
                _decline("NetworkX's Boruvka leaves out an edge of infinite weight")
        # An int past 2**53 held as a float can tie with another value it is not equal to.
        big = between.select(select.valuege, 2.0**53).new().to_coo()[2]
        neg = between.select(select.valuele, -(2.0**53)).new().to_coo()[2]
        held = np.concatenate([big, neg])
        if np.unique(held).size < held.size:
            _decline("Weights of 2**53 or more that are equal as floats may be ints that differ")
    kernel = algorithms.maximum_spanning_edges if maximum else algorithms.minimum_spanning_edges
    rows, cols = kernel(B, ignore_nan=True)
    us = [id_to_key[i] for i in rows.tolist()]
    vs = [id_to_key[i] for i in cols.tolist()]
    return _with_data(adj, zip(us, vs, strict=True)), None


def _edges(edges, error, data):
    if error is not None:
        raise error
    if data:
        yield from edges
    else:
        for u, v, _datadict in edges:
            yield u, v


def _tree(source, edges, error):
    if error is not None:
        raise error
    # As NetworkX builds it: the same class, and copies of the graph's, nodes' and edges' dicts.
    T = source.__class__()
    T.graph.update(source.graph)
    T.add_nodes_from(source.nodes.items())
    T.add_edges_from(edges)
    return T


@can_run(_unhashable_weight)
@should_run(_few_edges)
@not_implemented_for("directed")
def minimum_spanning_edges(
    G, algorithm="kruskal", weight="weight", keys=True, data=True, ignore_nan=False
):
    source = _source(G, algorithm)
    B = to_undirected_graph(G, weight=weight)  # values only where `weight` names them
    return _edges(*_forest(source, B, algorithm, ignore_nan, maximum=False, weight=weight), data)


@can_run(_unhashable_weight)
@should_run(_few_edges)
@not_implemented_for("directed")
def maximum_spanning_edges(
    G, algorithm="kruskal", weight="weight", keys=True, data=True, ignore_nan=False
):
    source = _source(G, algorithm)
    B = to_undirected_graph(G, weight=weight)
    return _edges(*_forest(source, B, algorithm, ignore_nan, maximum=True, weight=weight), data)


@can_run(_unhashable_weight)
@should_run(_few_edges)
@not_implemented_for("directed")
def minimum_spanning_tree(G, weight="weight", algorithm="kruskal", ignore_nan=False):
    source = _source(G, algorithm)
    B = to_undirected_graph(G, weight=weight)
    return _tree(source, *_forest(source, B, algorithm, ignore_nan, maximum=False, weight=weight))


@can_run(_unhashable_weight)
@should_run(_few_edges)
@not_implemented_for("directed")
def maximum_spanning_tree(G, weight="weight", algorithm="kruskal", ignore_nan=False):
    source = _source(G, algorithm)
    B = to_undirected_graph(G, weight=weight)
    return _tree(source, *_forest(source, B, algorithm, ignore_nan, maximum=True, weight=weight))
