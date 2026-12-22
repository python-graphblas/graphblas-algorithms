from graphblas import select

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes import Graph
from graphblas_algorithms.classes._utils import PRESERVE
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

__all__ = [
    "maximum_spanning_edges",
    "maximum_spanning_tree",
    "minimum_spanning_edges",
    "minimum_spanning_tree",
]


def _check(algorithm):
    if algorithm not in {"boruvka", "bor\u016fvka", "kruskal", "prim"}:
        raise ValueError(f"{algorithm} is not a valid choice for an algorithm.")


def _forest(kernel, G, weight, ignore_nan):
    """The edges `kernel` picks by `weight`, with the values that `G` holds."""
    F = kernel(to_undirected_graph(G, weight=weight), ignore_nan=ignore_nan)
    return G._A.dup(mask=F.S)


def _edges(kernel, G, weight, data, ignore_nan):
    us, vs, values = select.triu(_forest(kernel, G, weight, ignore_nan)).new().to_coo()
    edges = zip(G.list_to_keys(us.tolist()), G.list_to_keys(vs.tolist()), strict=True)
    if not data:
        yield from edges
    elif G._weight is None:
        for u, v in edges:
            yield u, v, {}
    else:
        for (u, v), value in zip(edges, values.tolist(), strict=True):
            yield u, v, {G._weight: value}


def _tree(kernel, G, weight, ignore_nan):
    F = _forest(kernel, G, weight, ignore_nan)
    rv = Graph(F, key_to_id=G._key_to_id, weight=G._weight)
    rv.graph.update(G.graph)
    rv._node_attrs = {name: dict(column) for name, column in G._node_attrs.items()}
    return rv


@not_implemented_for("directed")
def minimum_spanning_edges(
    G, algorithm="kruskal", weight="weight", keys=True, data=True, ignore_nan=False
):
    _check(algorithm)
    G = to_undirected_graph(G, weight=PRESERVE if data else weight)
    return _edges(algorithms.minimum_spanning_forest, G, weight, data, ignore_nan)


@not_implemented_for("directed")
def maximum_spanning_edges(
    G, algorithm="kruskal", weight="weight", keys=True, data=True, ignore_nan=False
):
    _check(algorithm)
    G = to_undirected_graph(G, weight=PRESERVE if data else weight)
    return _edges(algorithms.maximum_spanning_forest, G, weight, data, ignore_nan)


@not_implemented_for("directed")
def minimum_spanning_tree(G, weight="weight", algorithm="kruskal", ignore_nan=False):
    _check(algorithm)
    G = to_undirected_graph(G, weight=PRESERVE)
    return _tree(algorithms.minimum_spanning_forest, G, weight, ignore_nan)


@not_implemented_for("directed")
def maximum_spanning_tree(G, weight="weight", algorithm="kruskal", ignore_nan=False):
    _check(algorithm)
    G = to_undirected_graph(G, weight=PRESERVE)
    return _tree(algorithms.maximum_spanning_forest, G, weight, ignore_nan)
