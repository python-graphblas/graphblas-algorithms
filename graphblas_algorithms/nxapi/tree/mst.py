import math

from graphblas import select

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes._values import PRESERVE
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import can_run, should_run
from ..exception import NetworkXError, NetworkXPointlessConcept

__all__ = [
    "maximum_spanning_edges",
    "maximum_spanning_tree",
    "minimum_spanning_edges",
    "minimum_spanning_tree",
    "number_of_spanning_trees",
]


def _check(algorithm):
    if algorithm not in {"boruvka", "bor\u016fvka", "kruskal", "prim"}:
        raise ValueError(f"{algorithm} is not a valid choice for an algorithm.")


def _data_is_a_bool(bound):
    """NetworkX takes another true `data` for the one attribute to convert, but returns them all."""
    import networkx as nx

    data = bound["data"]
    if data and data is not True and not callable(data) and isinstance(bound["G"], nx.Graph):
        return "NetworkX hands over the edge data that the result needs only for `data=True`"
    return None


def _forest(kernel, G, weight, ignore_nan):
    """The edges `kernel` picks by `weight`, with the values that `G` holds."""
    F = kernel(to_undirected_graph(G, weight=weight), ignore_nan=ignore_nan)
    return G._A.dup(mask=F._A.S)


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


def _kernel(minimum):
    return algorithms.minimum_spanning_forest if minimum else algorithms.maximum_spanning_forest


def _undirected(bound):
    """The `can_run` rule of NetworkX's per-algorithm names, which it lets a DiGraph into."""
    if bound["G"].is_directed():
        return "directed graphs are not supported"
    if bound.get("partition") is not None:
        return "`partition` is not supported"
    return _data_is_a_bool(bound)


@can_run(_undirected)
def kruskal_mst_edges(
    G, minimum, weight="weight", keys=True, data=True, ignore_nan=False, partition=None
):
    if partition is not None:
        raise NotImplementedError("`partition` is not supported")
    G = to_undirected_graph(G, weight=PRESERVE if data else weight)
    return _edges(_kernel(minimum), G, weight, data, ignore_nan)


@can_run(_undirected)
def prim_mst_edges(G, minimum, weight="weight", keys=True, data=True, ignore_nan=False):
    G = to_undirected_graph(G, weight=PRESERVE if data else weight)
    return _edges(_kernel(minimum), G, weight, data, ignore_nan)


@can_run(_undirected)
def boruvka_mst_edges(G, minimum=True, weight="weight", keys=True, data=True, ignore_nan=False):
    G = to_undirected_graph(G, weight=PRESERVE if data else weight)
    return _edges(_kernel(minimum), G, weight, data, ignore_nan)


def _tree(kernel, G, weight, ignore_nan):
    return G.subgraph_of(_forest(kernel, G, weight, ignore_nan))


@can_run(_data_is_a_bool)
@not_implemented_for("directed")
def minimum_spanning_edges(
    G, algorithm="kruskal", weight="weight", keys=True, data=True, ignore_nan=False
):
    _check(algorithm)
    G = to_undirected_graph(G, weight=PRESERVE if data else weight)
    return _edges(algorithms.minimum_spanning_forest, G, weight, data, ignore_nan)


@can_run(_data_is_a_bool)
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


def _not_finite(bound):
    """The `should_run` rule: NetworkX answers for a weight for which ours raises ValueError."""
    if (weight := bound["weight"]) is None:
        return None
    try:
        if all(abs(w) < math.inf for *_, w in bound["G"].edges(data=weight, default=1)):
            return None
    except (TypeError, ArithmeticError):  # not a number, or a NaN of Decimal: either refuses
        return None
    return "NetworkX has a number for weights that are NaN or infinite"


@should_run(_not_finite)
def number_of_spanning_trees(G, *, root=None, weight=None):
    G = to_graph(G, weight=weight)
    if len(G) == 0:
        raise NetworkXPointlessConcept("Graph G must contain at least one node.")
    if G.is_directed():
        if root is None:
            raise NetworkXError("Input `root` must be provided when G is directed")
        if root not in G:
            raise NetworkXError("The node root is not in the graph G.")
    return algorithms.number_of_spanning_trees(G, root=root, weighted=weight is not None)
