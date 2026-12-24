import math

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms._helpers import as_labels
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import check_node, no_other_edges, should_run
from .exception import NetworkXError

__all__ = ["constraint", "effective_size", "local_constraint"]


def _edges_nearby(bound):
    """The `should_run` rule of a function that reads only the edges of a node and its neighbors."""
    return "NetworkX reads only the edges of a node and of its neighbors"


@should_run(no_other_edges)
def mutual_weight(G, u, v, weight=None):
    G = to_graph(G, weight=weight)
    return algorithms.mutual_weight(G, u, v)


@should_run(_edges_nearby)
def normalized_mutual_weight(G, u, v, norm=sum, weight=None):
    G = to_graph(G, weight=weight)
    check_node(G, u)
    row = G._key_to_id[u]
    outgoing = incoming = _as_dict(G._A[row, :])
    if G.is_directed():
        incoming = _as_dict(G.get_property("AT")[row, :])
    scale = norm(outgoing.get(w, 0) + incoming.get(w, 0) for w in outgoing | incoming)
    return 0 if scale == 0 else algorithms.mutual_weight(G, u, v) / scale


def _as_dict(row):
    """Python numbers, whose sums do not wrap."""
    ids, values = row.new().to_coo()
    return dict(zip(ids.tolist(), values.tolist(), strict=True))


@should_run(_edges_nearby)
def local_constraint(G, u, v, weight=None):
    G = to_graph(G, weight=weight, dtype=float)
    check_node(G, u)
    if v not in G._key_to_id:
        return 0
    return algorithms.local_constraint.unchecked(G, u, v, weighted=True)


def _by_node(func, G, nodes, *, weighted):
    if len(G) == 0 and nodes is None:
        raise NetworkXError("Graph has no nodes or edges")
    nodes = as_labels(G, nodes)
    result = func(G, weighted=weighted, mask=G.list_to_mask(nodes))
    return G.vector_to_dict(result, nodes=nodes, fill_value=math.nan)


def constraint(G, nodes=None, weight=None):
    G = to_graph(G, weight=weight, dtype=float)
    return _by_node(algorithms.constraint.unchecked, G, nodes, weighted=True)


def effective_size(G, nodes=None, weight=None):
    G = to_graph(G, weight=weight, dtype=float)
    return _by_node(algorithms.effective_size.unchecked, G, nodes, weighted=True)
