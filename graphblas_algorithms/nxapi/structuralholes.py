import math

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms._helpers import as_labels
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import no_other_edges, should_run
from .exception import NetworkXError

__all__ = ["constraint", "effective_size"]


@should_run(no_other_edges)
def mutual_weight(G, u, v, weight=None):
    G = to_graph(G, weight=weight)
    return algorithms.mutual_weight(G, u, v)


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
