from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import nbunch_keys
from ..exception import NetworkXError

__all__ = ["average_neighbor_degree"]


def average_neighbor_degree(G, source="out", target="out", nodes=None, weight=None):
    G = to_graph(G, weight=weight)
    if G.is_directed():
        if source not in {"in", "out", "in+out"}:
            raise NetworkXError(f"source argument {source} must be 'in', 'out' or 'in+out'")
        if target not in {"in", "out", "in+out"}:
            raise NetworkXError(f"target argument {target} must be 'in', 'out' or 'in+out'")
    elif source != "out" or target != "out":
        raise NetworkXError("source and target arguments are only supported for directed graphs")
    keys = nbunch_keys(G, nodes)
    result = algorithms.average_neighbor_degree.unchecked(
        G, source, target, weighted=weight is not None, mask=G.list_to_mask(keys)
    )
    return G.vector_to_dict(result, nodes=keys, fill_value=0.0)
