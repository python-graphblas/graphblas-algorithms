from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import nbunch_keys
from ..exception import NetworkXError

__all__ = ["average_degree_connectivity"]


def average_degree_connectivity(G, source="in+out", target="in+out", nodes=None, weight=None):
    G = to_graph(G, weight=weight)
    if G.is_directed():
        if source not in {"in", "out", "in+out"}:
            raise NetworkXError('source must be one of "in", "out", or "in+out"')
        if target not in {"in", "out", "in+out"}:
            raise NetworkXError('target must be one of "in", "out", or "in+out"')
    elif source != "in+out" or target != "in+out":
        raise NetworkXError("source and target arguments are only supported for directed graphs")
    result = algorithms.average_degree_connectivity.unchecked(
        G, source, target, weighted=weight is not None, nodes=nbunch_keys(G, nodes)
    )
    degrees, averages = result.to_coo()
    return dict(zip(degrees.tolist(), averages.tolist(), strict=True))
