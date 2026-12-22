from graphblas import monoid

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run, nbunch_keys
from ..exception import NetworkXError, NetworkXPointlessConcept

__all__ = ["laplacian_centrality"]


def _undirected(bound):
    return "a directed graph is not supported" if bound["G"].is_directed() else None


@can_run(_undirected)
def laplacian_centrality(
    G, normalized=True, nodelist=None, weight="weight", walk_type=None, alpha=0.95
):
    if (reason := _undirected({"G": G})) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G, weight=weight)
    if len(G) == 0:
        raise NetworkXPointlessConcept("null graph has no centrality defined")
    # Twice the size of `G`: `A` has a self-loop once and any other edge twice.
    total = G._A.reduce_scalar(monoid.plus[float]).get(0)
    total += G.get_property("diag").reduce(monoid.plus[float]).get(0)
    if total == 0:
        if normalized:
            raise ZeroDivisionError("graph with no edges has zero full energy")
        return dict.fromkeys(G, 0)
    if nodelist is not None:
        nodelist = list(nodelist)
        if len(set(nbunch_keys(G, nodelist))) != len(nodelist):
            raise NetworkXError("nodelist has duplicate nodes or nodes not in G")
    centrality = algorithms.laplacian_centrality(G, normalized=normalized)
    result = G.vector_to_nodemap(centrality)
    return result if nodelist is None else {node: result[node] for node in nodelist}
