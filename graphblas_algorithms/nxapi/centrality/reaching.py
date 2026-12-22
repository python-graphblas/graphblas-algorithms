from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import unsupported
from ..exception import NetworkXError, NodeNotFound

__all__ = ["global_reaching_centrality", "local_reaching_centrality"]


def _check_edges(G):
    if G._A.nvals == 0:
        raise NetworkXError("Size of G must be positive")
    if len(G) == 1:
        raise NetworkXError(
            "local_reaching_centrality of a single node with self-loop not well-defined"
        )


@unsupported("weight")
def global_reaching_centrality(G, weight=None, normalized=True):
    G = to_graph(G)
    _check_edges(G)
    return algorithms.global_reaching_centrality(G)


@unsupported("weight")
def local_reaching_centrality(G, v, paths=None, weight=None, normalized=True):
    G = to_graph(G)
    if paths is not None and (len(G) != 1 or G._A.nvals == 0):
        # Only the number of paths, or their lengths, matter: not `v`, nor the edges.
        steps = [len(path) - 1 for path in paths.values()]
        total = len(steps) - 1 if G.is_directed() else sum(1 / d for d in steps if d > 0)
        return total / (len(G) - 1)
    _check_edges(G)
    if v not in G:
        raise NodeNotFound(f"Source {v} not in G")
    return algorithms.local_reaching_centrality(G, v)
