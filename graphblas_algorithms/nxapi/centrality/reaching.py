from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run
from ..exception import NetworkXError, NodeNotFound

__all__ = ["global_reaching_centrality", "local_reaching_centrality"]


def _unweighted_without_paths(bound):
    # With a weight NetworkX averages the weights along the path its Dijkstra picks among
    # paths of equal length, so the answer turns on its tie-breaks.
    if bound["weight"] is not None:
        return "a weighted reaching centrality is left to networkx, as its ties pick the answer"
    if bound.get("paths") is not None:
        return "given `paths` are read by networkx"
    # NetworkX's `shortest_path` reads a `v` of None as every source, and the lengths it then
    # takes of the generator raise TypeError (directed) or AttributeError: its errors to give.
    if "v" in bound and bound["v"] is None:
        return "a `v` of None is left to networkx"
    return None


def _check(G, name, bound):
    # A direct call does not pass through `can_run`.
    if (reason := _unweighted_without_paths(bound)) is not None:
        raise NotImplementedError(f"{name}: {reason}")
    # NetworkX's checks, in its order; `G.size()` counts a self-loop.
    if G._A.nvals > 0 and len(G) == 1:
        raise NetworkXError(
            "local_reaching_centrality of a single node with self-loop not well-defined"
        )
    if G._A.nvals == 0:
        raise NetworkXError("Size of G must be positive")


@can_run(_unweighted_without_paths)
def global_reaching_centrality(G, weight=None, normalized=True):
    G = to_graph(G)
    _check(G, "global_reaching_centrality", {"weight": weight})
    return algorithms.global_reaching_centrality(G)


@can_run(_unweighted_without_paths)
def local_reaching_centrality(G, v, paths=None, weight=None, normalized=True):
    G = to_graph(G)
    _check(G, "local_reaching_centrality", {"weight": weight, "paths": paths, "v": v})
    if v not in G:
        raise NodeNotFound(f"Source {v} not in G")
    return algorithms.local_reaching_centrality(G, v)
