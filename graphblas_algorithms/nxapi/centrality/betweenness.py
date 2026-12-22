from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run, normalize_chunksize

__all__ = ["betweenness_centrality"]


def _unweighted_every_source(bound):
    # The walk counts paths and never reads an edge's value.
    if bound.get("weight") is not None:
        return "betweenness_centrality is unweighted here; networkx serves weights"
    # NetworkX samples `k` sources with its own random state, and its tests pin which.
    if (k := bound.get("k")) is not None and k != len(bound["G"]):
        return "betweenness_centrality does not sample `k` sources; networkx serves it"
    return None


@can_run(_unweighted_every_source)
def betweenness_centrality(
    G, k=None, normalized=True, weight=None, endpoints=False, seed=None, *, chunksize="256 MiB"
):
    if (reason := _unweighted_every_source({"G": G, "k": k, "weight": weight})) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G)
    n = len(G)
    # About 64 bytes a node for each source at the walk's peak; None is every source at once.
    chunksize = normalize_chunksize(chunksize, 64 * n, n)
    result = algorithms.betweenness_centrality(
        G, endpoints=endpoints, chunksize=n if chunksize is None else chunksize
    )
    # NetworkX's rescale when every node is a source; `N` is the targets a path through a node
    # can have.
    N = n if endpoints else n - 1
    if N >= 2 and (normalized or not G.is_directed()):
        # An undirected graph counts each pair from both ends.
        result << result * (1 / (N * (N - 1)) if normalized else 0.5)
    return G.vector_to_nodemap(result, fill_value=0.0)
