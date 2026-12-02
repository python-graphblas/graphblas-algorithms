from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run
from ..exception import NodeNotFound

__all__ = ["closeness_centrality"]


def _without_sp(bound):
    # Rebuilding a matrix from the caller's dict would cost more than the walks it saves.
    if bound.get("sp") is not None:
        return "closeness_centrality does not read a precomputed `sp`; networkx serves it"
    return None


@can_run(_without_sp)
def closeness_centrality(G, u=None, distance=None, wf_improved=True, *, sp=None):
    if (reason := _without_sp({"sp": sp})) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G, weight=distance)
    if u is not None and u not in G:
        # NetworkX's answer is its shortest-path function's, which `distance` picks; Dijkstra's
        # hashes `u` first, so an unhashable `u` is a TypeError there.
        if distance is None:
            raise NodeNotFound(f"Source {u} is not in G")
        hash(u)
        raise NodeNotFound(f"Node {u} not found in graph")
    try:
        result = algorithms.closeness_centrality(
            G, None if u is None else [u], wf_improved=wf_improved
        )
    except algorithms.exceptions.Unbounded as e:
        # What NetworkX's Dijkstra raises on a negative cycle.
        raise ValueError("Contradictory paths found:", "negative weights?") from e
    if u is not None:
        return result.get(G._key_to_id[u], 0.0)
    # A dict, which NetworkX's `incremental_closeness_centrality` edits as its `prev_cc`.
    return G.vector_to_dict(result, fill_value=0.0)
