from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import unsupported
from ..exception import NodeNotFound

__all__ = ["closeness_centrality"]


@unsupported("sp")
def closeness_centrality(G, u=None, distance=None, wf_improved=True, *, sp=None):
    G = to_graph(G, weight=distance)
    if u is not None and u not in G:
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
