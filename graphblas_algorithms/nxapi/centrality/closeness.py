from collections import defaultdict

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import should_run
from ..exception import NodeNotFound

__all__ = ["closeness_centrality"]


def _lengths_given(bound):
    # NetworkX first copies a directed graph to reverse it
    if bound.get("sp") is not None and not bound["G"].is_directed():
        return "networkx only sums the lengths in `sp`, which a conversion does not speed up"
    return None


@should_run(_lengths_given)
def closeness_centrality(G, u=None, distance=None, wf_improved=True, *, sp=None):
    if sp is not None:  # the caller's lengths, so `distance` is not read
        return _from_lengths(to_graph(G), u, sp, wf_improved)
    G = to_graph(G, weight=distance)
    if u is not None and u not in G:
        raise NodeNotFound(f"Node {u} not found in graph")
    try:
        result = algorithms.closeness_centrality(
            G, None if u is None else [u], weighted=True, wf_improved=wf_improved
        )
    except algorithms.exceptions.Unbounded as e:
        # What NetworkX's Dijkstra raises on a negative cycle.
        raise ValueError("Contradictory paths found:", "negative weights?") from e
    if u is not None:
        return result.get(G._key_to_id[u], 0.0)
    # A dict, which NetworkX's `incremental_closeness_centrality` edits as its `prev_cc`.
    return G.vector_to_dict(result, fill_value=0.0)


def _from_lengths(G, u, sp, wf_improved):
    """Sum the lengths in `sp` as NetworkX does, without checking them against `G`."""
    if G.is_directed():
        # NetworkX turns `sp` around, so a node that nothing reaches reads as having no lengths.
        reverse = defaultdict(dict)
        for source, lengths in sp.items():
            for target, length in lengths.items():
                reverse[target][source] = length
        sp = reverse
    n = len(G)
    result = {}
    for node in G if u is None else [u]:
        lengths = sp[node]
        total = sum(lengths.values())
        closeness = 0.0
        if total > 0 and n > 1:
            closeness = (len(lengths) - 1) / total
            if wf_improved:
                closeness *= (len(lengths) - 1) / (n - 1)
        result[node] = closeness
    return result if u is None else result[u]
