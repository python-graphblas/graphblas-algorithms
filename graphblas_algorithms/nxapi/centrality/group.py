from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.centrality.group import lengths_to_group
from graphblas_algorithms.classes._labels import check_many
from graphblas_algorithms.classes.digraph import to_directed_graph, to_graph

from .._utils import check_node, few_given, networkx_errors, should_run
from ..exception import NodeNotFound

__all__ = [
    "group_closeness_centrality",
    "group_degree_centrality",
    "group_in_degree_centrality",
    "group_out_degree_centrality",
]


def group_closeness_centrality(G, S, weight=None, *, wf_improved=None):
    """`wf_improved` is None from NetworkX 3.7 and older, which do not have it.

    They divide the number of all nodes outside `S` by the sum of the lengths from those that reach
    it, and refuse an empty `S`.
    """
    G = to_graph(G, weight=weight)
    S = set(S)
    absent = [node for node in S if node not in G._key_to_id]
    weighted = weight is not None
    if wf_improved is not None:
        if absent:
            raise NodeNotFound(f"The node(s) {set(absent)} are in S but not in G.")
        with networkx_errors(dijkstra=True):
            return algorithms.group_closeness_centrality(
                G, S, weighted=weighted, wf_improved=wf_improved
            )
    if not S:
        raise ValueError("sources must not be empty")
    if absent:
        raise NodeNotFound(f"Node {absent[0]} not found in graph")
    with networkx_errors(dijkstra=True):
        _, total = lengths_to_group(G, G.list_to_ids(list(S)), weighted=weighted)
    return (len(G) - len(S)) / total if total else 0


def _members(G, S):
    """The nodes of `S` in a list, as it may be an iterator, which can be read once."""
    check_many(G._key_to_id, S)
    S = list(S)
    for node in S:
        check_node(G, node)
    return S


@should_run(few_given("S"))
def group_degree_centrality(G, S):
    G = to_graph(G)
    return algorithms.group_degree_centrality(G, _members(G, S))


def group_in_degree_centrality(G, S):
    G = to_directed_graph(G)
    return algorithms.group_in_degree_centrality(G, _members(G, S))


@should_run(few_given("S"))
def group_out_degree_centrality(G, S):
    G = to_directed_graph(G)
    return algorithms.group_out_degree_centrality(G, _members(G, S))
