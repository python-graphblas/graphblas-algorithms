from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run, level_bound
from ..exception import NetworkXError

__all__ = [
    "bfs_edges",
    "bfs_layers",
    "bfs_successors",
    "descendants_at_distance",
]


def _without_sort_neighbors(bound):
    # The order a node's neighbors are walked in picks the tree, and a matrix keeps none.
    if bound.get("sort_neighbors") is not None:
        return (
            "a GraphBLAS matrix keeps no neighbor order to sort; networkx serves `sort_neighbors`"
        )
    return None


def _without_sort_neighbors_or_odd_depth(bound):
    return _without_sort_neighbors(bound) or level_bound("depth_limit")(bound)


def _check_source(G, source):
    # The mapping, not `G`, so that an unhashable source raises TypeError, as in NetworkX.
    if source not in G._key_to_id:
        # NetworkX's message is its neighbor iterator's.
        kind = "digraph" if G.is_directed() else "graph"
        raise NetworkXError(f"The node {source} is not in the {kind}.")


@can_run(_without_sort_neighbors_or_odd_depth)
def bfs_edges(G, source, reverse=False, depth_limit=None, sort_neighbors=None):
    """A breadth-first tree that may differ from NetworkX's (see the backend's notes)."""
    bound = {"sort_neighbors": sort_neighbors, "depth_limit": depth_limit}
    if (reason := _without_sort_neighbors_or_odd_depth(bound)) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G)
    _check_source(G, source)
    yield from algorithms.bfs_edges(G, source, reverse=reverse, depth_limit=depth_limit)


@can_run(_without_sort_neighbors_or_odd_depth)
def bfs_successors(G, source, depth_limit=None, sort_neighbors=None):
    """The children in `bfs_edges`'s tree, which may differ from NetworkX's."""
    bound = {"sort_neighbors": sort_neighbors, "depth_limit": depth_limit}
    if (reason := _without_sort_neighbors_or_odd_depth(bound)) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G)
    _check_source(G, source)
    yield from algorithms.bfs_successors(G, source, depth_limit=depth_limit)


def bfs_layers(G, sources):
    G = to_graph(G)
    try:
        for layer in algorithms.bfs_layers(G, sources):
            yield G.vector_to_list(layer)
    except KeyError as e:
        raise NetworkXError(f"The node {e.args[0]} is not in the graph.") from e


def descendants_at_distance(G, source, distance):
    G = to_graph(G)
    try:
        v = algorithms.descendants_at_distance(G, source, distance)
    except KeyError as e:
        raise NetworkXError(f"The node {e.args[0]} is not in the graph.") from e
    return G.vector_to_nodeset(v)
