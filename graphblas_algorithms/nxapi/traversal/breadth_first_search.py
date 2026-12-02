from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run, edges_read_its_own_way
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


def _served(name):
    def hook(bound):
        if (reason := _without_sort_neighbors(bound)) is not None:
            return reason
        # NetworkX walks through `G.neighbors`, `G.predecessors` or `G[node]`.
        return edges_read_its_own_way(name, bound["G"])

    return hook


def _check_source(G, source):
    # The mapping, not `G`, so that an unhashable source raises TypeError, as in NetworkX.
    if source not in G._key_to_id:
        # NetworkX's message is its neighbor iterator's.
        kind = "digraph" if G.is_directed() else "graph"
        raise NetworkXError(f"The node {source} is not in the {kind}.")


@can_run(_served("bfs_edges"))
def bfs_edges(G, source, reverse=False, depth_limit=None, sort_neighbors=None):
    """A breadth-first tree that may differ from NetworkX's (see the backend's notes)."""
    if (reason := _without_sort_neighbors({"sort_neighbors": sort_neighbors})) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G)
    _check_source(G, source)
    yield from algorithms.bfs_edges(G, source, reverse=reverse, depth_limit=depth_limit)


@can_run(_served("bfs_successors"))
def bfs_successors(G, source, depth_limit=None, sort_neighbors=None):
    """The children in `bfs_edges`'s tree, which may differ from NetworkX's."""
    if (reason := _without_sort_neighbors({"sort_neighbors": sort_neighbors})) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G)
    _check_source(G, source)
    yield from algorithms.bfs_successors(G, source, depth_limit=depth_limit)


@can_run(_served("bfs_layers"))
def bfs_layers(G, sources):
    G = to_graph(G)
    try:
        yield from algorithms.bfs_layers(G, sources)
    except KeyError as e:
        raise NetworkXError(f"The node {e.args[0]} is not in the graph.") from e


@can_run(_served("descendants_at_distance"))
def descendants_at_distance(G, source, distance):
    G = to_graph(G)
    try:
        v = algorithms.descendants_at_distance(G, source, distance)
    except KeyError as e:
        raise NetworkXError(f"The node {e.args[0]} is not in the graph.") from e
    return G.vector_to_nodeset(v)
