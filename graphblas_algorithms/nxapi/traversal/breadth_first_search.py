from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import few_nodes, few_steps, one_search, should_run
from ..exception import NetworkXError

__all__ = [
    "bfs_edges",
    "bfs_labeled_edges",
    "bfs_layers",
    "bfs_successors",
    "bfs_tree",
    "descendants_at_distance",
    "generic_bfs_edges",
]


def _check_source(G, source):
    # The mapping, not `G`, so that an unhashable source raises TypeError, as in NetworkX.
    if source not in G._key_to_id:
        # The message `G.neighbors` raises in NetworkX
        kind = "digraph" if G.is_directed() else "graph"
        raise NetworkXError(f"The node {source} is not in the {kind}.")


@should_run(few_nodes)
def bfs_edges(G, source, reverse=False, depth_limit=None, sort_neighbors=None):
    """A breadth-first tree that may differ from NetworkX's (see the backend's notes)."""
    G = to_graph(G)
    _check_source(G, source)
    yield from algorithms.bfs_edges(
        G,
        source,
        direction="in" if reverse else "out",
        depth_limit=depth_limit,
        sort_neighbors=sort_neighbors,
    )


@should_run(one_search)
def generic_bfs_edges(G, source, neighbors=None, depth_limit=None):
    G = to_graph(G)
    if neighbors is None:
        return bfs_edges(G, source, depth_limit=depth_limit)
    import networkx as nx

    # It walks by what `neighbors` returns, not by the edges.
    return nx.generic_bfs_edges.orig_func(G, source, neighbors, depth_limit)


@should_run(few_nodes)
def bfs_successors(G, source, depth_limit=None, sort_neighbors=None):
    """The children in `bfs_edges`'s tree, which may differ from NetworkX's."""
    G = to_graph(G)
    _check_source(G, source)
    yield from algorithms.bfs_successors(
        G, source, depth_limit=depth_limit, sort_neighbors=sort_neighbors
    )


@should_run(few_nodes)
def bfs_tree(G, source, reverse=False, depth_limit=None, sort_neighbors=None):
    G = to_graph(G)
    _check_source(G, source)
    return algorithms.bfs_tree(
        G,
        source,
        direction="in" if reverse else "out",
        depth_limit=depth_limit,
        sort_neighbors=sort_neighbors,
    )


@should_run(one_search)
def bfs_labeled_edges(G, sources):
    G = to_graph(G)
    if sources in G:
        sources = [sources]
    sources = list(dict.fromkeys(sources))
    if not sources:
        return
    tails, heads, labels = algorithms.bfs_labeled_edges(G, sources)
    keys = G.keys_by_id()
    yield from zip(keys[tails].tolist(), keys[heads].tolist(), labels.tolist(), strict=True)


@should_run(one_search)
def bfs_layers(G, sources):
    G = to_graph(G)
    try:
        yield from algorithms.bfs_layers(G, sources)
    except KeyError as e:
        raise NetworkXError(f"The node {e.args[0]} is not in the graph.") from e


@should_run(few_steps("distance"))
def descendants_at_distance(G, source, distance):
    G = to_graph(G)
    try:
        v = algorithms.descendants_at_distance(G, source, distance)
    except KeyError as e:
        raise NetworkXError(f"The node {e.args[0]} is not in the graph.") from e
    return G.vector_to_set(v)
