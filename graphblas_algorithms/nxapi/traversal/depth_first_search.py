from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import few_nodes, one_search, should_run
from .breadth_first_search import _check_source

__all__ = [
    "dfs_edges",
    "dfs_labeled_edges",
    "dfs_postorder_nodes",
    "dfs_predecessors",
    "dfs_preorder_nodes",
    "dfs_successors",
    "dfs_tree",
]


def _check_start(G, source):
    if source is not None:
        _check_source(G, source)


def _by_step(bound):
    """The `should_run` rule: with either argument the walk is in Python, as NetworkX's is."""
    if bound.get("depth_limit") is None and bound.get("sort_neighbors") is None:
        return few_nodes(bound)
    return one_search(bound)


@should_run(_by_step)
def dfs_edges(G, source=None, depth_limit=None, *, sort_neighbors=None):
    G = to_graph(G)
    _check_start(G, source)
    yield from algorithms.dfs_edges(
        G, source, depth_limit=depth_limit, sort_neighbors=sort_neighbors
    )


@should_run(_by_step)
def dfs_tree(G, source=None, depth_limit=None, *, sort_neighbors=None):
    G = to_graph(G)
    _check_start(G, source)
    return algorithms.dfs_tree(G, source, depth_limit=depth_limit, sort_neighbors=sort_neighbors)


@should_run(_by_step)
def dfs_predecessors(G, source=None, depth_limit=None, *, sort_neighbors=None):
    G = to_graph(G)
    _check_start(G, source)
    return algorithms.dfs_predecessors(
        G, source, depth_limit=depth_limit, sort_neighbors=sort_neighbors
    )


@should_run(_by_step)
def dfs_successors(G, source=None, depth_limit=None, *, sort_neighbors=None):
    G = to_graph(G)
    _check_start(G, source)
    return algorithms.dfs_successors(
        G, source, depth_limit=depth_limit, sort_neighbors=sort_neighbors
    )


@should_run(_by_step)
def dfs_postorder_nodes(G, source=None, depth_limit=None, *, sort_neighbors=None):
    G = to_graph(G)
    _check_start(G, source)
    yield from algorithms.dfs_postorder_nodes(
        G, source, depth_limit=depth_limit, sort_neighbors=sort_neighbors
    )


@should_run(_by_step)
def dfs_preorder_nodes(G, source=None, depth_limit=None, *, sort_neighbors=None):
    G = to_graph(G)
    _check_start(G, source)
    yield from algorithms.dfs_preorder_nodes(
        G, source, depth_limit=depth_limit, sort_neighbors=sort_neighbors
    )


@should_run(one_search)
def dfs_labeled_edges(G, source=None, depth_limit=None, *, sort_neighbors=None):
    G = to_graph(G)
    _check_start(G, source)
    yield from algorithms.dfs_labeled_edges(
        G, source, depth_limit=depth_limit, sort_neighbors=sort_neighbors
    )
