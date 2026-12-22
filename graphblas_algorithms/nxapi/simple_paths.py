from itertools import pairwise

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import one_search, should_run
from .exception import NodeNotFound

__all__ = ["all_simple_edge_paths", "all_simple_paths", "is_simple_path"]


@should_run(one_search)
def all_simple_paths(G, source, target, cutoff=None):
    G = to_graph(G)
    if source not in G:
        raise NodeNotFound(f"source node {source} not in graph")
    if target in G:
        targets = [target]
    else:
        try:
            targets = [node for node in set(target) if node in G]
        except TypeError as e:
            raise NodeNotFound(f"target node {target} not in graph") from e
    if cutoff is None or cutoff >= 0:
        yield from algorithms.all_simple_paths(G, source, targets, cutoff=cutoff)


@should_run(one_search)
def all_simple_edge_paths(G, source, target, cutoff=None):
    G = to_graph(G)
    for path in all_simple_paths(G, source, target, cutoff):
        yield list(pairwise(path))


def is_simple_path(G, nodes):
    G = to_graph(G)
    return algorithms.is_simple_path(G, nodes)
