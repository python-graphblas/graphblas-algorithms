from graphblas_algorithms.algorithms.shortest_paths.weighted import length_and_path
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import networkx_errors, not_one_pair, should_run
from ..exception import NodeNotFound

__all__ = ["astar_path", "astar_path_length"]


@should_run(not_one_pair)
def astar_path(G, source, target, heuristic=None, weight="weight", *, cutoff=None):
    G = to_graph(G, weight=weight)
    for kind, node in (("Source", source), ("Target", target)):
        if node not in G:
            raise NodeNotFound(f"{kind} {node} is not in G")
    return _length_and_path(G, source, target, heuristic, cutoff)[1]


@should_run(not_one_pair)
def astar_path_length(G, source, target, heuristic=None, weight="weight", *, cutoff=None):
    G = to_graph(G, weight=weight)
    if source not in G or target not in G:
        raise NodeNotFound(f"Either source {source} or target {target} is not in G")
    return _length_and_path(G, source, target, heuristic, cutoff)[0]


def _length_and_path(G, source, target, heuristic, cutoff):
    cutoff = cutoff or None  # NetworkX takes 0 for no limit
    with networkx_errors(f"Node {target} not reachable from {source}", dijkstra=True):
        return length_and_path(G, [source], target, cutoff=cutoff, heuristic=heuristic)
