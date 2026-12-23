from itertools import pairwise

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import no_other_edges, should_run
from .exception import NodeNotFound

__all__ = ["all_simple_edge_paths", "all_simple_paths", "is_simple_path"]


def _any_or_few_edges(bound):
    """The `should_run` rule: a search for longer paths can go over the graph many times.

    Without a `cutoff` it can take for ever to find the first path, or no time, depending on which
    neighbors it tries first. A call that NetworkX's order answers must not hang in ours.
    """
    cutoff = bound.get("cutoff")
    if cutoff is None:
        return "without a cutoff, NetworkX may find the first paths much sooner, or much later"
    if cutoff < 4:
        return "NetworkX finds paths of so few edges faster than the graph is converted"
    return None


@should_run(_any_or_few_edges)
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


@should_run(_any_or_few_edges)
def all_simple_edge_paths(G, source, target, cutoff=None):
    G = to_graph(G)
    for path in all_simple_paths(G, source, target, cutoff):
        yield list(pairwise(path))


@should_run(no_other_edges)
def is_simple_path(G, nodes):
    G = to_graph(G)
    return algorithms.is_simple_path(G, nodes)
