from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import no_other_edges, often_stops_early, should_run
from .exception import NetworkXError

__all__ = ["is_matching", "is_maximal_matching", "is_perfect_matching"]


def _check(func, G, matching):
    if isinstance(matching, dict):
        from networkx.algorithms.matching import matching_dict_to_set

        matching = matching_dict_to_set(matching)
    try:
        return func(G, matching)
    except ValueError as exc:
        raise NetworkXError(*exc.args) from None


@should_run(no_other_edges)
def is_matching(G, matching):
    G = to_graph(G)
    return _check(algorithms.is_matching, G, matching)


@should_run(often_stops_early)
def is_maximal_matching(G, matching):
    G = to_graph(G)
    return _check(algorithms.is_maximal_matching, G, matching)


@should_run(no_other_edges)
def is_perfect_matching(G, matching):
    G = to_graph(G)
    return _check(algorithms.is_perfect_matching, G, matching)
