from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import no_other_edges, often_stops_early, one_pass, should_run
from .exception import NetworkXError

__all__ = ["is_matching", "is_maximal_matching", "is_perfect_matching", "maximal_matching"]


@not_implemented_for("multigraph")
@not_implemented_for("directed")
@should_run(one_pass)
def maximal_matching(G):
    G = to_undirected_graph(G)
    # NetworkX's function takes no seed, so give the same answer each time
    u, v = algorithms.maximal_matching(G, weighted=False, seed=0).to_coo()
    once = u < v
    return set(zip(G.list_to_keys(u[once]), G.list_to_keys(v[once]), strict=True))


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
