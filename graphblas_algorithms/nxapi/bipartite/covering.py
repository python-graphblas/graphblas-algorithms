from networkx.algorithms import bipartite

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_undirected_graph

from .._utils import can_run, networkx_errors
from ..exception import NetworkXException
from .basic import _check_one_way_to_split
from .matching import hopcroft_karp_matching  # noqa: F401  (NetworkX's module has it too)

__all__ = ["min_edge_cover"]


def _another_algorithm(bound):
    """Decline an algorithm of the caller's, which may take other graphs or do something else."""
    ours = None, bipartite.hopcroft_karp_matching, bipartite.eppstein_matching
    if bound["matching_algorithm"] in ours:
        return None
    return "`matching_algorithm` is supported only for functions of `nx.bipartite`"


@can_run(_another_algorithm)
@networkx_errors()
def min_edge_cover(G, matching_algorithm=None):
    G = to_undirected_graph(G)
    if len(G) == 0:
        return set()
    if algorithms.number_of_isolates(G) > 0:
        raise NetworkXException(
            "Graph has a node with no edge incident on it, so no edge cover exists."
        )
    _check_one_way_to_split(G)
    ends = algorithms.bipartite.minimum_edge_cover(G)
    pairs = G.vector_to_dict(ends, values_are_keys=True).items()
    return {*pairs, *((v, u) for u, v in pairs)}


# NetworkX's name for it when it dispatches, as `covering.min_edge_cover` has the plain one
min_edge_cover._dispatch_name = "bipartite_min_edge_cover"
