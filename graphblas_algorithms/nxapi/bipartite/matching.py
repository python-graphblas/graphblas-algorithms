import numpy as np
from graphblas.semiring import any_pair

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms._helpers import axb_options
from graphblas_algorithms.algorithms.bipartite.matching import cover_of, edges_across
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import networkx_errors, should_run
from ..exception import NetworkXError
from .basic import _check_one_way_to_split
from .basic import sets as bipartite_sets
from .matrix import biadjacency_matrix  # noqa: F401  (NetworkX's module has it too)

__all__ = [
    "eppstein_matching",
    "hopcroft_karp_matching",
    "maximum_matching",
    "minimum_weight_full_matching",
    "to_vertex_cover",
]


def _edges_go_both_ways(bound):
    """Leave directed graphs to NetworkX, which only follows the edges from `top_nodes`."""
    return "NetworkX reads directed edges one way" if bound["G"].is_directed() else None


def _matching(G, top_nodes, *, ignore_extra=False):
    top = None
    if top_nodes is None:
        _check_one_way_to_split(G)
    else:
        top = G.set_to_vector(top_nodes, ignore_extra=ignore_extra)
        if any_pair[bool](G._A @ top).new(mask=top.S, **axb_options(top.S)).nvals > 0:
            raise NetworkXError("Graph is not bipartite.")
    pairs = algorithms.bipartite.maximum_matching(G, top)
    return G.vector_to_dict(pairs, values_are_keys=True)


@should_run(_edges_go_both_ways)
@networkx_errors()
def hopcroft_karp_matching(G, top_nodes=None):
    return _matching(to_graph(G), top_nodes)


maximum_matching = hopcroft_karp_matching


@should_run(_edges_go_both_ways)
@networkx_errors()
def eppstein_matching(G, top_nodes=None):
    return _matching(to_graph(G), top_nodes, ignore_extra=True)


@should_run(_edges_go_both_ways)
@networkx_errors()
def to_vertex_cover(G, matching, top_nodes=None):
    G = to_graph(G)
    if top_nodes is None:
        _check_one_way_to_split(G)
    top, bottom, _, is_top = edges_across(G, G.set_to_vector(top_nodes))
    if len(top) < G._A.nvals / (1 if G.is_directed() else 2):
        raise NetworkXError("Graph is not bipartite.")
    mate = np.full(len(G), -1)
    ids, mates = G.list_to_ids(list(matching)), G.list_to_ids(list(matching.values()))
    mate[ids], mate[mates] = mates, ids
    return G.vector_to_set(cover_of(mate, top, bottom, is_top))


@should_run(_edges_go_both_ways)
@networkx_errors()
def minimum_weight_full_matching(G, top_nodes=None, weight="weight"):
    G = to_graph(G, weight=weight)
    top, _ = bipartite_sets(G, top_nodes)
    if not top:
        raise NetworkXError("row_order is empty list")
    pairs = algorithms.bipartite.minimum_weight_full_matching(G, list(top))
    return G.vector_to_dict(pairs, values_are_keys=True)
