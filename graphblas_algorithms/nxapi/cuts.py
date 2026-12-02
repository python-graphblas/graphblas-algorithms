from graphblas import Vector, binary

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import can_run, iterators_read_before_sums, nbunch_keys
from .exception import NetworkXError

__all__ = [
    "boundary_expansion",
    "conductance",
    "cut_size",
    "edge_expansion",
    "mixing_expansion",
    "node_expansion",
    "normalized_cut_size",
    "volume",
]


@can_run(iterators_read_before_sums("cut_size", "S", "T"))
def cut_size(G, S, T=None, weight=None):
    is_multigraph = G.is_multigraph()
    G = to_graph(G, weight=weight)
    S = G.set_to_vector(S, ignore_extra=True)
    T = G.set_to_vector(T, ignore_extra=True)
    return algorithms.cut_size(G, S, T, is_weighted=is_multigraph or weight is not None)


def _counts(G, nbunch):
    """How many times `nbunch` names each node `G` has, as NetworkX's volume sums a degree view.

    A degree view over an nbunch skips an absent member and yields a repeated one each time.
    """
    ids = [G._key_to_id[key] for key in nbunch_keys(G, nbunch)]
    return Vector.from_coo(ids, [1] * len(ids), dtype=int, size=len(G), dup_op=binary.plus)


@can_run(iterators_read_before_sums("volume", "S"))
def volume(G, S, weight=None):
    is_multigraph = G.is_multigraph()
    G = to_graph(G, weight=weight)
    return algorithms.volume(G, _counts(G, S), weighted=is_multigraph or weight is not None)


def normalized_cut_size(G, S, T=None, weight=None):
    is_multigraph = G.is_multigraph()
    G = to_graph(G, weight=weight)
    S = _counts(G, S)
    T = (~S.S).new() if T is None else _counts(G, T)
    return algorithms.normalized_cut_size(G, S, T, is_weighted=is_multigraph or weight is not None)


def conductance(G, S, T=None, weight=None):
    is_multigraph = G.is_multigraph()
    G = to_graph(G, weight=weight)
    S = _counts(G, S)
    T = (~S.S).new() if T is None else _counts(G, T)
    return algorithms.conductance(G, S, T, is_weighted=is_multigraph or weight is not None)


def edge_expansion(G, S, T=None, weight=None):
    is_multigraph = G.is_multigraph()
    # NetworkX divides by the sizes of the sets as given, and fills an omitted T with the
    # nodes of G not in S
    s_size = len(S)
    G = to_graph(G, weight=weight)
    S = G.set_to_vector(S, ignore_extra=True)
    if T is None:
        # filled here: a directed cut also counts edges out of T, and edge_boundary fills only
        # a second set
        T = (~S.S).new()
        t_size = T.nvals
    else:
        t_size = len(T)
        T = G.set_to_vector(T, ignore_extra=True)
    return algorithms.edge_expansion(
        G, S, T, is_weighted=is_multigraph or weight is not None, s_size=s_size, t_size=t_size
    )


def mixing_expansion(G, S, T=None, weight=None):
    is_multigraph = G.is_multigraph()
    G = to_graph(G, weight=weight)
    S = G.set_to_vector(S, ignore_extra=True)
    T = G.set_to_vector(T, ignore_extra=True)
    return algorithms.mixing_expansion(G, S, T, is_weighted=is_multigraph or weight is not None)


def node_expansion(G, S):
    s_size = len(S)  # as given, as in `edge_expansion`
    G = to_graph(G)
    for node in S:
        # NetworkX reads each member's neighbors, which raises for an absent node
        if node not in G._key_to_id:
            kind = "digraph" if G.is_directed() else "graph"
            raise NetworkXError(f"The node {node} is not in the {kind}.")
    S = G.list_to_vector(S)
    return algorithms.node_expansion(G, S, s_size=s_size)


def boundary_expansion(G, S):
    s_size = len(S)  # as given, as in `edge_expansion`
    G = to_graph(G)
    S = G.set_to_vector(S, ignore_extra=True)
    return algorithms.boundary_expansion(G, S, s_size=s_size)
