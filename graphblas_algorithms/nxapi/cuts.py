from graphblas import Vector, binary

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms import cuts
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import few_given, nbunch_keys, should_run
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


def _few_on_both_sides(bound):
    # In a directed graph NetworkX reads the edges out of T too. Without T its `cut_size` raises
    if bound["G"].is_directed() and few_given("T")(bound) is None:
        return None
    return few_given("S")(bound)


@should_run(_few_on_both_sides)
def cut_size(G, S, T=None, weight=None):
    G = to_graph(G, weight=weight)
    S = G.set_to_vector(S, ignore_extra=True)
    T = G.set_to_vector(T, ignore_extra=True)
    return algorithms.cut_size(G, S, T, is_weighted=weight is not None)


def _counts(G, nbunch):
    """How many times `nbunch` names each node `G` has, as NetworkX's volume sums a degree view.

    A degree view over an nbunch skips an absent member and yields a repeated one each time.
    """
    ids = [G._key_to_id[key] for key in nbunch_keys(G, nbunch)]
    return Vector.from_coo(ids, [1] * len(ids), dtype=int, size=len(G), dup_op=binary.plus)


@should_run(few_given("S"))
def volume(G, S, weight=None):
    G = to_graph(G, weight=weight)
    return cuts._volume(G, _counts(G, S), weighted=weight is not None)


def _cut_and_volumes(G, S, T, weight):
    """The volumes count a repeated member each time and the cut counts it once, as in NetworkX."""
    T = None if T is None else _counts(G, T)
    return cuts._cut_and_volumes(G, _counts(G, S), T, weight is not None)


def normalized_cut_size(G, S, T=None, weight=None):
    G = to_graph(G, weight=weight)
    cut, volume_S, volume_T = _cut_and_volumes(G, S, T, weight)
    return cut * (1 / volume_S + 1 / volume_T)


def conductance(G, S, T=None, weight=None):
    G = to_graph(G, weight=weight)
    cut, volume_S, volume_T = _cut_and_volumes(G, S, T, weight)
    return cut / min(volume_S, volume_T)


@should_run(_few_on_both_sides)
def edge_expansion(G, S, T=None, weight=None):
    # NetworkX divides by the sizes of the sets as given
    s_size = len(S)
    t_size = None if T is None else len(T)
    G = to_graph(G, weight=weight)
    S = G.set_to_vector(S, ignore_extra=True)
    T = G.set_to_vector(T, ignore_extra=True)
    return algorithms.edge_expansion(
        G, S, T, is_weighted=weight is not None, s_size=s_size, t_size=t_size
    )


def mixing_expansion(G, S, T=None, weight=None):
    G = to_graph(G, weight=weight)
    S = G.set_to_vector(S, ignore_extra=True)
    T = G.set_to_vector(T, ignore_extra=True)
    return algorithms.mixing_expansion(G, S, T, is_weighted=weight is not None)


@should_run(few_given("S"))
def node_expansion(G, S):
    s_size = len(S)  # as given, as in `edge_expansion`
    G = to_graph(G)
    try:
        S = G.list_to_vector(S)
    except KeyError as exc:
        kind = "digraph" if G.is_directed() else "graph"
        raise NetworkXError(f"The node {exc.args[0]} is not in the {kind}.") from exc
    return algorithms.node_expansion(G, S, s_size=s_size)


@should_run(few_given("S"))
def boundary_expansion(G, S):
    s_size = len(S)  # as given, as in `edge_expansion`
    G = to_graph(G)
    S = G.set_to_vector(S, ignore_extra=True)
    return algorithms.boundary_expansion(G, S, s_size=s_size)
