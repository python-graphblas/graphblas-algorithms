from graphblas import select

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import can_run, needs_positive_weights
from ..exception import NetworkXError, NetworkXPointlessConcept

__all__ = ["current_flow_closeness_centrality", "information_centrality"]


@can_run(needs_positive_weights)
@not_implemented_for("directed")
def current_flow_closeness_centrality(G, weight=None, dtype=float, solver="lu"):
    G = to_undirected_graph(G, weight=weight)
    if len(G) < 2:
        return dict.fromkeys(G, 1.0)
    result = _by_strength(
        algorithms.current_flow_closeness_centrality, G, solver, weighted=weight is not None
    )
    return G.vector_to_nodemap(result * (1 / (len(G) - 1)))


information_centrality = current_flow_closeness_centrality


def _by_strength(func, G, solver, *, weighted):
    """`func(G)`, where weights are strengths, with NetworkX's errors.

    `dtype` and `solver` choose how NetworkX computes. Here there is one way, in double precision.
    """
    if solver not in {"full", "lu", "cg"}:
        raise ValueError(f"solver must be 'full', 'lu' or 'cg'; got {solver!r}")
    if len(G) == 0:
        raise NetworkXPointlessConcept("Connectivity is undefined for the null graph.")
    if weighted:  # nothing goes through an edge without strength
        G = G._of(select.valuene(G._A, 0).new(), G._weight, G._key_to_id)
    try:
        return func(G, weighted=weighted, conductance=True)
    except algorithms.exceptions.NoPath as e:
        raise NetworkXError("Graph not connected.") from e
