from graphblas import binary, select

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import can_run, draw_seed, no_node_data
from .exception import NetworkXError

__all__ = ["random_reference", "sigma"]


@can_run(no_node_data)
@not_implemented_for("directed")
@not_implemented_for("multigraph")
def random_reference(G, niter=1, connectivity=True, seed=None):
    G = to_undirected_graph(G)
    _check(G)
    A = algorithms.rewire(G, _rounds(niter), connected=connectivity, seed=draw_seed(seed))._A
    if G.get_property("has_self_edges"):  # which NetworkX leaves where they are
        A << binary.any(A | select.diag(G._A).new(bool))
    return G.subgraph_of(A)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def sigma(G, niter=100, nrand=10, seed=None):
    G = to_undirected_graph(G)
    _check(G)
    try:
        return algorithms.sigma(G, _rounds(niter), nrand, seed=draw_seed(seed))
    except algorithms.exceptions.NoPath as e:
        raise NetworkXError("Graph is not connected.") from e


def _check(G):
    if len(G) < 4:
        raise NetworkXError("Graph has fewer than four nodes.")
    if G.number_of_edges() < 2:
        raise NetworkXError("Graph has fewer that 2 edges")


def _rounds(niter):
    """NetworkX swaps `niter` times for each edge, and a round here swaps half of them at most.

    With fewer than 100 rounds a graph with long paths can stay too much as it was.
    """
    return max(100, 2 * niter) if niter > 0 else 0
