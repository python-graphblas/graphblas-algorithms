from functools import partial

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes._values import PRESERVE
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import Graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import can_run, networkx_errors, no_data_to_lose, should_run

__all__ = [
    "cartesian_product",
    "lexicographic_product",
    "power",
    "strong_product",
    "tensor_product",
]


# NetworkX does not say that the products keep the data of the edges
_no_edge_data = partial(no_data_to_lose, nodes=False)


def _unweighted(bound):
    """These two put a pair of values on an edge where both graphs have them."""
    for G in (bound["G"], bound["H"]):
        if isinstance(G, Graph) and G._weight is not None and G._A.nvals:
            return (
                "the product of weighted graphs has pairs of weights on its edges; "
                "`graphblas_algorithms.tensor_product` and `strong_product` ignore the weights"
            )
    return _no_edge_data(bound)


def _small(bound):
    # On random small graphs this loses 1 to 19 us a call, and `len(G) * len(H) < 100` 28 to 157
    G, H = bound["G"], bound["H"]
    if len(G) * len(H) >= 300:  # NetworkX takes a while to count the edges of a large graph
        return None
    if (len(G) + G.number_of_edges()) * (len(H) + H.number_of_edges()) < 300:
        return "NetworkX builds a small product sooner than the graphs are converted"
    return None


def _small_lexicographic(bound):
    G, H = bound["G"], bound["H"]
    # An edge of G joins each node of one copy of H to each of another, though H may have no edges
    if len(G) * len(H) < 300 <= G.number_of_edges() * len(H) ** 2:
        return None
    return _small(bound)


def _few_nodes(bound):
    if len(bound["G"]) < 20:
        return "NetworkX searches a small graph sooner than it is converted"
    return None


@should_run(_small)
@can_run(_no_edge_data)
@networkx_errors()
def cartesian_product(G, H):
    G = to_graph(G, weight=PRESERVE)
    H = to_graph(H, weight=PRESERVE)
    return algorithms.cartesian_product(G, H)


@should_run(_small_lexicographic)
@can_run(_no_edge_data)
@networkx_errors()
def lexicographic_product(G, H):
    G = to_graph(G, weight=PRESERVE)
    H = to_graph(H, weight=PRESERVE)
    return algorithms.lexicographic_product(G, H)


@should_run(_small)
@can_run(_unweighted)
@networkx_errors()
def tensor_product(G, H):
    G = to_graph(G)
    H = to_graph(H)
    return algorithms.tensor_product(G, H)


@should_run(_small)
@can_run(_unweighted)
@networkx_errors()
def strong_product(G, H):
    G = to_graph(G)
    H = to_graph(H)
    return algorithms.strong_product(G, H)


@should_run(_few_nodes)
@not_implemented_for("directed")
def power(G, k):
    G = to_graph(G)
    return algorithms.power(G, k)
