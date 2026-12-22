from graphblas_algorithms import algorithms
from graphblas_algorithms.classes._utils import PRESERVE
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import Graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import can_run, should_run
from ..exception import NetworkXError

__all__ = [
    "cartesian_product",
    "lexicographic_product",
    "power",
    "strong_product",
    "tensor_product",
]


def _without_nx_data(bound):
    """NetworkX does not hand over the edge data of a graph it converts for these names."""
    for G in (bound["G"], bound["H"]):
        if not isinstance(G, Graph) and any(data for *_, data in G.edges(data=True)):
            return "NetworkX does not hand over the edge weights that the product keeps"
    return None


def _unweighted(bound):
    """These two put a pair of values on an edge where both graphs have them."""
    for G in (bound["G"], bound["H"]):
        if isinstance(G, Graph) and G._weight is not None and G._A.nvals:
            return (
                "the product of weighted graphs has pairs of weights on its edges; "
                "`graphblas_algorithms.tensor_product` and `strong_product` ignore the weights"
            )
    return _without_nx_data(bound)


def _small(bound):
    # About where converting costs what NetworkX's loops do: random graphs of mean degree 4
    if len(bound["G"]) * len(bound["H"]) < 100:
        return "NetworkX builds a small product sooner than the graphs are converted"
    return None


def _few_nodes(bound):
    if len(bound["G"]) < 20:
        return "NetworkX searches a small graph sooner than it is converted"
    return None


def _product(func, G, H):
    try:
        return func(G, H)
    except algorithms.exceptions.GraphBlasAlgorithmException as e:
        raise NetworkXError(*e.args) from e


@should_run(_small)
@can_run(_without_nx_data)
def cartesian_product(G, H):
    G = to_graph(G, weight=PRESERVE)
    H = to_graph(H, weight=PRESERVE)
    return _product(algorithms.cartesian_product, G, H)


@should_run(_small)
@can_run(_without_nx_data)
def lexicographic_product(G, H):
    G = to_graph(G, weight=PRESERVE)
    H = to_graph(H, weight=PRESERVE)
    return _product(algorithms.lexicographic_product, G, H)


@should_run(_small)
@can_run(_unweighted)
def tensor_product(G, H):
    G = to_graph(G)
    H = to_graph(H)
    return _product(algorithms.tensor_product, G, H)


@should_run(_small)
@can_run(_unweighted)
def strong_product(G, H):
    G = to_graph(G)
    H = to_graph(H)
    return _product(algorithms.strong_product, G, H)


@should_run(_few_nodes)
@not_implemented_for("directed")
def power(G, k):
    G = to_graph(G)
    return algorithms.power(G, k)
