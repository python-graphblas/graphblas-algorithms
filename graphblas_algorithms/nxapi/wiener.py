from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.utils import not_implemented_for

from .exception import NetworkXPointlessConcept

__all__ = ["gutman_index", "hyper_wiener_index", "schultz_index", "wiener_index"]


def _answer(kernel, *args, **kwargs):
    """`kernel(*args, **kwargs)`, raising NetworkX's errors for no nodes and a negative cycle."""
    try:
        return kernel(*args, **kwargs)
    except algorithms.exceptions.PointlessConcept as e:
        raise NetworkXPointlessConcept(*e.args) from e
    except algorithms.exceptions.Unbounded as e:
        # What NetworkX's Dijkstra raises on a negative cycle.
        raise ValueError("Contradictory paths found:", "negative weights?") from e


def wiener_index(G, weight=None):
    G = to_graph(G, weight=weight)
    return _answer(algorithms.wiener_index, G, weighted=True)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def schultz_index(G, weight=None):
    G = to_graph(G, weight=weight)
    return _answer(algorithms.schultz_index, G, weighted=True)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def gutman_index(G, weight=None):
    G = to_graph(G, weight=weight)
    return _answer(algorithms.gutman_index, G, weighted=True)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def hyper_wiener_index(G, weight=None):
    G = to_graph(G, weight=weight)
    return _answer(algorithms.hyper_wiener_index, G, weighted=True)
