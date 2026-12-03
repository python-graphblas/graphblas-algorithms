from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import should_run
from .exception import NetworkXPointlessConcept

__all__ = ["gutman_index", "hyper_wiener_index", "schultz_index", "wiener_index"]


def _answer(kernel, G):
    """`kernel(G)`, raising what NetworkX raises for the null graph and a negative cycle."""
    try:
        return kernel(G)
    except algorithms.exceptions.PointlessConcept as e:
        raise NetworkXPointlessConcept(*e.args) from e
    except algorithms.exceptions.Unbounded as e:
        # What NetworkX's Dijkstra raises on a negative cycle.
        raise ValueError("Contradictory paths found:", "negative weights?") from e


def _no_node_named_weight(name):
    def hook(bound):
        # NetworkX's degrees are `dict(G.degree, weight=weight)`: a node named "weight" gets the
        # argument as its degree, and the sum raises TypeError, or the graph is disconnected and
        # the index is inf. This backend gives the index the node's degree makes.
        if "weight" in bound["G"]:
            return (
                f'{name} with a node named "weight": NetworkX takes that node\'s degree from the '
                "`weight` argument, and this backend from its edges; left to the next backend "
                "or NetworkX"
            )
        return None

    return hook


def wiener_index(G, weight=None):
    G = to_graph(G, weight=weight)
    return _answer(algorithms.wiener_index, G)


@should_run(_no_node_named_weight("schultz_index"))
@not_implemented_for("directed")
@not_implemented_for("multigraph")
def schultz_index(G, weight=None):
    """The index NetworkX gives, here also for a graph with a node named "weight"."""
    G = to_graph(G, weight=weight)
    return _answer(algorithms.schultz_index, G)


@should_run(_no_node_named_weight("gutman_index"))
@not_implemented_for("directed")
@not_implemented_for("multigraph")
def gutman_index(G, weight=None):
    """As `schultz_index`, with a node named "weight" too."""
    G = to_graph(G, weight=weight)
    return _answer(algorithms.gutman_index, G)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def hyper_wiener_index(G, weight=None):
    G = to_graph(G, weight=weight)
    return _answer(algorithms.hyper_wiener_index, G)
