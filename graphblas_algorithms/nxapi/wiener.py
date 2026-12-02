from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import can_run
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
        # argument as its degree, and the sum raises TypeError.
        if "weight" in bound["G"]:
            return f'{name} on a node named "weight" raises in networkx; networkx serves it'
        return None

    return hook


_schultz_rule = _no_node_named_weight("schultz_index")
_gutman_rule = _no_node_named_weight("gutman_index")


def wiener_index(G, weight=None):
    G = to_graph(G, weight=weight)
    return _answer(algorithms.wiener_index, G)


@can_run(_schultz_rule)
@not_implemented_for("directed")
@not_implemented_for("multigraph")
def schultz_index(G, weight=None):
    # Again here: a direct call does not pass through `can_run`.
    if (reason := _schultz_rule({"G": G, "weight": weight})) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G, weight=weight)
    return _answer(algorithms.schultz_index, G)


@can_run(_gutman_rule)
@not_implemented_for("directed")
@not_implemented_for("multigraph")
def gutman_index(G, weight=None):
    # As in `schultz_index`.
    if (reason := _gutman_rule({"G": G, "weight": weight})) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G, weight=weight)
    return _answer(algorithms.gutman_index, G)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def hyper_wiener_index(G, weight=None):
    G = to_graph(G, weight=weight)
    return _answer(algorithms.hyper_wiener_index, G)
