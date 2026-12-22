from itertools import pairwise

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import nbunch_keys
from .exception import NetworkXError, NetworkXNoCycle

__all__ = ["find_cycle", "girth"]


def find_cycle(G, source=None, orientation=None):
    G = to_graph(G)
    sources = nbunch_keys(G, source, unique=True)
    direction = "out"
    if G.is_directed():
        try:
            direction = {None: "out", "original": "out", "reverse": "in", "ignore": "both"}[
                orientation
            ]
        except KeyError:
            raise NetworkXError("invalid orientation argument.") from None
    nodes = algorithms.find_cycle(G, sources, direction=direction)
    if not nodes:
        raise NetworkXNoCycle("No cycle found.")
    steps = list(pairwise([*nodes, nodes[0]]))
    if orientation is None:
        return steps
    # An edge is named in its own direction, whichever way the cycle takes it.
    return [
        (
            (u, v, "forward")
            if direction == "out" or direction == "both" and G.has_edge(u, v)
            else (v, u, "reverse")
        )
        for u, v in steps
    ]


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def girth(G):
    G = to_undirected_graph(G)
    return algorithms.girth(G)
