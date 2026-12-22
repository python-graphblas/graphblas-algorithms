from itertools import pairwise

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import nbunch_keys, should_run
from .exception import NetworkXError, NetworkXNoCycle

__all__ = ["find_cycle", "girth"]


def _has_cycles(bound):
    """The `should_run` rule of `find_cycle`: with more edges than nodes there are several cycles.

    With as many there may be only one, and NetworkX can walk most of the graph to meet it. None of
    this holds for cycles that follow the direction of the edges, and NetworkX is very slow on a
    directed graph without one.
    """
    G = bound["G"]
    any_way = not G.is_directed() or bound["orientation"] == "ignore"
    if any_way and G.number_of_edges() > len(G):
        return "there are cycles, and NetworkX most often meets one within a few steps"
    return None


@should_run(_has_cycles)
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
