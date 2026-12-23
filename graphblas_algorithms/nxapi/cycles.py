from itertools import islice, pairwise
from math import isqrt

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import nbunch_keys, should_run
from .exception import NetworkXError, NetworkXNoCycle

__all__ = ["cycle_basis", "find_cycle", "girth"]


def _meets_a_cycle(bound):
    """The `should_run` rule of `find_cycle`: does NetworkX meet a cycle in its first steps?

    It mostly does, long before the graph could be converted. But it walks depth first, by the
    order of the edges, and so goes all along a ring or a ladder before it meets one. Where the
    direction of the edges counts, a way back to a node need not close a cycle.
    """
    import networkx as nx

    G, source, orientation = bound["G"], bound["source"], bound["orientation"]
    if G.is_directed() and orientation != "ignore" or source is not None and source not in G:
        return None
    # On a random graph or a grid the first cycle mostly takes 1 to 4 times the root of the number
    # of nodes. So many steps are quick beside a conversion.
    steps = 5 * isqrt(len(G))
    if source is None:  # nodes without edges are steps too
        source = list(islice(G, steps))
    seen = set()
    for tail, head, *way in islice(nx.edge_dfs(G, source, orientation, backend="networkx"), steps):
        if way == ["reverse"]:
            tail, head = head, tail
        if head == tail or head in seen:
            return "NetworkX meets a cycle in its first steps"
        seen.update((tail, head))
    return None


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def cycle_basis(G, root=None):
    G = to_undirected_graph(G)
    return algorithms.cycle_basis(G, root)


@should_run(_meets_a_cycle)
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
