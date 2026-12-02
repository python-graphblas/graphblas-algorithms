from graphblas_algorithms import algorithms
from graphblas_algorithms.classes._utils import PRESERVE
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run
from ..exception import NetworkXError

__all__ = [
    "compose",
    "difference",
    "disjoint_union",
    "full_join",
    "intersection",
    "symmetric_difference",
    "union",
]


def union(G, H, rename=()):
    G = to_graph(G, weight=PRESERVE)
    H = to_graph(H, weight=PRESERVE)
    try:
        return algorithms.union(G, H, rename=rename)
    except algorithms.exceptions.GraphBlasAlgorithmException as e:
        raise NetworkXError(*e.args) from e


def disjoint_union(G, H):
    G = to_graph(G, weight=PRESERVE)
    H = to_graph(H, weight=PRESERVE)
    try:
        return algorithms.disjoint_union(G, H)
    except algorithms.exceptions.GraphBlasAlgorithmException as e:
        raise NetworkXError(*e.args) from e


def intersection(G, H):
    G = to_graph(G)
    H = to_graph(H)
    try:
        return algorithms.intersection(G, H)
    except algorithms.exceptions.GraphBlasAlgorithmException as e:
        raise NetworkXError(*e.args) from e


def _orientation_decides(name):
    """A hook declining a mixed pair whose result NetworkX takes from an undirected edge's report.

    NetworkX tests each edge of the undirected graph against the directed one as the edge is
    reported, (u, v) or (v, u), so WHICH edges the result holds follows that report: for one
    graph, NetworkX gives several results as its nodes are added in other orders. A DiGraph
    less a Graph tests directed edges against undirected ones, which no report changes, and is
    served.
    """

    def hook(bound):
        G_directed = bound["G"].is_directed()
        if G_directed == bound["H"].is_directed():
            return None
        if name == "difference" and G_directed:
            return None
        return (
            f"{name} of a Graph and a DiGraph keeps the edges the Graph reports in one direction "
            "and not the other, so its edges follow NetworkX's adjacency order; networkx serves it"
        )

    return hook


def _check_mixed(hook, G, H):
    # A direct call does not pass through `can_run`.
    if (reason := hook({"G": G, "H": H})) is not None:
        raise NotImplementedError(reason)


_difference_rule = _orientation_decides("difference")
_symmetric_difference_rule = _orientation_decides("symmetric_difference")


@can_run(_difference_rule)
def difference(G, H):
    _check_mixed(_difference_rule, G, H)
    G = to_graph(G)
    H = to_graph(H)
    try:
        return algorithms.difference(G, H)
    except algorithms.exceptions.GraphBlasAlgorithmException as e:
        raise NetworkXError(*e.args) from e


@can_run(_symmetric_difference_rule)
def symmetric_difference(G, H):
    _check_mixed(_symmetric_difference_rule, G, H)
    G = to_graph(G)
    H = to_graph(H)
    try:
        return algorithms.symmetric_difference(G, H)
    except algorithms.exceptions.GraphBlasAlgorithmException as e:
        raise NetworkXError(*e.args) from e


def compose(G, H):
    G = to_graph(G, weight=PRESERVE)
    H = to_graph(H, weight=PRESERVE)
    try:
        return algorithms.compose(G, H)
    except algorithms.exceptions.GraphBlasAlgorithmException as e:
        raise NetworkXError(*e.args) from e


def _without_edge_data(bound):
    # NetworkX gives the edges a join adds no data, so with edge data in either graph the
    # result has two kinds of edge, which one matrix cannot hold
    if bound["G"].is_directed() != bound["H"].is_directed():
        return None  # refused below as NetworkX refuses it, edge data or not
    for graph in (bound["G"], bound["H"]):
        if hasattr(graph, "_adj"):
            has_data = any(data for nbrs in graph._adj.values() for data in nbrs.values())
        else:
            has_data = graph._weight is not None and graph._A.nvals > 0
        if has_data:
            return "full_join with edge data mixes bare and weighted edges; networkx serves it"
    return None


@can_run(_without_edge_data)
def full_join(G, H, rename=(None, None)):
    G = to_graph(G, weight=PRESERVE)
    H = to_graph(H, weight=PRESERVE)
    try:
        return algorithms.full_join(G, H, rename=rename)
    except algorithms.exceptions.GraphBlasAlgorithmException as e:
        raise NetworkXError(*e.args) from e
