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


def _same_directedness(bound):
    # NetworkX's answer for one directed graph and one undirected depends on the order in which
    # the undirected one reports its edges; NetworkX does not refuse the pair, so it serves it.
    if bound["G"].is_directed() != bound["H"].is_directed():
        return "one directed graph and one undirected; networkx serves it"
    return None


@can_run(_same_directedness)
def difference(G, H):
    G = to_graph(G)
    H = to_graph(H)
    try:
        return algorithms.difference(G, H)
    except algorithms.exceptions.GraphBlasAlgorithmException as e:
        raise NetworkXError(*e.args) from e


@can_run(_same_directedness)
def symmetric_difference(G, H):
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
