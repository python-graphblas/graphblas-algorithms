from graphblas_algorithms import algorithms
from graphblas_algorithms.classes._utils import PRESERVE
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import Graph

from .._utils import can_run, should_run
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


def _data_kept(*, join=False):
    """Leave a conversion to NetworkX where the result would give a bare edge a weight of 1.

    That is a graph with edge data beside one without, or any edge data in a `full_join`,
    whose new edges NetworkX leaves bare.
    """

    def hook(bound):
        graphs = bound["graphs"] if "graphs" in bound else [bound["G"], bound["H"]]
        if any(isinstance(G, Graph) for G in graphs):
            return None
        kinds = {
            any(data for nbrs in G._adj.values() for data in nbrs.values())
            for G in graphs
            if any(G._adj.values())
        }
        if True in kinds and (join or False in kinds):
            return "networkx leaves bare edges without data"
        return None

    return hook


@should_run(_data_kept())
def union(G, H, rename=()):
    G = to_graph(G, weight=PRESERVE)
    H = to_graph(H, weight=PRESERVE)
    try:
        return algorithms.union(G, H, rename=rename)
    except algorithms.exceptions.GraphBlasAlgorithmException as e:
        raise NetworkXError(*e.args) from e


@should_run(_data_kept())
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


# NetworkX tests each edge of an undirected graph against a directed one in the direction the
# undirected one reports it, so its answer depends on the order the nodes were added in.
_MIXED = "one directed graph and one undirected are not supported"


def _directed_or_same(bound):
    # A directed G less an undirected H tests no undirected edge.
    if bound["H"].is_directed() and not bound["G"].is_directed():
        return _MIXED
    return None


def _same_directedness(bound):
    return _MIXED if bound["G"].is_directed() != bound["H"].is_directed() else None


@can_run(_directed_or_same)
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


@should_run(_data_kept())
def compose(G, H):
    G = to_graph(G, weight=PRESERVE)
    H = to_graph(H, weight=PRESERVE)
    try:
        return algorithms.compose(G, H)
    except algorithms.exceptions.GraphBlasAlgorithmException as e:
        raise NetworkXError(*e.args) from e


@should_run(_data_kept(join=True))
def full_join(G, H, rename=(None, None)):
    G = to_graph(G, weight=PRESERVE)
    H = to_graph(H, weight=PRESERVE)
    try:
        return algorithms.full_join(G, H, rename=rename)
    except algorithms.exceptions.GraphBlasAlgorithmException as e:
        raise NetworkXError(*e.args) from e
