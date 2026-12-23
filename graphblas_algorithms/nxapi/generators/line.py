from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import DiGraph, to_graph
from graphblas_algorithms.classes.graph import Graph

from .._utils import can_run, class_to_make, should_run

__all__ = ["line_graph"]


def _same_kind(bound):
    G, create_using = bound["G"], bound["create_using"]
    if create_using is None:
        return None
    try:
        if (class_to_make(create_using) is DiGraph) == G.is_directed():
            return None
    except NotImplementedError as exc:
        return str(exc)
    return "`create_using` must be directed if `G` is, and undirected if not"


def _small(bound):
    G = bound["G"]
    if bound["create_using"] in (Graph, DiGraph):
        return None  # NetworkX cannot make one of ours
    # Each square is about the time of the edges that a node makes. The two take 0.3 ms here
    if G.number_of_edges() < 100 and sum(degree**2 for _, degree in G.degree) < 800:
        return "NetworkX makes a small line graph sooner than the graph is converted"
    return None


@should_run(_small)
@can_run(_same_kind)
def line_graph(G, create_using=None):
    return algorithms.line_graph(to_graph(G))
