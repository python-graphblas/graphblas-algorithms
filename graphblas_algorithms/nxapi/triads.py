from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_directed_graph, to_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import nbunch_keys, no_other_edges, should_run

__all__ = ["is_triad", "triadic_census"]


@should_run(no_other_edges)
def is_triad(G):
    G = to_graph(G)
    return algorithms.is_triad(G)


@not_implemented_for("undirected")
def triadic_census(G, nodelist=None):
    G = to_directed_graph(G)
    nodes = nbunch_keys(G, nodelist, unique=True)
    if nodelist is not None and len(nodelist) != len(nodes):
        raise ValueError("nodelist includes duplicate nodes or nodes not in G")
    return algorithms.triadic_census(G, nodes)
