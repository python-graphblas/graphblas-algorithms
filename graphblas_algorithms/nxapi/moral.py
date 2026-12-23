from graphblas_algorithms import algorithms
from graphblas_algorithms.classes._values import PRESERVE
from graphblas_algorithms.classes.digraph import to_directed_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import can_run, no_data_to_lose

__all__ = ["moral_graph"]


@can_run(no_data_to_lose)
@not_implemented_for("undirected")
def moral_graph(G):
    G = to_directed_graph(G, weight=PRESERVE)
    return algorithms.moral_graph(G)
