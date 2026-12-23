from itertools import chain

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.matching import by_row
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import no_other_edges, should_run

__all__ = ["is_edge_cover"]


@should_run(no_other_edges)
@not_implemented_for("directed")
def is_edge_cover(G, cover):
    G = to_undirected_graph(G)
    if by_row(cover):
        return algorithms.is_edge_cover(G, cover)
    return set(G) <= set(chain.from_iterable(cover))
