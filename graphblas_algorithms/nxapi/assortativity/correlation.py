from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .mixing import degree_mixing_matrix  # noqa: F401 (NetworkX's module has it too)
from .pairs import _check_xy, _members, node_degree_xy  # noqa: F401 (as above)

__all__ = ["degree_assortativity_coefficient", "degree_pearson_correlation_coefficient"]


def degree_assortativity_coefficient(G, x="out", y="in", weight=None, nodes=None):
    G = to_graph(G, weight=weight)
    _check_xy(G, x, y)
    return algorithms.degree_assortativity_coefficient(
        G, x, y, weighted=weight is not None, nodes=_members(G, nodes)
    )


# NetworkX computes the same number in two ways
def degree_pearson_correlation_coefficient(G, x="out", y="in", weight=None, nodes=None):
    G = to_graph(G, weight=weight)
    return degree_assortativity_coefficient(G, x, y, weight, nodes)
