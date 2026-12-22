from graphblas_algorithms import linalg
from graphblas_algorithms.classes.digraph import to_directed_graph
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import check_nodelist

__all__ = ["directed_modularity_matrix", "modularity_matrix"]


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def modularity_matrix(G, nodelist=None, weight=None):
    G = to_undirected_graph(G, weight=weight)
    check_nodelist(G, nodelist)
    rv = linalg.modularity_matrix(G, nodelist, is_weighted=weight is not None)
    return rv.to_dense(fill_value=0)


@not_implemented_for("undirected")
@not_implemented_for("multigraph")
def directed_modularity_matrix(G, nodelist=None, weight=None):
    G = to_directed_graph(G, weight=weight)
    check_nodelist(G, nodelist)
    rv = linalg.directed_modularity_matrix(G, nodelist, is_weighted=weight is not None)
    return rv.to_dense(fill_value=0)
