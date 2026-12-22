import numpy as np

from graphblas_algorithms import linalg
from graphblas_algorithms.classes.digraph import to_directed_graph
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import check_nodelist

__all__ = ["directed_modularity_matrix", "modularity_matrix"]


def _to_dense(B):
    # NetworkX divides by the number of edges, even by 0
    return B.to_dense(fill_value=0 if B.nvals else np.nan)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def modularity_matrix(G, nodelist=None, weight=None):
    G = to_undirected_graph(G, weight=weight)
    check_nodelist(G, nodelist)
    rv = linalg.modularity_matrix(G, nodelist, weighted=weight is not None)
    return _to_dense(rv)


@not_implemented_for("undirected")
@not_implemented_for("multigraph")
def directed_modularity_matrix(G, nodelist=None, weight=None):
    G = to_directed_graph(G, weight=weight)
    check_nodelist(G, nodelist)
    rv = linalg.directed_modularity_matrix(G, nodelist, weighted=weight is not None)
    return _to_dense(rv)
