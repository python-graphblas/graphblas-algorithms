import numpy as np

from graphblas_algorithms import linalg
from graphblas_algorithms.algorithms._helpers import to_array
from graphblas_algorithms.classes.digraph import to_directed_graph, to_undirected_graph

from .._utils import check_nodelist

__all__ = ["directed_modularity_matrix", "modularity_matrix"]


def _to_dense(B):
    # NetworkX divides by the number of edges, even by 0
    return to_array(B, 0 if B.nvals else np.nan)


def modularity_matrix(G, nodelist=None, weight=None):
    G = to_undirected_graph(G, weight=weight)
    check_nodelist(G, nodelist)
    rv = linalg.modularity_matrix.unchecked(G, nodelist, weighted=True)
    return _to_dense(rv)


def directed_modularity_matrix(G, nodelist=None, weight=None):
    G = to_directed_graph(G, weight=weight)
    check_nodelist(G, nodelist)
    rv = linalg.directed_modularity_matrix.unchecked(G, nodelist, weighted=True)
    return _to_dense(rv)
