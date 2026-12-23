from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms._helpers import TotalChange
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import networkx_errors
from ..exception import NetworkXPointlessConcept

__all__ = ["eigenvector_centrality"]


@not_implemented_for("multigraph")
@networkx_errors()
def eigenvector_centrality(G, max_iter=100, tol=1.0e-6, nstart=None, weight=None):
    G = to_graph(G, weight=weight, dtype=float)
    if len(G) == 0:
        raise NetworkXPointlessConcept("cannot compute centrality for the null graph")
    x = G.dict_to_vector(nstart, dtype=float, name="nstart")
    tol = TotalChange(len(G) * tol)  # NetworkX's `tol` is per node
    try:
        result = algorithms.eigenvector_centrality(G, max_iter=max_iter, tol=tol, nstart=x)
    except algorithms.exceptions.ConvergenceFailure as e:
        if e.change is None or not e.change < tol:
            raise
        result = e.result  # negative weights cancelled out, and NetworkX returns the zeros
    return G.vector_to_dict(result)
