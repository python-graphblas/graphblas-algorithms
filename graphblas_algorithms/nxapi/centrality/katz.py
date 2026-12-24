import numpy as np
from graphblas import Vector, binary

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms._iteration import TotalChange
from graphblas_algorithms.algorithms._linear import solve
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import networkx_errors
from ..exception import NetworkXError

__all__ = ["katz_centrality", "katz_centrality_numpy"]


@networkx_errors()
def katz_centrality(
    G,
    alpha=0.1,
    beta=1.0,
    max_iter=1000,
    tol=1.0e-6,
    nstart=None,
    normalized=True,
    weight=None,
):
    G = to_graph(G, weight=weight, dtype=float)
    if len(G) == 0:
        return {}
    x = G.dict_to_vector(nstart, dtype=float, name="nstart")
    try:
        b = float(beta)
    except (TypeError, ValueError) as e:
        if set(beta) != G._key_to_id.keys():
            raise NetworkXError("beta dictionary must have a value for every node") from e
        b = G.dict_to_vector(beta, dtype=float, name="beta")
    result = algorithms.katz_centrality(
        G,
        alpha=alpha,
        beta=b,
        weighted=True,
        max_iter=max_iter,
        tol=TotalChange(len(G) * tol),  # NetworkX's `tol` is per node
        nstart=x,
        normalized=normalized,
    )
    return G.vector_to_dict(result)


@networkx_errors()
def katz_centrality_numpy(G, alpha=0.1, beta=1.0, normalized=True, weight=None):
    G = to_graph(G, weight=weight, dtype=float)
    n = len(G)
    if n == 0:
        return {}
    if hasattr(beta, "keys"):
        if set(beta) != G._key_to_id.keys():
            raise NetworkXError("beta dictionary must have a value for every node")
        b = G.dict_to_vector(beta, dtype=float, name="beta").to_dense()
    else:
        try:
            b = np.full(n, float(beta))
        except (TypeError, ValueError) as e:
            raise NetworkXError("beta must be a number") from e
    x = solve(binary.times(float(alpha), G.get_property("AT")).new(), b)
    if x is None:
        raise NetworkXError(
            "No answer was found. alpha may be too close to 1 over an eigenvalue of the graph's "
            "matrix, or too large for so many nodes: with less than 0.9 over the greatest "
            "eigenvalue, graphs of any size have an answer"
        )
    if normalized:
        x = x / (np.copysign(np.linalg.norm(x), x.sum()) or 1)
    return G.vector_to_dict(Vector.from_dense(x))
