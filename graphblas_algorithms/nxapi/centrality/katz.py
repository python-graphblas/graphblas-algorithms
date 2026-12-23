from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms._iteration import TotalChange
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import not_implemented_for
from ..exception import NetworkXError, PowerIterationFailedConvergence

__all__ = ["katz_centrality"]


@not_implemented_for("multigraph")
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
    try:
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
    except algorithms.exceptions.ConvergenceFailure as e:
        raise PowerIterationFailedConvergence(e.iterations) from e
    except algorithms.exceptions.GraphBlasAlgorithmException as e:
        raise NetworkXError(*e.args) from e
    return G.vector_to_dict(result)
