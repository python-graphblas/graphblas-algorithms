from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run
from ..exception import NetworkXError, PowerIterationFailedConvergence

__all__ = ["hits"]


def _power_iteration_only(bound):
    # "svd" is another computation, not another order: with normalized=False it scales the
    # vectors to unit length (a difference of 0.37 on NetworkX's own test graph), it reads
    # `nstart` by position and refuses a partial one, `max_iter` counts ARPACK's steps, and
    # ARPACK can converge where the power iteration raises. This backend computes the power
    # iteration.
    if (method := bound.get("method", "power_iteration")) != "power_iteration":
        return f"hits method {method!r} is not implemented here; networkx serves it"
    return None


@can_run(_power_iteration_only)
def hits(G, max_iter=100, tol=1.0e-8, nstart=None, normalized=True, *, method="power_iteration"):
    if (reason := _power_iteration_only({"method": method})) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G, weight="weight", dtype=float)
    if len(G) == 0:
        return {}, {}
    x = None
    if nstart is not None:
        if missing := G._key_to_id.keys() - nstart.keys():
            raise NetworkXError(f"nstart must have a value for every node; missing: {missing}")
        x = G.dict_to_vector(nstart, dtype=float, name="nstart")
        if x.reduce().get(0) == 0:
            raise NetworkXError("nstart values must not sum to zero")
    try:
        h, a = algorithms.hits(G, max_iter=max_iter, tol=tol, nstart=x, normalized=normalized)
    except algorithms.exceptions.ConvergenceFailure as e:
        raise PowerIterationFailedConvergence(*e.args) from e
    return G.vector_to_nodemap(h, fill_value=0.0), G.vector_to_nodemap(a, fill_value=0.0)
