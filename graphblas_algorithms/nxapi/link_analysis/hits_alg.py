from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import _read_apart, _signs, can_run
from ..exception import NetworkXError, PowerIterationFailedConvergence

__all__ = ["hits"]


def _power_iteration_only(bound):
    # NetworkX's two methods can return different vectors for one graph; this backend computes
    # the power iteration.
    if (method := bound.get("method", "power_iteration")) != "power_iteration":
        return f"hits method {method!r} is not implemented here; networkx serves it"
    return None


@can_run(_power_iteration_only)
def hits(G, max_iter=100, tol=1.0e-8, nstart=None, normalized=True, *, method="power_iteration"):
    if (reason := _power_iteration_only({"method": method})) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G, weight="weight", dtype=float)
    if any(_read_apart(G)):
        # NetworkX 3.6 computes hits with ARPACK, which raises its own error on these values;
        # later versions fail to converge, as the power iteration here does.
        raise NotImplementedError("hits with a NaN or infinite weight is left to networkx")
    if len(G) == 0:
        return {}, {}
    largest, negative = _signs(G)
    if negative or largest == 0:
        # Each step divides the hub values by their largest. NetworkX takes it over every node,
        # 0 for a node with no hub value, and this power iteration over the values it holds.
        # With every weight 0 the largest is 0: NetworkX does not converge (in 3.6 its ARPACK
        # raises), and here the division is skipped. With a negative weight, hub values can all
        # be below 0, so that NetworkX divides by 0 and this iteration does not. A graph with
        # no edges is answered here, as the backend's notes say.
        raise NotImplementedError(
            "hits with a negative weight, or with every weight 0, is left to networkx"
        )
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
