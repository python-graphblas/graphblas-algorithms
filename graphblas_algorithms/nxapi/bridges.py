import numpy as np
from graphblas import dtypes

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

__all__ = ["local_bridges"]


def _unserved_weights(G):
    """Why the spans over `G`'s weights are left to NetworkX, or None.

    NetworkX's Dijkstra raises or can stop early on a negative weight, and NaN compares false,
    so weights are served when at least 0 and finite. Integers are added in 64 bits here, so
    they are served while no length can reach 2**63. Other dtypes, such as NumPy's narrow
    floats or bools, are added in other types by NetworkX, and are left to it as well.
    """
    A = G._A
    if A.dtype not in {dtypes.INT64, dtypes.FP64}:
        return f"local_bridges spans over {A.dtype} weights are not implemented here"
    least, greatest = G.get_properties("min_element+ max_element+")
    if least.get(0) < 0:
        return "local_bridges spans over negative weights are not implemented here"
    if A.dtype == dtypes.FP64:
        if not np.isfinite(A.to_coo(rows=False, columns=False)[2]).all():
            return "local_bridges spans over NaN or infinite weights are not implemented here"
    elif A.nrows * greatest.get(0) >= 2**62:
        return "local_bridges spans over integer weights this large are not implemented here"
    return None


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def local_bridges(G, with_span=True, weight=None):
    # Not a generator function: a decline must come at the call, where NetworkX's dispatcher
    # can still hand the call to NetworkX. The returned generator reads spans as it goes.
    # NetworkX computes spans for `with_span is True` only, so not for 1 or `np.True_`.
    with_span = with_span is True
    if callable(weight):
        # The dispatcher declines a weight function for every name (`Dispatcher.can_run`);
        # this is for a direct call.
        raise NotImplementedError(
            "local_bridges with a weight function is not implemented here; networkx serves it"
        )
    weighted = with_span and weight is not None
    G = to_undirected_graph(G, weight=weight if weighted else None)
    if weighted and (reason := _unserved_weights(G)) is not None:
        raise NotImplementedError(f"{reason}; networkx serves it")
    return algorithms.local_bridges(G, with_span=with_span, weighted=weighted)
