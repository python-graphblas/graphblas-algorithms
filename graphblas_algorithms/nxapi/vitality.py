import numpy as np
from graphblas import dtypes

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import can_run

__all__ = ["closeness_vitality"]


def _served(bound):
    """Why NetworkX is left the call before conversion, or None."""
    if len(bound["G"]) < 2:
        # NetworkX raises NetworkXPointlessConcept for the Wiener index of the graph left
        # without the one node, or answers `{}` for the null graph with a `wiener_index`.
        return "closeness_vitality on fewer than two nodes is left to networkx"
    if (node := bound["node"]) is not None:
        try:
            hash(node)
        except TypeError:
            return "closeness_vitality of an unhashable `node` raises TypeError in networkx"
    return None


def _unserved_weights(G):
    """Why the lengths over `G`'s weights are left to NetworkX, or None.

    NetworkX's Dijkstra raises or can stop early on a negative weight, a self-loop's too, and
    NaN compares false, so weights are served when at least 0 and not NaN; `inf` is added as
    NetworkX adds it. A self-loop changes no length, and a NaN one is served: NetworkX's own
    conversion gives an undirected self-loop of `inf` that value. Other dtypes, such as NumPy's
    narrow floats or bools, are added in other types by NetworkX.
    """
    A = G._A
    if A.dtype not in {dtypes.INT64, dtypes.FP64}:
        return f"closeness_vitality over {A.dtype} weights is not implemented here"
    if (A.to_coo(rows=False, columns=False)[2] < 0).any():
        return "closeness_vitality over negative weights is not implemented here"
    offdiag = G.get_property("offdiag")
    if A.dtype == dtypes.FP64 and np.isnan(offdiag.to_coo(rows=False, columns=False)[2]).any():
        return "closeness_vitality over NaN weights is not implemented here"
    return None


@can_run(_served)
def closeness_vitality(G, node=None, weight=None, wiener_index=None):
    # Again here: a direct call does not pass through `can_run`.
    if (reason := _served({"G": G, "node": node})) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G, weight=weight)
    if weight is not None and (reason := _unserved_weights(G)) is not None:
        raise NotImplementedError(f"{reason}; networkx serves it")
    return algorithms.closeness_vitality(G, node=node, wiener_index=wiener_index)
