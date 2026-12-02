import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run, iterators_read_before_sums, nbunch_keys
from ..exception import NetworkXError
from .mixing import weighted

__all__ = ["average_degree_connectivity"]

_KINDS = ("in", "out", "in+out")


def _source_ids(G, nodes):
    """The source nodes' ids in NetworkX's order, a node named twice in `nodes` twice."""
    if nodes is None:
        return np.fromiter(G._key_to_id.values(), np.int64, len(G))
    if nodes in G:
        return np.array([G._key_to_id[nodes]], np.int64)
    return np.array([G._key_to_id[key] for key in nbunch_keys(G, nodes)], np.int64)


def _group_sums(values, groups, size):
    """`values` added up by group, exactly for integers.

    Integers are added in int64 where no sum can reach 2**63, and as Python integers, which
    NetworkX adds, where one could: a node named many times in `nodes` adds its sum as often.
    """
    if (
        values.dtype.kind in "iu"
        and values.size
        and int(np.abs(values).max()) * values.size >= 2**63
    ):
        values = values.astype(object)
    rv = np.zeros(size, values.dtype)
    if values.dtype == object:
        rv[:] = 0  # Python integers
    np.add.at(rv, groups, values)
    return rv


@can_run(iterators_read_before_sums("average_degree_connectivity", "nodes"))
def average_degree_connectivity(G, source="in+out", target="in+out", nodes=None, weight=None):
    if G.is_directed():
        if source not in _KINDS:
            raise NetworkXError('source must be one of "in", "out", or "in+out"')
        if target not in _KINDS:
            raise NetworkXError('target must be one of "in", "out", or "in+out"')
        source_kind, target_kind = source, target
        # NetworkX walks `G.neighbors` for "in+out", which on a directed graph is successors.
        neighbors = "in" if source == "in" else "out"
    elif source != "in+out" or target != "in+out":
        raise NetworkXError("source and target arguments are only supported for directed graphs")
    else:
        source_kind = target_kind = None
        neighbors = "out"
    G = to_graph(G, weight=weight)
    is_weighted = weighted(G, weight, "average_degree_connectivity", exact=False)
    ids = _source_ids(G, nodes)
    k = algorithms.degrees(G, source_kind)[ids]
    sums, has_neighbor = algorithms.neighbor_degree_sums(
        G, neighbors, target_kind, weighted=is_weighted
    )
    norms = algorithms.degrees(G, source_kind, weighted=True)[ids] if is_weighted else k
    # The degrees in the order NetworkX first meets them.
    distinct, first, groups = np.unique(k, return_index=True, return_inverse=True)
    dsum = _group_sums(sums[ids], groups, distinct.size).tolist()
    dnorm = _group_sums(norms, groups, distinct.size).tolist()
    any_neighbor = _group_sums(has_neighbor[ids].astype(np.int64), groups, distinct.size)
    rv = {}
    for g in np.argsort(first, kind="stable").tolist():
        if dnorm[g] != 0:
            rv[int(distinct[g])] = dsum[g] / dnorm[g]
        elif any_neighbor[g] or not is_weighted:
            rv[int(distinct[g])] = dsum[g]
        else:
            # Every sum was over no neighbors, which Python starts and leaves at the integer 0.
            rv[int(distinct[g])] = 0
    return rv
