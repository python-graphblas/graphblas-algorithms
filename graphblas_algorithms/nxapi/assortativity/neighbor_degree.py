import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run, nbunch_keys
from ..exception import NetworkXError
from .mixing import check_rule, weighted

__all__ = ["average_neighbor_degree"]

_KINDS = ("in", "out", "in+out")


def _one_node(bound):
    # NetworkX iterates `source_degree(nodes)`, which for one node is its degree, a number.
    nodes = bound["nodes"]
    if nodes is not None and nodes in bound["G"]:
        return "average_neighbor_degree with `nodes` one node raises in networkx"
    return None


def exact_quotients(numerators, denominators):
    """`numerators / denominators` as Python floats, 0.0 where the denominator is 0.

    Integers are divided as Python divides them, correctly rounded, which FP64 matches while
    both are below 2**53.
    """
    nonzero = denominators != 0
    rv = np.zeros(numerators.size)
    np.divide(numerators, denominators, out=rv, where=nonzero)
    if numerators.dtype.kind in "iu":
        big = nonzero & ((np.abs(numerators) >= 2**53) | (np.abs(denominators) >= 2**53))
        for i in np.flatnonzero(big).tolist():
            rv[i] = int(numerators[i]) / int(denominators[i])
    return rv.tolist()


@can_run(_one_node)
def average_neighbor_degree(G, source="out", target="out", nodes=None, weight=None):
    check_rule(_one_node, G=G, nodes=nodes)
    if G.is_directed():
        if source not in _KINDS:
            raise NetworkXError(f"source argument {source} must be 'in', 'out' or 'in+out'")
        if target not in _KINDS:
            raise NetworkXError(f"target argument {target} must be 'in', 'out' or 'in+out'")
        source_kind, target_kind = source, target
    elif source != "out" or target != "out":
        raise NetworkXError("source and target arguments are only supported for directed graphs")
    else:
        source_kind = target_kind = None
    G = to_graph(G, weight=weight)
    is_weighted = weighted(G, weight, "average_neighbor_degree", exact=False)
    sums, _ = algorithms.neighbor_degree_sums(G, source, target_kind, weighted=is_weighted)
    deg = algorithms.degrees(G, source_kind, weighted=is_weighted)
    if nodes is None:
        keys = list(G._key_to_id)
        ids = np.fromiter(G._key_to_id.values(), np.int64, len(keys))
    else:
        keys = nbunch_keys(G, nodes, unique=True)
        ids = np.array([G._key_to_id[key] for key in keys], np.int64)
    return dict(zip(keys, exact_quotients(sums[ids], deg[ids]), strict=True))
