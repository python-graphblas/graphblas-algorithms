import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes._node_attributes import MISSING
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run, reads_node_attribute
from .mixing import (
    carrying,
    check_rule,
    degree_arrays,
    node_attribute,
    node_attribute_rule,
    pair_ids,
    weighted,
    xy_rule,
)

__all__ = ["node_attribute_xy", "node_degree_xy"]

_node_attribute_xy_rule = node_attribute_rule("node_attribute_xy")


@can_run(_node_attribute_xy_rule)
@reads_node_attribute
def node_attribute_xy(G, attribute, nodes=None):
    """The value pairs along each edge from `nodes`, edge by edge as the matrix stores them.

    NetworkX yields them along `G.adjacency()`; the pairs are the same, in another order. An
    undirected edge gives a pair each way, and a self-loop one.
    """
    name = "node_attribute_xy"
    check_rule(_node_attribute_xy_rule, G=G, attribute=attribute, nodes=nodes)
    G = to_graph(carrying(G, attribute, name))
    record = node_attribute(G, attribute, name)
    ids = pair_ids(G, nodes)
    rows, cols, _ = G._A.to_coo(values=False)
    if ids is not None:
        keep = np.zeros(len(G), bool)
        keep[ids] = True
        keep = keep[rows]
        rows, cols = rows[keep], cols[keep]
    held = [None if value is MISSING else value for value in record.objects]
    return ((held[u], held[v]) for u, v in zip(rows.tolist(), cols.tolist(), strict=True))


_pairs_rule = xy_rule("node_degree_xy")


@can_run(_pairs_rule)
def node_degree_xy(G, x="out", y="in", weight=None, nodes=None):
    """One `(x-degree of u, y-degree of v)` per edge `(u, v)` with both ends in `nodes`.

    By `u`, then `v`, in node order, where NetworkX walks each node's adjacency; as there, the
    pairs are made, and `nodes` read, when the first is asked for. NetworkX's `mixing_dict`
    takes these degrees as keys, and its `degree_mixing_dict` and `degree_mixing_matrix` call
    this name; so float weights must add as NetworkX adds them, or be left to it, as there.
    The degrees are added at the call, so that one that could reach 2**63 raises
    IntegerOverflowError while NetworkX's dispatcher can still answer instead.
    """
    check_rule(_pairs_rule, G=G, x=x, y=y)
    G = to_graph(G, weight=weight)
    is_weighted = weighted(G, weight, "node_degree_xy", exact=True)
    xdeg, ydeg = degree_arrays(G, x, y, is_weighted)
    return _pairs(G, xdeg, ydeg, nodes)


def _pairs(G, xdeg, ydeg, nodes):
    ids = pair_ids(G, nodes)
    xs, ys = algorithms.degree_pairs(G, xdeg, ydeg, ids)
    yield from zip(xs.tolist(), ys.tolist(), strict=True)
