from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run
from .mixing import check_rule, degree_arrays, pair_ids, weighted, xy_rule

__all__ = ["node_degree_xy"]

_pairs_rule = xy_rule("node_degree_xy")


@can_run(_pairs_rule)
def node_degree_xy(G, x="out", y="in", weight=None, nodes=None):
    """One `(x-degree of u, y-degree of v)` per edge `(u, v)` with both ends in `nodes`.

    By `u`, then `v`, in node order, where NetworkX walks each node's adjacency; as there, the
    pairs are made, and `nodes` read, when the first is asked for. NetworkX's `mixing_dict`
    takes these degrees as keys, and its `degree_mixing_dict` and `degree_mixing_matrix` call
    this name; so float weights must add as NetworkX adds them, or be left to it, as there.
    """
    check_rule(_pairs_rule, G=G, x=x, y=y)
    G = to_graph(G, weight=weight)
    is_weighted = weighted(G, weight, "node_degree_xy", exact=True)
    return _pairs(G, x, y, is_weighted, nodes)


def _pairs(G, x, y, is_weighted, nodes):
    ids = pair_ids(G, nodes)
    xdeg, ydeg = degree_arrays(G, x, y, is_weighted)
    xs, ys = algorithms.degree_pairs(G, xdeg, ydeg, ids)
    yield from zip(xs.tolist(), ys.tolist(), strict=True)
