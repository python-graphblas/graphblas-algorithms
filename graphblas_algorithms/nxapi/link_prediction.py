from itertools import islice, repeat
from math import log

import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import can_run
from .exception import NetworkXAlgorithmError, NodeNotFound

__all__ = [
    "adamic_adar_index",
    "common_neighbor_centrality",
    "jaccard_coefficient",
    "preferential_attachment",
    "resource_allocation_index",
]

# Each function returns a generator of `(u, v, score)`, as NetworkX's do: `ebunch` is checked
# when the function is called and scored when the generator is first read, and a pair that
# cannot be scored raises when the generator reaches it. The pairs of a list `ebunch`, and the
# graph, are taken when the function is called, where NetworkX reads them again as its
# generator is read.


def _check(G, ebunch):
    """NetworkX's check of `ebunch`, in its order: each pair's u, then its v."""
    for u, v in ebunch:
        if u not in G:
            raise NodeNotFound(f"Node {u} not in G.")
        if v not in G:
            raise NodeNotFound(f"Node {v} not in G.")


def _nothing():
    yield from ()


def _predict(G, ebunch, score, triples):
    """The triples for the pairs of `ebunch`, or of every non-edge when it is None.

    `score` is the kernel, over node ids; `triples` turns its scores into what NetworkX yields.
    """
    if ebunch is None:
        return _non_edges(G, score, triples)
    if iter(ebunch) is ebunch:
        # NetworkX reads `ebunch` twice, to check it and then to score it, so an iterator that
        # can be read once is used up by the check and nothing is scored.
        _check(G, ebunch)
        return _nothing()
    key_to_id = G._key_to_id
    try:
        us = [u for u, _ in ebunch]
        vs = [v for _, v in ebunch]
        uids = np.fromiter(map(key_to_id.__getitem__, us), np.int64, len(us))
        vids = np.fromiter(map(key_to_id.__getitem__, vs), np.int64, len(vs))
    except Exception as exc:
        error = exc
    else:
        return _pairs(G, us, vs, uids, vids, score, triples)
    _check(G, ebunch)  # raises what NetworkX raises first
    raise error


def _pairs(G, us, vs, uids, vids, score, triples):
    yield from triples(us, vs, score(G, uids, vids), uids, vids)


def _non_edges(G, score, triples):
    """Every pair of nodes without an edge, in the order of NetworkX's `non_edges`.

    Its set operations are repeated over the same keys, built in the same order, so the sets
    hand out the nodes in the same order. Each node's pairs are scored together.
    """
    key_to_id = G._key_to_id
    id_to_key = G.id_to_key
    keys = [id_to_key[i] for i in range(len(G))]
    indptr, cols, _ = G._A.to_csr()
    nodes = set(G)
    while nodes:
        u = nodes.pop()
        i = key_to_id[u]
        neighbors = set(map(keys.__getitem__, cols[indptr[i] : indptr[i + 1]].tolist()))
        others = nodes - neighbors
        if not others:
            continue
        vids = np.fromiter(map(key_to_id.__getitem__, others), np.int64, len(others))
        yield from triples(repeat(u, len(others)), others, score(G, i, vids), i, vids)


def _python(values, zero):
    """`values` as a list of Python numbers, with the int 0 where `zero` is True."""
    if not zero.any():
        return values.tolist()
    rv = np.zeros(len(values), object)  # int zeros
    keep = ~zero
    rv[keep] = values[keep]
    return rv.tolist()


def _until(us, vs, values, stop, error):
    """The triples before position `stop`, then `error` raised; all of them if `stop` is None."""
    if stop is None:
        yield from zip(us, vs, values, strict=True)
        return
    yield from islice(zip(us, vs, values, strict=True), stop)
    raise error


def _first(mask):
    return int(np.argmax(mask)) if mask.any() else None


def _sums(us, vs, values, uids, vids):
    # A sum over no common neighbors is NetworkX's `sum(())`, the int 0.
    return zip(us, vs, _python(values, values == 0), strict=True)


def _log_one_division():
    """The error of NetworkX's `1 / log(degree)` at degree 1, in this Python's words."""
    try:
        1 / log(1)
    except ZeroDivisionError as exc:
        return ZeroDivisionError(*exc.args)


def _adamic_adar_sums(us, vs, values, uids, vids):
    # inf marks a common neighbor of degree 1, where NetworkX divides by log(1).
    stop = _first(np.isinf(values))
    error = _log_one_division() if stop is not None else None
    return _until(us, vs, _python(values, values == 0), stop, error)


def _ratios(us, vs, values, uids, vids):
    # NaN marks two nodes without neighbors, which NetworkX scores as the int 0.
    return zip(us, vs, _python(values, np.isnan(values)), strict=True)


def _products(us, vs, values, uids, vids):
    return zip(us, vs, values.tolist(), strict=True)


def _centralities(us, vs, values, uids, vids):
    stop = _first(uids == vids)
    error = NetworkXAlgorithmError("Self loops are not supported")
    return _until(us, vs, values.tolist(), stop, error)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def resource_allocation_index(G, ebunch=None):
    G = to_undirected_graph(G)
    return _predict(G, ebunch, algorithms.resource_allocation_index, _sums)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def jaccard_coefficient(G, ebunch=None):
    G = to_undirected_graph(G)
    return _predict(G, ebunch, algorithms.jaccard_coefficient, _ratios)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def adamic_adar_index(G, ebunch=None):
    G = to_undirected_graph(G)
    return _predict(G, ebunch, algorithms.adamic_adar_index, _adamic_adar_sums)


def _plain_alpha(bound):
    """Why `alpha` is left to NetworkX, or None to serve it.

    NetworkX computes with `alpha` as given, in its own type. Served: an int, float or bool,
    and any `alpha` equal to 1, which counts common neighbors instead. Served as `float(alpha)`,
    with Python floats for NetworkX's numpy scores: a numpy float64, which NetworkX computes
    with as with a float, and a numpy float32 from 0 to 1, whose float32 sums of two
    nonnegative terms are within a relative 1e-6 of these. Left to NetworkX: other numpy
    numbers. A float32 outside [0, 1] subtracts, and its rounding can then swamp the score; a
    float16 holds about three digits; a small int type overflows; a long double is more
    precise than these.
    """
    alpha = bound["alpha"]
    if type(alpha) in {int, float, bool} or alpha == 1:
        return None
    if type(alpha) is np.float64 or (type(alpha) is np.float32 and 0 <= alpha <= 1):
        return None
    return (
        "common_neighbor_centrality computes with an int or float `alpha`, a numpy float64, or "
        "a numpy float32 from 0 to 1; networkx serves it"
    )


@can_run(_plain_alpha)
@not_implemented_for("directed")
@not_implemented_for("multigraph")
def common_neighbor_centrality(G, ebunch=None, alpha=0.8):
    # A direct call does not pass through `can_run`.
    if (reason := _plain_alpha({"alpha": alpha})) is not None:
        raise NotImplementedError(reason)
    if isinstance(alpha, np.floating):
        alpha = float(alpha)
    G = to_undirected_graph(G)

    def score(G, u, v):
        return algorithms.common_neighbor_centrality(G, u, v, alpha=alpha)

    return _predict(G, ebunch, score, _centralities)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def preferential_attachment(G, ebunch=None):
    G = to_undirected_graph(G)
    return _predict(G, ebunch, algorithms.preferential_attachment, _products)
