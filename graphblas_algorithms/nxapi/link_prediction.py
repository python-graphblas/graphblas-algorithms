from functools import partial
from itertools import repeat

import numpy as np
from graphblas import Vector

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.link_prediction import _pair_sums
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import few_given, should_run
from .exception import NetworkXAlgorithmError, NodeNotFound

__all__ = [
    "adamic_adar_index",
    "cn_soundarajan_hopcroft",
    "common_neighbor_centrality",
    "jaccard_coefficient",
    "preferential_attachment",
    "ra_index_soundarajan_hopcroft",
    "resource_allocation_index",
    "within_inter_cluster",
]


def _predict(G, ebunch, score):
    """An iterator of `(u, v, score)` over the pairs of `ebunch`, or every non-edge if None.

    As in NetworkX, `ebunch` is checked now and scored when the iterator is first read. Unlike
    NetworkX, `ebunch` may itself be an iterator.
    """
    if ebunch is None:
        return _non_edges(G, score)
    pairs = list(ebunch)
    key_to_id = G._key_to_id
    try:
        us = [u for u, _ in pairs]
        vs = [v for _, v in pairs]
        uids = np.fromiter(map(key_to_id.__getitem__, us), np.int64, len(us))
        vids = np.fromiter(map(key_to_id.__getitem__, vs), np.int64, len(vs))
    except (KeyError, TypeError, ValueError):
        # Raise for the first bad pair, as NetworkX does.
        for u, v in pairs:
            for node in (u, v):
                if node not in G:
                    raise NodeNotFound(f"Node {node} not in G.") from None
        raise
    return _pairs(G, us, vs, uids, vids, score)


def _pairs(G, us, vs, uids, vids, score):
    yield from zip(us, vs, score(G, uids, vids).tolist(), strict=True)


def _non_edges(G, score):
    """Each pair of nodes without an edge once, scored a node at a time."""
    n = len(G)
    keys = list(G)
    indptr, cols, _ = G._A.to_csr()
    for i, key in enumerate(keys):
        others = np.ones(n, bool)
        others[: i + 1] = False
        others[cols[indptr[i] : indptr[i + 1]]] = False
        ids = np.flatnonzero(others)
        if len(ids):
            scores = score(G, i, ids).tolist()
            yield from zip(repeat(key), map(keys.__getitem__, ids.tolist()), scores, strict=False)


@should_run(few_given("ebunch", 10))
@not_implemented_for("directed")
@not_implemented_for("multigraph")
def resource_allocation_index(G, ebunch=None):
    G = to_undirected_graph(G)
    return _predict(G, ebunch, algorithms.resource_allocation_index.by_row)


@should_run(few_given("ebunch", 10))
@not_implemented_for("directed")
@not_implemented_for("multigraph")
def jaccard_coefficient(G, ebunch=None):
    G = to_undirected_graph(G)
    return _predict(G, ebunch, algorithms.jaccard_coefficient.by_row)


@should_run(few_given("ebunch", 10))
@not_implemented_for("directed")
@not_implemented_for("multigraph")
def adamic_adar_index(G, ebunch=None):
    G = to_undirected_graph(G)

    def score(G, u, v):
        scores = algorithms.adamic_adar_index.by_row(G, u, v)
        if np.isinf(scores).any():
            # Only a node paired with itself has a common neighbor of degree 1.
            raise ZeroDivisionError("division by zero")
        return scores

    return _predict(G, ebunch, score)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def common_neighbor_centrality(G, ebunch=None, alpha=0.8):
    G = to_undirected_graph(G)

    def score(G, u, v):
        if np.any(u == v):
            raise NetworkXAlgorithmError("Self loops are not supported")
        return algorithms.common_neighbor_centrality.by_row(G, u, v, alpha=alpha)

    return _predict(G, ebunch, score)


@should_run(few_given("ebunch", 10))
@not_implemented_for("directed")
@not_implemented_for("multigraph")
def preferential_attachment(G, ebunch=None):
    G = to_undirected_graph(G)
    return _predict(G, ebunch, algorithms.preferential_attachment.by_row)


def _predict_within(G, ebunch, community, score_within):
    """`_predict` with a score that is given the edges within the communities."""
    column = G._node_attrs.get(community, {})
    index = {}
    try:
        numbers = [index.setdefault(value, len(index)) for value in column.values()]
    except TypeError as exc:
        # Not later, when a score is read, so that NetworkX can still answer for its own graphs
        raise NotImplementedError("A community must be hashable") from exc
    codes = np.full(len(G), -1)
    codes[G.list_to_ids(list(column))] = numbers
    ids = np.flatnonzero(codes >= 0)
    within = algorithms.edges_within(G, Vector.from_coo(ids, codes[ids], size=len(G)))
    missing = Vector.from_coo(np.flatnonzero(codes < 0), 1.0, size=len(G))

    def score(G, u, v):
        if missing.nvals:
            # Two nodes in one community need to know it for their common neighbors too
            unknown = (codes[u] == codes[v]) & (_pair_sums(G, u, v, missing) > 0)
            if np.any(unknown | (codes[u] < 0) | (codes[v] < 0)):
                raise NetworkXAlgorithmError(
                    f"A node of a pair, or a common neighbor, has no {community!r} attribute"
                )
        return score_within(G, u, v, within)

    return _predict(G, ebunch, score)


@should_run(few_given("ebunch", 10))
@not_implemented_for("directed")
@not_implemented_for("multigraph")
def cn_soundarajan_hopcroft(G, ebunch=None, community="community"):
    G = to_undirected_graph(G, node_attrs=[community])
    return _predict_within(G, ebunch, community, algorithms.cn_soundarajan_hopcroft.by_row)


@should_run(few_given("ebunch", 10))
@not_implemented_for("directed")
@not_implemented_for("multigraph")
def ra_index_soundarajan_hopcroft(G, ebunch=None, community="community"):
    G = to_undirected_graph(G, node_attrs=[community])
    return _predict_within(G, ebunch, community, algorithms.ra_index_soundarajan_hopcroft.by_row)


@should_run(few_given("ebunch", 10))
@not_implemented_for("directed")
@not_implemented_for("multigraph")
def within_inter_cluster(G, ebunch=None, delta=0.001, community="community"):
    if delta <= 0:
        raise NetworkXAlgorithmError("Delta must be greater than zero")
    G = to_undirected_graph(G, node_attrs=[community])
    score = partial(algorithms.within_inter_cluster.by_row, delta=delta)
    return _predict_within(G, ebunch, community, score)
