from itertools import repeat

import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .exception import NetworkXAlgorithmError, NodeNotFound

__all__ = [
    "adamic_adar_index",
    "common_neighbor_centrality",
    "jaccard_coefficient",
    "preferential_attachment",
    "resource_allocation_index",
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
    keys = G.list_to_keys(range(n))
    indptr, cols, _ = G._A.to_csr()
    for i, key in enumerate(keys):
        others = np.ones(n, bool)
        others[: i + 1] = False
        others[cols[indptr[i] : indptr[i + 1]]] = False
        ids = np.flatnonzero(others)
        if len(ids):
            scores = score(G, i, ids).tolist()
            yield from zip(repeat(key), map(keys.__getitem__, ids.tolist()), scores, strict=False)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def resource_allocation_index(G, ebunch=None):
    G = to_undirected_graph(G)
    return _predict(G, ebunch, algorithms.resource_allocation_index)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def jaccard_coefficient(G, ebunch=None):
    G = to_undirected_graph(G)
    return _predict(G, ebunch, algorithms.jaccard_coefficient)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def adamic_adar_index(G, ebunch=None):
    G = to_undirected_graph(G)

    def score(G, u, v):
        scores = algorithms.adamic_adar_index(G, u, v)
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
        return algorithms.common_neighbor_centrality(G, u, v, alpha=alpha)

    return _predict(G, ebunch, score)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def preferential_attachment(G, ebunch=None):
    G = to_undirected_graph(G)
    return _predict(G, ebunch, algorithms.preferential_attachment)
