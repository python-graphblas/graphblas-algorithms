from itertools import chain

import numpy as np
from graphblas import Matrix, binary

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

__all__ = ["is_cover", "is_partition"]


def _memberships(G, communities):
    """The node-by-community matrix of `communities`: how many times each one names a node.

    A member `G` does not have is left out.
    """
    return _read_memberships(G, communities)[0]


def _read_memberships(G, communities):
    """`_memberships`, and whether every block has a length and names only nodes of `G`."""
    key_to_id = G._key_to_id
    try:
        # an iterator has no length; the second pass below is the one that reads it
        sizes = [len(c) for c in communities]
        members = map(key_to_id.__getitem__, chain.from_iterable(communities))
        rows = np.fromiter(members, np.int64, sum(sizes))
        plain = True
    except (KeyError, TypeError):  # a member G does not have, an unhashable one, or no length
        ids = [[key_to_id[node] for node in c if node in G] for c in communities]
        sizes = [len(c) for c in ids]
        rows = np.fromiter(chain.from_iterable(ids), np.int64, sum(sizes))
        plain = False
    S = Matrix.from_coo(
        rows,
        np.repeat(np.arange(len(communities)), sizes),
        np.ones(len(rows), np.int64),
        nrows=len(G),
        ncols=len(communities),
        dup_op=binary.plus,
    )
    return S, plain


def _is_partition(G, communities, S):
    # `S` leaves out the members that are not nodes, which the sizes still count
    return algorithms.is_partition(G, S) and sum(len(c) for c in communities) == len(G)


def is_cover(G, communities):
    G = to_graph(G)
    if not isinstance(communities, list):
        communities = list(communities)
    return algorithms.is_cover(G, _memberships(G, communities))


def is_partition(G, communities):
    G = to_graph(G)
    if not isinstance(communities, list):
        communities = list(communities)
    return _is_partition(G, communities, _memberships(G, communities))
