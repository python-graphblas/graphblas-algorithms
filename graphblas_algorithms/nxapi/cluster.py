from collections import Counter

import numpy as np
from graphblas import Vector, monoid
from graphblas.semiring import plus_second

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.cluster import square_clustering_of
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.classes.nodemap import NodeNodeMap
from graphblas_algorithms.utils import normalize_chunksize, not_implemented_for

from ._utils import nbunch_keys

__all__ = [
    "average_clustering",
    "clustering",
    "generalized_degree",
    "square_clustering",
    "transitivity",
    "triangles",
]


@not_implemented_for("directed")
def triangles(G, nodes=None):
    G = to_undirected_graph(G)
    if nodes in G:
        return algorithms.single_triangle(G, nodes, weighted=False)
    keys = nbunch_keys(G, nodes)
    if len(G) == 0:
        return {}
    mask = G.list_to_mask(keys)
    result = algorithms.triangles(G, weighted=False, mask=mask)
    return G.vector_to_nodemap(result, mask=mask, fill_value=0)


def transitivity(G):
    G = to_graph(G)  # directed or undirected
    if len(G) == 0:
        return 0
    return G._cacheit("transitivity", algorithms.transitivity, G)


def clustering(G, nodes=None, weight=None):
    G = to_graph(G, weight=weight)  # to directed or undirected
    weighted = weight is not None
    if nodes in G:
        return algorithms.single_clustering(G, nodes, weighted=weighted)
    keys = nbunch_keys(G, nodes)
    if len(G) == 0:
        return {}
    mask = G.list_to_mask(keys)
    result = algorithms.clustering(G, weighted=weighted, mask=mask)
    return G.vector_to_nodemap(result, mask=mask, fill_value=0.0)


def average_clustering(G, nodes=None, weight=None, count_zeros=True):
    G = to_graph(G, weight=weight)  # to directed or undirected
    keys = nbunch_keys(G, nodes)
    if len(G) == 0:
        raise ZeroDivisionError("division by zero")
    weighted = weight is not None
    mask = G.list_to_mask(keys)
    if mask is None:
        return G._cacheit(
            f"average_clustering(weight={weight!r}, count_zeros={count_zeros})",
            algorithms.average_clustering,
            G,
            weighted=weighted,
            count_zeros=count_zeros,
        )
    return algorithms.average_clustering(G, weighted=weighted, count_zeros=count_zeros, mask=mask)


def _square_clustering_split(G, ids, *, chunksize):
    # Rows of `A @ A.T` differ widely in size, so a chunk takes as many as may hold what
    # `chunksize` dense rows do. A row has at most one entry per edge into each neighbor.
    A, degrees = G.get_properties("offdiag column_degrees-")
    row_sizes = np.minimum(plus_second(A @ degrees).new().to_dense(0), len(G))
    rows = np.arange(len(G)) if ids is None else ids
    chunk = np.cumsum(row_sizes[rows]) // (chunksize * len(G))
    if not chunk.any():
        return square_clustering_of(G, ids)
    result = Vector(float, len(G), name="square_clustering")
    for chunk_ids in np.split(rows, np.flatnonzero(np.diff(chunk)) + 1):
        result << monoid.any(result | square_clustering_of(G, chunk_ids))
    return result


def square_clustering(G, nodes=None, *, chunksize="256 MiB"):
    # The kernel computes `A @ A`, which can be nearly dense, so it is split into chunks of rows
    # that stay near `chunksize`.
    G = to_graph(G)
    if nodes in G:
        return algorithms.single_square_clustering(G, nodes)
    keys = nbunch_keys(G, nodes, unique=True)  # no chunk computes a repeat
    if len(G) == 0:
        return {}

    # An entry of `A @ A` takes 12 bytes, and the kernel makes a second matrix like it. It was
    # measured at 24 bytes or more, whatever the type of the edges.
    chunksize = normalize_chunksize(chunksize, len(G) * 32, len(G))
    ids = G.list_to_ids(keys)
    if chunksize is None:
        result = square_clustering_of(G, ids)
    else:
        result = _square_clustering_split(G, ids, chunksize=chunksize)
    if keys is None:
        return G.vector_to_nodemap(result, fill_value=0)
    # The kernel has no entry for a node without squares; NetworkX answers 0 for it.
    requested = Vector.from_coo(ids, True, size=len(G), name="requested")
    return G.vector_to_nodemap(result, mask=requested.S, fill_value=0)


@not_implemented_for("directed")
def generalized_degree(G, nodes=None):
    G = to_undirected_graph(G)
    if nodes in G:
        counts, nodes_with = algorithms.single_generalized_degree(G, nodes).to_coo()
        return Counter(dict(zip(counts.tolist(), nodes_with.tolist(), strict=True)))
    keys = nbunch_keys(G, nodes)
    if len(G) == 0:
        return {}
    result = algorithms.generalized_degree(G, mask=G.list_to_mask(keys))
    id_to_key = G.id_to_key

    def counts():
        rv = {key: Counter() for key in (id_to_key if keys is None else keys)}
        columns = (array.tolist() for array in result.to_coo())
        for index, count, value in zip(*columns, strict=True):
            rv[id_to_key[index]][count] = value
        return rv

    return NodeNodeMap(result, counts)
