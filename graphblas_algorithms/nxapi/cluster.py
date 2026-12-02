from graphblas import Vector, monoid

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.classes.nodemap import VectorMap
from graphblas_algorithms.utils import not_implemented_for

from ._utils import _read_apart, _signs, can_run, nbunch_keys, normalize_chunksize, partition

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
    G = to_undirected_graph(G, dtype=bool)
    if nodes in G:
        return algorithms.single_triangle(G, nodes)
    keys = nbunch_keys(G, nodes)
    if len(G) == 0:
        return {}
    mask = G.list_to_mask(keys)
    result = algorithms.triangles(G, mask=mask)
    return G.vector_to_nodemap(result, mask=mask, fill_value=0)


def transitivity(G):
    G = to_graph(G, dtype=bool)  # directed or undirected
    if len(G) == 0:
        return 0
    if G.is_directed():
        func = algorithms.transitivity_directed
    else:
        func = algorithms.transitivity
    return G._cacheit("transitivity", func, G)


def _check_weights(G, weight, name):
    """Raise NotImplementedError for a NaN weight, or a largest weight of 0.

    NetworkX scales the weights by `max(d.get(weight, 1) for u, v, d in G.edges(data=True))`.
    Python's `max` keeps a NaN it starts with and passes over a NaN met later, so a NaN on the
    first edge makes every scaled weight NaN, and one elsewhere only its own triangles. A
    matrix keeps no edge order. An infinite weight gives the same maximum in any order.

    A largest weight of 0 (every weight 0 or less) makes NetworkX divide by zero: it raises
    ZeroDivisionError for Python numbers and gives NaN or infinities for NumPy ones, and only
    at the nodes it reaches. A largest weight below 0 scales every weight to a positive one,
    as here.
    """
    if weight is None:
        return
    if _read_apart(G)[0]:
        raise NotImplementedError(f"{name} with a NaN weight is left to networkx")
    if _signs(G)[0] == 0:
        raise NotImplementedError(f"{name} with a largest weight of 0 is left to networkx")


def clustering(G, nodes=None, weight=None):
    G = to_graph(G, weight=weight)  # to directed or undirected
    _check_weights(G, weight, "clustering")  # before `nodes`, which may be read only once
    weighted = weight is not None
    if nodes in G:
        if G.is_directed():
            return algorithms.single_clustering_directed(G, nodes, weighted=weighted)
        return algorithms.single_clustering(G, nodes, weighted=weighted)
    keys = nbunch_keys(G, nodes)
    if len(G) == 0:
        return {}
    mask = G.list_to_mask(keys)
    if G.is_directed():
        result = algorithms.clustering_directed(G, weighted=weighted, mask=mask)
    else:
        result = algorithms.clustering(G, weighted=weighted, mask=mask)
    return G.vector_to_nodemap(result, mask=mask, fill_value=0.0)


def average_clustering(G, nodes=None, weight=None, count_zeros=True):
    G = to_graph(G, weight=weight)  # to directed or undirected
    _check_weights(G, weight, "average_clustering")
    keys = nbunch_keys(G, nodes)
    if len(G) == 0:
        raise ZeroDivisionError("division by zero")
    weighted = weight is not None
    mask = G.list_to_mask(keys)
    if G.is_directed():
        func = algorithms.average_clustering_directed
    else:
        func = algorithms.average_clustering
    if mask is None:
        return G._cacheit(
            f"average_clustering(weight={weight!r}, count_zeros={count_zeros})",
            func,
            G,
            weighted=weighted,
            count_zeros=count_zeros,
        )
    return func(G, weighted=weighted, count_zeros=count_zeros, mask=mask)


# TODO: should this move into algorithms?
def _square_clustering_split(G, node_ids=None, *, chunksize):
    if node_ids is None:
        node_ids, _ = G._A.reduce_rowwise(monoid.any).to_coo(values=False)
    result = Vector(float, len(G), name="square_clustering")
    for chunk_ids in partition(chunksize, node_ids):
        result << monoid.any(result | algorithms.square_clustering(G, chunk_ids))
    return result


def _undirected_only(bound):
    # The kernel reads the undirected `degrees-` property; NetworkX answers a directed graph.
    if bound["G"].is_directed():
        return "square_clustering is undirected-only here; networkx serves directed graphs"
    return None


@can_run(_undirected_only)
def square_clustering(G, nodes=None, *, chunksize="256 MiB"):
    # `chunksize` is used to split the computation into chunks.
    # square_clustering computes `A @ A`, which can get very large, even dense.
    # The default `chunksize` is to choose the number so that `Asubset @ A`
    # will be about 256 MB if dense.
    G = to_undirected_graph(G)
    if nodes in G:
        return algorithms.single_square_clustering(G, G._key_to_id[nodes])
    keys = nbunch_keys(G, nodes, unique=True)  # no chunk computes a repeat
    if len(G) == 0:
        return {}

    chunksize = normalize_chunksize(chunksize, len(G) * G._A.dtype.np_type.itemsize, len(G))

    if nodes is None:
        # Should we use this one for subsets of nodes as well?
        if chunksize is None:
            result = algorithms.square_clustering(G)
        else:
            result = _square_clustering_split(G, chunksize=chunksize)
        return G.vector_to_nodemap(result, fill_value=0)
    ids = G.list_to_ids(keys)
    if chunksize is None:
        result = algorithms.square_clustering(G, ids)
    else:
        result = _square_clustering_split(G, ids, chunksize=chunksize)
    # The kernel has no entry for a node without squares; NetworkX answers 0 for it.
    requested = Vector.from_coo(ids, True, size=len(G), name="requested")
    return G.vector_to_nodemap(result, mask=requested.S, fill_value=0)


@not_implemented_for("directed")
def generalized_degree(G, nodes=None):
    G = to_undirected_graph(G)
    if nodes in G:
        return VectorMap(algorithms.single_generalized_degree(G, nodes))  # keyed by count, not node
    keys = nbunch_keys(G, nodes)
    if len(G) == 0:
        return {}
    result = algorithms.generalized_degree(G, mask=G.list_to_mask(keys))
    rows = G.matrix_to_vectornodemap(result)
    # A node with no neighbours has no row in `rows`; NetworkX gives it an empty count.
    empty = Vector(result.dtype, size=result.ncols, name="empty")
    keys = G if keys is None else keys
    return {key: rows[key] if key in rows else VectorMap(empty.dup()) for key in keys}
