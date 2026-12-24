from math import exp, inf, log

import numpy as np
from graphblas import Matrix, Vector, monoid, unary
from scipy.linalg import eigvalsh

from .._chunks import check_dense
from .._helpers import as_undirected_graph
from ..communicability_alg import (
    LARGEST,
    add_product,
    diagonal_of_exponential,
    edges_as_ones,
    exponential,
    longest_walk,
)
from ..components._labels import component_numbers, weak_labels

__all__ = ["communicability_betweenness_centrality", "estrada_index", "subgraph_centrality"]


def subgraph_centrality(G, *, normalized=False):
    """How many walks lead from each node back to it, where one of `k` edges counts `1 / k!`.

    A node in many small and dense subgraphs, such as triangles, has a high value. It is a float
    Vector with a value for every node, 1.0 for one without edges: the walk of no edges counts too.

    With `normalized`, the values are divided by `exp(x)`, where `x` is the greatest eigenvalue of
    the graph's matrix. They are then at most 1, and fit in a float where they otherwise raise
    OverflowError, as nodes have some 700 neighbors or more.

    This is for small graphs, as it takes as much memory as `communicability`, whose diagonal it is.
    Edge values are not used.
    """
    G = as_undirected_graph(G)
    greatest = 0
    if normalized and len(G) > 0:
        check_dense(len(G), len(G))
        greatest = eigvalsh(unary.one[float](G._A).new().to_dense(0.0))[-1]
    return Vector.from_dense(diagonal_of_exponential(G, minus=greatest), name="subgraph_centrality")


def estrada_index(G):
    """The sum of the `subgraph_centrality` of all nodes, for small graphs.

    It is one number for how much a graph is folded or knit together: of graphs with as many nodes
    and edges, those with more triangles and hubs have more. It is a float, and inf if it is too
    large for one, as in a complete graph of 711 nodes. The memory is that of `communicability`.
    """
    try:
        return float(subgraph_centrality(G).reduce(monoid.plus).get(0))
    except OverflowError:
        return inf


def communicability_betweenness_centrality(G):
    """The share of the walks between two others that pass through each node, for small graphs.

    A walk of `k` edges counts `1 / k!`. This is the mean over all pairs of others, so from 0 to 1,
    in a float Vector with a value for every node. A pair that no walk joins counts 0. Unlike
    `betweenness_centrality`, it counts all walks, and not only the shortest paths.

    It takes some 50 bytes for each pair of nodes, so 10,000 nodes need 5 GB, and a dense graph of
    2,000 takes minutes. Edge values are not used. OverflowError is raised as in `communicability`.
    ValueError is raised if a float cannot hold what the walks between some nodes count beside those
    between others. It takes nodes some 160 edges apart, or fewer in a graph that also has nodes
    with hundreds of neighbors.
    """
    G = as_undirected_graph(G)
    n = len(G)
    check_dense(n, n, 52)  # as measured
    X = exponential(G)
    component, _ = component_numbers(weak_labels(G))
    others = np.bincount(component)[component] - 1
    is_joined = X > 0
    least, most = log(X.min(initial=inf, where=is_joined)), log(X.max(initial=1))
    # Nothing below is more than `n**2 * most**2 / least`, and no share needs less than `1 / most`.
    # Times `scale`, the first fits in a float. So should the second.
    log_scale = min(LARGEST - 2 * log(n or 1) - 2 * most + least, 0)
    if np.count_nonzero(is_joined) < (others + 1).sum() or log_scale - most < -LARGEST:
        raise ValueError(
            "What the walks between two nodes count differs by more than a float can hold. There "
            "are nodes some 160 edges apart, or fewer while others have hundreds of neighbors"
        )
    scale = exp(log_scale)
    W = np.divide(scale, X, out=X, where=is_joined)
    np.fill_diagonal(W, 0)
    A, greatest = edges_as_ones(G)
    longest = longest_walk(greatest, -least)
    # Column `r` of `First[j]` has the walks of `j` edges that end at the node `r` and were not
    # there before: `A` for one edge, and `First[j + 1] = A @ First[j]` without the diagonal. All
    # walks from `p` to `q` through `r` begin with one of these. Divided by all walks from `p` to
    # `q`, which are `scale / W[p, q]`, and with `/` for `1 / k!`, their sum for `r` is that of
    #     First[j] * (W @ (I / j! + A / (j + 1)! + A @ A / (j + 2)! + ...))
    # over `j` and `p`. Both factors are sums that begin with the longest walks, from which
    # each step goes to those that are shorter by one edge. No number is ever taken away.
    Rest, Through = W.copy(), W.copy()
    for j in range(longest, 1, -1):
        Rest /= j
        Rest = add_product(W, Rest, A)
        np.fill_diagonal(Through, 0)
        Through /= j
        Through = add_product(Rest, A, Through)
    np.fill_diagonal(Through, 0)
    shares = Matrix.from_dense(Through).dup(mask=G._A.S).reduce_columnwise(monoid.plus)
    shares = shares.new().to_dense(0.0)
    # Walks that end at the node were counted, with a share of 1 for each other node
    shares = np.maximum(shares / scale - others, 0)
    return Vector.from_dense(
        shares / max((n - 1) * (n - 2), 1), name="communicability_betweenness_centrality"
    )
