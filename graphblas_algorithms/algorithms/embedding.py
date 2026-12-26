from operator import index

import numpy as np
from graphblas import Matrix, Vector, binary, monoid, select, unary
from graphblas.semiring import (
    any_minus,
    any_rtruediv,
    any_second,
    any_times,
    plus_second,
    plus_times,
)

from ..classes import Graph
from ._chunks import check_dense
from ._helpers import as_graph, as_undirected_graph, check_not_negative, new_sparse
from ._spectral import in_parts, smallest, usable_weights
from .components import is_connected
from .exceptions import ConvergenceFailure
from .link_analysis._push import nonzero_out_weight_sums

__all__ = ["fast_random_projection", "spectral_embedding"]

# A sum of 32-bit floats that is this much smaller than its terms is what rounding left of 0.
_ROUNDING = 1e-5


def fast_random_projection(G, dim=128, step_weights=(1.0, 1.0, 1.0), *, weighted=True, seed=None):
    """A short vector for each node, such that nodes with similar surroundings get similar ones.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        The vector of a node is made from those of the nodes it points to, by the weights of its
        edges, which must be finite and not negative. Pass `G.reverse()`, or `A.T` for a Matrix,
        to go by the nodes that point to it. With edges from diseases to genes, `G` compares
        diseases by their genes, and `G.reverse()` compares genes by their diseases.
    dim : int
        The length of a vector. The noise in the similarity of two nodes is about `1 / sqrt(dim)`.
    step_weights : sequence of float
        How much the nodes 1, 2, 3 and more steps away count; as many steps are taken. More of
        them bring out larger groups of nodes, and each takes as long as the others.
    weighted : bool
        `weighted=False` leaves out the weights, so each edge counts as 1.
    seed : int, numpy.random.Generator or None

    Returns
    -------
    Matrix
        A row of `dim` numbers for each node, as 32-bit floats: they are features, whose noise is
        far larger than the rounding. Each row has length 1, so the product of two is the cosine of
        their angle: higher for more similar nodes, and near 0 or below it for unrelated ones. A
        row is all 0 if the node has no out-edges, or nothing that sets it apart from the average
        of the graph. About six matrices of this size are in use at once.

    Notes
    -----
    With `X = fast_random_projection(G).to_dense()`, the ten nodes most like the one in row `i`,
    itself included, are in rows `np.argsort(-(X @ X[i]))[:10]`. If row `i` is all 0, none is.

    Every node starts with random signs. In each step it takes the mean of its neighbors' vectors,
    and the mean over all edges is taken off, which is what every node would drift to. That also
    removes most of what popular nodes share, so to guess the next edge of a network, where
    popularity counts, combine this with the degrees. A step counts only for the nodes from which
    some walk is that long.

    In a graph of two kinds of nodes, such as users and movies, compare nodes of one kind. The
    vectors of a user and of a movie say little about whether the user likes the movie.

    A truncated SVD of the adjacency matrix with as many columns finds similar nodes somewhat
    better, and groups with many edges to the outside much better, but takes about ten times as
    long. More steps or a larger `dim` make up for some of that.

    The method is that of the paper below, with two differences. It takes the mean off, where the
    paper scales the start by a power of the degrees that has to be tuned. And it scales the
    vectors of each step to length 1 before it adds them up, as Neo4j does.

    References
    ----------
    H. Chen et al., "Fast and Accurate Network Embeddings via Very Sparse Random Projection",
    CIKM 2019.
    """
    G = as_graph(G, weighted=weighted)
    dim = index(dim)
    if dim < 1:
        raise ValueError(f"dim must be at least 1; got {dim}")
    step_weights = np.fromiter(step_weights, float)
    if not np.isfinite(step_weights).all():
        raise ValueError("step_weights must be finite")
    check_not_negative(G)
    n = len(G)
    check_dense(n, dim, 12)  # three of 4 bytes at a time
    result = Matrix("FP32", n, dim, name="fast_random_projection")
    result[:, :] = 0
    equal_weights = G.get_property("iso_value")
    if equal_weights:
        sums = G.get_property("row_degrees+").dup(float)
    else:
        sums = G._cacheit("out_weight_sums", nonzero_out_weight_sums, G._A)
    total = sums.reduce().get(0)
    if not np.isfinite(total) or equal_weights and not np.isfinite(equal_weights.value):
        raise ValueError("The weights and their sum must be finite")
    if total == 0 or not step_weights.any():
        return result
    step_weights /= np.abs(step_weights).max()

    if equal_weights:
        flow, semiring, share = G.get_property("A"), plus_second["FP32"], (1 / sums).new("FP32")
    else:
        # Divided in 64 bits: a weight may be too large or too small for 32, a share is not
        flow = new_sparse(any_rtruediv[float](sums.diag() @ G._A), "FP32", name="flow")
        semiring, share = plus_times["FP32"], unary.one(sums).new("FP32")
    part = (sums / total).new(float)

    signs = np.random.default_rng(seed).integers(0, 2, (n, dim), dtype=np.int8)
    X = Matrix.from_dense((2 * signs - 1).astype(np.float32))
    del signs
    lengths = Vector.from_scalar(dim**0.5, n, "FP32")
    Y = Matrix("FP32", n, dim)
    for weight in step_weights.tolist():
        # Adding into a full matrix is much faster than making a new one. If it was unsorted before,
        # SuiteSparse:GraphBLAS 10.5 can crash when it sorts the full one.
        Y.clear()
        Y[:, :] = 0
        Y(binary.plus) << semiring(flow @ X)
        X << any_times(share.diag() @ Y)
        # In 64 bits: over 100,000 nodes, a sum in 32 is off by more than `_ROUNDING`.
        mean = plus_times[float](part @ X).new("FP32")
        # Off the vectors that are carried on, too: the differences between nodes shrink with
        # each step, and would be lost in the rounding of what is common to all.
        Y << any_minus(X @ mean.diag())
        X, Y = Y, X
        # The mean of the lengths of what was added up, which is the most the length can be. It is
        # 0 for a node from which no walk is this long.
        most = binary.times(share & semiring(flow @ lengths)).new()
        most << select.valuegt(most, 0)
        lengths = _lengths(X, _ROUNDING * most)
        if lengths.nvals < sums.nvals:
            X << any_second(lengths.diag() @ X)
        if weight:
            result(binary.plus) << any_times((weight / lengths).new("FP32").diag() @ X)
    del Y
    # The steps can cancel each other as well
    least = Vector.from_scalar(_ROUNDING * np.abs(step_weights).sum(), n, "FP32")
    X << any_times((1 / _lengths(result, least)).new("FP32").diag() @ result)
    result[:, :] = 0
    result(binary.plus) << X
    return result


def _lengths(X, least):
    """The length of each row of `X`, with no entry for a row that is not longer than `least`."""
    lengths = unary.sqrt(binary.times(X & X).new().reduce_rowwise(monoid.plus).new()).new()
    return lengths.dup(mask=binary.gt(lengths & least).new().V)


def spectral_embedding(G, k, *, weighted=True, tol=1e-4, max_iter=10_000, seed=None):
    """The `k` ways to give each node a number that change least along the edges.

    With two of them as coordinates, a drawing of the graph has short edges. Where the first is
    below 0 and where it is above are two parts of the graph with few edges between them. To find
    `g` groups, give `g - 1` of them to a method such as k-means. If you do not know `g`, take more
    and look at `values`: after the first `g - 1` they jump.

    Parameters
    ----------
    G : Graph
        It must be connected.
    k : int
        At least 1, and less than the number of nodes. If it is more than a third of that number,
        all are computed from a dense matrix, which is for small graphs only.
    weighted : bool
        `weighted=False` leaves out the weights, so each edge counts as 1. A weight is a strength
        here, not a length: larger for a stronger connection. The weights must be finite and not
        negative. An edge of weight 0 counts as none. A self-loop counts in the degree of its node.
    tol : float
        How exact a vector must be: the error in its equation (see Notes), relative to its value.
        What rounding leaves is allowed: 1e-14, and more if a node has thousands of edges.
    max_iter : int
        The most products with the graph's matrix to take. It does not bound the time: one product
        may be by 128 vectors at once, and to solve equations instead takes up to 10,000 steps of
        its own. So a large and hard graph can take minutes before this raises. A larger `tol`
        often answers sooner.
    seed : int, numpy.random.Generator or None

    Returns
    -------
    values : Vector
        How much each vector changes along the edges, the least first. It is above 0, which would be
        not at all, and at most 2. If it is near 0, few edges join two parts of the graph.
    vectors : Matrix
        A row for each node and a column for each vector, as floats. With each node counted as often
        as its degree, the mean of a column is 0 and the mean of its squares is 1.

    Raises
    ------
    NoPath
        If the graph is not connected. Embed each part by itself.
    ValueError
        If the first value is so small that rounding hides it: below about 2e-13, or 1e-10 with
        30,000 edges at a node. With up to 2,000 nodes, it must be below 1e-18. Then some edges are
        so weak beside the others that parts of the graph are all but separate.
    ConvergenceFailure
        If no answer is known to be right after `max_iter` products, or more would not help, and the
        graph has more than 2,000 nodes. Up to there, a dense matrix does. Its `result` has the
        values and the vectors so far, which can be far off, and its `hint` says what to do.

    Notes
    -----
    A vector `y` solves `(D - A) @ y = value * D @ y`, where `D` has the degrees of the nodes on its
    diagonal. In other words, it is an eigenvector of the normalized Laplacian, each entry divided
    by the square root of the node's degree. The one with the value 0, which is the same number for
    all nodes, is left out.

    Solvers of such problems can miss a vector and not know it, above all one of two with the same
    value, as a square grid has. So the answer is checked: except with a probability of about 1e-9,
    there is no other vector whose value is below 0.9 times the last.

    The sign of a vector is arbitrary. If several have the same value, any mix of them is as good,
    and `seed` decides which are returned. If the values are only close, `tol` may leave some mix.

    The number of products grows as one over the square root of the values. It is some hundreds for
    most networks in which a few steps lead anywhere, 3,000 for a grid of 300 by 300 nodes and 9,000
    for one of 1,000 by 1,000. Small graphs, and long and thin ones, take few: if it is less work,
    equations are solved instead, with factors of the matrix.

    Examples
    --------
    Two groups of three friends, with one friendship between them. The rows of `vectors` are in the
    order of the nodes. Which side is below 0 is arbitrary, so compare with a node:

    >>> import graphblas_algorithms as ga
    >>> one = ["ann", "ann", "bob", "cat", "dan", "dan", "eve"]
    >>> other = ["bob", "cat", "cat", "dan", "eve", "fay", "fay"]
    >>> friends = ga.Graph.from_edges(one, other)
    >>> values, vectors = ga.spectral_embedding(friends, 2)
    >>> x, y = vectors.to_dense().T  # to draw the graph
    >>> where = dict(zip(friends, x.tolist()))
    >>> [name for name in friends if where[name] * where["ann"] > 0]
    ['ann', 'bob', 'cat']
    """
    G = as_undirected_graph(G, weighted=weighted)
    k = index(k)
    n = len(G)
    if not 1 <= k < n:
        raise ValueError(f"k must be at least 1 and less than the number of nodes, {n}; got {k}")
    check_not_negative(G)
    A, _ = usable_weights(G._A)
    if not is_connected(Graph(A)):
        raise in_parts(G)
    values, X, trouble = smallest(A, k, tol, max_iter, seed)
    degrees = A.reduce_rowwise(monoid.plus).new().to_dense()
    result = (
        Vector.from_dense(values, name="values"),
        Matrix.from_dense(X / np.sqrt(degrees / degrees.sum())[:, None], name="spectral_embedding"),
    )
    if trouble:
        raise ConvergenceFailure(max_iter, result=result, hint=trouble)
    return result
