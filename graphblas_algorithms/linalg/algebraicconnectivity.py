from itertools import pairwise

import numpy as np
from graphblas import Vector, binary, select

from ..algorithms._helpers import as_graph, as_undirected_graph, check_not_negative
from ..algorithms._spectral import in_parts, smallest, usable_weights
from ..algorithms.components._labels import weak_component_labels
from ..algorithms.exceptions import ConvergenceFailure, PointlessConcept

__all__ = [
    "algebraic_connectivity",
    "fiedler_vector",
    "spectral_bisection",
    "spectral_ordering",
]


def algebraic_connectivity(
    G, *, weighted=True, normalized=False, tol=1e-4, max_iter=10_000, seed=None
):
    """How well connected a graph is: the second smallest eigenvalue of its Laplacian.

    A float: 0 if the graph is not connected, and near 0 if few edges hold two large parts together.
    `ga.laplacian_spectrum(G)` has all eigenvalues, from a dense matrix.
    The arguments and the exceptions are those of `fiedler_vector`, but for `NoPath`. The value is
    far more exact than the vector.
    """
    A, scale = _affinities(as_undirected_graph(G, weighted=weighted))
    if weak_component_labels(A).any():
        return 0.0
    value, _, trouble = _second(A, normalized, tol, max_iter, seed)
    if not normalized:
        value *= scale
    if trouble:
        raise ConvergenceFailure(max_iter, result=value, hint=trouble)
    return value


def fiedler_vector(G, *, weighted=True, normalized=False, tol=1e-4, max_iter=10_000, seed=None):
    """A number for each node that changes little along the edges, to cut or order a graph by.

    It is the eigenvector for the second smallest eigenvalue of the graph's Laplacian. For more
    than one vector, and to draw a graph, see `spectral_embedding`.

    Parameters
    ----------
    G : Graph
        It must be connected and have at least two nodes. Self-loops are ignored.
    weighted : bool
        Whether an edge counts as much as its weight, or 1. A weight is a strength here, not a
        length: larger for a stronger connection. The weights must be finite and not negative. An
        edge of weight 0 counts as none.
    normalized : bool
        Whether to take the normalized Laplacian. A cut by it has parts with about as many edges,
        and by the plain one with about as many nodes. The plain one can put a few nodes at the end
        of a long path against all others.
    tol : float
        How exact the vector must be, relative to the eigenvalue. The default is enough to cut or
        order a graph.
    max_iter : int
        The most products with the graph's matrix to take. It does not bound the time, as
        `spectral_embedding` says.
    seed : int, numpy.random.Generator or None

    Returns
    -------
    Vector
        Floats, whose squares add up to 1. The first is not above 0: the sign of the whole is
        arbitrary. Without `normalized` they add up to 0. If several vectors have the same
        eigenvalue, as for a square grid, it is any mix of them.

    Raises
    ------
    PointlessConcept
        If the graph has fewer than two nodes.
    NoPath
        If the graph is not connected.
    ValueError
        If the eigenvalue is so far below the degrees that rounding hides it: about 5e12 times, or
        1e10 times with 30,000 edges at a node. With up to 2,000 nodes, it is about 1e20 times,
        unless more than 50 eigenvalues are nearly as small. Then some edges are too weak beside
        the others.
    ConvergenceFailure
        If no answer is known to be right after `max_iter` products, or more would not help, and the
        graph has more than 2,000 nodes. Up to there, a dense matrix does. Its `result` is the
        vector so far, and its `hint` says what to do.

    Notes
    -----
    The answer is checked, as that of `spectral_embedding`: except with a probability of about 1e-9,
    no eigenvalue but 0 is below 0.9 times the one of this vector.

    `tol` bounds the error in the vector's equation, in which a node of high degree counts less if
    it is the plain one. What rounding leaves is allowed: 1e-14 times the greatest degree, and more
    if a node has thousands of edges.

    Nodes of very high degree do not make it slower. It takes many products if the eigenvalue is
    near 0 and the graph is large and wide: 3,000 for a grid of 300 by 300 nodes, and 9,000 for one
    of 1,000 by 1,000. See `spectral_embedding`.
    """
    G = as_undirected_graph(G, weighted=weighted)
    A, _ = _affinities(G)
    if weak_component_labels(A).any():
        raise in_parts(G)
    _, x, trouble = _second(A, normalized, tol, max_iter, seed)
    result = Vector.from_dense(x, name="fiedler_vector")
    if trouble:
        raise ConvergenceFailure(max_iter, result=result, hint=trouble)
    return result


def spectral_bisection(G, *, weighted=True, normalized=False, tol=1e-4, max_iter=10_000, seed=None):
    """Two parts of the graph with few edges between them.

    A BOOL Vector: True for the nodes in one part, those for which `fiedler_vector` is not negative,
    and False for the others. So `ga.cut_size(G, part)` is the number of edges between them. The
    arguments and the exceptions are those of `fiedler_vector`, and the `result` of a
    ConvergenceFailure is that vector.
    """
    x = fiedler_vector(
        G, weighted=weighted, normalized=normalized, tol=tol, max_iter=max_iter, seed=seed
    )
    return (x >= 0).new(name="spectral_bisection")


def spectral_ordering(G, *, weighted=True, normalized=False, tol=1e-4, max_iter=10_000, seed=None):
    """The nodes in an order in which most edges join nodes that are near each other.

    A list of their labels. The nodes of a component come one after the other, sorted by the
    component's `fiedler_vector`. The arguments and exceptions are the same but for these: the graph
    may have any number of nodes and components, and may be directed or a Matrix, in which case the
    weights of the two directions are added. A ConvergenceFailure has no `result`.
    """
    G = as_graph(G, weighted=weighted)
    A, _ = _affinities(G)
    if G.is_directed():
        A << binary.plus(A | A.T)
    label = weak_component_labels(A)
    order = np.argsort(label, kind="stable")
    starts = np.flatnonzero(np.diff(label[order], prepend=-1)).tolist()
    A = A[order, order].new()
    rng = np.random.default_rng(seed)
    for start, stop in pairwise([*starts, len(order)]):
        if stop - start > 2:
            part = A[start:stop, start:stop].new()
            _, x, trouble = _second(part, normalized, tol, max_iter, rng)
            if trouble:
                raise ConvergenceFailure(max_iter, hint=trouble)
            order[start:stop] = order[start:stop][np.argsort(x, kind="stable")]
    return G.list_to_keys(order)


def _affinities(G):
    check_not_negative(G, "-")
    return usable_weights(select.offdiag(G._A).new())


def _second(A, normalized, tol, max_iter, seed):
    """The second smallest eigenvalue, its vector, and what to do if they may be wrong, or None."""
    if A.nrows < 2:
        raise PointlessConcept("It takes at least two nodes to cut a graph")
    values, X, trouble = smallest(A, 1, tol, max_iter, seed, normalized=normalized)
    x = X[:, 0] / np.linalg.norm(X[:, 0])
    return float(values[0]), -x if x[0] > 0 else x, trouble
