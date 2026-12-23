from math import inf

import numpy as np
from graphblas import Matrix, Vector, binary, monoid, unary
from graphblas.semiring import plus_times
from scipy.linalg import lapack
from scipy.sparse import csc_array
from scipy.sparse.linalg import splu

from ._bfs import by_level, walk
from ._helpers import as_undirected_graph, check_real, rows_of_pairs
from .components import _labels
from .exceptions import ConvergenceFailure

__all__ = ["all_pairs_effective_resistance", "effective_resistance"]

_ROWS = 512  # of a dense matrix, to work on at a time


def effective_resistance(G, u, v, *, weighted=True, conductance=False, tol=1e-6, max_iter=10_000):
    """How far apart two nodes are when every path between them counts.

    It is the electrical resistance between the nodes if each edge is a resistor. More paths, and
    shorter ones, make it smaller. It is at most the length of the shortest path, and equal to it
    where that is the only path.

    Parameters
    ----------
    G : Graph
        Self-loops are ignored.
    u, v : label, or list or array of labels
        The two nodes of each pair. One label is paired with each node of a list, or of a Vector in
        row order.
    weighted : bool
        Whether an edge's resistance is its weight, which must be positive, or 1.
    conductance : bool
        Whether the weights are the inverse of resistances, larger for a stronger connection.
    tol : float or None
        The true value is at least the answer and at most `1 + tol` times it, but for rounding (see
        Notes). None takes `max_iter` steps, or fewer if the rest would only add rounding.
    max_iter : int
        The most steps to take for a pair.

    Returns
    -------
    float or array
        A number for two labels, and else one for each pair. It is inf if no path joins them.

    Raises
    ------
    ConvergenceFailure
        If a pair needs more than `max_iter` steps. Its `result` is what would be returned, with
        the values so far, which are below the true ones.

    Notes
    -----
    A step costs one product with the graph's matrix. A social network needs 10 or 20 steps for a
    pair, and a graph with long paths far more: a road-like grid of a million nodes takes thousands.

    If the weights differ by more than about six orders of magnitude, rounding can add more than
    `tol` to the error, or keep a pair from converging.
    """
    G = as_undirected_graph(G)
    C = _conductances(G, weighted, conductance)
    L, inverse = _laplacian(C)
    pairs = np.broadcast_arrays(*rows_of_pairs(G, u, v))
    result = np.full(pairs[0].shape, inf)
    sources, targets = (ids.ravel() for ids in pairs)
    result.flat[sources == targets] = 0
    label = _labels.weak_component_labels(G._A)
    joined = np.flatnonzero((sources != targets) & (label[sources] == label[targets]))
    if joined.size == 0:
        return result[()]  # a number if `u` and `v` are one label each
    energy = _routing_energy(G, C, np.unique(label[sources[joined]]))
    in_time = True
    for i in joined.tolist():
        ends = int(sources[i]), int(targets[i])
        result.flat[i], done = _between(L, inverse, energy, *ends, tol, max_iter)
        in_time &= done
    if not in_time:
        raise ConvergenceFailure(max_iter, result=result[()])
    return result[()]


def all_pairs_effective_resistance(G, *, weighted=True, conductance=False):
    """The `effective_resistance` between every two nodes of a small graph.

    It inverts a dense matrix, so 10,000 nodes take a gigabyte, and time grows with their cube. One
    node against all the others would cost as much, so take a row of the result for that.

    Parameters
    ----------
    G : Graph
        Self-loops are ignored.
    weighted : bool
        Whether an edge's resistance is its weight, which must be positive, or 1.
    conductance : bool
        Whether the weights are the inverse of resistances, larger for a stronger connection.

    Returns
    -------
    Matrix
        Floats, symmetric, with 0 on the diagonal and no entry where no path joins two nodes.

    Raises
    ------
    ValueError
        If a weight is not positive and finite, or if the weights differ by so many orders of
        magnitude that rounding would leave fewer than three digits.
    """
    G = as_undirected_graph(G)
    C = _conductances(G, weighted, conductance)
    label = _labels.weak_component_labels(G._A)
    M = _potentials(C, label)
    diagonal = M.diagonal().copy()
    for start in range(0, len(M), _ROWS):
        rows = slice(start, start + _ROWS)
        M[rows] *= -2
        M[rows] += np.add.outer(diagonal[rows], diagonal)
    name = "all_pairs_effective_resistance"
    R = Matrix.ss.import_fullr(values=M, take_ownership=True, name=name)
    together = label[:, None] == label
    if together.all():
        return R
    return R.dup(mask=Matrix.from_dense(together).V, name=name)


def _conductances(G, weighted, conductance):
    A = G.get_property("offdiag")
    if not weighted:
        return unary.one[float](A).new()
    check_real(A, "The edge weights")
    C = A.dup(float) if conductance else unary.minv[float](A).new()
    usable = unary.isfinite(C).reduce_scalar(monoid.land).get(True)
    if not usable or C.reduce_scalar(monoid.min).get(1) <= 0:
        raise ValueError("The weights must be positive and finite")
    return C


def _laplacian(C):
    """The sums of `C`'s rows on the diagonal, less `C`, and one over the diagonal."""
    degrees = C.reduce_rowwise(monoid.plus).new()
    L = unary.ainv(C).new()
    L(binary.plus) << degrees.diag()
    return L, unary.minv(degrees).new()


def _potentials(C, label=None):
    """A dense array: at `[i, j]`, the potential of `i` if 1 enters at `j` and leaves at the ground.

    The ground is a node of the same component, whose potential is 0. Without the rows and columns
    of these nodes the Laplacian has an inverse, and this is it. `label` has a number for each
    node's component, None if there is only one. Between two components the entries are 0.
    """
    n = C.nrows
    degrees = C.reduce_rowwise(monoid.plus).new().to_dense(0.0)
    if np.isinf(degrees).any():
        raise ValueError("The strengths of a node's edges add up to more than a float can hold")
    rows, cols, values = C.to_coo()
    M = np.zeros((n, n))
    M[rows, cols] = -values
    np.fill_diagonal(M, degrees)
    if n < 2:
        return M
    if label is None:
        label = np.zeros(n, int)
    # The node with the largest degree in each component, for the least rounding
    order = np.lexsort((-degrees, label))
    ground = order[np.diff(label[order], prepend=-1) != 0]
    M[ground] = M[:, ground] = 0
    # As large as the others, for the check below; a node with no edges has only itself
    M[ground, ground] = np.where(degrees[ground] > 0, degrees[ground], 1)
    # In place, so that this is the only array of its size. LAPACK has the rows as columns, and
    # leaves one half of the symmetric result, above the diagonal here.
    MT, failed = lapack.dpotrf(M.T, lower=True, clean=False, overwrite_a=True)
    if not failed:
        MT, failed = lapack.dpotri(MT, lower=True, overwrite_c=True)
    M[:] = MT.T  # no work if it was in place
    # A diagonal entry is at least 1 over the degree. Where it is `x` times that, `x` times the
    # rounding error of a float is about the relative error, or some ten times more.
    if failed or (M.diagonal() * degrees).max() * np.finfo(float).eps > 1e-3:
        raise ValueError(
            "The weights differ by so many orders of magnitude that rounding leaves no answer"
        )
    M[ground, ground] = 0
    for start in range(0, n, _ROWS):
        stop = start + _ROWS
        M[stop:, start:stop] = M[start:stop, stop:].T
        block = M[start:stop, start:stop]
        block[:] = np.triu(block) + np.triu(block, 1).T
    return M


def _routing_energy(G, C, roots):
    """A function of the current to put in at each node: the energy it loses on one way out.

    The way is along a breadth-first tree of each component, whose roots are `roots`. No other way
    would lose less than the least there is, so this bounds that from above (Thomson's principle).
    """
    level, parent = walk(G, roots.astype(np.uint64), with_parent=True)
    _starts, ids, parents = by_level(level, parent)
    n, size = len(G), len(ids)
    edges = Matrix.from_coo(ids, parents, True, nrows=n, ncols=n)
    inverse = unary.minv(binary.first(C & edges).new().reduce_rowwise(monoid.plus)).new()
    resistance = inverse.to_dense(0.0)[ids]
    # What goes from a node to its parent is what enters there and what its children send. The
    # parents come first in `ids`, so the equations are triangular, and need no elimination.
    place = np.empty(n, np.int32)
    place[ids] = np.arange(size)
    child = np.flatnonzero(ids != parents)
    rows = np.concatenate([np.arange(size), place[parents[child]]])
    cols = np.concatenate([np.arange(size), child])
    values = np.repeat([1.0, -1.0], [size, len(child)])
    equations = csc_array((values, (rows, cols)), shape=(size, size))
    solve = splu(equations, permc_spec="NATURAL", diag_pivot_thresh=0).solve

    def energy(current):
        return float(resistance @ solve(current.to_dense(0.0)[ids]) ** 2)

    return energy


def _between(L, inverse, energy, u, v, tol, max_iter):
    """The resistance between `u` and `v`, and whether it is known to be within `tol`.

    Conjugate gradients for the potentials when a unit of current goes in at `u` and out at `v`.
    Each step adds to the resistance (Hestenes and Stiefel, 1952). What is still missing is the
    least energy lost by the current not yet accounted for.
    """
    current = Vector.from_coo([u, v], [1.0, -1.0], size=L.nrows)
    z = binary.times(inverse & current).new()
    p = z.dup()
    power = plus_times(current @ z).new().get()
    total = 0.0
    # Less than this share is lost in rounding, and more steps would blow up what rounding left
    enough = max(tol or 0, 1e-15)
    for step in range(1, max_iter + 1):
        q = plus_times(L @ p).new()
        rate = power / plus_times(p @ q).new().get()
        gain = rate * power
        total += gain
        current(binary.plus) << binary.times(-rate, q)
        # A check costs about as much as a step, and would fail while the steps still add much
        is_time = gain <= enough * total and step % max(1, step // 16) == 0
        if is_time and energy(current) <= enough * total:
            return total, True
        z << binary.times(inverse & current)
        before, power = power, plus_times(current @ z).new().get()
        if power == 0:
            return total, True
        p << binary.times(power / before, p)
        p(binary.plus) << z
    return total, tol is None
