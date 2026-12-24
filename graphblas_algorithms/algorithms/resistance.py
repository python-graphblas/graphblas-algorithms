from functools import cached_property
from math import inf

import numpy as np
from graphblas import Matrix, Vector, binary, monoid, unary
from graphblas.semiring import plus_times
from scipy.linalg import lapack
from scipy.sparse import csc_array, csr_array
from scipy.sparse.linalg import splu

from ._bfs import by_level, walk
from ._chunks import _memory
from ._elimination import Factors
from ._helpers import as_undirected_graph, check_real, no_negative_weights, rows_of_pairs
from .components import _labels
from .components.weakly_connected import is_weakly_connected
from .exceptions import ConvergenceFailure

__all__ = [
    "all_pairs_effective_resistance",
    "effective_graph_resistance",
    "effective_resistance",
    "kemeny_constant",
]

_ROWS = 512  # of a dense matrix, to work on at a time
_FEW_STEPS = 50  # not worth finding out what a factorization would take
_TOO_FAR_APART = "The weights differ by so many orders of magnitude that rounding leaves no answer"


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
    Where that would take longer, the matrix is factorized once for all pairs. For a million nodes
    this can use 1.5 GB more memory. The error is then far below `tol`.

    If the weights differ by more than about six orders of magnitude, rounding can add more than
    `tol` to the error, or keep a pair from converging.
    """
    G = as_undirected_graph(G)
    C = _conductances(G, weighted, conductance)
    pairs = np.broadcast_arrays(*rows_of_pairs(G, u, v))
    result = np.full(pairs[0].shape, inf)
    sources, targets = (ids.ravel() for ids in pairs)
    result.flat[sources == targets] = 0
    label = _labels.weak_labels(G)
    joined = np.flatnonzero((sources != targets) & (label[sources] == label[targets]))
    if joined.size == 0:
        return result[()]  # a number if `u` and `v` are one label each
    energy, depth = _routing_energy(G, C, np.unique(label[sources[joined]]))
    pairs = _Pairs(C, energy, depth, joined.size, tol, max_iter)
    in_time = True
    for i in joined.tolist():
        result.flat[i], done = pairs.solve(int(sources[i]), int(targets[i]))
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
    label = _labels.weak_labels(G)
    name = "all_pairs_effective_resistance"
    R = Matrix.ss.import_fullr(values=_resistances(C, label), take_ownership=True, name=name)
    together = label[:, None] == label
    if together.all():
        return R
    return R.dup(mask=Matrix.from_dense(together).V, name=name)


def effective_graph_resistance(G, *, weighted=True, conductance=False):
    """The sum of the `effective_resistance` between every two nodes, for small graphs.

    It is one number for how well a graph is connected, also called the Kirchhoff index. The smaller
    the better: each edge that is added, and each that gets stronger, makes it less. It is a float,
    and inf if the graph is not connected. The arguments, the memory and the errors are those of
    `all_pairs_effective_resistance`, and PointlessConcept is raised if there are no nodes.
    """
    G = as_undirected_graph(G)
    C = _conductances(G, weighted, conductance)
    if not is_weakly_connected(G):
        return inf
    return float(_resistances(C).sum() / 2)


@no_negative_weights
def kemeny_constant(G, *, weighted=True):
    """How many steps a random walk needs on average to get to a random node, for small graphs.

    From each node the walk takes one of its edges, in proportion to the weights; a self-loop is a
    step that stays. The node to get to is drawn as often as the walk is there in the long run, and
    it may be the first. Then the average is the same from wherever the walk starts. It is small if
    everything is near, and large if there are bottlenecks.

    It is a float, and inf if the graph is not connected. `weighted=False` leaves out the weights,
    so each edge counts as 1. It takes as much memory as `all_pairs_effective_resistance`, and
    raises ValueError for the same weights, and if a self-loop is some 300 orders of magnitude
    heavier than an edge. Without nodes it raises PointlessConcept.
    """
    G = as_undirected_graph(G, weighted=weighted)
    C = _conductances(G, True, True)
    if not is_weakly_connected(G):
        return inf
    degrees = G._A.reduce_rowwise(monoid.plus[float]).new().to_dense(0.0)
    total = degrees.sum()
    if not np.isfinite(total):
        raise ValueError("The weights must be positive and finite")
    if total == 0:  # one node, where the walk is already
        return 0.0
    shares = degrees / total
    if shares.min() < np.finfo(float).tiny:
        raise ValueError(_TOO_FAR_APART)
    # The sum of the resistances of all pairs, each times both degrees, over `total`. Nothing is
    # taken away, so a heavy self-loop, which only adds to a degree, costs no digits.
    return float(shares @ _resistances(C) @ degrees / 2)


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
    if (need := 8 * n * n) > _memory():
        raise MemoryError(
            f"A dense matrix for {n} nodes needs {need / 2**30:.0f} GiB, and does not fit in memory"
        )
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
        raise ValueError(_TOO_FAR_APART)
    M[ground, ground] = 0
    for start in range(0, n, _ROWS):
        stop = start + _ROWS
        M[stop:, start:stop] = M[start:stop, stop:].T
        block = M[start:stop, start:stop]
        block[:] = np.triu(block) + np.triu(block, 1).T
    return M


def _resistances(C, label=None):
    """A dense array of the resistance between every two nodes of a component.

    Between two components the entries mean nothing. `label` is as in `_potentials`.
    """
    M = _potentials(C, label)
    diagonal = M.diagonal().copy()
    for start in range(0, len(M), _ROWS):
        rows = slice(start, start + _ROWS)
        M[rows] *= -2
        M[rows] += np.add.outer(diagonal[rows], diagonal)
    return M


def _routing_energy(G, C, roots):
    """A function of the current to put in at each node, and the depth of the trees it goes along.

    The function gives the energy the current loses on one way out, along a breadth-first tree of
    each component, whose roots are `roots`. No other way would lose less than the least there is,
    so this bounds that from above (Thomson's principle).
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

    return energy, level.reduce(monoid.max).get(0)


class _Pairs:
    """The resistance of one pair after another, by steps or by factors.

    `energy` and `depth` are from `_routing_energy`, and `num` is how many pairs there will be.
    """

    def __init__(self, C, energy, depth, num, tol, max_iter):
        self.C = C
        self.L, self.inverse = _laplacian(C)
        self.energy = energy
        self.depth = depth
        self.num = num
        self.tol = tol
        self.max_iter = max_iter
        self.begun = 0
        self.steps = []  # for each pair that needed no factors

    @cached_property
    def factors(self):
        indptr, indices, values = self.C.to_csr()
        S = csr_array((values, indices.astype(np.int32), indptr.astype(np.int32)), self.C.shape)
        # The Laplacian has no inverse, and with this little more it has one. `_by_factors` makes up
        # for that. It is a share of each degree, as the edges of another component may be far
        # heavier or lighter.
        diagonal = self.L.diag().to_dense(0.0)
        return Factors(S, np.where(diagonal > 0, diagonal * (1 + 1e-12), 1))

    def _factors_take_less(self, step):
        """Whether they do for the pairs that are left, and for this one, which is at `step`."""
        # Current gets one edge further with each step, and goes back and forth. In grids and random
        # graphs it takes 1.5 to 2 times the depth, and in roads 3 to 5 times.
        steps = np.mean(self.steps) if self.steps else 1.5 * self.depth
        if step > 5 * steps:  # In trees, or if weights differ much, there is no telling.
            steps = step
        left = self.num - self.begun + 1
        steps = min(steps, self.max_iter) * left
        # In floating point operations, about
        price = 2 * self.L.nvals + 10 * self.L.nrows + 2e5
        return steps > _FEW_STEPS and self.factors.take_less(steps * price, solutions=left)

    def _by_factors(self, current, enough):
        """The resistance, or None if rounding leaves more than the share `enough` of it."""
        current = current.to_dense(0.0)
        total = 0.0
        S = self.factors.S
        rows = np.repeat(np.arange(len(current)), np.diff(S.indptr))
        # Each solution adds nearly all that is missing, but for the 1e-12 above. In a path of a
        # million nodes that takes some.
        for _ in range(5):
            x = self.factors.solve(current)
            # By differences, as `L @ x` has a large rounding at a node with many edges
            flow = S.data * (x[rows] - x[S.indices])
            rest = current - np.bincount(rows, flow, minlength=len(current))
            total += float(x @ (current + rest))
            if self.energy(Vector.from_dense(rest)) <= enough * total:
                return total
            current = rest
        self.factors.failed = True
        return None

    def solve(self, u, v):
        """The resistance between `u` and `v`, and whether it is known to be within `tol`.

        Conjugate gradients for the potentials when a unit of current goes in at `u` and out at `v`.
        Each step adds to the resistance (Hestenes and Stiefel, 1952). What is still missing is the
        least energy lost by the current not yet accounted for. A solution by factors leaves only
        what was rounded, and is checked in the same way.
        """
        self.begun += 1
        # The first pair may need few steps in a deep graph, so it takes some.
        look = _FEW_STEPS if self.begun == 1 else 1
        unit = Vector.from_coo([u, v], [1.0, -1.0], size=self.L.nrows)
        current = unit.dup()
        z = binary.times(self.inverse & current).new()
        p = z.dup()
        power = plus_times(current @ z).new().get()
        total = 0.0
        # Less than this share is lost in rounding, and more steps would blow up what rounding left
        enough = max(self.tol or 0, 1e-15)
        for step in range(1, self.max_iter + 1):
            if step == look:
                look *= 2
                if self._factors_take_less(step) and self.factors.make():
                    result = self._by_factors(unit, enough)
                    if result is not None:
                        return result, True
            q = plus_times(self.L @ p).new()
            rate = power / plus_times(p @ q).new().get()
            gain = rate * power
            total += gain
            current(binary.plus) << binary.times(-rate, q)
            # A check costs about as much as a step, and would fail while the steps still add much
            is_time = gain <= enough * total and step % max(1, step // 16) == 0
            if is_time and self.energy(current) <= enough * total:
                break
            z << binary.times(self.inverse & current)
            before, power = power, plus_times(current @ z).new().get()
            if power == 0:
                break
            p << binary.times(power / before, p)
            p(binary.plus) << z
        else:
            return total, self.tol is None
        self.steps.append(step)
        return total, True
