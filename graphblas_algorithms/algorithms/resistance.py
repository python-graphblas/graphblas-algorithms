import numpy as np
from graphblas import Matrix, Vector, binary, monoid, unary
from graphblas.semiring import plus_times
from scipy.sparse import csc_array
from scipy.sparse.linalg import splu

from ._bfs import by_level, walk
from ._helpers import as_undirected_graph, check_real
from .components import _labels
from .exceptions import ConvergenceFailure

__all__ = ["all_pairs_effective_resistance", "effective_resistance"]


def effective_resistance(G, pairs, *, weighted=False, conductance=False, tol=1e-6, max_iter=10_000):
    """How far apart two nodes are when every path between them counts, for each of many pairs.

    It is the electrical resistance between the nodes if each edge is a resistor. More paths, and
    shorter ones, make it smaller. It is at most the length of the shortest path, and equal to it
    where that is the only path.

    Parameters
    ----------
    G : Graph
        Self-loops are ignored.
    pairs : list of pairs of nodes
        For one pair, `[(u, v)]`.
    weighted : bool
        Whether an edge's resistance is its weight, which must be positive, or 1.
    conductance : bool
        Whether the weights are the inverse of resistances, larger for a stronger connection.
    tol : float or None
        The true value is at least the answer and at most `1 + tol` times it, but for rounding (see
        Notes). None takes `max_iter` steps.
    max_iter : int
        The most steps to take for a pair.

    Returns
    -------
    Vector
        A float for each pair, in their order, with no entry where no path joins the two nodes.

    Raises
    ------
    ConvergenceFailure
        If a pair needs more than `max_iter` steps. Its `result` has every pair's value so far,
        which is below the true one.

    Notes
    -----
    A step costs one product with the graph's matrix. A social network needs 10 or 20 steps for a
    pair, and a graph with long paths far more: a road-like grid of a million nodes takes thousands.

    If the weights differ by more than about six orders of magnitude, rounding can add more than
    `tol` to the error, or keep a pair from converging.
    """
    G = as_undirected_graph(G, values=weighted)
    C = _conductances(G, weighted, conductance)
    L, inverse = _laplacian(C)
    pairs = list(pairs)
    for pair in pairs:
        is_pair = hasattr(pair, "__len__") and len(pair) == 2 and not isinstance(pair, str)
        # A node may be a tuple itself, as in a grid
        if not is_pair or isinstance(pair, tuple) and pair in G and pair[0] not in G:
            raise ValueError(f"pairs must be a list such as [(u, v)], but {pair!r} is not a pair")
    sources = G.list_to_ids([u for u, _ in pairs])
    targets = G.list_to_ids([v for _, v in pairs])
    label = _labels.component_labels(G._A)
    result = Vector(float, len(pairs), name="effective_resistance")
    result[np.flatnonzero(sources == targets)] = 0
    joined = np.flatnonzero((sources != targets) & (label[sources] == label[targets]))
    if joined.size == 0:
        return result
    energy = _routing_energy(G, C, np.unique(label[sources[joined]]))
    in_time = True
    for i in joined.tolist():
        ends = int(sources[i]), int(targets[i])
        result[i], done = _between(L, inverse, energy, *ends, tol, max_iter)
        in_time &= done
    if not in_time:
        raise ConvergenceFailure(max_iter, result=result)
    return result


def all_pairs_effective_resistance(G, *, weighted=False, conductance=False):
    """The `effective_resistance` between every two nodes of a small graph.

    It inverts a dense matrix, so 10,000 nodes take gigabytes, and time grows with their cube. One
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

    Notes
    -----
    Rounding grows with how much the weights differ, and with the number of nodes. If the weights
    span six orders of magnitude, the relative error can be 1e-7 for tens of nodes and 1e-4 for
    thousands; if they span ten, 1e-2 and 0.3.
    """
    G = as_undirected_graph(G, values=weighted)
    L, _ = _laplacian(_conductances(G, weighted, conductance))
    label = _labels.component_labels(G._A)
    together = label[:, None] == label
    M = L.to_dense(0.0)
    # `L` has no inverse, as it takes a constant on a component to 0. Adding one number to each
    # entry of a component's block gives it one, and cancels out below. For the least rounding the
    # number is as large as the entries of `L`.
    size = np.bincount(label)[label]
    mean = np.bincount(label, M.diagonal() / size)[label]
    M += together * np.where(mean > 0, mean, 1) / size
    P = np.linalg.inv(M)
    d = P.diagonal()
    R = np.add.outer(d, d, out=M)
    R -= P
    R -= P.T
    np.fill_diagonal(R, 0)
    return Matrix.from_dense(R).dup(
        mask=Matrix.from_dense(together).V, name="all_pairs_effective_resistance"
    )


def _conductances(G, weighted, conductance):
    A = G.get_property("offdiag")
    if not weighted:
        return unary.one[float](A).new()
    check_real(A, "The edge weights")
    C = A.dup(float) if conductance else unary.minv[float](A).new()
    usable = unary.isfinite(C).reduce_scalar(monoid.land).get(True)
    if not usable or C.reduce_scalar(monoid.min).get(1) <= 0:
        raise ValueError("effective resistance needs weights that are positive and finite")
    return C


def _laplacian(C):
    """The sums of `C`'s rows on the diagonal, less `C`, and one over the diagonal."""
    degrees = C.reduce_rowwise(monoid.plus).new()
    L = unary.ainv(C).new()
    L(binary.plus) << degrees.diag()
    return L, unary.minv(degrees).new()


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
    for step in range(1, max_iter + 1):
        q = plus_times(L @ p).new()
        rate = power / plus_times(p @ q).new().get()
        total += rate * power
        current(binary.plus) << binary.times(-rate, q)
        # A check costs about as much as a step
        if tol is not None and step % max(1, step // 16) == 0 and energy(current) <= tol * total:
            return total, True
        z << binary.times(inverse & current)
        before, power = power, plus_times(current @ z).new().get()
        if power == 0:
            return total, True
        p << binary.times(power / before, p)
        p(binary.plus) << z
    return total, tol is None
