import math

import numpy as np
from graphblas import Vector, binary, monoid, select, unary
from graphblas.semiring import plus_times

from ..exceptions import GraphBlasAlgorithmException

__all__ = ["laplacian_centrality"]


def _energy_drops(G):
    """Each node's drop in Laplacian energy when it is removed, and the energy: (array, float).

    For an undirected graph's Laplacian L = D - A, with d the diagonal, the energy (the sum of
    the squared eigenvalues of the symmetric L) is the sum of the squares of L's entries:
    sum(d**2) plus the squares of the edge weights off the diagonal. NetworkX removes node i
    by dropping its row and column and taking |L[j, i]| off each other diagonal entry, so the
    drop for i is d[i]**2 + 2 * sum_j |A[i, j]| * d[j] + sum_j A[i, j]**2 over j other than i.
    A self-loop is in no entry of L: NetworkX's diagonal is the row sum less the self-loop.
    """
    A = G._A
    d = A.reduce_rowwise(monoid.plus[float]).new(name="d")
    d(binary.minus) << A.diag()
    off = select.offdiag(A).new(dtype=float, name="off_diagonal")
    squares = binary.times(off & off).new(name="squares").reduce_rowwise(monoid.plus)
    squares = squares.new(name="squared_weights").to_dense(fill_value=0.0)
    if off.nvals > 0 and off.reduce_scalar(monoid.min).get() < 0:
        off << unary.abs(off)
    across = plus_times(off @ d).new(name="across").to_dense(fill_value=0.0)
    d = d.to_dense(fill_value=0.0)
    with np.errstate(over="ignore", invalid="ignore"):  # a non-finite energy is the caller's
        d *= d
        energy = float(d.sum() + squares.sum())
        across *= 2
        d += across
        d += squares
    return d, energy


def laplacian_centrality(G, normalized=True, *, name="laplacian_centrality"):
    """Each node's drop in Laplacian energy when it is removed, as a fraction of the energy.

    An undirected graph only. NaN for every node when `normalized` and the energy is 0, which
    is NetworkX's 0 / 0: only self-loops carry weight. Raises GraphBlasAlgorithmException when
    the energy is not finite.
    """
    drops, energy = _energy_drops(G)
    if not math.isfinite(energy):
        raise GraphBlasAlgorithmException(f"the Laplacian energy is {energy}")
    if normalized:
        if energy == 0:
            drops[:] = np.nan
        else:
            drops /= energy
    return Vector.from_dense(drops, name=name)
