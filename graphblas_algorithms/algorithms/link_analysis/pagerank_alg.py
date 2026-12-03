from math import nan

import numpy as np
from graphblas import Matrix, Vector, binary, monoid
from graphblas.semiring import any_rdiv, plus_first, plus_times

from graphblas_algorithms import Graph

from .._helpers import is_converged
from ..exceptions import ConvergenceFailure

__all__ = ["google_matrix", "pagerank"]


def nonzero_out_weight_sums(A):
    """Each node's out-weights summed in floats; a node whose sum is zero has no entry.

    NetworkX treats such a node as dangling, as it does a node with no out-edges.
    """
    # In floats: an integer sum can pass 2**63, and the out-weights are only divided.
    sums = A.reduce_rowwise(monoid.plus[float]).new()
    return sums.select("!=", 0).new(name="out_weight_sums")


def pagerank(
    G: Graph,
    alpha=0.85,
    personalization=None,
    max_iter=100,
    tol=1e-06,
    nstart=None,
    dangling=None,
    row_degrees=None,
    name="pagerank",
) -> Vector:
    A = G._A
    N = A.nrows
    if N == 0:
        return Vector(float, N, name=name)

    # Initial vector
    x = Vector(float, N, name="x")
    if nstart is None:
        x[:] = 1.0 / N
    else:
        denom = nstart.reduce().get(0)
        if denom == 0:
            raise ZeroDivisionError("nstart sums to 0")
        x << nstart / denom
        # A node left out weighs zero, as in NetworkX. It has to be a stored zero: a gap at
        # every dangling node would make the dangling sum below an empty Scalar.
        x(mask=~x.S) << 0.0

    # Personalization vector or scalar
    if personalization is None:
        p = 1.0 / N
    else:
        denom = personalization.reduce().get(0)
        if denom == 0:
            raise ZeroDivisionError("personalization sums to 0")
        p = (personalization / denom).new(name="p")
        p(mask=~p.S) << 0.0  # as for `nstart`

    # Inverse of row_degrees
    # Fold alpha constant into S
    if row_degrees is None:
        row_degrees = nonzero_out_weight_sums(A)
    # 1 / sum first, as NetworkX takes it: below about 5.6e-309 it passes the largest float,
    # where alpha / sum may not, and NetworkX's ranks turn inf or NaN.
    S = (1.0 / row_degrees).new(name="S")
    S *= alpha

    if (iso_value := G.get_property("iso_value")) is not None:
        # Fold iso-value of A into S
        # This lets us use the plus_first semiring, which is faster
        if iso_value.get(1) != 1:
            S *= iso_value
        semiring = plus_first[float]
    else:
        semiring = plus_times[float]

    is_dangling = S.nvals < N
    if is_dangling:
        dangling_mask = Vector(float, N, name="dangling_mask")
        dangling_mask(mask=~S.S) << 1.0
        # Fold alpha constant into dangling_weights (or dangling_mask)
        if dangling is not None:
            denom = dangling.reduce().get(0)
            if denom == 0:
                raise ZeroDivisionError("dangling sums to 0")
            # Divided first, as in NetworkX: alpha over a tiny sum can pass the largest float
            dangling_weights = (dangling / denom).new(name="dangling_weights")
            dangling_weights *= alpha
        elif personalization is None:
            # Fast case (and common case); is iso-valued
            dangling_mask(mask=dangling_mask.S) << alpha * p
        else:
            dangling_weights = (alpha * p).new(name="dangling_weights")

    # Fold constant into p
    p *= 1 - alpha

    # Power iteration: make up to max_iter iterations
    xprev = Vector(float, N, name="x_prev")
    w = Vector(float, N, name="w")
    for _i in range(max_iter):
        xprev, x = x, xprev

        # x << alpha * ((xprev * S) @ A + "dangling_weights") + (1 - alpha) * p
        x << p
        if is_dangling:
            if dangling is None and personalization is None:
                # Fast case: add a scalar; x is still iso-valued (b/c p is also scalar)
                x += xprev @ dangling_mask
            else:
                # Add a vector
                x += plus_first(xprev @ dangling_mask) * dangling_weights
        w << xprev * S
        x += semiring(w @ A)  # plus_first if A.ss.is_iso else plus_times

        if is_converged(xprev, x, tol):  # sum(abs(xprev - x)) < N * tol
            x.name = name
            return x
    raise ConvergenceFailure(max_iter)


def google_matrix(
    G: Graph,
    alpha=0.85,
    personalization=None,
    nodelist=None,
    dangling=None,
    name="google_matrix",
) -> Matrix:
    A = G._A
    ids = G.list_to_ids(nodelist)
    if ids is not None:
        A = A[ids, ids].new(float, name=name)
    else:
        A = A.dup(float, name=name)
    N = A.nrows
    if N == 0:
        return A

    # Personalization vector or scalar
    if personalization is None:
        p = 1.0 / N
    else:
        if ids is not None:
            personalization = personalization[ids].new(name="personalization")
        denom = personalization.reduce().get(0)
        if denom == 0:
            raise ZeroDivisionError("personalization sums to 0")
        p = (personalization / denom).new(mask=personalization.V, name="p")

    row_sums = nonzero_out_weight_sums(A)
    is_dangling = row_sums.nvals < N
    if is_dangling:
        empty_rows = (~row_sums.S).new(name="empty_rows")
        # A row whose weights sum to zero has entries; the dangling row replaces all of them.
        A << binary.second(row_sums & A)
        if dangling is not None:
            if ids is not None:
                dangling = dangling[ids].new(name="dangling")
            denom = dangling.reduce().get(0)
            if denom == 0:
                raise ZeroDivisionError("dangling sums to 0")
            # Divided, as in NetworkX: 1 over a tiny sum can pass the largest float
            dangling_weights = (dangling / denom).new(mask=dangling.V, name="dangling_weights")
            A << binary.first(empty_rows.outer(dangling_weights) | A)
        elif personalization is None:
            A << binary.first((p * empty_rows) | A)
        else:
            A << binary.first(empty_rows.outer(p) | A)

    # Each row divided by its sum, as in NetworkX: 1 or alpha over a tiny sum can pass the
    # largest float, and the row would turn inf
    scale = A.reduce_rowwise(monoid.plus).new(float)
    rows, sums = scale.to_coo()
    A << any_rdiv(scale.diag() @ A)
    A *= alpha
    p *= 1 - alpha
    if personalization is None:
        # Add a scalar everywhere, which makes A dense
        A(binary.plus)[:, :] = p
    else:
        A << A + p
    # NetworkX divides the whole dense row by its sum, so a NaN sum makes every entry NaN,
    # where this scales only the row's entries.
    if nan_rows := rows[np.isnan(sums)].tolist():
        A[nan_rows, :] = nan
    return A
