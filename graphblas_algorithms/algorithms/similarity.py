from math import isfinite, nan

from graphblas import Matrix, Vector, binary, monoid, select, unary
from graphblas.semiring import plus_times

from ._helpers import as_graph, check_real
from .exceptions import ConvergenceFailure

__all__ = ["simrank_similarity"]


def simrank_similarity(G, *, importance_factor=0.9, tol=1e-4, max_iter=1000):
    """How similar each pair of nodes is, by how similar the nodes with edges to them are.

    A node's similarity to itself is 1. That of two others is `importance_factor` times the mean
    similarity of an in-neighbor of one to an in-neighbor of the other, each weighted by its
    edge. The result is a symmetric Matrix, with no entry where the similarity is 0; on a
    connected graph it can be full. Stops when no entry `x` changes by more than
    `tol + 1e-5 * abs(x)`, and raises ConvergenceFailure if that takes more than `max_iter` steps.
    """
    G = as_graph(G)
    check_real(G._A, "The edge weights")
    A = G._A
    n = A.nrows
    into = A.reduce_columnwise(monoid.plus[float]).new(name="into")
    into(select.valueeq(into, 0).new().S) << 1  # weights that cancel are left as they are
    into << unary.minv(into)
    P = plus_times[float](A @ into.diag()).new(name="P")
    identity = Vector.from_scalar(1.0, n).diag(name="identity")
    S = identity
    for _ in range(max_iter):
        previous = S
        half = plus_times(S @ P).new(name="half")
        S = Matrix(float, n, n, name="simrank_similarity")
        # `half.T` is `P.T @ previous`, as `previous` is symmetric.
        S << plus_times(half.T @ P)
        del half
        S << importance_factor * S
        S(identity.S) << identity
        change = previous.ewise_union(S, binary.minus, 0.0, 0.0).new(name="change")
        change << unary.abs(change)
        change(binary.minus) << 1e-5 * unary.abs(S).new()
        if select.valuele(change, tol).new().nvals == change.nvals:  # false for NaN
            return S
    total = S.reduce_scalar(monoid.plus).get(0)
    raise ConvergenceFailure(max_iter, None if isfinite(total) else nan)
