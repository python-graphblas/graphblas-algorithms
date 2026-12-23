from graphblas import Vector, monoid
from graphblas.semiring import plus_first

from ._helpers import as_graph

__all__ = ["number_of_walks"]


def number_of_walks(G, length):
    """How many walks of `length` edges go from each node to each other node, and to itself.

    A walk may use an edge again, and a self-loop is one edge. Edge values are not used. The result
    is an INT64 Matrix with no entry where there is no walk; the walks from a node are in its row. A
    few steps can join every pair of nodes, so a longer `length` is for small graphs. Raises
    OverflowError if a count would reach 2**63.
    """
    G = as_graph(G)
    if length < 0:
        raise ValueError(f"length must not be negative; got {length}")
    A = G.get_property("A")
    X = Vector.from_scalar(1, A.nrows, dtype=int).diag(name="number_of_walks")
    most_in = G.get_property("column_degrees+").reduce(monoid.max).get(0)
    for _ in range(length):
        if X.reduce_scalar(monoid.max).get(0) * most_in >= 2**63:
            # The bound is loose, so see how large the counts get, to within rounding.
            largest = plus_first[float](X @ A).new().reduce_scalar(monoid.max).get(0)
            if largest >= 2**63 * (1 - 1e-9):
                raise OverflowError(f"the number of walks of {length} edges can reach 2**63")
        X << plus_first[int](X @ A)
        if X.nvals == 0:
            break
    return X
