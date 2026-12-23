import numpy as np
from graphblas import Matrix, Vector, binary, monoid
from graphblas.semiring import plus_times
from scipy.linalg import lapack

from .._helpers import as_undirected_graph, not_connected
from ..components import is_connected
from ..resistance import _conductances

__all__ = [
    "current_flow_betweenness_centrality",
    "current_flow_closeness_centrality",
    "edge_current_flow_betweenness_centrality",
]

_BATCH = 2**22  # currents at once, so 32 MiB


def current_flow_closeness_centrality(G, *, weighted=True, conductance=False):
    """How near each node is to all the others when every path counts, not only the shortest.

    It is `n - 1` over the sum of the `effective_resistance` to each other node. In a tree it is the
    same as `closeness_centrality`. It is also known as information centrality.

    This is for small graphs, of up to 10,000 nodes or so.

    Parameters
    ----------
    G : Graph
        A connected graph. It inverts a dense matrix, which takes 800 MB for 10,000 nodes, and time
        grows with the cube of the nodes. Self-loops are ignored.
    weighted : bool
        Whether an edge's resistance is its weight, which must be positive, or 1.
    conductance : bool
        Whether the weights are the inverse of resistances, larger for a stronger connection.
        NetworkX's function of this name reads them so.

    Returns
    -------
    Vector
        Floats. Divide by `n - 1` for what NetworkX gives. A node that is alone has no entry.

    Raises
    ------
    NoPath
        If the graph is not connected.
    ValueError
        If a weight is not positive and finite, or if the weights differ by so many orders of
        magnitude that rounding would leave fewer than three digits.
    """
    M = _potentials(_connected(G, weighted, conductance))
    n = len(M)
    if n < 2:
        return Vector(float, n, name="current_flow_closeness_centrality")
    diagonal = M.diagonal()
    resistances = n * diagonal + diagonal.sum() - 2 * M.sum(axis=1)
    return Vector.from_dense((n - 1) / resistances, name="current_flow_closeness_centrality")


def current_flow_betweenness_centrality(G, *, weighted=True, conductance=False):
    """How much passes through each node when all paths are used, the better ones more.

    For each two other nodes, let a current of 1 enter at one and leave at the other, where every
    edge is a resistor. This is the sum of what goes through the node. As in
    `betweenness_centrality`, a pair counts twice, once from either end, and in a tree the two are
    equal. Newman's betweenness by random walks is the same.

    The parameters and errors are those of `current_flow_closeness_centrality`, and like it this is
    for small graphs. Here time grows with the number of edges times the number of nodes too.
    Rounding errors are those of a difference, so where weights are far apart, a value much smaller
    than the largest has fewer right digits.

    Returns
    -------
    Vector
        Floats. Divide by `(n - 1) * (n - 2)` for the share of all pairs that NetworkX gives.

    Examples
    --------
    Cat and Dan link two groups of friends. Gus knows both, so news can also go by Gus, which is
    not the shortest way. A third of it does:

    >>> import graphblas_algorithms as ga
    >>> one = ["ann", "bob", "cat", "dan", "dan", "gus", "gus"]
    >>> other = ["cat", "cat", "dan", "eve", "fay", "cat", "dan"]
    >>> G = ga.Graph.from_edges(one, other)
    >>> G.vector_to_dict(ga.betweenness_centrality(G))
    {'ann': 0.0, 'cat': 18.0, 'bob': 0.0, 'dan': 18.0, 'eve': 0.0, 'fay': 0.0, 'gus': 0.0}
    >>> current = G.vector_to_dict(ga.current_flow_betweenness_centrality(G))
    >>> {name: round(value, 6) for name, value in current.items()}
    {'ann': 0.0, 'cat': 20.0, 'bob': 0.0, 'dan': 20.0, 'eve': 0.0, 'fay': 0.0, 'gus': 6.0}
    """
    C = _connected(G, weighted, conductance)
    n = C.nrows
    rows, cols, values = _currents(C)
    through = np.bincount(rows, values, n) + np.bincount(cols, values, n)
    # That is what enters and what leaves. The current of a pair that the node is in, which there
    # are `n - 1` of, only does one of the two.
    through = np.maximum(through - (n - 1), 0)
    return Vector.from_dense(through, name="current_flow_betweenness_centrality")


def edge_current_flow_betweenness_centrality(G, *, weighted=True, conductance=False):
    """How much passes along each edge when all paths are used, the better ones more.

    The sum over every two nodes of the current in the edge, as for
    `current_flow_betweenness_centrality`. A pair counts twice, once from either end, and in a tree
    it is the same as `edge_betweenness_centrality`.

    The parameters and errors are those of `current_flow_closeness_centrality`: a weight is a
    resistance unless `conductance` is set, and this is for small graphs.

    Returns
    -------
    Matrix
        Floats, symmetric, with an entry for each edge but self-loops. Divide by
        `2 * (n - 1) * (n - 2)` for what NetworkX gives.
    """
    C = _connected(G, weighted, conductance)
    rows, cols, values = _currents(C)
    return Matrix.from_coo(
        np.append(rows, cols),
        np.append(cols, rows),
        np.append(values, values) * 2,
        nrows=C.nrows,
        ncols=C.ncols,
        dtype=float,
        name="edge_current_flow_betweenness_centrality",
    )


def _connected(G, weighted, conductance):
    G = as_undirected_graph(G)
    C = _conductances(G, weighted, conductance)
    if len(G) > 0 and not is_connected(G):
        raise not_connected(G)
    return C


def _potentials(C):
    """A dense array: at `[i, j]`, the potential of `i` if 1 enters at `j` and leaves at the ground.

    The ground is one node, whose potential is 0. Without its row and column the Laplacian has an
    inverse, and this is it.
    """
    n = C.nrows
    degrees = C.reduce_rowwise(monoid.plus).new().to_dense(0.0)
    rows, cols, values = C.to_coo()
    M = np.zeros((n, n))
    M[rows, cols] = -values
    np.fill_diagonal(M, degrees)
    if n < 2:
        return M
    ground = degrees.argmax()
    M[ground] = M[:, ground] = 0
    M[ground, ground] = degrees[ground]  # as large as the others, for the check below
    # In place, so that this is the only array of its size. LAPACK has the rows as columns, and
    # leaves one half of the symmetric result, above the diagonal here.
    MT, failed = lapack.dpotrf(M.T, lower=True, clean=False, overwrite_a=True)
    if not failed:
        MT, failed = lapack.dpotri(MT, lower=True, overwrite_c=True)
    M = MT.T
    # A diagonal entry is at least 1 over the degree. Where it is `x` times that, `x` times the
    # rounding error of a float is about the relative error, or some ten times more.
    if failed or (M.diagonal() * degrees).max() * np.finfo(float).eps > 1e-3:
        raise ValueError(
            "The weights differ by so many orders of magnitude that rounding leaves no answer"
        )
    M[ground, ground] = 0
    for start in range(0, n, 512):
        stop = start + 512
        M[stop:, start:stop] = M[start:stop, stop:].T
        block = M[start:stop, start:stop]
        block[:] = np.triu(block) + np.triu(block, 1).T
    return M


def _currents(C):
    """Each edge once, and the sum over every two nodes of the current in it, either way."""
    n = C.nrows
    M = _potentials(C)
    rows, cols, values = C.to_coo()
    once = rows < cols
    rows, cols, values = rows[once], cols[once], values[once]
    totals = np.empty(len(rows))
    # With 1 entering at `i`, the current in an edge is x[i], and x[i] - x[j] if it leaves at `j`.
    # The sum of |x[i] - x[j]| over all pairs takes one sort: the k-th smallest is added once for
    # each one before it, and subtracted once for each one after it.
    sign = Vector.from_dense(np.arange(1.0 - n, n, 2))
    size = max(1, _BATCH // max(n, 1))
    for start in range(0, len(rows), size):
        batch = slice(start, start + size)
        x = M[rows[batch]]
        x -= M[cols[batch]]
        x, _ = Matrix.from_dense(x).ss.sort(binary.lt, permutation=False)
        totals[batch] = plus_times(x @ sign).new().to_dense()
    return rows.astype(np.int64), cols.astype(np.int64), totals * values
