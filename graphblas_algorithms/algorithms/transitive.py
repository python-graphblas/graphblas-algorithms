import numpy as np
from graphblas import Matrix, Vector, binary, select, ss, unary
from graphblas.semiring import any_pair

from graphblas_algorithms.classes import DiGraph

from ._helpers import as_graph, axb_options
from .components import _labels
from .components.strongly_connected import condensation
from .dag import topological_generations
from .exceptions import Unbounded

__all__ = ["transitive_closure", "transitive_reduction"]

# A graph of up to this many pairs of nodes is closed by `_reached_by_bits`, which takes a byte
# for each at its peak. For a larger one, this bounds the pairs of a block of rows.
_PAIRS = 2**27


def transitive_closure(G, *, reflexive=False):
    """The graph with an edge from each node to every node that a path leads to, without weights.

    In a directed graph, an edge goes from i to j when a path of one edge or more does, and so from
    i to i when i is on a cycle. In an undirected graph, an edge joins i and j when they are
    different nodes that a path joins. With `reflexive`, every node has an edge to itself too.

    The result can have an edge for every pair of nodes, so this is for small graphs.
    """
    G = as_graph(G)
    n = len(G)
    if not G.is_directed():
        S = Matrix.from_coo(
            np.arange(n), _labels.weak_component_labels(G._A), True, nrows=n, ncols=n
        )
        R = select.offdiag(any_pair[bool](S @ S.T)).new()
    else:
        # Nodes of one strongly connected component reach the same nodes.
        C, component = condensation(G)
        C = C._A
        component = component.to_dense()
        R = _reached(C)
        several = np.flatnonzero(np.bincount(component, minlength=C.nrows) > 1)
        R = _with_diagonal(R, several)[component, component].new()
        R = _with_diagonal(R, G.get_property("diag").to_coo(values=False)[0])
    if reflexive:
        R = _with_diagonal(R, np.arange(n))
    R.name = "transitive_closure"
    return G.subgraph_of(R, weight=None)


def transitive_reduction(G):
    """The graph with the fewest edges that has the same paths as a directed acyclic graph.

    They are the edges whose ends no longer path joins, without their weights. Raises Unbounded if
    the graph has a cycle.
    """
    G = as_graph(G)
    A = unary.one[bool](G._A).new(name="transitive_reduction")
    if topological_generations(G).nvals < len(G):
        raise Unbounded("The graph has a cycle.")
    if A.nrows**2 <= _PAIRS:
        longer = any_pair[bool](A @ _reached_by_bits(A)).new(mask=A.S, **axb_options(A.S))
        return G.subgraph_of(A.dup(mask=~longer.S), weight=None)
    # Hold what is reached for a block of nodes at a time. An edge to the next generation always
    # stays, as a longer path would pass through a generation between, and so does an only edge.
    generation = topological_generations(G).to_dense()
    rows, cols, _ = A.to_coo(values=False)
    skips = generation[cols] - generation[rows] > 1
    several = G.get_property("row_degrees+").to_dense(fill_value=0) > 1
    for block in _blocks(np.unique(rows[skips & several[rows]]), A.nrows):
        E = A[block, :].new()
        rows, cols, _ = _walk(A, any_pair[bool](E @ A).new()).dup(mask=E.S).to_coo(values=False)
        longer = Matrix.from_coo(block[rows], cols, True, nrows=A.nrows, ncols=A.ncols)
        A = A.dup(mask=~longer.S)
    return G.subgraph_of(A, weight=None)


def _with_diagonal(R, ids):
    return binary.any(R | Vector.from_coo(ids, True, size=R.nrows).diag()).new()


def _blocks(nodes, n):
    size = max(1, _PAIRS // max(n, 1))
    return [nodes[i : i + size] for i in range(0, len(nodes), size)]


def _reached(A):
    """The nodes that paths of one edge or more lead to from each node of an acyclic graph."""
    A = unary.one[bool](A).new()
    if A.nvals == 0:
        return A
    if A.nrows**2 <= _PAIRS:
        return _reached_by_bits(A)
    blocks = _blocks(np.arange(A.nrows), A.nrows)
    return ss.concat([[_walk(A, A[block, :].new())] for block in blocks])


def _walk(A, R):
    """Each row of `R`, with all that paths lead to from its nodes, a round for each edge."""
    F = R
    while F.nvals:
        F = any_pair[bool](F @ A).new(mask=~R.S)
        R = binary.any(R | F).new()
    return R


def _reached_by_bits(A):
    """`_reached` with a bit for each pair of nodes, so the length of the paths does not matter."""
    n = A.nrows
    indptr, indices, _ = A.to_csr()
    indptr = indptr.tolist()
    ids = np.arange(n)
    # Each node's row starts with itself, for the nodes before it to take.
    bits = np.zeros((n, (n + 7) // 8), np.uint8)
    bits[ids, ids // 8] = 1 << (ids % 8)
    generation = topological_generations(DiGraph(A)).to_dense()
    for i in np.argsort(-generation).tolist():
        start, stop = indptr[i], indptr[i + 1]
        if start < stop:
            bits[i] |= np.bitwise_or.reduce(bits[indices[start:stop]], axis=0)
    reached = np.unpackbits(bits, axis=1, count=n, bitorder="little").view(bool)
    reached[ids, ids] = False
    return Matrix.from_dense(reached, missing_value=False)
