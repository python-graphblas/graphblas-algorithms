import math
from itertools import pairwise

import graphblas as gb
import numpy as np
from graphblas import Matrix, Vector, binary, select, ss, unary
from graphblas.semiring import any_pair, plus_first, plus_second

from graphblas_algorithms.classes import DiGraph

from ._chunks import _memory, check_memory, split_by_cost
from ._helpers import as_directed_graph, as_graph
from .components import _labels
from .components.strongly_connected import condensation
from .dag import topological_generations
from .exceptions import Unbounded

__all__ = ["transitive_closure", "transitive_reduction"]

# The pairs of nodes in a block of rows. `_walk_by_bits` takes a byte for each at its peak, and what
# it returns can take 8.
_PAIRS = 2**27
# The nanoseconds that the calls of a round of `_walk` take
_CALLS = 2**17


def transitive_closure(G, *, reflexive=False):
    """The graph with an edge from each node to every node that a path leads to, without weights.

    In a directed graph, an edge goes from i to j when a path of one edge or more does, and so from
    i to i when i is on a cycle. In an undirected graph, an edge joins i and j when they are
    different nodes that a path joins. With `reflexive`, every node has an edge to itself too.

    The result can have an edge for every pair of nodes, so this is for small graphs. Raises
    MemoryError if it is sure not to fit in memory.
    """
    G = as_graph(G)
    n = len(G)
    if not G.is_directed():
        labels = _labels.weak_labels(G)
        sizes = np.bincount(labels, minlength=n)
        _check_size(n, sizes @ sizes)
        S = Matrix.from_coo(np.arange(n), labels, True, nrows=n, ncols=n)
        R = select.offdiag(any_pair[bool](S @ S.T)).new()
    else:
        # Nodes of one strongly connected component reach the same nodes.
        C, component = condensation(G)
        component = component.to_dense()
        sizes = np.bincount(component, minlength=len(C))
        if n * n > _memory():
            # At least as many nodes lead to a node as there are generations before it.
            _check_size(n, sizes @ (sizes + topological_generations(C).to_dense()))
        R = _reached(C)
        if len(C) < n:
            R = _with_diagonal(R, np.flatnonzero(sizes > 1))
            into = plus_first[int](Vector.from_dense(sizes) @ R).new().to_dense(fill_value=0)
            _check_size(n, into @ sizes)
            if gb.backend == "suitesparse":
                # The result is stored as `R` is. For many entries a bitmap is ten times as fast.
                # For few it would waste a byte for each pair of nodes.
                dense = into @ sizes > n * n / 8
                R.ss.config["sparsity_control"] = {"bitmap", "full"} if dense else "sparse"
            R = R[component, component].new()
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
    G = as_directed_graph(G)
    A = unary.one[bool](G._A).new(name="transitive_reduction")
    if topological_generations(G).nvals < len(G):
        raise Unbounded("The graph has a cycle.")
    # An edge to the next generation always stays, as a longer path would pass through a generation
    # between, and so does an only edge.
    n = len(G)
    generation = topological_generations(G).to_dense()
    rows, cols, _ = A.to_coo(values=False)
    skips = generation[cols] - generation[rows] > 1
    several = G.get_property("row_degrees+").to_dense(fill_value=0) > 1
    nodes = np.unique(rows[skips & several[rows]])
    if len(nodes) == 0:
        return G.subgraph_of(A, weight=None)
    # What paths of two edges or more lead to
    E = A[nodes, :].new()
    R = _walk(G, E, Matrix(bool, *E.shape), min(len(nodes) * n, _PAIRS))
    if R is not None:
        parts = [(nodes, R)]
    else:
        parts = (
            (block, _follow(G, any_pair[bool](A[block, :] @ A).new()))
            for block in _blocks(nodes, n)
        )
    for block, R in parts:
        rows, cols, _ = R.dup(mask=A[block, :].new().S).to_coo(values=False)
        longer = Matrix.from_coo(block[rows], cols, True, nrows=n, ncols=n)
        A = A.dup(mask=~longer.S)
    return G.subgraph_of(A, weight=None)


def _check_size(n, nvals):
    check_memory("transitive_closure", n, int(nvals), entry_bytes=1)  # a bitmap


def _with_diagonal(R, ids):
    if len(ids) == 0:
        return R
    return binary.any(R | Vector.from_coo(ids, True, size=R.nrows).diag()).new()


def _blocks(nodes, n):
    size = max(1, _PAIRS // max(n, 1))
    return [nodes[i : i + size] for i in range(0, len(nodes), size)]


def _reached(G):
    """The nodes that paths of one edge or more lead to from each node of an acyclic graph."""
    A = unary.one[bool](G._A).new()
    n = A.nrows
    if n * n <= _PAIRS:
        return _follow(G, A)
    labels = _labels.weak_labels(G)
    sizes = np.bincount(labels)
    apart = 8 * (sizes @ sizes) < n * n
    if (R := _walk(G, A, A, n * (math.isqrt(_PAIRS) if apart else n))) is not None:
        return R
    if apart:
        return _reached_by_component(A, labels, sizes[sizes > 0])
    return ss.concat([[_follow(G, A[block, :].new())] for block in _blocks(np.arange(n), n)])


def _reached_by_component(A, labels, sizes):
    """`_reached`, for some of the weak components at a time, as no path goes between them."""
    order = np.argsort(labels, kind="stable")
    ends = np.r_[0, np.cumsum(sizes)]
    parts = []
    for start, stop in split_by_cost(sizes, math.isqrt(_PAIRS)):
        ids = order[ends[start] : ends[stop]]
        R = _reached(DiGraph(A[ids, ids].new()))
        to_ids = Matrix.from_coo(np.arange(len(ids)), ids, True, ncols=A.ncols)
        parts.append([any_pair[bool](R @ to_ids).new()])
    return ss.concat(parts)[np.argsort(order), :].new()


def _follow(G, R):
    """Each row of `R`, with all that paths lead to from its nodes in an acyclic graph."""
    found = _walk(G, R, R, R.nrows * R.ncols)
    return _walk_by_bits(G, R) if found is None else found


def _walk(G, F, R, pairs):
    """Each row of `R`, with all that paths of one edge or more lead to from the nodes in `F`.

    Or None, if that takes longer than bits do for so many `pairs` of nodes, or takes much memory.
    Where paths are short this is much quicker than bits, but each round reads all of `R`, so long
    paths take long. To try it first costs at most about as much as the bits do.
    """
    degrees = Vector.from_dense(G.get_property("row_degrees+").to_dense(fill_value=0))
    # In nanoseconds, roughly. Bits take a half for each pair of nodes, and 100 for each node. A
    # round takes one for each entry of `R`, 8 for each edge that it follows, and its calls.
    left = pairs // 2 + 100 * R.ncols
    while F.nvals:
        edges = plus_second[int](F @ degrees).new().reduce().get(0)
        left -= _CALLS + R.nvals + 8 * edges
        if left < 0 or R.nvals + edges > _PAIRS // 4:
            return None
        F = any_pair[bool](F @ G._A).new(mask=~R.S)
        R = binary.any(R | F).new()
    return R


def _walk_by_bits(G, R):
    """`_follow` with a bit for each row at each node, which goes along each edge once."""
    k, n = R.shape
    generation = topological_generations(G).to_dense()
    order = np.argsort(generation, kind="stable")
    order = order[np.count_nonzero(generation == 0) :]  # no edge leads to the others
    starts, tails, _ = G._A[:, order].new().to_csc()
    starts = starts.astype(np.int64)
    # A step is for nodes of one generation, with few enough edges for a copy of the tails' bits.
    changes = np.diff(generation[order]) | np.diff(starts[:-1] // (8 * n))
    steps = np.r_[0, np.flatnonzero(changes) + 1, len(order)]
    edges = starts[steps].tolist()
    words = np.zeros((n, -(-k // 64)), np.uint64)
    octets = words.view(np.uint8)
    rows, nodes, _ = R.to_coo(values=False)
    np.bitwise_or.at(octets, (nodes, rows // 8), (1 << (rows % 8)).astype(np.uint8))
    for (lo, hi), (start, stop) in zip(pairwise(steps.tolist()), pairwise(edges), strict=True):
        bits = words[tails[start:stop]]
        if hi - lo == 1:
            words[order[lo]] |= np.bitwise_or.reduce(bits, axis=0) if len(bits) > 1 else bits[0]
        else:
            words[order[lo:hi]] |= np.bitwise_or.reduceat(bits, starts[lo:hi] - start, axis=0)
    # `unpackbits` on this axis gives an array by column, and to turn that takes much longer.
    octets = np.ascontiguousarray(octets.T)
    reached = np.empty((len(octets), 8, n), bool)
    for i in range(8):
        np.not_equal(octets & (1 << i), 0, out=reached[:, i])
    return Matrix.from_dense(reached.reshape(-1, n)[:k], missing_value=False)
