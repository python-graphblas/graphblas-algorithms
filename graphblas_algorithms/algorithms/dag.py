import numpy as np
from graphblas import Vector, unary
from graphblas.semiring import max_plus, plus_pair
from scipy.sparse import csr_array
from scipy.sparse.csgraph import maximum_flow

from . import components
from ._bfs import walk
from ._helpers import as_directed_graph, as_graph, checked_sum_type, node_id
from .exceptions import GraphBlasAlgorithmException, PointlessConcept, Unbounded
from .flow import _check_edge_count, _numbers_by_place

__all__ = [
    "ancestors",
    "antichain_width",
    "dag_longest_path",
    "dag_longest_path_lengths",
    "descendants",
    "is_acyclic",
    "is_aperiodic",
    "topological_generations",
]


def descendants(G, source):
    """The nodes that can be reached from the node labeled `source`, itself left out.

    The result is a set: a Vector with True at each of them, and no entry elsewhere. The graph may
    have cycles. `distance_from` says how far away they are.
    """
    return _reached(as_graph(G), source, "out", "descendants")


def ancestors(G, source):
    """The nodes from which the node labeled `source` can be reached, itself left out.

    The result is a set: a Vector with True at each of them, and no entry elsewhere. The graph may
    have cycles. `distance_to` says how far away they are.
    """
    return _reached(as_graph(G), source, "in", "ancestors")


def _reached(G, source, direction, name):
    index = node_id(G, source, direction=direction)
    level, _ = walk(G, [index], direction=direction)
    del level[index]
    return unary.one[bool](level).new(name=name)


# A round of `_peel` with fewer edges than this runs in Python, where it costs less than the calls
# to GraphBLAS do. A path of n nodes takes n rounds.
_FEW_EDGES = 512


def _peel(G, dtype=None):
    """Kahn's algorithm: remove the nodes with no in-edge left, a generation at a time.

    Returns two arrays by row number. The first holds the generation each node goes in, from 0, or
    -1 for a node on a cycle or after one. The second, None unless `dtype` is given, holds the
    greatest sum of weights, in `dtype`, of a path that ends at each node, and 0 if all are less.
    """
    A = G.get_property("A")
    n = A.nrows
    generation = np.full(n, -1, np.int64)
    length = None if dtype is None else np.zeros(n, dtype.np_type)
    if n == 0:
        return generation, length
    waiting = G.get_property("column_degrees+").to_dense(fill_value=0)  # in-edges not yet walked
    out_degrees = G.get_property("row_degrees+").to_dense(fill_value=0)
    csr = None
    ids = np.flatnonzero(waiting == 0)
    depth = 0
    while len(ids):
        if out_degrees[ids].sum() < _FEW_EDGES:
            if csr is None:
                indptr, indices, weights = A.to_csr()
                csr = [memoryview(indptr), memoryview(indices), None]
                if length is not None:
                    csr[2] = memoryview(weights.astype(length.dtype))
            ids, depth = _peel_in_python(csr, ids, depth, generation, waiting, length)
            continue
        generation[ids] = depth
        depth += 1
        if length is not None:
            q = Vector.from_coo(ids, length[ids], size=n)
            heads, lengths = max_plus[dtype](q @ A).new().to_coo()
            length[heads] = np.fmax(length[heads], lengths)  # not NaN
        q = Vector.from_coo(ids, True, size=n)
        heads, walked = plus_pair[int](q @ A).new().to_coo()
        waiting[heads] -= walked
        ids = heads[waiting[heads] == 0]
    return generation, length


def _peel_in_python(csr, ids, depth, generation, waiting, length):
    """Take rounds of `_peel` while they have few edges; return the next round's ids and depth."""
    indptr, indices, weights = csr
    generation = memoryview(generation)
    waiting = memoryview(waiting)
    if length is not None:
        length = memoryview(length)
    ids = ids.tolist()
    edges = 0
    while ids and edges < _FEW_EDGES:
        edges = 0
        found = []
        for u in ids:
            generation[u] = depth
            start, stop = indptr[u], indptr[u + 1]
            if length is not None:
                base = length[u]
                for v, w in zip(indices[start:stop], weights[start:stop], strict=True):
                    if (total := base + w) > length[v]:
                        length[v] = total
            for v in indices[start:stop]:
                waiting[v] -= 1
                if not waiting[v]:
                    found.append(v)
                    edges += indptr[v + 1] - indptr[v]
        ids = found
        depth += 1
    return np.array(ids, np.int64), depth


def _by_generation(G):
    return Vector.from_dense(_peel(G)[0], missing_value=-1, name="topological_generations")


def topological_generations(G):
    """The generation of each node: the number of edges on the longest path that ends at it.

    Every edge goes from a lower generation to a higher one, so sorting the nodes by generation
    is a topological sort. A node on a cycle, or after one, has no entry.

    Examples
    --------
    An edge goes from a task to one that has to wait for it. Tasks of the same generation can be
    done at the same time. If fewer tasks come out than went in, some wait for each other:

    >>> import graphblas_algorithms as ga
    >>> first, then = ["plan", "plan", "walls", "pipes"], ["walls", "pipes", "paint", "paint"]
    >>> tasks = ga.DiGraph.from_edges(first, then)
    >>> tasks.vector_to_dict(ga.topological_generations(tasks))
    {'plan': 0, 'walls': 1, 'pipes': 1, 'paint': 2}
    """
    G = as_directed_graph(G)
    return G._cacheit("topological_generations", _by_generation, G).dup(
        name="topological_generations"
    )


def is_acyclic(G):
    """Whether this directed graph has no cycle; a self-loop is a cycle.

    For an undirected graph, call `is_forest`.
    """
    G = as_directed_graph(G)
    return G._cacheit("topological_generations", _by_generation, G).nvals == len(G)


def antichain_width(G):
    """The greatest number of nodes of a directed acyclic graph of which none can reach another.

    That is also the least number of paths that together pass through every node, if paths may share
    nodes. Without nodes it is 0. Raises Unbounded if the graph has a cycle.

    It needs memory for the edges only, not for all pairs of nodes that a path joins. The time can
    grow faster than the graph where paths are long.

    Examples
    --------
    An edge goes from a task to one that has to wait for it. How many people can work at the same
    time, at the most?

    >>> import graphblas_algorithms as ga
    >>> first, then = ["plan", "plan", "walls", "pipes"], ["walls", "pipes", "paint", "paint"]
    >>> tasks = ga.DiGraph.from_edges(first, then)
    >>> ga.antichain_width(tasks)
    2
    """
    G = as_directed_graph(G)
    if not is_acyclic(G):
        raise Unbounded("The graph has a cycle.")
    n = len(G)
    # By Dilworth's theorem the answer is how few paths can pass through all nodes. At first each
    # node is a path of its own. Then each unit of flow joins the end of one path to the start of
    # another: it leaves node i at i and enters node j at n + j, either of them once. In between it
    # may pass through other nodes, from n + i to i. Without that this would be a matching in the
    # transitive closure, which can have an edge for every pair of nodes.
    tails, heads, _ = G._A.to_coo(values=False)
    number = _numbers_by_place(tails, heads, n)
    tails, heads = number[tails], number[heads]
    out, into = np.arange(2 * n).reshape(2, n)
    source, target = np.full(n, 2 * n), np.full(n, 2 * n + 1)
    rows = np.concatenate([tails, into, source, into]).astype(np.int32)
    cols = np.concatenate([into[heads], out, out, target]).astype(np.int32)
    _check_edge_count(len(rows))
    capacities = np.ones(len(rows), np.int32)
    capacities[: len(tails) + n] = n  # as good as no limit
    network = csr_array((capacities, (rows, cols)), shape=(2 * n + 2, 2 * n + 2))
    return n - int(maximum_flow(network, 2 * n, 2 * n + 1).flow_value)


def dag_longest_path_lengths(G, *, weighted=True):
    """The greatest total weight of a path that ends at each node; 0 if none is above 0.

    A path may start anywhere, and a node alone is a path of weight 0. An edge whose weight is NaN
    is not used. Raises Unbounded if the graph has a cycle.

    `weighted=False` leaves out the weights, so each edge counts as 1.
    """
    G = as_directed_graph(G, weighted=weighted)
    generation, length = _peel(G, checked_sum_type(G, "path"))
    if (generation < 0).any():
        raise Unbounded("The graph has a cycle.")
    return Vector.from_dense(length, name="dag_longest_path_lengths")


def dag_longest_path(G, ends=None, *, weighted=True):
    """The labels of the nodes on a path of greatest total weight, which may be a single node.

    The path ends at one of `ends`, a list of labels or a Vector, or by default at any node. If
    several of them end such a path, the first one is taken. Raises Unbounded if the graph has a
    cycle.

    `weighted=False` leaves out the weights, so each edge counts as 1.
    """
    G = as_directed_graph(G, weighted=weighted)
    length = dag_longest_path_lengths(G, weighted=True).to_dense()
    if len(length) == 0:
        return []
    tails, heads, weights = G._A.to_coo()
    weights = weights.astype(length.dtype)  # NumPy adds int64 and uint64 as floats
    to_head = length[heads]
    # The edges that end a greatest path to their head. Any one of them per node will do.
    with np.errstate(invalid="ignore", over="ignore"):  # weights of inf, or near it
        last = (to_head > 0) & (length[tails] + weights == to_head)
    before = np.full(len(length), -1, np.int64)
    before[heads[last]] = tails[last]
    before = memoryview(before)
    ids = np.arange(len(length)) if ends is None else G.list_to_ids(ends)
    i = int(ids[length[ids].argmax()])
    path = []
    while i >= 0:
        path.append(i)
        i = before[i]
    return G.list_to_keys(reversed(path))


def is_aperiodic(G):
    """Whether no number above 1 divides the length of every cycle of a strongly connected graph.

    Raises PointlessConcept if there are no nodes, and GraphBlasAlgorithmException if the graph is
    not strongly connected.
    """
    G = as_directed_graph(G)
    if len(G) == 0:
        raise PointlessConcept("Graph has no nodes.")
    if not components.is_strongly_connected(G):
        raise GraphBlasAlgorithmException("Graph is not strongly connected.")
    # All walks between two nodes have the same length modulo the period. So the period is what
    # divides, for every edge, the difference between a walk along it and the shortest one.
    level = walk(G, [0])[0].to_dense()
    rows, cols, _ = G._A.to_coo(values=False)
    period = np.gcd.reduce(level[rows] + 1 - level[cols])  # 0 for a node with no cycle
    return period.item() == 1
