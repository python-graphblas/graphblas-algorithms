import numpy as np
from graphblas import Vector
from graphblas.semiring import plus_pair

from ._bfs import _bfs_plain

__all__ = [
    "Generations",
    "ancestors",
    "dag_longest_path_length",
    "descendants",
    "generations",
    "is_acyclic",
    "longest_path",
    "longest_path_lengths",
]


def descendants(G, source):
    rv = _bfs_plain(G, source, name="descendants")
    index = G._key_to_id[source]
    del rv[index]
    return rv


def ancestors(G, source):
    rv = _bfs_plain(G, source, transpose=True, name="ancestors")
    index = G._key_to_id[source]
    del rv[index]
    return rv


# A round walks its frontier's out-edges. In Python that costs about 70 ns an edge; in GraphBLAS
# it costs a few ns an edge plus tens of microseconds for the calls, however small the frontier.
# So a round with fewer edges than this runs in Python, which keeps a path of n nodes (n rounds)
# as fast as NetworkX instead of a hundred times slower.
_FEW_EDGES = 512


class Generations:
    """Kahn's algorithm a generation at a time: peel every node whose in-edges are all walked.

    Iterating yields each generation's ids. The generations are NetworkX's as sets; the order
    within each is this peel's own. Once a generation is out, `current` holds the next and
    `residual()` the in-degrees not yet walked, the state NetworkX's loop has at that point. A
    self-loop keeps its node, which is on a cycle, from ever being peeled; `peeled < n` after
    the last generation means a cycle.

    A round with few edges runs in Python on the CSR arrays, a larger one in GraphBLAS as
    products of the frontier with the adjacency matrix, so each round costs its frontier's
    edges, not the graph.
    """

    def __init__(self, G):
        A = G._A
        n = A.nrows
        indptr, indices, _ = A.to_csr()
        self._A = A
        self._n = n
        self._indptr = indptr.astype(np.int64)
        self._indices = indices.astype(np.int64)
        self._out = np.diff(self._indptr)
        # The truth is this array in a GraphBLAS round, the Python lists in a Python round.
        self._indegree = np.bincount(self._indices, minlength=n).astype(np.int64)
        self._lists = None
        self._python = False
        self.peeled = 0
        self.current = np.flatnonzero(self._indegree == 0)

    def __iter__(self):
        while len(self.current):
            yield self.advance()

    def residual(self):
        """Each node's in-edges not yet walked, as an int64 array; zero once a node is peeled."""
        if self._python:
            return np.array(self._lists[2], np.int64)
        return self._indegree.copy()

    def advance(self):
        """Walk the out-edges of `current` and return it; `current` becomes the next generation."""
        this = self.current
        self.peeled += len(this)
        if self._python:
            edges = sum(map(self._lists[3].__getitem__, this))
            # Back to GraphBLAS only for a round big enough to pay for the switch, which copies
            # the in-degrees: then switching costs at most a few times the edges walked.
            if edges >= max(_FEW_EDGES, self._n // 16):
                self._indegree = np.array(self._lists[2], np.int64)
                self._python = False
                this = np.array(this, np.int64)
        elif int(self._out[this].sum()) < _FEW_EDGES:
            if self._lists is None:
                self._lists = [self._indptr.tolist(), self._indices.tolist(), None, None]
                self._lists[3] = self._out.tolist()
            self._lists[2] = self._indegree.tolist()
            self._python = True
            this = this.tolist()
        self.current = self._python_round(this) if self._python else self._graphblas_round(this)
        return this

    def run(self):
        """Peel to the end and return the number of generations, without stopping at each."""
        count = 0
        while len(self.current):
            self.advance()
            count += 1
            if self._python:
                count += self._python_rounds()
        return count

    def _python_rounds(self, walked=None):
        """Python rounds from `current` while the frontier stays small; the number of rounds.

        One loop for every round, as `advance` would run them one call at a time: a path of n
        nodes is n rounds, and a call per round costs more than the round. Each round's list
        is appended to `walked` when it is given.
        """
        indptr, indices, indegree, out = self._lists
        back = max(_FEW_EDGES, self._n // 16)
        this = self.current
        count = 0
        while this and sum(map(out.__getitem__, this)) < back:
            count += 1
            self.peeled += len(this)
            if walked is not None:
                walked.append(this)
            nxt = []
            for u in this:
                for v in indices[indptr[u] : indptr[u + 1]]:
                    left = indegree[v] - 1
                    indegree[v] = left
                    if not left:
                        nxt.append(v)
            this = nxt
        self.current = this
        return count

    def _python_round(self, this):
        indptr, indices, indegree, _out = self._lists
        nxt = []
        for u in this:
            for v in indices[indptr[u] : indptr[u + 1]]:
                left = indegree[v] - 1
                indegree[v] = left
                if not left:
                    nxt.append(v)
        return nxt

    def _graphblas_round(self, this):
        frontier = Vector.from_coo(this, True, size=self._n, dtype=bool)
        ids, walked = plus_pair[np.int64](frontier @ self._A).new(name="walked").to_coo()
        ids = ids.astype(np.int64)
        indegree = self._indegree
        indegree[ids] -= walked
        return ids[indegree[ids] == 0]


def is_acyclic(G):
    """Whether this directed graph has no cycle; a self-loop is a cycle.

    Kahn's peeling; as many rounds as the longest path, so the answer is cached on the graph.
    """
    cache = G._cache
    if (cached := cache.get("is_acyclic")) is not None:
        return cached
    peel = Generations(G)
    peel.run()
    cache["is_acyclic"] = rv = peel.peeled == len(G)
    return rv


def dag_longest_path_length(G):
    """The number of edges on a longest path, unweighted, or None if there is a cycle.

    A node's generation is the number of edges on the longest path that ends at it.
    """
    peel = Generations(G)
    count = peel.run()
    if peel.peeled < len(G):
        return None
    return max(count - 1, 0)


def generations(G):
    """Every generation's ids, first to last, or None if `G` has a cycle.

    A generation is an array, or a list where it was walked in Python. The answer to
    `is_acyclic` is cached on the way.
    """
    peel = Generations(G)
    rv = []
    while len(peel.current):
        rv.append(peel.advance())
        if peel._python:
            peel._python_rounds(rv)
    G._cache["is_acyclic"] = acyclic = peel.peeled == len(G)
    return rv if acyclic else None


def longest_path_lengths(G, generations, np_type, uniform=None):
    """Each node's length in NetworkX's `dag_longest_path`, and `G`'s in-edges it was found from.

    NetworkX gives a node the heaviest of its predecessors' lengths plus the edge's weight, or
    0 when it has no predecessor or that is negative: the path starts there. A node's
    predecessors are all in earlier generations, so each generation takes the most of its
    in-edges' sums at once. The weights are `G`'s values as `np_type` (int64 or float64), or
    `uniform` on every edge. The value, never the order, of a sum is NetworkX's: each is one
    addition of two numbers it also adds, and the most of equal numbers is that number.

    A generation with few in-edges runs in Python on lists, as `Generations` walks its small
    rounds, so a deep graph costs a few hundred nanoseconds a node, not a NumPy call or more.
    Returns the lengths and the in-edges (`indptr`, `sources`, `weights`, by target).
    """
    A = G._A
    n = A.nrows
    indptr, sources, weights = A.to_csc()
    indptr = indptr.astype(np.int64)
    sources = sources.astype(np.int64)
    if uniform is None:
        weights = weights.astype(np_type)
    else:
        weights = np.full(len(sources), uniform, np_type)
    indegree = np.diff(indptr)
    dist = np.zeros(n, np_type)
    zero = np_type(0).item()
    back = max(_FEW_EDGES, n // 16)
    lists = d = None
    python = False
    for this in generations[1:]:  # the first are the sources, of length 0
        if python:
            if not isinstance(this, list):
                this = this.tolist()
            edges = sum(map(lists[3].__getitem__, this))
            if edges >= back:
                dist = np.array(d, np_type)
                python = False
                this = np.array(this, np.int64)
        else:
            this = np.asarray(this, np.int64)
            edges = int(indegree[this].sum())
            if edges < _FEW_EDGES:
                if lists is None:
                    lists = (indptr.tolist(), sources.tolist(), weights.tolist(), indegree.tolist())
                d = dist.tolist()
                python = True
                this = this.tolist()
        if python:
            ptr, src, wts, _ = lists
            for v in this:
                a, b = ptr[v], ptr[v + 1]
                if b - a == 1:  # most nodes of a deep graph: no list to build
                    best = d[src[a]] + wts[a]
                else:
                    best = max([d[u] + w for u, w in zip(src[a:b], wts[a:b], strict=True)])
                d[v] = best if best >= 0 else zero
        else:
            # Every node after the first generation has an in-edge, so no segment is empty.
            counts = indegree[this]
            offsets = np.cumsum(counts) - counts
            at = np.arange(edges) + np.repeat(indptr[this] - offsets, counts)
            best = np.maximum.reduceat(dist[sources[at]] + weights[at], offsets)
            best[best < 0] = 0
            dist[this] = best
    if python:
        dist = np.array(d, np_type)
    return dist, (indptr, sources, weights)


def longest_path(dist, in_edges):
    """The ids of a longest path, first to last, from `longest_path_lengths`'s answer.

    It ends at the first node of the greatest length and steps back along an in-edge whose sum
    is the node's length, until a node of length 0, where it starts. Its weights then add up,
    in order, to the greatest length; where several paths do, which one is this backend's own.
    """
    end = int(np.argmax(dist))
    if not dist[end]:
        return [end]
    indptr, sources, weights = in_edges
    targets = np.repeat(np.arange(len(dist)), np.diff(indptr))
    length = dist[targets]
    tight = (dist[sources] + weights == length) & (length != 0)
    pred = np.full(len(dist), -1, np.int64)
    pred[targets[tight]] = sources[tight]
    path = [end]
    v = end
    while dist[v]:
        v = int(pred[v])
        path.append(v)
    path.reverse()
    return path
