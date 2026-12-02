import numpy as np
from graphblas import Vector
from graphblas.semiring import plus_pair

from ._bfs import _bfs_plain

__all__ = [
    "Generations",
    "ancestors",
    "dag_longest_path_length",
    "descendants",
    "is_acyclic",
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

    def _python_rounds(self):
        """Python rounds from `current` while the frontier stays small; the number of rounds.

        One loop for every round, as `advance` would run them one call at a time: a path of n
        nodes is n rounds, and a call per round costs more than the round.
        """
        indptr, indices, indegree, out = self._lists
        back = max(_FEW_EDGES, self._n // 16)
        this = self.current
        count = 0
        while this and sum(map(out.__getitem__, this)) < back:
            count += 1
            self.peeled += len(this)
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
