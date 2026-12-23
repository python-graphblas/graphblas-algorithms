from itertools import pairwise

import graphblas as gb
import numpy as np
from graphblas import Matrix, Vector, binary, replace, select
from graphblas.semiring import any_pair, any_second, max_first

from ._bfs import walk, walk_each
from ._helpers import as_directed_graph, as_graph, axb_options, rows_of_pairs
from .dag import _peel
from .exceptions import Unbounded
from .shortest_paths._distance_batches import reverse
from .traversal.depth_first_search import _walk_all

__all__ = ["lowest_common_ancestor", "lowest_common_ancestors"]

# How many answers `rows` of a graph finds at a time
_BATCH = 2**22


def lowest_common_ancestor(G, node1, node2, default=None):
    """A common ancestor of `node1` and `node2` with no path to any other common ancestor of theirs.

    Nodes are given and returned as labels. A node is an ancestor of itself, so the answer can be
    `node1` or `node2`. If several nodes qualify it is the first of them in row order, and if there
    is no common ancestor, `default`. The graph should have no cycles: this raises Unbounded if they
    leave no node that qualifies, and a node with a self-loop never does.
    """
    G = as_graph(G)
    common_ancestors, other_ancestors = (
        walk(G, [G._key_to_id[node]], direction="in")[0] for node in (node1, node2)
    )
    common_ancestors << binary.pair(common_ancestors & other_ancestors)
    if common_ancestors.nvals == 0:
        return default
    # Take one BFS step along predecessors. The lowest common ancestor is one we don't visit.
    # An alternative strategy would be to walk along successors until there are no more.
    AT = G.get_property("AT")
    options = axb_options(common_ancestors.S)
    other_ancestors(common_ancestors.S, replace, **options) << any_pair[bool](common_ancestors @ AT)
    common_ancestors(~other_ancestors.S, replace) << common_ancestors
    if common_ancestors.nvals == 0:
        raise Unbounded("No common ancestor is the lowest: the graph has a cycle.")
    index = common_ancestors.to_coo(values=False)[0][0]
    return G.id_to_key[index]


def lowest_common_ancestors(G, u=None, v=None):
    """`lowest_common_ancestor` of many pairs of nodes at once, or of every pair.

    A node is an ancestor of itself. If several common ancestors of a pair have no path to another,
    the answer is any of them.

    Every pair is for small graphs. For a large one, give `u` and `v`.

    Parameters
    ----------
    G : DiGraph or Matrix
        Without cycles; Unbounded is raised if there is one.
    u, v : list or array of labels, optional
        The two nodes of each pair. One label is paired with each node of a list, or of a Vector in
        row order. For a single pair, `lowest_common_ancestor` gives the label at once.

    Returns
    -------
    Vector or Matrix
        A Vector with the answer for each pair, as a row number, and no entry where the nodes have
        no common ancestor: `G.list_to_keys(rows)` gives the labels. Without `u` and `v`, a Matrix
        with a row and a column for each node. For 10,000 nodes it takes a gigabyte or two and a
        few seconds, but minutes if the graph is as deep as a version history and no tree.

    Examples
    --------
    >>> import graphblas_algorithms as ga
    >>> parents = ["animal", "animal", "mammal", "mammal"]
    >>> G = ga.DiGraph.from_edges(parents, ["bird", "mammal", "cat", "dog"])
    >>> rows = ga.lowest_common_ancestors(G, ["cat", "cat"], ["dog", "bird"])
    >>> G.list_to_keys(rows.to_dense())
    ['mammal', 'animal']
    """
    G = as_directed_graph(G)
    if (u is None) != (v is None):
        raise TypeError("Give both `u` and `v`, or neither for every pair")
    if u is None:
        C = common_ancestor_finder(G).matrix()
        C.name = "lowest_common_ancestors"
        return C
    pairs = np.broadcast_arrays(*map(np.atleast_1d, rows_of_pairs(G, u, v)))
    found = common_ancestor_finder(G).pairs(*pairs)
    return Vector.from_dense(found, missing_value=-1, name="lowest_common_ancestors")


def common_ancestor_finder(G):
    """What finds the lowest common ancestors in `G`, by row number. Raises if `G` has a cycle.

    `pairs(u, v)` returns an array with the answer for each pair, or -1. `rows()` yields `(u, v,
    answer)`, three arrays, until every pair that has an answer was there once. `matrix()` returns
    all answers, at `[u, v]` and at `[v, u]`.
    """
    generation = _generations(G)
    if G.get_property("column_degrees+").to_dense(fill_value=0).max(initial=0) <= 1:
        return _InForest(G, generation)
    return _InDag(G, generation)


def _generations(G):
    generation, _ = _peel(G)
    if (generation < 0).any():
        raise Unbounded("The graph has a cycle.")
    return generation


class _InForest:
    """Trees, where each node has one parent at most.

    Take a depth-first order, two nodes in it, and all that come after the first up to the second.
    The parent of the least deep of these is the answer. If that one is a root, the two nodes are in
    different trees.
    """

    def __init__(self, G, depth):
        n = len(G)
        self.order, parents = _walk_all(G, np.flatnonzero(depth == 0))
        self.place = np.empty(n, np.int64)
        self.place[self.order] = np.arange(n)
        self.keys = depth[self.order] * n + self.place[parents]  # the least has the least depth

    def _parents(self, keys):
        n = len(self.keys)
        return np.where(keys < n, -1, self.order[keys % max(n, 1)])

    def pairs(self, u, v):
        first, last = np.sort([self.place[u], self.place[v]], axis=0)
        rv = np.array(u, np.int64)  # the answer where both are the same node
        apart = np.flatnonzero(first < last)
        first, last = first[apart] + 1, last[apart]
        # Two runs of 2**k keys, which may overlap, cover the keys of a pair.
        k_of_pair = np.frexp(last - first + 1)[1] - 1
        least = np.empty(len(apart), np.int64)
        least_of_run = self.keys
        for k in range(k_of_pair.max(initial=-1) + 1):
            now = np.flatnonzero(k_of_pair == k)
            run = 2**k
            least[now] = np.minimum(least_of_run[first[now]], least_of_run[last[now] - run + 1])
            least_of_run = np.minimum(least_of_run[:-run], least_of_run[run:])
        rv[apart] = self._parents(least)
        return rv

    def _trees(self):
        """Where each tree starts and ends in the order."""
        n = len(self.keys)
        return pairwise([*np.flatnonzero(self.keys < n).tolist(), n])

    def _from_each(self, start, end):
        """Yield `(node, others, answers)` for a tree: `others` are the node and those after it."""
        for i in range(start, end):
            others = self.order[i:end]
            found = self._parents(np.minimum.accumulate(self.keys[i + 1 : end]))
            yield others[0], others, np.append(others[0], found)

    def rows(self):
        for tree in self._trees():
            for node, others, found in self._from_each(*tree):
                yield np.minimum(node, others), np.maximum(node, others), found

    def matrix(self):
        # The row of a node has an entry for each node of its tree.
        n = len(self.keys)
        size = np.empty(n, np.int64)
        for start, end in self._trees():
            size[self.order[start:end]] = end - start
        indptr = np.append(0, np.cumsum(size))
        cols = np.empty(indptr[-1], np.uint64)
        values = np.empty(indptr[-1], np.int64)
        place = np.empty(n, np.int64)  # in the row
        for start, end in self._trees():
            nodes = np.sort(self.order[start:end])
            place[nodes] = np.arange(end - start)
            for i in indptr[nodes].tolist():
                cols[i : i + len(nodes)] = nodes
            for node, others, found in self._from_each(start, end):
                values[indptr[node] + place[others]] = found
                values[indptr[others] + place[node]] = found
        return Matrix.ss.import_csr(
            nrows=n,
            ncols=n,
            indptr=indptr.astype(np.uint64),
            col_indices=cols,
            values=values,
            sorted_cols=True,
            take_ownership=True,
        )


class _InDag:
    """Any graph without cycles.

    Number the nodes in a topological order, so that every path leads to greater numbers. Then the
    common ancestor with the greatest number has no path to another one.
    """

    def __init__(self, G, generation):
        self.G = G
        self.order = np.argsort(generation, kind="stable")
        self.number = np.empty(len(G), np.int64)
        self.number[self.order] = np.arange(len(G))

    def _ancestors(self, ids=None):
        """For each of `ids`, or for every node, a row with the numbers of its ancestors."""
        level, _ = walk_each(reverse(self.G), ids)
        return any_second(level @ Vector.from_dense(self.number).diag()).new()

    def pairs(self, u, v):
        ids, index = np.unique(np.concatenate([u, v]), return_inverse=True)
        size = len(ids)
        distinct, index = np.unique(index[: len(u)] * size + index[len(u) :], return_inverse=True)
        rows, cols = np.divmod(distinct, max(size, 1))
        P = Matrix.from_coo(rows, cols, True, nrows=size, ncols=size, name="pairs")
        B = self._ancestors(ids.astype(np.uint64))
        C = Matrix(np.int64, size, size)
        C(P.S, **axb_options(P.S, "dot")) << max_first(B @ B.T)
        rows, cols, numbers = C.to_coo()
        found = np.full(len(distinct), -1)
        found[np.searchsorted(distinct, rows.astype(np.int64) * size + cols.astype(np.int64))] = (
            self.order[numbers]
        )
        return found[index]

    def blocks(self):
        """Yield `(start, C)`: `C[i, j]` is the answer for the nodes `start + i` and `j`."""
        n = len(self.G)
        B = self._ancestors()
        BT = B.T.new()
        size = max(1, _BATCH // max(n, 1))
        for start in range(0, n, size):
            C = max_first(B[start : start + size, :].new() @ BT).new()
            indptr, cols, numbers = C.to_csr()
            yield start, Matrix.from_csr(indptr, cols, self.order[numbers], ncols=n)

    def matrix(self):
        blocks = [[C] for _, C in self.blocks()]
        return gb.ss.concat(blocks) if blocks else Matrix(np.int64, 0, 0)

    def rows(self):
        for start, C in self.blocks():
            rows, cols, found = select.triu(C, start).new().to_coo()
            yield rows.astype(np.int64) + start, cols.astype(np.int64), found
