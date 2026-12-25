"""The factors of a graph's Laplacian, by an order of the nodes in which they are small.

They are small for trees, long and thin graphs, grids and roads, where methods that go from node to
node take many steps. In others they may have most of the entries of a dense matrix, and for a dense
matrix there is `take_out_nodes`.
"""

from functools import cached_property
from math import inf

import numpy as np
from scipy.sparse import csr_array, diags_array
from scipy.sparse.csgraph import reverse_cuthill_mckee
from scipy.sparse.linalg import splu

# The largest factorization: about 1.5 GB and 5 seconds.
_MOST_FILL, _MOST_WORK = 6e7, 3e10
_SMALL_PART = 100  # nodes that are not worth another cut
_FRONT = 0.5  # the most separating nodes for each on the smaller side of a cut
_MANY = 1000  # neighbors
_MOST_ROUNDS = 40  # of cutting each part; good cuts take a million nodes apart in about 20
_BLOCK = 64  # nodes to take out of a dense matrix before the rest of it is updated


class Factors:
    """The factors of `diags_array(diagonal) - S`, for `solve` after `make`.

    `S` is a symmetric CSR array, and the matrix must be positive definite. Rounding can keep it
    from that. Set `failed` if the solutions turn out to be no good.
    """

    def __init__(self, S, diagonal):
        self.S = S
        self.diagonal = diagonal
        self._tried = 0  # up to how much work `dissect` has looked for an order
        self._made = None
        self.failed = False

    @cached_property
    def _start(self):
        return start(self.S)

    @cached_property
    def _order(self):
        """The best order so far, with its bounds on the entries and the work."""
        return by_rows(*self._start)

    def take_less(self, time, solutions):
        """Whether to solve so often, and first to make them if need be, takes less than `time`.

        That is a number of floating point operations. It is False if the factors would take too
        much time or memory, or have failed.
        """
        n = len(self.diagonal)
        # To look for an order takes time too, here and below
        too_early = "_order" not in vars(self) and time < 2000 * n + 1000 * self.S.nnz + 5e6
        if self.failed or too_early:
            return False
        _order, fill, work = self._order
        if self._made is not None:
            return 6 * solutions * (fill + n) < time
        # `dissect` makes the work less by 0.02 to 0.1 times the root of the number of nodes, in
        # grids of two and three dimensions, roads and random graphs alike. In long and thin graphs
        # it is that share of the typical front.
        _leaves, _hubs, nodes, *_ = self._start
        size = max(len(nodes), 1)
        less = work / max(1, 0.04 * min(size, work / size) ** 0.5)
        look = 1000 * max(5 * n, self.S.nnz) + 5e6
        expected = look + 2 * less + 6 * solutions * ((size * less) ** 0.5 + n)
        most_work = min(time / 2, _MOST_WORK / 2, work)
        is_better = expected < min(time, 2 * work + 6 * solutions * (fill + n))
        if is_better and less < _MOST_WORK and most_work > 2 * self._tried:
            self._tried = most_work
            found = dissect(*self._start, most_work)
            if found is not None:
                self._order = _order, fill, work = found
                self._tried = inf
        fits = fill <= _MOST_FILL and 2 * work <= _MOST_WORK
        return fits and 2 * work + 6 * solutions * (fill + n) < time

    def make(self):
        """Make them if they are not made yet, and return whether that went well."""
        if self._made is None:
            self._made = factorize(diags_array(self.diagonal) - self.S, self._order[0])
            self.failed = self._made is None
        return not self.failed

    def solve(self, b):
        return self._made(b)


def factorize(H, order):
    """A function that solves `H @ x = b` for `x` by the factors of the SciPy array `H`, or None.

    To keep them small, the pivots are those of the order, and not the largest. That loses digits
    if the matrix is not positive definite.
    """
    H = H.tocsr()[order][:, order].tocsc()
    options = {"SymmetricMode": True}
    try:
        factors = splu(H, permc_spec="NATURAL", diag_pivot_thresh=0, options=options)
    except (RuntimeError, MemoryError):  # a pivot is 0, or there is too little memory
        return None

    def solve(b):
        x = np.empty(b.shape)
        x[order] = factors.solve(b[order])
        return x

    return solve


def order_that_fits(S):
    """An order of the nodes for factors that do not take too much time or memory, or None."""
    first = start(S)
    order, fill, work = by_rows(*first)
    if (found := dissect(*first, min(work, _MOST_WORK / 2))) is not None:
        order, fill, work = found
    return order if fill <= _MOST_FILL and 2 * work <= _MOST_WORK else None


def start(S):
    """What `by_rows` and `dissect` need of the matrix with the pattern of the symmetric CSR `S`.

    The leaves, the hubs, the other nodes, the edges between those by their place in that list, and
    `_fronts`.
    """
    n = S.shape[0]
    leaves, degree = find_leaves(S)
    hubs = find_hubs(degree)
    stays = np.ones(n, bool)
    if len(hubs) > 0:  # there may be more leaves without them
        stays[hubs] = False
        others = np.flatnonzero(stays)
        leaves = others[find_leaves(S[others][:, others])[0]]
    stays[leaves] = False
    rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(S.indptr))
    _new, rows, cols = _part(stays, rows, S.indices)
    nodes = np.flatnonzero(stays)
    return leaves, hubs, nodes, rows, cols, _fronts(rows, cols, len(nodes))


def by_rows(leaves, hubs, nodes, _rows, _cols, fronts):
    """`(order, fill, work)`: leaves first, the order of Cuthill and McKee, reversed, and hubs last.

    There are at most `fill` entries in each factor, and `work` is a bound on the sum of the squares
    of how many are in each column.
    """
    ids, _place, _first, front = fronts
    column = front[1:] + 1.0 + len(hubs)
    fill, work = _ends(leaves, hubs)
    return np.r_[leaves, nodes[ids], hubs], fill + column.sum(), work + (column**2).sum()


def _ends(leaves, hubs):
    """The entries and the work in the columns of the leaves and the hubs, if each has all hubs."""
    num = len(hubs)
    column = np.r_[np.full(len(leaves), 2.0 + num), 1.0 : num + 1]
    return column.sum(), (column**2).sum()


def dissect(leaves, hubs, nodes, rows, cols, fronts, most_work):
    """As `by_rows`, for an order that takes less work in large graphs, or None.

    It is None if the work would be more than `most_work`, or if it looks like that after a small
    part of the search.

    By nested dissection (George, 1973): some nodes separate the others into two parts, and so on
    in each part. Those that separate come last, so a column has no entry in any other part.
    """
    n = len(leaves) + len(nodes) + len(hubs)
    order, end = np.empty(n, int), n - len(hubs)  # to fill from the back
    order[: len(leaves)] = leaves
    order[end:] = hubs
    fill, work = _ends(leaves, hubs)
    inside, outside = np.empty((2, 0), int)  # the edges from `nodes` to nodes with a place
    rounds = 0
    while len(nodes) > 0:
        rounds += 1
        k = len(nodes)
        ids, place, first, front = fronts
        here = np.arange(k, dtype=np.int32)
        column = front[1:] + 1.0
        front = front[:-1]
        starts = np.flatnonzero(front == 0)
        part = np.cumsum(front == 0) - 1
        sizes = np.diff(starts, append=k)
        # The nodes with a place that have an edge to a part may be in all of its columns
        pairs = np.unique(part[place[inside]] * n + outside)
        border = np.bincount(pairs // n, minlength=len(starts)) + len(hubs)
        column += border[part]

        # Cut each part where the front is small for the nodes on the smaller side
        side = np.minimum(here - starts[part], (starts + sizes)[part] - here)
        large = sizes[part] > (_SMALL_PART if rounds < _MOST_ROUNDS else n)
        cost = np.where(large & (front < _FRONT * side), front / np.maximum(side, 1), np.inf)
        least = np.minimum.reduceat(cost, starts)
        cut = np.full(len(starts), -1)
        best = np.flatnonzero((cost == least[part]) & (cost < np.inf))
        cut[part[best]] = best
        cut = cut[part]
        finished = cut < 0
        separates = (here >= cut) & (first < cut) & ~finished
        num = np.bincount(part[separates], minlength=len(starts)).astype(float)
        fill += column[finished].sum() + (num * (num / 2 + 1 + border)).sum()
        work += (column[finished] ** 2).sum()
        work += (((num + 1 + border) ** 3 - (1.0 + border) ** 3) / 3).sum()
        # In grids of two and three dimensions and in roads, less than a tenth of the work is known
        # after the first round, a quarter after the second, and half after the third.
        if work * max(1, 10 / rounds**1.5) > most_work:
            return None
        for done in (separates, finished):
            done = nodes[ids[done]]
            order[end - len(done) : end] = done
            end -= len(done)

        stays, separates = ~(separates | finished)[place], separates[place]
        known, found = stays[inside], stays[rows] & separates[cols]
        outside = np.r_[outside[known], nodes[cols[found]]]
        inside = np.r_[inside[known], rows[found]]
        new, rows, cols = _part(stays, rows, cols)
        inside, nodes = new[inside], nodes[stays]
        fronts = _fronts(rows, cols, len(nodes))
    return order, fill, work


def _fronts(rows, cols, n):
    """The order of Cuthill and McKee, reversed, for these edges in the order of their rows.

    Returns the nodes in that order, the place of each, and by place: that of the first neighbor,
    and the front. That is the nodes from there on that have a neighbor before. They separate the
    two sides, and they are all that a column can have below the diagonal. In this order the
    neighbors of a node are near it, so there are few of them.
    """
    here = np.arange(n, dtype=np.int32)
    degree = np.bincount(rows, minlength=n)
    indptr = np.append(0, np.cumsum(degree)).astype(np.int32)
    ids = here
    if n > 0:
        T = csr_array((np.ones(len(rows), bool), cols, indptr), shape=(n, n))
        if degree.max() > _MANY:
            # SciPy sorts the neighbors of a node by degree. If they are not in that order already,
            # its time grows with the square of their number: some seconds for 200,000.
            ids = np.argsort(degree, kind="stable")
            T = T[ids][:, ids]
            T.sort_indices()
        ids = ids[reverse_cuthill_mckee(T, symmetric_mode=True)]
    place = np.empty(n, np.int32)
    place[ids] = here
    first = place.copy()
    some = np.flatnonzero(degree)
    first[some] = np.minimum(first[some], np.minimum.reduceat(place[cols], indptr[some]))
    first = first[ids]
    front = np.append(0, np.cumsum(np.bincount(first, minlength=n))) - np.arange(n + 1)
    return ids, place, first, front


def _part(stays, rows, cols):
    """New numbers for the nodes that stay, and the edges among them, in the same order."""
    new = np.cumsum(stays, dtype=np.int32) - 1
    among = stays[rows] & stays[cols]
    return new, new[rows[among]], new[cols[among]]


def find_hubs(degree):
    """The few nodes with so many neighbors that they are better last.

    Then each column has one entry more for each of them. Elsewhere in the order of Cuthill and
    McKee, most of a hub's neighbors would be in the front together, if they are all over the graph.
    If they are in one part of it, the hub is as well there, and there may be many such parts. So
    each hub more must have more neighbors.
    """
    most = 4 * len(degree) ** 0.5
    ids = np.flatnonzero(degree > most)
    ids = ids[np.argsort(-degree[ids], kind="stable")]
    return ids[degree[ids] > most * np.arange(1, len(ids) + 1)]


def find_leaves(S):
    """The nodes with one neighbor, then those that have one without them, and so on.

    To eliminate them in this order adds no entry to a factor. Also returns how many neighbors the
    others have among themselves.
    """
    n = S.shape[0]
    degree = np.diff(S.indptr)
    rows = np.repeat(np.arange(n), degree)
    neighbors = np.bincount(rows, S.indices, minlength=n)  # the sum of their numbers
    leaves = np.flatnonzero(degree == 1)
    result = [leaves]
    while len(leaves) > 0 and len(result) < _MOST_ROUNDS:
        parents = neighbors[leaves].astype(int)
        degree[leaves] = 0
        np.subtract.at(degree, parents, 1)
        np.subtract.at(neighbors, parents, leaves)
        parents = np.unique(parents)
        leaves = parents[degree[parents] == 1]
        result.append(leaves)
    return np.concatenate(result), degree


@np.errstate(all="ignore")
def take_out_nodes(W):
    """Take one node after the other out of a graph, from the last to the second, all in place.

    `W[i, j]` is the weight from i to j in an array of floats, none of which is negative. What went
    by way of a node then goes past it, in the shares of its weights to the nodes that are left.
    Returns the sums of these weights as they were when each node was taken out, and 1 for the first
    node. `W[:k, k]` is left with the weights to node k at that time. If a sum is 0, no way leads
    from there to the first node, or its weight is too small for a float, and the sums before it are
    0 too. If each node leads to an earlier one, no sum is less than that weight.

    This is Gaussian elimination without a subtraction (Grassmann, Taksar and Heyman, 1985), so all
    numbers keep nearly all their digits, however small they are beside others.
    """
    n = len(W)
    sums = np.zeros(n)
    sums[:1] = 1
    for end in range(n, 1, -_BLOCK):
        start = max(end - _BLOCK, 1)
        for k in range(end - 1, start - 1, -1):
            sums[k] = W[k, :k].sum()
            if sums[k] == 0:
                return sums
            W[k, :k] /= sums[k]
            W[:k, start:k] += np.outer(W[:k, k], W[k, start:k])
            W[start:k, :start] += np.outer(W[start:k, k], W[k, :start])
        for rows in [slice(start // 2), slice(start // 2, start)]:  # all at once takes more memory
            W[rows, :start] += W[rows, start:end] @ W[start:end, :start]
    return sums
