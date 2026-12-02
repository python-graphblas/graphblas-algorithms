"""Strongly connected components: trimming, one forward-backward pass, then min-label coloring.

The steps are those of Multistep (Slota, Rajamanickam and Madduri, IPDPS 2014). Trimming takes
the nodes that cannot be on a cycle, a round at a time. The forward-backward pass takes the
component of the node most likely to be in a giant one. The coloring, as LAGraph's
`LAGraph_scc` runs it (the Min-Label algorithm of Yan et al., VLDB 2014), takes the rest, many
components a round.

Each round costs a few GraphBLAS calls whatever it does, and a long chain of components (a
path) takes a round per link. Once the rounds stop paying for themselves, what is left goes to
Tarjan's sequential walk, which costs about what NetworkX's does.
"""

import numpy as np
from graphblas import Vector, binary, replace, select, unary
from graphblas.semiring import any_first, any_pair, any_second, min_first, plus_pair

from .._bfs import _adjacency, _bfs_plain, _visited
from ..exceptions import PointlessConcept
from . import _labels

__all__ = [
    "is_strongly_connected",
    "number_strongly_connected_components",
]


def is_strongly_connected(G):
    """Whether node 0 reaches every node and every node reaches it: two walks."""
    n = len(G)
    if n == 0:
        raise PointlessConcept("Connectivity is undefined for the null graph.")
    if n == 1:
        return True
    # A node without an edge out, or without one in, other than a self-loop is a component of
    # its own. The degrees are cached on the graph and cost one pass; a walk, a round a level.
    if G.get_property("row_degrees-").nvals < n or G.get_property("column_degrees-").nvals < n:
        return False
    if _bfs_plain(G, index=0).nvals < n:
        return False
    return _bfs_plain(G, index=0, transpose=True).nvals == n


def number_strongly_connected_components(G):
    return _labels.count_roots(component_labels(G))


def component_labels(G):
    """Each node's smallest id in its strongly connected component, as an int64 array."""
    n = len(G)
    labels = np.arange(n, dtype=np.int64)
    if n == 0:
        return labels
    trim = _Trim(G)
    budget = _Budget(n + trim.A.nvals)
    # Trimming that stops early leaves chains, on which coloring is slower still.
    chains_left = not trim.peel(trim.initial(), budget)
    if trim.done.nvals < n:
        try:
            ids = trim.forward_backward(budget)
        except _Wasteful:
            chains_left = True
        else:
            labels[ids] = ids[0]
            if not trim.peel(Vector.from_coo(ids, True, size=n), budget):
                chains_left = True
    if trim.done.nvals == n:
        return labels
    rest = Vector(bool, n)
    rest(~trim.done.S) << True
    rest_ids = rest.to_coo(values=False)[0].astype(np.int64)
    A = unary.one[bool](trim.A[rest_ids, rest_ids]).new(name="rest")
    # `rest_ids` ascends, so a component's smallest local id is its smallest id.
    labels[rest_ids] = rest_ids[_tarjan(A) if chains_left else _coloring(A, budget)]
    return labels


class _Wasteful(Exception):
    """A loop's rounds cost more than Tarjan's walk would for what they do."""


class _Budget:
    """What the rounds may spend before Tarjan's walk is the cheaper way on.

    A round pays a fixed cost in GraphBLAS calls, about what the walk pays for 64 nodes, and
    cheaply for the entries it touches. A loop stops after 32 rounds in a row that each touch
    fewer than 32 entries (a path takes a round a node), and every loop stops once the rounds
    together have cost about what the walk would for the whole graph (a label can fall a step a
    round, passing the same nodes again and again). A walk from one node may start thin and
    grow, as on a road network, and is let grow.
    """

    def __init__(self, size):
        self.left = size
        self.thin = 0  # this loop's rounds in a row that touched fewer than 32 entries

    def start(self):
        self.thin = 0

    def spend(self, touched):
        """Pay for a round that touched `touched` entries; False once the loop should stop."""
        self.left -= 64 + touched // 64
        self.thin = self.thin + 1 if touched < 32 else 0
        return self.thin < 32 and self.left >= 0


class _Trim:
    """The nodes whose components are known, and how many edges each other node has left.

    A node none of whose in-neighbors is left, or none of whose out-neighbors is, is its own
    component: the last edge of a path into it from another member of its component would come
    from a member, and no member is known yet.
    """

    def __init__(self, G):
        self.A = _adjacency(G)  # without self-loops, which join a node to no other
        self.AT = _adjacency(G, transpose=True)  # its self-loops lead back to a marked node
        n = len(G)
        self.n = n
        self.done = _visited(Vector(bool, n, name="done"))
        # Degrees without self-loops, absent where 0, so filled in.
        self.indeg = G.get_property("column_degrees-").dup(np.int64, name="indeg")
        self.indeg(~self.indeg.S) << 0
        self.outdeg = G.get_property("row_degrees-").dup(np.int64, name="outdeg")
        self.outdeg(~self.outdeg.S) << 0

    def initial(self):
        rv = Vector(bool, self.n)
        rv(select.valueeq(self.indeg, 0).S) << True
        rv(select.valueeq(self.outdeg, 0).S) << True
        return rv

    def peel(self, frontier, budget):
        """Mark `frontier` known, then each node it leaves without edges in or out, and so on.

        False if `budget` stopped it first, leaving the rest to the later steps.
        """
        done = self.done
        budget.start()
        while frontier.nvals:
            done(frontier.S) << True
            if not budget.spend(frontier.nvals):
                return False
            # Each out-neighbor of a node taken loses an edge in; each in-neighbor, one out.
            lost_in = plus_pair(frontier @ self.A).new(mask=~done.S)
            lost_out = plus_pair(frontier @ self.AT).new(mask=~done.S)
            self.indeg(binary.minus) << lost_in
            self.outdeg(binary.minus) << lost_out
            frontier = Vector(bool, self.n)
            # Only the nodes that lost an edge can have run out.
            frontier(select.valueeq(self.indeg.dup(mask=lost_in.S), 0).S) << True
            frontier(select.valueeq(self.outdeg.dup(mask=lost_out.S), 0).S) << True
        return True

    def forward_backward(self, budget):
        """The ids, ascending, of the component of a node left, from a walk each way.

        The node is the one whose edges in times edges out is largest, the usual guess for a
        member of a giant component. The forward walk keeps to the nodes the backward walk
        reached, so it walks only the component; a tail downstream of it is never entered.
        """
        left = binary.times(self.indeg & self.outdeg).new(mask=~self.done.S)
        ids, values = left.to_coo()
        pivot = int(ids[np.argmax(values)])
        backward = self._reach(pivot, self.AT, self.done, budget)
        outside = Vector(bool, self.n)
        outside(~backward.S) << True
        forward = self._reach(pivot, self.A, outside, budget)
        return forward.to_coo(values=False)[0].astype(np.int64)

    def _reach(self, index, M, avoid, budget):
        """The nodes `index` reaches along `M` without stepping onto a node of `avoid`."""
        seen = _visited(avoid.dup(name="seen"))
        reached = _visited(Vector(bool, self.n, name="reached"))
        q = Vector(bool, self.n, name="q")
        seen[index] = True
        reached[index] = True
        q[index] = True
        budget.start()
        while True:
            q(~seen.S, replace) << any_pair(q @ M)
            if q.nvals == 0:
                return reached
            if not budget.spend(q.nvals):
                raise _Wasteful
            seen(q.S) << True
            reached(q.S) << True


def _coloring(A, budget):
    """Each node's smallest local id in its component, for a bool `A` without self-loops.

    Each round, every node takes the smallest id of a node that reaches it (its color); a node
    whose color is its own id is a root, and the nodes of a color that reach its root are the
    root's component. An edge whose ends differ in color, or in the smallest root they reach,
    joins two components, so it goes, and so do the edges of every component found. A round
    finds at least the component of the smallest id with an edge left; the nodes left without
    edges are components of their own.
    """
    n = A.nrows
    ids = np.arange(n, dtype=np.int64)
    labels = ids.copy()
    index = Vector.from_dense(ids, name="index")
    AT = A.T.new(name="AT")
    while A.nvals:
        try:
            color, root = _color_and_root(A, AT, index, budget)
        except _Wasteful:
            # The edges gone joined no two nodes of one component, so the walk may skip them.
            return np.minimum(labels, _tarjan(A))
        found_ids, is_found = binary.eq(color & root).new().to_coo()
        found_ids = found_ids[is_found].astype(np.int64)
        color_ids = color.to_dense()
        # A node found in an earlier round has no edges, so it is found again as its own root.
        labels[found_ids] = np.minimum(labels[found_ids], color_ids[found_ids])
        # Keep an edge whose ends share a key: color and root, or, once found, the id alone.
        key = color_ids * (n + 1) + root.to_dense()
        key[found_ids] = -1 - found_ids
        A = _same_key_edges(A, Vector.from_dense(key))
        AT = A.T.new(name="AT")
    return labels


def _color_and_root(A, AT, index, budget):
    """Each node's color, and the smallest root it reaches (or `n`, for none)."""
    n = A.nrows
    # A round also passes over every node and edge left.
    budget.start()
    if not budget.spend(n + A.nvals):
        raise _Wasteful
    color = _spread(index.dup(name="color"), index, A, budget)
    roots = binary.eq(color & index).new()
    root = Vector(np.int64, n, name="root")
    root << n
    root(roots.V) << index
    return color, _spread(root, root.dup(mask=roots.V), AT, budget)


def _spread(label, frontier, A, budget):
    """Lower each node's `label` to the smallest label of a node reaching it along `A`.

    `frontier` holds the labels that may lower others to start with; then the labels that fell.
    """
    budget.start()
    while frontier.nvals:
        offered = min_first(frontier @ A).new()
        if not budget.spend(offered.nvals):
            raise _Wasteful
        lower = binary.lt(offered & label).new()
        frontier = offered.dup(mask=lower.V)
        label(frontier.S) << frontier
    return label


def _same_key_edges(A, key):
    """The edges of `A` whose ends have equal `key`, as a bool Matrix."""
    D = key.diag()
    tail = any_first(D @ A).new()
    head = any_second(A @ D).new()
    return select.valueeq(binary.eq(tail & head), True).new(name="A")


def _tarjan(A):
    """Each node's smallest id in its component, by Tarjan's walk over `A`'s rows."""
    n = A.nrows
    indptr, indices, _values = A.to_csr()
    indptr = indptr.tolist()
    indices = indices.tolist()
    order = [0] * n  # when the walk reached a node, from 1; 0 until then
    low = [0] * n  # the earliest node on `stack` the node is known to reach
    on_stack = [False] * n
    stack = []  # nodes reached whose component is not known yet
    labels = list(range(n))
    count = 0
    for source in range(n):
        if order[source]:
            continue
        count += 1
        order[source] = low[source] = count
        stack.append(source)
        on_stack[source] = True
        path = [source]
        resume = [indptr[source]]  # where each node on the path is in its edges
        while path:
            v = path[-1]
            i = resume[-1]
            stop = indptr[v + 1]
            while i < stop:
                w = indices[i]
                i += 1
                if not order[w]:
                    break
                if on_stack[w] and order[w] < low[v]:
                    low[v] = order[w]
            else:
                # Every edge of `v` is done.
                path.pop()
                resume.pop()
                if low[v] == order[v]:
                    # `v` is the first node of its component reached: the rest are above it.
                    members = []
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        members.append(w)
                        if w == v:
                            break
                    smallest = min(members)
                    for w in members:
                        labels[w] = smallest
                elif low[v] < low[path[-1]]:
                    low[path[-1]] = low[v]
                continue
            resume[-1] = i
            count += 1
            order[w] = low[w] = count
            stack.append(w)
            on_stack[w] = True
            path.append(w)
            resume.append(indptr[w])
    return np.array(labels, np.int64)
