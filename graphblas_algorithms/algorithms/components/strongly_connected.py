"""Strongly connected components: trimming, one forward-backward pass, then min-label coloring.

The steps are those of Multistep (Slota, Rajamanickam and Madduri, IPDPS 2014). Trimming takes
the nodes that cannot be on a cycle, a round at a time. The forward-backward pass takes the
component of the node most likely to be in a giant one. The coloring, as LAGraph's
`LAGraph_scc` runs it (the Min-Label algorithm of Yan et al., VLDB 2014), takes the rest, many
components a round.

Each round costs a few GraphBLAS calls whatever it does, and a long chain of components (a
path) takes a round per link. The rounds are priced in steps of Tarjan's sequential walk, which
costs about what NetworkX's does, and once they have cost what the walk would, or a loop has
gone thin, the walk takes what is left.
"""

import numpy as np
from graphblas import Matrix, Vector, binary, replace, select, unary
from graphblas.semiring import any_pair, min_first, plus_pair

from .._bfs import _adjacency, _visited
from ..exceptions import PointlessConcept
from . import _labels

__all__ = [
    "condensation",
    "is_strongly_connected",
    "number_strongly_connected_components",
    "strongly_connected_components",
]


def is_strongly_connected(G):
    """Whether node 0 reaches every node and every node reaches it.

    Two walks from node 0, a GraphBLAS round a level. A long thin walk, as around a cycle,
    goes to Tarjan's walk instead, priced as in `component_labels`.
    """
    n = len(G)
    if n == 0:
        raise PointlessConcept("Connectivity is undefined for the null graph.")
    if n == 1:
        return True
    # A node without an edge out, or without one in, other than a self-loop is a component of
    # its own. The degrees are cached on the graph and cost one pass; a walk, a round a level.
    if G.get_property("row_degrees-").nvals < n or G.get_property("column_degrees-").nvals < n:
        return False
    A = _adjacency(G)
    budget = _Budget(n + A.nvals)
    nowhere = Vector(bool, n)
    try:
        if _reach(0, A, nowhere, budget).nvals < n:
            return False
        return _reach(0, _adjacency(G, transpose=True), nowhere, budget).nvals == n
    except _Wasteful:
        # As NetworkX does: the first component the walk completes is all of them, or not.
        return len(next(_tarjan_components(A))) == n


def number_strongly_connected_components(G):
    return _labels.count_roots(component_labels(G))


def strongly_connected_components(G):
    """Yield the strongly connected components as sets of node keys, by first node in `G`."""
    return _labels.node_sets(G, component_labels(G))


def condensation(G):
    """The components, each id's component number, and the edges between components.

    The components are numbered as `strongly_connected_components` yields them. The edges are
    an int64 array of distinct `(from, to)` component numbers, one row each, none from a
    component to itself.
    """
    labels = component_labels(G)
    number, count = _labels.component_numbers(G, labels)
    rows, cols, _values = _adjacency(G).to_coo(values=False)
    tails, heads = number[rows], number[cols]
    between = tails != heads
    codes = np.unique(tails[between] * count + heads[between])
    edges = np.stack([codes // count, codes % count], axis=1)
    return list(_labels.node_sets(G, labels)), number, edges


def component_labels(G, *, stop=None):
    """Each node's smallest id in its strongly connected component, as an int64 array.

    `stop`, if given, is asked before coloring or Tarjan's walk takes what trimming and the
    forward-backward walks left, with the size of that and of the graph (nodes plus edges); if
    it answers True, the answer is None instead.
    """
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
            # A thin start may be a tail on the way into a giant component, which coloring finds.
            pass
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
    if stop is not None and stop(len(rest_ids) + A.nvals, n + trim.A.nvals):
        return None
    # `rest_ids` ascends, so a component's smallest local id is its smallest id.
    if chains_left:
        labels[rest_ids] = rest_ids[_tarjan(A)]
    else:
        # What was trimmed paid for its own rounds; the coloring may cost what the walk would
        # for what is left, and no more.
        budget.left = min(budget.left, len(rest_ids) + A.nvals)
        labels[rest_ids] = rest_ids[_coloring(A, budget)]
    return labels


class _Wasteful(Exception):
    """A loop's rounds cost more than Tarjan's walk would for what they do."""


# Prices in steps of Tarjan's walk, a step being its cost for a node or an edge (0.13 to 0.39
# microseconds, measured on paths, cycles and random digraphs of a million nodes). Whatever it
# touches, a round of trimming costs about 700 steps, a round of a walk 200, a round of label
# spreading 300, and a coloring round 700 more than its spreading; each entry a round touches
# costs about an eighth of a step. A coloring round also passes over the nodes and edges left
# a few times, a quarter of a step or less for each.
_PEEL_ROUND = 700
_WALK_ROUND = 200
_SPREAD_ROUND = 300
_COLORING_ROUND = 700
_ENTRIES_PER_STEP = 8
_COLORING_ENTRIES_PER_STEP = 4
# A loop stops after this many rounds in a row that each touched fewer entries than this.
_THIN = 32


class _Budget:
    """What the rounds may spend, in steps of Tarjan's walk, before the walk is the cheaper way on.

    Sized to what the walk would cost for the whole graph, it stops a loop whose rounds together
    have cost that much (a label can fall a step a round, passing the same nodes again and
    again). A loop also stops after 32 rounds in a row that each touched fewer than 32 entries:
    a path takes a round a node. A walk from one node may start thin and grow, as on a road
    network, and is let grow.
    """

    def __init__(self, size):
        self.left = size
        self.thin = 0  # this loop's rounds in a row that touched fewer than `_THIN` entries

    def start(self):
        self.thin = 0

    def spend(self, price, touched):
        """Pay for a round of `price` that touched `touched` entries; False once it should stop."""
        self.left -= price + touched // _ENTRIES_PER_STEP
        self.thin = self.thin + 1 if touched < _THIN else 0
        return self.thin < _THIN and self.left >= 0

    def pay(self, steps):
        """Pay for a pass over the graph; False once the budget is spent."""
        self.left -= steps
        return self.left >= 0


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
            if not budget.spend(_PEEL_ROUND, frontier.nvals):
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
        backward = _reach(pivot, self.AT, self.done, budget)
        outside = Vector(bool, self.n)
        outside(~backward.S) << True
        forward = _reach(pivot, self.A, outside, budget)
        return forward.to_coo(values=False)[0].astype(np.int64)


def _reach(index, M, avoid, budget):
    """The nodes `index` reaches along `M` without stepping onto a node of `avoid`."""
    n = M.nrows
    seen = _visited(avoid.dup(name="seen"))
    # With nothing to avoid, what the walk has seen is what it has reached.
    reached = _visited(Vector(bool, n, name="reached")) if avoid.nvals else seen
    q = Vector(bool, n, name="q")
    seen[index] = True
    reached[index] = True
    q[index] = True
    budget.start()
    while True:
        q(~seen.S, replace) << any_pair(q @ M)
        if q.nvals == 0:
            return reached
        if not budget.spend(_WALK_ROUND, q.nvals):
            raise _Wasteful
        seen(q.S) << True
        if reached is not seen:
            reached(q.S) << True


def _coloring(A, budget):
    """Each node's smallest local id in its component, for a bool `A` without self-loops.

    Each round, every node takes the smallest id of a node that reaches it (its color); a node
    whose color is its own id is a root, and the nodes of a color that reach its root are the
    root's component. An edge whose ends differ in color, or in the smallest root they reach,
    joins two components, so it goes, and so do the edges of every component found. A round
    finds at least the component of the smallest id with an edge left. The nodes left without
    edges are components of their own, and go too, so a round costs what is left.
    """
    labels = np.arange(A.nrows, dtype=np.int64)
    ids = labels.copy()  # each node's id in the `A` given; the ids left ascend
    while A.nvals:
        try:
            color, root = _color_and_root(A, budget)
        except _Wasteful:
            # The edges gone joined no two nodes of one component, so the walk may skip them.
            labels[ids] = ids[_tarjan(A)]
            return labels
        found = color == root
        labels[ids[found]] = ids[color[found]]
        # Keep an edge whose ends share a key: color and root, or, once found, the id alone.
        key = color * (A.nrows + 1) + root
        key[found] = -1 - np.flatnonzero(found)
        A, ids = _same_key_edges(A, key, ids)
    return labels


def _color_and_root(A, budget):
    """Each node's color, and the smallest root it reaches (or `n`, for none), as arrays."""
    n = A.nrows
    budget.start()
    if not budget.pay(_COLORING_ROUND + (n + A.nvals) // _COLORING_ENTRIES_PER_STEP):
        raise _Wasteful
    index = Vector.from_dense(np.arange(n, dtype=np.int64), name="index")
    color = _spread(index.dup(name="color"), index, A, budget)
    roots = binary.eq(color & index).new()
    root = Vector(np.int64, n, name="root")
    root << n
    root(roots.V) << index
    root = _spread(root, root.dup(mask=roots.V), A.T.new(name="AT"), budget)
    return color.to_dense(), root.to_dense()


def _spread(label, frontier, A, budget):
    """Lower each node's `label` to the smallest label of a node reaching it along `A`.

    `frontier` holds the labels that may lower others to start with; then the labels that fell.
    """
    budget.start()
    while frontier.nvals:
        offered = min_first(frontier @ A).new()
        if not budget.spend(_SPREAD_ROUND, offered.nvals):
            raise _Wasteful
        lower = select.valueeq(binary.lt(offered & label), True).new()
        # Not `offered.dup(mask=lower.V)`, which costs a pass over all of `label` once the
        # labels that fall are many but not most.
        frontier = binary.first(offered & lower).new()
        label(frontier.S) << frontier
    return label


def _same_key_edges(A, key, ids):
    """The edges of `A` whose ends have equal `key`, among the nodes they leave with an edge.

    Returns them as a bool Matrix over those nodes, numbered in order, and those nodes' `ids`.
    """
    n = A.nrows
    rows, cols, _values = A.to_coo()
    kept = key[rows] == key[cols]
    rows = rows[kept]
    cols = cols[kept]
    left = np.flatnonzero(np.bincount(rows, minlength=n) + np.bincount(cols, minlength=n))
    place = np.empty(n, np.int64)
    place[left] = np.arange(len(left))
    A = Matrix.from_coo(place[rows], place[cols], True, nrows=len(left), ncols=len(left))
    return A, ids[left]


def _tarjan(A):
    """Each node's smallest id in its component, by Tarjan's walk over `A`'s rows."""
    labels = list(range(A.nrows))
    for members in _tarjan_components(A):
        smallest = min(members)
        for w in members:
            labels[w] = smallest
    return np.array(labels, np.int64)


def _tarjan_components(A):
    """Yield the components of `A` as lists of ids, as Tarjan's walk from node 0 completes them.

    The first is the first that the walk from node 0 completes, and every node it reaches has
    been reached: all of them, if the graph is strongly connected.
    """
    n = A.nrows
    indptr, indices, _values = A.to_csr()
    indptr = indptr.tolist()
    indices = indices.tolist()
    order = [0] * n  # when the walk reached a node, from 1; 0 until then
    low = [0] * n  # the earliest node on `stack` the node is known to reach
    on_stack = [False] * n
    stack = []  # nodes reached whose component is not known yet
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
                    yield members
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
