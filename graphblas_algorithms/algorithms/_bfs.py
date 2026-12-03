"""BFS routines used by other algorithms"""

import math

import numpy as np
from graphblas import Matrix, Vector, binary, indexunary, replace, semiring, unary
from graphblas.semiring import any_pair


def _get_cutoff(n, cutoff):
    """One more than the steps a walk takes from its first level, for `range(1, ...)`.

    NetworkX steps on while `cutoff > level`: a float such as 2.5 takes ceil(cutoff) steps, and
    NaN, 0 or a negative cutoff takes none. A walk never needs more than `n - 1`.
    """
    if isinstance(cutoff, np.generic):
        cutoff = cutoff.item()  # a Python number: numpy warns on casting `n` to a narrow float
    if cutoff is None or cutoff >= n:
        return n  # Everything
    if not cutoff > 0:
        return 1  # The first level alone
    return math.ceil(cutoff) + 1


def _adjacency(G, transpose=False):
    """The matrix a walk multiplies its frontier by: out-edges, or in-edges if `transpose`."""
    if transpose and G.is_directed():
        # The cached transpose, so a step costs the frontier's in-edges, not a pass over all of
        # `A`. Its self-loops do no harm: a walk never steps onto a node it has visited.
        return G.get_property("AT")
    return G.get_property("offdiag")


def _visited(x):
    """Set `x`, where a walk records what it reaches, to become a bitmap once a thousandth is.

    A bitmap costs memory for every node of the graph, not only those reached. The switch bounds
    that: it happens only once a thousandth of the entries are set.
    """
    # Sparse while little is reached, so a short walk holds little. Past that, marking a level and
    # masking the next step with it cost the level, not a merge with everything reached so far.
    x.ss.config["bitmap_switch"] = 0.001
    return x


# Push-pull optimization is possible, but annoying to implement
def _bfs_plain(
    G, source=None, target=None, *, index=None, cutoff=None, transpose=False, name="bfs_plain"
):
    if source is not None:
        if source not in G._key_to_id:
            raise KeyError(f"The node {source} is not in the graph")
        index = G._key_to_id[source]
    if target is not None:
        if target not in G._key_to_id:
            raise KeyError(f"The node {target} is not in the graph")
        dst_id = G._key_to_id[target]
    else:
        dst_id = None
    A = _adjacency(G, transpose)
    n = A.nrows
    v = _visited(Vector(bool, n, name=name))
    q = Vector(bool, n, name="q")
    v[index] = True
    q[index] = True
    any_pair_bool = any_pair[bool]
    cutoff = _get_cutoff(n, cutoff)
    for _i in range(1, cutoff):
        q(~v.S, replace) << any_pair_bool(q @ A)
        if q.nvals == 0:
            break
        v(q.S) << True
        if dst_id is not None and dst_id in q:
            break
    return v


def _bfs_level(G, source, target=None, *, cutoff=None, transpose=False, dtype=int):
    if dtype == bool:
        dtype = int
    index = G._key_to_id[source]
    if target is not None:
        if target not in G._key_to_id:
            raise KeyError(f"The node {target} is not in the graph")
        dst_id = G._key_to_id[target]
    else:
        dst_id = None
    A = _adjacency(G, transpose)
    n = A.nrows
    v = _visited(Vector(dtype, n, name="bfs_level"))
    q = Vector(bool, n, name="q")
    v[index] = 0
    q[index] = True
    any_pair_bool = any_pair[bool]
    cutoff = _get_cutoff(n, cutoff)
    for i in range(1, cutoff):
        q(~v.S, replace) << any_pair_bool(q @ A)
        if q.nvals == 0:
            break
        v(q.S) << i
        if dst_id is not None and dst_id in q:
            break
    return v


def _bfs_levels(G, nodes, *, cutoff=None, dtype=int):
    if dtype == bool:
        dtype = int
    A = G.get_property("offdiag")
    n = A.nrows
    if nodes is None:
        # TODO: `D = Vector.from_scalar(0, n, dtype).diag()`
        D = Vector(dtype, n, name="bfs_levels_vector")
        D << 0
        D = D.diag(name="bfs_levels")
    else:
        ids = G.list_to_ids(nodes)
        D = Matrix.from_coo(
            np.arange(len(ids), dtype=np.uint64),
            ids,
            0,
            dtype,
            nrows=len(ids),
            ncols=n,
            name="bfs_levels",
        )
    _visited(D)
    Q = unary.one[bool](D).new(name="Q")
    any_pair_bool = any_pair[bool]
    cutoff = _get_cutoff(n, cutoff)
    for i in range(1, cutoff):
        Q(~D.S, replace) << any_pair_bool(Q @ A)
        if Q.nvals == 0:
            break
        D(Q.S) << i
    return D


def _bfs_parent(G, source, target=None, *, cutoff=None, transpose=False, dtype=int):
    if dtype == bool:
        dtype = int
    index = G._key_to_id[source]
    if target is not None:
        dst_id = G._key_to_id[target]
    else:
        dst_id = None
    A = _adjacency(G, transpose)
    n = A.nrows
    v = _visited(Vector(dtype, n, name="bfs_parent"))
    q = Vector(dtype, n, name="q")
    v[index] = index
    q[index] = index
    min_first = semiring.min_first[v.dtype]
    index = indexunary.index[v.dtype]
    cutoff = _get_cutoff(n, cutoff)
    for _i in range(1, cutoff):
        q(~v.S, replace) << min_first(q @ A)
        if q.nvals == 0:
            break
        v(q.S) << q
        if dst_id is not None and dst_id in q:
            break
        q << index(q)
    return v


def _bfs_parent_levels(G, source, *, cutoff=None, transpose=False):
    """Yield `(child_ids, parent_ids)` for each level below `source`, nearest first.

    `_bfs_parent`'s walk a level at a time: `min_first` over a frontier holding each node's own
    index gives each newly reached node its neighbor on the level above that is first in node
    order. The children come sorted.
    """
    index = G._key_to_id[source]
    A = _adjacency(G, transpose)
    n = A.nrows
    seen = _visited(Vector(bool, n, name="seen"))
    q = Vector(int, n, name="q")
    seen[index] = True
    q[index] = index
    min_first = semiring.min_first[int]
    own_index = indexunary.index[int]
    for _i in range(1, _get_cutoff(n, cutoff)):
        q(~seen.S, replace) << min_first(q @ A)
        if q.nvals == 0:
            return
        seen(q.S) << True
        yield q.to_coo()
        q << own_index(q)


# TODO: benchmark this and the version commented out below
def _bfs_plain_bidirectional(G, source):
    # Bi-directional BFS w/o symmetrizing the adjacency matrix
    index = G._key_to_id[source]
    A = G.get_property("offdiag")
    AT = _adjacency(G, transpose=True)
    n = A.nrows
    v = _visited(Vector(bool, n, name="bfs_plain"))
    q_out = Vector(bool, n, name="q_out")
    q_in = Vector(bool, n, name="q_in")
    v[index] = True
    q_in[index] = True
    any_pair_bool = any_pair[bool]
    is_out_empty = True
    is_in_empty = False
    for _i in range(1, n):
        # Traverse out-edges from the most recent `q_in` and `q_out`
        if is_out_empty:
            q_out(~v.S) << any_pair_bool(q_in @ A)
        else:
            q_out << binary.any(q_out | q_in)
            q_out(~v.S, replace) << any_pair_bool(q_out @ A)
        is_out_empty = q_out.nvals == 0
        if not is_out_empty:
            v(q_out.S) << True
        elif is_in_empty:
            break
        # Traverse in-edges from the most recent `q_in` and `q_out`
        if is_in_empty:
            q_in(~v.S) << any_pair_bool(q_out @ AT)
        else:
            q_in << binary.any(q_out | q_in)
            q_in(~v.S, replace) << any_pair_bool(q_in @ AT)
        is_in_empty = q_in.nvals == 0
        if not is_in_empty:
            v(q_in.S) << True
        elif is_out_empty:
            break
    return v
