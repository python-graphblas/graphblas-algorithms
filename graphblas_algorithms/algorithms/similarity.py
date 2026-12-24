import warnings
from operator import index

import graphblas as gb
import numpy as np
from graphblas import Matrix, Vector, agg, binary, dtypes, monoid, select, unary
from graphblas.core.matrix import TransposedMatrix
from graphblas.core.utils import output_type
from graphblas.semiring import any_pair, plus_pair, plus_second, plus_times

from ..classes import DiGraph
from ..classes._labels import IdLabels, ids_of
from ._chunks import split_by_cost
from ._helpers import as_graph, check_real, new_sparse, no_negative_weights
from ._iteration import failure

__all__ = ["node_similarity", "project", "simrank_similarity"]

# Rows are compared in chunks whose results may hold up to this many pairs, at about 50 bytes a
# pair while a chunk is worked on.
_PAIRS_PER_CHUNK = 2**22

# What a neighbor shared by two nodes adds to their similarity, given its own degree.
_SHARE = {
    "adamic_adar": lambda degree: 1.0 / np.log(degree),
    "resource_allocation": lambda degree: 1.0 / degree,
    "collaboration": lambda degree: 1.0 / (degree - 1),
}
_METHODS = ["jaccard", "overlap", "cosine", "shared", *_SHARE]


def node_similarity(G, method="jaccard", *, top_k=None, nodes=None):
    """How alike the neighbors of each two nodes are.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        Compares the rows of the matrix: the out-neighbors of the nodes. If users have edges to
        items, use a Graph to compare the items too. A Matrix need not be square. Its rows may be
        users and its columns the items they chose.
    method : str
        With `a` and `b` the neighbors of two nodes:

        - "jaccard": the number in both, over the number in either
        - "overlap": the number in both, over the smaller of the two numbers
        - "cosine": the cosine of the angle between the two rows of weights
        - "shared": the number in both
        - "adamic_adar", "resource_allocation", "collaboration": the sum over those in both of
          `1 / log(d)`, `1 / d` or `1 / (d - 1)`, where `d` is how many nodes have that neighbor

        Only "cosine" reads the weights, and not where they are bools. Otherwise every entry of a
        Matrix is a neighbor, whatever its value, even 0.
    top_k : int, optional
        Keep the `top_k` most similar nodes of each node, or all if there are fewer; of equals,
        those of smallest row number, unless rounding makes them differ. By default every similar
        pair is kept, which can be nearly every pair where some node is a neighbor of most.
    nodes : list of labels or Vector, optional
        Compare only these with every node, which is much faster if they are few. By default all.

    Returns
    -------
    Matrix
        A row and a column for each node of `G`; with `nodes`, only the rows, row `i` for
        `nodes[i]`, or for the `i`-th entry of a Vector. An entry for each two nodes that share a
        neighbor; a missing entry is 0, and that of a node and itself is left out. The values are
        integers for "shared" and floats otherwise. For row `i` by name, use
        `G.vector_to_dict(S[i, :].new())`.

    Notes
    -----
    The time is that of comparing each two nodes for each neighbor they share, the sum of the
    squares of the numbers of nodes that have each neighbor. A few neighbors that a large share of
    the nodes has can take most of it, and say little about which nodes are alike. If it takes too
    long, leave them out first.

    Examples
    --------
    For each customer, the one who bought the most similar things. The edges go from customers to
    products, so only customers are compared, and `top_k` keeps the result small. If both have
    numbers, tell them apart, as in `("customer", 1)`, or customer 1 and product 1 are one node:

    >>> import graphblas_algorithms as ga
    >>> customer = ["ann", "ann", "bob", "bob", "bob", "cat", "cat"]
    >>> product = ["tea", "jam", "tea", "jam", "rye", "rye", "oil"]
    >>> bought = ga.DiGraph.from_edges(customer, product)
    >>> similar = ga.node_similarity(bought, top_k=1)
    >>> bought.matrix_to_dicts(similar)
    {'ann': {'bob': 0.6666666666666666}, 'bob': {'ann': 0.6666666666666666}, 'cat': {'bob': 0.25}}
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {', '.join(_METHODS)}; got {method!r}")
    _check_top_k(top_k)
    if isinstance(G, TransposedMatrix):
        G = G.new()
    if output_type(G) is Matrix:
        # As in a graph, bools only say which entries exist
        B = unary.one[int](G).new() if G.dtype == dtypes.BOOL else G
        BT = B.T.new()
        key_to_id = IdLabels(B.nrows)
    else:
        G = as_graph(G)
        B = G._A
        BT = G.get_property("AT")
        key_to_id = G._key_to_id
    if method == "cosine":
        check_real(B, "The weights")
        B = B.dup(float)
        inverse = (1.0 / B.reduce_rowwise(agg.L2norm).new().select("!=", 0)).new()
        B = binary.times(inverse & B).new()
        BT = binary.times(BT.dup(float) & inverse).new()
    elif method in _SHARE:
        BT = _shares(BT, method, _count_rows(BT))
    sizes = _count_rows(B)
    ids = np.arange(B.nrows)
    if nodes is not None:
        ids = ids_of(key_to_id, nodes).astype(int)
        B = B[ids, :].new()
        if B.nvals == 0 and _is_one_way(G) and BT[ids, :].new().nvals > 0:
            _warn_of_direction("No edge leads from any of `nodes`, only to them")
    return _compare(B, BT, ids, sizes, method, top_k, name="node_similarity")


def _check_top_k(top_k):
    if top_k is not None and index(top_k) < 1:
        raise ValueError(f"top_k must be at least 1; got {top_k}")


def _is_one_way(G):
    """If `G` is directed, and has edges, but no node that has both an edge in and an edge out."""
    if output_type(G) is Matrix or not G.is_directed() or G._A.nvals == 0:
        return False
    out, into = G.get_properties("row_degrees+ column_degrees+")
    return binary.pair(out & into).new().nvals == 0


def _warn_of_direction(reason):
    warnings.warn(
        f"{reason}, so the result is empty. To compare nodes by a neighbor they share, use a "
        "ga.Graph, such as `G.to_undirected()`",
        stacklevel=3,  # where the caller of this module's function is
    )


def project(G, nodes, method=None, *, top_k=None):
    """The graph between some of the nodes, with an edge where two share a neighbor.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        Usually bipartite, such as users and the items they chose, though it need not be. Use a
        Graph for those: in a DiGraph with edges from users to items, no two share a neighbor in
        the sense below. The result then has no edges, and there is a warning.
    nodes : list of labels or Vector
        The nodes to keep, usually one side of `G`.
    method : {"shared", "jaccard", "overlap", "collaboration"}, optional
        What the weight of an edge is, as in `node_similarity`. By default the edges have none.
    top_k : int, optional
        Keep only the edges from each node to the `top_k` most similar, by `method`; of equals, to
        those that come first in `nodes`, unless rounding makes them differ. The result is then a
        DiGraph, as the node most similar to u may have others that are more similar to it than u.

    Returns
    -------
    Graph or DiGraph
        Its nodes are `nodes`, in that order, with the data they have in `G`. Row `i` of its matrix
        is node `list(result)[i]`, not row `i` of `G`.

        If `G` is directed, an edge u -> v says that `G` has u -> w -> v for some w. Its weight then
        compares the nodes that u has an edge to with those that have an edge to v, and
        "collaboration" counts the nodes that w has an edge to.

    Notes
    -----
    A node with `d` neighbors among `nodes` joins them all to each other, which is `d * (d - 1)`
    entries of up to 16 bytes. With `top_k`, only the best are kept. That needs less memory where
    the whole would be large, but can take a few times as long.

    A few popular nodes can share a neighbor with nearly every other and so join all communities
    into one. If `label_propagation` finds a single one, try `"jaccard"` with `top_k=10`.

    Examples
    --------
    How many things did two customers both buy? In a `ga.DiGraph` no edge would lead back from a
    product to a customer. If both have numbers, tell them apart, as in `("customer", 1)`:

    >>> import graphblas_algorithms as ga
    >>> customer, product = ["ann", "ann", "bob", "bob", "cat"], ["tea", "jam", "tea", "jam", "jam"]
    >>> bought = ga.Graph.from_edges(customer, product)
    >>> customers = ga.project(bought, ["ann", "bob", "cat"], "shared")
    >>> for a, b, number in zip(*customers.to_edges()):
    ...     print(a, b, number)
    ann bob 2
    ann cat 1
    bob cat 1
    """
    if method not in {None, "shared", "jaccard", "overlap", "collaboration"}:
        raise ValueError(
            f"method must be shared, jaccard, overlap, collaboration or None; got {method!r}"
        )
    _check_top_k(top_k)
    if top_k is not None and method is None:
        raise ValueError("top_k needs a method to compare the nodes by, such as 'jaccard'")
    G = as_graph(G)
    ids, first = np.unique(G.list_to_ids(nodes), return_index=True)
    if len(ids) > 0 and _is_one_way(G):
        _warn_of_direction("No node of the graph has both an edge in and an edge out")
    return project_ids(G, ids[np.argsort(first)], method, top_k=top_k)


def project_ids(G, ids, method, others=(), *, top_k=None):
    """`project` to the nodes `ids` and `others`, but with no edge from one of `others` to another.

    In a directed graph there is no edge from one of `others` at all.
    """
    ids_and_others = np.concatenate([ids, np.asarray(others, np.uint64)])
    BT = G._A[:, ids_and_others].new()
    if method in _SHARE:
        BT = _shares(BT, method, _count_rows(G._A))
    sizes = _count_rows(BT.T)
    here = np.arange(len(ids))
    P = _compare(G._A[ids, :].new(), BT, here, sizes, method, top_k, name="projection")
    if len(others) > 0:
        P.resize(P.ncols, P.ncols)
        if not G.is_directed():
            P << binary.first(P | select.colgt(P, len(ids) - 1).new().T)
    return G.subgraph_of(
        P,
        ids_and_others.tolist(),
        weight=None if method is None else "weight",
        cls=None if top_k is None else DiGraph,
    )


def _shares(BT, method, degrees):
    """`BT` with what each of its rows adds to a similarity. One of degree 1 adds nothing."""
    degrees = degrees.to_dense()
    share = np.where(degrees > 1, _SHARE[method](np.maximum(degrees, 2)), 0.0)
    return binary.first[float](Vector.from_dense(share) & BT).new()


def _compare(B, BT, ids, sizes, method, top_k=None, *, name):
    """How alike each row `i` of `B` is to each column of `BT` but its own, `ids[i]`.

    `sizes` counts the entries of each column.
    """
    if method is None:
        semiring = any_pair[int]
    elif method == "cosine":
        semiring = plus_times[float]
    elif method in _SHARE:
        semiring = plus_second[float]
    else:
        semiring = plus_pair[int]
    n = BT.ncols
    row_sizes = _count_rows(B)
    itself = Matrix.from_coo(np.arange(len(ids)), ids, True, nrows=len(ids), ncols=n)
    # A row is compared with one column for each node that shares each of its neighbors.
    pairs = plus_second[int](B @ _count_rows(BT)).new()
    chunks = []
    for start, stop in split_by_cost(np.minimum(pairs.to_dense(0), n), _PAIRS_PER_CHUNK):
        not_itself = ~itself[start:stop, :].new().S
        C = semiring(B[start:stop, :].new() @ BT)
        if method in {"jaccard", "overlap"}:
            C = C.new()  # without the mask, which gives it unsorted, and the ratio would sort it
            C(not_itself, replace=True) << C
            C = _relative(C, row_sizes[start:stop].new(), sizes, method)
        else:
            C = C.new(mask=not_itself)
        chunks.append(C if top_k is None else largest_in_rows(C, top_k))
    if not chunks:
        return Matrix(int if method in {None, "shared"} else float, B.nrows, n, name=name)
    return gb.ss.concat([[C] for C in chunks], name=name)


def _count_rows(A):
    counts = A.reduce_rowwise(agg.count).new(int)
    counts(~counts.S) << 0
    return counts


def _relative(shared, row_sizes, column_sizes, method):
    row_size = binary.first(row_sizes & shared).new()
    if method == "overlap":
        return binary.truediv(shared & binary.min(row_size & column_sizes).new()).new()
    either = binary.minus(binary.plus(row_size & column_sizes).new() & shared).new()
    return binary.truediv(shared & either).new()


def largest_in_rows(C, k):
    """The `k` largest entries of each row of `C`, the first of equals."""
    values, columns = C.ss.sort(binary.gt)
    rows, _, columns = select.colle(columns, k - 1).new().to_coo()
    values = select.colle(values, k - 1).new().to_coo()[2]
    return Matrix.from_coo(rows, columns, values, C.dtype, nrows=C.nrows, ncols=C.ncols)


@no_negative_weights
def simrank_similarity(G, *, weighted=True, importance_factor=0.9, tol=1e-4, max_iter=1000):
    """How similar each pair of nodes is, by how similar the nodes with edges to them are.

    A node's similarity to itself is 1. That of two others is `importance_factor` times the mean
    similarity of an in-neighbor of one to an in-neighbor of the other, each weighted by its edge.
    The result is a symmetric Matrix, with no entry where the similarity is 0; on a connected graph
    it can be full, so this is for small graphs. Stops when no entry `x` changes by more than
    `tol + 1e-5 * abs(x)`, and raises ConvergenceFailure if that takes more than `max_iter` steps.
    ValueError is raised if a weight is negative.

    `weighted=False` leaves out the weights, so each edge counts as 1.
    """
    G = as_graph(G, weighted=weighted)
    check_real(G._A, "The edge weights")
    A = G._A
    n = A.nrows
    into = A.reduce_columnwise(monoid.plus[float]).new(name="into")
    into(select.valueeq(into, 0).new().S) << 1  # weights that cancel are left as they are
    into << unary.minv(into)
    P = new_sparse(plus_times[float](A @ into.diag()), name="P")
    identity = Vector.from_scalar(1.0, n).diag(name="identity")
    S = identity
    for _ in range(max_iter):
        previous = S
        half = plus_times(S @ P).new(name="half")
        S = Matrix(float, n, n, name="simrank_similarity")
        # `half.T` is `P.T @ previous`, as `previous` is symmetric.
        S << plus_times(half.T @ P)
        del half
        S << importance_factor * S
        S(identity.S) << identity
        change = previous.ewise_union(S, binary.minus, 0.0, 0.0).new(name="change")
        change << unary.abs(change)
        change(binary.minus) << 1e-5 * unary.abs(S).new()
        if select.valuele(change, tol).new().nvals == change.nvals:  # false for NaN
            return S
    raise failure(G, max_iter)
