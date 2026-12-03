import math
from math import inf

import numpy as np
from graphblas import Vector, agg, binary, monoid, unary

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.link_analysis.pagerank_alg import nonzero_out_weight_sums
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import _signs, check_dense_nodelist
from ..exception import PowerIterationFailedConvergence

_all = ["pagerank", "google_matrix"]


def pagerank(
    G,
    alpha=0.85,
    personalization=None,
    max_iter=100,
    tol=1e-06,
    nstart=None,
    weight="weight",
    dangling=None,
):
    G = to_graph(G, weight=weight, dtype=float)
    N = len(G)
    if N == 0:
        return {}
    row_sums = nonzero_out_weight_sums(G._A)
    if row_sums.select("==", inf).new().nvals or row_sums.select("==", -inf).new().nvals:
        # NetworkX scales a row by 1 / its sum, 0 here. NetworkX 3.6 then takes the node as
        # dangling and passes its rank on; later versions take it as not dangling, and since
        # their sparse diagonal keeps no 0, the node's rank is lost. Each answer is the other
        # version's wrong one.
        raise NotImplementedError(
            "pagerank with out-weights that sum to +inf or -inf is left to networkx"
        )
    if weight is not None and _signs(G)[1] and _out_weights_cancel_by_order(G):
        # Such a row can sum to 0 or to a small number by the order NetworkX adds in, and
        # NetworkX takes the node as dangling only where the sum is 0.
        raise NotImplementedError(
            "pagerank where a node's out-weights hold both signs, three or more of them, "
            "is left to networkx"
        )
    # We'll normalize initial, personalization, and dangling vectors later
    x = _values_at_nodes(G, nstart, "nstart")
    p = _values_at_nodes(G, personalization, "personalization")
    d = _values_at_nodes(G, dangling, "dangling")
    # NetworkX divides the dangling values by their sum even where no node dangles, and then
    # fails to converge where that sum is 0, inf or NaN: 0 times NaN is NaN
    _check_sums("pagerank", nstart=x, personalization=p, dangling=d)
    dangling_weights = d if d is not None and row_sums.nvals < N else None
    # Dividing by a sum magnifies its rounding where its values cancel, which NetworkX's own
    # rounding then decides: whether it stops, and with which ranks.
    magnified = _magnification(G._A, x, p, dangling_weights)
    if magnified > 1 and magnified > _magnification_allowed(tol):
        raise NotImplementedError(
            "pagerank where values of both signs nearly cancel is left to networkx"
        )
    try:
        result = algorithms.pagerank(
            G,
            alpha=alpha,
            personalization=p,
            max_iter=max_iter,
            tol=tol,
            nstart=x,
            dangling=dangling_weights,
            row_degrees=row_sums,
        )
    except algorithms.exceptions.ConvergenceFailure as e:
        raise PowerIterationFailedConvergence(*e.args) from e
    else:
        return G.vector_to_nodemap(result, fill_value=0.0)


def _out_weights_cancel_by_order(G):
    """Whether a node's out-weights hold both signs among three values or more.

    Only such a sum can cancel to another number in another order of addition: a sum of two
    floats does not depend on their order, adding a zero changes nothing, and sums of values of
    one sign differ by rounding only. Cached on the conversion.
    """

    def find():
        A = G._A
        below = A.select("<", 0).new().reduce_rowwise(agg.count).new()
        above = A.select(">", 0).new().reduce_rowwise(agg.count).new()
        both = below.ewise_mult(above, binary.plus).new()
        return both.select(">=", 3).new().nvals > 0

    return G._cacheit("out_weights_cancel_by_order", find)


def _values_at_nodes(G, values, name):
    """A dict's values at `G`'s nodes, as a vector; other keys are left out, as NetworkX does."""
    if values is None:
        return None
    key_to_id = G._key_to_id
    pairs = [(key_to_id[key], value) for key, value in values.items() if key in key_to_id]
    ids, at_nodes = zip(*pairs, strict=True) if pairs else ((), ())
    return Vector.from_coo(ids, at_nodes, size=len(G), dtype=float, name=name)


def _check_sums(name, **vectors):
    """Leave to NetworkX a call where one of `vectors` sums to 0, or to inf or NaN.

    NetworkX divides each by its sum: 0 makes NaN, so its iteration fails to converge (for
    `personalization` it raises ZeroDivisionError), and so does a value of inf or NaN, which
    makes NaN in `google_matrix`. Finite values whose sum only overflows give zeros there;
    such a call goes to NetworkX as well.
    """
    for key, v in vectors.items():
        if v is not None:
            total = v.reduce().get(0)
            if total == 0 or not math.isfinite(total):
                raise NotImplementedError(f"{name} where {key} sums to {total} is left to networkx")


def _magnification_allowed(tol):
    """The most rounding may be magnified, for NetworkX's answer to stay the same here.

    Rounding to within `eps` (2**-52), magnified `m` times in the ranks and `m` times again in
    the change between rounds, which stops the iteration at `N * tol`: this keeps `eps * m**2`
    at least 10**4 times below `tol`. NetworkX first gave another answer at 7 to 9 times
    `sqrt(N * tol / eps)`, 1100 to 1600 times this, on a node whose out-weights nearly cancel and
    whose two heads lead back to it, where their huge ranks cancel again.
    """
    if not tol > 0:  # NetworkX never stops: its change between rounds is never below 0
        return 0.0
    return math.sqrt(tol / np.finfo(float).eps) / 100


def _magnification(A, *vectors):
    """How much dividing by sums that cancel may magnify their rounding, at most.

    For values of both signs, the sum of their sizes over the size of their sum: in each node's
    out-weights, and in each of `vectors` given. The product of these, as a path in the graph
    may pass through every such node. 1 where nothing cancels. A row that sums to 0 dangles,
    and is not counted: the caller has left out-weights of both signs, three or more of them,
    to NetworkX (`_out_weights_cancel_by_order`), and two add to 0 in either order. It has also
    left a vector that sums to 0 to NetworkX (`_check_sums`).
    """

    def product(logs):
        return math.exp(logs) if logs < 700 else math.inf

    logs = 0.0
    for v in vectors:
        if v is not None and v.reduce(monoid.min).get(0) < 0 < v.reduce(monoid.max).get(0):
            total = v.reduce().get(0)
            logs += math.log(unary.abs(v).reduce().get(0) / abs(total))
    if A.nvals == 0 or A.reduce_scalar(monoid.min).get(0) >= 0:
        return product(logs)
    low = A.reduce_rowwise(monoid.min).new().select("<", 0).new()
    high = A.reduce_rowwise(monoid.max).new().select(">", 0).new()
    mixed = binary.pair(low & high).new()
    if mixed.nvals == 0:
        return product(logs)
    sums = A.reduce_rowwise().new(mask=mixed.S)
    sizes = unary.abs(A).reduce_rowwise().new(mask=sums.select("!=", 0).new().S)
    _, ratios = binary.truediv(sizes & unary.abs(sums)).new().to_coo()
    return product(logs + float(np.log(ratios).sum()))


def google_matrix(
    G, alpha=0.85, personalization=None, nodelist=None, weight="weight", dangling=None
):
    G = to_graph(G, weight=weight, dtype=float)
    check_dense_nodelist(G, nodelist)
    if weight is not None and _signs(G)[1]:
        return _google_matrix_as_networkx(G, alpha, personalization, nodelist, dangling)
    p = _values_at_nodes(G, personalization, "personalization")
    if dangling is not None and nonzero_out_weight_sums(G._A).nvals < len(G):
        dangling_weights = _values_at_nodes(G, dangling, "dangling")
    else:
        dangling_weights = None
    _check_sums("google_matrix", personalization=p, dangling=dangling_weights)
    rv = algorithms.google_matrix(
        G,
        alpha=alpha,
        personalization=p,
        nodelist=nodelist,
        dangling=dangling_weights,
    )
    return rv.to_dense(fill_value=0)


def _google_matrix_as_networkx(G, alpha, personalization, nodelist, dangling):
    """NetworkX's own arithmetic on the same dense array, for weights of both signs.

    A row whose weights cancel sums to 0, which NetworkX takes as dangling, or to a small
    number that it divides by, as its NumPy sums round in their own order. So the row sums and
    everything after them are NetworkX's, on the array `nx.to_numpy_array` gives.
    """
    if nodelist is None:
        nodelist = list(G)
    ids = G.list_to_ids(nodelist)
    A = G._A[ids, ids].new(float).to_dense(fill_value=0.0)
    N = len(G)
    if personalization is None:
        p = np.repeat(1.0 / N, N)
    else:
        p = np.array([personalization.get(n, 0) for n in nodelist], dtype=float)
        if p.sum() == 0:
            raise ZeroDivisionError
        p /= p.sum()
    if dangling is None:
        dangling_weights = p
    else:
        dangling_weights = np.array([dangling.get(n, 0) for n in nodelist], dtype=float)
        dangling_weights /= dangling_weights.sum()
    dangling_nodes = np.where(A.sum(axis=1) == 0)[0]
    A[dangling_nodes] = dangling_weights
    A /= A.sum(axis=1)[:, np.newaxis]
    return alpha * A + (1 - alpha) * p
