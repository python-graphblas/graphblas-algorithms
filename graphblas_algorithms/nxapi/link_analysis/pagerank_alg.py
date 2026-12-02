from math import inf

import numpy as np
from graphblas import agg, binary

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
    x = G.dict_to_vector(nstart, dtype=float, name="nstart")
    p = G.dict_to_vector(personalization, dtype=float, name="personalization")
    if dangling is not None and row_sums.nvals < N:
        dangling_weights = G.dict_to_vector(dangling, dtype=float, name="dangling")
    else:
        dangling_weights = None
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


def google_matrix(
    G, alpha=0.85, personalization=None, nodelist=None, weight="weight", dangling=None
):
    G = to_graph(G, weight=weight, dtype=float)
    check_dense_nodelist(G, nodelist)
    if weight is not None and _signs(G)[1]:
        return _google_matrix_as_networkx(G, alpha, personalization, nodelist, dangling)
    p = G.dict_to_vector(personalization, dtype=float, name="personalization")
    if dangling is not None and nonzero_out_weight_sums(G._A).nvals < len(G):
        dangling_weights = G.dict_to_vector(dangling, dtype=float, name="dangling")
    else:
        dangling_weights = None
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
