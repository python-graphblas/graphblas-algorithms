from collections.abc import Iterator

import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run, iterators_read_before_sums, nbunch_keys
from .mixing import degree_mixing_matrix  # noqa: F401  (NetworkX's module has it too)
from .mixing import (
    check_rule,
    degree_arrays,
    pair_ids,
    weighted,
    xy_rule,
)
from .pairs import node_degree_xy  # noqa: F401  (NetworkX's module has it too)

__all__ = ["degree_assortativity_coefficient", "degree_pearson_correlation_coefficient"]

# A Pearson coefficient over more pairs than this is taken from the counts, not from one
# array of the pairs per end.
_PAIR_ARRAYS = 2**24


_xy_rule = xy_rule("degree_assortativity_coefficient")


def _assortativity_rule(bound):
    if (reason := _xy_rule(bound)) is not None:
        return reason
    if (nodes := bound["nodes"]) is not None:
        # NetworkX reads `nodes` twice, as `G.degree(nodes)` and as `set(nodes)`: an iterator
        # is spent by the first, and a single node gets its degree back, not pairs.
        if isinstance(nodes, Iterator):
            return "degree_assortativity_coefficient reads an iterator `nodes` twice in networkx"
        if nodes in bound["G"]:
            return "degree_assortativity_coefficient with `nodes` one node raises in networkx"
    return None


@can_run(_assortativity_rule)
def degree_assortativity_coefficient(G, x="out", y="in", weight=None, nodes=None):
    check_rule(_assortativity_rule, G=G, x=x, y=y, nodes=nodes)
    G = to_graph(G, weight=weight)
    is_weighted = weighted(G, weight, "degree_assortativity_coefficient", exact=False)
    if nodes is None:
        pairs = None
    else:
        # NetworkX takes the pairs with both ends in `nodes`, and raises what it raises here.
        pairs = np.unique([G._key_to_id[key] for key in nbunch_keys(G, nodes)]).astype(np.int64)
    # Pearson's r of the pairs, from their counts per pair of distinct degrees: NetworkX's
    # mixing matrix, reduced in closed form.
    xdeg, ydeg = degree_arrays(G, x, y, is_weighted)
    values, C = algorithms.degree_mixing_counts(G, xdeg, ydeg, pairs)
    rv = algorithms.pearson_from_counts(values, C)
    return float("nan") if rv is None else rv


_pearson_rule = xy_rule("degree_pearson_correlation_coefficient")


def _too_few_pairs(xs, ys):
    """NetworkX's answer for fewer than two pairs: nan from 3.7, SciPy's or Python's error before.

    Before 3.7 NetworkX unpacks `zip(*pairs)`, which raises ValueError with no pairs, and SciPy
    raises ValueError for one.
    """
    import networkx as nx

    if tuple(int(part) for part in nx.__version__.split(".")[:2]) >= (3, 7):
        return float("nan")
    import scipy as sp

    x, y = zip(*zip(xs.tolist(), ys.tolist(), strict=True), strict=False)
    return float(sp.stats.pearsonr(x, y)[0])


def _constant_input():
    import warnings

    import scipy as sp

    msg = "An input array is constant; the correlation coefficient is not defined."
    warnings.warn(sp.stats.ConstantInputWarning(msg), stacklevel=3)
    return float("nan")


@can_run(
    _pearson_rule, iterators_read_before_sums("degree_pearson_correlation_coefficient", "nodes")
)
def degree_pearson_correlation_coefficient(G, x="out", y="in", weight=None, nodes=None):
    check_rule(_pearson_rule, G=G, x=x, y=y)
    import scipy as sp

    G = to_graph(G, weight=weight)
    is_weighted = weighted(G, weight, "degree_pearson_correlation_coefficient", exact=False)
    ids = pair_ids(G, nodes)
    xdeg, ydeg = degree_arrays(G, x, y, is_weighted)
    if G._A.nvals <= _PAIR_ARRAYS:
        xs, ys = algorithms.degree_pairs(G, xdeg, ydeg, ids)
        if xs.size < 2:
            return _too_few_pairs(xs, ys)
        return float(sp.stats.pearsonr(xs, ys)[0])
    values, C = algorithms.degree_mixing_counts(G, xdeg, ydeg, ids)
    total = C.reduce_scalar().get(0)
    if total < 2:
        xs, ys = algorithms.degree_pairs(G, xdeg, ydeg, ids)
        return _too_few_pairs(xs, ys)
    rv = algorithms.pearson_from_counts(values, C)
    return _constant_input() if rv is None else rv
