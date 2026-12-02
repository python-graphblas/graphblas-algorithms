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

__all__ = ["degree_assortativity_coefficient", "degree_pearson_correlation_coefficient"]

# The dense mixing matrix NetworkX reduces has a row and a column per distinct degree; past
# this many, the coefficient is taken from the counts instead (see `_ADDITIONAL_DOCS`).
_DENSE_DEGREES = 2048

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


def _numeric_ac(M, mapping):
    """NetworkX's `_numeric_ac`, used from NetworkX so the float operations are its own."""
    try:
        from networkx.algorithms.assortativity.correlation import _numeric_ac
    except ImportError:  # pragma: no cover (NetworkX moved it)
        return None
    return _numeric_ac(M, mapping)


@can_run(_assortativity_rule)
def degree_assortativity_coefficient(G, x="out", y="in", weight=None, nodes=None):
    check_rule(_assortativity_rule, G=G, x=x, y=y, nodes=nodes)
    G = to_graph(G, weight=weight)
    is_weighted = weighted(G, weight, "degree_assortativity_coefficient", exact=True)
    if nodes is None:
        ids = np.fromiter(G._key_to_id.values(), np.int64, len(G))
        pairs = None
    else:
        keys = nbunch_keys(G, nodes)
        ids = np.array([G._key_to_id[key] for key in keys], np.int64)
        pairs = np.unique(ids)
    # NetworkX's mapping: the degrees as a set iterates them, the set filled one degree at a
    # time in node order (as by NetworkX's set comprehension).
    if G.is_directed():
        indeg = outdeg = set()
        if "in" in (x, y):
            indeg = {*algorithms.degrees(G, "in", weighted=is_weighted)[ids].tolist()}
        if "out" in (x, y):
            outdeg = {*algorithms.degrees(G, "out", weighted=is_weighted)[ids].tolist()}
        degree_set = set.union(indeg, outdeg)
    else:
        degree_set = {*algorithms.degrees(G, weighted=is_weighted)[ids].tolist()}
    mapping = {d: i for i, d in enumerate(degree_set)}
    xdeg, ydeg = degree_arrays(G, x, y, is_weighted)
    values, C = algorithms.degree_mixing_counts(G, xdeg, ydeg, pairs)
    if len(mapping) <= _DENSE_DEGREES:
        # The matrix `degree_mixing_matrix(..., mapping=mapping)` gives NetworkX.
        rows, cols, counts = C.to_coo()
        index = np.array([mapping[key] for key in values.tolist()], np.int64)
        M = np.zeros((len(mapping), len(mapping)))
        M[index[rows], index[cols]] = counts
        M = M / M.sum()
        if (rv := _numeric_ac(M, mapping)) is not None:
            return rv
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
    is_weighted = weighted(G, weight, "degree_pearson_correlation_coefficient", exact=True)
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
