import numbers
from collections.abc import Iterator

import numpy as np
from graphblas import Matrix

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes._node_attributes import MISSING
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run, iterators_read_before_sums, nbunch_keys, reads_node_attribute
from .mixing import attribute_mixing_matrix  # noqa: F401  (NetworkX's module has it too)
from .mixing import degree_mixing_matrix  # noqa: F401  (NetworkX's module has it too)
from .mixing import (
    attribute_counts,
    carrying,
    check_rule,
    degree_arrays,
    node_attribute,
    node_attribute_rule,
    pair_ids,
    weighted,
    xy_rule,
)
from .pairs import node_degree_xy  # noqa: F401  (NetworkX's module has it too)

__all__ = [
    "attribute_assortativity_coefficient",
    "degree_assortativity_coefficient",
    "degree_pearson_correlation_coefficient",
    "numeric_assortativity_coefficient",
]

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


_attribute_rule = node_attribute_rule("attribute_assortativity_coefficient")


@can_run(_attribute_rule)
@reads_node_attribute
def attribute_assortativity_coefficient(G, attribute, nodes=None):
    """NetworkX's coefficient, taken from the counted value pairs in float64.

    With M the pairs' joint distribution, a and b its row and column sums, NetworkX's
    `attribute_ac` gives (trace(M) - sum(M @ M)) / (1 - sum(M @ M)), and sum(M @ M) is a . b.
    """
    name = "attribute_assortativity_coefficient"
    check_rule(_attribute_rule, G=G, attribute=attribute, nodes=nodes)
    G = to_graph(carrying(G, attribute, name))
    C, _ = attribute_counts(G, attribute, nodes, name)
    rows, cols, counts = C.to_coo()
    total = float(counts.sum())
    if total == 0:
        return 0.0  # NetworkX's empty matrix: (0 - 0) / (1 - 0)
    k = C.nrows
    a = np.bincount(rows, counts, k) / total
    b = np.bincount(cols, counts, k) / total
    trace = counts[rows == cols].sum() / total
    s = float(a @ b)
    if s == 1:
        return float("nan")  # one value: NetworkX's 0 / 0
    return float((trace - s) / (1 - s))


# NetworkX reads `nodes` twice, by the set of values and by `node_attribute_xy`.
_numeric_rule = node_attribute_rule("numeric_assortativity_coefficient", nodes_read_twice=True)


def _held(G, record, key, attribute, name):
    """`G.nodes[key][attribute]` as NetworkX reads it, from the values the conversion carries."""
    try:
        i = G._key_to_id[key]
    except (KeyError, TypeError):
        # NetworkX raises for a key not in the graph, and for a slice, by its own messages.
        raise NotImplementedError(f"{name} with {key!r} in `nodes` raises in networkx") from None
    value = record.objects[i]
    if value is MISSING:
        raise KeyError(attribute)
    return value


@can_run(_numeric_rule)
@reads_node_attribute
def numeric_assortativity_coefficient(G, attribute, nodes=None):
    """The Pearson correlation of the value pairs along the edges from `nodes`, in float64.

    As in NetworkX, only pairs whose two values are held by nodes in `nodes` count. NetworkX
    squares the values in their own type, so ints past about 3e9 wrap in int64 there; here
    they are floats, and the coefficient is the true one.
    """
    name = "numeric_assortativity_coefficient"
    check_rule(_numeric_rule, G=G, attribute=attribute, nodes=nodes)
    G = to_graph(carrying(G, attribute, name))
    record = node_attribute(G, attribute, name)
    # The values of `nodes`, read before their pairs, as NetworkX reads them.
    if nodes is None:
        if record.codes.nvals < len(G):
            raise KeyError(attribute)
        held = range(len(record.values))
    else:
        held = {record.index[_held(G, record, key, attribute, name)] for key in nodes}
    C, values = attribute_counts(G, attribute, nodes, name)
    if not all(isinstance(values[code], numbers.Real) for code in held):
        raise NotImplementedError(f"{name} of values that are not real numbers raises in networkx")
    x = np.full(len(values), np.nan)
    for code in held:
        x[code] = values[code]
    rows, cols, counts = C.to_coo()
    inside = np.zeros(len(values), bool)
    inside[list(held)] = True
    keep = inside[rows] & inside[cols]
    C = Matrix.from_coo(rows[keep], cols[keep], counts[keep], nrows=C.nrows, ncols=C.ncols)
    rv = algorithms.pearson_from_counts(x, C)
    return float("nan") if rv is None else rv
