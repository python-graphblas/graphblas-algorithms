import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run

__all__ = ["degree_mixing_dict", "degree_mixing_matrix"]


def _is_degree_kind(value):
    return isinstance(value, str) and value in {"in", "out"}


def xy_rule(name):
    """The `can_run` rule of the names that pair an x-degree with a y-degree along each edge."""

    def hook(bound):
        # NetworkX looks a directed graph's `x` and `y` up in {"out": ..., "in": ...}.
        if bound["G"].is_directed() and not (
            _is_degree_kind(bound["x"]) and _is_degree_kind(bound["y"])
        ):
            return f"{name} with an `x` or `y` other than 'in' or 'out' raises in networkx"
        return None

    return hook


def check_rule(rule, **arguments):
    # A direct call does not pass through `can_run`.
    if (reason := rule(arguments)) is not None:
        raise NotImplementedError(reason)


def weighted(G, weight, name, *, exact):
    """Whether the converted `G`'s degrees add the values of `weight` rather than count edges.

    With `exact`, float weights must add without rounding (`sums_are_exact`): the name's
    answer then has the weighted degrees as keys, so which degrees are equal decides which
    keys and counts there are, and a sum rounded otherwise than NetworkX rounds it would be a
    different key. A name whose answer is a float of the degrees takes them as they round.
    """
    if weight is None or G._weight is None:
        return False
    if G._A.dtype.np_type.kind == "c":
        raise NotImplementedError(f"{name} with complex weights is left to networkx")
    if exact and not algorithms.sums_are_exact(G, 2):
        raise NotImplementedError(
            f"{name} needs the weighted degrees exactly as networkx adds them, and these "
            "float weights round differently in another order; networkx serves it"
        )
    return True


def pair_ids(G, nodes):
    """The ids of `set(nodes)`, as NetworkX's `node_degree_xy` takes `nodes`; None for None."""
    if nodes is None:
        return None
    key_to_id = G._key_to_id
    members = set(nodes)  # raising what NetworkX raises
    return np.array(sorted(key_to_id[key] for key in members if key in key_to_id), np.int64)


def degree_arrays(G, x, y, is_weighted):
    """The x-degree and y-degree of each node by id; both are the degree when undirected."""
    if not G.is_directed():
        deg = algorithms.degrees(G, weighted=is_weighted)
        return deg, deg
    xdeg = algorithms.degrees(G, x, weighted=is_weighted)
    ydeg = xdeg if y == x else algorithms.degrees(G, y, weighted=is_weighted)
    return xdeg, ydeg


def mixing_counts(G, x, y, weight, nodes, name):
    """The counted degree pairs of the converted `G`, as `degree_mixing_counts` gives them."""
    xdeg, ydeg = degree_arrays(G, x, y, weighted(G, weight, name, exact=True))
    return algorithms.degree_mixing_counts(G, xdeg, ydeg, pair_ids(G, nodes))


def _mixing_dict(values, C, normalized=False):
    """NetworkX's `mixing_dict` of the counted pairs, its keys in sorted order.

    As there, each degree met at either end of a pair is a key, with an empty dict if it is
    never an x-degree, and `normalized` divides each count by the number of pairs.
    """
    rows, cols, counts = C.to_coo()
    keys = values.tolist()
    rv = {keys[i]: {} for i in np.union1d(rows, cols).tolist()}
    total = float(counts.sum())
    for i, j, count in zip(rows.tolist(), cols.tolist(), counts.tolist(), strict=True):
        rv[keys[i]][keys[j]] = count / total if normalized else count
    return rv


def _regular(mapping):
    """True for a dict sending its keys to 0, 1, ..., len - 1, each once."""
    if type(mapping) is not dict:
        return False
    indices = list(mapping.values())
    return all(type(i) is int for i in indices) and sorted(indices) == list(range(len(indices)))


_xy_rule = xy_rule("degree_mixing_matrix")
_dict_rule = xy_rule("degree_mixing_dict")


@can_run(_dict_rule)
def degree_mixing_dict(G, x="out", y="in", weight=None, nodes=None, normalized=False):
    check_rule(_dict_rule, G=G, x=x, y=y)
    G = to_graph(G, weight=weight)
    values, C = mixing_counts(G, x, y, weight, nodes, "degree_mixing_dict")
    return _mixing_dict(values, C, normalized)


@can_run(_xy_rule)
def degree_mixing_matrix(
    G, x="out", y="in", weight=None, nodes=None, normalized=True, mapping=None
):
    check_rule(_xy_rule, G=G, x=x, y=y)
    G = to_graph(G, weight=weight)
    values, C = mixing_counts(G, x, y, weight, nodes, "degree_mixing_matrix")
    rows, cols, counts = C.to_coo()
    if mapping is None:
        # NetworkX's own numbering is arbitrary (a set's order); here the degrees are numbered
        # in increasing order.
        present = np.union1d(rows, cols)
        index = np.full(values.size, -1, np.int64)
        index[present] = np.arange(present.size)
        size = present.size
    elif _regular(mapping):
        index = np.array([mapping.get(key, -1) for key in values.tolist()], np.int64)
        size = len(mapping)
    else:
        from networkx.utils import dict_to_numpy_array

        a = dict_to_numpy_array(_mixing_dict(values, C), mapping=mapping)
        return a / a.sum() if normalized else a
    i = index[rows]
    j = index[cols]
    keep = (i >= 0) & (j >= 0)
    a = np.zeros((size, size))
    a[i[keep], j[keep]] = counts[keep]
    if normalized:
        a = a / a.sum()
    return a


# NetworkX's module has it too. Imported last: `pairs` takes the helpers above from here.
from .pairs import node_degree_xy  # noqa: E402, F401  isort:skip
