import itertools
from collections.abc import Iterator

import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run

__all__ = ["degree_mixing_matrix"]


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
    answer then has the weighted degrees as keys, or depends on which are equal, and a sum
    rounded otherwise than NetworkX rounds it would be a different key.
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


def _mixing_dict(values, C):
    """NetworkX's `mixing_dict` of the counted pairs, with its contents but not its key order.

    As there, each degree met at either end of a pair is a key, with an empty dict if it is
    never an x-degree. NetworkX's keys come in the order it meets them along each node's
    adjacency, which a matrix does not keep, so `degree_mixing_dict` is not served; this
    feeds `dict_to_numpy_array`, which reads the dict by key.
    """
    rows, cols, counts = C.to_coo()
    keys = values.tolist()
    rv = {keys[i]: {} for i in np.union1d(rows, cols).tolist()}
    for i, j, count in zip(rows.tolist(), cols.tolist(), counts.tolist(), strict=True):
        rv[keys[i]][keys[j]] = count
    return rv


def _set_slots(s):
    """The size of CPython's hash table for the set `s`, or None if it cannot be told.

    `sys.getsizeof` counts the table past the 8 slots a set holds inline, at 16 bytes a slot
    (a key and its hash).
    """
    import sys

    try:
        extra = sys.getsizeof(s) - sys.getsizeof(set())
    except TypeError:  # pragma: no cover (not CPython)
        return None
    slots, rest = divmod(extra, 16)
    if extra == 0:
        slots = 8
    if rest or slots < 8 or slots & (slots - 1) or slots <= len(s):
        return None  # pragma: no cover (a layout not understood here)
    return slots


def _order_of_any_set(keys):
    """The order every Python set of `keys` iterates them in, or None if it depends on the filling.

    CPython puts each element at slot `hash(key) & (slots - 1)` unless an element already
    there sent it on, and the number of slots depends only on how many elements were added.
    When no two keys want one slot, then, the order is the same however the set was filled:
    NetworkX's, though it fills its set in the order it meets the degrees along each node's
    adjacency, which a matrix does not keep.

    This reading of the layout was checked against sets filled in shuffled orders, as
    NetworkX fills its own, on CPython 3.10 to 3.15 (3.14 free-threaded too); a layout
    `_set_slots` does not recognize is declined, not guessed at.
    """
    s = set(keys)
    slots = _set_slots(s)
    if slots is None:
        return None  # pragma: no cover
    order = list(s)
    homes = [hash(key) & (slots - 1) for key in order]
    if any(a >= b for a, b in itertools.pairwise(homes)):
        return None  # two keys want one slot (or the layout is not this one)
    return order


def _regular(mapping):
    """True for a dict sending its keys to 0, 1, ..., len - 1, each once."""
    if type(mapping) is not dict:
        return False
    indices = list(mapping.values())
    return all(type(i) is int for i in indices) and sorted(indices) == list(range(len(indices)))


_xy_rule = xy_rule("degree_mixing_matrix")


def _degree_mixing_matrix_rule(bound):
    if (reason := _xy_rule(bound)) is not None:
        return reason
    # Without `mapping` the call may be left to NetworkX after `nodes` is read (see below),
    # and NetworkX would then get an iterator already spent.
    if bound["mapping"] is None and isinstance(bound["nodes"], Iterator):
        return "degree_mixing_matrix with an iterator `nodes` and no `mapping` is left to networkx"
    return None


@can_run(_degree_mixing_matrix_rule)
def degree_mixing_matrix(
    G, x="out", y="in", weight=None, nodes=None, normalized=True, mapping=None
):
    check_rule(_degree_mixing_matrix_rule, G=G, x=x, y=y, nodes=nodes, mapping=mapping)
    G = to_graph(G, weight=weight)
    values, C = mixing_counts(G, x, y, weight, nodes, "degree_mixing_matrix")
    rows, cols, counts = C.to_coo()
    if mapping is None:
        present = np.union1d(rows, cols)
        order = _order_of_any_set(values[present].tolist())
        if order is None:
            raise NotImplementedError(
                "degree_mixing_matrix without `mapping` numbers these degrees in an order that "
                "depends on the graph's adjacency order; networkx serves it"
            )
        position = {key: i for i, key in enumerate(order)}
        index = np.full(values.size, -1, np.int64)
        index[present] = [position[key] for key in values[present].tolist()]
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
