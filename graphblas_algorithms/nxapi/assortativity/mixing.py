from collections.abc import Iterator

import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run, reads_node_attribute

__all__ = [
    "attribute_mixing_dict",
    "attribute_mixing_matrix",
    "degree_mixing_dict",
    "degree_mixing_matrix",
]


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
    """NetworkX's `mixing_dict` of the counted pairs, its keys in the order of `values`.

    As there, each value (a degree or an attribute's value) met at either end of a pair is a
    key, with an empty dict if it is never an x-value, and `normalized` divides each count by
    the number of pairs. NetworkX's keys come in the order it meets them along each node's
    adjacency, which a matrix does not keep; here the degrees come in increasing order, and an
    attribute's values by code.
    """
    rows, cols, counts = C.to_coo()
    keys = values.tolist() if isinstance(values, np.ndarray) else values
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


def node_attribute_rule(name, *, nodes_read_twice=False, param="attribute"):
    """The `can_run` rule of the names that read the node attribute their `param` names."""

    def hook(bound):
        import networkx as nx

        attribute = bound[param]
        if attribute is None or callable(attribute):
            # NetworkX's conversion then carries no attribute, or every one.
            return f"{name} with `{param}` {attribute!r} is left to networkx"
        try:
            hash(attribute)
        except TypeError:
            return f"{name} with an unhashable `{param}` raises in networkx"
        G = bound["G"]
        cls = type(G)
        if hasattr(G, "_adj") and (
            cls.adjacency is not nx.Graph.adjacency or cls.nodes is not nx.Graph.nodes
        ):
            return (
                f"{name} walks the adjacency and nodes {cls.__name__} reports; networkx "
                "serves it"
            )
        if nodes_read_twice and isinstance(bound["nodes"], Iterator):
            return f"{name} reads an iterator `nodes` twice in networkx"
        return None

    return hook


def carrying(G, attribute, name):
    """A NetworkX `G` converted with `attribute`, as NetworkX converts it for `name`.

    For a direct call; through the dispatcher NetworkX has converted the graph already, and
    any other graph is returned as it is.
    """
    if not hasattr(G, "_adj"):
        return G
    from graphblas_algorithms.interface import Dispatcher

    return Dispatcher.convert_from_nx(G, node_attrs={attribute: None}, name=name)


def node_attribute(G, attribute, name):
    """The conversion's record of `attribute` (`NodeAttribute`).

    A graph not converted for a name that reads it carries none, such as this backend's own
    graph or a conversion cached for a name that asked for every attribute; NetworkX answers.
    """
    record = G._node_attributes.get(attribute)
    if record is None:
        raise NotImplementedError(
            f"{name} needs node attribute {attribute!r} from the conversion of a NetworkX "
            "graph, and this graph does not carry it; networkx serves it"
        )
    return record


def stream_codes(record):
    """Each node's code as NetworkX's mixing meets it, and the value of each code.

    NetworkX reads a node without the attribute as None, which is then one value with a None
    that a node holds.
    """
    codes = record.codes.to_dense(fill_value=-1, dtype=np.int64)
    values = record.values
    missing = codes < 0
    if missing.any():
        none = record.index.get(None)
        if none is None:
            none = len(values)
            values = [*values, None]
        codes[missing] = none
    return codes, values


def attribute_counts(G, attribute, nodes, name):
    """The counted value pairs of the converted `G`, the codes' values, and each node's code.

    `C[i, j]` pairs have the values `values[i]` and `values[j]`, along the edges from `nodes`.
    """
    record = node_attribute(G, attribute, name)
    codes, values = stream_codes(record)
    C = algorithms.attribute_mixing_counts(G, codes, len(values), pair_ids(G, nodes))
    return C, values


def attribute_mixing(G, attribute, nodes, mapping, normalized, name):
    """NetworkX's `attribute_mixing_matrix` of the converted `G`.

    Without `mapping`, NetworkX numbers the values it meets as a set of them iterates, which its
    documentation leaves arbitrary; here they are numbered in the order nodes first hold them,
    a value no node holds (None, for a node without the attribute) last.
    """
    # Before `nodes` is read: an iterator then reaches NetworkX unspent.
    try:
        len(mapping) if mapping is not None else None
    except TypeError:
        raise NotImplementedError(f"{name} with this `mapping` raises in networkx") from None
    C, values = attribute_counts(G, attribute, nodes, name)
    if mapping is None:
        rows, cols, _ = C.to_coo(values=False)
        met = np.union1d(rows, cols)
        index = np.full(len(values), -1, np.int64)
        index[met] = np.arange(met.size)
        size = met.size
    elif _regular(mapping):
        index = np.array([mapping.get(value, -1) for value in values], np.int64)
        size = len(mapping)
    else:
        from networkx.utils import dict_to_numpy_array

        a = dict_to_numpy_array(_mixing_dict(values, C), mapping=mapping)
        return a / a.sum() if normalized else a
    rows, cols, counts = C.to_coo()
    i = index[rows]
    j = index[cols]
    keep = (i >= 0) & (j >= 0)
    a = np.zeros((size, size))
    a[i[keep], j[keep]] = counts[keep]
    if normalized:
        a = a / a.sum()
    return a


_attribute_mixing_rule = node_attribute_rule("attribute_mixing_matrix")


@can_run(_attribute_mixing_rule)
@reads_node_attribute
def attribute_mixing_matrix(G, attribute, nodes=None, mapping=None, normalized=True):
    check_rule(_attribute_mixing_rule, G=G, attribute=attribute, nodes=nodes)
    G = to_graph(carrying(G, attribute, "attribute_mixing_matrix"))
    return attribute_mixing(G, attribute, nodes, mapping, normalized, "attribute_mixing_matrix")


_attribute_mixing_dict_rule = node_attribute_rule("attribute_mixing_dict")


@can_run(_attribute_mixing_dict_rule)
@reads_node_attribute
def attribute_mixing_dict(G, attribute, nodes=None, normalized=False):
    name = "attribute_mixing_dict"
    check_rule(_attribute_mixing_dict_rule, G=G, attribute=attribute, nodes=nodes)
    G = to_graph(carrying(G, attribute, name))
    C, values = attribute_counts(G, attribute, nodes, name)
    rv = _mixing_dict(values, C)
    if normalized:
        total = float(C.reduce_scalar().get(0))
        for counts in rv.values():
            for key in counts:
                counts[key] /= total
    return rv


# NetworkX's module has them too. Imported last: `pairs` takes the helpers above from here.
from .pairs import node_attribute_xy, node_degree_xy  # noqa: E402, F401  isort:skip
