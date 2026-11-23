"""What a graph carries through a conversion and back, checked against NetworkX's answers."""

from collections.abc import Iterable, Mapping

import numpy as np
import pytest

from graphblas_algorithms.interface import Dispatcher

nx = pytest.importorskip("networkx")


def convert(G, **kwargs):
    return Dispatcher.convert_from_nx(G, **kwargs)


def roundtrip(G, **kwargs):
    return Dispatcher.convert_to_nx(convert(G, **kwargs))


def weighted(edges, attr="weight", **graph_attrs):
    G = nx.Graph()
    G.add_edges_from((u, v, {attr: w}) for u, v, w in edges)
    G.graph.update(graph_attrs)
    return G


def numpy_scalars(val, path="", depth=0, out=None):
    """Every numpy scalar reachable from `val`, the check NetworkX's harness makes."""
    if out is None:
        out = []
    if depth > 5:
        return out
    if isinstance(val, np.number | np.bool_):
        out.append(f"{path} is {type(val).__name__}")
    elif isinstance(val, np.ndarray):
        pass
    elif isinstance(val, Mapping):
        for k, v in val.items():
            numpy_scalars(k, f"{path}.key", depth + 1, out)
            numpy_scalars(v, f"{path}[{k!r}]", depth + 1, out)
    elif isinstance(val, nx.Graph):
        numpy_scalars(val._node, f"{path}._node", depth + 1, out)
        numpy_scalars(val._adj, f"{path}._adj", depth + 1, out)
    elif isinstance(val, Iterable) and not isinstance(val, str | bytes):
        for i, x in enumerate(val):
            numpy_scalars(x, f"{path}[{i}]", depth + 1, out)
    return out


def test_an_unweighted_graph_comes_back_without_edge_data():
    """The matrix holds a structural 1 per edge; that is not an attribute."""
    G = nx.path_graph(4)
    assert sorted(roundtrip(G).edges(data=True)) == sorted(G.edges(data=True))


@pytest.mark.parametrize("attr", ["weight", "cost"])
def test_a_weighted_graph_comes_back_with_its_values_under_their_name(attr):
    G = weighted([(0, 1, 2.5), (1, 2, 3.5)], attr=attr)
    assert sorted(roundtrip(G, preserve_edge_attrs=True).edges(data=True)) == sorted(
        G.edges(data=True)
    )


@pytest.mark.parametrize("cls", ["Graph", "DiGraph"])
def test_a_graph_built_from_a_matrix_is_structural_unless_named(cls):
    import graphblas as gb

    import graphblas_algorithms as ga

    A = gb.Matrix.from_coo([0, 1], [1, 0], [2.5, 2.5], nrows=2, ncols=2)
    bare = getattr(ga, cls)(A).to_networkx()
    named = getattr(ga, cls)(A, weight="cost").to_networkx()
    assert bare.number_of_edges() == named.number_of_edges() > 0
    assert all(not data for *_e, data in bare.edges(data=True))
    assert all(data == {"cost": 2.5} for *_e, data in named.edges(data=True))


def test_the_round_trip_yields_no_numpy_scalars():
    """`to_coo` hands back numpy arrays, and NetworkX rejects a numpy scalar in a result."""
    G = weighted([(0, 1, 2), (1, 2, 3)])
    assert numpy_scalars(roundtrip(G, preserve_edge_attrs=True)) == []


def test_graph_attributes_survive_the_round_trip():
    G = nx.path_graph(3)
    G.graph.update({"name": "p", "extra": [1, 2]})
    assert roundtrip(G, preserve_graph_attrs=True).graph == G.graph


def test_edge_boundary_yields_no_numpy_scalars():
    G = weighted([(0, 1, 2), (1, 2, 3), (2, 3, 4)])
    result = list(
        Dispatcher.edge_boundary(convert(G, edge_attrs={"weight": None}), [0, 1], [2, 3], data=True)
    )
    assert result
    assert numpy_scalars(result) == []


def test_reverse_keeps_the_weight_and_materializes_the_transpose():
    from graphblas import Matrix

    G = weighted([(0, 1, 2.0), (1, 2, 3.0)]).to_directed()
    g = convert(G, preserve_edge_attrs=True)
    for copy in (True, False):
        rv = g.reverse(copy=copy)
        assert type(rv._A) is Matrix  # not a TransposedMatrix
        assert sorted(Dispatcher.convert_to_nx(rv).edges(data=True)) == sorted(
            nx.reverse(G).edges(data=True)
        )


def test_to_undirected_keeps_the_weight():
    G = weighted([(0, 1, 2.0), (1, 2, 3.0)]).to_directed()
    rv = convert(G, preserve_edge_attrs=True).to_undirected()
    assert sorted(Dispatcher.convert_to_nx(rv).edges(data=True)) == sorted(
        G.to_undirected().edges(data=True)
    )


def test_the_iso_value_cache_entry_is_written_not_read():
    """`iso_value` after `is_iso` on one graph, as two calls served one cached conversion ask."""
    G = weighted([(0, 1, 2.0), (1, 2, 3.0), (0, 2, 1.0)])
    g = convert(G, edge_attrs={"weight": None})
    assert g.get_property("is_iso") is False
    assert g.get_property("iso_value") is None


@pytest.mark.parametrize("value", [None, 2.5, 3, True, np.int64(3), np.float32(0.5)])
@pytest.mark.parametrize("attr", ["weight", "cost"])
def test_our_own_output_converts_back(value, attr):
    """What `to_networkx` emits, `from_networkx` accepts.

    NetworkX's suite builds its graphs with Python scalars, so it would not catch a numeric
    check that refused numpy scalars.
    """
    G = (
        nx.Graph([(0, 1), (1, 2)])
        if value is None
        else weighted([(0, 1, value), (1, 2, value)], attr=attr)
    )
    once = roundtrip(G, preserve_edge_attrs=True)
    assert sorted(once.edges(data=True)) == sorted(G.edges(data=True))
    twice = roundtrip(once, preserve_edge_attrs=True)
    assert sorted(twice.edges(data=True)) == sorted(G.edges(data=True))
    for _u, _v, data in twice.edges(data=True):
        for got in data.values():
            assert not isinstance(got, np.number | np.bool_), f"{got!r} is {type(got).__name__}"
