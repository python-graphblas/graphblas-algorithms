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


def extra_args(name, otherwise=()):
    """The extra positional arguments `name` needs, or `otherwise` for one that needs none."""
    return {"ego_graph": (1,), "k_truss": (3,)}.get(name, otherwise)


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


@pytest.mark.parametrize("cls", ["Graph", "DiGraph"])
def test_to_networkx_writes_bare_edges_when_asked_for_no_attribute(cls):
    """`edge_attribute=None` has meant bare edges since the method was added."""
    import graphblas_algorithms as ga

    G = weighted([(0, 1, 2.5)])
    g = getattr(ga, cls).from_networkx(G.to_directed() if cls == "DiGraph" else G, weight="weight")
    assert all(not data for *_e, data in g.to_networkx(edge_attribute=None).edges(data=True))
    assert all(not data for *_e, data in g.to_networkx(None).edges(data=True))
    assert all(data == {"weight": 2.5} for *_e, data in g.to_networkx().edges(data=True))
    assert all(data == {"w": 2.5} for *_e, data in g.to_networkx("w").edges(data=True))


def test_the_round_trip_yields_no_numpy_scalars():
    """`to_coo` hands back numpy arrays, and NetworkX rejects a numpy scalar in a result."""
    G = weighted([(0, 1, 2), (1, 2, 3)])
    assert numpy_scalars(roundtrip(G, preserve_edge_attrs=True)) == []


def test_graph_attributes_survive_the_round_trip():
    G = nx.path_graph(3)
    G.graph.update({"name": "p", "extra": [1, 2]})
    assert roundtrip(G, preserve_graph_attrs=True).graph == G.graph


@pytest.mark.parametrize(
    "name",
    ["complement", "compose", "disjoint_union", "ego_graph", "intersection", "k_truss", "reverse"],
)
def test_no_numpy_scalar_escapes(name):
    """NetworkX's test harness rejects a numpy scalar anywhere in a result."""
    G = weighted([(0, 1, 2), (1, 2, 3), (0, 2, 4), (2, 3, 5), (0, 3, 6), (1, 3, 7)])
    args = extra_args(name)
    if name in {"compose", "disjoint_union", "intersection"}:
        args = (convert(G.copy(), preserve_edge_attrs=True),)
    graph = G.to_directed() if name == "reverse" else G
    result = getattr(Dispatcher, name)(convert(graph, preserve_edge_attrs=True), *args)
    assert numpy_scalars(Dispatcher.convert_to_nx(result)) == []


def test_edge_boundary_yields_no_numpy_scalars():
    G = weighted([(0, 1, 2), (1, 2, 3), (2, 3, 4)])
    result = list(
        Dispatcher.edge_boundary(convert(G, edge_attrs={"weight": None}), [0, 1], [2, 3], data=True)
    )
    assert result
    assert numpy_scalars(result) == []


@pytest.mark.parametrize(
    ("name", "second"),
    [
        ("union", "disjoint"),
        ("disjoint_union", "disjoint"),
        ("compose", "overlapping"),
        ("intersection", "same"),
        ("difference", "same"),
        ("symmetric_difference", "same"),
        ("complement", None),
        ("ego_graph", None),
        ("k_truss", None),
    ],
)
def test_edge_data_matches_networkx(name, second):
    """Whether a result keeps its inputs' edge data is NetworkX's decision, not ours."""
    A = weighted([(0, 1, 2.0), (1, 2, 3.0), (0, 2, 4.0), (2, 3, 5.0), (0, 3, 6.0), (1, 3, 7.0)])
    B = {
        "disjoint": weighted([(10, 11, 8.0), (11, 12, 9.0)]),
        # The same node set: difference and symmetric_difference need one.
        "same": weighted([(0, 1, 8.0), (1, 2, 9.0), (2, 3, 10.0), (0, 3, 11.0)]),
        "overlapping": weighted([(0, 1, 8.0), (3, 4, 9.0), (4, 5, 10.0)]),
        None: None,
    }[second]
    extra_nx = extra_args(name, () if B is None else (B,))
    extra_gb = (convert(B, preserve_edge_attrs=True),) if B is not None else extra_args(name)
    expected = sorted(getattr(nx, name)(A, *extra_nx).edges(data=True))
    got = sorted(
        Dispatcher.convert_to_nx(
            getattr(Dispatcher, name)(convert(A, preserve_edge_attrs=True), *extra_gb)
        ).edges(data=True)
    )
    assert got == expected


@pytest.mark.parametrize("name", ["union", "disjoint_union", "compose", "ego_graph", "k_truss"])
def test_graph_attributes_match_networkx(name):
    A = weighted(
        [(0, 1, 2.0), (1, 2, 3.0), (0, 2, 4.0), (2, 3, 5.0), (0, 3, 6.0), (1, 3, 7.0)],
        name="A",
        only_a=1,
        shared="A",
    )
    B = weighted([(10, 11, 8.0), (11, 12, 9.0)], name="B", only_b=2, shared="B")
    extra_nx = extra_args(name, (B,))
    extra_gb = extra_args(name, (convert(B, preserve_edge_attrs=True, preserve_graph_attrs=True),))
    a = convert(A, preserve_edge_attrs=True, preserve_graph_attrs=True)
    expected = getattr(nx, name)(A, *extra_nx).graph
    assert Dispatcher.convert_to_nx(getattr(Dispatcher, name)(a, *extra_gb)).graph == expected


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


@pytest.mark.parametrize("reciprocal", [False, True])
def test_to_undirected_is_symmetric_when_the_two_directions_differ(reciprocal):
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 2.0), (1, 0, 3.0), (2, 1, 4.0), (1, 2, 5.0), (2, 2, 6.0)])
    G.add_weighted_edges_from([(0, 2, 7.0), (3, 0, 8.0)])
    rv = convert(G, preserve_edge_attrs=True).to_undirected(reciprocal=reciprocal)
    assert rv._A.isequal(rv._A.T.new())
    assert nx.utils.graphs_equal(
        Dispatcher.convert_to_nx(rv), G.to_undirected(reciprocal=reciprocal)
    )


@pytest.mark.parametrize("name", ["union", "disjoint_union", "compose"])
def test_inputs_that_disagree_about_the_weight_are_declined(name):
    """One matrix value per node pair cannot be both a weight and no weight at all."""
    A = convert(weighted([(0, 1, 2.0)]), preserve_edge_attrs=True)
    bare = convert(nx.Graph([(10, 11)]), preserve_edge_attrs=True)
    other_name = convert(weighted([(10, 11, 3.0)], attr="cost"), preserve_edge_attrs=True)
    for B in (bare, other_name):
        with pytest.raises(NotImplementedError, match="two kinds of edge"):
            getattr(Dispatcher, name)(A, B)


def test_full_join_of_weighted_graphs_is_declined():
    """NetworkX gives the edges it adds no data, so the result has two kinds of edge."""
    A = weighted([(0, 1, 2.0)])
    B = weighted([(10, 11, 3.0)])
    assert any(not d for _u, _v, d in nx.full_join(A, B).edges(data=True))
    with pytest.raises(NotImplementedError, match="carry no weight"):
        Dispatcher.full_join(
            convert(A, preserve_edge_attrs=True), convert(B, preserve_edge_attrs=True)
        )
    # Unweighted inputs still join.
    plain = Dispatcher.full_join(convert(nx.Graph([(0, 1)])), convert(nx.Graph([(10, 11)])))
    # frozensets: the two list an undirected edge's endpoints in different orders.
    assert {frozenset(e) for e in Dispatcher.convert_to_nx(plain).edges} == {
        frozenset(e) for e in nx.full_join(nx.Graph([(0, 1)]), nx.Graph([(10, 11)])).edges
    }


def test_a_graph_of_two_kinds_of_edge_is_declined_at_conversion():
    """`preserve_edge_attrs` is NetworkX asking us to carry the edge data through."""
    mixed = nx.Graph([(0, 1, {"weight": 5}), (1, 2, {})])
    with pytest.raises(NotImplementedError, match="some carry nothing"):
        convert(mixed, preserve_edge_attrs=True)
    two = nx.Graph([(0, 1, {"weight": 5, "color": "red"})])
    with pytest.raises(NotImplementedError, match="one value per node pair"):
        convert(two, preserve_edge_attrs=True)


def test_a_scalar_returning_name_is_not_declined_for_carrying_attributes():
    """The refusal is for a result that would carry the data; a count per node carries none."""
    mixed = nx.Graph([(0, 1, {"weight": 5}), (1, 2, {})])
    # A count per node, not merely something: `is not None` would hold for a Vector too.
    assert dict(Dispatcher.triangles(convert(mixed))) == nx.triangles(mixed)
    assert convert(mixed)._weight is None


def node_attributed(edges):
    G = nx.Graph(edges)
    for n in G:
        G.nodes[n]["colour"] = f"c{n}"
    return G


@pytest.mark.parametrize(
    ("name", "make"),
    [
        ("reverse", lambda: weighted([(0, 1, 2.0), (1, 2, 3.0)]).to_directed()),
        ("complement", lambda: node_attributed([(0, 1), (1, 2), (0, 2), (2, 3)])),
        ("ego_graph", lambda: weighted([(0, 1, 2.0), (1, 2, 3.0)])),
        ("k_truss", lambda: node_attributed([(0, 1), (1, 2), (0, 2), (2, 3)])),
    ],
)
def test_a_graph_returning_call_agrees_with_networkx(name, make, graphblas_generators):
    """Agreement with NetworkX, whether this backend serves the call or declines it."""
    args = extra_args(name)
    # `backend="networkx"` for the expectation: the fixture has put this backend in the
    # priority, so a bare call would compare our answer with itself.
    expected = getattr(nx, name)(make(), *args, backend="networkx")
    result = Dispatcher.convert_to_nx(getattr(nx, name)(make(), *args))
    assert sorted(result.edges(data=True)) == sorted(expected.edges(data=True))
    assert result.graph == expected.graph


@pytest.mark.parametrize("name", ["reverse", "union", "compose", "ego_graph", "k_truss"])
def test_a_graph_returning_call_refuses_data_it_cannot_rebuild(name):
    """The converter refuses for a name whose result keeps its input's data.

    Whatever preserve flag it is passed: here none.
    """
    two_attrs = nx.Graph([(0, 1, {"weight": 1.0, "colour": "red"})])
    with pytest.raises(NotImplementedError, match="cannot carry the edge attributes"):
        convert(two_attrs, name=name)
    with pytest.raises(NotImplementedError, match="node attributes"):
        convert(node_attributed([(0, 1), (1, 2)]), name=name)
    # A name whose result is not a graph is not refused for the same input. `is not None`
    # would hold for any object, so check that the structure came through and the node
    # attributes did not.
    attributed = node_attributed([(0, 1), (1, 2)])
    kept = Dispatcher.convert_to_nx(convert(attributed, name="triangles"))
    assert set(kept) == set(attributed)
    assert sorted(kept.edges) == sorted(attributed.edges)
    assert all(not data for _n, data in kept.nodes(data=True))


_REBUILT = {
    "compose": lambda G: (G, nx.relabel_nodes(G, {0: 0, 1: 11, 2: 12})),
    "disjoint_union": lambda G: (G, G),
    "ego_graph": lambda G: (G, 1),
    "k_core": lambda G: (G,),
    "k_corona": lambda G: (G, 2),
    "k_crust": lambda G: (G, 2),
    "k_shell": lambda G: (G,),
    "k_truss": lambda G: (G, 2),
    "reverse": lambda G: (G.to_directed(),),
    "union": lambda G: (G, nx.relabel_nodes(G, {0: 10, 1: 11, 2: 12})),
}


@pytest.mark.parametrize("name", sorted(_REBUILT))
def test_mixed_int_and_float_weights_come_back_as_floats(name):
    """The rebuilt graph's matrix holds one type, as these names' `additional_docs` say."""
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 1), (1, 2, 2.5), (0, 2, 3)])
    expected = getattr(nx, name)(*_REBUILT[name](G))
    args = [
        convert(a, preserve_edge_attrs=True) if isinstance(a, nx.Graph) else a
        for a in _REBUILT[name](G)
    ]
    got = Dispatcher.convert_to_nx(getattr(Dispatcher, name)(*args))
    assert sorted(got.edges(data="weight")) == sorted(expected.edges(data="weight"))
    assert {type(w) for _u, _v, w in got.edges(data="weight")} == {float}
    assert {type(w) for _u, _v, w in expected.edges(data="weight")} == {int, float}


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        ([1, 2], [1, 2]),
        ([1.0, 2.5], [1.0, 2.5]),
        ([True, False], [True, False]),
        ([1, 2.5], [1.0, 2.5]),
        ([2**62 + 1, 2], [2**62 + 1, 2]),
        ([True, 2], [1, 2]),
        ([True, 2.5], [1.0, 2.5]),
        ([np.int32(1), 2], [1, 2]),
        ([np.float32(1.5), np.float32(2.5)], [1.5, 2.5]),
    ],
    ids=[
        "int",
        "float",
        "bool",
        "int and float",
        "a big int and an int",
        "bool and int",
        "bool and float",
        "numpy int",
        "numpy float",
    ],
)
def test_a_rebuilt_graph_s_weights_take_one_type(weights, expected):
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, weights[0]), (1, 2, weights[1])])
    got = Dispatcher.convert_to_nx(Dispatcher.reverse(convert(G, preserve_edge_attrs=True)))
    got = [w for _v, _u, w in sorted(got.edges(data="weight"))]
    assert got == expected
    assert [type(w) for w in got] == [type(w) for w in expected]


def test_a_big_int_beside_a_float_is_left_to_networkx():
    """One type for both would be a float, which cannot hold 2**62 + 1, as the note says."""
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 2**62 + 1), (1, 2, 1.5)])
    with pytest.raises(NotImplementedError, match="would change those ints"):
        convert(G, preserve_edge_attrs=True, name="reverse")


def test_every_graph_returning_name_that_serves_weights_documents_their_type():
    from _nx_graphblas import get_info
    from _nx_graphblas.core import _ONE_WEIGHT_TYPE
    from graphblas_algorithms.interface import _declared

    functions = get_info()["functions"]
    # full_join leaves a weighted graph to NetworkX (test_full_join_of_weighted_graphs_is_declined).
    names = {name for name in functions if _declared(name).rebuilds_input} - {"full_join"}
    assert set(_REBUILT) <= names
    undocumented = [
        name
        for name in sorted(names)
        if _ONE_WEIGHT_TYPE not in functions[name].get("additional_docs", "")
    ]
    assert not undocumented


@pytest.mark.parametrize("data", [True, "cost"])
def test_node_attributes_are_refused_only_for_a_result_that_would_keep_them(data):
    """`edge_boundary(data=...)` asks for the edge data too, but returns edges, not a graph."""
    G = weighted([(0, 1, 3.0), (1, 2, 4.0)], attr="cost")
    G.nodes[0]["colour"] = "red"
    assert convert(G, preserve_edge_attrs=True, name="edge_boundary")._weight == "cost"
    expected = sorted(nx.edge_boundary(G, [0], data=data, backend="networkx"))
    assert Dispatcher.can_run("edge_boundary", (G, [0]), {"data": data}) is True
    assert sorted(nx.edge_boundary(G, [0], data=data, backend="graphblas")) == expected
    # The other side: a result that is a graph keeps them in NetworkX, so it is refused.
    with pytest.raises(NotImplementedError, match="node attributes"):
        convert(G, preserve_edge_attrs=True, preserve_node_attrs=True, name="k_truss")
    assert isinstance(Dispatcher.can_run("k_truss", (G, 2), {}), str)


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


def test_a_backend_graph_survives_a_second_dispatched_call(graphblas_generators):
    """`nx.reverse(nx.reverse(G))` through the backend, the shape a cached conversion takes."""
    G = weighted([(0, 1, 2.0), (1, 2, 3.0)]).to_directed()
    expected = nx.reverse(nx.reverse(G, backend="networkx"), backend="networkx")
    once = nx.reverse(G)  # a backend graph, which the second call takes as its input
    twice = Dispatcher.convert_to_nx(nx.reverse(once))
    assert sorted(twice.edges(data=True)) == sorted(expected.edges(data=True))


def _cost_weighted(directed=False):
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_weighted_edges_from([(0, 1, 2.5), (1, 2, 3.5), (0, 2, 4.5), (2, 3, 1.5)], weight="cost")
    return G


_DIRECT_CALLS = {
    "k_truss": (_cost_weighted, (3,)),
    "reverse": (lambda: _cost_weighted(directed=True), ()),
    "ego_graph": (_cost_weighted, (0,)),
    "compose": (_cost_weighted, (_cost_weighted(),)),
}


@pytest.mark.parametrize("name", sorted(_DIRECT_CALLS))
def test_a_direct_call_carries_the_data_the_dispatched_one_does(name):
    """A wrapper reached without the dispatcher converts the graph itself, values and all."""
    from graphblas_algorithms import nxapi

    build, args = _DIRECT_CALLS[name]
    expected = getattr(nx, name)(build(), *args, backend="networkx")
    direct = Dispatcher.convert_to_nx(getattr(nxapi, name)(build(), *args))
    assert sorted(direct.edges(data=True)) == sorted(expected.edges(data=True))


def test_a_conversion_for_an_attribute_no_edge_carries_is_unweighted():
    """NetworkX reads a missing attribute as 1; a graph rebuilt from it must not gain one."""
    converted = convert(nx.path_graph(3), edge_attrs={"weight": 1})
    assert converted._weight is None
    assert all(not data for _u, _v, data in Dispatcher.convert_to_nx(converted).edges(data=True))


@pytest.mark.parametrize(
    ("name", "args", "make"),
    [
        ("reverse", (), lambda: nx.DiGraph([(0, 1, {"weight": 1.0, "cost": 2.0})])),
        ("k_truss", (3,), lambda: nx.Graph([(0, 1, {"weight": 1.0}), (1, 2), (0, 2)])),
    ],
    ids=["two attributes", "an attribute on some edges"],
)
def test_a_direct_call_refuses_the_graphs_the_dispatcher_refuses(name, args, make):
    """One matrix value per edge cannot carry these, and the dispatcher says so first."""
    from graphblas_algorithms import nxapi

    declined = Dispatcher.can_run(name, (make(), *args), {})
    assert isinstance(declined, str)
    with pytest.raises(NotImplementedError) as refused:
        getattr(nxapi, name)(make(), *args)
    assert declined.startswith(str(refused.value))
