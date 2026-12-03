"""Tests for the NetworkX backend protocol methods in `graphblas_algorithms.interface`."""

import warnings
from decimal import Decimal
from fractions import Fraction

import networkx as nx
import numpy as np
import pytest
from networkx.utils.backends import _registered_algorithms

from graphblas_algorithms.classes import DiGraph, Graph
from graphblas_algorithms.interface import Dispatcher, _declared, _materialize_virtual_adjacency
from graphblas_algorithms.tests._dispatched import dispatcher_functions


class VirtualAdjacency(nx.Graph):
    """A graph that reports a different adjacency from the one it stores.

    The shape of NetworkX's own `_AntiGraph` (the k-components approximation fixture):
    `_adj` holds one graph and the public accessors report its complement. Written out
    here rather than imported so the test states the shape it is about.
    """

    def __getitem__(self, n):
        return {v: {} for v in self._adj if v != n and v not in self._adj[n]}

    def adjacency(self):
        for n in self._adj:
            yield (n, set(self._adj) - set(self._adj[n]) - {n})


def test_multigraph_conversion_is_refused_rather_than_collapsed():
    """`gb.io.from_networkx` adds parallel edges together, so refuse before it can."""
    M = nx.MultiDiGraph()
    M.add_weighted_edges_from([(0, 1, 3.0), (0, 1, 4.0)])
    with pytest.raises(NotImplementedError, match="multigraph"):
        Dispatcher.convert_from_nx(M)


@pytest.mark.parametrize(
    "value",
    [
        3,
        2.5,
        True,
        1 + 2j,
        np.int64(3),
        np.int32(3),
        np.uint8(3),
        np.float64(2.5),
        np.float32(2.5),
        np.bool_(True),
        np.complex128(1 + 2j),
        0,
        0.0,
        False,
        2**63 - 1,
        -(2**63),
    ],
)
def test_every_value_a_matrix_can_hold_still_converts(value):
    """The refusal must not turn away a value the conversion handles.

    numpy integers are the case that matters: `np.int64` does not subclass `int`, and they
    are what `from_pandas_edgelist` produces, so a graph built that way must convert.
    """
    G = nx.Graph([(0, 1, {"cost": value})])
    converted = Dispatcher.convert_from_nx(G, preserve_edge_attrs=True)
    assert converted._A.nvals == 2
    assert converted._A[0, 1].value == value


@pytest.mark.parametrize("value", ["red", None, [1, 2], Decimal("2.5"), Fraction(1, 2)])
def test_a_value_a_matrix_cannot_hold_is_refused(value):
    """Refused before scipy raises ValueError, which NetworkX does not fall back on."""
    G = nx.Graph([(0, 1, {"cost": value})])
    with pytest.raises(NotImplementedError, match="not numeric"):
        Dispatcher.convert_from_nx(G, preserve_edge_attrs=True)


def weighted_triangle(value):
    return nx.Graph([(0, 1, {"weight": value}), (1, 2, {"weight": 1}), (0, 2, {"weight": 2})])


@pytest.mark.parametrize("value", [2**63, -(2**63) - 1, 2**64])
def test_an_int_outside_int64_is_refused_and_declined_for_a_rebuild(value):
    """Scipy raises ValueError for some of them and turns 2**63 into a float."""
    G = weighted_triangle(value)
    with pytest.raises(NotImplementedError, match="outside int64"):
        Dispatcher.convert_from_nx(G, preserve_edge_attrs=True, name="k_truss")
    assert isinstance(Dispatcher.can_run("k_truss", (G, 2), {}), str)


@pytest.mark.parametrize("value", [2**63, -(2**63) - 1, 2**64])
@pytest.mark.parametrize("name", ["k_truss", "union"])
def test_networkx_answers_a_rebuild_of_an_int_outside_int64(name, value, backend_priority):
    args = (weighted_triangle(value), 2) if name == "k_truss" else (weighted_triangle(value),)
    if name == "union":
        args += (nx.Graph([(5, 6, {"weight": 3})]),)
    expected = _registered_algorithms[name](*args, backend="networkx")
    with backend_priority("generators"):
        got = Dispatcher.convert_to_nx(_registered_algorithms[name](*args))
    # repr, since float(2**63) == 2**63
    assert sorted(map(repr, got.edges(data=True))) == sorted(map(repr, expected.edges(data=True)))


# Pairs of weights whose one matrix dtype (what numpy infers for them all) is a float or
# complex that cannot hold one of the ints exactly.
CHANGES_VALUE = {
    "int past 2**53 beside a float": (2**53 + 1, 1.5),
    "negative int past 2**53 beside a float": (-(2**53) - 1, 1.5),
    "int past 2**53 beside a complex": (2**53 + 1, 1j),
    "np.int64 past 2**53 beside np.float64": (np.int64(2**53 + 1), np.float64(1.5)),
    "np.int64 past 2**53 beside np.float32": (np.int64(2**53 + 1), np.float32(1.5)),
    "np.uint64 past 2**63 beside an int": (np.uint64(2**63 + 1), 2),
    "np.uint64 beside a negative np.int64": (np.uint64(2**53 + 1), np.int64(-1)),
    "int past 2**53 beside np.uint64": (2**62 + 1, np.uint64(5)),
    "int past 2**53 beside nan": (2**53 + 1, float("nan")),
}
# Pairs whose values come back equal, if not of the same type.
CHANGES_TYPE_ONLY = {
    "int beside a float": (1, 1.5),
    "True beside an int": (True, 2),
    "2**53 beside a float": (2**53, 1.5),
    "int past 2**53 beside an int": (2**53 + 1, 2),
    "np.uint64 at 2**63 beside an int": (np.uint64(2**63), 2),
    "np.uint64 beside np.uint64": (np.uint64(2**64 - 1), np.uint64(5)),
}


def weighted_triangle_of(pair):
    return nx.Graph(
        [(0, 1, {"weight": pair[0]}), (1, 2, {"weight": pair[1]}), (0, 2, {"weight": pair[1]})]
    )


@pytest.mark.parametrize("pair", CHANGES_VALUE.values(), ids=CHANGES_VALUE)
def test_a_rebuild_whose_one_dtype_would_change_a_value_is_declined(pair):
    G = weighted_triangle_of(pair)
    with pytest.raises(NotImplementedError, match="would change those ints"):
        Dispatcher.convert_from_nx(G, preserve_edge_attrs=True, name="k_truss")
    assert "would change those ints" in Dispatcher.can_run("k_truss", (G, 2), {})


@pytest.mark.parametrize("pair", CHANGES_VALUE.values(), ids=CHANGES_VALUE)
def test_networkx_answers_a_rebuild_whose_one_dtype_would_change_a_value(pair, backend_priority):
    G = weighted_triangle_of(pair)
    expected = nx.k_truss(G, 2, backend="networkx")
    with backend_priority("generators"):
        got = Dispatcher.convert_to_nx(nx.k_truss(G, 2))
    assert sorted(map(repr, got.edges(data=True))) == sorted(map(repr, expected.edges(data=True)))


@pytest.mark.parametrize("pair", CHANGES_TYPE_ONLY.values(), ids=CHANGES_TYPE_ONLY)
def test_a_rebuild_that_changes_only_a_value_s_type_is_served(pair):
    G = weighted_triangle_of(pair)
    assert Dispatcher.can_run("k_truss", (G, 2), {}) is True
    got = Dispatcher.convert_to_nx(nx.k_truss(G, 2, backend="graphblas"))
    expected = nx.k_truss(G, 2, backend="networkx")
    assert got.number_of_edges() == expected.number_of_edges() == 3
    for u, v, value in expected.edges(data="weight"):
        given = value.item() if isinstance(value, np.generic) else value
        assert got[u][v]["weight"] == given  # Python compares an int and a float exactly


# GraphBLAS has no type for these; a long double that is a double on this platform is not one.
FOREIGN = {"timedelta64": np.timedelta64(5, "s"), "datetime64": np.datetime64("2020-01-01")}
FOREIGN.update(
    (t.__name__, t(1.5))
    for t in (np.longdouble, np.clongdouble)
    if t not in (np.float64, np.complex128)
)
FOREIGN_PAIRS = {f"{name} alone": (v, v) for name, v in FOREIGN.items()}
FOREIGN_PAIRS.update(
    (f"int past 2**53 beside {name}", (2**53 + 1, v)) for name, v in FOREIGN.items()
)


@pytest.mark.parametrize("pair", FOREIGN_PAIRS.values(), ids=FOREIGN_PAIRS)
def test_a_numpy_time_or_a_long_double_is_declined_for_a_rebuild(pair, backend_priority):
    """`int()` of a `timedelta64`, which subclasses `np.integer`, raises TypeError."""
    G = weighted_triangle_of(pair)
    assert "not numeric" in Dispatcher.can_run("k_truss", (G, 2), {})
    expected = nx.k_truss(G, 2, backend="networkx")
    with backend_priority("generators"):
        got = Dispatcher.convert_to_nx(nx.k_truss(G, 2))
    assert sorted(map(repr, got.edges(data=True))) == sorted(map(repr, expected.edges(data=True)))


def test_a_float16_weight_falls_back_through_the_conversion(backend_priority):
    """The converter has no float16, and its ValueError becomes NotImplementedError."""
    G = weighted_triangle_of((np.float16(1.5), np.float16(2.5)))
    expected = nx.k_truss(G, 2, backend="networkx")
    with backend_priority("generators"):
        got = Dispatcher.convert_to_nx(nx.k_truss(G, 2))
    assert sorted(map(repr, got.edges(data=True))) == sorted(map(repr, expected.edges(data=True)))


@pytest.mark.parametrize("value", [-(2**63) - 1, 2**64, "red", None])
def test_a_weight_the_conversion_cannot_hold_is_refused_for_any_name(value):
    """Not only for a rebuild: scipy's ValueError is not one NetworkX falls back on."""
    G = nx.DiGraph([(0, 1, {"weight": value}), (1, 2, {"weight": 1})])
    with pytest.raises(NotImplementedError, match="cannot hold"):
        Dispatcher.convert_from_nx(G, edge_attrs={"weight": 1}, name="pagerank")


class NoArithmetic:
    """An edge value with no arithmetic and no order."""

    def __repr__(self):
        return "NoArithmetic()"


# Values whose negation raises TypeError: NetworkX's `to_scipy_sparse_array` negates the value
# of an undirected self-loop before scipy sees it.
CANNOT_NEGATE = {"str": "red", "bytes": b"x", "None": None, "list": [1], "object": NoArithmetic()}


@pytest.mark.parametrize("value", CANNOT_NEGATE.values(), ids=CANNOT_NEGATE)
def test_a_self_loop_value_the_conversion_cannot_negate_is_refused(value):
    """The conversion's TypeError, like scipy's ValueError, is a NotImplementedError."""
    G = nx.Graph([(0, 1, {"weight": value}), (1, 1, {"weight": value})])
    with pytest.raises(NotImplementedError, match="cannot hold"):
        Dispatcher.convert_from_nx(G, edge_attrs={"weight": 1}, name="pagerank")


# A name and its arguments after the graph, for a few of each kind of weighted name.
WEIGHTED_CALLS = {
    "pagerank": (),
    "clustering": (),
    "volume": ([0, 1],),
    "katz_centrality": (),
    "google_matrix": (),
    "closeness_centrality": (),
    "eccentricity": (),
    "single_source_bellman_ford_path_length": (0,),
    "wiener_index": (),
}


@pytest.mark.parametrize("value", CANNOT_NEGATE.values(), ids=CANNOT_NEGATE)
@pytest.mark.parametrize("name", WEIGHTED_CALLS)
def test_networkx_answers_a_self_loop_value_the_conversion_cannot_negate(
    name, value, backend_priority
):
    """NetworkX's own answer or error, rather than the conversion's TypeError at the call."""
    func = _registered_algorithms[name]
    [parameter] = _declared(name).attribute_parameters

    def outcome(**extra):
        G = nx.cycle_graph(4)
        nx.set_edge_attributes(G, value, "weight")
        G.add_edge(2, 2, weight=value)
        try:
            return repr(func(G, *WEIGHTED_CALLS[name], **{parameter: "weight"}, **extra))
        except Exception as exc:
            return type(exc), str(exc)

    expected = outcome(backend="networkx")
    with backend_priority("algos"):
        assert outcome() == expected


@pytest.mark.parametrize("value", [-(2**63) - 1, 2**64])
def test_networkx_answers_a_weight_the_conversion_cannot_hold(value, backend_priority):
    G = nx.DiGraph([(0, 1, {"weight": value}), (1, 2, {"weight": 1}), (2, 0, {"weight": 1})])
    expected = nx.volume(G, [0, 1], weight="weight", backend="networkx")
    with backend_priority("algos"):
        assert nx.volume(G, [0, 1], weight="weight") == expected


def test_a_non_graph_first_argument_is_declined_and_refused():
    nodes = nx.path_graph(3).nodes()
    assert isinstance(Dispatcher.can_run("is_simple_path", (nodes, [0, 1]), {}), str)
    with pytest.raises(NotImplementedError, match="not a graph"):
        Dispatcher.convert_from_nx(nodes)


def test_planar_embedding_converts_the_way_it_answers_is_directed():
    """Believe the graph, not the class it inherits from.

    `PlanarEmbedding` subclasses `DiGraph` and reports `is_directed()` False, so
    `isinstance` and the graph itself disagree.
    """
    P = nx.PlanarEmbedding()
    P.add_half_edge(0, 1)
    P.add_half_edge(1, 0)
    assert isinstance(P, nx.DiGraph)
    assert not P.is_directed()
    converted = Dispatcher.convert_from_nx(P)
    assert isinstance(converted, Graph)
    assert not isinstance(converted, DiGraph)


def test_convert_to_nx_returns_anything_that_is_not_a_backend_graph_unchanged():
    obj = object()
    assert Dispatcher.convert_to_nx(obj) is obj
    assert isinstance(
        Dispatcher.convert_to_nx(Dispatcher.convert_from_nx(nx.path_graph(3))), nx.Graph
    )


def test_virtual_adjacency_is_read_through_the_public_adjacency():
    G = VirtualAdjacency([(0, 1), (1, 2), (2, 3), (3, 4)])  # `_adj`; the public view complements it
    public = {frozenset((n, v)) for n in G for v in G[n]}
    stored = {frozenset(e) for e in G.edges}
    assert public != stored  # otherwise the test cannot tell the two apart
    converted = {
        frozenset(e) for e in Dispatcher.convert_to_nx(Dispatcher.convert_from_nx(G)).edges
    }
    assert converted == public


def test_an_ordinary_graph_is_not_snapshotted():
    """Identity, since a snapshot of a path graph has the same edges."""
    G = nx.path_graph(4)
    assert _materialize_virtual_adjacency(G) is G


def test_antigraph_is_the_live_virtual_adjacency_case():
    """NetworkX's own fixture, the reason the snapshot exists."""
    anti = pytest.importorskip("networkx.algorithms.approximation.kcomponents")
    G = anti._AntiGraph(nx.complement(nx.gnp_random_graph(20, 0.8, seed=42)))
    public = {frozenset((u, v)) for u in G for v in G[u]}
    assert {frozenset(e) for e in G.edges} != public  # `edges` iterates the stored `_adj`
    converted = Dispatcher.convert_to_nx(Dispatcher.convert_from_nx(G))
    assert {frozenset(e) for e in converted.edges} == public


def test_multigraph_declined_in_any_graph_argument():
    """`compose(G, H)` with a multigraph second: the first argument alone is not enough."""
    G = nx.Graph([(0, 1)])
    H = nx.MultiGraph([(1, 2)])
    assert isinstance(Dispatcher.can_run("compose", (G, H), {}), str)
    assert isinstance(Dispatcher.can_run("compose", (H, G), {}), str)
    assert isinstance(Dispatcher.can_run("compose", (G,), {"H": H}), str)
    assert Dispatcher.can_run("compose", (G, nx.Graph([(1, 2)])), {}) is True


def test_a_graph_class_argument_is_not_asked_whether_it_is_a_multigraph():
    """`create_using=nx.MultiGraph` passes the class; its methods are unbound."""
    assert Dispatcher.can_run("compose", (nx.Graph(), nx.MultiGraph), {}) is True


def a_weight_function(u, v, data):
    return 1.0


def test_a_callable_weight_is_declined_when_passed_positionally():
    """`weight` is `args[1]` here, which `can_run` reads by binding to the signature."""
    G = nx.complete_graph(3)
    name = "floyd_warshall_predecessor_and_distance"
    assert isinstance(Dispatcher.can_run(name, (G, a_weight_function), {}), str)
    assert isinstance(Dispatcher.can_run(name, (G,), {"weight": a_weight_function}), str)
    assert Dispatcher.can_run(name, (G, "cost"), {}) is True


def _weight_call(name, value):
    [parameter] = _declared(name).attribute_parameters
    return Dispatcher.can_run(name, (nx.path_graph(3),), {parameter: value})


@pytest.mark.parametrize(
    "value", [a_weight_function, True, False], ids=["callable", "True", "False"]
)
@pytest.mark.parametrize(
    "name",
    [
        "adjacency_matrix",
        "bellman_ford_path_length",
        "clustering",
        "cut_size",
        "ego_graph",
        "eigenvector_centrality",
        "floyd_warshall",
        "katz_centrality",
        "pagerank",
    ],
)
def test_a_callable_or_a_bool_is_declined_for_every_name_that_names_an_attribute(name, value):
    """A matrix holds numbers read from one attribute.

    NetworkX applies a callable, and looks for an attribute named `True` when given a bool.
    """
    assert isinstance(_weight_call(name, value), str)


@pytest.mark.parametrize("value", ["weight", None], ids=["a string", "None"])
@pytest.mark.parametrize(
    "name",
    [
        "bellman_ford_path_length",
        "ego_graph",
        "eigenvector_centrality",
        "katz_centrality",
        "pagerank",
    ],
)
def test_an_attribute_name_or_none_is_served(name, value):
    assert _weight_call(name, value) is True


def _attribute_parameters_by_signature():
    """Each dispatched name's parameter that could name an edge attribute, by its spelling."""
    import inspect

    found = {}
    for name in dispatcher_functions():
        parameters = inspect.signature(_registered_algorithms[name].orig_func).parameters
        for candidate in ("weight", "distance", "data"):
            if candidate in parameters:
                found[name] = (candidate,)
                break
    return found


def test_the_attribute_parameters_are_the_ones_the_signatures_name():
    """NetworkX's `edge_attrs`, as `_declared` reads them, against its signatures.

    Two parameters are spelled like one and are not: `descendants_at_distance` counts hops, and
    `edge_boundary`'s `data` is a real bool. `ego_graph`'s `distance` is one NetworkX does not
    declare.
    """
    expected = _attribute_parameters_by_signature()
    del expected["descendants_at_distance"], expected["edge_boundary"]
    derived = {
        name: _declared(name).attribute_parameters
        for name in dispatcher_functions()
        if _declared(name).attribute_parameters
    }
    assert derived == expected


def test_the_two_names_whose_parameter_is_not_an_attribute_are_not_declined():
    """`descendants_at_distance` counts hops, and `edge_boundary`'s `data` is a real bool."""
    G = nx.path_graph(3)
    assert Dispatcher.can_run("descendants_at_distance", (G, 0), {"distance": 2}) is True
    for data in (True, False):
        assert Dispatcher.can_run("edge_boundary", (G, [0]), {"data": data}) is True


@pytest.mark.parametrize("value", [a_weight_function, True], ids=["callable", "True"])
def test_networkx_answers_a_declined_weight_on_the_automatic_path(value, backend_priority):
    G = nx.path_graph(4)
    for u, v in G.edges:
        G[u][v]["weight"] = float(u + 1)
    katz = _registered_algorithms["katz_centrality"]
    expected = katz(G, alpha=0.1, weight=value, backend="networkx")
    with backend_priority("algos"):
        got = dict(katz(G, alpha=0.1, weight=value))
    assert got == pytest.approx(expected)


# NetworkX's own keywords newer than its oldest supported release (`_NOT_EXTRA`), each in a
# call this backend serves where the installed NetworkX has the keyword.
NEWER_KEYWORDS = {
    ("adjacency_matrix", "format"): {"format": "csr"},
    ("closeness_centrality", "sp"): {"sp": None},
    ("hits", "method"): {"method": "power_iteration"},
    ("rich_club_coefficient", "n_samples"): {"normalized": False, "n_samples": 5},
}


def test_every_newer_keyword_is_tested_here():
    from _nx_graphblas.core import _NOT_EXTRA

    functions = dispatcher_functions()
    assert {pair for pair in _NOT_EXTRA if pair[0] in functions} == NEWER_KEYWORDS.keys()


def _same_answer(got, expected):
    if hasattr(expected, "toarray"):
        return got.format == expected.format and np.array_equal(got.toarray(), expected.toarray())
    if isinstance(expected, tuple):
        return all(map(_same_answer, got, expected))
    return got == pytest.approx(expected)


@pytest.mark.parametrize(("name", "key"), NEWER_KEYWORDS, ids="-".join)
def test_a_newer_keyword_is_left_to_a_networkx_that_lacks_it(name, key, backend_priority):
    """There NetworkX raises TypeError for it; where NetworkX has it, it is served."""
    import inspect

    G = nx.cycle_graph(4)
    func = _registered_algorithms[name]
    kwargs = NEWER_KEYWORDS[name, key]
    reason = Dispatcher.can_run(name, (G,), kwargs)
    if key in inspect.signature(func.orig_func).parameters:
        assert reason is True
        expected = func(G, **kwargs, backend="networkx")
        assert _same_answer(func(G, **kwargs, backend="graphblas"), expected)
    else:
        assert f"`{key}`" in reason
        with pytest.raises(TypeError, match=key) as expected:
            func(G, **kwargs, backend="networkx")
        with backend_priority("algos"), pytest.raises(TypeError) as got:
            func(G, **kwargs)
        assert str(got.value) == str(expected.value)


def test_a_keyword_of_this_backend_s_own_is_served_on_any_networkx():
    """`chunksize` is in no NetworkX; NetworkX passes it to the backend that takes it."""
    G = nx.cycle_graph(4)
    assert Dispatcher.can_run("betweenness_centrality", (G,), {"chunksize": 2}) is True


def test_a_hook_gets_the_arguments_by_name_with_defaults(monkeypatch):
    seen = []

    def hook(bound):
        seen.append(dict(bound))
        return "declined by the hook"

    monkeypatch.setattr(Dispatcher.triangles, "_can_run", hook, raising=False)
    G = nx.path_graph(3)
    assert Dispatcher.can_run("triangles", (G, [0]), {}) == "declined by the hook"
    assert Dispatcher.can_run("triangles", (G,), {}) == "declined by the hook"
    # A keyword NetworkX does not declare, this backend's `chunksize`, is left out of the binding.
    assert Dispatcher.can_run("triangles", (G,), {"chunksize": "1 MiB"}) == "declined by the hook"
    assert seen == [{"G": G, "nodes": [0]}, {"G": G, "nodes": None}, {"G": G, "nodes": None}]


def test_reciprocity_declines_an_undirected_graph_networkx_serves():
    for name in ("overall_reciprocity", "reciprocity"):
        assert isinstance(Dispatcher.can_run(name, (nx.path_graph(3),), {}), str)
        directed = nx.path_graph(3, create_using=nx.DiGraph)
        assert Dispatcher.can_run(name, (directed,), {}) is True


def test_square_clustering_declines_a_directed_graph():
    directed = nx.path_graph(4, create_using=nx.DiGraph)
    assert isinstance(Dispatcher.can_run("square_clustering", (directed,), {}), str)
    assert Dispatcher.can_run("square_clustering", (nx.path_graph(4),), {}) is True


def test_bethe_hessian_matrix_declines_a_weighted_graph():
    """NetworkX reads `weight` but declares no edge attribute, so the weights never arrive."""
    weighted = nx.Graph()
    weighted.add_weighted_edges_from([(0, 1, 5.0), (1, 2, 5.0)])
    assert isinstance(Dispatcher.can_run("bethe_hessian_matrix", (weighted,), {}), str)
    assert Dispatcher.can_run("bethe_hessian_matrix", (nx.path_graph(3),), {}) is True


def test_bethe_hessian_matrix_declines_a_backend_graph_with_values():
    G = nx.Graph([(0, 1), (1, 2)])
    weighted = nx.Graph([(0, 1, {"cost": 2.0}), (1, 2, {"cost": 3.0})])
    assert Dispatcher.can_run("bethe_hessian_matrix", (Graph.from_networkx(G),), {}) is True
    backend = Graph.from_networkx(weighted, weight="cost")
    assert isinstance(Dispatcher.can_run("bethe_hessian_matrix", (backend,), {}), str)


# Graphs carrying data a rebuilt graph would have to keep and a matrix cannot hold.
def two_edge_attributes():
    G = nx.Graph()
    G.add_edge(0, 1, weight=2.0, colour="red")
    G.add_edge(1, 2, weight=3.0, colour="blue")
    G.add_edge(0, 2, weight=1.0, colour="green")
    return G


def node_attributes():
    G = nx.Graph([(0, 1), (1, 2), (0, 2)])
    for node in G:
        G.nodes[node]["colour"] = f"c{node}"
    return G


def every_kind_of_data():
    G = two_edge_attributes()
    G.add_node(3, kind="isolated")
    G.graph["label"] = "G"
    return G


def weighted_digraph():
    return nx.DiGraph([(0, 1, {"weight": 2.0}), (1, 2, {"weight": 3.0})])


def operands(name, build):
    """`name`'s arguments with `build()` as the graph, plus what else the name needs."""
    G = build()
    if name == "reverse":
        return (G.to_directed(),)
    if name in {"disjoint_union", "full_join", "union"}:
        return (G, nx.relabel_nodes(build(), lambda node: f"b{node}"))
    if name in {"compose", "difference", "intersection", "symmetric_difference"}:
        H = build()
        H.remove_edge(0, 2)
        return (G, H)
    if name in {"k_corona", "k_truss"}:
        return (G, 2)
    if name == "ego_graph":
        return (G, 0)
    return (G,)


GRAPH_RETURNING = tuple(
    name for name in sorted(dispatcher_functions()) if _registered_algorithms[name]._returns_graph
)
REBUILDS_ITS_INPUT = tuple(name for name in GRAPH_RETURNING if _declared(name).rebuilds_input)
KEEPS_NO_DATA = tuple(name for name in GRAPH_RETURNING if not _declared(name).rebuilds_input)


@pytest.mark.parametrize("name", GRAPH_RETURNING)
def test_a_name_rebuilds_its_input_exactly_when_networkx_keeps_its_data(name):
    """The split the rebuild refusal rests on, put to NetworkX for every graph-returning name."""
    result = _registered_algorithms[name](*operands(name, every_kind_of_data), backend="networkx")
    keeps = (
        any(data for *_edge, data in result.edges(data=True))
        or any(data for _node, data in result.nodes(data=True))
        or bool(result.graph)
    )
    assert _declared(name).rebuilds_input == keeps


@pytest.mark.parametrize("build", [two_edge_attributes, node_attributes], ids=["edge", "node"])
@pytest.mark.parametrize("name", REBUILDS_ITS_INPUT)
def test_can_run_declines_a_rebuild_that_would_lose_the_input_s_data(name, build):
    assert isinstance(Dispatcher.can_run(name, operands(name, build), {}), str)


@pytest.mark.parametrize("build", [two_edge_attributes, node_attributes], ids=["edge", "node"])
@pytest.mark.parametrize("name", REBUILDS_ITS_INPUT)
def test_a_rebuild_it_cannot_serve_is_declined_cold_and_warm(name, build):
    """Declined after earlier calls have cached conversions, which skip the converter."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Note: conversions to backend graphs")
        for warm in (False, True):
            args = operands(name, build)
            if warm:
                for primer in ("pagerank", "triangles"):
                    try:
                        _registered_algorithms[primer](args[0], backend="graphblas")
                    except (NotImplementedError, nx.NetworkXException):
                        pass  # `triangles` is undirected-only; a primer that fails caches nothing
            with pytest.raises(NotImplementedError):
                _registered_algorithms[name](*args, backend="graphblas")


@pytest.mark.parametrize("build", [two_edge_attributes, node_attributes], ids=["edge", "node"])
@pytest.mark.parametrize("name", REBUILDS_ITS_INPUT)
def test_networkx_answers_a_declined_rebuild_on_the_automatic_path(name, build, backend_priority):
    expected = _registered_algorithms[name](*operands(name, build), backend="networkx")
    with backend_priority("generators"):
        got = Dispatcher.convert_to_nx(_registered_algorithms[name](*operands(name, build)))
    assert sorted(map(repr, got.edges(data=True))) == sorted(map(repr, expected.edges(data=True)))
    assert sorted(map(repr, got.nodes(data=True))) == sorted(map(repr, expected.nodes(data=True)))


@pytest.mark.parametrize("name", KEEPS_NO_DATA)
def test_a_name_that_keeps_no_data_answers_any_graph_cold_and_warm(name):
    """No refusal for these: NetworkX's result holds none of the input's data."""
    expected = _registered_algorithms[name](*operands(name, every_kind_of_data), backend="networkx")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Note: conversions to backend graphs")
        for warm in (False, True):
            args = operands(name, every_kind_of_data)
            if warm:
                for graph in args:
                    nx.pagerank(graph, backend="graphblas")
            got = Dispatcher.convert_to_nx(_registered_algorithms[name](*args, backend="graphblas"))
            assert nx.utils.graphs_equal(got, expected)


class SubGraph(nx.Graph):
    pass


class SubDiGraph(nx.DiGraph):
    pass


def unweighted_with_a_triangle():
    return nx.Graph([(0, 1), (1, 2), (0, 2), (2, 3)])


@pytest.mark.parametrize("name", GRAPH_RETURNING)
def test_a_subclass_gets_its_own_class_back_from_a_graph_returning_name(name, backend_priority):
    """NetworkX builds these results with the first graph's class; this backend cannot."""
    G, *rest = operands(name, unweighted_with_a_triangle)
    args = ((SubDiGraph if G.is_directed() else SubGraph)(G), *rest)
    assert isinstance(Dispatcher.can_run(name, args, {}), str)
    expected = _registered_algorithms[name](*args, backend="networkx")
    with backend_priority("generators"):
        got = _registered_algorithms[name](*args)
    assert type(got) is type(expected)
    assert nx.utils.graphs_equal(got, expected)


@pytest.mark.parametrize("name", GRAPH_RETURNING)
def test_a_subclass_after_the_first_graph_is_served(name):
    """NetworkX's result takes the first graph's class, which is the one this backend builds."""
    G, *rest = operands(name, unweighted_with_a_triangle)
    rest = [SubGraph(arg) if isinstance(arg, nx.Graph) else arg for arg in rest]
    assert Dispatcher.can_run(name, (G, *rest), {}) is True


def test_a_weighted_reverse_is_declined_where_networkx_does_not_ask_for_its_data():
    """NetworkX before 3.7 converts for `reverse` without the edge data its result keeps."""
    if _registered_algorithms["reverse"].preserve_edge_attrs:
        pytest.skip("this NetworkX asks for the edge data of reverse")
    assert isinstance(Dispatcher.can_run("reverse", (weighted_digraph(),), {}), str)


def test_a_weighted_reverse_is_served_where_networkx_asks_for_its_data():
    if not _registered_algorithms["reverse"].preserve_edge_attrs:
        pytest.skip("this NetworkX does not ask for the edge data of reverse")
    assert Dispatcher.can_run("reverse", (weighted_digraph(),), {}) is True


def test_reverse_keeps_the_graph_attributes_where_networkx_does_not_ask_for_them():
    """NetworkX before 3.7 asks for them only when its conversion cache is on."""
    if _registered_algorithms["reverse"].preserve_graph_attrs:
        pytest.skip("this NetworkX asks for the graph attributes of reverse")
    G = nx.DiGraph([(0, 1)], name="g")
    G.__networkx_cache__ = None
    result = _registered_algorithms["reverse"](G, backend="graphblas")
    assert Dispatcher.convert_to_nx(result).graph == {"name": "g"}


def test_the_rebuild_verdict_is_reached_once_per_graph(monkeypatch):
    """The scan is a pass over every edge's data, and NetworkX asks before every call."""
    from graphblas_algorithms import interface

    scans = []
    original = interface._unrebuildable

    def counted(*args, **kwargs):
        scans.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(interface, "_unrebuildable", counted)
    G = two_edge_attributes()
    assert isinstance(Dispatcher.can_run("k_truss", (G, 2), {}), str)
    assert isinstance(Dispatcher.can_run("k_truss", (G, 2), {}), str)
    assert len(scans) == 1


def test_the_rebuild_verdict_is_reached_again_after_the_graph_changes():
    """The memo lives in the graph's own cache, which NetworkX empties when it mutates."""
    G = nx.Graph([(0, 1, {"weight": 1.0})])
    assert Dispatcher.can_run("k_truss", (G, 2), {}) is True
    G.add_edge(1, 2, weight=1.0, colour="red")
    assert isinstance(Dispatcher.can_run("k_truss", (G, 2), {}), str)


def test_a_graph_with_caching_turned_off_is_still_answered():
    G = two_edge_attributes()
    G.__networkx_cache__ = None
    assert isinstance(Dispatcher.can_run("k_truss", (G, 2), {}), str)
    del G.__networkx_cache__
    assert isinstance(Dispatcher.can_run("k_truss", (G, 2), {}), str)


def test_the_rebuild_verdict_is_not_kept_while_networkx_caches_no_conversions(monkeypatch):
    monkeypatch.setattr(nx.config, "cache_converted_graphs", False)
    G = two_edge_attributes()
    assert isinstance(Dispatcher.can_run("k_truss", (G, 2), {}), str)
    assert "graphblas_rebuild" not in G.__networkx_cache__
