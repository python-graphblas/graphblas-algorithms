"""Tests for the NetworkX backend protocol methods in `graphblas_algorithms.interface`."""

import inspect
import warnings
from decimal import Decimal

import networkx as nx
import numpy as np
import pytest
from networkx.utils.backends import _registered_algorithms

from graphblas_algorithms.classes import DiGraph, Graph
from graphblas_algorithms.interface import Dispatcher, _declared
from graphblas_algorithms.tests._dispatched import CALLS, call_args, dispatcher_functions


def test_multigraph_conversion_is_refused_rather_than_collapsed():
    """NetworkX's functions differ in what they make of parallel edges, so the caller has to say."""
    M = nx.MultiDiGraph()
    M.add_weighted_edges_from([(0, 1, 3.0), (0, 1, 4.0)])
    with pytest.raises(
        NotImplementedError, match=r'multigraphs.*ga\.DiGraph\.from_networkx.*"min"'
    ):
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
def test_a_value_a_matrix_can_hold_converts(value):
    G = nx.Graph([(0, 1, {"cost": value})])
    converted = Dispatcher.convert_from_nx(G, preserve_edge_attrs=True)
    assert converted._A.nvals == 2
    assert converted._A[0, 1].value == value


UNHOLDABLE = ["red", None, [1, 2], Decimal("2.5"), np.timedelta64(5, "s"), 2**64, -(2**63) - 1]


@pytest.mark.parametrize("asks", [{"preserve_edge_attrs": True}, {"edge_attrs": {"weight": 1}}])
@pytest.mark.parametrize("value", UNHOLDABLE, ids=repr)
def test_a_value_a_matrix_cannot_hold_is_refused(value, asks):
    """With the one exception NetworkX falls back on, not SciPy's ValueError."""
    G = nx.Graph([(0, 1, {"weight": value}), (1, 2, {"weight": 1})])
    with pytest.raises(NotImplementedError, match="cannot hold"):
        Dispatcher.convert_from_nx(G, **asks)


@pytest.mark.parametrize("value", UNHOLDABLE, ids=repr)
def test_networkx_answers_a_rebuild_of_a_value_a_matrix_cannot_hold(value, backend_priority):
    G = nx.Graph([(0, 1, {"weight": value}), (1, 2, {"weight": 1}), (0, 2, {"weight": 2})])
    with backend_priority("generators"):
        got = nx.k_truss(G, 2)
    assert nx.utils.graphs_equal(got, nx.k_truss(G, 2, backend="networkx"))


@pytest.mark.parametrize("value", [-(2**63) - 1, 2**64])
def test_networkx_answers_a_weight_a_matrix_cannot_hold(value, backend_priority):
    G = nx.DiGraph([(0, 1, {"weight": value}), (1, 2, {"weight": 1}), (2, 0, {"weight": 1})])
    expected = nx.volume(G, [0, 1], weight="weight", backend="networkx")
    with backend_priority("algos"):
        assert nx.volume(G, [0, 1], weight="weight") == expected


def test_edges_without_the_attribute_that_a_call_reads():
    """They count as NetworkX says for that call, or the graph is refused."""
    G = nx.DiGraph([("s", "a", {"w": 3, "c": "x"}), ("a", "t", {}), ("s", "t", {"w": 5})])
    for func, args in [
        (nx.dag_longest_path_length, ("w", 9)),
        (nx.dag_longest_path, ("w", 9)),
        (nx.get_edge_attributes, ("w", 7)),
        (nx.is_weighted, (None, "w")),
        (nx.is_weighted, (("s", "a"), "w")),
    ]:
        assert func(G, *args, backend="graphblas") == func(G, *args)
    boundary = [{"s", "a"}, {"a", "t"}, "w", False, 7]
    ours = nx.edge_boundary(G, *boundary, backend="graphblas")
    assert sorted(ours) == sorted(nx.edge_boundary(G, *boundary))
    with pytest.raises(
        NotImplementedError, match=r"edge \('a', 't'\) has no 'w', and None in place"
    ):
        Dispatcher.convert_from_nx(G, edge_attrs={"w": None})
    for func, args in [(nx.get_edge_attributes, ["w"]), (nx.edge_boundary, boundary[:3])]:
        with pytest.raises(NotImplementedError):  # it was 1
            func(G, *args, backend="graphblas")


def test_a_non_graph_first_argument_is_declined_and_refused():
    nodes = nx.path_graph(3).nodes()
    assert isinstance(Dispatcher.can_run("is_simple_path", (nodes, [0, 1]), {}), str)
    with pytest.raises(NotImplementedError, match="not a graph"):
        Dispatcher.convert_from_nx(nodes)


def test_a_call_that_reads_two_attributes_is_refused():
    with pytest.raises(NotImplementedError, match="Multiple edge attributes"):
        Dispatcher.convert_from_nx(nx.path_graph(3), edge_attrs={"cost": 1, "time": 1})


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


def test_a_graph_that_overrides_adjacency_is_refused():
    """NetworkX's `_AntiGraph` reports the complement of the graph it stores in `_adj`."""
    kcomponents = pytest.importorskip("networkx.algorithms.approximation.kcomponents")
    with pytest.raises(NotImplementedError, match="overrides `adjacency`"):
        Dispatcher.convert_from_nx(kcomponents._AntiGraph(nx.path_graph(4)))


def test_an_undirected_view_of_a_digraph_is_not_read_for_weights(backend_priority):
    """In NetworkX's view, `H[0][1]` and `H[1][0]` are two edges of `D`, here of two weights."""
    D = nx.DiGraph()
    D.add_weighted_edges_from([(0, 1, 1.0), (1, 0, 5.0), (1, 2, 2.0), (2, 0, 3.0)])
    view = D.to_undirected(as_view=True)
    with backend_priority("algos"):
        for H in (view, view.subgraph([0, 1, 2])):
            assert nx.volume(H, [0], "weight") == nx.volume(H, [0], "weight", backend="networkx")
            with pytest.raises(NotImplementedError, match="two weights"):
                Dispatcher.convert_from_nx(H, edge_attrs={"weight": 1})
        assert nx.triangles(view, backend="graphblas") == {0: 1, 1: 1, 2: 1}
    weights = {"weight": 1}
    for H in (D, D.to_undirected(), nx.subgraph_view(D), nx.path_graph(3).subgraph([0, 1])):
        Dispatcher.convert_from_nx(H, edge_attrs=weights)


def test_multigraph_declined_in_any_graph_argument():
    """`compose(G, H)` with a multigraph second: the first argument alone is not enough."""
    G = nx.Graph([(0, 1)])
    H = nx.MultiGraph([(1, 2)])
    for args, kwargs in [((G, H), {}), ((H, G), {}), ((G,), {"H": H})]:
        assert isinstance(Dispatcher.should_run("compose", args, kwargs), str)
        with pytest.raises(NotImplementedError):
            nx.compose(*args, **kwargs, backend="graphblas")
    assert isinstance(Dispatcher.should_run("compose_all", ([G, H],), {}), str)
    assert Dispatcher.can_run("compose", (G, nx.Graph([(1, 2)])), {}) is True


def test_the_error_for_a_multigraph_says_what_to_do():
    """NetworkX would only log it if `can_run` gave the reason."""
    M = nx.MultiDiGraph([(0, 1, {"weight": 5}), (0, 1, {"weight": 3}), (1, 2, {"weight": 1})])
    calls = [
        lambda **kw: nx.shortest_path_length(M, 0, 2, weight="weight", **kw),
        lambda **kw: nx.pagerank(M, **kw),
        lambda **kw: list(nx.edge_boundary(M, [0], **kw)),  # one that reads less than it says
        lambda **kw: nx.set_node_attributes(M, 1, "size", **kw),  # which would change it
        lambda **kw: nx.union_all([M, nx.MultiDiGraph([(5, 6)])], **kw),
    ]
    for call in calls * 2:  # NetworkX remembers a failed conversion, but not why it failed
        with pytest.raises(NotImplementedError) as exc:
            call(backend="graphblas")
        assert "`ga.DiGraph.from_networkx(G, weight=" in str(exc.value.__cause__)
        assert '`dup_op="min"`' in str(exc.value.__cause__)
    # Without `backend=`, NetworkX answers, and says nothing of a conversion
    with nx.config(backend_priority=["graphblas"]), warnings.catch_warnings():
        warnings.simplefilter("error")
        assert calls[0]() == calls[0]() == 4
        assert len(calls[2]()) == 2
    assert not M.nodes[0]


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
        for candidate in ("weight", "distance", "data", "capacity"):
            if candidate in parameters:
                found[name] = (candidate,)
                break
    return found


def test_the_attribute_parameters_are_the_ones_the_signatures_name():
    """NetworkX's `edge_attrs`, as `_declared` reads them, against its signatures.

    Two parameters are spelled like one and are not: `descendants_at_distance` counts hops, and
    `edge_boundary`'s `data` is a real bool. `ego_graph`'s `distance` is one NetworkX does not
    declare. The spanning trees and the Steiner tree keep all the data, and read a `weight` that
    names none of it as 1, and `is_weighted` asks what all the data is.
    """
    expected = _attribute_parameters_by_signature()
    del expected["descendants_at_distance"], expected["edge_boundary"]
    del expected["maximum_spanning_tree"], expected["minimum_spanning_tree"]
    del expected["is_weighted"], expected["steiner_tree"]
    expected["get_edge_attributes"] = ("name",)
    # `partition` names an edge attribute too, and no signature name says so.
    expected["kruskal_mst_edges"] = ("weight", "partition")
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
        got = katz(G, alpha=0.1, weight=value)
    assert got == pytest.approx(expected)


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


def test_closeness_from_given_lengths_converts_only_a_directed_graph():
    """NetworkX has only to add them up, but copies a directed graph first, to reverse it."""
    if "sp" not in inspect.signature(nx.closeness_centrality).parameters:
        pytest.skip("this NetworkX does not have the parameter")
    G, sp = nx.path_graph(3), {0: {0: 0}}
    assert isinstance(Dispatcher.should_run("closeness_centrality", (G,), {"sp": sp}), str)
    assert Dispatcher.should_run("closeness_centrality", (G,), {}) is True
    assert Dispatcher.should_run("closeness_centrality", (nx.DiGraph(G),), {"sp": sp}) is True


def test_bethe_hessian_matrix_declines_a_weighted_graph():
    """NetworkX reads `weight` but declares no edge attribute, so the weights never arrive."""
    weighted = nx.Graph()
    weighted.add_weighted_edges_from([(0, 1, 5.0), (1, 2, 5.0)])
    assert isinstance(Dispatcher.can_run("bethe_hessian_matrix", (weighted,), {}), str)
    nx.set_edge_attributes(weighted, 1, "weight")  # as good as none
    assert Dispatcher.can_run("bethe_hessian_matrix", (weighted,), {}) is True


@pytest.mark.parametrize("name", ["weight", "cost", None])
def test_bethe_hessian_matrix_serves_a_backend_graph_with_values(name):
    """It reads its own values if they are the `weight` attribute's, as NetworkX does."""
    G = nx.Graph([(0, 1, {"weight": 2.0, "cost": 5.0}), (1, 2, {"weight": 3.0, "cost": 7.0})])
    want = nx.bethe_hessian_matrix(G if name == "weight" else nx.path_graph(3))
    got = nx.bethe_hessian_matrix(Graph.from_networkx(G, weight=name))
    np.testing.assert_allclose(got.toarray(), want.toarray())


# Graphs carrying data a rebuilt graph would have to keep and a matrix cannot hold.
def two_edge_attributes():
    G = nx.Graph()
    G.add_edge(0, 1, weight=2.0, colour="red")
    G.add_edge(1, 2, weight=3.0, colour="blue")
    G.add_edge(0, 2, weight=1.0, colour="green")
    return G


def node_attributes():
    G = nx.Graph([(0, 1), (1, 2), (0, 2)])
    G.add_node(0, colour="red", tags=["a"])
    G.add_node(1, colour="blue")
    return G


def every_kind_of_data():
    G = two_edge_attributes()
    G.add_node(3, kind="isolated")
    G.graph["label"] = "G"
    return G


def operands(name, build):
    """`name`'s arguments with `build()` as the graph, plus what else the name needs."""
    G = build()
    if name in {"condensation", "moral_graph", "reverse"}:
        return (G.to_directed(),)
    if name in {"transitive_closure_dag", "transitive_reduction"}:
        G = G.to_directed()
        G.remove_edges_from([(u, v) for u, v in G.edges if u > v])
        return (G,)
    if name in {"disjoint_union", "full_join", "union"}:
        return (G, nx.relabel_nodes(build(), lambda node: f"b{node}"))
    if name in {"compose", "difference", "intersection", "symmetric_difference"}:
        H = build()
        H.remove_edge(0, 2)
        return (G, H)
    if name.endswith("_product"):
        return (G, build())
    if name == "power":
        return (G, 2)
    if name == "steiner_tree":
        return (G, [0, 1])
    if name.endswith("_all"):  # the same two graphs, in a list
        return (list(operands(name.removesuffix("_all"), build)),)
    if name in {"k_corona", "k_truss"}:
        return (G, 2)
    if name in {"bfs_tree", "ego_graph"}:
        return (G, 0)
    if name in {"contracted_edge", "contracted_nodes"}:
        G.add_edge(0, 9)  # no two edges become one, which loses NetworkX's record of it
        return (G, (0, 9)) if name == "contracted_edge" else (G, 0, 9)
    if name == "quotient_graph":
        return (G, [{0, 1}, {2}], None, lambda block: {})
    if name == "relabel_nodes":
        return (G, {0: "a", 1: "b"})
    return (G,)


GRAPH_RETURNING = tuple(
    name for name in sorted(dispatcher_functions()) if _registered_algorithms[name]._returns_graph
)
KEEPS_NO_DATA = {
    "bfs_tree",
    "complement",
    "condensation",
    "dfs_tree",
    "difference",
    "intersection",
    "intersection_all",
    "line_graph",
    "power",
    "quotient_graph",
    "symmetric_difference",
    "transitive_reduction",
}
# These keep the data of the nodes only; test_bipartite.py has their tests
PROJECTIONS = {name for name in GRAPH_RETURNING if name.endswith("projected_graph")}
# Not the same graph as NetworkX's, which searches forever in some of the graphs here
RANDOM = {"random_reference"}
KEEPS_ITS_DATA = sorted(set(GRAPH_RETURNING) - KEEPS_NO_DATA - PROJECTIONS - RANDOM)


def _first_graph(args):
    return args[0][0] if isinstance(args[0], list) else args[0]


def _native(arg):
    """`arg` with every NetworkX graph in it, or in its list, converted with its node data."""
    if isinstance(arg, list):
        return [_native(item) for item in arg]
    if isinstance(arg, nx.Graph):
        return (DiGraph if arg.is_directed() else Graph).from_networkx(arg, node_attrs=True)
    return arg


@pytest.mark.parametrize("name", KEEPS_ITS_DATA)
def test_data_a_matrix_cannot_hold_is_not_lost(name, backend_priority):
    """Refused, so NetworkX answers, also after a call that has cached a conversion."""
    func = _registered_algorithms[name]
    build = two_edge_attributes
    expected = func(*operands(name, build), backend="networkx")
    for warm in (False, True):
        args = operands(name, build)
        if warm:
            nx.pagerank(_first_graph(args), backend="graphblas")
        with pytest.raises(NotImplementedError):
            func(*args, backend="graphblas")
        with backend_priority("generators"):
            assert nx.utils.graphs_equal(func(*args), expected)


@pytest.mark.parametrize("name", KEEPS_ITS_DATA)
def test_node_attributes_are_kept(name):
    func = _registered_algorithms[name]
    expected = func(*operands(name, node_attributes), backend="networkx")
    args = operands(name, node_attributes)
    # NetworkX does not hand over the attributes for `moral_graph`, nor before 3.7 for `reverse`
    if name not in {"moral_graph", "reverse"} or func.preserve_node_attrs:
        nx.pagerank(_first_graph(args), backend="graphblas")  # caches a conversion without them
        got = Dispatcher.convert_to_nx(func(*args, backend="graphblas"))
        assert nx.utils.graphs_equal(got, expected)
    native = [_native(arg) for arg in args]
    assert nx.utils.graphs_equal(func(*native).to_networkx(), expected)


@pytest.mark.parametrize("name", sorted(KEEPS_NO_DATA))
def test_a_name_whose_result_has_no_data_answers_any_graph(name):
    expected = _registered_algorithms[name](*operands(name, every_kind_of_data), backend="networkx")
    for warm in (False, True):
        args = operands(name, every_kind_of_data)
        if warm:
            for graph in (arg for arg in args if isinstance(arg, nx.Graph)):
                nx.pagerank(graph, backend="graphblas")
        got = Dispatcher.convert_to_nx(_registered_algorithms[name](*args, backend="graphblas"))
        assert nx.utils.graphs_equal(got, expected)


def test_a_weighted_reverse_is_served_where_networkx_hands_over_the_weights():
    """NetworkX before 3.7 converts for `reverse` without the edge data its result keeps."""
    G = nx.DiGraph([(0, 1, {"weight": 2.0}), (1, 2, {"weight": 3.0})])
    served = Dispatcher.can_run("reverse", (G,), {}) is True
    assert served == bool(_registered_algorithms["reverse"].preserve_edge_attrs)
    assert Dispatcher.can_run("reverse", (nx.DiGraph([(0, 1)]),), {}) is True


@pytest.fixture
def converted(monkeypatch):
    """The graphs that NetworkX has converted since the test began."""
    converted = []
    convert = Dispatcher.convert_from_nx

    def convert_from_nx(graph, *args, **kwargs):
        converted.append(graph)
        return convert(graph, *args, **kwargs)

    monkeypatch.setattr(Dispatcher, "convert_from_nx", staticmethod(convert_from_nx))
    return converted


def test_a_call_left_to_networkx_converts_nothing(backend_priority, converted, monkeypatch):
    """Or its rule saves nothing: NetworkX's version may call another function of ours."""
    monkeypatch.setattr("graphblas_algorithms.nxapi._utils._FEW_NODES", 0)  # as in a large graph
    declined, converts = set(), set()
    functions = dispatcher_functions()
    with backend_priority("algos"):
        for name in functions:
            G, args = call_args(*CALLS[name])
            if Dispatcher.should_run(name, (G, *args), {}) is True:
                continue
            declined.add(name)
            converted.clear()
            result = _registered_algorithms[name](G, *args)
            if hasattr(result, "__next__"):
                list(result)
            if converted:
                converts.add(name)
    no_other_edges = {"is_cover", "is_partition", "is_triad", "mutual_weight"}
    nearby = {"local_constraint", "normalized_mutual_weight"}
    assert (no_other_edges | nearby) & functions.keys() <= declined
    # These look at the degrees first, and go on only where those allow the answer to be yes
    degrees_first = {"has_eulerian_path", "is_arborescence", "is_eulerian", "is_semieulerian"}
    # These are declined for the data on the edges of the result, not to save time
    closures = {"transitive_closure", "transitive_closure_dag"}
    assert converts == degrees_first | closures


@pytest.mark.parametrize(
    ("name", "few", "many"),
    [
        ("volume", range(100), range(101)),
        ("jaccard_coefficient", [(0, 1)] * 10, [(0, 1)] * 11),
        ("descendants_at_distance", (0, 2), (0, 3)),
        ("single_source_shortest_path_length", (0, 2), (0, None)),
    ],
)
def test_a_small_question_is_left_to_networkx(name, few, many):
    G = nx.path_graph(1000)
    few, many = (args if isinstance(args, tuple) else (args,) for args in (few, many))
    assert isinstance(Dispatcher.should_run(name, (G, *few), {}), str)
    assert Dispatcher.should_run(name, (G, *many), {}) is True


def test_one_search_of_a_small_graph_is_left_to_networkx(backend_priority, converted):
    small, large = nx.path_graph(999), nx.path_graph(1000)
    with backend_priority("algos"):
        assert nx.is_connected(small)
        assert nx.shortest_path_length(small, 0) == dict(zip(range(999), range(999), strict=True))
        assert converted == []
        assert nx.is_connected(large)
        assert converted == [large]
    assert type(nx.descendants(Graph.from_networkx(small), 0)) is set
    assert Dispatcher.should_run("shortest_path_length", (small,), {}) is True  # 999 searches
    assert Dispatcher.should_run("shortest_path_length", (small, 0), {"weight": "weight"}) is True


def test_a_directed_cut_without_its_other_side_is_served(backend_priority):
    """NetworkX's `cut_size` raises TypeError for it."""
    G = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
    with backend_priority("algos"):
        assert nx.cut_size(G, [0]) == nx.cut_size(G, [0], [1, 2]) == 2


def test_networkx_s_closure_converts_no_graph_it_is_changing(backend_priority, converted):
    G = nx.path_graph(9, create_using=nx.DiGraph)
    with backend_priority("algos"):
        nx.transitive_closure_dag(G)
    assert all(graph is G for graph in converted)


def test_should_run_leaves_only_the_conversions_networkx_would_make(backend_priority, converted):
    """`degree_centrality` and `is_eulerian` are not worth one; a backend graph needs none."""
    G = nx.path_graph(4)
    expected = nx.degree_centrality(G)
    with backend_priority("algos"):
        assert type(nx.degree_centrality(G)) is dict
        assert not nx.is_eulerian(G)
        assert converted == []
        nx.triangles(G)
        assert converted == [G]
    assert nx.degree_centrality(Graph.from_networkx(G)) == expected
    assert nx.degree_centrality(G, backend="graphblas") == expected
