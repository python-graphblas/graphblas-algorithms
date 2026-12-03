"""Minimum and maximum spanning trees and their edges, against NetworkX.

Where weights tie there are several valid forests, and this backend's may differ from
NetworkX's. So every answer is checked as a spanning forest with NetworkX's total weight
(exact for ints), and as NetworkX's own edges where the weights are distinct. The data an
answer carries is the graph's own, as NetworkX's is: the graph's dicts, never values read back
from a matrix.
"""

import copy
import math
import pickle
from contextlib import contextmanager

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms import algorithms
from graphblas_algorithms.interface import Dispatcher
from graphblas_algorithms.nxapi.tree import mst

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

TREES = ["minimum_spanning_tree", "maximum_spanning_tree"]
EDGES = ["minimum_spanning_edges", "maximum_spanning_edges"]
NAMES = TREES + EDGES
ALGORITHMS = ["kruskal", "prim", "boruvka", "bor\u016fvka"]


@pytest.fixture(autouse=True)
def _any_size(monkeypatch):
    """Serve small graphs on the automatic path too, which `should_run` leaves to NetworkX."""
    monkeypatch.setattr(mst, "_FEWEST_EDGES", 0)
    monkeypatch.setattr(mst, "_FEWEST_EDGES_WITH_DATA", 0)


@contextmanager
def _automatic():
    """Put this backend first, with NetworkX answering what it declines."""
    priority = nx.config.backend_priority
    saved = list(priority.algos), list(priority.generators)
    priority.algos = priority.generators = ["graphblas"]
    try:
        yield
    finally:
        priority.algos, priority.generators = saved


def _call(name, G, backend=None, **kwargs):
    """The answer as a graph or a list of the edges yielded."""
    rv = getattr(nx, name)(G, backend=backend, **kwargs)
    return rv if isinstance(rv, nx.Graph) else list(rv)


def _outcome(name, G, backend=None, **kwargs):
    try:
        return _call(name, G, backend, **kwargs)
    except Exception as exc:
        return type(exc), str(exc)


def _triples(result):
    """`(u, v, datadict)` for each edge of a tree, or of the edges a generator yielded."""
    return list(result.edges(data=True)) if isinstance(result, nx.Graph) else result


def _edge_set(result):
    return {frozenset((u, v)) for u, v, *_ in _triples(result)}


def _total(result, weight="weight"):
    return sum(datadict.get(weight, 1) for _u, _v, datadict in _triples(result))


def _check_forest(G, result):
    """`result` is a spanning forest of `G`: G's edges, no cycle, one tree per component."""
    edges = _triples(result)
    F = nx.Graph()
    F.add_nodes_from(G)
    F.add_edges_from((u, v) for u, v, _datadict in edges)
    assert len(edges) == F.number_of_edges(), "an edge given twice"
    assert all(G.has_edge(u, v) and u != v for u, v, _datadict in edges)
    if len(G):
        assert nx.is_forest(F)
        assert nx.number_connected_components(F) == nx.number_connected_components(G)
    if isinstance(result, nx.Graph):
        assert list(result) == list(G)


def _graph(seed, weights, n=30, m=45):
    """A random graph of several components, with isolated nodes and self-loops."""
    rng = np.random.default_rng(seed)
    G = nx.gnm_random_graph(n, m, seed=seed)
    G.add_edges_from([(0, 0), (n - 1, n - 1)])
    G.add_nodes_from([n, n + 1])
    values = {
        "distinct floats": lambda: rng.normal(size=G.number_of_edges()).tolist(),
        "tied ints": lambda: rng.integers(0, 3, G.number_of_edges()).tolist(),
        "tied floats": lambda: [x / 4 for x in rng.integers(-2, 2, G.number_of_edges()).tolist()],
        "big ints": lambda: rng.integers(-(2**62), 2**62, G.number_of_edges()).tolist(),
        "tied big ints": lambda: [2**62 + int(x) for x in rng.integers(0, 3, G.number_of_edges())],
    }[weights]()
    for (u, v), w in zip(G.edges, values, strict=True):
        G[u][v]["weight"] = w
    return G


WEIGHTS = ["distinct floats", "tied ints", "tied floats", "big ints", "tied big ints"]


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("weights", WEIGHTS)
@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("name", NAMES)
def test_a_spanning_forest_of_networkx_s_total_weight(name, algorithm, weights, seed):
    G = _graph(seed, weights)
    expected = _call(name, G, "networkx", algorithm=algorithm)
    result = _call(name, G, "graphblas", algorithm=algorithm)
    _check_forest(G, result)
    if weights.endswith("ints"):
        assert _total(result) == _total(expected)  # Python ints, exact
    else:
        assert _total(result) == pytest.approx(_total(expected), rel=1e-12)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("weights", ["distinct floats", "big ints"])
@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("name", NAMES)
def test_the_forest_is_networkx_s_where_the_weights_are_distinct(name, algorithm, weights, seed):
    G = _graph(seed, weights, n=60, m=200)
    expected = _call(name, G, "networkx", algorithm=algorithm)
    assert _edge_set(_call(name, G, "graphblas", algorithm=algorithm)) == _edge_set(expected)


def _in_node_order(G):
    """`G` rebuilt with each node's neighbors added in node order.

    Then `G.edges()` lists the edges by their ends in node order, the order in which Kruskal's
    stable sort keeps equal weights.
    """
    H = nx.Graph()
    H.add_nodes_from(G.nodes(data=True))
    order = {node: i for i, node in enumerate(G)}
    H.add_edges_from(sorted(G.edges(data=True), key=lambda e: sorted((order[e[0]], order[e[1]]))))
    return H


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("weights", ["tied ints", "tied floats", "tied big ints"])
@pytest.mark.parametrize("name", NAMES)
def test_ties_go_as_kruskal_s_where_neighbors_were_added_in_node_order(name, weights, seed):
    """Equal weights are taken by their ends in node order, as Kruskal takes `G.edges()`."""
    G = _in_node_order(_graph(seed, weights, n=60, m=200))
    expected = _call(name, G, "networkx")
    assert _edge_set(_call(name, G, "graphblas")) == _edge_set(expected)


@pytest.mark.parametrize("name", NAMES)
def test_one_weight_on_every_edge_gives_kruskal_s_forest(name):
    """Every edge ties, where a sort that is not stable would order them by the platform."""
    G = _in_node_order(nx.grid_2d_graph(8, 8))
    nx.set_edge_attributes(G, 1, "weight")
    expected = _call(name, G, "networkx")
    assert _edge_set(_call(name, G, "graphblas")) == _edge_set(expected)


def test_networkx_s_steiner_tree_tests_get_its_trees(monkeypatch):
    """Mehlhorn's Steiner tree is built from two spanning forests, so it follows their ties.

    NetworkX's test lists the trees it accepts for its graphs; on G3 a forest of the same
    weight with other ties gives a tree of the same weight that is not one of them.
    """
    from networkx.algorithms.approximation.tests.test_steinertree import TestSteinerTree

    from graphblas_algorithms.algorithms.tree import mst as kernel

    served = []
    spanning_edges = kernel._spanning_edges

    def spy(*args, **kwargs):
        served.append(True)
        return spanning_edges(*args, **kwargs)

    monkeypatch.setattr(kernel, "_spanning_edges", spy)
    T = TestSteinerTree
    T.setup_class()
    for G, terminals in [(T.G1, T.G1_term_nodes), (T.G2, T.G2_term_nodes), (T.G3, T.G3_term_nodes)]:
        expected = nx.approximation.steiner_tree(G, terminals, method="mehlhorn")
        with _automatic():
            result = nx.approximation.steiner_tree(G, terminals, method="mehlhorn")
        assert _edge_set(result) == _edge_set(expected)
    assert len(served) == 6  # two forests for each graph


@pytest.mark.parametrize("name", EDGES)
def test_the_edges_come_lightest_first_or_heaviest_first(name):
    G = _graph(0, "tied ints", n=60, m=200)
    weights = [d["weight"] for _u, _v, d in _call(name, G, "graphblas")]
    assert weights == sorted(weights, reverse=name.startswith("maximum"))


def _rich_graph():
    """Graph, node and edge data: the weights as Python ints and floats and NumPy scalars."""
    G = nx.Graph(name="rich", tags=["a"])
    weights = [1, 2.5, np.float32(0.5), np.int16(4), 3, np.float64(7.25), True, 6]
    G.add_weighted_edges_from(
        (u, v, w) for (u, v), w in zip(nx.cycle_graph(8).edges, weights, strict=True)
    )
    G.add_edge(0, 4, weight=10)
    G.add_node(8, colour="red")
    G.nodes[0]["label"] = {"nested": [1]}
    return G


@pytest.mark.parametrize("name", TREES)
def test_the_tree_carries_the_graph_s_data_as_networkx_s_does(name):
    G = _rich_graph()
    expected = _call(name, G, "networkx")
    result = _call(name, G, "graphblas")
    assert type(result) is type(expected)
    assert result.graph == expected.graph
    assert result.graph is not G.graph
    assert list(result.nodes(data=True)) == list(expected.nodes(data=True))
    assert result._adj == expected._adj
    for u, v, datadict in result.edges(data=True):
        # A copy of the graph's own dict, its values the graph's objects (no float for a
        # NumPy scalar, no 1 for True), as NetworkX's `add_edges_from` makes it.
        assert datadict is not G[u][v]
        assert all(value is G[u][v][key] for key, value in datadict.items())
    for node, datadict in result.nodes(data=True):
        assert datadict is not G.nodes[node]
        assert all(value is G.nodes[node][key] for key, value in datadict.items())


@pytest.mark.parametrize("keys", [True, False])
@pytest.mark.parametrize("name", EDGES)
def test_the_edges_carry_the_graph_s_own_dicts(name, keys):
    G = _rich_graph()
    expected = _call(name, G, "networkx", keys=keys)
    result = _call(name, G, "graphblas", keys=keys)
    assert all(datadict is G[u][v] for u, v, datadict in result)
    assert _edge_set(result) == _edge_set(expected)
    bare = _call(name, G, "graphblas", keys=keys, data=False)
    assert all(len(edge) == 2 for edge in bare)
    assert {frozenset(edge) for edge in bare} == _edge_set(expected)


@pytest.mark.parametrize("name", EDGES)
def test_edges_with_several_attributes_are_served_without_their_data(name):
    """`data=False` converts only the weight, so the other attributes are no obstacle."""
    G = _graph(1, "distinct floats")
    for u, v in G.edges:
        G[u][v]["colour"] = "red"
    expected = _call(name, G, "networkx", data=False)
    with _automatic():
        assert Dispatcher.can_run(name, (G,), {"data": False}) is True
    result = _call(name, G, "graphblas", data=False)
    assert {frozenset(e) for e in result} == {frozenset(e) for e in expected}


@pytest.mark.parametrize("name", NAMES)
def test_a_graph_whose_edges_carry_several_attributes_is_left_to_networkx(name):
    """A conversion that carries the edge data holds one attribute; NetworkX's has them all."""
    G = _graph(1, "distinct floats")
    for u, v in G.edges:
        G[u][v]["colour"] = f"c{u}"
    expected = _call(name, G, "networkx")
    with pytest.raises(NotImplementedError):
        _call(name, G, "graphblas")
    with _automatic():
        result = _call(name, G)
    assert _triples(result) == _triples(expected)


@pytest.mark.parametrize("name", TREES)
def test_node_data_is_carried_not_refused(name):
    G = _graph(2, "distinct floats")
    for node in G:
        G.nodes[node]["colour"] = f"c{node}"
    assert Dispatcher.can_run(name, (G,), {}) is True
    result = _call(name, G, "graphblas")
    assert dict(result.nodes(data=True)) == dict(G.nodes(data=True))


def test_a_rebuild_is_still_refused_on_a_conversion_a_tree_left_in_the_cache():
    """A tree's conversion of a graph with node data is cached where `k_core`'s would be."""
    G = _graph(2, "distinct floats")
    G.remove_edges_from(nx.selfloop_edges(G))
    G.nodes[0]["colour"] = "red"
    nx.minimum_spanning_tree(G, backend="graphblas")
    assert isinstance(Dispatcher.can_run("k_core", (G,), {}), str)
    expected = nx.k_core(G, backend="networkx")
    with _automatic():
        result = nx.k_core(G)
    assert dict(result.nodes(data=True)) == dict(expected.nodes(data=True))


@pytest.mark.parametrize("name", NAMES)
def test_a_directed_graph_raises_as_in_networkx(name):
    D = nx.DiGraph([(0, 1, {"weight": 1})])
    with pytest.raises(nx.NetworkXNotImplemented, match="not implemented for directed type"):
        _call(name, D, "networkx")
    with pytest.raises(nx.NetworkXNotImplemented, match="not implemented for directed type"):
        getattr(ga.nxapi, name)(D)  # NetworkX raises before dispatching the edges names
    with pytest.raises(nx.NetworkXNotImplemented, match="not implemented for directed type"):
        getattr(Dispatcher, name)(Dispatcher.convert_from_nx(D, edge_attrs={"weight": 1}))


@pytest.mark.parametrize("name", NAMES)
def test_an_unknown_algorithm_raises_when_called(name):
    G = _graph(0, "tied ints")
    for backend in ("networkx", "graphblas"):
        # Not when iterated: the generators raise before they are returned.
        with pytest.raises(ValueError, match=r"^random is not a valid choice for an algorithm\.$"):
            getattr(nx, name)(G, algorithm="random", backend=backend)
        with pytest.raises(TypeError, match="unhashable"):
            getattr(nx, name)(G, algorithm=["kruskal"], backend=backend)


def _nan_graph(where):
    G = _graph(3, "distinct floats")
    if where == "between":
        G.add_edge(2, 31, weight=math.nan)
    else:
        G.add_edge(31, 31, weight=math.nan)
    return G


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("name", NAMES)
def test_a_nan_weight_between_two_nodes_raises_valueerror(name, algorithm):
    G = _nan_graph("between")
    if name in EDGES:
        # When the edges are asked for, as NetworkX's generators raise.
        edges = getattr(nx, name)(G, algorithm=algorithm, backend="graphblas")
        with pytest.raises(ValueError, match=r"^NaN found as an edge weight. Edge \(2, 31, \{"):
            next(edges)
    with pytest.raises(ValueError, match=r"^NaN found as an edge weight. Edge \(2, 31, \{"):
        _call(name, G, "graphblas", algorithm=algorithm)
    with pytest.raises(ValueError, match=r"^NaN found as an edge weight\. Edge "):
        _call(name, G, "networkx", algorithm=algorithm)


@pytest.mark.parametrize("where", ["between", "self-loop"])
@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("name", NAMES)
def test_ignore_nan_leaves_those_edges_out(name, algorithm, where):
    G = _nan_graph(where)
    expected = _call(name, G, "networkx", algorithm=algorithm, ignore_nan=True)
    result = _call(name, G, "graphblas", algorithm=algorithm, ignore_nan=True)
    assert _edge_set(result) == _edge_set(expected)


@pytest.mark.parametrize("name", NAMES)
def test_a_nan_self_loop_is_read_as_each_networkx_algorithm_reads_it(name):
    """Kruskal reads its weight and raises; Boruvka never reads it; Prim only at a start."""
    G = _nan_graph("self-loop")
    with pytest.raises(ValueError, match=r"^NaN found as an edge weight. Edge \(31, 31, \{"):
        _call(name, G, "graphblas", algorithm="kruskal")
    for algorithm in ("boruvka", "bor\u016fvka"):
        expected = _call(name, G, "networkx", algorithm=algorithm)
        assert _edge_set(_call(name, G, "graphblas", algorithm=algorithm)) == _edge_set(expected)
    with pytest.raises(NotImplementedError):
        _call(name, G, "graphblas", algorithm="prim")
    with _automatic():
        assert _outcome(name, G, algorithm="prim") == _outcome(
            name, G, "networkx", algorithm="prim"
        )


# A self-loop's weight goes into the matrix's diagonal twice and comes out once, so there inf and
# -inf are NaN, and a weight past half the largest float is infinite.
LOOPS = {"nan": math.nan, "inf": math.inf, "-inf": -math.inf, "1e308": 1e308, "-1e308": -1e308}


def _same(G, got, want):
    """`got` is `want`'s error, or a spanning forest of `G` with `want`'s edges."""
    if isinstance(want, tuple):
        assert got == want
    else:
        _check_forest(G, got)
        assert _edge_set(got) == _edge_set(want)


@pytest.mark.parametrize("ignore_nan", [False, True])
@pytest.mark.parametrize("value", LOOPS)
@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("name", NAMES)
def test_a_self_loop_s_weight_is_the_graph_s_not_the_diagonal_s(name, algorithm, value, ignore_nan):
    """Only a self-loop whose weight in the graph is NaN raises, where NetworkX reads it.

    Kruskal reads every self-loop's weight, Boruvka none, and Prim one at a node it starts a
    tree from, which it picks from a set, so that is declined.
    """
    G = _graph(3, "distinct floats")
    for u in (0, 29, 31):  # 29 has a loop already, 31 no other edge
        G.add_edge(u, u, weight=LOOPS[value])
    kwargs = {"algorithm": algorithm, "ignore_nan": ignore_nan}
    want = _outcome(name, G, "networkx", **kwargs)
    if value == "nan" and not ignore_nan and algorithm == "kruskal":
        assert want == (ValueError, "NaN found as an edge weight. Edge (0, 0, {'weight': nan})")
    if value == "nan" and not ignore_nan and algorithm == "prim":
        with pytest.raises(NotImplementedError) as declined:
            _call(name, G, "graphblas", **kwargs)
        exc = declined.value
        while "starts a tree" not in str(exc):  # NetworkX may raise its own, from this one
            exc = exc.__cause__ or exc.__context__
    else:
        _same(G, _outcome(name, G, "graphblas", **kwargs), want)
    with _automatic():
        _same(G, _outcome(name, G, **kwargs), want)


def _infinite_graph(sign):
    """A path whose middle edge, the only one joining its halves, weighs `sign` * inf."""
    G = nx.path_graph(4)
    nx.set_edge_attributes(G, {(0, 1): 1.0, (1, 2): sign * math.inf, (2, 3): 2.0}, "weight")
    return G


@pytest.mark.parametrize("name", NAMES)
def test_networkx_s_boruvka_leaves_out_an_infinite_edge_so_it_serves_that(name):
    sign = -1 if name.startswith("maximum") else 1
    G = _infinite_graph(sign)
    expected = _call(name, G, "networkx", algorithm="boruvka")
    assert _edge_set(expected) == {frozenset((0, 1)), frozenset((2, 3))}
    with pytest.raises(NotImplementedError):
        _call(name, G, "graphblas", algorithm="boruvka")
    with _automatic():
        assert _edge_set(_call(name, G, algorithm="boruvka")) == _edge_set(expected)
    for algorithm in ("kruskal", "prim"):  # these take it, and so does this backend
        expected = _call(name, G, "networkx", algorithm=algorithm)
        assert _edge_set(_call(name, G, "graphblas", algorithm=algorithm)) == _edge_set(expected)
    # An infinite edge the other way round is one Boruvka takes.
    G = _infinite_graph(-sign)
    expected = _call(name, G, "networkx", algorithm="boruvka")
    assert _edge_set(_call(name, G, "graphblas", algorithm="boruvka")) == _edge_set(expected)


@pytest.mark.parametrize("name", NAMES)
def test_complex_weights_are_left_to_networkx(name):
    G = nx.path_graph(3)
    nx.set_edge_attributes(G, {(0, 1): 1 + 1j, (1, 2): 2.0}, "weight")
    with pytest.raises(NotImplementedError):
        _call(name, G, "graphblas")
    with _automatic():
        assert _outcome(name, G) == _outcome(name, G, "networkx")


@pytest.mark.parametrize("data", [False, True])
@pytest.mark.parametrize("name", EDGES)
def test_ints_past_2_53_held_as_floats_are_left_to_networkx(name, data):
    """2**53 + 1 beside a float becomes 2**53, tied with a weight it is greater than."""
    G = nx.Graph()
    G.add_edge(0, 1, weight=2**53 + 1)
    G.add_edge(1, 2, weight=2.0**53)
    G.add_edge(0, 2, weight=2**53 + 2)
    expected = _call(name, G, "networkx", data=data)
    with pytest.raises(NotImplementedError):
        _call(name, G, "graphblas", data=data)
    with _automatic():
        assert _edge_set(_call(name, G, data=data)) == _edge_set(expected)


@pytest.mark.parametrize("name", NAMES)
def test_an_unhashable_weight_is_left_to_networkx(name):
    G = _graph(0, "tied ints")
    assert isinstance(Dispatcher.can_run(name, (G,), {"weight": ["weight"]}), str)


@pytest.mark.parametrize("weight", ["cost", None])
@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("name", NAMES)
def test_a_weight_no_edge_has_is_1_for_every_edge(name, algorithm, weight):
    G = _graph(5, "distinct floats")
    expected = _call(name, G, "networkx", algorithm=algorithm, weight=weight)
    result = _call(name, G, "graphblas", algorithm=algorithm, weight=weight)
    _check_forest(G, result)
    assert len(_triples(result)) == len(_triples(expected))


@pytest.mark.parametrize("name", NAMES)
def test_another_attribute_is_the_weight_when_named(name):
    G = _graph(6, "distinct floats")
    for _u, _v, datadict in G.edges(data=True):
        datadict["cost"] = -datadict.pop("weight")
    expected = _call(name, G, "networkx", weight="cost")
    result = _call(name, G, "graphblas", weight="cost")
    assert _edge_set(result) == _edge_set(expected)


@pytest.mark.parametrize("name", NAMES)
def test_the_null_graph_and_a_graph_with_no_edges(name):
    for G in (nx.Graph(), nx.empty_graph(3)):
        expected = _call(name, G, "networkx")
        result = _call(name, G, "graphblas")
        assert _triples(result) == _triples(expected)
        if name in TREES:
            assert list(result) == list(expected)


@pytest.mark.parametrize("name", NAMES)
def test_a_conversion_without_its_networkx_graph_is_declined(name):
    """The data comes from the graph converted, which a conversion made otherwise lacks."""
    G = _graph(0, "tied ints")
    with pytest.raises(NotImplementedError, match="not converted from one that is still alive"):
        getattr(Dispatcher, name)(ga.Graph.from_networkx(G, weight="weight"))


@pytest.mark.parametrize("name", EDGES)
def test_a_copied_graph_s_cached_conversion_does_not_give_the_original_s_data(name):
    G = _graph(0, "distinct floats")
    _call(name, G, "graphblas")  # caches the conversion in G
    unpickled = pickle.loads(pickle.dumps(G))  # noqa: S301 (bytes it made itself)
    for H in (copy.deepcopy(G), unpickled):
        with _automatic():
            result = _call(name, H)
        assert all(datadict is H[u][v] for u, v, datadict in result)
        assert _edge_set(result) == _edge_set(_call(name, G, "networkx"))


@pytest.mark.parametrize("name", NAMES)
def test_a_view_is_served_with_its_own_data(name):
    G = _graph(7, "distinct floats")
    view = G.subgraph(range(20))
    expected = _call(name, view, "networkx")
    result = _call(name, view, "graphblas")
    assert _edge_set(result) == _edge_set(expected)
    if name in EDGES:
        assert all(datadict is view[u][v] for u, v, datadict in result)
    # An undirected view of a directed graph reads each edge's dict as NetworkX does.
    D = nx.DiGraph()
    D.add_edge(0, 1, weight=1.0)
    D.add_edge(1, 0, weight=5.0)
    D.add_edge(1, 2, weight=2.0)
    D.add_edge(2, 0, weight=3.0)
    U = D.to_undirected(as_view=True)
    result, expected = _call(name, U, "graphblas"), _call(name, U, "networkx")
    by_edge = {frozenset((u, v)): datadict for u, v, datadict in _triples(result)}
    assert by_edge == {frozenset((u, v)): datadict for u, v, datadict in _triples(expected)}
    if name in EDGES:
        assert {id(datadict) for datadict in by_edge.values()} == {id(d) for *_e, d in expected}


@pytest.mark.parametrize("name", NAMES)
def test_a_stale_view_conversion_is_left_to_networkx(name):
    """NetworkX keeps a view's cached conversion when the graph under it changes."""
    G = nx.cycle_graph(6)
    nx.set_edge_attributes(G, {e: float(i) for i, e in enumerate(G.edges)}, "weight")
    view = G.subgraph(range(6))
    _call(name, view, "graphblas")  # caches the conversion in the view
    G.remove_edge(0, 1)  # its lightest edge, in every tree
    with _automatic():
        assert _edge_set(_call(name, view)) == _edge_set(_call(name, view, "networkx"))


@pytest.mark.parametrize("name", NAMES)
def test_should_run_leaves_a_small_graph_to_networkx(name, monkeypatch):
    monkeypatch.setattr(mst, "_FEWEST_EDGES", 10)
    monkeypatch.setattr(mst, "_FEWEST_EDGES_WITH_DATA", 20)
    small, large = nx.path_graph(15), nx.path_graph(30)  # 14 and 29 edges
    assert isinstance(Dispatcher.should_run(name, (small,), {}), str)
    assert Dispatcher.should_run(name, (large,), {}) is True
    if name in EDGES:
        assert Dispatcher.should_run(name, (small,), {"data": False}) is True
        assert isinstance(Dispatcher.should_run(name, (nx.path_graph(10),), {"data": False}), str)
    assert Dispatcher.should_run("pagerank", (small,), {}) is True


def test_the_kernel_gives_ids_of_a_forest_in_weight_order():
    G = _graph(8, "distinct floats")
    B = ga.Graph.from_networkx(G, weight="weight")
    expected = nx.minimum_spanning_tree(G, backend="networkx")
    for kernel, reverse in [
        (algorithms.minimum_spanning_edges, False),
        (algorithms.maximum_spanning_edges, True),
    ]:
        rows, cols = kernel(B)
        assert (rows < cols).all()
        weights = [G[int(u)][int(v)]["weight"] for u, v in zip(rows, cols, strict=True)]
        assert weights == sorted(weights, reverse=reverse)
    rows, cols = algorithms.minimum_spanning_edges(B)
    assert {frozenset((int(u), int(v))) for u, v in zip(rows, cols, strict=True)} == _edge_set(
        expected
    )
    G.add_edge(3, 3, weight=math.nan)
    B = ga.Graph.from_networkx(G, weight="weight")
    with pytest.raises(ValueError, match="NaN found as an edge weight"):
        algorithms.minimum_spanning_edges(B)
    assert len(algorithms.minimum_spanning_edges(B, ignore_nan=True)[0]) == len(expected.edges)
    C = ga.Graph.from_networkx(nx.Graph([(0, 1, {"weight": 1j})]), weight="weight")
    with pytest.raises(TypeError, match="Complex"):
        algorithms.minimum_spanning_edges(C)
