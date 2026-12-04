"""bridges and has_bridges against NetworkX: the same set of edges, each once, in node order."""

from contextlib import contextmanager

import graphblas as gb
import networkx as nx
import numpy as np
import pytest
from networkx.utils.backends import FAILED_TO_CONVERT

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi
from graphblas_algorithms.algorithms.bridges import _range_min_max, _spanning_forest
from graphblas_algorithms.interface import Dispatcher
from graphblas_algorithms.nxapi.bridges import _faster_from

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")


@contextmanager
def graphblas_first():
    """NetworkX's dispatcher with this backend first, falling back to NetworkX on a decline."""
    config = nx.config
    saved = list(config.backend_priority.algos), config.fallback_to_nx
    config.backend_priority.algos = ["graphblas"]
    config.fallback_to_nx = True
    try:
        yield
    finally:
        config.backend_priority.algos, config.fallback_to_nx = saved


def _with_loops(G, rng, share):
    nodes = list(G)
    G.add_edges_from((u, u) for u in rng.permutation(nodes)[: int(len(nodes) * share)].tolist())
    return G


def _shuffled(G, rng, prefix=None):
    """`G` with its nodes added in a random order, and renamed to strings if `prefix`."""
    nodes = list(G)
    name = (lambda u: f"{prefix}{u}") if prefix else (lambda u: u)
    H = nx.Graph()
    H.add_nodes_from(name(nodes[i]) for i in rng.permutation(len(nodes)))
    edges = list(G.edges)
    H.add_edges_from((name(edges[i][0]), name(edges[i][1])) for i in rng.permutation(len(edges)))
    return H


def _random_graphs():
    """320 small graphs, seeded: trees, forests, cycles, grids, sparse random, barbells, ..."""
    rng = np.random.default_rng(59)

    def randint(a, b):
        return int(rng.integers(a, b + 1))

    graphs = [(f"tree{i}", nx.random_labeled_tree(randint(1, 60), seed=i)) for i in range(40)]
    for i in range(20):
        G = nx.disjoint_union_all(
            [nx.random_labeled_tree(randint(1, 15), seed=100 + 5 * i + j) for j in range(4)]
        )
        G.add_nodes_from(range(len(G), len(G) + randint(0, 4)))  # isolated nodes
        graphs.append((f"forest{i}", _shuffled(G, rng)))
    for i in range(20):
        G = nx.cycle_graph(randint(3, 40))
        if i % 2:  # a tail hanging off the cycle, and a chord
            n = len(G)
            nx.add_path(G, [0, *range(n, n + randint(1, 6))])
            G.add_edge(1, n // 2 + 1)
        graphs.append((f"cycle{i}", G))
    graphs.extend((f"grid{i}", nx.grid_2d_graph(randint(1, 7), randint(1, 7))) for i in range(20))
    for i in range(80):
        n = randint(2, 70)
        G = nx.gnp_random_graph(n, rng.uniform(0.5, 3.0) / n, seed=1000 + i)
        if i % 4 == 0:
            G = _with_loops(G, rng, 0.3)
        graphs.append((f"sparse{i}", _shuffled(G, rng)))
    for i in range(20):
        G = nx.barbell_graph(randint(3, 8), randint(0, 6))
        graphs.append((f"barbell{i}", _shuffled(G, rng)))
    for i in range(30):
        G = nx.gnm_random_graph(randint(1, 40), randint(0, 60), seed=2000 + i)
        G = _with_loops(G, rng, [0.1, 0.5, 1.0][i % 3])
        graphs.append((f"loops{i}", G))
    for i in range(30):
        n = randint(2, 50)
        G = nx.gnp_random_graph(n, rng.uniform(1.0, 2.5) / n, seed=3000 + i)
        graphs.append((f"strings{i}", _shuffled(G, rng, prefix=["n", "node ", "x"][i % 3])))
    for i in range(30):
        parts = [nx.cycle_graph(randint(3, 6)) for _ in range(randint(1, 4))]
        G = nx.disjoint_union_all(parts)
        for _ in range(randint(0, 4)):  # links, which are bridges until they close a cycle
            G.add_edge(randint(0, len(G) - 1), randint(0, len(G) - 1))
        graphs.append((f"rings{i}", _shuffled(G, rng)))
    for i in range(30):
        n = randint(5, 40)
        G = nx.caveman_graph(randint(1, 5), randint(1, 5))
        G = nx.disjoint_union(G, nx.gnp_random_graph(n, 1.5 / n, seed=4000 + i))
        graphs.append((f"mixed{i}", _shuffled(G, rng)))
    return graphs


GRAPHS = _random_graphs()


def _check(G, root=None):
    want = list(nx.bridges(G, root=root))
    got = list(nx.bridges(G, root=root, backend="graphblas"))
    unordered = {frozenset(edge) for edge in got}
    assert unordered == {frozenset(edge) for edge in want}
    assert len(unordered) == len(got), "a bridge came twice"
    place = {node: i for i, node in enumerate(G)}
    keys = [(place[u], place[v]) for u, v in got]
    assert all(i < j for i, j in keys), "not in node order"
    assert keys == sorted(keys)
    if root is None:
        # NetworkX's `H.edges()` gives each edge from its end first in node order, too.
        assert set(got) == set(want)
    for edge in got:  # the graph's own node objects, not numpy scalars
        for u in edge:
            assert type(u) is type(next(n for n in G if n == u))
    has = nx.has_bridges(G, root=root, backend="graphblas")
    assert type(has) is bool
    assert has == bool(want) == nx.has_bridges(G, root=root)
    return want


def test_there_are_enough_graphs():
    assert len(GRAPHS) >= 300


@pytest.mark.parametrize(("name", "G"), GRAPHS, ids=[name for name, _ in GRAPHS])
def test_bridges_match_networkx(name, G):
    want = _check(G)
    if name.startswith("tree"):
        assert len(want) == G.number_of_edges()
    elif name.startswith("cycle") and int(name[5:]) % 2 == 0:
        assert want == []


@pytest.mark.parametrize(("name", "G"), GRAPHS[::4], ids=[name for name, _ in GRAPHS[::4]])
def test_bridges_of_the_root_component_match_networkx(name, G):
    nodes = list(G)
    for i in np.random.default_rng(len(name) + len(G)).permutation(len(nodes))[:3]:
        _check(G, nodes[i])


def test_self_loops_are_never_bridges():
    G = nx.Graph([(0, 0), (0, 1), (1, 2), (2, 2), (3, 3)])
    assert list(nx.bridges(G, backend="graphblas")) == [(0, 1), (1, 2)]
    G = nx.Graph([(0, 0)])
    assert list(nx.bridges(G, backend="graphblas")) == []
    assert nx.has_bridges(G, backend="graphblas") is False
    assert nx.has_bridges(G, root=0, backend="graphblas") is False


def test_a_tree_edge_is_kept_by_a_cycle_below_or_beside_it():
    # 0-1 is a bridge; 1-2-3-1 is a cycle; 3-4 a bridge; 4 also closes 4-5-6-4.
    G = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 1), (3, 4), (4, 5), (5, 6), (6, 4)])
    assert list(nx.bridges(G, backend="graphblas")) == [(0, 1), (3, 4)]
    assert list(nx.bridges(G, root=6, backend="graphblas")) == [(0, 1), (3, 4)]


def test_the_root_restricts_to_its_component():
    G = nx.Graph([(0, 1), (2, 3), (3, 4), (4, 2), (4, 5)])
    G.add_node(6)
    assert list(nx.bridges(G, root=0, backend="graphblas")) == [(0, 1)]
    assert list(nx.bridges(G, root=3, backend="graphblas")) == [(4, 5)]
    assert list(nx.bridges(G, root=6, backend="graphblas")) == []
    assert nx.has_bridges(G, root=6, backend="graphblas") is False
    # A root equal to a node is that node, as in a dict.
    assert list(nx.bridges(G, root=0.0, backend="graphblas")) == [(0, 1)]
    assert list(nx.bridges(G, root=False, backend="graphblas")) == [(0, 1)]


def test_a_root_searches_its_component_alone_where_a_short_walk_finds_it(monkeypatch):
    """A small component alone; a deep one, or one of half the nodes, with the whole graph."""
    from graphblas_algorithms.algorithms import bridges as kernel

    searched = []
    search = kernel._bridge_ids

    def spy(n, rows, cols):
        searched.append(n)
        return search(n, rows, cols)

    monkeypatch.setattr(kernel, "_bridge_ids", spy)
    G = nx.disjoint_union(nx.barbell_graph(4, 2), nx.path_graph(1000))
    g = ga.Graph.from_networkx(G)
    assert list(nxapi.bridges(g, root=0)) == [(3, 4), (4, 5), (5, 6)]
    assert searched == [10]
    searched.clear()
    assert list(nxapi.bridges(g, root=10)) == [(i, i + 1) for i in range(10, 1009)]
    assert searched == [1010]  # 999 levels: the walk is cut short
    searched.clear()
    assert nxapi.has_bridges(g, root=9) is True
    assert searched == [10]
    G = nx.disjoint_union(nx.complete_graph(30), nx.path_graph(10))
    g = ga.Graph.from_networkx(G)
    searched.clear()
    assert list(nxapi.bridges(g, root=0)) == []
    assert searched == [40]  # 30 of 40 nodes
    assert list(nxapi.bridges(g, root=35)) == [(i, i + 1) for i in range(30, 39)]
    assert searched == [40, 10]
    # The walk takes up to 2 * n.bit_length() levels: 22 for 2023 and 2024 nodes.
    for length, want in [(23, 23), (24, 2024)]:
        g = ga.Graph.from_networkx(nx.disjoint_union(nx.path_graph(length), nx.path_graph(2000)))
        searched.clear()
        assert nxapi.has_bridges(g, root=0) is True
        assert searched == [want]


@pytest.mark.parametrize("n", [1, 2, 3, 200_000])
def test_a_long_path_is_all_bridges(n):
    """Deep trees: Boruvka's rounds and the tour's pointer jumping, not a step per level."""
    G = nx.path_graph(n)
    got = list(nx.bridges(G, backend="graphblas"))
    assert got == [(i, i + 1) for i in range(n - 1)]
    G.add_edge(0, n - 1)
    assert list(nx.bridges(G, backend="graphblas")) == ([(0, 1)] if n == 2 else [])


def test_a_star_and_its_tours():
    """A hub's arcs wrap round in its tour, here once per leaf."""
    G = nx.star_graph(300)
    assert list(nx.bridges(G, backend="graphblas")) == [(0, i) for i in range(1, 301)]
    G.add_edges_from((i, i + 1) for i in range(1, 299, 2))  # all but leaves 299 and 300
    assert list(nx.bridges(G, backend="graphblas")) == [(0, 299), (0, 300)]
    _check(_shuffled(G, np.random.default_rng(1)))


def test_a_larger_sparse_graph():
    G = nx.gnm_random_graph(20_000, 24_000, seed=59)
    G.add_edges_from((u, u) for u in range(0, 20_000, 7))
    assert len(_check(G)) > 1000
    _check(G, root=next(iter(nx.node_connected_component(G, 0))))


def test_empty_graphs():
    for G in [nx.Graph(), nx.empty_graph(5)]:
        assert list(nx.bridges(G, backend="graphblas")) == []
        assert nx.has_bridges(G, backend="graphblas") is False


def test_a_backend_graph_is_served_directly():
    G = nx.barbell_graph(4, 2)
    g = ga.Graph.from_networkx(G)
    assert list(nxapi.bridges(g)) == list(nx.bridges(G))
    assert nxapi.has_bridges(g) is True
    assert list(nxapi.bridges(g, root=0)) == [(3, 4), (4, 5), (5, 6)]


def test_node_order_where_ids_do_not_follow_it():
    """The `union` here lists the second graph's nodes first but numbers them last."""
    G = nx.Graph([(0, 1), (1, 2)])
    H = nx.Graph([("a", "b"), ("b", "c"), ("c", "a"), ("c", "d")])
    U = nx.union(G, H, backend="graphblas")
    assert list(U) == ["a", "b", "c", "d", 0, 1, 2]
    assert U._key_to_id["a"] > U._key_to_id[2]
    want = [("c", "d"), (0, 1), (1, 2)]
    assert list(nx.bridges(U, backend="graphblas")) == want
    assert list(nxapi.bridges(U)) == want
    U = nx.union(H, G, backend="graphblas")
    assert list(nxapi.bridges(U)) == [(0, 1), (1, 2), ("c", "d")]


STORAGE = ["csr", "csc", "hypercsr", "hypercsc", "bitmapr", "bitmapc"]


def _stored(G, fmt):
    """`G` as this backend's graph, its matrix stored as `fmt`: by row or column, and so on."""
    g = ga.Graph.from_networkx(G)
    A = gb.Matrix.ss.import_any(**g._A.ss.export(fmt))
    return ga.Graph(A, key_to_id=dict(g._key_to_id))


@pytest.mark.parametrize("fmt", STORAGE)
def test_the_answer_does_not_depend_on_how_the_matrix_is_stored(fmt):
    """`to_coo` lists a matrix's entries in the order the matrix keeps them, by row or column."""
    graphs = [nx.barbell_graph(5, 3), nx.grid_2d_graph(4, 4), nx.ladder_graph(6)]
    graphs += [G for _, G in GRAPHS[::10]]
    for G in graphs:
        g = _stored(G, fmt)
        assert g._A.ss.format == fmt
        nodes = list(G)
        for root in [None, nodes[0], nodes[-1]] if nodes else [None]:
            want = {frozenset(edge) for edge in nx.bridges(G, root=root)}
            got = list(nxapi.bridges(g, root=root))
            assert {frozenset(edge) for edge in got} == want
            assert len(got) == len(want)
            assert nxapi.has_bridges(g, root=root) is bool(want)


# A backend graph, and NetworkX graphs on the automatic path


@pytest.fixture
def conversions(monkeypatch):
    """The calls NetworkX makes to convert a graph for this backend."""
    calls = []
    convert = Dispatcher.convert_from_nx

    def spy(*args, **kwargs):
        calls.append(args[0])
        return convert(*args, **kwargs)

    monkeypatch.setattr(Dispatcher, "convert_from_nx", staticmethod(spy))
    return calls


def _same(got, want):
    """The same outcome: an error, a value, or the same bridges in any order."""
    if want[0] == "items" and got[0] == "items":
        return len(got[1]) == len(want[1]) and set(got[1]) == set(want[1])
    return got == want


@pytest.mark.parametrize("name", ["bridges", "has_bridges"])
def test_a_backend_graph_is_served_through_networkx_without_a_conversion(conversions, name):
    G = nx.barbell_graph(4, 2)
    G.add_edge(20, 21)
    g = ga.Graph.from_networkx(G)
    f = getattr(nx, name)
    for root in [None, 0, 20]:
        want = _outcome(lambda root=root: f(G, root=root, backend="networkx"))
        assert _same(_outcome(lambda root=root: f(g, root=root)), want)
        with graphblas_first():
            assert _same(_outcome(lambda root=root: f(g, root=root)), want)
    assert conversions == []


@pytest.mark.parametrize("name", ["bridges", "has_bridges"])
def test_should_run_leaves_small_or_sparse_networkx_graphs_to_networkx(conversions, name):
    f = getattr(nx, name)
    for G in [nx.path_graph(1000), nx.complete_graph(100), nx.grid_2d_graph(100, 100)]:
        reason = Dispatcher.should_run(name, (G,), {})
        assert isinstance(reason, str)
        assert reason.startswith("networkx finds")
        with graphblas_first():
            assert _same(_outcome(lambda G=G: f(G)), _outcome(lambda G=G: f(G, backend="networkx")))
    assert conversions == []
    # A backend graph has nothing to convert, so nothing to weigh.
    assert Dispatcher.should_run(name, (ga.Graph.from_networkx(nx.path_graph(5)),), {}) is True


def test_should_run_serves_a_large_graph_of_edges_to_spare_and_weighs_each_name():
    """A 400 x 400 grid: bridges from 1e5 nodes, has_bridges (which NetworkX ends early) 2e5."""
    G = nx.grid_2d_graph(400, 400)
    assert Dispatcher.should_run("bridges", (G,), {}) is True
    assert isinstance(Dispatcher.should_run("has_bridges", (G,), {}), str)
    G = nx.path_graph(250_000)
    for name in ["bridges", "has_bridges"]:
        assert isinstance(Dispatcher.should_run(name, (G,), {}), str)


def test_should_run_serves_has_bridges_where_networkx_would_convert_for_its_bridges(conversions):
    """NetworkX's has_bridges takes the first of the dispatched bridges: declined, it converts."""
    G = _chorded_cycle(150_000, 4)  # 1.25 edges per node: bridges' floor, not has_bridges'
    assert isinstance(Dispatcher.should_run("has_bridges", (G,), {}), str)
    with graphblas_first():
        assert nx.has_bridges(G, backend="networkx") is False
    assert len(conversions) == 1
    G = _chorded_cycle(150_000, 4)
    with graphblas_first():
        assert Dispatcher.should_run("bridges", (G,), {}) is True
        assert Dispatcher.should_run("has_bridges", (G,), {}) is True
        assert nx.has_bridges(G) is False
    assert len(conversions) == 2
    small = nx.path_graph(1000)
    with graphblas_first():
        assert isinstance(Dispatcher.should_run("has_bridges", (small,), {}), str)
        assert nx.has_bridges(small) is True
    assert len(conversions) == 2


def _chorded_cycle(n, every):
    """A cycle of `n` nodes with a chord from every `every`-th node to the next but one."""
    G = nx.cycle_graph(n)
    G.add_edges_from((u, (u + 2) % n) for u in range(0, n, every))
    return G


def test_should_run_weighs_has_bridges_on_two_floors():
    """has_bridges from 200000 nodes at 2 edges per node, or 300000 at 1.2; bridges from 100000."""
    G = nx.circulant_graph(200_000, [1, 2])  # 2 edges per node
    assert Dispatcher.should_run("has_bridges", (G,), {}) is True
    G = _chorded_cycle(300_000, 4)  # 1.25 edges per node
    assert Dispatcher.should_run("has_bridges", (G,), {}) is True
    G = _chorded_cycle(250_000, 4)
    assert isinstance(Dispatcher.should_run("has_bridges", (G,), {}), str)
    assert Dispatcher.should_run("bridges", (G,), {}) is True
    G = _chorded_cycle(250_000, 6)  # 1.17 edges per node
    assert isinstance(Dispatcher.should_run("bridges", (G,), {}), str)


def test_should_run_rule_floors():
    rule = _faster_from("bridges", "bridges", (50, 2), (80, 1.5))
    assert rule({"G": nx.path_graph(100)}) is not None  # a forest
    assert rule({"G": nx.circulant_graph(40, [1, 2])}) is not None  # too few nodes
    assert rule({"G": nx.circulant_graph(60, [1, 2])}) is None  # 2 edges per node from 50
    G = _chorded_cycle(60, 2)  # 90 edges, 1.5 per node, which serves from 80 nodes only
    assert rule({"G": G}) is not None
    G = _chorded_cycle(80, 2)  # 120 edges
    assert rule({"G": G}) is None
    G.remove_edge(0, 2)
    assert rule({"G": G}) is not None
    G.add_edge(0, 0)  # a self-loop is half an edge here, as each end of an edge is
    assert rule({"G": G}) is not None
    G.add_edge(5, 5)
    assert rule({"G": G}) is None


@pytest.mark.parametrize("name", ["bridges", "has_bridges"])
def test_should_run_serves_a_graph_networkx_already_converted(conversions, name):
    f = getattr(nx, name)
    G = nx.path_graph(10_000)
    assert isinstance(Dispatcher.should_run(name, (G,), {}), str)
    f(G, backend="graphblas")
    assert len(conversions) == 1
    assert Dispatcher.should_run(name, (G,), {}) is True
    with graphblas_first():
        assert _same(_outcome(lambda: f(G)), _outcome(lambda: f(G, backend="networkx")))
    assert len(conversions) == 1  # served from NetworkX's cache
    saved = nx.config.cache_converted_graphs
    nx.config.cache_converted_graphs = False
    try:
        assert isinstance(Dispatcher.should_run(name, (G,), {}), str)
    finally:
        nx.config.cache_converted_graphs = saved
    G.add_edge(0, 9999)  # NetworkX drops its conversions of a graph that changes
    assert isinstance(Dispatcher.should_run(name, (G,), {}), str)
    # A conversion NetworkX could not make is no conversion.
    G.__networkx_cache__.setdefault("backends", {})["graphblas"] = {
        (False, False): FAILED_TO_CONVERT
    }
    assert isinstance(Dispatcher.should_run(name, (G,), {}), str)
    small = nx.path_graph(1000)  # cached or not, NetworkX is the faster below 10000 nodes
    assert "converts it" in Dispatcher.should_run(name, (small,), {})
    f(small, backend="graphblas")
    assert "conversion networkx holds" in Dispatcher.should_run(name, (small,), {})
    # NetworkX keeps a view's conversions when the graph under it changes, so none is reused.
    H = nx.path_graph(20_000)
    V = H.subgraph(range(15_000))
    f(V, backend="graphblas")
    assert isinstance(Dispatcher.should_run(name, (V,), {}), str)


@contextmanager
def graphblas_first_but_for(name):
    """`graphblas_first`, with NetworkX alone in `name`'s priority."""
    with graphblas_first():
        nx.config.backend_priority[name] = []
        try:
            yield
        finally:
            del nx.config.backend_priority[name]


@pytest.mark.parametrize("name", ["bridges", "has_bridges"])
def test_should_run_serves_a_root_on_a_cached_conversion(conversions, name):
    """NetworkX searches the root's component alone, which may be small."""
    f = getattr(nx, name)
    G = nx.disjoint_union(nx.grid_2d_graph(400, 400), nx.path_graph(5))
    root = len(G) - 1
    want = _outcome(lambda: f(G, root=root, backend="networkx"))
    with graphblas_first_but_for("node_connected_component"):
        reason = Dispatcher.should_run(name, (G,), {"root": root})
        assert "the root's component alone" in reason
        assert _same(_outcome(lambda: f(G, root=root)), want)
    assert conversions == []
    f(G, backend="graphblas")
    assert len(conversions) == 1
    with graphblas_first_but_for("node_connected_component"):
        assert Dispatcher.should_run(name, (G,), {"root": root}) is True
        assert _same(_outcome(lambda: f(G, root=root)), want)
    assert len(conversions) == 1
    small = nx.path_graph(1000)
    f(small, backend="graphblas")
    with graphblas_first_but_for("node_connected_component"):
        assert "conversion networkx holds" in Dispatcher.should_run(name, (small,), {"root": 0})


@pytest.mark.parametrize("name", ["bridges", "has_bridges"])
def test_should_run_serves_a_root_where_networkx_would_convert_for_its_component(conversions, name):
    """Declined, NetworkX's bridges converts for its dispatched node_connected_component."""
    f = getattr(nx, name)
    G = nx.path_graph(1000)
    with graphblas_first():
        want = _outcome(lambda: f(G, root=3, backend="networkx"))
    assert len(conversions) == 1
    assert getattr(Dispatcher.node_connected_component, "_should_run", None) is None
    G = nx.path_graph(1000)
    with graphblas_first():
        assert Dispatcher.should_run(name, (G,), {"root": 3}) is True
        assert _same(_outcome(lambda: f(G, root=3)), want)
    assert len(conversions) == 2
    assert isinstance(Dispatcher.should_run(name, (G,), {"root": 3}), str)  # NetworkX's priority


@pytest.mark.parametrize("name", ["bridges", "has_bridges"])
def test_should_run_leaves_a_root_on_a_view_to_networkx(name):
    """NetworkX keeps a view's conversion when the graph under it changes.

    Its own `bridges` takes only the component's nodes from `node_connected_component`, so a
    stale conversion misleads this backend's search alone.
    """
    f = getattr(nx, name)
    H = nx.disjoint_union(nx.cycle_graph(30), nx.path_graph(5))
    V = H.subgraph(range(32))  # a view: the cycle and two nodes of the path
    f(V, backend="graphblas")  # NetworkX now holds a conversion of the view
    H.remove_edge(0, 29)  # the cycle is a path now, every edge a bridge
    want = _outcome(lambda: f(V, root=0, backend="networkx"))
    stale = _outcome(lambda: f(V, root=0, backend="graphblas"))
    assert not _same(stale, want)  # the view's conversion is stale
    with graphblas_first():
        assert "the root's component alone" in Dispatcher.should_run(name, (V,), {"root": 0})
        assert _same(_outcome(lambda: f(V, root=0)), want)


# Errors, at the call or at the first next(), as in NetworkX


def _outcome(f):
    try:
        result = f()
    except Exception as exc:
        return "call", type(exc), str(exc)
    if isinstance(result, bool):
        return "value", result
    try:
        return "items", list(result)
    except Exception as exc:
        return "next", type(exc), str(exc)


@pytest.mark.parametrize("name", ["bridges", "has_bridges"])
@pytest.mark.parametrize(
    "case",
    ["directed", "absent root", "unhashable root", "empty with root", "isolated root"],
)
def test_errors_match_networkx(name, case):
    G = nx.Graph([(0, 1), (1, 2)])
    root = None
    if case == "directed":
        G = nx.DiGraph([(0, 1)])
    elif case == "absent root":
        root = 9
    elif case == "unhashable root":
        root = [9]
    elif case == "empty with root":
        G, root = nx.Graph(), 0
    else:
        G.add_node(5)
        root = 5
    f = getattr(nx, name)
    want = _outcome(lambda: f(G, root=root))
    assert _outcome(lambda: f(G, root=root, backend="graphblas")) == want
    with graphblas_first():
        assert _outcome(lambda: f(G, root=root)) == want
    direct = getattr(nxapi, name)
    assert _outcome(lambda: direct(G, root=root)) == want
    if not G.is_directed():
        g = ga.Graph.from_networkx(G)
    else:
        g = ga.DiGraph.from_networkx(G)
    assert _outcome(lambda: direct(g, root=root)) == want
    if case == "directed":
        assert want[:2] == ("call", nx.NetworkXNotImplemented)
    elif case != "isolated root":
        assert want[:2] == (("next" if name == "bridges" else "call"), nx.NodeNotFound)


def test_a_multigraph_is_left_to_networkx():
    """A parallel edge is never a bridge; the matrix would merge it, so the backend declines."""
    G = nx.MultiGraph([(0, 1), (0, 1), (1, 2), (2, 2)])
    assert list(nx.bridges(G)) == [(1, 2)]
    for name in ["bridges", "has_bridges"]:
        f = getattr(nx, name)
        with pytest.raises(NotImplementedError, match="not implemented by 'graphblas'"):
            f(G, backend="graphblas")
        with graphblas_first():
            assert _outcome(lambda f=f: f(G)) == _outcome(lambda f=f: f(G, backend="networkx"))
        # A direct call refuses at the call, as the dispatcher declines before it.
        with pytest.raises(NotImplementedError, match="does not support multigraphs"):
            getattr(nxapi, name)(G)


# The kernel's parts


def test_range_min_max_matches_slicing():
    rng = np.random.default_rng(59)
    for n in [1, 2, 3, 5, 8, 31, 32, 33, 100, 1000]:
        low = rng.integers(-50, 50, n)
        high = rng.integers(-50, 50, n)
        first = rng.integers(0, n, 300)
        span = 1 + (rng.random(300) * (n - first)).astype(int)
        span[:4] = n - first[:4]  # to the end
        least, greatest = _range_min_max(low, high, first, span)
        for a, s, lo, hi in zip(first, span, least, greatest, strict=True):
            assert lo == low[a : a + s].min()
            assert hi == high[a : a + s].max()
    empty = np.empty(0, int)
    least, greatest = _range_min_max(np.arange(3), np.arange(3), empty, empty)
    assert len(least) == len(greatest) == 0


@pytest.mark.parametrize("seed", range(20))
def test_the_spanning_forest_spans_and_is_a_forest(seed):
    G = nx.gnm_random_graph(60, seed * 4, seed=seed)
    edges = np.array(list(G.edges), dtype=np.intp).reshape(-1, 2)
    us, vs = edges[:, 0], edges[:, 1]
    in_forest, label = _spanning_forest(len(G), us, vs)
    F = nx.Graph()
    F.add_nodes_from(G)
    F.add_edges_from(zip(us[in_forest].tolist(), vs[in_forest].tolist(), strict=True))
    assert nx.is_forest(F)
    assert nx.number_connected_components(F) == nx.number_connected_components(G)
    for component in nx.connected_components(G):
        assert len({label[u] for u in component}) == 1
        assert label[next(iter(component))] in component
    assert len(set(label.tolist())) == nx.number_connected_components(G)
