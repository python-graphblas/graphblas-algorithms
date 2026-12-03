"""`moral_graph` as NetworkX builds it: its graph's data copied, with co-parents joined."""

import copy

import networkx as nx
import numpy as np
import pytest
from graphblas import monoid

import graphblas_algorithms as ga
from graphblas_algorithms import algorithms, nxapi
from graphblas_algorithms.interface import Dispatcher
from graphblas_algorithms.nxapi import moral

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")


@pytest.fixture(autouse=True)
def _any_graph(monkeypatch):
    """Serve every graph on the automatic path too, which `should_run` may leave to NetworkX."""
    monkeypatch.setattr(moral, "_FEWEST_PARENT_PAIRS_PER_EDGE", 0)


def assert_same(got, expected, G):
    """NetworkX's graph, data and class, with copies of `G`'s data as NetworkX makes them."""
    assert type(got) is type(expected)
    assert got.graph == expected.graph
    assert list(got) == list(expected)
    assert got._node == expected._node
    assert got._adj == expected._adj
    # One dict for each edge, the same in both directions, as `add_edges_from` gives.
    seen = {}
    for u, nbrs in got._adj.items():
        for v, data in nbrs.items():
            assert type(data) is type(expected._adj[u][v])
            assert got._adj[v][u] is data
            assert seen.setdefault(id(data), frozenset((u, v))) == frozenset((u, v))
    # Deep copies: no dict or value of `G`'s is the result's.
    assert got.graph is not G.graph
    assert "obj" not in got.graph or got.graph["obj"] is not G.graph["obj"]
    for node, data in got._node.items():
        assert data is not G._node[node]
        assert "obj" not in data or data["obj"] is not G._node[node]["obj"]
    for u, v, data in got.edges(data=True):
        for a, b in ((u, v), (v, u)):
            if b in G._adj.get(a, {}):
                assert data is not G._adj[a][b]
                assert data.get("obj") is None or data["obj"] is not G._adj[a][b].get("obj")


def _pick(rng, items):
    """One of `items` itself, not a NumPy copy of it."""
    return items[int(rng.integers(len(items)))]


def _keys(rng, n):
    kind = _pick(rng, ["int", "str", "tuple", "mixed"])
    if kind == "int":
        keys = rng.choice(10 * n + 10, n, replace=False).tolist()
    elif kind == "str":
        keys = [f"n{i}" for i in range(n)]
    elif kind == "tuple":
        keys = [(i, i % 3) for i in range(n)]
    else:
        keys = [i if i % 2 else f"n{i}" for i in range(n)]
    return [keys[i] for i in rng.permutation(n).tolist()]


def _data(rng, seed):
    """Edge or node data: none, a weight, or several values with a list among them."""
    kind = rng.random()
    if kind < 0.4:
        return {}
    if kind < 0.7:
        return {"weight": _pick(rng, [1, 2.5, -3, 0.0, True])}
    return {
        "weight": float(rng.random()),
        "obj": [seed, float(rng.random())],
        "tag": _pick(rng, "abc"),
    }


def random_digraph(seed):
    """A directed graph with self-loops, isolated nodes, two-way edges and data of each kind."""
    rng = np.random.default_rng(seed)
    n = _pick(rng, [0, 1, 2, 3, 5, 8, 13, 21, 34])
    keys = _keys(rng, n)
    G = nx.DiGraph()
    if rng.random() < 0.5:
        G.graph.update(name=f"g{seed}", obj=[seed])
    for key in keys:
        G.add_node(key, **_data(rng, seed))
    shape = _pick(rng, ["gnp", "dag", "parents", "two-way"])
    p = _pick(rng, [0.05, 0.15, 0.4, 0.8])
    order = {key: i for i, key in enumerate(keys)}
    for u in keys:
        for v in keys:
            if u == v:
                if rng.random() < 0.1:
                    G.add_edge(u, v, **_data(rng, seed))
            elif (shape == "dag" and order[u] > order[v]) or (shape == "parents" and order[v] >= 3):
                continue  # acyclic, or few children with many parents
            elif rng.random() < p:
                G.add_edge(u, v, **_data(rng, seed))
                if shape == "two-way" and rng.random() < 0.5:
                    G.add_edge(v, u, **_data(rng, seed))
    return G


@pytest.mark.parametrize("seed", range(330))
def test_random_graphs_follow_networkx(seed):
    G = random_digraph(seed)
    expected = nx.moral_graph(G, backend="networkx")
    assert_same(nx.moral_graph(G, backend="graphblas"), expected, G)
    # Again, on the conversion NetworkX cached for the first call.
    assert_same(nx.moral_graph(G, backend="graphblas"), expected, G)


@pytest.mark.parametrize("seed", range(0, 330, 11))
def test_a_conversion_cached_for_another_name_serves_it(seed):
    """The weighted conversion `pagerank` caches is the one the answer is built beside."""
    G = random_digraph(seed)
    expected = nx.moral_graph(G, backend="networkx")
    try:
        nx.pagerank(G, backend="graphblas")  # converts, and caches, before it runs
    except (nx.PowerIterationFailedConvergence, nx.NetworkXException):
        pass
    assert len(G) == 0 or G.__networkx_cache__["backends"]["graphblas"]
    assert_same(nx.moral_graph(G, backend="graphblas"), expected, G)


@pytest.mark.parametrize("seed", range(0, 330, 11))
def test_served_on_the_automatic_path(seed):
    G = random_digraph(seed)
    expected = nx.moral_graph(G, backend="networkx")
    with nx.config(fallback_to_nx=False), nx.config.backend_priority(generators=["graphblas"]):
        got = nx.moral_graph(G)
    assert_same(got, expected, G)


@pytest.mark.parametrize("seed", range(0, 330, 11))
def test_a_direct_call_builds_from_the_graph_given(seed):
    G = random_digraph(seed)
    assert_same(nxapi.moral_graph(G), nx.moral_graph(G, backend="networkx"), G)


def test_parents_of_a_child_are_joined_and_the_rest_kept():
    G = nx.DiGraph(name="g")
    G.add_node(0, colour="red", obj=[1, 2])
    G.add_edge(1, 0, w=1, a="x")
    G.add_edge(0, 1, w=2, b="y")  # two-way: the later direction's values win, as NetworkX's
    G.add_edge(2, 0, w=3)  # 1 and 2 share 0, and are joined already
    G.add_edge(1, 2, w=9)
    G.add_edges_from([(3, 4), (5, 4), (6, 4)])  # 3, 5 and 6 share 4
    G.add_edge(4, 4, loop=True)  # 4 is its own parent, already joined to the others
    got = nx.moral_graph(G, backend="graphblas")
    assert_same(got, nx.moral_graph(G, backend="networkx"), G)
    assert got.edges[0, 1] == {"w": 1, "a": "x", "b": "y"}
    assert got.edges[1, 2] == {"w": 9}
    assert got.edges[4, 4] == {"loop": True}
    assert {frozenset(e) for e in got.edges(3)} == {frozenset(e) for e in [(3, 4), (3, 5), (3, 6)]}
    assert got.edges[3, 5] == {}


def test_the_new_edges_are_bare_and_their_own():
    G = nx.DiGraph([(0, 9), (1, 9), (2, 9)])
    got = nx.moral_graph(G, backend="graphblas")
    new = [got._adj[u][v] for u, v in [(0, 1), (0, 2), (1, 2)]]
    assert new == [{}, {}, {}]
    assert len({id(data) for data in new}) == 3
    got.edges[0, 1]["x"] = 1
    assert got.edges[1, 0] == {"x": 1}
    assert got.edges[0, 2] == {}


@pytest.mark.parametrize("make", [nx.Graph, nx.MultiGraph])
def test_an_undirected_graph_raises_as_in_networkx(make):
    G = make([(0, 1)])
    with pytest.raises(nx.NetworkXNotImplemented, match="not implemented for undirected type"):
        nx.moral_graph(G, backend="graphblas")
    with pytest.raises(nx.NetworkXNotImplemented, match="not implemented for undirected type"):
        nxapi.moral_graph(G)


def _declined(exc):
    """The reason this backend gave, which NetworkX keeps as the cause of its own error."""
    messages = []
    while exc is not None:
        messages.append(str(exc))
        exc = exc.__cause__
    return " ".join(messages)


def test_a_multigraph_is_left_to_networkx():
    G = nx.MultiDiGraph([(0, 2), (1, 2), (0, 2)])
    assert isinstance(Dispatcher.can_run("moral_graph", (G,), {}), str)
    expected = nx.moral_graph(G, backend="networkx")
    with nx.config(fallback_to_nx=False), nx.config.backend_priority(generators=["graphblas"]):
        got = nx.moral_graph(G)
    assert type(got) is nx.MultiGraph
    assert nx.utils.edges_equal(
        got.edges(keys=True, data=True), expected.edges(keys=True, data=True)
    )
    with pytest.raises(NotImplementedError, match="multigraphs"):
        nxapi.moral_graph(G)


class EdgeData(dict):
    pass


class SubGraph(nx.Graph):
    edge_attr_dict_factory = EdgeData


class SubDiGraph(nx.DiGraph):
    def to_undirected_class(self):
        return SubGraph


def test_a_subclass_gets_networkx_s_answer():
    G = SubDiGraph([(0, 2, {"w": 1}), (1, 2)])
    expected = nx.moral_graph(G, backend="networkx")
    assert type(expected) is SubGraph
    assert type(expected.edges[0, 1]) is EdgeData
    with nx.config(fallback_to_nx=False), nx.config.backend_priority(generators=["graphblas"]):
        assert_same(nx.moral_graph(G), expected, G)
    # Called directly, the subclass is asked to add the edges itself.
    assert_same(nxapi.moral_graph(G), expected, G)


def test_this_backend_s_own_graph_is_declined():
    """It holds no NetworkX data to copy; NetworkX answers where it may fall back."""
    G = nx.DiGraph([(0, 2, {"weight": 2}), (1, 2)])
    B = ga.DiGraph.from_networkx(G, weight="weight")
    with pytest.raises(NotImplementedError, match="not converted from one that is still alive"):
        nxapi.moral_graph(B)
    with nx.config(fallback_to_nx=False), pytest.raises(NotImplementedError):
        nx.moral_graph(B)
    with nx.config(fallback_to_nx=True):
        got = nx.moral_graph(B)
    assert type(got) is nx.Graph
    assert got._adj == nx.moral_graph(B.to_networkx(), backend="networkx")._adj


def test_a_copied_conversion_is_declined_and_networkx_answers():
    """A copy's cache holds a copy of the conversion, which no NetworkX graph made."""
    G = nx.DiGraph([(0, 2, {"w": 1}), (1, 2), (3, 2)])
    G.add_node(0, colour="red")
    nx.moral_graph(G, backend="graphblas")  # caches the conversion
    C = copy.deepcopy(G)
    assert any(C.__networkx_cache__.get("backends", {}).values())
    with pytest.raises(NotImplementedError) as info:
        nx.moral_graph(C, backend="graphblas")
    assert "not converted from one that is still alive" in _declined(info.value)
    with nx.config(fallback_to_nx=False), nx.config.backend_priority(generators=["graphblas"]):
        assert_same(nx.moral_graph(C), nx.moral_graph(G, backend="networkx"), C)


def test_a_view_whose_graph_lost_a_node_is_declined():
    """NetworkX keeps a view's cached conversion when the graph under it changes."""
    G = nx.DiGraph([(0, 2), (1, 2), (3, 2), (4, 0)])
    view = G.subgraph([0, 1, 2, 3])
    nx.moral_graph(view, backend="graphblas")  # caches the view's conversion
    G.remove_node(1)  # a co-parent
    with pytest.raises(NotImplementedError) as info:
        nx.moral_graph(view, backend="graphblas")
    assert "changed since it was converted" in _declined(info.value)
    with nx.config(fallback_to_nx=False), nx.config.backend_priority(generators=["graphblas"]):
        got = nx.moral_graph(view)
    assert_same(got, nx.moral_graph(view, backend="networkx"), view)


def test_views_are_built_from_the_view():
    G = random_digraph(7)
    for view in (G.reverse(copy=False), G.subgraph(list(G)[::2])):
        assert_same(
            nx.moral_graph(view, backend="graphblas"),
            nx.moral_graph(view, backend="networkx"),
            view,
        )


@pytest.mark.parametrize("seed", range(0, 330, 5))
def test_the_graphblas_moral_graph_is_the_structure(seed):
    G = random_digraph(seed)
    if not len(G):
        return
    B = ga.DiGraph.from_networkx(G)
    M = algorithms.moral_graph(B)
    assert not M.is_directed()
    assert M._weight is None
    assert M._A.dtype == bool
    assert M._A.reduce_scalar(monoid.land).get(True)
    expected = nx.moral_graph(G, backend="networkx")
    got = M.to_networkx()
    assert set(got) == set(expected)
    assert {frozenset(e) for e in got.edges} == {frozenset(e) for e in expected.edges}
    pairs = algorithms.co_parents(B)
    rows, cols, _ = pairs.to_coo()
    assert (rows < cols).all()
    keys = B.id_to_key
    for u, v in zip(rows.tolist(), cols.tolist(), strict=True):
        assert not G.has_edge(keys[u], keys[v])
        assert not G.has_edge(keys[v], keys[u])
    assert pairs.nvals == expected.number_of_edges() - G.to_undirected().number_of_edges()


def _parents_of_one_child(k):
    """`k` parents of one child: k edges and k * (k - 1) / 2 pairs of parents."""
    return nx.DiGraph((parent, "child") for parent in range(k))


def _converted(G):
    return bool(G.__networkx_cache__.get("backends", {}).get("graphblas"))


def test_should_run_leaves_few_pairs_of_parents_to_networkx(monkeypatch):
    monkeypatch.setattr(moral, "_FEWEST_PARENT_PAIRS_PER_EDGE", 5)
    few, many = _parents_of_one_child(10), _parents_of_one_child(11)  # 4.5 and 5 per edge
    assert isinstance(Dispatcher.should_run("moral_graph", (few,), {}), str)
    assert Dispatcher.should_run("moral_graph", (many,), {}) is True
    # A self-loop makes its node one of its own parents, as in NetworkX's loop.
    few.add_edge("child", "child")  # 11 edges, 55 pairs
    assert Dispatcher.should_run("moral_graph", (few,), {}) is True
    assert Dispatcher.should_run("moral_graph", (nx.DiGraph(),), {}) is True
    view = many.subgraph([*range(10), "child"])
    assert isinstance(Dispatcher.should_run("moral_graph", (view,), {}), str)
    for G, served in [(_parents_of_one_child(10), False), (_parents_of_one_child(11), True)]:
        expected = nx.moral_graph(G, backend="networkx")
        with nx.config(fallback_to_nx=False), nx.config.backend_priority(generators=["graphblas"]):
            assert_same(nx.moral_graph(G), expected, G)
        assert _converted(G) == served
