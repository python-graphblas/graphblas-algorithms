"""Blocks and cut nodes against NetworkX: the same sets, as NetworkX's own tests compare them."""

from itertools import pairwise

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi
from graphblas_algorithms.interface import Dispatcher

from ..components.biconnected import _a_self_loop
from .test_bridge_set import GRAPHS, STORAGE, _outcome, _shuffled, _stored, graphblas_first

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

NAMES = [
    "articulation_points",
    "biconnected_component_edges",
    "biconnected_components",
    "is_biconnected",
]


def _node_type(G, u):
    return type(next(v for v in G if v == u))


def _edge_sets(components):
    return {frozenset(frozenset(edge) for edge in block) for block in components}


def _without_loops(components):
    return [[edge for edge in block if edge[0] != edge[1]] for block in components]


def _check(G):
    place = {node: i for i, node in enumerate(G)}
    # Cut nodes: NetworkX's set, each once, in node order, as the graph's own objects.
    want = list(nx.articulation_points(G))
    got = list(nx.articulation_points(G, backend="graphblas"))
    assert set(got) == set(want)
    assert len(got) == len(set(got)) == len(want)
    assert [place[u] for u in got] == sorted(place[u] for u in got)
    assert all(type(u) is _node_type(G, u) for u in got)
    # Blocks as sets of nodes, each block once.
    want = list(nx.biconnected_components(G))
    got = list(nx.biconnected_components(G, backend="graphblas"))
    assert all(type(block) is set for block in got)
    assert {frozenset(block) for block in got} == {frozenset(block) for block in want}
    assert len(got) == len(want)
    assert all(type(u) is _node_type(G, u) for block in got for u in block)
    # Blocks as lists of edges: every edge of the graph once, a self-loop at a node with other
    # edges in one block of its node, where NetworkX's placing follows its search.
    want = list(nx.biconnected_component_edges(G))
    got = list(nx.biconnected_component_edges(G, backend="graphblas"))
    assert all(type(block) is list for block in got)
    assert _edge_sets(_without_loops(got)) == _edge_sets(_without_loops(want))
    edges = [frozenset(edge) for block in got for edge in block]
    assert len(edges) == len(set(edges))
    loops = {u for u, v in G.edges if u == v and len(G[u]) > 1}
    assert {frozenset(edge) for edge in G.edges if edge[0] != edge[1] or edge[0] in loops} == set(
        edges
    )
    for block in got:
        nodes = {u for edge in block if edge[0] != edge[1] for u in edge}
        assert all(u in nodes for u, v in block if u == v)
    if not loops:
        assert _edge_sets(got) == _edge_sets(want)
    # One block of every node.
    result = nx.is_biconnected(G, backend="graphblas")
    assert type(result) is bool
    assert result == nx.is_biconnected(G)


@pytest.mark.parametrize(("name", "G"), GRAPHS, ids=[name for name, _ in GRAPHS])
def test_blocks_match_networkx(name, G):
    _check(G)


@pytest.mark.parametrize("fmt", STORAGE)
def test_the_answer_does_not_depend_on_how_the_matrix_is_stored(fmt):
    """`to_coo` lists a matrix's entries in the order the matrix keeps them, by row or column."""
    graphs = [nx.barbell_graph(5, 3), nx.grid_2d_graph(4, 4), nx.ladder_graph(6)]
    graphs += [G for _, G in GRAPHS[::10]]
    for G in graphs:
        g = _stored(G, fmt)
        assert g._A.ss.format == fmt
        got = list(nxapi.articulation_points(g))
        assert set(got) == set(nx.articulation_points(G))
        assert len(got) == len(set(got))
        want = {frozenset(block) for block in nx.biconnected_components(G)}
        assert {frozenset(block) for block in nxapi.biconnected_components(g)} == want
        got = _without_loops(nxapi.biconnected_component_edges(g))
        assert _edge_sets(got) == _edge_sets(_without_loops(nx.biconnected_component_edges(G)))
        assert nxapi.is_biconnected(g) is nx.is_biconnected(G)


def _small_graphs():
    """Every graph of up to 7 nodes, up to isomorphism, and some joined at a node or an edge."""
    graphs = list(nx.graph_atlas_g())
    rng = np.random.default_rng(74)
    for i in range(60):
        parts = [graphs[int(rng.integers(len(graphs)))] for _ in range(int(rng.integers(2, 4)))]
        G = nx.disjoint_union_all(parts)
        for _ in range(int(rng.integers(0, 4))):
            if len(G) > 1:
                u, v = rng.choice(list(G), 2, replace=False).tolist()
                if i % 2:
                    G = nx.contracted_nodes(G, u, v, self_loops=False)
                else:
                    G.add_edge(u, v)
        graphs.append(_shuffled(G, rng))
    return graphs


def test_every_small_graph_and_some_joined():
    for G in _small_graphs():
        _check(G)


@pytest.mark.parametrize(
    "G",
    [
        nx.Graph(),
        nx.empty_graph(1),
        nx.empty_graph(2),
        nx.path_graph(2),
        nx.path_graph(3),
        nx.cycle_graph(3),
        nx.complete_graph(5),
        nx.star_graph(4),
        nx.Graph([(0, 0)]),
        nx.Graph([(0, 0), (0, 1)]),
        nx.Graph([(0, 1), (1, 1)]),
        nx.Graph([(0, 1), (1, 2), (2, 0), (0, 0), (3, 3)]),
        nx.disjoint_union(nx.cycle_graph(4), nx.cycle_graph(3)),
        nx.disjoint_union(nx.path_graph(2), nx.empty_graph(1)),
        nx.barbell_graph(4, 0),
        nx.barbell_graph(4, 3),
        nx.grid_2d_graph(4, 5),
        nx.wheel_graph(6),
        nx.complete_bipartite_graph(2, 5),
    ],
    ids=lambda G: f"{len(G)}-{G.number_of_edges()}",
)
def test_edge_cases(G):
    _check(G)


@pytest.mark.parametrize("n", [3, 1000, 200_000])
def test_a_long_path_and_cycle(n):
    G = nx.path_graph(n)
    assert list(nx.articulation_points(G, backend="graphblas")) == list(range(1, n - 1))
    assert len(list(nx.biconnected_components(G, backend="graphblas"))) == n - 1
    assert nx.is_biconnected(G, backend="graphblas") is (n == 2)
    G.add_edge(0, n - 1)
    assert list(nx.articulation_points(G, backend="graphblas")) == []
    assert list(nx.biconnected_components(G, backend="graphblas")) == [set(range(n))]
    assert nx.is_biconnected(G, backend="graphblas") is True


def test_is_biconnected_where_it_ends_early():
    """No edge at a node, one edge at a node of three or more, or two components: no search."""
    cases = {
        "isolated": nx.disjoint_union(nx.cycle_graph(5), nx.empty_graph(1)),
        "leaf": nx.lollipop_graph(4, 1),
        "two cycles": nx.disjoint_union(nx.cycle_graph(5), nx.cycle_graph(4)),
        "one edge": nx.path_graph(2),
        "one edge and a node": nx.disjoint_union(nx.path_graph(2), nx.empty_graph(1)),
        "two cycles at a node": nx.Graph([(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 0)]),
        "a cycle with a loop": nx.Graph([(0, 1), (1, 2), (2, 0), (1, 1)]),
    }
    for G in cases.values():
        assert nx.is_biconnected(G, backend="graphblas") is nx.is_biconnected(G)


def test_node_order_where_ids_do_not_follow_it():
    """The `union` here lists the second graph's nodes first but numbers them last."""
    G = nx.Graph([(0, 1), (1, 2)])
    H = nx.Graph([("a", "b"), ("b", "c"), ("c", "a"), ("c", "d")])
    U = nx.union(G, H, backend="graphblas")
    assert list(U) == ["a", "b", "c", "d", 0, 1, 2]
    assert U._key_to_id["a"] > U._key_to_id[2]
    assert list(nx.articulation_points(U, backend="graphblas")) == ["c", 1]
    assert list(nxapi.articulation_points(U)) == ["c", 1]
    blocks = {frozenset(block) for block in nxapi.biconnected_components(U)}
    assert blocks == {frozenset("abc"), frozenset("cd"), frozenset({0, 1}), frozenset({1, 2})}
    edges = _edge_sets(nxapi.biconnected_component_edges(U))
    assert edges == _edge_sets(nx.biconnected_component_edges(nx.union(G, H)))


def test_blocks_from_a_forest_with_edges_off_it_at_its_root(monkeypatch):
    """Blocks from any spanning forest, here a search's: edges off it at its root, in two subtrees.

    The forest `_spanning_forest` builds kept every edge at a root on each graph tried, so this
    one is given by hand.
    """
    from graphblas_algorithms.algorithms import bridges
    from graphblas_algorithms.algorithms.components import biconnected

    G = ga.Graph.from_networkx(nx.Graph([(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 0)]))
    tree = {(0, 1), (1, 2), (0, 3), (3, 4)}
    spanning_forest = bridges._spanning_forest

    def search_forest(n, us, vs):
        if len(us) != 6:  # the blocks' own graph
            return spanning_forest(n, us, vs)
        in_forest = np.array([edge in tree for edge in zip(us.tolist(), vs.tolist(), strict=True)])
        return in_forest, np.zeros(n, np.intp)

    monkeypatch.setattr(bridges, "_spanning_forest", search_forest)
    f = bridges._forest_numbers(len(G), *bridges._entries_by_row(G.get_property("offdiag")))
    assert set(zip(f.off_u.tolist(), f.off_v.tolist(), strict=True)) == {(0, 2), (0, 4)}
    assert f.parent.tolist() == [-1, 0, 1, 0, 3]
    assert biconnected.articulation_ids(G).tolist() == [0]
    nodes, starts = biconnected.block_node_ids(G)
    blocks = {frozenset(nodes[a:b].tolist()) for a, b in pairwise(starts.tolist())}
    assert blocks == {frozenset({0, 1, 2}), frozenset({0, 3, 4})}
    us, vs, starts = biconnected.block_edge_ids(G)
    edges = {
        frozenset(map(frozenset, zip(us[a:b].tolist(), vs[a:b].tolist(), strict=True)))
        for a, b in pairwise(starts.tolist())
    }
    assert edges == {
        frozenset(map(frozenset, [(0, 1), (1, 2), (0, 2)])),
        frozenset(map(frozenset, [(0, 3), (3, 4), (0, 4)])),
    }
    assert biconnected.is_biconnected(G) is False


# A backend graph, through NetworkX and directly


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


def _as_sets(name, outcome):
    if outcome[0] != "items":
        return outcome
    if name == "biconnected_component_edges":
        return "items", _edge_sets(outcome[1])
    if name == "biconnected_components":
        return "items", {frozenset(block) for block in outcome[1]}
    return "items", set(outcome[1])


@pytest.mark.parametrize("name", NAMES)
def test_a_backend_graph_is_served_through_networkx_without_a_conversion(conversions, name):
    G = nx.barbell_graph(4, 2)
    G.add_edges_from([(20, 21), (21, 22), (22, 20), (22, 23)])
    g = ga.Graph.from_networkx(G)
    f = getattr(nx, name)
    want = _as_sets(name, _outcome(lambda: f(G, backend="networkx")))
    assert _as_sets(name, _outcome(lambda: f(g))) == want
    with graphblas_first():
        assert _as_sets(name, _outcome(lambda: f(g))) == want
    assert _as_sets(name, _outcome(lambda: getattr(nxapi, name)(g))) == want
    assert conversions == []


@pytest.mark.parametrize("name", NAMES[:3])
def test_a_direct_call_reads_the_graph_at_the_first_next(name):
    """As NetworkX's generators do: a change made after the call and before `next()` is seen."""
    results = []
    for f in [getattr(nx, name), getattr(nxapi, name)]:
        G = nx.path_graph(5)
        blocks = f(G)
        G.add_edge(0, 4)
        results.append(_as_sets(name, _outcome(lambda blocks=blocks: blocks)))
    assert results[0] == results[1]
    assert results[0] != _as_sets(name, _outcome(lambda: f(nx.path_graph(5))))


# The automatic path: should_run


def _reason(name, G):
    return Dispatcher.should_run(name, (G,), {})


@pytest.mark.parametrize("name", NAMES)
def test_should_run_leaves_small_networkx_graphs_to_networkx(conversions, name):
    f = getattr(nx, name)
    for G in [nx.cycle_graph(1000), nx.grid_2d_graph(100, 100), nx.barbell_graph(50, 10)]:
        assert isinstance(_reason(name, G), str)
        with graphblas_first():
            assert _as_sets(name, _outcome(lambda G=G: f(G))) == _as_sets(
                name, _outcome(lambda G=G: f(G, backend="networkx"))
            )
    assert conversions == []
    # A backend graph has nothing to convert, so nothing to weigh.
    assert _reason(name, ga.Graph.from_networkx(nx.path_graph(5))) is True


def test_should_run_leaves_every_graph_that_must_be_converted():
    """With the conversion counted, no floor of nodes and edges per node kept out the losses."""
    G = nx.circulant_graph(300_000, [1, 2])
    assert all(isinstance(_reason(name, G), str) for name in NAMES)


def test_should_run_leaves_a_self_loop_to_networkx():
    assert _a_self_loop(nx.cycle_graph(5)) is None
    G = nx.cycle_graph(5)
    G.add_edge(3, 3)
    assert isinstance(_a_self_loop(G), str)


def test_should_run_serves_a_graph_networkx_already_converted(conversions):
    G = nx.cycle_graph(10_000)
    G.add_edge(0, 0)
    reasons = [_reason(name, G) for name in NAMES]
    assert all(isinstance(reason, str) for reason in reasons)
    nx.is_biconnected(G, backend="graphblas")
    assert len(conversions) == 1
    assert [_reason(name, G) is True for name in NAMES] == [True, False, True, True]
    assert isinstance(_reason("biconnected_component_edges", G), str)  # its self-loop
    assert G.__networkx_cache__["graphblas_facts"]["a self-loop"] is True  # read once a version
    with graphblas_first():
        for name in NAMES:
            f = getattr(nx, name)
            assert _as_sets(name, _outcome(lambda f=f: f(G))) == _as_sets(
                name, _outcome(lambda f=f: f(G, backend="networkx"))
            )
    assert len(conversions) == 1  # served from NetworkX's cache, or left to NetworkX
    G.remove_edge(0, 0)  # NetworkX drops its conversions of a graph that changes
    assert all(isinstance(_reason(name, G), str) for name in NAMES)
    nx.is_biconnected(G, backend="graphblas")
    assert all(_reason(name, G) is True for name in NAMES)
    G = nx.path_graph(10_000)
    nx.is_biconnected(G, backend="graphblas")
    assert all(_reason(name, G) is True for name in NAMES)
    G = nx.cycle_graph(9_999)  # under 10000 nodes, cached or not: the floor `_faster_from` sets
    assert all("converts it" in _reason(name, G) for name in NAMES)
    nx.is_biconnected(G, backend="graphblas")
    assert all("conversion networkx holds" in _reason(name, G) for name in NAMES)
    # NetworkX keeps a view's conversions when the graph under it changes, so none is reused.
    V = nx.cycle_graph(20_000).subgraph(range(15_000))
    nx.is_biconnected(V, backend="graphblas")
    assert all(isinstance(_reason(name, V), str) for name in NAMES)


# Errors, at the call, as in NetworkX


@pytest.mark.parametrize("name", NAMES)
def test_a_directed_graph_raises_at_the_call(name):
    G = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
    f = getattr(nx, name)
    want = _outcome(lambda: f(G))
    assert want[:2] == ("call", nx.NetworkXNotImplemented)
    assert _outcome(lambda: f(G, backend="graphblas")) == want
    with graphblas_first():
        assert _outcome(lambda: f(G)) == want
    direct = getattr(nxapi, name)
    assert _outcome(lambda: direct(G)) == want
    assert _outcome(lambda: direct(ga.DiGraph.from_networkx(G))) == want


@pytest.mark.parametrize("name", NAMES)
def test_a_multigraph_is_left_to_networkx(name):
    """The matrix would merge parallel edges, which make a block of their own, so it declines."""
    G = nx.MultiGraph([(0, 1), (0, 1), (1, 2)])
    f = getattr(nx, name)
    with pytest.raises(NotImplementedError, match="not implemented by 'graphblas'"):
        f(G, backend="graphblas")
    with graphblas_first():
        assert _as_sets(name, _outcome(lambda: f(G))) == _as_sets(
            name, _outcome(lambda: f(G, backend="networkx"))
        )
    with pytest.raises(NotImplementedError, match="does not support multigraphs"):
        getattr(nxapi, name)(G)
