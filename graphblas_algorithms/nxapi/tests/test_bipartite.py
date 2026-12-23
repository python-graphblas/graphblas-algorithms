import networkx as nx
import numpy as np
import pytest
from networkx.algorithms import bipartite

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi
from graphblas_algorithms.algorithms import neighborhood
from graphblas_algorithms.algorithms.bipartite import cluster


def native(G):
    return (ga.DiGraph if G.is_directed() else ga.Graph).from_networkx(G)


BIPARTITE = {
    "a path out of order": nx.Graph([(2, 0), (0, 3), (3, 1)]),
    "two components and an isolated node": nx.Graph({"a": ["b", "c"], "d": ["e"], "f": []}),
    "a directed even cycle": nx.DiGraph([(0, 1), (2, 1), (2, 3), (0, 3)]),
    "one node": nx.empty_graph(1),
    "null": nx.Graph(),
}
NOT_BIPARTITE = {
    "a triangle beside an edge": nx.Graph([(0, 1), (2, 3), (3, 4), (4, 2)]),
    "a self-loop": nx.Graph([(0, 1), (1, 1)]),
    "a directed triangle": nx.DiGraph([(0, 1), (0, 2), (1, 2)]),
}


@pytest.mark.parametrize("G", BIPARTITE.values(), ids=BIPARTITE)
def test_color(G):
    assert bipartite.is_bipartite(native(G)) is True
    colors = bipartite.color(native(G))
    assert colors.keys() == set(G)
    assert set(colors.values()) <= {0, 1}
    assert all(colors[u] != colors[v] for u, v in G.edges)
    assert all(colors[v] == 0 for v in nx.isolates(G))


@pytest.mark.parametrize("G", NOT_BIPARTITE.values(), ids=NOT_BIPARTITE)
def test_not_bipartite(G):
    assert bipartite.is_bipartite(native(G)) is False
    with pytest.raises(nx.NetworkXError, match="not bipartite"):
        bipartite.color(native(G))


def test_sets():
    for G in [nx.path_graph(5), nx.path_graph(4, create_using=nx.DiGraph), nx.empty_graph(1)]:
        assert set(map(frozenset, bipartite.sets(native(G)))) == set(
            map(frozenset, bipartite.sets(G))
        )
    assert bipartite.sets(native(nx.path_graph(4)), top_nodes=[1, 3]) == ({1, 3}, {0, 2})
    with pytest.raises(nx.AmbiguousSolution, match="Disconnected"):
        bipartite.sets(native(nx.empty_graph(2)))
    with pytest.raises(nx.NetworkXPointlessConcept):
        bipartite.sets(native(nx.Graph()))
    with pytest.raises(nx.NetworkXError, match="not bipartite"):
        bipartite.sets(native(nx.cycle_graph(3)))


@pytest.mark.parametrize(
    "nodes", [{"a", "d"}, {"b", "c", "d", "f"}, {"a", "d", "other"}, {"a"}, {"b", "d"}, set()]
)
def test_is_bipartite_node_set(nodes):
    G = BIPARTITE["two components and an isolated node"]
    assert bipartite.is_bipartite_node_set(native(G), nodes) is (
        bipartite.is_bipartite_node_set(G, nodes)
    )


def test_is_bipartite_node_set_errors():
    with pytest.raises(nx.AmbiguousSolution, match="duplicates"):
        bipartite.is_bipartite_node_set(native(nx.path_graph(3)), [0, 0])
    with pytest.raises(nx.NetworkXError, match="not bipartite"):
        bipartite.is_bipartite_node_set(native(nx.cycle_graph(3)), [0])
    with pytest.raises(nx.NetworkXNotImplemented):
        bipartite.is_bipartite_node_set(native(nx.DiGraph([(0, 1)])), [0])


@pytest.mark.parametrize("make", [nx.Graph, nx.DiGraph])
def test_density(make):
    G = make([(0, 3), (1, 3), (1, 4)])
    for nodes in [[3, 4], [0, 1]]:
        assert bipartite.density(native(G), nodes) == bipartite.density(G, nodes)
    assert bipartite.density(native(make()), []) == 0


CLUSTERED = {
    "K(3, 4)": nx.complete_bipartite_graph(3, 4),
    "K5, not bipartite": nx.complete_graph(5),
    "a wheel": nx.wheel_graph(7),
    "triangles only": nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3)),
    "weighted by 0": nx.Graph((u, v, {"weight": 0}) for u, v in nx.cycle_graph(4).edges),
    "no edges": nx.empty_graph(4),
    "null": nx.Graph(),
}


@pytest.mark.parametrize("block_size", [1, 2**23])
@pytest.mark.parametrize("G", CLUSTERED.values(), ids=CLUSTERED)
def test_four_cycles(G, block_size, monkeypatch):
    monkeypatch.setattr(cluster, "_BLOCK_SIZE", block_size)
    through = dict.fromkeys(G, 0)
    for cycle in nx.simple_cycles(G, length_bound=4):
        for node in cycle if len(cycle) == 4 else ():
            through[node] += 1
    expected = bipartite.robins_alexander_clustering(G)
    looped = nx.Graph(G)
    looped.add_edges_from((v, v) for v in list(G)[::2])
    for H in [native(G), native(looped)]:
        assert nxapi.bipartite.butterflies(H) == through
        assert bipartite.robins_alexander_clustering(H) == pytest.approx(expected)


def test_butterflies_of_some_nodes():
    G = native(nx.complete_bipartite_graph(2, 3))
    assert nxapi.bipartite.butterflies(G, [4, 0, "absent"]) == {4: 2, 0: 3}
    assert nxapi.bipartite.butterflies(G, 1) == {1: 3}
    with pytest.raises(nx.NetworkXNotImplemented):
        nxapi.bipartite.butterflies(native(nx.DiGraph([(0, 1)])))


OVERLAPPING = {
    "K(2, 3) and a path": nx.Graph(
        [(0, 5), (0, 6), (0, 7), (1, 5), (1, 6), (1, 7), (2, 7), (2, 8), (3, 8)]
    ),
    "a 6-cycle with a chord": nx.Graph([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3)]),
    "isolated nodes": nx.empty_graph(2),
    "directed": nx.DiGraph(
        [(0, 5), (0, 6), (0, 7), (5, 0), (5, 1), (6, 1), (6, 2), (7, 0), (1, 6), (1, 7), (2, 5)]
    ),
    # 5 and 6 share only 0, which does not join them for 0 itself; 7 shares nothing with them
    "directed, back to the node": nx.DiGraph(
        [(0, 5), (0, 6), (0, 7), (5, 0), (6, 0), (7, 1), (1, 5), (1, 6), (1, 7)]
    ),
}


@pytest.mark.parametrize("block_size", [1, 2**23])
@pytest.mark.parametrize("G", OVERLAPPING.values(), ids=OVERLAPPING)
def test_overlapping_neighborhoods(G, block_size, monkeypatch):
    monkeypatch.setattr(cluster, "_BLOCK_SIZE", block_size)
    some = list(G)[::-2]
    pairs = [v for v in G if len(G[v]) > 1]
    H = native(G)
    for mode in ["dot", "min", "max"]:
        for nodes in [None, some, some * 2]:
            for func in [bipartite.clustering, bipartite.average_clustering]:
                assert func(H, nodes, mode) == pytest.approx(func(G, nodes, mode))
    for nodes in [pairs, pairs[:1], []]:
        expected = bipartite.node_redundancy(G, nodes)
        assert bipartite.node_redundancy(H, nodes) == pytest.approx(expected)


def test_a_node_two_steps_away_without_successors():
    """It has nothing to share, and NetworkX divides by the number of its successors."""
    G = nx.DiGraph([(0, 5), (0, 6), (5, 1), (5, 2), (2, 6)])
    H = native(G)
    for mode in ["dot", "max"]:
        expected = bipartite.latapy_clustering(G, mode=mode)
        assert expected[0] == 0.25
        assert bipartite.latapy_clustering(H, mode=mode) == pytest.approx(expected)
    for graph in [G, H]:
        with pytest.raises(ZeroDivisionError):
            bipartite.latapy_clustering(graph, mode="min")
        assert bipartite.latapy_clustering(graph, [2, 6], mode="min") == {2: 0, 6: 0}


def test_overlapping_neighborhoods_errors():
    G = native(nx.path_graph(3))
    with pytest.raises(nx.NetworkXError, match="Mode"):
        bipartite.latapy_clustering(G, mode="other")
    with pytest.raises(nx.NetworkXError, match="not bipartite"):
        bipartite.average_clustering(native(nx.cycle_graph(3)))
    with pytest.raises(KeyError):
        bipartite.latapy_clustering(G, [99])
    with pytest.raises(nx.NetworkXError, match="fewer than two neighbors"):
        bipartite.node_redundancy(G)


PROJECTIONS = [
    ("projected_graph", {}),
    ("weighted_projected_graph", {}),
    ("weighted_projected_graph", {"ratio": True}),
    ("collaboration_weighted_projected_graph", {}),
    ("overlap_weighted_projected_graph", {}),
    ("overlap_weighted_projected_graph", {"jaccard": False}),
    ("generic_weighted_projected_graph", {}),
]


def _edges(G):
    kind = tuple if G.is_directed() else frozenset
    return {(kind(edge), name): val for *edge, d in G.edges(data=True) for name, val in d.items()}


@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize(("name", "kwargs"), PROJECTIONS)
def test_projections(name, kwargs, cls, monkeypatch):
    project = getattr(bipartite, name)
    for seed in range(12):
        monkeypatch.setattr(neighborhood, "_PAIRS_PER_CHUNK", [5, 2**22][seed % 2])
        rng = np.random.default_rng(seed)
        G = cls(name="g")
        G.add_nodes_from("abcdefghij", kind=3)
        G.nodes["b"]["other"] = 4
        ends = rng.integers(0, 10, (30, 2))
        if seed % 3 > 0:  # one side is the first 5 nodes, and otherwise there are self-loops too
            ends = ends[(ends[:, 0] < 5) != (ends[:, 1] < 5)]
        G.add_weighted_edges_from(("abcdefghij"[u], "abcdefghij"[v], 7.0) for u, v in ends)
        ids = rng.permutation(10)
        B = native(G)
        B = type(B)(
            B._A[np.argsort(ids), np.argsort(ids)].new(),
            key_to_id=dict(zip(G, ids.tolist(), strict=True)),
            name="g",
        )
        B._node_attrs = {"kind": dict.fromkeys(G, 3), "other": {"b": 4}}
        # One side, some of it, and a node given twice. NetworkX adds nodes that are not given.
        for nodes in ["edcba", "ab", "aba", ""]:
            expected = project(G, nodes, **kwargs)
            P = project(B, nodes, **kwargs)
            assert type(P) is type(B)
            assert dict(P.nodes(data=True)) == dict(expected.nodes(data=True))
            assert "".join(P).startswith("".join(dict.fromkeys(nodes)))
            assert P.graph == expected.graph
            assert P.number_of_edges() == expected.number_of_edges()
            assert _edges(P) == pytest.approx(_edges(expected))


@pytest.mark.parametrize(("name", "kwargs"), PROJECTIONS)
def test_projections_have_the_data_the_graph_has_now(name, kwargs):
    B = ga.Graph.from_networkx(nx.path_graph(4), weight="weight")
    B = B.with_matrix(B.matrix.apply("times", 2))  # with weights, which the call does not read
    project = getattr(bipartite, name)
    B.graph["year"] = 2025
    assert project(B, [0, 2], **kwargs).graph == {"year": 2025}
    B.graph["year"] = 2026
    assert project(B, [0, 2], **kwargs).graph == {"year": 2026}


def test_projections_errors():
    G = nx.path_graph(4)
    for H in [G, native(G)]:
        for name, kwargs in PROJECTIONS:
            with pytest.raises(KeyError):
                getattr(bipartite, name)(H, [0, 99, 1, 2, 3], **kwargs)
        with pytest.raises(nx.NetworkXAlgorithmError, match="size of the nodes to project"):
            bipartite.weighted_projected_graph(H, [0, 2, 0, 2])
    for module in [bipartite, nxapi.bipartite]:
        with pytest.raises(NotImplementedError):
            module.projected_graph(native(G), [0, 2], multigraph=True)
        assert set(module.projected_graph(native(G), [0, 2], multigraph=0)) == {0, 2}
        with pytest.raises(NotImplementedError):
            module.generic_weighted_projected_graph(native(G), [0, 2], weight_function=max)


def test_projections_keep_or_refuse_the_data_of_a_networkx_graph():
    """NetworkX says that two of the five keep it, and converts without it for the others."""
    G = nx.davis_southern_women_graph()
    women = G.graph["top"]
    nx.set_edge_attributes(G, {edge: {"year": 1939, "at": "x"} for edge in G.edges})  # not read
    for name, kwargs in PROJECTIONS:
        project = getattr(bipartite, name)
        if name in {"projected_graph", "generic_weighted_projected_graph"}:
            P = project(G, women, backend="graphblas", **kwargs)
            assert P.nodes[women[0]] == {"bipartite": 0}
        else:
            with pytest.raises(NotImplementedError):
                project(G, women, backend="graphblas", **kwargs)


CENTRALITIES = [
    ("degree_centrality", {}),
    ("betweenness_centrality", {}),
    ("closeness_centrality", {}),
    ("closeness_centrality", {"normalized": False}),
]
# Edges from the side "abc" to the side "wxyz"
EDGES = [("a", "w"), ("a", "x"), ("b", "x"), ("b", "y"), ("c", "y"), ("c", "z"), ("a", "y")]
ONE_SIDE = {
    "connected": (nx.Graph(EDGES), "abc"),
    "the smaller side is the other": (nx.Graph(EDGES), "wxyz"),
    "in pieces": (nx.Graph({"a": "wx", "b": "x", "c": "yz", "d": ""}), "abcd"),
    "directed": (nx.DiGraph(EDGES), "abc"),
    "directed both ways": (nx.DiGraph([*EDGES, ("x", "c"), ("w", "b")]), "abc"),
    "an edge within a side and a self-loop": (nx.Graph([*EDGES, ("a", "b"), ("x", "x")]), "abc"),
    "a directed self-loop": (nx.DiGraph([*EDGES, ("x", "x")]), "abc"),
    "a node named twice": (nx.Graph(EDGES), "abca"),
    "a node of the other side": (nx.Graph(EDGES), "abw"),
}


@pytest.mark.parametrize(("name", "kwargs"), CENTRALITIES)
@pytest.mark.parametrize("case", ONE_SIDE)
def test_centralities(case, name, kwargs):
    G, side = ONE_SIDE[case]
    G = G.copy()
    nx.set_edge_attributes(G, {edge: 2 + i for i, edge in enumerate(G.edges)}, "weight")
    func = getattr(bipartite, name)
    expected = func(G, side, **kwargs)
    for result in [
        func(native(G), side, **kwargs),
        func(G, list(side), **kwargs, backend="graphblas"),
    ]:
        assert result == pytest.approx(expected, rel=1e-12)
        assert {type(value) for value in result.values()} == {float}


def test_closeness_follows_the_edges_out_of_a_node():
    """NetworkX's other `closeness_centrality` sums the lengths into a node."""
    G = nx.DiGraph([("a", "x"), ("a", "y"), ("b", "y")])
    result = bipartite.closeness_centrality(native(G), "ab")
    assert {node for node, value in result.items() if value > 0} == {"a", "b"}


@pytest.mark.parametrize(("name", "kwargs"), CENTRALITIES)
@pytest.mark.parametrize(
    ("G", "side"),
    [
        (nx.Graph(), ""),
        (nx.Graph(EDGES), ""),
        (nx.Graph(EDGES), "abcwxyz"),
        (nx.empty_graph(1), [0]),
        (nx.star_graph(3), [0]),  # no path can pass through a leaf
        (nx.path_graph(2), [0]),
        (nx.Graph(EDGES), ["a", "b", "absent"]),
    ],
    ids=["null", "no side", "one side", "one node", "star", "one edge", "an absent node"],
)
def test_centralities_where_networkx_may_raise(G, side, name, kwargs):
    func = getattr(bipartite, name)
    try:
        expected = func(G, side, **kwargs)
    except (KeyError, ZeroDivisionError, nx.NodeNotFound) as exc:
        with pytest.raises(type(exc)):
            func(native(G), side, **kwargs)
    else:
        assert func(native(G), side, **kwargs) == pytest.approx(expected, rel=1e-12)
