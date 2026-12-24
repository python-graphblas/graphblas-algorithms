import networkx as nx
import numpy as np
import pytest
from networkx.algorithms import bipartite

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi
from graphblas_algorithms.algorithms import similarity
from graphblas_algorithms.algorithms.bipartite import cluster
from graphblas_algorithms.interface import Dispatcher
from graphblas_algorithms.tests._graphs import native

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
        monkeypatch.setattr(similarity, "_PAIRS_PER_CHUNK", [5, 2**22][seed % 2])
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
    with pytest.raises(NotImplementedError):
        bipartite.projected_graph(native(G), [0, 2], multigraph=True)
    assert set(bipartite.projected_graph(native(G), [0, 2], multigraph=0)) == {0, 2}
    with pytest.raises(NotImplementedError):
        bipartite.generic_weighted_projected_graph(native(G), [0, 2], weight_function=max)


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


def _two_sides(seed, weights=("float", "int", "negative")):
    """A bipartite graph, mostly in pieces and with isolated nodes, and the nodes of one side."""
    rng = np.random.default_rng(seed)
    n_top, n_bottom = rng.integers(1, 12, 2)
    names = [f"node {i}" for i in rng.permutation(n_top + n_bottom)]
    G = nx.Graph()
    G.add_nodes_from(rng.permutation(names).tolist())
    weight = {
        "float": rng.random,
        "int": lambda: int(rng.integers(0, 4)),
        "negative": lambda: int(rng.integers(-9, 3)),
    }[weights[seed % len(weights)]]
    share = rng.choice([0.1, 0.3, 1])
    for u in names[:n_top]:
        for v in names[n_top:]:
            if rng.random() < share:
                G.add_edge(*rng.permutation([u, v]).tolist(), cost=weight())
    return G, names[:n_top]


def _check_matching(G, matching, top):
    assert all(G.has_edge(u, v) and matching[v] == u for u, v in matching.items())
    assert all((u in top) != (v in top) for u, v in matching.items())


@pytest.mark.parametrize("seed", range(40))
def test_matchings_and_covers(seed):
    G, top = _two_sides(seed)
    H = native(G, weight=None)
    expected = bipartite.maximum_matching(G, top, backend="networkx")
    for find in [bipartite.hopcroft_karp_matching, bipartite.eppstein_matching]:
        for nodes in [top, iter(top)]:
            matching = find(H, nodes)
            _check_matching(G, matching, top)
            assert len(matching) == len(expected)
    cover = bipartite.to_vertex_cover(H, matching, top)
    assert len(cover) == len(matching) / 2
    assert all(u in cover or v in cover for u, v in G.edges)
    # Any largest matching gives the same cover, and half of the dict will do
    of_top = {u: v for u, v in expected.items() if u in top}
    for pairs in [matching, expected, of_top]:
        assert bipartite.to_vertex_cover(H, pairs, top) == cover
        assert bipartite.to_vertex_cover(G, pairs, top, backend="networkx") == cover
    # A smaller matching gives a larger cover
    for pairs in [{}, dict(list(of_top.items())[:1])]:
        expected = bipartite.to_vertex_cover(G, pairs, top, backend="networkx")
        assert bipartite.to_vertex_cover(H, pairs, top) == expected


@pytest.mark.parametrize("seed", range(40))
def test_minimum_weight_full_matching(seed):
    G, top = _two_sides(seed)
    H = native(G, weight="cost")
    for weight in ["cost", None]:
        try:
            expected = bipartite.minimum_weight_full_matching(G, top, weight, backend="networkx")
        except ValueError:
            with pytest.raises(ValueError, match="leaves nodes of both sides alone"):
                bipartite.minimum_weight_full_matching(H, top, weight)
            continue
        matching = bipartite.minimum_weight_full_matching(H, top, weight)
        _check_matching(G, matching, top)
        assert len(matching) == len(expected)
        cost, least = (
            sum(G.edges[edge].get(weight, 1) for edge in pairs.items())
            for pairs in (matching, expected)
        )
        assert cost == pytest.approx(least)


def test_matchings_find_the_sides_of_a_connected_graph():
    G = nx.Graph([("c", 1), (1, "a"), ("a", 2), (3, "a")])  # "c" comes first, so it is on top
    H = native(G)
    matching = bipartite.maximum_matching(H)
    assert matching["c"] == 1
    assert matching["a"] in {2, 3}
    assert len(matching) == len(bipartite.eppstein_matching(H)) == 4
    assert bipartite.to_vertex_cover(H, matching) == {"c", "a"}
    assert bipartite.to_vertex_cover(G, matching, backend="networkx") == {"c", "a"}
    assert len(bipartite.minimum_weight_full_matching(H)) == 4


MATCHINGS = [
    bipartite.hopcroft_karp_matching,
    bipartite.eppstein_matching,
    bipartite.minimum_weight_full_matching,
    lambda G, top_nodes=None: bipartite.to_vertex_cover(G, {}, top_nodes),
]


@pytest.mark.parametrize("find", MATCHINGS)
def test_matchings_of_what_has_no_two_sides(find):
    with pytest.raises(nx.AmbiguousSolution, match="Disconnected"):
        find(native(nx.Graph([(0, 1), (2, 3)])))
    with pytest.raises(nx.NetworkXPointlessConcept):
        find(native(nx.Graph()))
    with pytest.raises(nx.NetworkXError, match="not bipartite"):
        find(native(nx.cycle_graph(3)))


@pytest.mark.parametrize("find", MATCHINGS)
def test_matchings_where_top_nodes_are_not_one_side(find):
    G = native(nx.Graph([(0, 2), (0, 3), (1, 3), (2, 3)]))
    if find is MATCHINGS[2]:  # as in NetworkX, only the edges between the two sides count
        assert find(G, [0, 1]) == {0: 2, 2: 0, 1: 3, 3: 1}
        assert find(G, [2, 3]) == {0: 2, 2: 0, 1: 3, 3: 1}
        return
    with pytest.raises(nx.NetworkXError, match="not bipartite"):
        find(G, [2, 3])
    if find is MATCHINGS[3]:  # what it returned would not cover the edge 2-3
        with pytest.raises(nx.NetworkXError, match="not bipartite"):
            find(G, [0, 1])
    else:
        assert find(G, [0, 1]) == {0: 2, 2: 0, 1: 3, 3: 1}


def test_matchings_with_absent_or_no_nodes():
    G = native(nx.Graph([(0, 1)]))
    assert bipartite.eppstein_matching(G, [0, "absent"]) == {0: 1, 1: 0}  # as in NetworkX
    for find in [bipartite.maximum_matching, *MATCHINGS[2:]]:
        with pytest.raises(KeyError, match="absent"):
            find(G, [0, "absent"])
    for matching in [{0: "absent"}, {"absent": 0}]:
        with pytest.raises(KeyError, match="absent"):
            bipartite.to_vertex_cover(G, matching, [0])
    for H in [native(nx.Graph()), native(nx.empty_graph(3))]:
        assert bipartite.maximum_matching(H, []) == {}
        assert bipartite.eppstein_matching(H, []) == {}
        assert bipartite.to_vertex_cover(H, {}, []) == set()
        with pytest.raises(nx.NetworkXError, match="row_order is empty"):
            bipartite.minimum_weight_full_matching(H, [])


@pytest.mark.parametrize("find", MATCHINGS)
def test_matchings_of_a_directed_graph(find):
    G = nx.DiGraph([(0, 2), (3, 0), (3, 1)])
    both_ways = G.to_undirected()
    assert find(native(G), [0, 1]) == find(native(both_ways), [0, 1])
    if find is MATCHINGS[3]:
        with pytest.raises(nx.NetworkXError, match="not bipartite"):  # as 0-1 is on one side
            find(native(nx.DiGraph([*G.edges, (0, 1)])), [0, 1])
    # A NetworkX graph is left to NetworkX, which reads the edge from 0 only
    names = ["hopcroft_karp_matching", "eppstein_matching", "minimum_weight_full_matching"]
    for name, args in [*((name, ([0, 1],)) for name in names), ("to_vertex_cover", ({}, [0, 1]))]:
        assert Dispatcher.should_run(name, (G, *args), {}) is not True
        assert Dispatcher.should_run(name, (both_ways, *args), {}) is True


def test_a_long_path_can_be_matched():
    n = 20_000
    names = np.random.default_rng(0).permutation(n).tolist()
    G = native(nx.path_graph(names))
    matching = bipartite.maximum_matching(G)
    assert [matching[u] for u in names[::2]] == names[1::2]
    assert len(bipartite.to_vertex_cover(G, matching)) == n // 2


@pytest.mark.parametrize("seed", range(40))
def test_min_edge_cover(seed):
    G, _ = _two_sides(seed)
    G.remove_nodes_from(list(nx.isolates(G)))
    H = native(G, weight=None)
    ends = H.vector_to_dict(ga.bipartite.minimum_edge_cover(H), values_are_keys=True)
    assert ends.keys() == set(G)  # which NetworkX refuses if the graph is in pieces
    assert all(G.has_edge(u, v) for u, v in ends.items())
    n_pairs = ga.bipartite.maximum_matching(H).nvals / 2
    assert len({frozenset(pair) for pair in ends.items()}) == len(G) - n_pairs
    try:
        expected = bipartite.min_edge_cover(G, backend="networkx")
    except nx.AmbiguousSolution:
        with pytest.raises(nx.AmbiguousSolution):
            bipartite.min_edge_cover(H)
        return
    for algorithm in [None, bipartite.maximum_matching, bipartite.eppstein_matching]:
        cover = bipartite.min_edge_cover(H, algorithm)
        assert len(cover) == len(expected)
        assert all(G.has_edge(u, v) and (v, u) in cover for u, v in cover)
        assert {u for u, _ in cover} == set(G)


def test_min_edge_cover_refuses_what_networkx_does():
    for G, error, message in [
        (nx.Graph({0: [1], 2: []}), nx.NetworkXException, "no edge cover exists"),
        (nx.Graph([(0, 1), (2, 3)]), nx.AmbiguousSolution, "Disconnected"),
        (nx.cycle_graph(3), nx.NetworkXError, "not bipartite"),
        (nx.Graph([(0, 0)]), nx.NetworkXError, "not bipartite"),
        (nx.DiGraph([(0, 1)]), nx.NetworkXNotImplemented, "directed"),
    ]:
        for H, kwargs in [(G, {"backend": "networkx"}), (native(G), {})]:
            with pytest.raises(error, match=message):
                bipartite.min_edge_cover(H, **kwargs)
    with pytest.raises(NotImplementedError):
        bipartite.min_edge_cover(native(nx.path_graph(2)), nx.max_weight_matching)
    with pytest.raises(ValueError, match="'c' has no edge"):
        ga.bipartite.minimum_edge_cover(ga.Graph.from_edges(["a"], ["b"], nodes=["a", "b", "c"]))


@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize("seed", range(15))
def test_birank(seed, cls):
    """After as many steps as NetworkX takes; edges lead to `top`, which is all NetworkX reads."""
    rng = np.random.default_rng(seed)
    G = cls()
    top, others = [f"t{i}" for i in range(6)], [f"b{i}" for i in range(9)]
    G.add_nodes_from(rng.permutation(top + others).tolist())
    for v, u in rng.integers(0, [9, 6], (20, 2)):
        G.add_edge(others[v], top[u], cost=float(rng.integers(0, 5)))
    known = [
        {side[i]: value for i, value in zip(rng.integers(0, 6, 2), [scale, 0.5], strict=True)}
        for side, scale in [(top, 1000), (others, 3)]
    ]
    for options in [
        {},
        {"weight": "cost"},
        {"weight": "cost", "alpha": 0.5, "tol": 1e-3},
        {"top_personalization": known[0]},
        {"bottom_personalization": known[1], "beta": 0.9, "weight": "cost"},
        {"top_personalization": known[0], "bottom_personalization": known[1], "tol": 1e-9},
        # A node on the wrong side and an absent one are overlooked, but count for the default
        {"top_personalization": {others[0]: 1, "absent": 1}, "bottom_personalization": known[1]},
    ]:
        expected = bipartite.birank(G, top, **options, max_iter=1000, backend="networkx")
        for graph, backend in [(native(G, weight=options.get("weight")), None), (G, "graphblas")]:
            ranks = bipartite.birank(graph, iter(top), **options, max_iter=1000, backend=backend)
            assert ranks == pytest.approx(expected, rel=1e-10)


def test_birank_errors():
    G = nx.path_graph(4)
    for options in [
        {"alpha": -0.1},
        {"beta": 1.1},
        {"top_personalization": {0: -1}},
        {"top_personalization": {1: -1}},  # on the wrong side
        {"nodes": [0, 1, 2, 3]},
        {"nodes": []},
    ]:
        for backend in ["networkx", "graphblas"]:
            with pytest.raises(nx.NetworkXAlgorithmError):
                bipartite.birank(G, **({"nodes": [0, 2]} | options), backend=backend)
    with pytest.raises(nx.PowerIterationFailedConvergence):
        bipartite.birank(native(G), [0, 2], max_iter=1)
    with pytest.raises(KeyError):
        bipartite.birank(native(G), [0, 2, "absent"])
    with pytest.raises(TypeError):
        bipartite.birank(native(G), [0, 2], top_personalization={0: None})


@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
def test_birank_of_edges_that_lead_from_top_nodes():
    """A user names the users or the products: the edges are the same."""
    G = nx.DiGraph([("ann", "tea"), ("bob", "tea"), ("bob", "cup")])
    expected = bipartite.birank(G.to_undirected(), ["ann", "bob"], backend="networkx")
    assert bipartite.birank(native(G), ["ann", "bob"]) == pytest.approx(expected)
    with nx.config.backend_priority(algos=["graphblas"]):  # which leaves it to NetworkX
        assert np.isnan(list(bipartite.birank(G, ["ann", "bob"]).values())).all()
