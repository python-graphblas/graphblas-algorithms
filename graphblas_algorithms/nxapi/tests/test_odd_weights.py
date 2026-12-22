"""Shortest paths over weights of NaN, inf and zero, against NetworkX."""

import itertools

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

NAN, INF = float("nan"), float("inf")


def outcome(func, *args, **kwargs):
    try:
        return func(*args, **kwargs)
    except nx.NetworkXException as e:
        return type(e), str(e)


@pytest.mark.parametrize(
    "weights", [[NAN], [INF], [0], [0.0], [NAN, 1.0], [INF, 1.0], [0.0, 2.0], [NAN, INF, 0.0, 1.5]]
)
@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
def test_bellman_ford_and_floyd_warshall(weights, cls):
    """NetworkX takes no edge of NaN or inf here, so what lies past one is out of reach."""
    rng = np.random.default_rng(0)
    for _ in range(5):
        G = nx.empty_graph(12, create_using=cls)
        for u, v in rng.integers(0, 12, (18, 2)).tolist():
            if u != v:
                G.add_edge(u, v, weight=weights[rng.integers(len(weights))])
        H = (ga.DiGraph if G.is_directed() else ga.Graph).from_networkx(G, weight="weight")
        lengths = dict(nx.all_pairs_bellman_ford_path_length(G))
        assert {u: dict(d) for u, d in nx.all_pairs_bellman_ford_path_length(H)} == lengths
        everywhere = {u: {v: lengths[u].get(v, INF) for v in G} for u in G}
        assert {u: dict(d) for u, d in nx.floyd_warshall(H).items()} == everywhere
        assert nx.negative_edge_cycle(H) is False
        for u in G:
            assert dict(nx.single_source_bellman_ford_path_length(H, u)) == lengths[u]
            theirs = outcome(nx.bellman_ford_path_length, G, 0, u)
            assert outcome(nx.bellman_ford_path_length, H, 0, u) == theirs
            path = outcome(nx.bellman_ford_path, H, 0, u)
            if u in lengths[0]:
                assert nx.path_weight(G, path, "weight") == lengths[0][u]
            else:
                assert path == outcome(nx.bellman_ford_path, G, 0, u)


@pytest.mark.parametrize("weights", [[-INF, 1.0, 5.0], [-INF, -INF, 2.0], [-INF, 1e308, 1e308]])
def test_a_weight_of_minus_inf_makes_any_cycle_negative(weights):
    """NetworkX finds some of these cycles only, depending on where its search starts."""
    path = [(0, 1, weights[0]), (1, 2, weights[1])]
    for edges, expected in [(path, False), ([*path, (2, 0, weights[2])], True)]:
        G = nx.DiGraph()
        G.add_weighted_edges_from(edges)
        assert nx.negative_edge_cycle(G, backend="graphblas") is expected
        assert ga.negative_edge_cycle(ga.DiGraph.from_networkx(G, weight="weight")) is expected
        # An undirected edge can be followed there and back
        assert nx.negative_edge_cycle(G.to_undirected(), backend="graphblas") is True
    G.add_edge(2, 0, weight=INF)  # no path takes it
    assert nx.negative_edge_cycle(G, backend="graphblas") is False


def test_a_cycle_past_a_weight_of_minus_inf():
    """Its weights add up to 1.7, also beside weights that they would round away in."""
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, -INF), (1, 2, 1.9), (2, 3, -2.1), (3, 1, 1.9), (4, 5, 1e16)])
    assert nx.negative_edge_cycle(G, backend="graphblas") is False
    G.add_edge(3, 1, weight=0.1)
    assert nx.negative_edge_cycle(G, backend="graphblas") is True


def test_a_weight_of_nan_is_no_edge_to_the_other_names():
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 1.0), (1, 2, NAN), (0, 3, 2.0), (3, 2, 5.0)])
    without = G.copy()
    without.remove_edge(1, 2)
    kwargs = {"distance": "weight", "backend": "graphblas"}
    for name in ("closeness_centrality", "harmonic_centrality"):
        got = getattr(nx, name)(G, **kwargs)
        assert dict(got) == pytest.approx(getattr(nx, name)(without, distance="weight"))
    assert sorted(nx.ego_graph(G, 0, 4, **kwargs)) == [0, 1, 3]


def test_a_path_through_edges_that_cancel():
    """Rounding makes the cycle of weight 0 look negative; the walk back has to end."""
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 1.0), (1, 2, 1e16), (2, 3, -1e16), (3, 1, 0.0), (2, 4, 1.0)])
    H = ga.DiGraph.from_networkx(G, weight="weight")
    for target in G:
        path = outcome(nx.bellman_ford_path, H, 0, target)
        assert path[0] in {0, nx.NetworkXUnbounded}


def test_normalized_laplacian_of_a_node_whose_weights_sum_to_inf():
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, INF), (1, 2, 1.0), (2, 3, 1.0)])
    got = nx.normalized_laplacian_matrix(G, backend="graphblas")
    np.testing.assert_allclose(got.toarray(), nx.normalized_laplacian_matrix(G).toarray())


def test_every_pair_with_a_distance_has_a_predecessor():
    """Around a cycle of weight 0, rounding can leave no edge that is exactly on a shortest path."""
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(300):
        G = nx.empty_graph(8, create_using=nx.DiGraph)
        for u, v in rng.integers(0, 8, (14, 2)).tolist():
            if u != v:
                G.add_edge(u, v, weight=[-0.1, 0.2, 0.3][rng.integers(3)])
        P, D = outcome(nx.floyd_warshall_predecessor_and_distance, G, backend="graphblas")
        if P is nx.NetworkXUnbounded:
            continue
        for u, v in itertools.permutations(G, 2):
            if D[u][v] < INF:
                path = [v]
                while path[-1] != u:
                    path.append(P[u][path[-1]])
                    assert len(path) <= len(G)
                assert nx.path_weight(G, path[::-1], "weight") == pytest.approx(D[u][v], abs=1e-12)
                checked += 1
    assert checked > 1000


@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize(
    ("name", "keyword"),
    [
        ("average_shortest_path_length", "weight"),
        ("closeness_centrality", "distance"),
        ("harmonic_centrality", "distance"),
        ("harmonic_diameter", "weight"),
        ("hyper_wiener_index", "weight"),
        ("wiener_index", "weight"),
    ],
)
def test_every_weight_is_inf_or_every_weight_is_nan(name, keyword, cls):
    """No length is a number of steps times such a weight, though all the weights are equal."""
    if name == "hyper_wiener_index" and cls is nx.DiGraph:
        pytest.skip("not defined for directed graphs")
    G = nx.complete_graph(4, create_using=cls)
    kwargs = {keyword: "weight"}
    nx.set_edge_attributes(G, INF, "weight")
    got, want = (getattr(nx, name)(G, **kwargs, backend=b) for b in ("graphblas", "networkx"))
    assert got == want
    nx.set_edge_attributes(G, NAN, "weight")  # each is no edge
    got = outcome(getattr(nx, name), G, **kwargs, backend="graphblas")
    assert got == outcome(getattr(nx, name), nx.empty_graph(4, create_using=cls), **kwargs)


def test_a_path_that_needs_an_edge_of_nan():
    """The pairs without a length must not be left out of a sum."""
    G = nx.path_graph(4)
    nx.set_edge_attributes(G, 1.0, "weight")
    G.edges[1, 2]["weight"] = NAN
    for name in ("wiener_index", "hyper_wiener_index", "schultz_index", "gutman_index"):
        assert getattr(nx, name)(G, weight="weight", backend="graphblas") == INF
    with pytest.raises(nx.NetworkXError, match="not connected"):
        nx.average_shortest_path_length(G, weight="weight", backend="graphblas")
    G.add_edge(1, 2, weight=5.0)
    G.add_edge(0, 3, weight=NAN)  # not needed
    assert nx.wiener_index(G, weight="weight", backend="graphblas") == 5 + 2 * 6 + 7 + 2
