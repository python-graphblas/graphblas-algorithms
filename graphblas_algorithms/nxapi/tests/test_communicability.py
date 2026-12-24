import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga

BETWEENNESS = nx.communicability_betweenness_centrality
FUNCTIONS = [
    nx.communicability,
    nx.communicability_exp,
    nx.subgraph_centrality,
    nx.subgraph_centrality_exp,
    nx.estrada_index,
    BETWEENNESS,
]


def _random(seed, *, parts=False):
    """With names that are not in order and weights, which are not used."""
    G = nx.gnp_random_graph(16, 0.15 if parts else 0.3, seed=seed)
    if not parts:
        nx.add_path(G, range(16))
    G.add_edge(3, 3)
    for u, v, data in G.edges(data=True):
        data["weight"] = u + v + 0.5
    return nx.relabel_nodes(G, {node: f"n{node * 7 % 17}" for node in G})


@pytest.mark.parametrize("func", FUNCTIONS)
def test_against_networkx(func):
    for seed in range(5):
        G = _random(seed, parts=func is not BETWEENNESS and seed > 2)
        expected = func(G, backend="networkx")
        for H in [G, ga.Graph.from_networkx(G), ga.Graph.from_networkx(G, weight="weight")]:
            result = func(H, backend="graphblas")
            if func in FUNCTIONS[:2]:
                assert [*result] == [*G]
                for node, row in result.items():
                    assert row == pytest.approx(expected[node], rel=1e-10, abs=1e-10)
            else:
                assert result == pytest.approx(expected, rel=1e-10, abs=1e-10)


def test_normalized():
    G = _random(1)
    expected = nx.subgraph_centrality(G, normalized=True, backend="networkx")
    # NetworkX's `subgraph_centrality_exp` raises AttributeError
    for func in [nx.subgraph_centrality, nx.subgraph_centrality_exp]:
        assert func(G, normalized=True, backend="graphblas") == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("func", FUNCTIONS)
@pytest.mark.parametrize("graph", [nx.Graph(), nx.empty_graph(1), nx.path_graph(2)])
def test_the_smallest_graphs(func, graph):
    result, expected = (func(graph, backend=x) for x in ["graphblas", "networkx"])
    if func in FUNCTIONS[:2] and len(graph) > 0:
        result, expected = (next(iter(x.values())) for x in [result, expected])
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("func", FUNCTIONS)
def test_directed_graphs(func):
    for G in [nx.DiGraph([(0, 1)]), ga.DiGraph.from_edges([0], [1])]:
        with pytest.raises(nx.NetworkXNotImplemented):
            func(G, backend="graphblas")


def test_what_no_walk_joins():
    G = nx.Graph([(0, 1), (1, 2), (3, 4)])
    result = nx.communicability(G, backend="graphblas")
    assert result[0][3] == result[4][1] == 0
    result = BETWEENNESS(G, backend="graphblas")  # NetworkX has NaN for every node
    assert result[1] == pytest.approx(2 / 12)
    assert result[3] == result[4] == 0


def test_edges_of_weight_0():
    """They are no edges for NetworkX in some of these functions, which a bare call keeps."""
    G = nx.Graph([(0, 1), (1, 2), (2, 0)], weight=3)
    G.add_edge(2, 3, weight=0)
    H = nx.Graph([*G.edges])
    with nx.config.backend_priority(algos=["graphblas"]):
        for func in FUNCTIONS[2:5]:
            expected = func(G, backend="networkx")
            assert func(G) == pytest.approx(expected)
            assert func(H) != pytest.approx(expected)
            assert func(ga.Graph.from_networkx(G, weight="weight")) == pytest.approx(func(H))
        assert nx.communicability(G) == nx.communicability(H)


def test_nodes_that_are_far_apart():
    """NetworkX has numbers, if rough ones, which a bare call still gives."""
    G = nx.path_graph(200)
    with pytest.raises(NotImplementedError):
        BETWEENNESS(ga.Graph.from_networkx(G))
    with nx.config.backend_priority(algos=["graphblas"]):
        assert BETWEENNESS(G)[100] == pytest.approx(0.5, rel=0.1)


def test_numbers_that_are_too_large_for_a_float():
    G = nx.complete_graph(720)
    H = ga.Graph.from_networkx(G)
    for func in [nx.communicability, nx.subgraph_centrality]:
        with pytest.raises(NotImplementedError):
            func(H)
        with nx.config.backend_priority(algos=["graphblas"]):
            result = func(G)
        assert (result if func is nx.subgraph_centrality else result[0])[1] == np.inf
    assert nx.estrada_index(H) == np.inf
    result = nx.subgraph_centrality(H, normalized=True)
    assert result[0] == pytest.approx(1 / 720)
    with pytest.raises(NotImplementedError):  # NetworkX has NaN, after a long time
        BETWEENNESS(H)


LAPLACIANS = [nx.directed_laplacian_matrix, nx.directed_combinatorial_laplacian_matrix]


@pytest.mark.parametrize("func", LAPLACIANS)
def test_directed_laplacians_against_networkx(func):
    walks = set()
    for seed in range(12):
        G = nx.gnp_random_graph(9, 0.12 + 0.02 * seed, seed=seed, directed=True)
        if seed == 11:
            G = nx.cycle_graph(9, nx.DiGraph)
        G.add_weighted_edges_from([(u, v, 1 + (u + 2 * v) % 4) for u, v in G.edges])
        G = nx.relabel_nodes(G, {node: f"n{node * 7 % 11}" for node in G})
        is_strong = nx.is_strongly_connected(G)
        walks.add(is_strong and nx.is_aperiodic(G) or is_strong * "lazy")
        calls = [{}, {"weight": None}, {"walk_type": "pagerank", "alpha": 0.6}]
        calls.append({"nodelist": [*G][::-1]})
        if is_strong:
            calls.append({"walk_type": "lazy"})
        if is_strong and nx.is_aperiodic(G):  # or NetworkX may take a wrong eigenvector
            calls.append({"walk_type": "random"})
        for kwargs in calls:
            expected = func(G, **kwargs, backend="networkx")
            for H in [G, ga.DiGraph.from_networkx(G, weight=kwargs.get("weight", "weight"))]:
                result = func(H, **kwargs, backend="graphblas")
                assert type(result) is np.ndarray
                np.testing.assert_allclose(result, expected, atol=1e-10)
    assert walks == {True, "", "lazy"}


@pytest.mark.parametrize("func", LAPLACIANS)
@pytest.mark.parametrize(
    ("G", "kwargs"),
    [
        (nx.DiGraph(), {}),
        (nx.DiGraph(), {"walk_type": "random"}),
        (nx.cycle_graph(4, nx.DiGraph), {"walk_type": "slow"}),
        (nx.cycle_graph(4, nx.DiGraph), {"walk_type": "pagerank", "alpha": 1}),
        (nx.cycle_graph(4, nx.DiGraph), {"nodelist": []}),
        (nx.cycle_graph(4, nx.DiGraph), {"nodelist": [1, 1]}),
        (nx.cycle_graph(4, nx.DiGraph), {"nodelist": [1, 7]}),
        (nx.cycle_graph(4), {}),
    ],
)
def test_directed_laplacians_raise_the_same_errors(func, G, kwargs):
    errors = []
    for backend in ["networkx", "graphblas"]:
        with pytest.raises(nx.NetworkXException) as info:
            func(G, **kwargs, backend=backend)
        errors.append(info.type)
    assert errors[0] is errors[1]


@pytest.mark.parametrize("func", LAPLACIANS)
def test_a_walk_that_cannot_reach_every_node(func):
    """NetworkX's matrix has a random part here, so there is nothing to compare with."""
    G = nx.path_graph(5, nx.DiGraph)
    for walk_type in ["random", "lazy"]:
        with pytest.raises(nx.NetworkXError, match="strongly connected"):
            func(G, walk_type=walk_type, backend="graphblas")
