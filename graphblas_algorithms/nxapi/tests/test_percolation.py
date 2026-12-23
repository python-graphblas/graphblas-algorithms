import networkx as nx
import pytest

import graphblas_algorithms as ga


@pytest.mark.parametrize("weight", [None, "weight"])
@pytest.mark.parametrize("directed", [False, True])
def test_matches_networkx(directed, weight):
    G = nx.gnp_random_graph(30, 0.1, seed=4, directed=directed)
    G.add_edge(3, 3)
    for u, v in G.edges:
        G[u][v]["weight"] = 1 + (u + v) % 3
    G.add_nodes_from((v, {"percolation": v % 4 / 3}) for v in range(20))  # the others count as 1
    G.add_nodes_from((v, {"ill": v % 3 == 0}) for v in G)
    # The value of a key that is no node is in the sum too
    states = {v: v % 5 for v in G} | {"visitor": 2}
    native = (ga.DiGraph if directed else ga.Graph).from_networkx(G)
    for kwargs in ({}, {"attribute": "ill"}, {"attribute": None}, {"states": states}):
        expected = nx.percolation_centrality(G, weight=weight, **kwargs)
        assert max(expected.values()) > 0
        for graph in (G, native):
            got = nx.percolation_centrality(graph, weight=weight, **kwargs, backend="graphblas")
            assert got == pytest.approx(expected, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize(
    ("G", "states"),
    [
        (nx.path_graph(2), None),
        (nx.path_graph(4), {0: 0, 1: 0.5, 2: 0, 3: 0}),  # the others of node 1 add up to 0
        (nx.path_graph(4), dict.fromkeys(range(4), 0)),
        (nx.DiGraph([(0, 1), (1, 2)]), {0: 0, 1: 0, 2: 1}),
    ],
)
def test_undefined(G, states):
    for backend in ("networkx", "graphblas"):
        with pytest.raises(ZeroDivisionError):
            nx.percolation_centrality(G, states=states, backend=backend)


@pytest.mark.parametrize(
    ("G", "states"),
    [
        (nx.Graph(), None),
        (nx.empty_graph(1), None),
        (nx.empty_graph(3), dict.fromkeys(range(3), 0)),
        (nx.DiGraph([(0, 1), (0, 2), (0, 0)]), {0: 1, 1: 0, 2: 0}),  # nothing leads to node 0
    ],
)
def test_nothing_between(G, states):
    got = nx.percolation_centrality(G, states=states, backend="graphblas")
    assert got == nx.percolation_centrality(G, states=states) == dict.fromkeys(G, 0)


def test_a_node_without_a_state():
    with pytest.raises(KeyError):
        nx.percolation_centrality(nx.path_graph(3), states={0: 1, 1: 1}, backend="graphblas")
