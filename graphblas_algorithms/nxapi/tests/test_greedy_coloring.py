import random

import networkx as nx
import pytest

import graphblas_algorithms as ga

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")
SERVED = [
    "largest_first",
    "random_sequential",
    nx.coloring.strategy_largest_first,
    nx.coloring.strategy_random_sequential,
]


@pytest.mark.parametrize("strategy", SERVED)
@pytest.mark.parametrize("directed", [False, True])
def test_neighbors_have_different_colors(strategy, directed):
    for seed in range(10):
        G = nx.gnp_random_graph(25, 0.2, seed=seed, directed=directed)
        G = nx.relabel_nodes(G, "zyxwvutsrqponmlkjihgfedcba".__getitem__)
        G.add_edge("z", "z")
        H = (ga.DiGraph if directed else ga.Graph).from_networkx(G)
        color = nx.greedy_color(H, strategy)
        assert set(color) == set(G)
        assert all(color[u] != color[v] for u, v in G.edges if u != v)
        neighbors = G.to_undirected()
        for u in G:  # each color is needed
            assert set(range(color[u])) <= {color[v] for v in neighbors[u]}


def test_the_default_strategy_gives_the_colors_of_networkx():
    for seed in range(20):
        G = nx.gnp_random_graph(50, 0.2, seed=seed)
        G.add_edges_from([(3, 3), (9, 9)])
        color = nx.greedy_color(ga.Graph.from_networkx(G))
        assert dict(color) == nx.greedy_color(G, backend="networkx")


def test_the_random_strategy_follows_the_random_module():
    H = ga.Graph.from_networkx(nx.star_graph(5))
    first = []
    for seed in [*range(20), *range(20)]:
        random.seed(seed)
        first.append(nx.greedy_color(H, "random_sequential")[0])
    assert set(first) == {0, 1}  # the center has the largest degree, but it is not always first
    assert first[:20] == first[20:]


@pytest.mark.parametrize("strategy", ["DSATUR", "smallest_last", lambda G, colors: list(G)])
def test_other_strategies_are_refused(strategy):
    G = nx.path_graph(4)
    with pytest.raises(NotImplementedError):
        nx.greedy_color(ga.Graph.from_networkx(G), strategy)
    with pytest.raises(NotImplementedError):
        ga.nxapi.coloring.greedy_color(G, strategy)
    with pytest.raises(NotImplementedError):
        nx.greedy_color(ga.Graph.from_networkx(G), interchange=True)


def test_a_strategy_that_does_not_exist():
    with pytest.raises(nx.NetworkXError, match="best not valid"):
        nx.greedy_color(ga.Graph.from_networkx(nx.path_graph(4)), "best")
    assert nx.greedy_color(ga.Graph.from_networkx(nx.Graph()), "best") == {}
