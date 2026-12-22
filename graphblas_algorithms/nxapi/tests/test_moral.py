import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")


def random_graph(seed, *, directed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 20))
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(range(n))
    edges = rng.integers(0, n, (int(rng.integers(0, 3 * n)), 2)).tolist()
    G.add_edges_from((u, v, {"weight": int(rng.integers(2, 9))}) for u, v in edges)
    return G


@pytest.mark.parametrize("seed", range(20))
def test_moral_graph(seed):
    G = random_graph(seed, directed=True)
    expected = nx.moral_graph(G)
    for *_, data in expected.edges(data=True):
        data.setdefault("weight", 1)  # of an edge between two parents
    M = nx.moral_graph(ga.DiGraph.from_networkx(G, weight="weight"))
    assert nx.utils.graphs_equal(M.to_networkx(), expected)


def test_moral_graph_is_of_a_directed_graph():
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.moral_graph(ga.Graph.from_networkx(nx.path_graph(3)))


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("seed", range(20))
def test_inter_community_non_edges(seed, directed):
    G = random_graph(seed, directed=directed)
    H = (ga.DiGraph if directed else ga.Graph).from_networkx(G)
    label = np.random.default_rng(seed).integers(0, 4, len(G))
    # The nodes labeled 3 are in no block.
    partition = [set(np.flatnonzero(label == i).tolist()) for i in range(3)]
    count = nx.community.quality.inter_community_non_edges
    assert count(H, partition) == count(G, partition)
    assert count(H, dict(enumerate(partition))) == count(G, partition)
    with pytest.raises(nx.NetworkXException):
        count(H, [{0}, {0}])
