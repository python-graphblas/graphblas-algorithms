import networkx as nx
import pytest

GRAPHS = {
    "undirected": lambda: nx.gnp_random_graph(90, 0.03, seed=1),
    "directed": lambda: nx.gnp_random_graph(90, 0.02, seed=2, directed=True),
    "in pieces, with self-loops": lambda: nx.Graph([(0, 1), (1, 2), (2, 2), (3, 3), (4, 5)]),
    "one edge": lambda: nx.DiGraph([("a", "b")]),
}


@pytest.mark.parametrize("name", GRAPHS)
def test_matches_networkx(name):
    G = GRAPHS[name]()
    expected = nx.global_reaching_centrality(G)
    got = nx.global_reaching_centrality(G, backend="graphblas")
    assert got == pytest.approx(expected, rel=1e-12)
    for v in list(G)[:20]:
        got = nx.local_reaching_centrality(G, v, backend="graphblas")
        assert got == pytest.approx(nx.local_reaching_centrality(G, v), rel=1e-12)
        paths = nx.shortest_path(G, v)
        got = nx.local_reaching_centrality(G, v, paths=paths, backend="graphblas")
        assert got == pytest.approx(nx.local_reaching_centrality(G, v, paths=paths), rel=1e-12)


@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize("edges", [[], [(0, 0)], [(0, 1)]])
def test_errors_match_networkx(cls, edges):
    """No edges, one node with a self-loop, and nodes the graph does not have."""
    G = cls(edges)
    calls = [(nx.local_reaching_centrality, (5,)), (nx.local_reaching_centrality, ([0],))]
    if len(G) < 2:
        calls.append((nx.global_reaching_centrality, ()))
    for func, args in calls:
        with pytest.raises(nx.NetworkXException) as theirs:
            func(G, *args)
        with pytest.raises(type(theirs.value)) as ours:
            func(G, *args, backend="graphblas")
        assert str(ours.value) == str(theirs.value)
