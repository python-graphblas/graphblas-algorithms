import numpy as np
import pytest
from graphblas import Matrix

from graphblas_algorithms import DiGraph, Graph, nxapi

nx = pytest.importorskip("networkx")


def graphs():
    """NetworkX graphs, each with the same graph of ours, whose ids are not in node order."""
    rng = np.random.default_rng(0)
    for trial in range(60):
        directed = trial % 2 == 1
        n = int(rng.integers(1, 7))
        low = -3 if trial % 4 > 1 else 1
        G = nx.DiGraph() if directed else nx.Graph()
        G.add_nodes_from(range(n))
        for u in range(n):
            for v in range(0 if directed else u, n):
                if rng.random() < 0.3:
                    G.add_edge(
                        u, v, **({} if trial % 3 == 0 else {"weight": int(rng.integers(low, 4))})
                    )
        ids = rng.permutation(n)  # node u has id ids[u]
        rows = [ids[u] for u, v in G.edges]
        cols = [ids[v] for u, v in G.edges]
        values = [d.get("weight", True) for *_, d in G.edges(data=True)]
        dtype = bool if trial % 3 == 0 else int
        A = Matrix.from_coo(rows, cols, values, nrows=n, ncols=n, dtype=dtype)
        if not directed:
            A = A.ewise_add(A.T, "first").new()
        cls = DiGraph if directed else Graph
        yield G, cls(A, key_to_id={u: int(ids[u]) for u in range(n)})


def test_is_empty_and_is_weighted_match_networkx():
    for G, H in graphs():
        assert nxapi.is_empty(H) == nx.is_empty(G)
        for weight in ["weight", "other", None]:
            assert nxapi.is_weighted(H, weight=weight) == nx.is_weighted(G, weight=weight)
            expected = nx.is_negatively_weighted(G, weight=weight)
            assert nxapi.is_negatively_weighted(H, weight=weight) == expected
            for edge in G.edges:
                for name in ["is_weighted", "is_negatively_weighted"]:
                    expected = getattr(nx, name)(G, edge, weight=weight)
                    assert getattr(nxapi, name)(H, edge, weight=weight) == expected


def test_an_edge_that_is_not_there():
    for G, H in graphs():
        for edge in [(0, 99), (99, 0), *list(nx.non_edges(G))[:2]]:
            for func in [nxapi.is_weighted, nxapi.is_negatively_weighted]:
                with pytest.raises(nx.NetworkXError, match="does not exist"):
                    func(H, edge)
    for func in [nxapi.is_weighted, nxapi.is_negatively_weighted]:
        with pytest.raises(TypeError):
            func(H, (0,))


def test_complex_weights_are_neither_negative_nor_positive():
    with pytest.raises(TypeError, match="must be real numbers"):
        nx.is_negatively_weighted(Graph.from_coo([0], [1], [1j]))


@pytest.mark.parametrize("default", [None, 7])
def test_get_edge_attributes_matches_networkx(default):
    for G, H in graphs():
        for name in ["weight", "other"]:
            expected = nx.get_edge_attributes(G, name, default=default)
            got = nx.get_edge_attributes(H, name, default=default)
            if not G.is_directed():  # either way around names an undirected edge
                expected = {frozenset(edge): value for edge, value in expected.items()}
                got = {frozenset(edge): value for edge, value in got.items()}
            assert got == expected


def test_get_edge_attributes_of_a_converted_graph():
    """A conversion with a 1 filled in for a missing attribute is never read as the attribute."""
    G = nx.Graph([(0, 1, {"weight": 2}), (1, 2, {})])
    nx.pagerank(G, backend="graphblas")  # caches such a conversion
    with pytest.raises(NotImplementedError):
        nx.get_edge_attributes(G, "weight", backend="graphblas")
    G = nx.Graph([(0, 1, {"colour": 2}), (1, 2, {"colour": 5})])
    for name in ["colour", "weight"]:
        for default in [None, 7]:
            got = nx.get_edge_attributes(G, name, default, backend="graphblas")
            assert got == nx.get_edge_attributes(G, name, default, backend="networkx")


@pytest.mark.parametrize(
    "name", ["get_edge_attributes", "is_empty", "is_weighted", "is_negatively_weighted"]
)
def test_a_networkx_graph_is_not_converted(name, backend_priority):
    G = nx.Graph([(0, 1, {"weight": -2})])
    args = ("weight",) if name == "get_edge_attributes" else ()
    expected = getattr(nx, name)(G, *args, backend="networkx")
    with backend_priority("algos"):
        assert getattr(nx, name)(G, *args) == expected
    assert not G.__networkx_cache__.get("backends")
    assert getattr(nx, name)(G, *args, backend="graphblas") == expected


def test_no_attribute_name_on_an_unweighted_graph():
    G = Graph.from_networkx(nx.path_graph(3))
    assert nx.get_edge_attributes(G, None) == {}
