import math

import networkx as nx
import numpy as np
import pytest
from networkx.algorithms import connectivity

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi
from graphblas_algorithms.algorithms import detours

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")


def random_graph(seed):
    """Sparse enough for bridges and several pieces, with self-loops and isolated nodes."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 30))
    G = nx.Graph()
    G.add_nodes_from(rng.permutation(n).tolist())
    edges = rng.integers(0, n, (int(rng.integers(0, 2 * n)), 2)).tolist()
    G.add_edges_from((u, v, {"weight": int(rng.integers(0, 6))}) for u, v in edges)
    if seed % 3 == 0:
        nx.add_cycle(G, range(n), weight=2.5)
    return G


def as_sets(edges):
    edges = [frozenset(edge) for edge in edges]
    assert len(edges) == len(set(edges))
    return set(edges)


@pytest.mark.parametrize("seed", range(60))
def test_random_graphs(seed):
    G = random_graph(seed)
    H = ga.Graph.from_networkx(G, weight="weight")
    assert as_sets(nx.bridges(H)) == as_sets(nx.bridges(G))
    for root in list(G)[:3]:
        assert as_sets(nx.bridges(H, root)) == as_sets(nx.bridges(G, root))
        assert nx.has_bridges(H, root) is nx.has_bridges(G, root)
    assert nx.has_bridges(H) is nx.has_bridges(G)
    assert sorted(nx.articulation_points(H)) == sorted(set(nx.articulation_points(G)))
    assert sorted(map(sorted, nx.biconnected_components(H))) == sorted(
        map(sorted, nx.biconnected_components(G))
    )
    blocks = list(map(as_sets, nx.biconnected_component_edges(H)))
    expected = list(map(as_sets, nx.biconnected_component_edges(G)))
    assert len(blocks) == len(expected)
    assert all(block in expected for block in blocks)
    assert nx.is_biconnected(H) is nx.is_biconnected(G)


@pytest.mark.parametrize("weight", [None, "weight"])
@pytest.mark.parametrize("seed", range(40))
def test_local_bridges(seed, weight):
    G = random_graph(seed)
    H = ga.Graph.from_networkx(G, weight="weight")
    spans = {frozenset(edge): span for *edge, span in nx.local_bridges(G, weight=weight)}
    ours = {frozenset(edge): span for *edge, span in nx.local_bridges(H, weight=weight)}
    assert ours == pytest.approx(spans)
    assert as_sets(nx.local_bridges(H, with_span=False)) == spans.keys()


@pytest.mark.parametrize("dtype", [bool, "int8", "int32", "uint64", "float32"])
def test_local_bridges_reads_weights_of_any_real_type(dtype):
    G = nx.cycle_graph(5)
    A = ga.Graph.from_networkx(G)._A.dup(dtype)
    spans = [span for *_, span in nx.local_bridges(ga.Graph(A, weight="weight"), weight="weight")]
    assert spans == [4] * 5


def test_local_bridges_with_a_negative_or_nan_weight():
    G = nx.cycle_graph(5)
    nx.set_edge_attributes(G, 1.0, "weight")
    G[0][1]["weight"] = -1.0
    with pytest.raises(ValueError, match="Contradictory paths found"):
        list(nx.local_bridges(ga.Graph.from_networkx(G, weight="weight"), weight="weight"))
    P = nx.Graph([(0, 1, {"weight": 1}), (1, 2, {"weight": -1})])
    # No path avoids a bridge, whatever the weights
    spans = list(nx.local_bridges(ga.Graph.from_networkx(P, weight="weight"), weight="weight"))
    assert spans == [(0, 1, math.inf), (1, 2, math.inf)]
    G[0][1]["weight"] = math.nan
    spans = list(nx.local_bridges(ga.Graph.from_networkx(G, weight="weight"), weight="weight"))
    assert len(spans) == 5


def test_local_bridges_searches_in_batches(monkeypatch):
    sizes = []
    search = detours._fewest_edges
    monkeypatch.setattr(
        detours, "_fewest_edges", lambda A, F, *args: sizes.append(F.nrows) or search(A, F, *args)
    )
    n = 2**12
    # A cycle for 5 edges to search, among enough other nodes that a batch holds 2**10 of them.
    G = nx.disjoint_union_all([nx.cycle_graph(5)] * 300)
    G.add_nodes_from(range(1500, n))
    spans = [span for *_, span in nx.local_bridges(ga.Graph.from_networkx(G))]
    assert spans == [4] * 1500
    assert sizes == [1024, 476]


def test_a_long_path():
    """Its depth is the number of nodes, which no step of the search may cost."""
    n = 100_000
    G = ga.Graph.from_networkx(nx.path_graph(n))
    assert ga.algorithms.bridges(G).nvals == 2 * (n - 1)
    assert ga.algorithms.articulation_points(G).nvals == n - 2
    assert ga.algorithms.biconnected_components(G).shape == (n - 1, n)
    assert all(math.isinf(span) for *_, span in nx.local_bridges(G))


@pytest.mark.parametrize("n", [0, 1, 2])
def test_no_edges(n):
    G = ga.Graph.from_networkx(nx.empty_graph(n))
    for func in (
        nx.bridges,
        nx.local_bridges,
        nx.articulation_points,
        nx.biconnected_components,
        nx.biconnected_component_edges,
    ):
        assert list(func(G)) == []
    assert nx.has_bridges(G) is False
    assert nx.is_biconnected(G) is False
    assert ga.algorithms.biconnected_components(G).shape == (0, n)


def test_errors():
    G = ga.Graph.from_networkx(nx.path_graph(3))
    for root in (7, [0]):
        with pytest.raises(nx.NodeNotFound):
            list(nx.bridges(G, root=root))
    D = ga.DiGraph.from_networkx(nx.path_graph(3, create_using=nx.DiGraph))
    for func in (nx.has_bridges, nx.is_biconnected):
        with pytest.raises(nx.NetworkXNotImplemented):
            func(D)


def test_component_edges_match_the_component_rows():
    G = ga.Graph.from_networkx(nx.barbell_graph(4, 2))
    B = ga.algorithms.biconnected_components(G)
    E = ga.algorithms.biconnected_component_edges(G)
    for u, v, number in zip(*(x.tolist() for x in E.to_coo()), strict=True):
        assert B.get(number, u)
        assert B.get(number, v)
    assert E.nvals == G._A.nvals


@pytest.mark.parametrize("seed", range(20))
def test_k_edge_components(seed):
    G = random_graph(seed)
    H = ga.Graph.from_networkx(G)
    D = nx.DiGraph(G.edges)
    pieces = as_sets(connectivity.bridge_components(G))
    assert as_sets(connectivity.bridge_components(H)) == pieces
    for func in [nx.k_edge_components, nx.k_edge_subgraphs]:
        assert as_sets(func(H, 2)) == pieces
        assert as_sets(func(H, 1)) == as_sets(nx.connected_components(G))
        E = ga.DiGraph.from_networkx(D)
        assert as_sets(func(E, 1)) == as_sets(nx.strongly_connected_components(D))
        for graph, k in [(H, 3), (E, 2)]:
            with pytest.raises(NotImplementedError):
                func(graph, k)
            with pytest.raises(NotImplementedError, match="at most 2, or 1 in a directed graph"):
                getattr(nxapi, func.__name__)(graph, k)
        with pytest.raises(ValueError, match="k cannot be less than 1"):
            func(H, 0)
