import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms import exceptions, transitive

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")


def random_graph(seed, *, kind):
    """Self-loops and isolated nodes, with ids that do not follow the order of the edges."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 25))
    G = nx.Graph() if kind == "undirected" else nx.DiGraph()
    G.add_nodes_from(rng.permutation(n).tolist())
    order = rng.permutation(n)
    for u, v in rng.integers(0, n, (int(rng.integers(0, 2 * n)), 2)).tolist():
        if kind == "dag" and order[u] >= order[v]:
            continue
        G.add_edge(u, v, weight=int(rng.integers(2, 9)))
    return G


@pytest.fixture(params=[2**27, 60, 1], ids=["bits", "blocks", "rows"], autouse=True)
def pairs(request, monkeypatch):
    """Close the graph with bits, or with walks from blocks of nodes or from single nodes."""
    monkeypatch.setattr(transitive, "_PAIRS", request.param)


def check(ours, expected, G):
    ours = ours.to_networkx()
    edges = {(u, v): data["weight"] for u, v, data in ours.edges(data=True)}
    assert set(ours) == set(G)
    assert ours.size() == expected.size()
    for (u, v), weight in edges.items():
        assert expected.has_edge(u, v)
        assert weight == (G.edges[u, v]["weight"] if G.has_edge(u, v) else 1)


@pytest.mark.parametrize("reflexive", [False, True, None])
@pytest.mark.parametrize("kind", ["directed", "undirected", "dag"])
@pytest.mark.parametrize("seed", range(12))
def test_closure(seed, kind, reflexive):
    G = random_graph(seed, kind=kind)
    cls = ga.Graph if kind == "undirected" else ga.DiGraph
    H = cls.from_networkx(G, weight="weight")
    expected = nx.transitive_closure(G, reflexive=reflexive)
    check(nx.transitive_closure(H, reflexive=reflexive), expected, G)


@pytest.mark.parametrize("seed", range(25))
def test_dag(seed):
    G = random_graph(seed, kind="dag")
    H = ga.DiGraph.from_networkx(G, weight="weight")
    check(nx.transitive_closure_dag(H), nx.transitive_closure_dag(G), G)
    reduction = nx.transitive_reduction(H).to_networkx()
    expected = nx.transitive_reduction(G)
    assert set(reduction) == set(G)
    assert set(reduction.edges) == set(expected.edges)
    assert not any(data for *_, data in reduction.edges(data=True))


def test_an_edge_to_the_next_generation_stays(monkeypatch):
    """In a grid every edge is one, so no path is followed."""
    monkeypatch.setattr(transitive, "_PAIRS", 1)
    monkeypatch.setattr(transitive, "_walk", None)
    down, right = np.divmod(np.arange(90), 9)
    ids = down * 10 + right
    G = ga.DiGraph.from_coo(np.append(ids, ids), np.append(ids + 1, ids + 10))
    assert ga.transitive_reduction(G).isequal(G.matrix.dup(bool), check_dtype=True)


def test_errors():
    G = ga.DiGraph.from_networkx(nx.DiGraph([(0, 1), (1, 2), (2, 1)]))
    with pytest.raises(nx.NetworkXUnfeasible):
        nx.transitive_closure_dag(G)
    with pytest.raises(nx.NetworkXError, match="Acyclic"):
        nx.transitive_reduction(G)
    with pytest.raises(exceptions.Unbounded):
        ga.algorithms.transitive_reduction(G)
    with pytest.raises(nx.NetworkXError, match="reflexive"):
        nx.transitive_closure(G, reflexive="yes")
    U = ga.Graph.from_networkx(nx.path_graph(3))
    for func in (nx.transitive_closure_dag, nx.transitive_reduction):
        with pytest.raises(nx.NetworkXNotImplemented):
            func(U)


@pytest.mark.parametrize("n", [0, 1, 3])
def test_no_edges(n):
    G = ga.DiGraph.from_networkx(nx.empty_graph(n, create_using=nx.DiGraph))
    assert ga.algorithms.transitive_closure(G).matrix.nvals == 0
    assert ga.algorithms.transitive_closure(G, reflexive=True).matrix.nvals == n
    assert ga.algorithms.transitive_reduction(G).matrix.shape == (n, n)
    assert len(nx.transitive_closure(G)) == n


def test_networkx_answers_for_a_weighted_graph_on_its_own_accord():
    """It would leave the added edges bare, which one matrix cannot."""
    from graphblas_algorithms.interface import Dispatcher

    G = nx.path_graph(3, create_using=nx.DiGraph)
    assert Dispatcher.should_run("transitive_closure", (G,), {}) is True
    G[0][1]["weight"] = 2
    assert "weight" in Dispatcher.should_run("transitive_closure", (G,), {})
