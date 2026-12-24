import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, binary

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms import _chunks, exceptions, transitive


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


# The pairs of nodes in a block, and the time of the calls, which in a small graph is too much for
# a walk if it is not 0.
WAYS = {
    "bits": (2**27, 2**17),
    "walk": (2**27, 0),
    "bits in blocks": (60, 2**17),
    "walk in blocks": (60, 0),
    "bits in rows": (1, 2**17),
}


@pytest.fixture(params=WAYS, autouse=True)
def way(request, monkeypatch):
    """How to find the nodes that paths lead to."""
    pairs, calls = WAYS[request.param]
    monkeypatch.setattr(transitive, "_PAIRS", pairs)
    monkeypatch.setattr(transitive, "_CALLS", calls)
    return request.param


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
@pytest.mark.parametrize("seed", range(6))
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


@pytest.mark.parametrize("pieces", [1, 4, 40])
def test_long_paths(monkeypatch, way, pieces):
    """From each node to all those after it in its piece of a path."""
    taken = set()
    for name in ["_reached_by_component", "_walk_by_bits"]:
        func = getattr(transitive, name)
        monkeypatch.setattr(
            transitive, name, lambda *args, f=func: taken.add(f.__name__) or f(*args)
        )
    n = 200
    i = np.arange(n)
    ids = np.random.default_rng(0).permutation(n)
    after = np.triu(i[:, None] * pieces // n == i * pieces // n, 1)
    tails = np.flatnonzero(after.diagonal(1))
    G = ga.DiGraph(Matrix.from_coo(ids[tails], ids[tails + 1], True, nrows=n, ncols=n))
    closure = ga.transitive_closure(G)
    assert (closure.matrix.to_dense(fill_value=False)[np.ix_(ids, ids)] == after).all()
    assert ga.transitive_reduction(closure).matrix.isequal(G.matrix)
    # A walk gives up on a long path. Pieces go apart if they are small, and there are blocks.
    assert ("_walk_by_bits" in taken) == (pieces < 40 or "bits" in way)
    assert ("_reached_by_component" in taken) == (pieces == 40 and "in" in way)


def test_a_closure_that_cannot_fit(monkeypatch):
    n = 2000
    for module in [_chunks, transitive]:
        monkeypatch.setattr(module, "_memory", lambda: n * n // 2)
    i = np.arange(n)
    path = Matrix.from_coo(i[:-1], i[1:], True, nrows=n, ncols=n)
    cycle = Matrix.from_coo(i, np.roll(i, 1), True)
    for G in [ga.DiGraph(path), ga.DiGraph(cycle), ga.Graph(binary.any(path | path.T).new())]:
        with pytest.raises(MemoryError, match=f"transitive_closure would have {n} nodes"):
            ga.transitive_closure(G)


def test_an_edge_to_the_next_generation_stays(monkeypatch):
    """In a grid every edge is one, so no path is followed."""
    monkeypatch.setattr(transitive, "_walk", None)
    down, right = np.divmod(np.arange(90), 9)
    ids = down * 10 + right
    G = ga.DiGraph.from_coo(np.append(ids, ids), np.append(ids + 1, ids + 10))
    assert ga.transitive_reduction(G).matrix.isequal(G.matrix)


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
