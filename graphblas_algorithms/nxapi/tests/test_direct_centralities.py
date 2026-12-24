"""`katz_centrality_numpy` and `eigenvector_centrality_numpy`."""

import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms import DiGraph, Graph
from graphblas_algorithms.algorithms import _linear
from graphblas_algorithms.nxapi.centrality import katz

KATZ = nx.katz_centrality_numpy
EIGENVECTOR = nx.eigenvector_centrality_numpy
KIND = {False: Graph, True: DiGraph}


def _graph(directed, seed=0):
    """Connected, with self-loops, weights and names that are not in order."""
    n = 30
    rng = np.random.default_rng(seed)
    G = nx.gnp_random_graph(n, 0.1, seed=seed, directed=directed)
    nx.add_cycle(G, rng.permutation(n).tolist())
    G.add_edges_from([(3, 3), (7, 7)])
    for *_, data in G.edges(data=True):
        data["w"] = float(rng.uniform(0.1, 3))
    return nx.relabel_nodes(G, {node: f"n{node * 7 % 31}" for node in G})


@pytest.mark.parametrize("small", [0, 500])
@pytest.mark.parametrize("weight", [None, "w"])
@pytest.mark.parametrize("directed", [False, True])
def test_katz(directed, weight, small, monkeypatch):
    monkeypatch.setattr(_linear, "_SMALL", small)
    G = _graph(directed)
    greatest = max(abs(np.linalg.eigvals(nx.to_numpy_array(G, weight=weight))))
    beta = {node: i - 5 for i, node in enumerate(sorted(G))}
    for alpha in [0, 0.5 / greatest, 0.99 / greatest, 1.7 / greatest, -5.3 / greatest]:
        for kwargs in [{}, {"beta": beta}, {"beta": -2, "normalized": False}]:
            kwargs |= {"alpha": alpha, "weight": weight}
            expected = KATZ(G, **kwargs, backend="networkx")
            for H in [G, KIND[directed].from_networkx(G, weight=weight)]:
                got = KATZ(H, **kwargs, backend="graphblas")
                assert got == pytest.approx(expected, rel=1e-8, abs=1e-10)
                assert list(got) == list(G)


def test_katz_of_little():
    assert KATZ(nx.Graph(), backend="graphblas") == {}
    assert KATZ(nx.empty_graph(1), backend="graphblas") == {0: 1}  # an error in NetworkX
    G = nx.path_graph(3)
    assert KATZ(G, beta=0, backend="graphblas") == {0: 0, 1: 0, 2: 0}


def test_katz_errors(monkeypatch):
    G = nx.cycle_graph(4)
    for beta, message in [({0: 1}, "a value for every node"), ("no", "a number"), (1j, "a number")]:
        with pytest.raises(nx.NetworkXError, match=f"beta .*must .*{message}"):
            KATZ(G, beta=beta, backend="graphblas")
    with pytest.raises(TypeError, match="complex"):
        KATZ(G, alpha=0.1j, backend="graphblas")
    with pytest.raises(TypeError, match="must be real numbers"):
        KATZ(Graph.from_coo([0], [1], 1j), weight="weight", backend="graphblas")
    monkeypatch.setattr(katz, "solve", lambda A, b: None)
    with pytest.raises(nx.NetworkXError, match="alpha may be too close to 1 over an eigenvalue"):
        KATZ(G, backend="graphblas")


@pytest.mark.parametrize("small", [0, 500])
def test_katz_at_the_limit(small, monkeypatch):
    """The nearer `alpha` is to 1 over the greatest eigenvalue, the nearer it is to that vector."""
    monkeypatch.setattr(_linear, "_SMALL", small)
    G = _graph(False)
    greatest = max(np.linalg.eigvalsh(nx.to_numpy_array(G)))
    expected = EIGENVECTOR(G, backend="graphblas")
    assert KATZ(G, 1 / greatest, backend="graphblas") == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("weight", [None, "w"])
@pytest.mark.parametrize("directed", [False, True])
def test_eigenvector(directed, weight):
    for seed in range(5):
        G = _graph(directed, seed)
        expected = EIGENVECTOR(G, weight=weight, backend="networkx")
        for H in [G, KIND[directed].from_networkx(G, weight=weight)]:
            got = EIGENVECTOR(H, weight=weight, backend="graphblas")
            assert got == pytest.approx(expected, abs=1e-9)
            assert list(got) == list(G)


def test_eigenvector_of_negative_weights():
    """Its values add up to 0, so to start from the same number for each node misses it."""
    G = nx.path_graph(30)
    nx.set_edge_attributes(G, -1, "weight")
    got = np.array(list(EIGENVECTOR(G, weight="weight", backend="graphblas").values()))
    expected = np.sin(np.arange(1, 31) * np.pi / 31) * (-1.0) ** np.arange(30)
    expected /= np.linalg.norm(expected)
    assert got * np.sign(got[0]) == pytest.approx(expected)


def test_eigenvector_of_little():
    with pytest.raises(nx.NetworkXPointlessConcept, match="null graph"):
        EIGENVECTOR(nx.Graph(), backend="graphblas")
    # Errors in NetworkX, since ARPACK needs three nodes
    assert EIGENVECTOR(nx.empty_graph(1), backend="graphblas") == {0: 1}
    assert EIGENVECTOR(nx.path_graph(2), backend="graphblas") == pytest.approx(
        {0: 0.5**0.5, 1: 0.5**0.5}
    )


@pytest.mark.parametrize("G", [nx.Graph([(0, 1), (2, 3)]), nx.DiGraph([(0, 1), (1, 2)])])
def test_eigenvector_needs_a_connected_graph(G):
    with pytest.raises(nx.AmbiguousSolution, match="disconnected graphs"):
        EIGENVECTOR(G, backend="graphblas")


def test_eigenvector_with_a_tol_that_is_no_number():
    with pytest.raises(TypeError, match="float"):
        EIGENVECTOR(nx.path_graph(30), tol=[0, 1], backend="graphblas")


def test_eigenvector_can_give_up():
    G = nx.path_graph(300)
    for backend in ["networkx", "graphblas"]:
        with pytest.raises(RuntimeError, match="No convergence"):
            EIGENVECTOR(G, max_iter=1, backend=backend)
