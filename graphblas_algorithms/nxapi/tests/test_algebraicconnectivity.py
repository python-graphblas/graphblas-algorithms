import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga

FUNCTIONS = [
    nx.algebraic_connectivity,
    nx.fiedler_vector,
    nx.spectral_bisection,
    nx.spectral_ordering,
]


def _weighted(seed, n=40):
    """A connected graph with names, signs, self-loops, and an edge that weighs nothing."""
    rng = np.random.default_rng(seed)
    G = nx.Graph()
    G.add_nodes_from((0, i) for i in rng.permutation(n).tolist())  # names as those of a grid
    nodes = list(G)
    for i in range(1, n):
        G.add_edge(nodes[i], nodes[rng.integers(i)], w=rng.random() + 0.1)
    for u, v in rng.integers(0, n, (n, 2)).tolist():
        G.add_edge(nodes[u], nodes[v], w=float(rng.normal()))
    G.add_edge(nodes[0], nodes[0], w=5.0)
    G.add_edge(nodes[1], nodes[-1], w=0.0)
    return G


@pytest.mark.parametrize("ours", [False, True])
@pytest.mark.parametrize("weight", [None, "w", "missing"])
@pytest.mark.parametrize("normalized", [False, True])
def test_against_networkx(normalized, weight, ours):
    kwargs = {"weight": weight, "normalized": normalized}
    lu = {"method": "tracemin_lu", "backend": "networkx"}
    for seed in range(3):
        G = _weighted(seed)
        H = ga.Graph.from_networkx(G, weight=weight if weight == "w" else None) if ours else G
        value = nx.algebraic_connectivity(H, **kwargs, backend="graphblas")
        assert type(value) is float
        assert value == pytest.approx(nx.algebraic_connectivity(G, **kwargs, **lu))
        x = nx.fiedler_vector(H, **kwargs, backend="graphblas")
        expected = nx.fiedler_vector(G, **kwargs, **lu)
        assert x == pytest.approx(expected * np.sign(expected @ x), abs=1e-6)
        order = nx.spectral_ordering(H, **kwargs, backend="graphblas")
        assert order == [list(G)[i] for i in np.argsort(x)]
        below, above = nx.spectral_bisection(H, **kwargs, backend="graphblas")
        assert below == {node for node, value in zip(G, x, strict=True) if value < 0}
        assert above == set(G) - below


def test_ordering_of_a_directed_graph():
    G = nx.DiGraph()
    nx.add_path(G, "abcdef", weight=1)
    nx.add_path(G, "fedcba", weight=-1)
    G.add_edge("a", "f", weight=0.1)
    G.add_edges_from([("x", "z"), ("z", "y")])
    order = nx.spectral_ordering(G, backend="graphblas")
    parts = {"".join(order[:6]), "".join(order[6:])}
    assert parts <= {"abcdef", "fedcba", "xzy", "yzx"}
    for func in FUNCTIONS[:3]:
        with pytest.raises(nx.NetworkXNotImplemented):
            func(G, backend="graphblas")
        with pytest.raises(nx.NetworkXNotImplemented):
            func(ga.DiGraph.from_networkx(G), backend="graphblas")


def test_small_graphs():
    G = nx.Graph()
    for func in FUNCTIONS:
        with pytest.raises(nx.NetworkXError):
            func(G, backend="graphblas")
    G.add_node(0)
    for func in FUNCTIONS[:3]:
        with pytest.raises(nx.NetworkXError, match="less than two nodes"):
            func(G, backend="graphblas")
    assert nx.spectral_ordering(G, backend="graphblas") == [0]
    G.add_node(1)
    assert nx.algebraic_connectivity(G, backend="graphblas") == 0
    for func in FUNCTIONS[1:3]:
        with pytest.raises(nx.NetworkXError, match="not connected"):
            func(G, backend="graphblas")
    G.add_edge(0, 1, weight=-3)
    for normalized in (False, True):
        kwargs = {"normalized": normalized}
        value = nx.algebraic_connectivity(G, **kwargs, backend="graphblas")
        assert value == pytest.approx(nx.algebraic_connectivity(G, **kwargs, backend="networkx"))
        assert nx.fiedler_vector(G, **kwargs, backend="graphblas").tolist() == [1, -1]


def test_method_and_seed():
    G = nx.random_regular_graph(3, 400, seed=1)
    values = [
        nx.algebraic_connectivity(G, method=method, seed=5, backend="graphblas")
        for method in ("tracemin", "tracemin_pcg", "tracemin_lu", "lanczos", "lobpcg")
    ]
    assert values == [values[0]] * 5
    for func in FUNCTIONS:
        with pytest.raises(nx.NetworkXError, match="unknown method 'cholesky'"):
            func(G, method="cholesky", backend="graphblas")
        # A seed as NetworkX takes it: a number, or a generator of either kind
        for seed in (3, np.random.RandomState(3), np.random.default_rng(3)):
            func(G, seed=seed, backend="graphblas")


def test_gives_up(monkeypatch):
    from graphblas_algorithms.nxapi.linalg import algebraicconnectivity

    monkeypatch.setattr(algebraicconnectivity, "_MAX_ITER", 100)
    with pytest.raises(nx.ExceededMaxIterations, match="did not converge in 100 iterations"):
        nx.algebraic_connectivity(nx.path_graph(2000), backend="graphblas")
