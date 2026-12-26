import graphblas as gb
import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.interface import Dispatcher


def with_weights(G, draw):
    """`G` with self-loops, an isolated node, and a weight on every edge but one."""
    G.add_edges_from([(0, 0), (3, 3)])
    G.add_node("isolated")
    for u, v in list(G.edges)[1:]:
        G[u][v]["weight"] = draw()
    return G


rng = np.random.default_rng(1)
GRAPHS = {
    "unweighted": nx.gnp_random_graph(30, 0.15, seed=1),
    "integers": with_weights(
        nx.gnp_random_graph(30, 0.15, seed=2), lambda: int(rng.integers(1, 9))
    ),
    "floats": with_weights(nx.gnp_random_graph(30, 0.15, seed=3), rng.random),
    "one edge": nx.Graph([("a", "b")]),
}


@pytest.mark.parametrize("name", GRAPHS)
@pytest.mark.parametrize("normalized", [True, False])
@pytest.mark.parametrize("weight", ["weight", None])
def test_matches_networkx(name, normalized, weight):
    G = GRAPHS[name]
    kwargs = {"normalized": normalized, "weight": weight}
    expected = nx.laplacian_centrality(G, **kwargs)
    # NetworkX subtracts two energies, so it keeps the rounding of the whole.
    got = nx.laplacian_centrality(G, **kwargs, backend="graphblas")
    assert got == pytest.approx(expected, rel=1e-9, abs=1e-12)
    nodelist = list(G)[::-2]
    got = nx.laplacian_centrality(G, nodelist=nodelist, **kwargs, backend="graphblas")
    assert list(got) == nodelist
    assert got == pytest.approx({node: expected[node] for node in nodelist}, rel=1e-9, abs=1e-12)


def test_negative_weights():
    """NetworkX takes the size of a removed edge's weight from a degree, not the weight itself."""
    G = with_weights(nx.gnp_random_graph(30, 0.15, seed=4), lambda: rng.normal(1, 2))

    def energy(H):
        return (nx.laplacian_matrix(H).toarray() ** 2).sum()

    expected = {v: energy(G) - energy(G.subgraph(set(G) - {v})) for v in G}
    got = nx.laplacian_centrality(G, normalized=False, backend="graphblas")
    assert got == pytest.approx(expected, rel=1e-9, abs=1e-9)


@pytest.mark.filterwarnings("ignore:invalid value encountered")
@pytest.mark.parametrize("normalized", [True, False])
def test_only_self_loops(normalized):
    """The energy is 0, and the size of the graph is not."""
    G = nx.Graph([(0, 0), (1, 1)])
    expected = nx.laplacian_centrality(G, normalized=normalized)
    got = nx.laplacian_centrality(G, normalized=normalized, backend="graphblas")
    assert got == pytest.approx(expected, nan_ok=True)


@pytest.mark.parametrize(
    ("G", "nodelist"),
    [
        (nx.Graph(), None),
        (nx.empty_graph(3), None),
        (nx.Graph([(0, 1, {"weight": 2}), (1, 2, {"weight": -3}), (2, 2, {"weight": 1})]), None),
        (nx.path_graph(3), [0, 0]),
        (nx.path_graph(3), [0, 5]),
        (nx.path_graph(3), [0, [1]]),
    ],
    ids=["null", "no edges", "weights add to 0", "repeated", "absent", "unhashable"],
)
def test_errors_match_networkx(G, nodelist):
    with pytest.raises((nx.NetworkXException, ZeroDivisionError)) as theirs:
        nx.laplacian_centrality(G, nodelist=nodelist)
    with pytest.raises(type(theirs.value)) as ours:
        nx.laplacian_centrality(G, nodelist=nodelist, backend="graphblas")
    assert str(ours.value) == str(theirs.value)


def test_no_weight_and_not_normalized_is_zero():
    G = nx.empty_graph(3)
    assert nx.laplacian_centrality(G, normalized=False, backend="graphblas") == {0: 0, 1: 0, 2: 0}


def test_a_directed_graph_is_declined():
    G = nx.DiGraph([(0, 1)])
    assert Dispatcher.can_run("laplacian_centrality", (G,), {}) == (
        "directed graphs are not supported"
    )


def test_float_weights_take_no_slow_kernel(monkeypatch, capfd):
    """SuiteSparse:GraphBLAS logs "generic" for an operator it has no kernel for, such as a power.

    With the JIT on it would compile one. If that fails, SuiteSparse:GraphBLAS 10.5 can go on
    without the values, and gave the drop here as 1.5.
    """
    G = ga.Graph.from_coo([0], [19], [1.0], n=20)
    monkeypatch.setitem(gb.ss.config, "jit_c_control", "off")
    capfd.readouterr()
    monkeypatch.setitem(gb.ss.config, "burble", True)
    drop = ga.laplacian_centrality(G)
    monkeypatch.setitem(gb.ss.config, "burble", False)
    log = capfd.readouterr().out
    assert "mxv" in log
    assert "generic" not in log
    assert drop.to_coo()[1][[0, 19]].tolist() == [1.0, 1.0]
