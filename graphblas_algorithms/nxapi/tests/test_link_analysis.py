"""hits and pagerank against NetworkX, and where hits answers on purpose when NetworkX does not."""

import inspect

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms import DiGraph

NX_HITS_TAKES_METHOD = "method" in inspect.signature(nx.hits).parameters


def hits_graph():
    """The graph NetworkX's own hits tests use."""
    return nx.DiGraph([(1, 3), (1, 5), (2, 1), (3, 5), (5, 4), (5, 3), (6, 5)])


def test_hits_answers_a_dispatched_call():
    """NetworkX passes its `method` keyword on every call, where it has one."""
    G = hits_graph()
    got_h, got_a = nx.hits(G, backend="graphblas")
    want_h, want_a = nx.hits(G)
    assert got_h == pytest.approx(want_h, abs=1e-7)
    assert got_a == pytest.approx(want_a, abs=1e-7)


def test_hits_stops_at_networkx_s_tolerance():
    """The change summed over the nodes must be below `tol`, however many nodes there are."""
    G = nx.gnp_random_graph(300, 0.02, seed=3, directed=True)
    tol = 1e-4
    h, a = nx.hits(G, tol=tol, normalized=False, backend="graphblas")
    A = nx.adjacency_matrix(G, dtype=float)
    h = np.array(list(h.values()))
    after = A @ (h @ A)
    assert np.abs(after / after.max() - h / h.max()).sum() < tol


@pytest.mark.parametrize("max_iter", [0, 1])
def test_hits_raises_power_iteration_failed_convergence(max_iter):
    with pytest.raises(nx.PowerIterationFailedConvergence):
        nx.hits(nx.path_graph(50), max_iter=max_iter, backend="graphblas")


@pytest.mark.skipif(NX_HITS_TAKES_METHOD, reason="NetworkX from 3.7 on does as we do")
@pytest.mark.parametrize("normalized", [True, False])
@pytest.mark.parametrize("n", [5, 50], ids=["enough steps", "too few steps"])
def test_hits_as_networkx_3_6(n, normalized):
    """That computes singular vectors, and `max_iter=100` is enough for it."""
    G = nx.path_graph(n)
    G.add_edge(0, 2, weight=0.5)  # with only even cycles, there would be many answers
    options = {"normalized": normalized}
    ours = nx.hits(G, **options, backend="graphblas")
    for got, want in zip(ours, nx.hits(G, **options), strict=True):
        # Without `normalized`, NetworkX's sign is random
        sign = 1 if normalized else np.sign(sum(got.values()) * sum(want.values()))
        assert got == pytest.approx({node: sign * x for node, x in want.items()}, abs=1e-6)


@pytest.mark.parametrize(
    ("nstart", "message"),
    [({1: 1.0}, "must have a value for every node"), (dict.fromkeys(range(1, 7), 0.0), "zero")],
    ids=["a node left out", "zero sum"],
)
def test_hits_refuses_the_nstart_networkx_refuses(nstart, message):
    with pytest.raises(nx.NetworkXError, match=message):
        nx.hits(hits_graph(), nstart=nstart, backend="graphblas")


@pytest.mark.skipif(not NX_HITS_TAKES_METHOD, reason="NetworkX has no `method` before 3.7")
def test_hits_svd():
    G = hits_graph()
    nstart = {node: node + 1.0 for node in G}
    # ARPACK picks the sign, which `normalized` divides out
    for got, want in zip(
        nx.hits(DiGraph.from_networkx(G, weight="weight"), method="svd", nstart=nstart),
        nx.hits(G, method="svd", nstart=nstart),
        strict=True,
    ):
        assert got == pytest.approx(want)
    for got, want in zip(
        nx.hits(G, method="svd", normalized=False, backend="graphblas"),
        nx.hits(G, method="svd", normalized=False),
        strict=True,
    ):
        assert {node: abs(value) for node, value in got.items()} == pytest.approx(
            {node: abs(value) for node, value in want.items()}
        )
    with pytest.raises(nx.PowerIterationFailedConvergence):
        nx.hits(G, method="svd", max_iter=0, backend="graphblas")
    with pytest.raises(ValueError, match="spam"):
        nx.hits(G, method="spam", backend="graphblas")


@pytest.mark.skipif(not NX_HITS_TAKES_METHOD, reason="NetworkX has no `method` before 3.7")
def test_hits_svd_with_bool_weights():
    G = hits_graph()
    nx.set_edge_attributes(G, True, "weight")
    G[2][1]["weight"] = False
    for got, want in zip(
        nx.hits(G, method="svd", backend="graphblas"), nx.hits(G, method="svd"), strict=True
    ):
        assert got == pytest.approx(want, abs=1e-9)


@pytest.mark.parametrize(
    ("n", "cls"),
    [(1, nx.Graph), (2, nx.Graph), (1, nx.DiGraph)],
    ids=["one node", "two nodes", "one node, directed"],
)
def test_hits_answers_a_graph_without_edges(n, cls):
    """NetworkX's power iteration does not converge here."""
    G = nx.empty_graph(n, create_using=cls)
    if NX_HITS_TAKES_METHOD:  # before, NetworkX's hits computes singular vectors
        with pytest.raises(nx.PowerIterationFailedConvergence), np.errstate(invalid="ignore"):
            nx.hits(G)
    h, a = nx.hits(G, backend="graphblas")
    assert h == dict.fromkeys(G, 0.0)
    assert a == dict.fromkeys(G, 0.0)
    assert all(type(v) is float for v in [*h.values(), *a.values()])


@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, [1 / 3, 1 / 3, 1 / 3]),
        ({"personalization": {0: 1, 1: 3}}, [0.25, 0.75, 0.0]),
        ({"dangling": {0: 1}}, [0.9, 0.05, 0.05]),
        ({"personalization": {0: 1}, "dangling": {1: 1}}, [0.15, 0.85, 0.0]),
        ({"nstart": {0: 1, 1: 2, 2: 3}}, [1 / 3, 1 / 3, 1 / 3]),
    ],
    ids=["default", "personalization", "dangling", "both", "nstart"],
)
def test_pagerank_without_edges_is_the_restart_distribution(cls, kwargs, expected):
    """Every node is dangling, so the answer is `alpha * d + (1 - alpha) * p`.

    `p` is the normalized personalization (uniform by default) and `d` the normalized dangling
    weights (`p` by default); `alpha` is 0.85.
    """
    G = nx.empty_graph(3, create_using=cls)
    got = nx.pagerank(G, backend="graphblas", **kwargs)
    assert got == pytest.approx(dict(enumerate(expected)))


def test_pagerank_of_one_node_or_none():
    assert nx.pagerank(nx.empty_graph(1), backend="graphblas") == {0: 1.0}
    assert nx.pagerank(nx.Graph(), backend="graphblas") == {}


@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
def test_pagerank_without_edges_can_fail_to_converge(cls):
    """The first round moves a uniform start to the personalization, so one round is too few."""
    G = nx.empty_graph(3, create_using=cls)
    with pytest.raises(nx.PowerIterationFailedConvergence):
        nx.pagerank(G, max_iter=1, personalization={0: 1}, backend="graphblas")


def _dangling_directed():
    G = nx.DiGraph([(1, 2), (1, 3), (2, 3), (3, 1)])
    G.add_node(4)  # no out-edges
    return G


def _isolated_undirected():
    G = nx.Graph([(1, 2), (2, 3)])
    G.add_node(4)
    return G


def _chain_directed():
    return nx.DiGraph([(1, 2), (2, 3), (3, 4)])  # 4 is the dangling end


def _weighted_dangling():
    G = nx.DiGraph()
    G.add_weighted_edges_from([(1, 2, 2.0), (1, 3, 0.5), (2, 3, 1.0), (3, 1, 3.0)])
    G.add_node(4)
    return G


@pytest.mark.parametrize(
    "make",
    [_dangling_directed, _isolated_undirected, _chain_directed, _weighted_dangling],
    ids=["dangling", "isolated", "chain", "weighted"],
)
@pytest.mark.parametrize(
    ("kwarg", "value"),
    [
        ("personalization", {1: 1.0, 2: 3.0}),
        ("personalization", {1: 1.0, 2: 3.0, 3: 1.0}),
        ("nstart", {1: 0.9, 2: 0.05, 3: 0.05}),
    ],
    ids=["personalization-omits-two", "personalization-omits-one", "nstart-omits-one"],
)
def test_pagerank_reads_a_node_left_out_of_a_dict_as_zero(make, kwarg, value):
    """A dict that leaves nodes out, on a graph with a dangling node."""
    got = nx.pagerank(make(), backend="graphblas", **{kwarg: value})
    assert got == pytest.approx(nx.pagerank(make(), **{kwarg: value}))


@pytest.mark.parametrize("kwarg", ["personalization", "nstart", "dangling"])
def test_pagerank_ignores_keys_that_are_not_nodes(kwarg):
    value = {kwarg: {1: 1.0, 2: 3.0, "not a node": 5.0}}
    got = nx.pagerank(_dangling_directed(), backend="graphblas", **value)
    assert got == pytest.approx(nx.pagerank(_dangling_directed(), **value))


def test_google_matrix_reads_dangling_for_the_nodes_of_nodelist():
    """Every node has an out-edge in the graph, but node 2 has none among the nodes selected."""
    G = nx.DiGraph([(0, 1), (0, 2), (1, 2), (2, 0)])
    kwargs = {
        "nodelist": [1, 2],
        "personalization": {1: 1.0, 2: 1.0},
        "dangling": {1: 1.0, 2: 3.0},
    }
    got = nx.google_matrix(G, backend="graphblas", **kwargs)
    np.testing.assert_allclose(got, nx.google_matrix(G, **kwargs))


def _zero_weight_edge(dtype=float):
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, dtype(1)), (1, 2, dtype(0)), (2, 0, dtype(1))])
    return G


def _zero_weight_leaf():
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 0.0), (1, 2, 1.0), (2, 3, 2.0), (3, 1, 1.0)])
    return G


def _out_weights_sum_to_zero():
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 1.0), (0, 2, -1.0), (1, 2, 1.0), (2, 0, 1.0)])
    return G


ZERO_OUT_WEIGHT_GRAPHS = pytest.mark.parametrize(
    "make",
    [
        _zero_weight_edge,
        lambda: _zero_weight_edge(int),
        _zero_weight_leaf,
        _out_weights_sum_to_zero,
    ],
    ids=["zero-edge", "zero-edge-int", "zero-leaf", "sum-to-zero"],
)
PERSONALIZATION = {0: 1.0, 1: 2.0, 2: 3.0}
DANGLING = {0: 1.0, 1: 1.0, 2: 2.0}


@ZERO_OUT_WEIGHT_GRAPHS
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"personalization": PERSONALIZATION},
        {"dangling": DANGLING},
        {"personalization": PERSONALIZATION, "dangling": DANGLING},
    ],
    ids=["plain", "personalization", "dangling", "both"],
)
def test_pagerank_treats_zero_out_weights_as_dangling(make, kwargs):
    """A node whose out-weights sum to zero is dangling, as if it had no out-edges."""
    got = nx.pagerank(make(), backend="graphblas", **kwargs)
    assert got == pytest.approx(nx.pagerank(make(), **kwargs))


@ZERO_OUT_WEIGHT_GRAPHS
@pytest.mark.parametrize(
    "kwargs",
    [{}, {"personalization": PERSONALIZATION}, {"dangling": DANGLING}],
    ids=["plain", "personalization", "dangling"],
)
def test_google_matrix_treats_zero_out_weights_as_dangling(make, kwargs):
    """The dangling row replaces the whole row, entries summing to zero included."""
    got = nx.google_matrix(make(), backend="graphblas", **kwargs)
    np.testing.assert_allclose(got, nx.google_matrix(make(), **kwargs))


@pytest.mark.parametrize("value", [2**62, 2**40], ids=["2**62", "2**40"])
def test_pagerank_adds_integer_out_weights_in_floats(value):
    """Two out-edges of 2**62 sum past 2**63; an int64 sum wraps where NetworkX's does not."""
    G = nx.DiGraph([(0, 1, {"weight": value}), (0, 2, {"weight": value}), (1, 0, {"weight": 1})])
    G.add_edge(2, 0, weight=1)
    got = nx.pagerank(G, backend="graphblas")
    assert got == pytest.approx(nx.pagerank(G), rel=1e-6)


def _weighted_directed():
    return nx.DiGraph(
        [
            (1, 2, {"weight": 1.0}),
            (1, 3, {"weight": 9.0}),
            (2, 3, {"weight": 1.0}),
            (3, 1, {"weight": 1.0}),
        ]
    )


def _weighted_undirected():
    return nx.Graph([(1, 2, {"weight": 1.0}), (2, 3, {"weight": 9.0}), (3, 1, {"weight": 1.0})])


def _weighted_with_a_dangling_node():
    G = _weighted_directed()
    G.add_node(4)  # no out-edges, so it takes the restart branch
    return G


@pytest.mark.parametrize(
    "make",
    [_weighted_directed, _weighted_undirected, _weighted_with_a_dangling_node],
    ids=["directed", "undirected", "dangling"],
)
@pytest.mark.parametrize("weight", ["weight", None], ids=["weighted", "unweighted"])
@pytest.mark.parametrize("warm", [False, True], ids=["cold", "warm"])
def test_pagerank_reads_the_weights_this_call_asked_for(make, weight, warm):
    """`weight=None` is unweighted even after a weighted call left its conversion on the graph."""
    G = make()
    if warm:
        nx.pagerank(G, weight="weight", backend="graphblas")
    got = nx.pagerank(G, weight=weight, backend="graphblas")
    assert got == pytest.approx(nx.pagerank(make(), weight=weight))


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("pagerank", {}),
        ("google_matrix", {}),
        ("hits", {}),
        ("eigenvector_centrality", {"weight": "weight"}),
        ("katz_centrality", {"weight": "weight"}),
        ("constraint", {"weight": "weight"}),
        ("effective_size", {"weight": "weight"}),
        ("adjacency_matrix", {"dtype": np.float64}),
    ],
)
def test_complex_weights_are_refused(name, kwargs, native):
    """Not read as their real parts."""
    G = nx.DiGraph([(0, 1, {"weight": 1 + 2j}), (1, 2, {"weight": 2}), (2, 0, {"weight": 1j})])
    if native:
        G = DiGraph.from_networkx(G, weight="weight")
    with pytest.raises(TypeError, match="must be real numbers"):
        getattr(nx, name)(G, backend="graphblas", **kwargs)


def test_eigenvector_centrality_in_as_many_steps_as_networkx():
    """The default is 100 steps at most, and nodes without edges must not make them small."""
    star = nx.star_graph(100)
    star.add_nodes_from(range(101, 20_000))
    cycle = nx.cycle_graph(7)
    nx.set_edge_attributes(cycle, -0.3, "weight")
    for G in [star, cycle]:
        got = nx.eigenvector_centrality(ga.Graph.from_networkx(G, weight="weight"), weight="weight")
        want = nx.eigenvector_centrality(G, weight="weight", backend="networkx")
        assert got == pytest.approx(want, abs=1e-4)
