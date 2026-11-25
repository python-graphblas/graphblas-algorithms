"""hits and pagerank against NetworkX, and where hits answers on purpose when NetworkX does not."""

import inspect

import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms import DiGraph, nxapi
from graphblas_algorithms.interface import Dispatcher

NX_HITS_TAKES_METHOD = "method" in inspect.signature(nx.hits).parameters


def hits_graph():
    """The graph NetworkX's own hits tests use."""
    return nx.DiGraph([(1, 3), (1, 5), (2, 1), (3, 5), (5, 4), (5, 3), (6, 5)])


def test_hits_answers_a_dispatched_call():
    """NetworkX passes its `method` keyword on every call, where it has one."""
    G = hits_graph()
    got_h, got_a = nx.hits(G, backend="graphblas")
    want_h, want_a = nx.hits(G)
    assert dict(got_h) == pytest.approx(want_h, abs=1e-7)
    assert dict(got_a) == pytest.approx(want_a, abs=1e-7)


@pytest.mark.parametrize("max_iter", [0, 1])
def test_hits_raises_power_iteration_failed_convergence(max_iter):
    with pytest.raises(nx.PowerIterationFailedConvergence):
        nx.hits(nx.path_graph(50), max_iter=max_iter, backend="graphblas")


@pytest.mark.parametrize(
    ("nstart", "message"),
    [({1: 1.0}, "must have a value for every node"), (dict.fromkeys(range(1, 7), 0.0), "zero")],
    ids=["a node left out", "zero sum"],
)
def test_hits_refuses_the_nstart_networkx_refuses(nstart, message):
    with pytest.raises(nx.NetworkXError, match=message):
        nx.hits(hits_graph(), nstart=nstart, backend="graphblas")


def test_hits_serves_the_power_iteration():
    G = hits_graph()
    assert Dispatcher.can_run("hits", (G,), {}) is True
    assert Dispatcher.can_run("hits", (G,), {"method": "power_iteration"}) is True


@pytest.mark.skipif(not NX_HITS_TAKES_METHOD, reason="NetworkX has no `method` before 3.7")
@pytest.mark.parametrize("method", ["svd", "spam"])
def test_hits_declines_any_other_method(method):
    """The methods can return different vectors for one graph, so NetworkX answers "svd"."""
    G = hits_graph()
    reason = Dispatcher.can_run("hits", (G,), {"method": method})
    assert isinstance(reason, str)
    assert repr(method) in reason
    with pytest.raises(NotImplementedError, match="not implemented by 'graphblas'"):
        nx.hits(G, method=method, backend="graphblas")
    with pytest.raises(NotImplementedError) as excinfo:
        nxapi.hits(DiGraph.from_networkx(G), method=method)
    assert str(excinfo.value) == reason


@pytest.mark.parametrize(
    ("n", "cls"),
    [(1, nx.Graph), (2, nx.Graph), (1, nx.DiGraph)],
    ids=["one node", "two nodes", "one node, directed"],
)
def test_hits_answers_a_graph_without_edges(n, cls):
    """NetworkX's power iteration does not converge here, and the backend notes say so."""
    from _nx_graphblas import get_info

    G = nx.empty_graph(n, create_using=cls)
    if NX_HITS_TAKES_METHOD:  # before, NetworkX's hits computes singular vectors
        with pytest.raises(nx.PowerIterationFailedConvergence), np.errstate(invalid="ignore"):
            nx.hits(G)
    h, a = nx.hits(G, backend="graphblas")
    assert dict(h) == dict.fromkeys(G, 0.0)
    assert dict(a) == dict.fromkeys(G, 0.0)
    assert all(type(v) is float for v in [*h.values(), *a.values()])
    assert get_info()["functions"]["hits"].get("additional_docs")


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


@pytest.mark.parametrize("value", [2**62, 2**40], ids=["2**62", "2**40"])
def test_pagerank_adds_integer_out_weights_in_floats(value):
    """Two out-edges of 2**62 sum past 2**63; an int64 sum wraps where NetworkX's does not."""
    G = nx.DiGraph([(0, 1, {"weight": value}), (0, 2, {"weight": value}), (1, 0, {"weight": 1})])
    G.add_edge(2, 0, weight=1)
    got = nx.pagerank(G, backend="graphblas")
    assert dict(got) == pytest.approx(nx.pagerank(G), rel=1e-6)
