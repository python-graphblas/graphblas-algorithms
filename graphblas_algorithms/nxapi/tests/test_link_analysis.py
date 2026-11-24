"""hits against NetworkX, and where it answers on purpose when NetworkX does not."""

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
