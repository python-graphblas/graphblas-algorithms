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
    assert dict(got) == pytest.approx(nx.pagerank(G), rel=1e-6)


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
@pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")
def test_pagerank_reads_the_weights_this_call_asked_for(make, weight, warm):
    """`weight=None` is unweighted even after a weighted call left its conversion on the graph."""
    G = make()
    if warm:
        nx.pagerank(G, weight="weight", backend="graphblas")
    got = nx.pagerank(G, weight=weight, backend="graphblas")
    assert got == pytest.approx(nx.pagerank(make(), weight=weight))


def _cancelling(k, a=1.0):
    """0 sends its rank to 1 and 2 by out-weights summing to `a / k`, and both send it back.

    Dividing by that sum magnifies its rounding `2 * k - 1` times in the ranks of 1 and 2,
    which cancel again at 0.
    """
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, a), (0, 2, -a + a / k), (1, 0, 1.0), (2, 0, 1.0)])
    return G


def _cancelling_twice(k):
    """`_cancelling` with 1 and 2 each sending their rank on as 0 does: magnified k**2 at 3 to 6."""
    b = -1.0 + 1.0 / k
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 1.0), (0, 2, b), (1, 3, 1.0), (1, 4, b), (2, 5, 1.0)])
    G.add_weighted_edges_from([(2, 6, b), (3, 7, 1.0), (4, 7, 1.0), (5, 8, 1.0), (6, 8, 1.0)])
    G.add_weighted_edges_from([(7, 0, 1.0), (8, 0, 1.0)])
    return G


def _pagerank_outcome(G, backend, **kwargs):
    """("value", ranks), ("raised", its type), or ("declined",) where graphblas declines."""
    try:
        if backend == "automatic":
            with nx.config.backend_priority(algos=["graphblas"]):
                return "value", nx.pagerank(G, **kwargs)
        return "value", nx.pagerank(G, backend=backend, **kwargs)
    except NotImplementedError:
        if backend == "graphblas":
            return ("declined",)
        raise
    except nx.NetworkXException as exc:
        return "raised", type(exc)


def _assert_pagerank_as_networkx(G, **kwargs):
    """NetworkX's outcome, called with graphblas first; whether graphblas itself answered."""
    expected = _pagerank_outcome(G, "networkx", **kwargs)
    got = _pagerank_outcome(G, "automatic", **kwargs)
    assert got[0] == expected[0]
    if expected[0] == "value":
        assert got[1] == pytest.approx(expected[1], rel=1e-9)
    else:
        assert got == expected
    return _pagerank_outcome(G, "graphblas", **kwargs) != ("declined",)


def test_pagerank_leaves_out_weights_that_nearly_cancel_to_networkx():
    """Out-weights 1 and -1 + 2**-51: NetworkX fails to converge, where this gave huge ranks."""
    G = _cancelling(2.0**51 / (1 - 2.0**-51))
    assert sum(w for _, _, w in G.out_edges(0, data="weight")) == 2.0**-51
    with pytest.raises(NotImplementedError, match="nearly cancel"):
        nxapi.pagerank(G)
    assert not _assert_pagerank_as_networkx(G)
    with pytest.raises(nx.PowerIterationFailedConvergence):
        nx.pagerank(G)


@pytest.mark.parametrize("e", range(53))
def test_pagerank_on_out_weights_that_cancel_as_networkx(e):
    """Served where cancelling magnifies rounding at most 671 times (2 * k - 1 here)."""
    k = 2.0**e
    served = _assert_pagerank_as_networkx(_cancelling(k, a=0.7))
    assert served == (2 * k - 1 <= 671)


@pytest.mark.parametrize("k", [1.5, 2, 4, 8, 9, 100, 2.0**26])
def test_pagerank_on_out_weights_that_cancel_twice_as_networkx(k):
    """Three nodes' out-weights cancel: magnified (2 * k - 1)**3 times, served to 671."""
    served = _assert_pagerank_as_networkx(_cancelling_twice(k))
    assert served == ((2 * k - 1) ** 3 <= 671)


@pytest.mark.parametrize(
    ("tol", "served"),
    [(1e-4, True), (1e-6, True), (1e-7, True), (1e-8, False), (1e-12, False), (0, False)],
)
def test_pagerank_allows_less_cancelling_for_a_smaller_tol(tol, served):
    """Magnified 199 times: rounding to 2**-52, magnified twice, stays 10**4 below `tol`."""
    G = _cancelling(100)
    assert _assert_pagerank_as_networkx(G, tol=tol) == served


@pytest.mark.parametrize("tol", [-1.0, float("nan")])
def test_pagerank_reads_a_tol_that_never_stops_as_networkx(tol):
    """Nothing cancels in the second graph, which is served as NetworkX fails to converge."""
    _assert_pagerank_as_networkx(_cancelling(100), tol=tol)
    assert _assert_pagerank_as_networkx(_weighted_directed(), tol=tol)


@pytest.mark.parametrize("kwarg", ["personalization", "nstart", "dangling"])
@pytest.mark.parametrize("k", [2, 100, 400, 1e4, 2.0**52])
def test_pagerank_on_values_that_cancel_as_networkx(kwarg, k):
    """`personalization`, `nstart` and `dangling` values summing to `1 / k`: 2 * k - 1 again."""
    G = _weighted_with_a_dangling_node()
    values = {1: 1.0, 2: 0.5, 3: -1.5 + 1 / k}
    served = _assert_pagerank_as_networkx(G, **{kwarg: values})
    sizes = sum(map(abs, values.values()))
    assert served == (sizes / abs(sum(values.values())) <= 671)


def test_pagerank_leaves_three_out_weights_that_add_to_zero_to_networkx():
    """1 + 2 - 3 is 0 here; another order of adding three or more values may not give 0."""
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 1.0), (0, 2, 2.0), (0, 3, -3.0), (1, 0, 1.0)])
    G.add_weighted_edges_from([(2, 0, 1.0), (3, 0, 1.0)])
    assert not _assert_pagerank_as_networkx(G)
    with pytest.raises(NotImplementedError, match="both signs, three or more"):
        nxapi.pagerank(G)


@pytest.mark.parametrize("zeros", [1, 2])
def test_pagerank_serves_two_out_weights_that_add_to_zero_beside_zeros(zeros):
    """1 - 1 and any zeros add to 0 in every order, so the node dangles, as in NetworkX."""
    G = _out_weights_sum_to_zero()
    G.add_weighted_edges_from([(0, 3 + i, 0.0) for i in range(zeros)])
    assert _assert_pagerank_as_networkx(G)
    assert _assert_pagerank_as_networkx(G, personalization={0: 1, 1: 2}, dangling={2: 1})


def test_pagerank_serves_out_weights_of_one_sign():
    """Negative out-weights alone do not cancel: each share of the rank is positive."""
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, -1.0), (0, 2, -3.0), (1, 0, 1.0), (2, 0, 2.0), (2, 1, 0.5)])
    assert _assert_pagerank_as_networkx(G)
    assert _assert_pagerank_as_networkx(G, personalization={0: -1.0, 1: -2.0})


def test_pagerank_magnification():
    from graphblas_algorithms.nxapi.link_analysis.pagerank_alg import _magnification

    def of(G, *vectors):
        B = DiGraph.from_networkx(G, weight="weight")
        return _magnification(B._A, *(None if v is None else B.dict_to_vector(v) for v in vectors))

    assert of(_weighted_directed()) == 1
    assert of(_cancelling(4)) == pytest.approx(7)
    assert of(_cancelling(4, a=-1.0)) == pytest.approx(7)  # a sum of -1/4
    assert of(_cancelling_twice(4)) == pytest.approx(7**3)
    assert of(_cancelling(4), {1: 1.0, 2: -0.5}, None) == pytest.approx(7 * 3)
    assert of(_weighted_directed(), {1: -1.0, 2: 0.5}) == pytest.approx(3)
    assert of(_out_weights_sum_to_zero()) == 1  # two values give 0 in either order
    G = _out_weights_sum_to_zero()
    G.add_weighted_edges_from([(0, 3, 0.0), (0, 4, 0.0)])
    assert of(G) == 1  # and so do they beside zeros
    G = nx.DiGraph()
    for u in range(0, 400, 4):  # 100 nodes whose out-weights cancel to 1 part in 1000
        G.add_weighted_edges_from([(u, u + 1, 1.0), (u, u + 2, -0.999), (u + 1, u, 1.0)])
    assert of(G) == float("inf")


def _outcome(func, G, backend, **kwargs):
    """As `_pagerank_outcome` for `func`, with any exception's type and message."""
    try:
        if backend == "automatic":
            with nx.config.backend_priority(algos=["graphblas"]):
                return "value", func(G, **kwargs)
        return "value", func(G, backend=backend, **kwargs)
    except NotImplementedError:
        if backend == "graphblas":
            return ("declined",)
        raise
    except Exception as exc:
        return "raised", type(exc), str(exc)


def _as_networkx(func, G, **kwargs):
    """NetworkX's outcome, called with graphblas first; whether graphblas itself answered."""
    expected = _outcome(func, G, "networkx", **kwargs)
    got = _outcome(func, G, "automatic", **kwargs)
    assert got[0] == expected[0]
    if expected[0] != "value":
        assert got == expected
    elif func is nx.pagerank:
        assert got[1] == pytest.approx(expected[1], rel=1e-9)
    else:
        np.testing.assert_allclose(got[1], expected[1], rtol=1e-9)
    return _outcome(func, G, "graphblas", **kwargs) != ("declined",)


def _nothing_dangles():
    return _weighted_directed()


# NetworkX's own division by these sums warns
NX_DIVIDES_BY_ZERO = pytest.mark.filterwarnings("ignore:.*encountered in:RuntimeWarning")
SUMS_TO_ZERO = pytest.mark.parametrize(
    "values",
    [{}, "zeros", {1: 0.0}, {1: 1.0, 2: -1.0}, {1: 1.0, 2: 1.0, 3: -2.0}, {99: 1.0}],
    ids=["empty", "zeros", "one-zero", "cancel", "cancel-three", "not-a-node"],
)


@NX_DIVIDES_BY_ZERO
@pytest.mark.parametrize("make", [_weighted_with_a_dangling_node, _nothing_dangles])
@pytest.mark.parametrize("kwarg", ["nstart", "personalization", "dangling"])
@SUMS_TO_ZERO
def test_pagerank_leaves_values_that_sum_to_zero_to_networkx(make, kwarg, values):
    """NetworkX divides by the sum, the dangling values' too where no node dangles: NaN."""
    G = make()
    values = dict.fromkeys(G, 0.0) if values == "zeros" else values
    assert not _as_networkx(nx.pagerank, G, **{kwarg: values})
    with pytest.raises(NotImplementedError, match=f"where {kwarg} sums to 0"):
        nxapi.pagerank(G, **{kwarg: values})


@NX_DIVIDES_BY_ZERO
@pytest.mark.parametrize("make", [_weighted_with_a_dangling_node, _nothing_dangles])
@pytest.mark.parametrize("kwarg", ["nstart", "personalization", "dangling"])
@pytest.mark.parametrize(
    "values",
    [{1: float("nan"), 2: 1.0}, {1: float("inf"), 2: 1.0}, {1: -float("inf"), 2: 1.0}],
    ids=["nan", "inf", "-inf"],
)
def test_pagerank_leaves_values_that_sum_to_inf_or_nan_to_networkx(make, kwarg, values):
    """Where no node dangles, NetworkX still reads the dangling values, times 0: NaN."""
    assert not _as_networkx(nx.pagerank, make(), **{kwarg: values})


@pytest.mark.parametrize("make", [_weighted_with_a_dangling_node, _nothing_dangles])
@pytest.mark.parametrize("kwarg", ["nstart", "personalization", "dangling"])
@pytest.mark.parametrize(
    "values", [{1: 1.0, 99: 5.0}, {1: 1.0, 2: 3.0, 99: -1.0}], ids=["positive", "negative"]
)
def test_pagerank_leaves_out_keys_that_are_not_nodes(make, kwarg, values):
    """As NetworkX does, which reads the dict at each node."""
    assert _as_networkx(nx.pagerank, make(), **{kwarg: values})


@NX_DIVIDES_BY_ZERO
@pytest.mark.parametrize("make", [_weighted_with_a_dangling_node, _nothing_dangles])
@SUMS_TO_ZERO
def test_google_matrix_leaves_a_personalization_that_sums_to_zero_to_networkx(make, values):
    """NetworkX raises ZeroDivisionError, with no message."""
    G = make()
    values = dict.fromkeys(G, 0.0) if values == "zeros" else values
    assert not _as_networkx(nx.google_matrix, G, personalization=values)


@NX_DIVIDES_BY_ZERO
@SUMS_TO_ZERO
def test_google_matrix_leaves_dangling_values_that_sum_to_zero_to_networkx(values):
    """NetworkX's dangling row is NaN, where a node dangles; elsewhere it reads no such row."""
    G = _weighted_with_a_dangling_node()
    values = dict.fromkeys(G, 0.0) if values == "zeros" else values
    assert not _as_networkx(nx.google_matrix, G, dangling=values)
    assert _as_networkx(nx.google_matrix, _nothing_dangles(), dangling=values)


@NX_DIVIDES_BY_ZERO
@pytest.mark.parametrize("kwarg", ["personalization", "dangling"])
@pytest.mark.parametrize(
    "values",
    [{1: float("nan"), 2: 1.0}, {1: float("inf"), 2: 1.0}, {1: -float("inf"), 2: 1.0}],
    ids=["nan", "inf", "-inf"],
)
def test_google_matrix_leaves_values_that_sum_to_inf_or_nan_to_networkx(kwarg, values):
    """NetworkX's matrix has NaN where these values are divided by their sum."""
    assert not _as_networkx(nx.google_matrix, _weighted_with_a_dangling_node(), **{kwarg: values})


@pytest.mark.parametrize("make", [_weighted_with_a_dangling_node, _nothing_dangles])
@pytest.mark.parametrize("kwarg", ["personalization", "dangling"])
@pytest.mark.parametrize(
    "values", [{1: 1.0, 99: 5.0}, {1: 1.0, 2: 3.0, 99: -1.0}], ids=["positive", "negative"]
)
def test_google_matrix_leaves_out_keys_that_are_not_nodes(make, kwarg, values):
    assert _as_networkx(nx.google_matrix, make(), **{kwarg: values})


def _tiny_out_weights(w):
    """Out-weights of `w` on a cycle, and 0 with two of them; 3 dangles."""
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, w), (1, 2, w), (2, 0, w), (0, 3, w)])
    return G


def _one_tiny_out_weight(w):
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 1.0), (1, 2, w), (2, 0, 1.0)])
    return G


TINY = pytest.mark.parametrize("w", [1e-320, 5e-309, 5.5e-309, 6e-309, 1e-300])


@TINY
@pytest.mark.parametrize("make", [_tiny_out_weights, _one_tiny_out_weight])
def test_pagerank_divides_by_tiny_out_weight_sums_as_networkx(make, w):
    """1 / sum passes the largest float below about 5.56e-309, and 0.85 / sum below 4.72e-309.

    NetworkX takes 1 / sum, so between the two its ranks turn inf and it fails to converge.
    """
    assert _as_networkx(nx.pagerank, make(w))


@TINY
@pytest.mark.parametrize("make", [_tiny_out_weights, _one_tiny_out_weight])
def test_google_matrix_divides_by_tiny_out_weight_sums_as_networkx(make, w):
    """NetworkX divides each row by its sum, where 0.85 / sum times an entry would be inf."""
    assert _as_networkx(nx.google_matrix, make(w))


@pytest.mark.parametrize("func", [nx.pagerank, nx.google_matrix])
@pytest.mark.parametrize(
    "values", [{1: 1e-320}, {1: 5e-309}, {1: 1e-320, 2: 1e-320}], ids=["1e-320", "5e-309", "two"]
)
def test_dangling_values_with_a_tiny_sum_are_divided_as_networkx(func, values):
    """Each value over their sum is at most 1, where 0.85 over the sum passes the largest float."""
    assert _as_networkx(func, _weighted_with_a_dangling_node(), dangling=values)


@pytest.mark.parametrize("kwarg", ["nstart", "personalization", "dangling"])
def test_pagerank_kernel_raises_where_a_vector_sums_to_zero(kwarg):
    from graphblas_algorithms import algorithms

    G = DiGraph.from_networkx(_weighted_with_a_dangling_node(), weight="weight")
    v = G.dict_to_vector({1: 1.0, 2: -1.0}, dtype=float)
    with pytest.raises(ZeroDivisionError, match=f"{kwarg} sums to 0"):
        algorithms.pagerank(G, **{kwarg: v})
    if kwarg != "nstart":
        with pytest.raises(ZeroDivisionError, match=f"{kwarg} sums to 0"):
            algorithms.google_matrix(G, **{kwarg: v})
