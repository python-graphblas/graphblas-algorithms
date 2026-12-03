"""Calls this backend once declined, now answered as NetworkX answers them, by each path.

Each case is called on a backend graph, with `backend="graphblas"` on a NetworkX graph, and with
NetworkX choosing the backend; each gives NetworkX's answer or error, or, where NetworkX has a
bug, the answer documented here, while the call NetworkX dispatches itself gets NetworkX's.
"""

import inspect
import math
from decimal import Decimal
from fractions import Fraction

import networkx as nx
import numpy as np
import pytest
from networkx.utils import backends

import graphblas_algorithms as ga
from graphblas_algorithms.interface import Dispatcher

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")


@pytest.fixture
def conversions(monkeypatch):
    """The NetworkX graphs this backend converts, in order."""
    seen = []
    convert = Dispatcher.convert_from_nx

    def spy(G, *args, **kwargs):
        seen.append(G)
        return convert(G, *args, **kwargs)

    monkeypatch.setattr(Dispatcher, "convert_from_nx", staticmethod(spy))
    return seen


def outcome(func, *args, **kwargs):
    """What a caller sees: the answer, a generator's items, or the error's type and message."""
    try:
        rv = func(*args, **kwargs)
        if inspect.isgenerator(rv):
            rv = list(rv)
    except Exception as exc:
        return type(exc), str(exc)
    if hasattr(rv, "toarray"):
        return rv.toarray().tolist()
    if isinstance(rv, (nx.Graph, ga.Graph)):
        rv = Dispatcher.convert_to_nx(rv)
        edges = {frozenset(e) if not rv.is_directed() else e for e in rv.edges}
        return type(rv), list(rv), edges
    return rv


def native(G, weight="weight"):
    return (ga.DiGraph if G.is_directed() else ga.Graph).from_networkx(G, weight=weight)


def by_each_path(name, G, *args, backend_priority, conversions, **kwargs):
    """NetworkX's outcome, then this backend's: on a backend graph, named, and chosen by NetworkX.

    Also whether NetworkX converted `G` for the call it chose the backend for.
    """
    func = getattr(nx, name)
    expected = outcome(func, G, *args, backend="networkx", **kwargs)
    H = native(G)
    with backend_priority(name):
        on_native = outcome(func, H, *args, **kwargs)
        explicit = outcome(func, G, *args, backend="graphblas", **kwargs)
        G.__networkx_cache__.clear()  # so that NetworkX converts afresh, or not at all
        del conversions[:]
        automatic = outcome(func, G, *args, **kwargs)
    return expected, on_native, explicit, automatic, any(c is G for c in conversions)


@pytest.fixture
def paths(backend_priority, conversions):
    def run(name, G, *args, **kwargs):
        return by_each_path(
            name, G, *args, backend_priority=backend_priority, conversions=conversions, **kwargs
        )

    return run


# bethe_hessian_matrix: NetworkX reads `weight` but its conversion carries no edge data.


def weighted_triangle_with_a_tail():
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 2.0), (1, 2, 3.0), (2, 0, 1.0), (2, 3, 4.0), (3, 3, 0.5)])
    return G


@pytest.mark.parametrize("kwargs", [{}, {"r": 2}, {"nodelist": [3, 2, 1]}], ids=repr)
def test_bethe_hessian_matrix_reads_a_backend_graph_s_weights(kwargs, paths):
    G = weighted_triangle_with_a_tail()
    expected, on_native, explicit, automatic, converted = paths("bethe_hessian_matrix", G, **kwargs)
    assert on_native == expected
    assert automatic == expected
    assert not converted  # NetworkX's conversion would leave the weights behind
    assert explicit[0] is NotImplementedError
    # Values from another attribute are not `weight`'s: every edge weighs 1, as in NetworkX.
    for _u, _v, data in G.edges(data=True):
        data["cost"] = data.pop("weight")
    H = native(G, weight="cost")
    assert outcome(nx.bethe_hessian_matrix, H, **kwargs) == outcome(
        nx.bethe_hessian_matrix, G, backend="networkx", **kwargs
    )


def test_bethe_hessian_matrix_reads_the_weights_once_per_version_of_the_graph():
    G = weighted_triangle_with_a_tail()
    assert isinstance(Dispatcher.can_run("bethe_hessian_matrix", (G,), {}), str)
    facts = G.__networkx_cache__["graphblas_facts"]
    assert facts == {("edge attribute", "weight"): True}
    for _u, _v, data in G.edges(data=True):
        del data["weight"]  # in place: the fact stands until the cache is cleared
    assert isinstance(Dispatcher.can_run("bethe_hessian_matrix", (G,), {}), str)
    G.__networkx_cache__.clear()
    assert Dispatcher.can_run("bethe_hessian_matrix", (G,), {}) is True


def test_bethe_hessian_matrix_converts_an_unweighted_graph(paths):
    G = nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3)])
    expected, on_native, explicit, automatic, converted = paths("bethe_hessian_matrix", G)
    assert on_native == explicit == automatic == expected
    assert converted


# reciprocity of an undirected graph: NetworkX's code meets it as a directed one.

UNDIRECTED = {
    "a path": lambda: nx.path_graph(4),
    "no edges": lambda: nx.empty_graph(3),
    "a self-loop": lambda: nx.Graph([(0, 0), (0, 1)]),
    "the null graph": nx.Graph,
}


@pytest.mark.parametrize("make", UNDIRECTED.values(), ids=UNDIRECTED)
@pytest.mark.parametrize(
    "nodes",
    [None, 0, [0, 1], [], [99], 99, [[1]], [99, 0], [0, [1]], "ab"],
    ids=repr,
)
def test_reciprocity_of_an_undirected_graph(make, nodes, paths):
    expected, on_native, explicit, automatic, converted = paths("reciprocity", make(), nodes)
    assert on_native == explicit == automatic == expected
    assert converted


@pytest.mark.parametrize("make", UNDIRECTED.values(), ids=UNDIRECTED)
def test_overall_reciprocity_of_an_undirected_graph(make, paths):
    expected, on_native, explicit, automatic, _ = paths("overall_reciprocity", make())
    assert on_native == explicit == automatic == expected


class MyGraph(nx.Graph):
    """A user's subclass, whose name NetworkX's error gives."""


@pytest.mark.parametrize("nodes", [0, [1, 2]], ids=repr)
def test_reciprocity_s_error_names_the_caller_s_class(nodes, paths):
    G = MyGraph(nx.path_graph(3))
    expected, on_native, explicit, automatic, _ = paths("reciprocity", G, nodes)
    assert expected == (AttributeError, "'MyGraph' object has no attribute 'predecessors'")
    assert on_native == explicit == automatic == expected


def test_reciprocity_refuses_an_undirected_multigraph():
    from graphblas_algorithms import nxapi

    G = nx.MultiGraph([(0, 1)])
    for name in ("reciprocity", "overall_reciprocity"):
        with pytest.raises(nx.NetworkXNotImplemented, match="undirected multigraph type"):
            getattr(nxapi, name)(G)


# hits with `method="svd"`: NetworkX's from 3.7, this backend's own keyword on NetworkX 3.6.

NX_HITS_TAKES_METHOD = "method" in inspect.signature(nx.hits.orig_func).parameters


def svd_reference(G, max_iter=100, tol=1.0e-8, nstart=None, normalized=True):
    """NetworkX 3.7's `_hits_svd`, for a NetworkX without it."""
    import scipy as sp

    if len(G) == 0:
        return {}, {}
    A = nx.adjacency_matrix(G, nodelist=list(G), dtype=float)
    if nstart is not None:
        nstart = np.array(list(nstart.values()))
    if max_iter <= 0:
        raise nx.PowerIterationFailedConvergence(max_iter)
    try:
        _, _, vt = sp.sparse.linalg.svds(A, k=1, v0=nstart, maxiter=max_iter, tol=tol)
    except sp.sparse.linalg.ArpackNoConvergence as exc:
        raise nx.PowerIterationFailedConvergence(max_iter) from exc
    a = vt.flatten().real
    h = A @ a
    if normalized:
        h /= h.sum()
        a /= a.sum()
    return dict(zip(G, map(float, h), strict=True)), dict(zip(G, map(float, a), strict=True))


def svd_expected(G, **kwargs):
    if NX_HITS_TAKES_METHOD:
        return outcome(nx.hits, G, method="svd", backend="networkx", **kwargs)
    return outcome(svd_reference, G, **kwargs)


def weighted_random(seed, directed):
    G = nx.gnp_random_graph(30, 0.15, seed=seed, directed=directed)
    rng = np.random.default_rng(seed)
    for u, v in G.edges:
        G[u][v]["weight"] = float(rng.integers(1, 5))
    return G


# None is an undirected bipartite graph: its largest singular value is repeated, so SciPy's
# vector, and NetworkX's own answer, changes from one call to the next.
HITS_GRAPHS = {
    "karate club": nx.karate_club_graph,
    "NetworkX's test digraph": lambda: nx.DiGraph(
        [(1, 3), (1, 5), (2, 1), (3, 5), (5, 4), (5, 3), (6, 5)]
    ),
    "odd cycle": lambda: nx.cycle_graph(5),
    "weighted": lambda: weighted_random(2, False),
    "weighted digraph": lambda: weighted_random(3, True),
}


def close(left, right):
    return all(
        x.keys() == y.keys() and all(math.isclose(x[k], y[k], abs_tol=1e-6) for k in x)
        for x, y in zip(left, right, strict=True)
    )


@pytest.mark.parametrize("make", HITS_GRAPHS.values(), ids=HITS_GRAPHS)
@pytest.mark.parametrize("kwargs", [{}, {"tol": 1e-10}, {"nstart": "ones"}], ids=repr)
def test_hits_svd(make, kwargs, paths):
    G = make()
    if kwargs.get("nstart"):
        kwargs = {"nstart": dict.fromkeys(G, 1.0)}
    _, on_native, explicit, automatic, converted = paths("hits", G, method="svd", **kwargs)
    expected = svd_expected(G, **kwargs)
    for got in (on_native, explicit, automatic):
        assert close(got, expected)
    assert converted
    if NX_HITS_TAKES_METHOD:
        assert close(svd_reference(G, **kwargs), expected)


@pytest.mark.parametrize("make", HITS_GRAPHS.values(), ids=HITS_GRAPHS)
def test_hits_svd_unnormalized_has_the_sign_scipy_picks(make, paths):
    G = make()
    _, on_native, explicit, automatic, _ = paths("hits", G, method="svd", normalized=False)
    expected = svd_expected(G, normalized=False)

    def magnitudes(vectors):
        return [{k: abs(v) for k, v in d.items()} for d in vectors]

    for got in (on_native, explicit, automatic):
        assert close(magnitudes(got), magnitudes(expected))
        # One sign for each vector: SciPy's, which NetworkX keeps too.
        for d in got:
            assert all(v >= -1e-12 for v in d.values()) or all(v <= 1e-12 for v in d.values())


def test_hits_svd_answers_in_node_order():
    """A backend graph whose nodes are not in the order of their rows."""
    K = nx.karate_club_graph()
    H0 = native(K)
    key_to_id = {key: H0._key_to_id[key] for key in reversed(list(K))}
    H = ga.Graph(H0._A, key_to_id=key_to_id, weight=H0._weight)
    G = Dispatcher.convert_to_nx(H)
    assert list(G) == list(reversed(list(K)))
    expected = svd_expected(G)
    got = nx.hits(H, method="svd")
    assert [list(d) for d in got] == [list(d) for d in expected]
    assert close(got, expected)


def test_hits_svd_of_a_digraph_follows_its_edges():
    """The hubs point at the authorities: no transpose of the matrix gives the same vectors."""
    G = nx.DiGraph([(0, 1), (0, 2), (3, 1), (3, 2), (4, 2), (1, 2)])
    hubs, authorities = nx.hits(native(G), method="svd")
    assert hubs == pytest.approx(svd_expected(G)[0], abs=1e-9)
    assert max(authorities, key=authorities.get) == 2
    assert max(hubs, key=hubs.get) in {0, 3}


@pytest.mark.parametrize(
    ("make", "kwargs"),
    [
        (nx.karate_club_graph, {"max_iter": 0}),
        (nx.karate_club_graph, {"max_iter": -1}),
        (nx.karate_club_graph, {"nstart": {0: 1.0}}),
        (lambda: nx.Graph([(0, 0)]), {}),
        (nx.Graph, {}),
    ],
    ids=["max_iter 0", "max_iter -1", "nstart short", "one node", "null graph"],
)
def test_hits_svd_raises_and_answers_as_networkx(make, kwargs, paths):
    G = make()
    _, on_native, explicit, automatic, _ = paths("hits", G, method="svd", **kwargs)
    assert on_native == explicit == automatic == svd_expected(G, **kwargs)


@pytest.mark.parametrize("method", ["bogus", None, 3, "SVD"], ids=repr)
def test_hits_refuses_an_unknown_method(method, paths):
    expected, on_native, explicit, automatic, _ = paths("hits", nx.path_graph(3), method=method)
    refused = (ValueError, f"method not supported: {method}")
    assert on_native == explicit == automatic == refused
    if NX_HITS_TAKES_METHOD:
        assert expected == refused


@pytest.mark.skipif(NX_HITS_TAKES_METHOD, reason="NetworkX 3.6 has no `method`")
def test_on_networkx_3_6_method_is_this_backend_s_keyword(paths):
    """NetworkX's dispatch passes a keyword it does not declare to the backend; alone it refuses."""
    from _nx_graphblas import get_info

    G = nx.karate_club_graph()
    expected, on_native, explicit, automatic, converted = paths("hits", G, method="svd")
    assert expected == (TypeError, "hits() got an unexpected keyword argument 'method'")
    for got in (on_native, explicit, automatic):
        assert close(got, svd_reference(G))
    assert converted
    assert "NetworkX 3.6 has no `method`" in get_info()["functions"]["hits"]["additional_docs"]


# average_shortest_path_length by Floyd-Warshall, and an unknown method.

ASPL_GRAPHS = {
    "path": (lambda: nx.path_graph(6), None),
    "weighted path": (lambda: nx.path_graph(6), "weight"),
    "weighted": (weighted_triangle_with_a_tail, "weight"),
    "weighted digraph": (
        lambda: nx.DiGraph(
            [(0, 1, {"weight": 2.0}), (1, 2, {"weight": 0.5}), (2, 0, {"weight": 1})]
        ),
        "weight",
    ),
    "a negative weight": (
        lambda: nx.DiGraph(
            [(0, 1, {"weight": -1.0}), (1, 2, {"weight": 2.0}), (2, 0, {"weight": 1})]
        ),
        "weight",
    ),
    "one node": (lambda: nx.Graph([(0, 0)]), None),
}


# NetworkX 3.7's Floyd-Warshall checks each node's distance to itself; NetworkX 3.6's does not.
NX_FLOYD_WARSHALL_FINDS_NEGATIVE_CYCLES = (
    outcome(nx.floyd_warshall_numpy, nx.DiGraph([(0, 0, {"weight": -1})]), backend="networkx")[0]
    is nx.NetworkXUnbounded
)


@pytest.mark.parametrize("method", ["floyd-warshall", "floyd-warshall-numpy"])
@pytest.mark.parametrize("case", ASPL_GRAPHS.values(), ids=ASPL_GRAPHS)
def test_average_shortest_path_length_by_floyd_warshall(case, method, paths):
    make, weight = case
    name = "average_shortest_path_length"
    G = make()
    expected, on_native, explicit, automatic, converted = paths(
        name, G, weight=weight, method=method
    )
    for got in (on_native, explicit, automatic):
        assert got == pytest.approx(expected, rel=1e-12)
    negative = weight is not None and any(w < 0 for *_, w in G.edges(data=weight, default=1))
    # NetworkX 3.6 answers a negative weight itself, as it would a negative cycle.
    assert converted == (not negative or NX_FLOYD_WARSHALL_FINDS_NEGATIVE_CYCLES)


# Each with NetworkX 3.6's mean. The second's negative weight lies between -1 and 0.
NEGATIVE_CYCLES = {
    "a weight of -3": ([(0, 1, -3.0), (1, 2, 1.0), (2, 0, 1)], -2.0),
    "a weight above -1": ([(0, 1, -0.75), (1, 2, 0.25), (2, 0, 0.25)], -0.5),
}


@pytest.mark.parametrize("method", ["floyd-warshall", "floyd-warshall-numpy"])
@pytest.mark.parametrize("cycle", NEGATIVE_CYCLES.values(), ids=NEGATIVE_CYCLES)
def test_average_shortest_path_length_on_a_negative_cycle(cycle, method, paths):
    """A backend graph and a named backend raise, as NetworkX 3.7's Floyd-Warshall does.

    NetworkX 3.6's gives a number, which the call NetworkX dispatches itself gets.
    """
    edges, networkx_3_6_mean = cycle
    G = nx.DiGraph()
    G.add_weighted_edges_from(edges)
    name = "average_shortest_path_length"
    expected, on_native, explicit, automatic, converted = paths(
        name, G, weight="weight", method=method
    )
    unbounded = (nx.NetworkXUnbounded, "Negative cycle detected.")
    assert on_native == explicit == unbounded
    assert automatic == expected
    if NX_FLOYD_WARSHALL_FINDS_NEGATIVE_CYCLES:
        assert expected == unbounded
        assert converted
    else:
        assert expected == networkx_3_6_mean
        assert not converted


@pytest.mark.parametrize("method", ["floyd-warshall", "floyd-warshall-numpy"])
def test_the_installed_networkx_is_asked_whether_floyd_warshall_raises(method):
    from graphblas_algorithms.nxapi.shortest_paths import generic

    found = generic._networkx_finds_negative_cycles(method)
    assert found is NX_FLOYD_WARSHALL_FINDS_NEGATIVE_CYCLES


@pytest.fixture
def fresh_probe():
    """The Floyd-Warshall probe with nothing kept, as in a new process; emptied again after."""
    from graphblas_algorithms.nxapi.shortest_paths import generic

    probe = generic._networkx_finds_negative_cycles
    probe.cache_clear()
    yield probe
    probe.cache_clear()


# The names NetworkX's two Floyd-Warshall functions call, each dispatched.
_FLOYD_WARSHALL_NAMES = (
    "floyd_warshall",
    "floyd_warshall_numpy",
    "floyd_warshall_predecessor_and_distance",
    "to_numpy_array",
)


@pytest.mark.parametrize("method", ["floyd-warshall", "floyd-warshall-numpy"])
@pytest.mark.parametrize("route", ["algos", "by name", "test mode"])
def test_the_probe_runs_networkx_s_own_code_whatever_the_priority(
    route, method, fresh_probe, conversions, monkeypatch
):
    """No call inside the probe goes to this backend, and it writes nothing to NetworkX's config.

    Its answer is kept for the process, so the priority in force when it first runs must not
    move a call inside it to this backend, which raises on the cycle where NetworkX 3.6 gives a
    number. In NetworkX's test mode every call that names no backend is converted. The config is
    one for the process, and a write to it races with any other thread's own `with` on it.
    """
    config = nx.config.backend_priority
    if route == "by name":
        for name in _FLOYD_WARSHALL_NAMES:
            monkeypatch.setattr(config, name, ["graphblas"], raising=False)
    else:
        monkeypatch.setattr(config, "algos", ["graphblas"])
    if route == "test mode":
        monkeypatch.setattr(backends._dispatchable, "_is_testing", True)
    writes = []
    cls = type(config)
    setattr_, delattr_ = cls.__setattr__, cls.__delattr__

    def spy_set(self, key, value):
        writes.append(key)
        setattr_(self, key, value)

    def spy_del(self, key):
        writes.append(key)
        delattr_(self, key)

    monkeypatch.setattr(cls, "__setattr__", spy_set)
    monkeypatch.setattr(cls, "__delattr__", spy_del)
    try:
        found = fresh_probe(method)
    except pytest.xfail.Exception as exc:  # NetworkX's test mode, for a name this backend lacks
        pytest.fail(f"the probe raised {exc!r}")
    assert found is NX_FLOYD_WARSHALL_FINDS_NEGATIVE_CYCLES
    assert conversions == []
    assert writes == []


@pytest.mark.parametrize(
    ("method", "name"),
    [
        ("floyd-warshall", "floyd_warshall_predecessor_and_distance"),
        ("floyd-warshall-numpy", "floyd_warshall_numpy"),
    ],
)
@pytest.mark.parametrize("change", ["its signature", "no orig_func"])
def test_the_probe_takes_another_error_for_no(change, method, name, fresh_probe, monkeypatch):
    """No means a graph with a negative weight goes to NetworkX, which answers it either way."""

    def changed(G, **kwargs):
        raise TypeError("a later NetworkX's signature")

    if change == "its signature":
        monkeypatch.setattr(getattr(nx, name), "orig_func", changed)
    else:
        monkeypatch.setattr(nx, name, changed)
    before = dict(nx.config.backend_priority)
    assert fresh_probe(method) is False
    assert dict(nx.config.backend_priority) == before


@pytest.mark.parametrize("method", ["floyd-warshall", "floyd-warshall-numpy"])
@pytest.mark.parametrize("made", ["raises", "lacks add_edge"])
def test_the_probe_takes_a_graph_it_cannot_make_for_no(made, method, fresh_probe, monkeypatch):
    """Under a priority for `classes`, a backend may make NetworkX's DiGraph, or fail to.

    Nothing of that reaches the caller, whose call is left to NetworkX.
    """
    G = nx.DiGraph([(0, 1, {"weight": -1.0}), (1, 0, {"weight": 2.0})])

    def digraph(*args, **kwargs):
        if made == "raises":
            raise RuntimeError("no graph made")
        return object()  # no add_edge

    monkeypatch.setattr(nx, "DiGraph", digraph)
    kwargs = {"weight": "weight", "method": method}
    reason = Dispatcher.should_run("average_shortest_path_length", (G,), kwargs)
    assert "left to the next backend or NetworkX" in reason
    assert fresh_probe(method) is False


def test_the_negative_weight_is_read_once_per_version_of_the_graph(monkeypatch):
    from graphblas_algorithms.nxapi.shortest_paths import generic

    monkeypatch.setattr(generic, "_networkx_finds_negative_cycles", lambda method: False)
    G = nx.DiGraph([(0, 1, {"weight": 1.0}), (1, 2, {"weight": 1.0}), (2, 0, {"weight": 1})])
    kwargs = {"weight": "weight", "method": "floyd-warshall"}
    name = "average_shortest_path_length"
    assert Dispatcher.should_run(name, (G,), kwargs) is True
    assert G.__networkx_cache__["graphblas_facts"] == {("negative weight", "weight"): False}
    G[0][1]["weight"] = -1.0  # in place: the fact stands until the cache is cleared
    assert Dispatcher.should_run(name, (G,), kwargs) is True
    G.__networkx_cache__.clear()
    assert "left to the next backend or NetworkX" in Dispatcher.should_run(name, (G,), kwargs)
    G.add_edge(3, 0, weight=-1.0)  # through NetworkX's methods, which empty the cache
    G[0][1]["weight"] = 1.0
    assert isinstance(Dispatcher.should_run(name, (G,), kwargs), str)
    assert Dispatcher.should_run(name, (G,), {"weight": None, "method": "floyd-warshall"})
    assert Dispatcher.should_run(name, (G,), {"weight": "weight", "method": "dijkstra"}) is True


@pytest.mark.parametrize("make", [nx.path_graph, nx.empty_graph, lambda n: nx.Graph()])
@pytest.mark.parametrize("method", ["bogus", [1]], ids=repr)
def test_average_shortest_path_length_refuses_an_unknown_method(make, method, paths):
    name = "average_shortest_path_length"
    expected, on_native, explicit, automatic, _ = paths(name, make(3), method=method)
    assert expected == (ValueError, f"method not supported: {method}")
    assert on_native == explicit == automatic == expected


# The eccentricity names on the null graph, whose answer differs between NetworkX's versions.


@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        (name, kwargs)
        for name in ("diameter", "radius", "periphery", "center")
        for kwargs in ({}, {"weight": "weight"}, {"usebounds": True}, {"e": {}}, {"e": {0: 2}})
    ]
    + [
        ("eccentricity", kwargs)
        for kwargs in ({}, {"v": 0}, {"v": [0]}, {"sp": {}}, {"weight": "weight"})
    ],
    ids=repr,
)
def test_the_null_graph_gets_the_installed_networkx_s_answer(cls, name, kwargs, paths):
    expected, on_native, explicit, automatic, _ = paths(name, cls(), **kwargs)
    assert on_native == explicit == automatic == expected


# k_core, k_shell, k_crust and k_corona with a `k` that is not a real number.


def cores_one_to_three():
    G = nx.complete_graph(4)  # core 3
    G.add_edges_from([(3, 4), (4, 5), (5, 3)])  # core 2
    G.add_edge(5, 6)  # core 1
    return G


CORE_GRAPHS = {
    "cores 1 to 3": cores_one_to_three,
    "the null graph": nx.Graph,
    "a digraph": lambda: nx.DiGraph([(0, 1), (1, 2), (2, 0), (2, 3)]),
}


@pytest.mark.parametrize("make", CORE_GRAPHS.values(), ids=CORE_GRAPHS)
@pytest.mark.parametrize(
    "k",
    ["a", [1], 1j, complex(2, 0), complex(1, 0), Decimal(2), Decimal("1.5"), Fraction(3, 2)],
    ids=repr,
)
@pytest.mark.parametrize("name", ["k_core", "k_shell", "k_crust", "k_corona"])
def test_a_k_that_is_not_a_real_number_is_compared_as_networkx_compares_it(name, k, make, paths):
    expected, on_native, explicit, automatic, converted = paths(name, make(), k=k)
    assert on_native == explicit == automatic == expected
    assert converted


@pytest.mark.parametrize(
    "make",
    [*CORE_GRAPHS.values(), lambda: nx.Graph(nx.karate_club_graph().edges)],
    ids=[*CORE_GRAPHS, "karate club"],
)
def test_k_corona_takes_none_as_the_largest_core_number(make, paths):
    expected, on_native, explicit, automatic, converted = paths("k_corona", make(), None)
    assert on_native == explicit == automatic == expected
    assert converted


# bfs_edges and bfs_successors with `sort_neighbors`.


def added_out_of_node_order():
    """A graph whose nodes' neighbors were added in an order other than the nodes'."""
    G = nx.Graph()
    G.add_nodes_from(range(6))
    G.add_edges_from([(0, 4), (0, 2), (0, 1), (2, 5), (1, 5), (4, 3), (5, 3)])
    return G


BFS_GRAPHS = {
    "karate club": lambda: nx.Graph(nx.karate_club_graph().edges),
    "random digraph": lambda: nx.gnp_random_graph(40, 0.1, seed=3, directed=True),
    "tree": lambda: nx.balanced_tree(2, 4),
    "neighbors out of node order": added_out_of_node_order,
}
SORTS = {
    "sorted": sorted,
    "reversed": lambda nodes: sorted(nodes, reverse=True),
    "by str": lambda nodes: sorted(nodes, key=str),
}


@pytest.mark.parametrize("make", BFS_GRAPHS.values(), ids=BFS_GRAPHS)
@pytest.mark.parametrize("sort", SORTS.values(), ids=SORTS)
@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("bfs_edges", {}),
        ("bfs_edges", {"depth_limit": 2}),
        ("bfs_edges", {"depth_limit": 0}),
        ("bfs_edges", {"reverse": True}),
        ("bfs_successors", {}),
        ("bfs_successors", {"depth_limit": 2}),
    ],
    ids=repr,
)
def test_a_walk_with_sort_neighbors_is_networkx_s(name, kwargs, sort, make, paths):
    G = make()
    expected, on_native, explicit, automatic, converted = paths(
        name, G, 0, sort_neighbors=sort, **kwargs
    )
    assert on_native == explicit == automatic == expected
    assert not converted  # NetworkX's walk of its own graph is faster


def test_sort_neighbors_is_asked_for_the_same_nodes_in_the_same_order():
    G = added_out_of_node_order()
    asked = {"networkx": [], "graphblas": []}

    def sort(into):
        def sort_neighbors(nodes):
            nodes = sorted(nodes)
            into.append(nodes)
            return nodes

        return sort_neighbors

    for backend, into in asked.items():
        edges = nx.bfs_edges(G, 0, sort_neighbors=sort(into), backend=backend)
        next(edges)  # lazily, as NetworkX's walk
    assert asked["graphblas"] == asked["networkx"]
    assert len(asked["networkx"]) == 2  # the source, then the node of the first edge
    for backend, into in asked.items():
        list(nx.bfs_edges(G, 0, sort_neighbors=sort(into), backend=backend))
    assert asked["graphblas"] == asked["networkx"]


@pytest.mark.parametrize("make", BFS_GRAPHS.values(), ids=BFS_GRAPHS)
def test_a_walk_reads_each_sorted_neighbor_as_networkx_does(make):
    """NetworkX stops reading once every node is seen, and so does the walk here."""
    G = make()
    read = {"networkx": [], "graphblas": []}

    def lazily(into):
        def sort_neighbors(nodes):
            for node in sorted(nodes):
                into.append(node)
                yield node

        return sort_neighbors

    for backend, into in read.items():
        list(nx.bfs_edges(G, 0, sort_neighbors=lazily(into), backend=backend))
    assert read["graphblas"] == read["networkx"]


@pytest.mark.parametrize(
    ("source", "sort"),
    [("nope", sorted), ([1], sorted), (0, lambda nodes: [*nodes, "x"])],
    ids=["a missing source", "an unhashable source", "a stranger sorted in"],
)
def test_a_walk_with_sort_neighbors_raises_as_networkx(source, sort, paths):
    for make in (added_out_of_node_order, lambda: nx.DiGraph(added_out_of_node_order())):
        expected, on_native, explicit, automatic, _ = paths(
            "bfs_edges", make(), source, sort_neighbors=sort
        )
        assert on_native == explicit == automatic == expected


def test_sort_neighbors_gets_a_backend_graph_s_neighbors_in_node_order(paths):
    """The order a backend graph keeps; NetworkX gives them in the order they were added."""
    keep = list  # no sorting: the order the walk is handed
    expected, on_native, explicit, automatic, _ = paths(
        "bfs_edges", added_out_of_node_order(), 0, sort_neighbors=keep
    )
    assert expected == [(0, 4), (0, 2), (0, 1), (4, 3), (2, 5)]
    assert on_native == explicit == [(0, 1), (0, 2), (0, 4), (1, 5), (4, 3)]
    assert automatic == expected


# schultz_index and gutman_index with a node named "weight", which NetworkX gives the argument
# as a degree.


@pytest.mark.parametrize(
    "make",
    [nx.path_graph, nx.cycle_graph, lambda n: nx.Graph([(0, 1), (2, 3)])],
    ids=["path", "cycle", "disconnected"],
)
@pytest.mark.parametrize("weight", [None, "weight"])
@pytest.mark.parametrize("name", ["schultz_index", "gutman_index"])
def test_a_node_named_weight_gets_the_index_its_degree_gives(name, weight, make, paths):
    G = nx.relabel_nodes(make(5), {0: "weight"})
    if weight:
        for i, (u, v) in enumerate(G.edges):
            G[u][v]["weight"] = 1.0 + i
    renamed = nx.relabel_nodes(G, {"weight": "w"})
    truth = getattr(nx, name)(renamed, weight=weight, backend="networkx")
    expected, on_native, explicit, automatic, converted = paths(name, G, weight=weight)
    assert on_native == explicit == pytest.approx(truth, rel=1e-12)
    assert automatic == expected
    assert not converted
    if math.isfinite(truth):
        assert expected[0] is TypeError
    reason = Dispatcher.should_run(name, (G,), {"weight": weight})
    assert 'node named "weight"' in reason
    assert Dispatcher.should_run(name, (renamed,), {"weight": weight}) is True
