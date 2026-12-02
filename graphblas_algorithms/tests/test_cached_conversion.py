"""A call reads a graph's values only when its `weight` names the attribute they came from.

NetworkX caches its conversions on the graph and serves one to a later call that asks for
less: a call asking for no edge data gets any cached conversion, and a call asking for
`weight` gets one that preserved every attribute, whatever that attribute was. So an answer
must not depend on what an earlier call on the same graph converted. The differential below
covers every dispatched name, since `square_clustering` has no `weight` parameter for a rule
over a wrapper's arguments to read.
"""

import copy
import inspect
import pickle
import warnings

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, dtypes, unary
from networkx.utils.backends import FAILED_TO_CONVERT

from graphblas_algorithms.classes import DiGraph, Graph
from graphblas_algorithms.classes._utils import drop_unrequested_values
from graphblas_algorithms.classes.digraph import to_directed_graph, to_graph
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.interface import Dispatcher, _networkx_graph_arguments
from graphblas_algorithms.nxapi.cluster import average_clustering as nxapi_average_clustering
from graphblas_algorithms.nxapi.link_analysis import pagerank as nxapi_pagerank
from graphblas_algorithms.tests._dispatched import (
    _UNWEIGHTED_KINDS,
    CALLS,
    SECOND,
    SECOND_DISJOINT,
    call_args,
    dispatcher_functions,
)

# `edge_boundary` says "no edge data" with `data`, not with `weight`.
_NO_DATA_ARGS = {"edge_boundary": ([0, 1], [2, 3], False)}


@pytest.fixture(autouse=True)
def _quiet_cache_warning():
    """NetworkX warns whenever a cached conversion is used, and using one is the point here."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Note: conversions to backend graphs are saved to cache"
        )
        yield


def _registered(name):
    from networkx.utils.backends import _registered_algorithms

    return _registered_algorithms[name]


def _asks_for_no_edge_data(name):
    """The arguments that make `name` ask for no edge data, or None when its call already does."""
    if name in _NO_DATA_ARGS:
        return _NO_DATA_ARGS[name], {}
    parameters = inspect.signature(_registered(name).orig_func).parameters
    weight = parameters.get("weight")
    if weight is None or weight.default is None:
        return None
    return CALLS[name][1], {"weight": None}


def _probes():
    """Every dispatched name, called as `CALLS` declares it and again asking for no edge data.

    Most of `CALLS`'s graphs carry values, which a leak needs to be visible. The names it calls
    on unweighted graphs are called so here too, so this differential says nothing about them.
    """
    out = []
    for name in sorted(dispatcher_functions()):
        kind, args = CALLS[name]
        out.append((name, "as declared", kind, args, {}))
        variant = _asks_for_no_edge_data(name)
        if variant is not None:
            out.append((name, "weight=None", kind, variant[0], variant[1]))
    return out


_PROBES = _probes()


def _comparable(value, depth=0):
    """`value` reduced to something two answers can be compared by, each scalar's type kept.

    An integer hop count and a float distance compare equal in Python.
    """
    if depth > 4:
        return repr(value)
    value = Dispatcher.convert_to_nx(value)
    if isinstance(value, nx.Graph):
        return (
            sorted(value.nodes(data=True), key=repr),
            sorted(value.edges(data=True), key=repr),
            dict(value.graph),
        )
    if isinstance(value, np.ndarray):
        return str(value.dtype), value.tolist()
    if type(value).__module__.startswith("scipy.sparse"):
        return str(value.dtype), value.toarray().tolist()
    if hasattr(value, "items") and not isinstance(value, str):
        return {key: _comparable(val, depth + 1) for key, val in value.items()}
    if isinstance(value, str | bytes) or not hasattr(value, "__iter__"):
        return type(value).__name__, value
    return [_comparable(item, depth + 1) for item in value]


def _answer(name, kind, args, kwargs, *, primed):
    """What a caller sees, on a fresh graph or on one an earlier weighted call converted."""
    G, built = call_args(kind, args)
    if primed:
        nx.adjacency_matrix(G, backend="graphblas")  # caches a weighted conversion on G
    try:
        return _comparable(_registered(name)(G, *built, backend="graphblas", **kwargs))
    except Exception as exc:
        return f"raised {type(exc).__name__}"


@pytest.mark.parametrize(
    ("name", "variant", "kind", "args", "kwargs"),
    _PROBES,
    ids=[f"{name}-{variant}" for name, variant, *_ in _PROBES],
)
def test_a_cached_conversion_does_not_change_a_later_answer(name, variant, kind, args, kwargs):
    fresh = _answer(name, kind, args, kwargs, primed=False)
    primed = _answer(name, kind, args, kwargs, primed=True)
    assert primed == fresh, f"{name} answered differently after a weighted call on the same graph"


def _weighted_digraph():
    return nx.DiGraph(
        [
            (1, 2, {"weight": 1.0}),
            (1, 3, {"weight": 9.0}),
            (2, 3, {"weight": 1.0}),
            (3, 1, {"weight": 0.5}),
            (3, 4, {"weight": 2.0}),
            (4, 1, {"weight": 1.0}),
        ]
    )


# The calls that read values and ask for none.
_UNWEIGHTED_CALLS = {
    "pagerank": ((), {"weight": None}),
    "katz_centrality": ((), {}),
    "eigenvector_centrality": ((), {"max_iter": 1000}),
    "square_clustering": ((), {}),
    "mutual_weight": ((1, 3), {"weight": None}),
    "single_source_bellman_ford_path_length": ((1,), {"weight": None}),
    "bellman_ford_path_length": ((1, 4), {"weight": None}),
    "bellman_ford_path": ((1, 4), {"weight": None}),
    "all_pairs_bellman_ford_path_length": ((), {"weight": None}),
}


@pytest.mark.parametrize("name", sorted(_UNWEIGHTED_CALLS))
def test_an_unweighted_call_after_a_weighted_one_gets_the_unweighted_answer(name):
    args, kwargs = _UNWEIGHTED_CALLS[name]
    G = _weighted_digraph()
    if name == "square_clustering":  # undirected only here
        G = G.to_undirected()
    expected = _comparable(_registered(name)(G.copy(), *args, **kwargs))
    nx.adjacency_matrix(G, backend="graphblas")  # caches a weighted conversion on G
    got = _comparable(_registered(name)(G, *args, backend="graphblas", **kwargs))
    assert _agrees(got, expected), f"{got} against {expected}"


def test_square_clustering_is_not_computed_from_the_weights():
    """Read off a valued matrix, square clustering leaves the unit interval altogether."""
    G = nx.Graph()
    G.add_edge(1, 2, weight=5)
    G.add_edge(2, 4, weight=5)
    G.add_edge(1, 3, weight=0.5)
    G.add_edge(3, 4, weight=0.5)
    G.add_edge(1, 5, weight=1)
    G.add_edge(2, 3, weight=1)
    expected = nx.square_clustering(G)
    nx.adjacency_matrix(G, backend="graphblas")
    got = dict(nx.square_clustering(G, backend="graphblas"))
    assert all(0 <= value <= 1 for value in got.values()), got
    assert got == expected


def test_average_clustering_does_not_reuse_the_weighted_answer():
    """Two calls on one graph object, the weighted one first."""
    G = nx.Graph()
    G.add_edge(1, 2, weight=5)
    G.add_edge(2, 3, weight=1)
    G.add_edge(1, 3, weight=0.5)
    G.add_edge(3, 4, weight=0.5)
    weighted = nx.average_clustering(G, weight="weight")
    unweighted = nx.average_clustering(G)
    assert weighted != unweighted  # otherwise this graph cannot tell the two apart
    # `approx`: the two implementations sum in different orders (the last digits differ on
    # linux-aarch64).
    assert nx.average_clustering(G, weight="weight", backend="graphblas") == pytest.approx(weighted)
    assert nx.average_clustering(G, backend="graphblas") == pytest.approx(unweighted)


def test_the_average_clustering_cache_key_names_the_weight():
    """The weighted and the unweighted answer are cached on two graphs, each keyed by weight."""
    nx_graph = nx.Graph()
    nx_graph.add_edge(1, 2, weight=5)
    nx_graph.add_edge(2, 3, weight=1)
    nx_graph.add_edge(1, 3, weight=0.5)
    G = Graph.from_networkx(nx_graph, weight="weight")
    nxapi_average_clustering(G, weight="weight")
    weighted_keys = [key for key in G._cache if key.startswith("average_clustering")]
    assert weighted_keys == ["average_clustering(weight='weight', count_zeros=True)"]

    nxapi_average_clustering(G, weight=None)
    twin = G._cache.get("structure")
    assert twin is not None, "the unweighted call did not get a graph of its own"
    unweighted_keys = [key for key in twin._cache if key.startswith("average_clustering")]
    assert unweighted_keys == ["average_clustering(weight=None, count_zeros=True)"]


def cost_graph(directed=False):
    """A graph whose only edge attribute is `cost`.

    The directed one is a transitive tournament: `tournament_matrix` needs one edge per pair,
    and on it NetworkX's two `hits` routes agree (on a directed cycle they cannot).
    """
    if not directed:
        G = nx.Graph()
        G.add_edge(0, 1, cost=2.0)
        G.add_edge(1, 2, cost=3.0)
        G.add_edge(0, 2, cost=4.0)
        return G
    G = nx.DiGraph()
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    G.add_edges_from((u, v, {"cost": float(2 + i)}) for i, (u, v) in enumerate(edges))
    return G


def _agrees(got, expected, tol=1e-8):
    """Whether this backend's answer and NetworkX's agree: in shape exactly, numbers to `tol`."""
    if isinstance(got, tuple) and len(got) == 2 and isinstance(got[0], str):
        got, expected = got[1], expected[1]  # the (type name, value) pair `_comparable` builds
    if isinstance(got, dict):
        return set(got) == set(expected) and all(_agrees(got[k], expected[k], tol) for k in got)
    if isinstance(got, list | tuple):
        return len(got) == len(expected) and all(
            _agrees(a, b, tol) for a, b in zip(got, expected, strict=True)
        )
    if isinstance(got, bool) or isinstance(expected, bool):
        return got == expected
    if isinstance(got, int | float) and isinstance(expected, int | float):
        return abs(got - expected) <= tol * max(1.0, abs(got), abs(expected))
    return got == expected


@pytest.mark.parametrize(
    "name", ["adjacency_matrix", "google_matrix", "hits", "pagerank", "tournament_matrix"]
)
def test_a_call_naming_weight_reads_no_values_from_a_graph_converted_for_another_name(name):
    """A conversion that kept `cost` is served to a call that asked for `weight`.

    NetworkX reads `weight` off each edge, finds nothing and uses 1: the unweighted answer.
    """
    directed = name in {"hits", "tournament_matrix"}
    expected = _comparable(_registered(name)(cost_graph(directed)))
    G = cost_graph(directed)
    nx.ego_graph(G, 0, backend="graphblas")  # caches a conversion that keeps `cost`
    got = _comparable(_registered(name)(G, backend="graphblas"))
    assert _agrees(got, expected), f"{got} against {expected}"


def test_reverse_keeps_the_data_after_a_conversion_that_carried_none():
    """NetworkX 3.6.1 asks for no edge data on `reverse`, so a structural conversion is served."""

    def weighted():
        return nx.DiGraph([(0, 1, {"weight": 2.0}), (1, 2, {"weight": 3.0})])

    expected = sorted(weighted().reverse().edges(data=True))
    G = weighted()
    nx.number_of_isolates(G, backend="graphblas")  # a conversion that asks for no attributes
    try:
        result = _registered("reverse")(G, backend="graphblas")
    except NotImplementedError:
        return  # declined: NetworkX answers it
    assert sorted(Dispatcher.convert_to_nx(result).edges(data=True)) == expected


def _helper_calls():
    """Every `nxapi` function: the conversion helpers it calls, and which pass `PRESERVE`.

    Read from the source, since a runtime probe would have to guess each wrapper's arguments.
    A local bound to the sentinel counts as the sentinel.
    """
    import ast
    import pathlib

    import graphblas_algorithms.nxapi as nxapi_pkg

    helpers = {"to_graph", "to_undirected_graph", "to_directed_graph"}
    calls, preserving = {}, set()
    for path in sorted(pathlib.Path(nxapi_pkg.__file__).parent.rglob("*.py")):
        if "tests" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(), str(path))):
            if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
                continue
            sentinel = {"PRESERVE"}
            for statement in ast.walk(node):
                if isinstance(statement, ast.Assign) and any(
                    isinstance(inner, ast.Name) and inner.id in sentinel
                    for inner in ast.walk(statement.value)
                ):
                    sentinel.update(t.id for t in statement.targets if isinstance(t, ast.Name))
            for call in ast.walk(node):
                if not isinstance(call, ast.Call) or getattr(call.func, "id", None) not in helpers:
                    continue
                calls.setdefault(node.name, set()).add(call.func.id)
                for keyword in call.keywords:
                    if keyword.arg == "weight" and any(
                        isinstance(inner, ast.Name) and inner.id in sentinel
                        for inner in ast.walk(keyword.value)
                    ):
                        preserving.add(node.name)
    return calls, preserving


def test_every_dispatched_wrapper_converts_through_one_of_the_three_helpers():
    """The invariant binds at the helpers, so a wrapper that skips them escapes it."""
    calls, _ = _helper_calls()
    escapes = sorted(name for name in dispatcher_functions() if not calls.get(name))
    assert not escapes, f"dispatched wrappers that convert without a helper: {escapes}"


def test_the_preserve_set_is_the_one_networkx_asks_for():
    """Which wrappers keep the stored values is NetworkX's declaration.

    `preserve_edge_attrs` True means "carry every edge attribute", unless the name has a
    `weight` parameter for the caller to say which; a string names the parameter that decides
    (`edge_boundary`'s `data`). The dict form is a request for `weight` by name (`hits`,
    `tournament_matrix`). `reverse` is added: 3.6.1 declares no preserving although its result
    keeps the edge data.
    """
    from networkx.utils.backends import _registered_algorithms as registry

    declared = set()
    for name in dispatcher_functions():
        func = registry[name]
        preserve = func.preserve_edge_attrs
        if preserve is not True and not isinstance(preserve, str):
            continue
        if "weight" not in inspect.signature(func.orig_func).parameters:
            declared.add(name)
    assert _helper_calls()[1] == declared | {"reverse"}


def test_the_structural_twin_is_reused_and_leaves_the_weighted_graph_alone():
    nx_graph = nx.Graph()
    nx_graph.add_edge(0, 1, weight=2.0)
    nx_graph.add_edge(1, 2, weight=3.0)
    G = Graph.from_networkx(nx_graph, weight="weight")
    before_matrix, before_nvals, before_weight = G._A, G._A.nvals, G._weight

    first = drop_unrequested_values(G, None)
    second = drop_unrequested_values(G, None)
    assert first is second, "the twin was rebuilt for the second call"
    assert first is not G
    assert first._weight is None
    assert G._A is before_matrix
    assert G._A.nvals == before_nvals
    assert G._weight == before_weight
    # A weighted degree sum cached on one must not be served to the other.
    assert first._cache is not G._cache
    assert drop_unrequested_values(G, "weight") is G
    assert drop_unrequested_values(G, "cost") is first


_VALUED_EDGES = [(0, 1, 5.0), (1, 2, 1.0), (2, 0, 1.0), (0, 2, 9.0)]


def _valued_matrix():
    rows, columns, values = zip(*_VALUED_EDGES, strict=True)
    return Matrix.from_coo(rows, columns, values, nrows=3, ncols=3)


def _from_a_valued_matrix(**kwargs):
    return DiGraph(_valued_matrix(), **kwargs)


def _valued_nx_graph():
    G = nx.DiGraph()
    G.add_weighted_edges_from(_VALUED_EDGES)
    return G


@pytest.mark.parametrize("weight", [None, "weight"])
def test_a_graph_built_from_a_matrix_without_weight_is_unweighted(weight):
    """No attribute names its values, so no call reads them, as `to_networkx` writes none."""
    expected = nx.pagerank(_valued_nx_graph(), weight=None)
    got = nx.pagerank(_from_a_valued_matrix(), weight=weight)
    assert dict(got) == pytest.approx(expected)


@pytest.mark.parametrize("weight", [None, "weight"])
def test_a_matrix_passed_to_a_wrapper_is_unweighted(weight):
    """A raw Matrix is read as a graph built from it without `weight=`, whatever a call names."""
    expected = nx.pagerank(_valued_nx_graph(), weight=None)
    got = nxapi_pagerank(_valued_matrix(), weight=weight)
    assert dict(got) == pytest.approx(expected)


@pytest.mark.parametrize("helper", [to_graph, to_directed_graph, to_undirected_graph])
@pytest.mark.parametrize("weight", [None, "weight"])
def test_each_conversion_helper_drops_a_raw_matrix_s_values(helper, weight):
    A = _valued_matrix()
    A = A.ewise_add(A.T).new()  # symmetric, for the undirected helper
    expected = A.apply(unary.one).new(dtype=dtypes.INT64)
    assert helper(A, weight=weight)._A.isequal(expected, check_dtype=True)


@pytest.mark.parametrize("weight", [None, "weight", "cost"])
def test_a_graph_built_from_a_matrix_with_weight_lends_its_values_to_that_name(weight):
    expected = nx.pagerank(_valued_nx_graph(), weight=weight)
    got = nx.pagerank(_from_a_valued_matrix(weight="weight"), weight=weight)
    assert dict(got) == pytest.approx(expected)


def test_a_graph_of_integer_ones_is_not_copied():
    """The usual unweighted conversion is its own structure, whatever a call names."""
    G = Graph.from_networkx(nx.path_graph(4))
    assert drop_unrequested_values(G, None) is G
    assert drop_unrequested_values(G, "weight") is G
    # Float ones are not what a conversion with no weight builds: the twin holds integers.
    ones = Graph(Matrix.from_coo([0, 1], [1, 0], [1.0, 1.0], nrows=2, ncols=2))
    twin = drop_unrequested_values(ones, None)
    assert twin is not ones
    assert twin._A.dtype == dtypes.INT64


def _shapes():
    loop = nx.Graph([(0, 1), (1, 2), (1, 1)])
    edgeless = nx.Graph()
    edgeless.add_nodes_from([0, 1, 2])
    return {
        "path": nx.path_graph(4),
        "self-loop": loop,
        "directed self-loop": nx.DiGraph(loop.edges),
        "edgeless": edgeless,
        "null": nx.Graph(),
    }


@pytest.mark.parametrize("shape", sorted(_shapes()))
def test_the_twin_is_what_a_conversion_with_no_weight_builds(shape):
    """Cold and warm calls get one matrix: the same pattern, dtype, and iso verdict."""
    G = _shapes()[shape]
    cls = DiGraph if G.is_directed() else Graph
    weighted = G.copy()
    for _u, _v, data in weighted.edges(data=True):
        data["weight"] = 2.5
    fresh = cls.from_networkx(G)
    twin = drop_unrequested_values(cls.from_networkx(weighted, weight="weight"), None)
    assert twin._A.isequal(fresh._A, check_dtype=True)
    assert twin.get_property("is_iso") == fresh.get_property("is_iso")


@pytest.fixture
def bfs_calls(monkeypatch):
    """The calls the weighted shortest paths make to their breadth-first shortcut."""
    from graphblas_algorithms.algorithms.shortest_paths import weighted

    seen = []
    real = weighted._bfs_level

    def spy(*args, **kwargs):
        seen.append(args[1])
        return real(*args, **kwargs)

    monkeypatch.setattr(weighted, "_bfs_level", spy)
    return seen


def test_an_unweighted_graph_with_a_self_loop_takes_the_breadth_first_path(bfs_calls):
    """Every edge weighs one, however the matrix is stored, so the shortcut applies."""
    G = nx.Graph([(0, 1), (1, 2), (2, 3), (1, 1)])
    expected = nx.single_source_bellman_ford_path_length(G, 0)
    got = nx.single_source_bellman_ford_path_length(G, 0, backend="graphblas")
    assert dict(got) == expected
    assert bfs_calls == [0]


def test_a_warm_unweighted_call_takes_the_same_path_as_a_cold_one(bfs_calls):
    G = nx.Graph([(0, 1, {"weight": 3.0}), (1, 2, {"weight": 1.0}), (1, 1, {"weight": 2.0})])
    cold = nx.single_source_bellman_ford_path_length(G.copy(), 0, weight=None, backend="graphblas")
    assert bfs_calls == [0]
    nx.adjacency_matrix(G, backend="graphblas")  # caches a weighted conversion on G
    warm = nx.single_source_bellman_ford_path_length(G, 0, weight=None, backend="graphblas")
    assert bfs_calls == [0, 0]
    assert dict(warm) == dict(cold) == nx.single_source_bellman_ford_path_length(G, 0, weight=None)


def test_distinct_weights_do_not_take_the_breadth_first_path(bfs_calls):
    """The control: the shortcut is only for equal weights."""
    G = nx.Graph([(0, 1, {"weight": 3.0}), (1, 2, {"weight": 1.0}), (0, 2, {"weight": 1.0})])
    got = nx.single_source_bellman_ford_path_length(G, 0, backend="graphblas")
    assert dict(got) == nx.single_source_bellman_ford_path_length(G, 0)
    assert bfs_calls == []


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([2.5, 2.5, 2.5], 2.5),
        ([1, 1, 1], 1),
        ([True, True, True], True),
        ([1 + 2j, 1 + 2j, 1 + 2j], 1 + 2j),
        ([2.5, 2.5, 3.0], None),
        ([2.5, float("nan"), 2.5], None),
    ],
    ids=["float", "int", "bool", "complex", "two values", "nan"],
)
def test_iso_value_reads_the_values_not_the_storage(values, expected):
    """A matrix built from a list of values is not stored iso, uniform or not."""
    A = Matrix.from_coo([0, 1, 2], [1, 2, 0], values)
    assert not A.ss.is_iso
    G = DiGraph(A)
    value = G.get_property("iso_value")
    assert (None if value is None else value.value) == expected
    assert G.get_property("is_iso") is (expected is not None)


# Edgeless results of this backend's operators, which SuiteSparse stores iso with no value.
_EDGELESS = {
    "difference": lambda: nx.difference(nx.path_graph(4), nx.path_graph(4), backend="graphblas"),
    "complement": lambda: nx.complement(nx.complete_graph(4), backend="graphblas"),
}
_ON_EDGELESS = {
    "pagerank": nx.pagerank,
    "katz_centrality": nx.katz_centrality,
    "single_source_bellman_ford_path_length": lambda G: (
        nx.single_source_bellman_ford_path_length(G, 0)
    ),
    "all_pairs_bellman_ford_path_length": nx.all_pairs_bellman_ford_path_length,
    "negative_edge_cycle": nx.negative_edge_cycle,
}


@pytest.mark.parametrize("name", sorted(_ON_EDGELESS))
@pytest.mark.parametrize("producer", sorted(_EDGELESS))
def test_an_edgeless_operator_result_has_no_iso_value(producer, name):
    D = _EDGELESS[producer]()
    assert D._A.nvals == 0
    assert D._A.ss.is_iso  # the case: stored iso, with no value to read
    assert D.get_property("iso_value") is None
    assert D.get_property("is_iso") is False
    expected = _comparable(_ON_EDGELESS[name](Dispatcher.convert_to_nx(D)))
    got = _comparable(_ON_EDGELESS[name](D))  # dispatched: `D` is this backend's graph
    assert _agrees(got, expected), f"{got} against {expected}"


@pytest.mark.parametrize("weighted", ["weight", "cost"])
def test_a_direct_bethe_hessian_call_reads_weight_as_networkx_does(weighted):
    """NetworkX reads the `weight` attribute here without a parameter for it."""
    G = nx.Graph([(0, 1, {weighted: 2.0}), (1, 2, {weighted: 3.0}), (0, 2, {weighted: 0.5})])
    expected = nx.bethe_hessian_matrix(G).toarray()
    got = Dispatcher.bethe_hessian_matrix(Graph.from_networkx(G, weight=weighted)).toarray()
    assert np.allclose(got, expected)


@pytest.mark.parametrize("name", ["pagerank", "topological_sort"])
def test_a_graph_holding_a_conversion_can_be_pickled_and_deep_copied(name):
    """The conversion NetworkX caches on the graph is copied with it, so it must copy."""
    G = nx.path_graph(4, create_using=nx.DiGraph)

    def answer(graph, **kwargs):
        rv = getattr(nx, name)(graph, **kwargs)
        return list(rv) if name == "topological_sort" else rv

    expected = answer(G)
    expected = expected if name == "topological_sort" else pytest.approx(expected)
    answer(G, backend="graphblas")
    assert G.__networkx_cache__["backends"]["graphblas"]
    copies = [pickle.loads(pickle.dumps(G)), copy.deepcopy(G)]  # noqa: S301 (bytes made here)
    for H in copies:
        assert nx.utils.graphs_equal(H, G)
        assert answer(H, backend="graphblas") == expected


# NetworkX empties the cache of a graph that changes, but not the cache of a view of it.
_VIEWS = {
    "reverse view": lambda G: G.reverse(copy=False),
    "subgraph view": lambda G: G.subgraph(list(G)),
    "to_undirected view": lambda G: G.to_undirected(as_view=True),
}


def _change(G, kind):
    """Remove an edge of `G` and join node 4 to node 0: most answers on a view of `G` move."""
    G.remove_edge(*next(iter(G.edges)))
    G.add_edge(4, 0, **({} if kind in _UNWEIGHTED_KINDS else {"weight": 7.0}))


# A reverse view is of a directed graph, so a name called on an undirected one gets its twin.
_DIRECTED_TWIN = {"undirected": "directed", "plain": "plain directed"}


def _view_kind(name, view):
    kind = CALLS[name][0]
    return _DIRECTED_TWIN.get(kind, kind) if view == "reverse view" else kind


def _view_probes():
    out = []
    for name in sorted(dispatcher_functions()):
        args = CALLS[name][1]
        for view in _VIEWS:
            out.append((name, view, "first"))
            if any(arg is SECOND or arg is SECOND_DISJOINT for arg in args):
                out.append((name, view, "second"))
    return out


_VIEW_PROBES = _view_probes()


def _answer_on_a_view(name, view, place, *, primed):
    """What a caller sees on a view after the graph under it changed.

    Primed, the view was read before the change, which cached a conversion on the view;
    otherwise it is the same view, read only after.
    """
    kind, args = _view_kind(name, view), CALLS[name][1]
    G, built = call_args(kind, args)
    if place == "second":
        # The view takes the place of the second graph, and the first graph is the graph plain.
        [i] = [i for i, arg in enumerate(args) if arg is SECOND or arg is SECOND_DISJOINT]
        G, built = built[i], (*built[:i], G, *built[i + 1 :])
    func = _registered(name)
    V = _VIEWS[view](G)

    def call():
        graphs = (V, *built) if place == "first" else (built[0], V, *built[1:])
        try:
            return _comparable(func(*graphs, backend="graphblas"))
        except Exception as exc:
            return f"raised {type(exc).__name__}"

    if primed:
        call()
    _change(G, kind)
    return call()


@pytest.mark.parametrize(
    ("name", "view", "place"),
    _VIEW_PROBES,
    ids=[f"{name}-{view}-{place}" for name, view, place in _VIEW_PROBES],
)
def test_a_view_is_not_answered_from_a_conversion_made_before_its_graph_changed(name, view, place):
    primed = _answer_on_a_view(name, view, place, primed=True)
    fresh = _answer_on_a_view(name, view, place, primed=False)
    assert primed == fresh, f"{name} on a {view} answered from before its graph changed"


_KEEP_PROBES = [(name, view) for name in sorted(dispatcher_functions()) for view in [None, *_VIEWS]]


@pytest.mark.parametrize(
    ("name", "view"), _KEEP_PROBES, ids=[f"{name}-{view}" for name, view in _KEEP_PROBES]
)
def test_a_current_conversion_is_read_again(name, view):
    """Dropping only what may be stale keeps the cache's point: one conversion per graph."""
    kind = CALLS[name][0] if view is None else _view_kind(name, view)
    G, built = call_args(kind, CALLS[name][1])
    V = G if view is None else _VIEWS[view](G)
    func = _registered(name)

    def converted():
        try:
            func(V, *built, backend="graphblas")
        except Exception:
            pass
        return dict(V.__networkx_cache__.get("backends", {}).get("graphblas", {}))

    first = converted()
    again = converted()
    assert again.keys() == first.keys()
    assert all(again[key] is first[key] for key in first)


@pytest.mark.parametrize("value", [FAILED_TO_CONVERT, None, 0, [], {}, object()])
@pytest.mark.parametrize("directed", [False, True])
def test_a_cached_value_that_is_not_a_graph_is_left_alone(value, directed):
    """NetworkX's mark of a failed conversion, or anything a user put there: none is read."""
    G = nx.path_graph(3, create_using=nx.DiGraph if directed else nx.Graph)
    nx.number_of_isolates(G, backend="graphblas")  # a current conversion, which is kept
    converted = G.__networkx_cache__["backends"]["graphblas"]
    [current] = converted.values()
    converted[frozenset({("mine", 1)}), False] = value
    assert Dispatcher.can_run("number_of_isolates", (G,), {}) is True
    assert list(converted.values()) == [current, value]


def test_every_graph_argument_is_found_in_a_list_of_graphs_too():
    G, H = nx.path_graph(3), nx.path_graph(4)
    V = G.subgraph([0, 1])
    assert _networkx_graph_arguments("union_all", ([G, V],), {}) == [G, V]
    assert _networkx_graph_arguments("union_all", (), {"graphs": (H,)}) == [H]
    assert _networkx_graph_arguments("compose", (V,), {"H": H}) == [V, H]
    # A backend graph has no NetworkX cache to drop from.
    assert _networkx_graph_arguments("compose", (DiGraph.from_networkx(G), H), {}) == [H]
