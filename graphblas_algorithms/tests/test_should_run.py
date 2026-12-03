"""`should_run`, and what its rules read from a NetworkX graph's `__networkx_cache__`.

NetworkX asks `should_run` only where it would convert a NetworkX graph for a call that names
no backend. A backend graph is served as it is and `backend="graphblas"` is served whatever
`should_run` says, so a rule there moves only the automatic call to NetworkX.
"""

import warnings

import networkx as nx
import pytest
from networkx.utils import backends
from networkx.utils.backends import _registered_algorithms

from graphblas_algorithms.classes import Graph
from graphblas_algorithms.interface import Dispatcher, _bound_args, _rebuild_refusal
from graphblas_algorithms.nxapi._cache import has_reusable_conversion, remembered
from graphblas_algorithms.tests._dispatched import CALLS, call_args, dispatcher_functions


@pytest.fixture(autouse=True)
def _quiet_cache_warning():
    """NetworkX warns whenever a cached conversion is used, and using one is the point here."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Note: conversions to backend graphs are saved to cache"
        )
        yield


@pytest.fixture
def calls(monkeypatch):
    """The names `should_run` is asked about and the graphs converted, in order."""
    seen = {"should_run": [], "converted": []}
    should_run = Dispatcher.should_run
    convert_from_nx = Dispatcher.convert_from_nx

    def asked(name, args, kwargs):
        seen["should_run"].append(name)
        return should_run(name, args, kwargs)

    def converted(graph, *args, **kwargs):
        seen["converted"].append(graph)
        return convert_from_nx(graph, *args, **kwargs)

    monkeypatch.setattr(Dispatcher, "should_run", staticmethod(asked))
    monkeypatch.setattr(Dispatcher, "convert_from_nx", staticmethod(converted))
    return seen


@pytest.fixture
def rule(monkeypatch):
    """A rule on `bellman_ford_path_length`: graphs whose weights differ go to NetworkX.

    It reads the fact through `remembered`, as a rule should; the list holds each read.
    """
    reads = []

    def weights_differ(G):
        reads.append(G)
        return len({data.get("weight", 1) for *_edge, data in G.edges(data=True)}) > 1

    def hook(bound):
        if remembered(bound["G"], "test: weights differ", weights_differ):
            return "the weights differ"
        return None

    monkeypatch.setattr(Dispatcher.bellman_ford_path_length, "_should_run", hook, raising=False)
    return reads


def ring():
    """A 5-cycle of weight 1.0: from 0 to 2 is 2.0 through 1, and 3.0 the other way."""
    G = nx.cycle_graph(5)
    nx.set_edge_attributes(G, 1.0, "weight")
    return G


def bellman_ford(G, **kwargs):
    return nx.bellman_ford_path_length(G, 0, 2, **kwargs)


def test_should_run_is_asked_only_on_the_automatic_path(calls, backend_priority):
    G = ring()
    native = Graph.from_networkx(G, weight="weight")
    assert bellman_ford(native) == 2.0
    assert calls == {"should_run": [], "converted": []}
    assert bellman_ford(G, backend="graphblas") == 2.0
    assert calls == {"should_run": [], "converted": [G]}
    H = ring()
    with backend_priority("algos"):
        assert bellman_ford(H) == 2.0
    assert calls == {"should_run": ["bellman_ford_path_length"], "converted": [G, H]}


def test_a_declining_rule_moves_only_the_automatic_call(calls, backend_priority, monkeypatch):
    def hook(bound):
        return "declined by the hook"

    monkeypatch.setattr(Dispatcher.bellman_ford_path_length, "_should_run", hook, raising=False)
    G = ring()
    with backend_priority("algos"):
        assert bellman_ford(G) == 2.0
    assert calls == {"should_run": ["bellman_ford_path_length"], "converted": []}
    assert bellman_ford(G, backend="graphblas") == 2.0
    assert bellman_ford(Graph.from_networkx(G, weight="weight")) == 2.0
    assert calls == {"should_run": ["bellman_ford_path_length"], "converted": [G]}


def test_a_hook_gets_the_arguments_by_name_with_defaults(monkeypatch):
    seen = []

    def hook(bound):
        seen.append(dict(bound))
        return "declined by the hook" if bound["nodes"] is None else None

    monkeypatch.setattr(Dispatcher.triangles, "_should_run", hook, raising=False)
    G = nx.path_graph(3)
    assert Dispatcher.should_run("triangles", (G, [0]), {}) is True
    assert Dispatcher.should_run("triangles", (G,), {}) == "declined by the hook"
    # A keyword NetworkX does not declare, this backend's `chunksize`, is left out of the binding.
    assert Dispatcher.should_run("triangles", (G,), {"chunksize": 2}) == "declined by the hook"
    assert seen == [{"G": G, "nodes": [0]}, {"G": G, "nodes": None}, {"G": G, "nodes": None}]
    # Arguments that do not bind are NetworkX's to refuse; no rule acts on a guess.
    assert Dispatcher.should_run("triangles", (G, None, None), {}) is True
    assert len(seen) == 3


def test_a_name_without_a_rule_is_served():
    assert Dispatcher.should_run("triangles", (nx.path_graph(3),), {}) is True
    assert Dispatcher.should_run("no_such_name", (nx.path_graph(3),), {}) is True


def test_the_rule_reads_the_graph_once_per_version(rule, calls, backend_priority):
    G = ring()
    with backend_priority("algos"):
        assert bellman_ford(G) == 2.0
        assert bellman_ford(G) == 2.0
        assert rule == [G]
        G.add_edge(0, 1, weight=5.0)  # NetworkX empties the cache: a new version
        assert bellman_ford(G) == 3.0
    assert rule == [G, G]
    assert calls["converted"] == [G]  # the second call reused it, the third went to NetworkX


def test_remembered_keeps_a_value_until_networkx_empties_the_cache():
    G = ring()
    reads = []

    def count(graph):
        reads.append(graph)
        return len(reads)

    assert remembered(G, "count", count) == 1
    assert remembered(G, "count", count) == 1
    assert remembered(G, "another", count) == 2
    G.__networkx_cache__.clear()
    assert remembered(G, "count", count) == 3
    G.add_node(9)
    assert remembered(G, "count", count) == 4
    assert remembered(G, "count", count) == 4


def test_remembered_keeps_nothing_without_a_cache():
    reads = []
    G = ring()
    G.__networkx_cache__ = None
    assert remembered(G, "count", lambda g: reads.append(g) or len(reads)) == 1
    assert remembered(G, "count", lambda g: reads.append(g) or len(reads)) == 2
    del G.__networkx_cache__
    assert remembered(G, "count", lambda g: reads.append(g) or len(reads)) == 3


def test_a_view_is_read_afresh_since_networkx_keeps_its_cache_when_its_graph_changes():
    G = ring()
    V = G.subgraph([0, 1, 2])
    assert remembered(V, "edges", nx.number_of_edges) == 2
    G.add_edge(0, 2)
    assert V.__networkx_cache__ is not None
    assert remembered(V, "edges", nx.number_of_edges) == 3
    assert "graphblas_facts" not in V.__networkx_cache__


def test_remembered_keeps_nothing_in_networkx_s_test_mode(monkeypatch):
    """That mode converts afresh for each call, so its tests may edit data in place between them."""
    monkeypatch.setattr(backends._dispatchable, "_is_testing", True)
    G = ring()
    reads = []
    assert remembered(G, "count", lambda g: reads.append(g) or len(reads)) == 1
    assert remembered(G, "count", lambda g: reads.append(g) or len(reads)) == 2
    assert "graphblas_facts" not in G.__networkx_cache__
    assert _rebuild_refusal(G, True) is None
    G[0][1]["colour"] = "red"  # in place, with no clearing
    assert isinstance(_rebuild_refusal(G, True), str)


def test_a_rule_is_read_afresh_while_networkx_caches_no_conversions(
    rule, calls, backend_priority, monkeypatch
):
    monkeypatch.setattr(nx.config, "cache_converted_graphs", False)
    G = ring()
    with backend_priority("algos"):
        assert bellman_ford(G) == 2.0
        assert bellman_ford(G) == 2.0
        assert calls["converted"] == [G, G]
        G[0][1]["weight"] = 5.0  # in place, which needs no clearing with caching off
        assert bellman_ford(G) == bellman_ford(G, backend="networkx") == 3.0
    assert rule == [G, G, G]
    assert calls["converted"] == [G, G]  # NetworkX answered the third
    assert "graphblas_facts" not in G.__networkx_cache__


def test_a_rule_follows_an_in_place_edit_once_the_cache_is_cleared(rule, calls, backend_priority):
    G = ring()
    with backend_priority("algos"):
        assert bellman_ford(G) == 2.0
        G[0][1]["weight"] = 5.0  # in place: one weight now differs
        G.__networkx_cache__.clear()  # as NetworkX asks after an edit in place
        assert bellman_ford(G) == bellman_ford(G, backend="networkx") == 3.0
        assert rule == [G, G]
        assert calls["converted"] == [G]  # NetworkX answered the second
    assert bellman_ford(G, backend="graphblas") == 3.0  # converted afresh, after the edit
    assert calls["converted"] == [G, G]
    assert calls["should_run"] == ["bellman_ford_path_length"] * 2


def test_a_view_s_rebuild_verdict_follows_its_graph(backend_priority):
    """NetworkX keeps a view's cache, conversions included, when the graph under it changes."""
    G = ring()
    V = G.subgraph([0, 1, 2])
    with backend_priority("generators"):
        nx.k_truss(V, 2)  # converts V, and keeps the conversion in V's cache
    G.add_edge(0, 1, weight=1.0, colour="red")
    assert isinstance(Dispatcher.can_run("k_truss", (V, 2), {}), str)
    with backend_priority("generators"):
        got = nx.k_truss(V, 2)
    assert isinstance(got, nx.Graph)  # NetworkX's answer, which keeps the colour
    assert sorted(got.edges(data=True)) == sorted(nx.k_truss(V, 2).edges(data=True))


def test_the_rebuild_verdict_is_kept_for_each_way_of_asking():
    """A name that asks for every edge attribute may carry one; one that asks for none cannot.

    NetworkX before 3.7 asks for none on `reverse`, and for all on `k_truss`.
    """
    G = nx.Graph([(0, 1, {"cost": 2.0}), (1, 2, {"cost": 3.0})])
    assert _rebuild_refusal(G, True) is None
    assert isinstance(_rebuild_refusal(G, False), str)
    assert _rebuild_refusal(G, True) is None


# Calls that make NetworkX convert `G` and look it up in the cache: before the call, nothing,
# or one of these conversions.
_PRIMERS = {
    "nothing": None,
    "weight": lambda G: nx.adjacency_matrix(G, backend="graphblas"),
    "no data": lambda G: nx.adjacency_matrix(G, weight=None, backend="graphblas"),
    "another attribute": lambda G: nx.adjacency_matrix(G, weight="other", backend="graphblas"),
    "the call itself": "the call itself",
}
_VARIANTS = ({}, {"weight": None}, {"weight": "cost"})


@pytest.fixture
def lookups(monkeypatch):
    """What NetworkX's own cache search returns, call by call."""
    found = []
    search = backends._get_from_cache

    def recorded(cache, key, **kwargs):
        rv = search(cache, key, **kwargs)
        found.append(rv[1])
        return rv

    monkeypatch.setattr(backends, "_get_from_cache", recorded)
    return found


@pytest.mark.parametrize("name", sorted(dispatcher_functions()))
def test_has_reusable_conversion_says_what_networkx_then_does(name, lookups):
    kind, args = CALLS[name]
    func = _registered_algorithms[name]
    graph_name = next(iter(func.graphs))
    parameters = func.__wrapped__.__signature__.parameters
    for kwargs in _VARIANTS:
        if kwargs and "weight" not in parameters:
            continue
        for primer in _PRIMERS.values():
            G, built = call_args(kind, args)
            try:
                if primer == "the call itself":
                    func(G, *built, backend="graphblas", **kwargs)
                elif primer is not None:
                    primer(G)
            except Exception:
                pass
            said = has_reusable_conversion(name, _bound_args(name, (G, *built), kwargs), graph_name)
            lookups.clear()
            try:
                func(G, *built, backend="graphblas", **kwargs)
            except Exception:
                pass
            # NetworkX converts the graphs in order, so its first search is for this graph.
            reused = bool(lookups) and lookups[0] is not None and not isinstance(lookups[0], str)
            assert said == reused, (kwargs, primer)


def test_no_conversion_is_reusable_while_networkx_caches_none(monkeypatch, calls):
    G = ring()
    nx.adjacency_matrix(G, backend="graphblas")
    bound = _bound_args("adjacency_matrix", (G,), {})
    assert has_reusable_conversion("adjacency_matrix", bound)
    monkeypatch.setattr(nx.config, "cache_converted_graphs", False)
    assert not has_reusable_conversion("adjacency_matrix", bound)
    nx.adjacency_matrix(G, backend="graphblas")
    assert calls["converted"] == [G, G]  # the cached one was there, and NetworkX did not use it


def test_no_conversion_is_reusable_in_networkx_s_test_mode(monkeypatch):
    """Its test mode converts afresh for every call that names no backend."""
    G = ring()
    nx.adjacency_matrix(G, backend="graphblas")
    bound = _bound_args("adjacency_matrix", (G,), {})
    assert has_reusable_conversion("adjacency_matrix", bound)
    monkeypatch.setattr(backends._dispatchable, "_is_testing", True)
    assert not has_reusable_conversion("adjacency_matrix", bound)


def directed_ring():
    G = nx.cycle_graph(5, create_using=nx.DiGraph)
    nx.set_edge_attributes(G, 1.0, "weight")
    return G


# Each kind of view NetworkX makes: a subgraph filters its graph's nodes and edges, and the other
# two read its adjacency in another direction or as another class. None has its cache emptied
# with its graph's.
_VIEWS = {
    "subgraph": (ring, lambda G: G.subgraph([0, 1, 2])),
    "reverse": (directed_ring, lambda G: G.reverse(copy=False)),
    "to_undirected": (directed_ring, lambda G: G.to_undirected(as_view=True)),
}


@pytest.mark.parametrize("kind", sorted(_VIEWS))
def test_a_view_s_conversion_is_not_reusable_since_networkx_keeps_it_when_its_graph_changes(kind):
    make, view = _VIEWS[kind]
    G = make()
    V = view(G)
    for graph in (G, V):
        nx.adjacency_matrix(graph, backend="graphblas")
    assert V.__networkx_cache__["backends"]["graphblas"]
    bound = _bound_args("adjacency_matrix", (G,), {})
    assert has_reusable_conversion("adjacency_matrix", bound)
    assert not has_reusable_conversion("adjacency_matrix", {**bound, "G": V})
    G.add_edge(0, 2)  # NetworkX empties G's cache, and keeps V's
    assert V.__networkx_cache__["backends"]["graphblas"]
    assert not has_reusable_conversion("adjacency_matrix", {**bound, "G": V})


def test_a_failed_conversion_is_not_reusable_and_the_search_leaves_the_cache_alone():
    G = nx.Graph([(0, 1, {"weight": "heavy"}), (1, 2, {"weight": "light"})])
    with pytest.raises(NotImplementedError):
        nx.adjacency_matrix(G, backend="graphblas")
    converted = G.__networkx_cache__["backends"]["graphblas"]
    before = dict(converted)
    # NetworkX's search would note the failure under this name's key too (it carries all data).
    for name, args in [("k_truss", (G, 2)), ("adjacency_matrix", (G,))]:
        assert not has_reusable_conversion(name, _bound_args(name, args, {}))
    assert converted == before


def test_a_backend_graph_or_an_unknown_name_has_no_reusable_conversion():
    G = ring()
    nx.adjacency_matrix(G, backend="graphblas")
    native = Graph.from_networkx(G, weight="weight")
    assert not has_reusable_conversion("adjacency_matrix", {"G": native, "weight": "weight"})
    assert not has_reusable_conversion("no_such_name", {"G": G})
    assert not has_reusable_conversion("adjacency_matrix", {"G": None, "weight": "weight"})


# NetworkX's private names that `has_reusable_conversion` and `remembered` read, each removed or
# changed in shape as a later NetworkX might.
_CHANGED_PRIVATES = {
    "registry": (backends, "_registered_algorithms", None),
    "search": (backends, "_get_from_cache", None),
    "search's shape": (backends, "_get_from_cache", lambda cache, key: None),
    "key": (backends, "_get_cache_key", None),
    "failure marker": (backends, "FAILED_TO_CONVERT", None),
    "test mode": (backends._dispatchable, "_is_testing", None),
    "conversion code": (backends._dispatchable, "_convert_arguments", None),
    "conversion code's shape": (backends._dispatchable, "_convert_arguments", lambda self: None),
}


@pytest.mark.parametrize("change", sorted(_CHANGED_PRIVATES))
def test_a_changed_private_name_gives_the_answers_that_claim_nothing(change, monkeypatch):
    G, H = ring(), ring()  # before the change, which NetworkX's own dispatch may need
    nx.adjacency_matrix(G, backend="graphblas")
    bound = _bound_args("adjacency_matrix", (G,), {})
    assert has_reusable_conversion("adjacency_matrix", bound)
    owner, attr, replacement = _CHANGED_PRIVATES[change]
    if replacement is None:
        monkeypatch.delattr(owner, attr)
    else:
        monkeypatch.setattr(owner, attr, replacement)
    assert not has_reusable_conversion("adjacency_matrix", bound)
    reads = []
    remembered(H, "count", lambda g: reads.append(g) or len(reads))
    remembered(H, "count", lambda g: reads.append(g) or len(reads))
    assert len(reads) == (2 if change == "test mode" else 1)
