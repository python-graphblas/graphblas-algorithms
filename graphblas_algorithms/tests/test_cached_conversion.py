"""A call reads a graph's values only when its `weight` names the attribute they came from.

NetworkX caches its conversions on the graph and serves one to a later call that asks for
less: a call asking for no edge data gets any cached conversion, and a call asking for
`weight` gets one that preserved every attribute, whatever that attribute was. So an answer
must not depend on what an earlier call on the same graph converted. The differential below
covers every dispatched name, since `square_clustering` has no `weight` parameter for a rule
over a wrapper's arguments to read.
"""

import inspect
import math
import random

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, dtypes

from graphblas_algorithms.classes import DiGraph, Graph
from graphblas_algorithms.classes._values import drop_unrequested_values
from graphblas_algorithms.classes.digraph import to_directed_graph, to_graph, to_undirected_graph
from graphblas_algorithms.interface import _READ_LESS, Dispatcher
from graphblas_algorithms.nxapi._utils import convert_only
from graphblas_algorithms.nxapi.cluster import average_clustering as nxapi_average_clustering
from graphblas_algorithms.nxapi.link_analysis import pagerank as nxapi_pagerank
from graphblas_algorithms.tests._approx import Unordered, approx, outcome
from graphblas_algorithms.tests._dispatched import (
    CALLS,
    call_args,
    dispatcher_functions,
    make_graph,
)

# `edge_boundary` says "no edge data" with `data`, not with `weight`.
_NO_DATA_ARGS = {"edge_boundary": ([0, 1], [2, 3], False)}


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
        if value.ndim == 1 and value.dtype.kind == "c":
            return str(value.dtype), Unordered(value)  # eigenvalues, in no set order
        return str(value.dtype), value.tolist()
    if type(value).__module__.startswith("scipy.sparse"):
        return str(value.dtype), value.toarray().tolist()
    if hasattr(value, "items") and not isinstance(value, str):
        return {key: _comparable(val, depth + 1) for key, val in value.items()}
    if isinstance(value, float) and math.isnan(value):
        return "float", "nan"  # nan is not equal to itself, so compare it by name
    if isinstance(value, str | bytes) or not hasattr(value, "__iter__"):
        return type(value).__name__, value
    return [_comparable(item, depth + 1) for item in value]


def _answer(name, kind, args, kwargs, *, primed):
    """What a caller sees, on a fresh graph or on one an earlier weighted call converted."""
    G, built = call_args(kind, args)
    if primed:
        for graph in G if isinstance(G, list) else [G]:
            nx.adjacency_matrix(graph, backend="graphblas")  # caches a weighted conversion
    if "seed" in inspect.signature(_registered(name).orig_func).parameters:
        kwargs = kwargs | {"seed": random.Random(0)}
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
    why = f"{name} answered differently after a weighted call on the same graph"
    assert primed == approx(fresh), why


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
    got = nx.square_clustering(G, backend="graphblas")
    assert all(0 <= value <= 1 for value in got.values()), got
    assert got == approx(expected)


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
    assert got == approx(expected, rel=1e-8)


# `descendants_at_distance` takes a number, and the others leave weighted graphs to NetworkX.
_READ_NO_ATTRIBUTE = {
    "descendants_at_distance",
    "global_reaching_centrality",
    "local_reaching_centrality",
    "newman_betweenness_centrality",
}
_NAMES_AN_ATTRIBUTE = [
    (name, parameter)
    for name in sorted(dispatcher_functions())
    for parameter in inspect.signature(_registered(name).orig_func).parameters
    if parameter in {"weight", "distance", "capacity"} and name not in _READ_NO_ATTRIBUTE
]
_GIVEN_TOO = {
    "eigenvector_centrality": {"max_iter": 1000},
    "katz_centrality": {"alpha": 0.001},
    "number_of_spanning_trees": {"root": 0},
}


# On the graphs of `CALLS` the answers of these are the same for all positive weights
_ON_A_RING = {"fast_label_propagation_communities", "local_bridges"}
_ON_NEGATIVE_WEIGHTS = {"is_negatively_weighted", "negative_edge_cycle"}


def _without_ties():
    G = nx.Graph()
    G.add_nodes_from(range(6))  # the order of the nodes decides which edge gets which weight
    G.add_edges_from([(0, 1), (0, 4), (0, 5), (1, 2), (2, 5), (3, 5)])
    return G, ()


# On the graphs of `CALLS` these have ties to break, and each may break them either way: in an
# eigenvector, or between two paths or centers as near. Here nothing ties, weighted or not.
_WITHOUT_TIES = {
    "spectral_bisection": _without_ties,
    "spectral_ordering": _without_ties,
    "steiner_tree": lambda: (nx.cycle_graph(5), ([0, 2],)),
    "voronoi_cells": lambda: (nx.cycle_graph(8), ([0, 3],)),
}


def _without_the_name(answer):
    """Some answers have edges with their data, and so with the name of the attribute."""
    if isinstance(answer, dict):
        return {
            "cost" if key == "weight" else key: _without_the_name(val)
            for key, val in answer.items()
        }
    if isinstance(answer, list | tuple):
        return type(answer)(map(_without_the_name, answer))
    return answer


def _told_to_read(attribute, name, parameter, cls, *, has):
    """What `name` says of a `cls` if `parameter` names `attribute`, and the edges have `has`."""
    G, args = call_args(*CALLS[name])
    if name in _ON_A_RING:
        G = nx.cycle_graph(9)
    elif name in _WITHOUT_TIES:
        G, args = _WITHOUT_TIES[name]()
    parameters = list(inspect.signature(_registered(name).orig_func).parameters)
    args = [G, *args[: parameters.index(parameter) - 1]]  # a few of `CALLS` give it by position
    sign = -1 if name in _ON_NEGATIVE_WEIGHTS else 1
    for k, H in enumerate(args):
        if isinstance(H, nx.Graph):
            args[k] = H = cls(H)
            H.add_edges_from([(min(H), node) for node in list(nx.isolates(H))])
            for i, (*_, data) in enumerate(H.edges(data=True)):
                data.clear()
                data[has] = sign * 2.0 ** ((2 * i + 2) % 7)
    kwargs = {parameter: attribute} | _GIVEN_TOO.get(name, {})
    if "seed" in parameters:
        kwargs["seed"] = random.Random(0)
    return _without_the_name(_comparable(_registered(name)(*args, **kwargs, backend="graphblas")))


@pytest.mark.parametrize(("name", "parameter"), _NAMES_AN_ATTRIBUTE)
def test_a_call_reads_the_attribute_it_names(name, parameter):
    """The same numbers give the same answer, called `weight` or not, and another if not read."""
    for cls in (nx.Graph, nx.DiGraph):
        try:
            expected = _told_to_read("weight", name, parameter, cls, has="weight")
        except (NotImplementedError, nx.NetworkXNotImplemented, nx.NetworkXError):
            assert cls is not type(make_graph(CALLS[name][0]))  # it may refuse the other kind
            continue
        assert _told_to_read("cost", name, parameter, cls, has="cost") == approx(expected)
        unread = outcome(_told_to_read, "absent", name, parameter, cls, has="cost")
        assert unread != approx(expected)


@pytest.mark.parametrize(
    "view",
    [nx.subgraph_view, lambda G: G.subgraph([0, 1, 2]), lambda G: G.reverse(copy=False)],
    ids=["subgraph_view", "subgraph", "reverse"],
)
def test_a_view_is_converted_again_after_the_graph_under_it_changes(view):
    G = nx.DiGraph([(0, 1), (1, 2)])
    V = view(G)
    assert nx.overall_reciprocity(V, backend="graphblas") == 0
    G.add_edge(1, 0)
    assert nx.overall_reciprocity(V, backend="graphblas") == pytest.approx(2 / 3)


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
    """The `nxapi` functions that convert with a helper, and the names of those passing `PRESERVE`.

    Read from the source, since a runtime probe would have to guess each wrapper's arguments.
    A local bound to the sentinel counts as the sentinel.
    """
    import ast
    import pathlib
    import sys

    import graphblas_algorithms.nxapi as nxapi_pkg

    helpers = {convert_only, to_graph, to_undirected_graph, to_directed_graph}
    helpers |= set(dispatcher_functions().values())  # which convert, too
    converting, preserving = set(), set()
    root = pathlib.Path(nxapi_pkg.__file__).parent
    for path in sorted(root.rglob("*.py")):
        if "tests" in path.parts or path.stem == "__init__":
            continue
        # What a name stands for: two modules can have a `degree_centrality`, or a `reverse`
        module = ".".join([nxapi_pkg.__name__, *path.relative_to(root).with_suffix("").parts])
        names = vars(sys.modules[module])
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
                if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
                    continue
                if names.get(call.func.id) not in helpers:
                    continue
                converting.add(names.get(node.name))
                for keyword in call.keywords:
                    if keyword.arg == "weight" and any(
                        isinstance(inner, ast.Name) and inner.id in sentinel
                        for inner in ast.walk(keyword.value)
                    ):
                        preserving.add(node.name)
    return converting, preserving


def test_every_dispatched_wrapper_converts_through_one_of_the_helpers():
    """The invariant binds at the helpers, so a wrapper that skips them escapes it."""
    converting, _ = _helper_calls()
    only_nodes = {"get_node_attributes", "remove_node_attributes", "set_node_attributes"}
    escapes = sorted(
        name
        for name, func in dispatcher_functions().items()
        if func not in converting and name not in only_nodes | {"is_weighted"}
    )
    assert not escapes, f"dispatched wrappers that convert without a helper: {escapes}"


def test_the_preserve_set_is_the_one_networkx_asks_for():
    """Which wrappers keep the stored values is NetworkX's declaration.

    `preserve_edge_attrs` True means "carry every edge attribute", unless the name has a
    `weight` parameter for the caller to say which; a string names the parameter that decides
    (`edge_boundary`'s `data`). The dict form is a request for `weight` by name (`hits`,
    `tournament_matrix`). `reverse` and `moral_graph` are added: their results keep the edge
    data, which NetworkX declares for `reverse` only from 3.7 and not for `moral_graph`. The
    names of spanning and Steiner trees are added too: they pick edges by `weight`, and give each
    with all its data. `get_edge_attributes` asks which attribute the edges hold. `_READ_LESS` are
    the names for which NetworkX declares more than they read.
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
    spanning = {f"{m}imum_spanning_{kind}" for m in ("max", "min") for kind in ("edges", "tree")}
    spanning |= {f"{name}_mst_edges" for name in ("boruvka", "kruskal", "prim")}
    kept = {"cartesian_product", "lexicographic_product"}  # for graphs of this backend
    added = {"get_edge_attributes", "moral_graph", "reverse", "steiner_tree"} | spanning | kept
    assert _helper_calls()[1] == (declared | added) - _READ_LESS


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


def test_the_structural_twin_has_the_data_the_graph_has_now():
    G = Graph.from_networkx(cost_graph(), weight="cost")
    drop_unrequested_values(G, None)
    G.graph["name"] = "changed"
    nx.set_node_attributes(G, 5, "size")
    twin = drop_unrequested_values(G, None)
    assert twin.graph == {"name": "changed"}
    assert twin.nodes[0] == {"size": 5}
    G.graph = {"name": "another"}
    assert drop_unrequested_values(G, None).name == "another"


_VALUED_EDGES = [(0, 1, 5.0), (1, 2, 1.0), (2, 0, 1.0), (0, 2, 9.0)]


def _valued_matrix():
    rows, columns, values = zip(*_VALUED_EDGES, strict=True)
    return Matrix.from_coo(rows, columns, values, nrows=3, ncols=3)


def _valued_nx_graph():
    G = nx.DiGraph()
    G.add_weighted_edges_from(_VALUED_EDGES)
    return G


@pytest.mark.parametrize("weight", [None, "weight", "cost"])
def test_a_matrix_holds_the_weight_attribute(weight):
    expected = nx.pagerank(_valued_nx_graph(), weight=weight)
    got = nxapi_pagerank(DiGraph(_valued_matrix()), weight=weight)
    assert got == pytest.approx(expected)


@pytest.mark.parametrize("weight", [None, "weight", "cost"])
def test_a_matrix_may_hold_another_attribute_or_only_structure(weight):
    G = nx.DiGraph()
    G.add_weighted_edges_from(_VALUED_EDGES, weight="cost")
    got = nx.pagerank(DiGraph(_valued_matrix(), weight="cost"), weight=weight)
    assert got == pytest.approx(nx.pagerank(G, weight=weight))
    got = nx.pagerank(DiGraph(_valued_matrix(), weight=None), weight=weight)
    assert got == pytest.approx(nx.pagerank(G, weight=None))


def test_bool_weights_count_as_zero_and_one():
    G = nx.Graph([(0, 1, {"weight": True}), (1, 2, {"weight": True}), (0, 2, {"weight": False})])
    A = Matrix.from_coo([0, 1, 1, 2, 0, 2], [1, 0, 2, 1, 2, 0], [True] * 4 + [False] * 2)
    for H in (Graph.from_networkx(G, weight="weight"), Graph(A, weight="weight")):
        assert nx.pagerank(H) == pytest.approx(nx.pagerank(G))
        assert nx.volume(H, [0, 1], "weight") == nx.volume(G, [0, 1], "weight") == 3
        assert drop_unrequested_values(H, "weight")._A[0, 2].new() == 0
        laplacian = nx.laplacian_matrix(H).toarray()
        assert (laplacian == nx.laplacian_matrix(G).toarray().astype(int)).all()


def test_a_bool_matrix_is_unweighted_unless_weight_names_it():
    A = Matrix.from_coo([0, 1, 1, 2, 0, 2], [1, 0, 2, 1, 2, 0], [True] * 4 + [False] * 2)
    G = Graph(A)
    assert nx.pagerank(G) == pytest.approx(nx.pagerank(nx.complete_graph(3)))
    assert all(not data for _u, _v, data in G.to_networkx().edges(data=True))
    # so it goes together with an unweighted conversion
    other = Graph.from_networkx(nx.Graph([("a", "b")]))
    assert nx.union(G, other)._A.nvals == nx.compose(G, other)._A.nvals == 8
    assert nx.full_join(G, other)._A.nvals == 20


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
    real = weighted.walk

    def spy(*args, **kwargs):
        seen.extend(args[1])
        return real(*args, **kwargs)

    monkeypatch.setattr(weighted, "walk", spy)
    return seen


def test_an_unweighted_graph_with_a_self_loop_takes_the_breadth_first_path(bfs_calls):
    """Every edge weighs one, however the matrix is stored, so the shortcut applies."""
    G = nx.Graph([(0, 1), (1, 2), (2, 3), (1, 1)])
    expected = nx.single_source_bellman_ford_path_length(G, 0)
    got = nx.single_source_bellman_ford_path_length(G, 0, backend="graphblas")
    assert got == expected
    assert bfs_calls == [0]


def test_a_warm_unweighted_call_takes_the_same_path_as_a_cold_one(bfs_calls):
    G = nx.Graph([(0, 1, {"weight": 3.0}), (1, 2, {"weight": 1.0}), (1, 1, {"weight": 2.0})])
    cold = nx.single_source_bellman_ford_path_length(G.copy(), 0, weight=None, backend="graphblas")
    assert bfs_calls == [0]
    nx.adjacency_matrix(G, backend="graphblas")  # caches a weighted conversion on G
    warm = nx.single_source_bellman_ford_path_length(G, 0, weight=None, backend="graphblas")
    assert bfs_calls == [0, 0]
    assert warm == cold == nx.single_source_bellman_ford_path_length(G, 0, weight=None)


def test_distinct_weights_do_not_take_the_breadth_first_path(bfs_calls):
    """The control: the shortcut is only for equal weights."""
    G = nx.Graph([(0, 1, {"weight": 3.0}), (1, 2, {"weight": 1.0}), (0, 2, {"weight": 1.0})])
    got = nx.single_source_bellman_ford_path_length(G, 0, backend="graphblas")
    assert got == nx.single_source_bellman_ford_path_length(G, 0)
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
    assert got == approx(expected, rel=1e-8)


@pytest.mark.parametrize("weighted", ["weight", "cost"])
def test_a_direct_bethe_hessian_call_reads_weight_as_networkx_does(weighted):
    """NetworkX reads the `weight` attribute here without a parameter for it."""
    G = nx.Graph([(0, 1, {weighted: 2.0}), (1, 2, {weighted: 3.0}), (0, 2, {weighted: 0.5})])
    expected = nx.bethe_hessian_matrix(G).toarray()
    got = Dispatcher.bethe_hessian_matrix(Graph.from_networkx(G, weight=weighted)).toarray()
    assert np.allclose(got, expected)
