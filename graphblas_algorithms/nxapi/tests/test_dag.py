"""The DAG names answer with NetworkX's generations as sets, a valid order, and its errors.

The order within a generation, and so the order of `topological_sort`, is this backend's own.
"""

import copy
import pickle

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi
from graphblas_algorithms.algorithms import dag as kernel
from graphblas_algorithms.interface import Dispatcher

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

NAMES = ["topological_generations", "topological_sort", "is_directed_acyclic_graph", "has_cycle"]


def _func(name):
    return nx.dag.has_cycle if name == "has_cycle" else getattr(nx, name)


def _outcome(rv_or_call):
    """What a caller sees: an answer, or what a generator yields, then the error raised, if any."""
    items = []
    try:
        rv = rv_or_call()
        if isinstance(rv, bool | int):
            return rv
        items.extend(rv)  # keeps what came before an error
    except Exception as exc:
        return items, type(exc), str(exc)
    return items


def _dag(n, p, seed, *, shuffled=True):
    """A random DAG; shuffled, its nodes and its edges are added in a random order."""
    rng = np.random.default_rng(seed)
    nodes = rng.permutation(n).tolist() if shuffled else list(range(n))
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    edges = [(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < p]
    if shuffled:
        edges = [edges[i] for i in rng.permutation(len(edges))]
    G.add_edges_from(edges)
    return G


def _split(outcome):
    """The items an outcome yielded, and the error after them: (type, message), or ()."""
    if isinstance(outcome, tuple):
        items, *error = outcome
        return items, tuple(error)
    return outcome, ()


def _assert_topological(order, G):
    """Each node at most once, and each node after every predecessor it has."""
    place = {node: i for i, node in enumerate(order)}
    assert len(place) == len(order)
    assert all(u in place and place[u] < place[v] for u, v in G.edges if v in place)


def _assert_same(name, got, expected, G):
    """Generations equal as sets; a topological order valid over the same nodes; else equal."""
    if name == "topological_generations":
        (items, error), (want, want_error) = _split(got), _split(expected)
        assert error == want_error
        assert [set(generation) for generation in items] == [set(g) for g in want]
    elif name == "topological_sort":
        (items, error), (want, want_error) = _split(got), _split(expected)
        assert error == want_error
        assert len(items) == len(want)
        assert set(items) == set(want)
        _assert_topological(items, G)
    else:
        assert got == expected


def _with(edges, *nodes, before=()):
    def make():
        G = nx.DiGraph()
        G.add_nodes_from(before)
        G.add_edges_from(edges)
        G.add_nodes_from(nodes)
        return G

    return make


SHAPES = {
    "null": _with([]),
    "one node": _with([], 0),
    "one self-loop": _with([(0, 0)]),
    "isolated nodes": _with([], 3, 1, 2),
    "path": lambda: nx.path_graph(7, create_using=nx.DiGraph),
    "path inserted backwards": _with([(i, i + 1) for i in range(6)], before=range(6, -1, -1)),
    "diamond": _with([(0, 1), (0, 2), (1, 3), (2, 3)]),
    "fan in and out": _with([(0, i) for i in range(1, 6)] + [(i, 9) for i in range(1, 6)]),
    "cycle after a tail": _with([(5, 0), (0, 1), (1, 2), (2, 3), (3, 1)], 4),
    "self-loop in the middle": _with([(0, 1), (1, 1), (1, 2), (3, 2)]),
    "a cyclic piece and an acyclic one": _with([(0, 1), (1, 0), (2, 3), (3, 4)]),
    "mixed keys": _with([("a", 1), (1, (2, "b")), ("a", (2, "b")), ((2, "b"), 3.5)], "c"),
    "random": lambda: _dag(60, 0.08, 1),
    "random, sparse": lambda: _dag(80, 0.02, 2),
    "random, dense": lambda: _dag(30, 0.4, 3),
    "random, nodes in order": lambda: _dag(50, 0.1, 4, shuffled=False),
}


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("name", [*NAMES, "dag_longest_path_length"])
def test_answers_as_networkx_does(name, shape):
    make = SHAPES[shape]
    kwargs = {"weight": None} if name == "dag_longest_path_length" else {}
    G = make()
    assert Dispatcher.can_run(name, (G,), kwargs) is True
    expected = _outcome(lambda: _func(name)(make(), **kwargs))
    got = _outcome(lambda: _func(name)(G, backend="graphblas", **kwargs))
    _assert_same(name, got, expected, G)
    # Again on the conversion NetworkX cached on G.
    got = _outcome(lambda: _func(name)(G, backend="graphblas", **kwargs))
    _assert_same(name, got, expected, G)


@pytest.mark.parametrize("few", [0, 3, 10**9])
@pytest.mark.parametrize("seed", range(6))
def test_python_and_graphblas_rounds_agree(monkeypatch, few, seed):
    """`_FEW_EDGES` picks the kind of each round; 0 is GraphBLAS only, 10**9 Python only."""
    monkeypatch.setattr(kernel, "_FEW_EDGES", few)
    G = _dag(120, 0.05 * (seed % 3 + 1), seed)
    expected = list(nx.topological_generations(G))
    got = list(nxapi.topological_generations(ga.DiGraph.from_networkx(G)))
    _assert_same("topological_generations", got, expected, G)
    # These peel without stopping at each generation.
    assert nxapi.dag_longest_path_length(ga.DiGraph.from_networkx(G)) == len(expected) - 1
    G.add_edge(expected[-1][0], expected[0][0])
    assert not nxapi.is_directed_acyclic_graph(ga.DiGraph.from_networkx(G))


def test_a_node_walked_by_both_kinds_of_round(monkeypatch):
    """Node 99 loses one in-edge in a Python round and the other in a GraphBLAS one."""
    monkeypatch.setattr(kernel, "_FEW_EDGES", 3)
    G = nx.DiGraph([(i, 10) for i in range(10)])
    G.add_edges_from([(10, 11), (10, 99)])  # two edges: a Python round
    G.add_edges_from((11, j) for j in range(12, 40))  # 28 edges: back to GraphBLAS
    G.add_edge(12, 99)
    expected = list(nx.topological_generations(G))
    got = list(nxapi.topological_generations(ga.DiGraph.from_networkx(G)))
    _assert_same("topological_generations", got, expected, G)
    assert expected[-1] == [99]
    assert nxapi.dag_longest_path_length(ga.DiGraph.from_networkx(G)) == len(expected) - 1


def test_a_wide_generation_after_a_narrow_one_goes_back_to_graphblas(monkeypatch):
    """Rounds of the graph above by kind, stepping and running: the wide one is GraphBLAS."""
    monkeypatch.setattr(kernel, "_FEW_EDGES", 3)
    G = nx.DiGraph([(i, 10) for i in range(10)])
    G.add_edges_from([(10, 11), (10, 99)])
    G.add_edges_from((11, j) for j in range(12, 40))
    G.add_edge(12, 99)
    kinds = []
    for name, kind in [("_graphblas_round", "graphblas"), ("_python_round", "python")]:
        method = getattr(kernel.Generations, name)
        monkeypatch.setattr(
            kernel.Generations,
            name,
            lambda self, this, m=method, k=kind: kinds.append(k) or m(self, this),
        )
    list(kernel.Generations(ga.DiGraph.from_networkx(G)))
    # Generations [0..9], [10], [11], [12..39] and [99]: out-edges 10, 2, 28, 1 and 0.
    assert kinds == ["graphblas", "python", "graphblas", "python", "python"]
    kinds.clear()
    kernel.Generations(ga.DiGraph.from_networkx(G)).run()  # its tight loop is not counted
    assert kinds == ["graphblas", "python", "graphblas", "python"]


@pytest.mark.parametrize("few", [0, 10**9])
def test_a_backend_graph_answers_as_its_networkx_graph(monkeypatch, few):
    """Ids that do not follow node order."""
    monkeypatch.setattr(kernel, "_FEW_EDGES", few)
    D = _dag(40, 0.1, 5)
    A = ga.DiGraph.from_networkx(D)._A
    rng = np.random.default_rng(5)
    keys = [f"k{i}" for i in rng.permutation(40).tolist()]
    key_to_id = {key: i for i, key in sorted(enumerate(keys), key=lambda pair: pair[1])}
    G = ga.DiGraph(A, key_to_id=key_to_id)
    H = G.to_networkx()
    for name in ["topological_generations", "topological_sort"]:
        _assert_same(name, list(getattr(nx, name)(G)), list(getattr(nx, name)(H)), H)


class _Plain(nx.DiGraph):
    pass


class _OwnIteration(nx.DiGraph):
    """Its nodes iterate backward; it reads its edges as NetworkX's DiGraph does."""

    def __iter__(self):
        return reversed(list(self._node))


# The methods NetworkX's loop may read edges through: a class with its own is declined.
EDGE_READERS = ["neighbors", "successors", "predecessors", "in_degree", "adjacency", "__getitem__"]


def _own(attr):
    """A DiGraph class that defines `attr` itself, doing what NetworkX's does."""
    base = getattr(nx.DiGraph, attr)
    if attr == "in_degree":
        own = property(base.func)
    else:

        def own(self, *args, **kwargs):
            return base(self, *args, **kwargs)

    return type(f"_Own{attr.strip('_').title()}", (nx.DiGraph,), {attr: own})


class _HidesAnEdge(nx.DiGraph):
    """Its neighbors leave out the edge 0 -> 1, so NetworkX walks a graph without it."""

    def neighbors(self, n):
        return (v for v in self._succ[n] if (n, v) != (0, 1))


def _subclassed(cls):
    def make():
        G = cls()
        G.add_nodes_from(range(4))
        G.add_edges_from([(0, 2), (0, 1), (1, 3), (2, 3)])
        return G

    return make


# DAGs whose successors, or whose nodes, do not come in the order a converted graph holds.
ANY_ORDER = {
    "successors out of node order": _with([(0, 2), (0, 1)], before=[0, 1, 2]),
    "built from shuffled edges": lambda: nx.DiGraph(list(_dag(80, 0.05, 8).edges)),
    "parsed from an edge list": lambda: nx.parse_edgelist(
        [f"{u} {v}" for u, v in _dag(60, 0.06, 9).edges], create_using=nx.DiGraph, nodetype=int
    ),
    "condensation": lambda: nx.condensation(nx.gnp_random_graph(80, 0.03, seed=10, directed=True)),
    "transitive reduction": lambda: nx.transitive_reduction(_dag(40, 0.15, 11)),
    "transitive closure": lambda: nx.transitive_closure_dag(_dag(30, 0.1, 12)),
    "a class that defines nothing of its own": _subclassed(_Plain),
    "a class whose nodes iterate in its own order": _subclassed(_OwnIteration),
}


@pytest.mark.parametrize("shape", ANY_ORDER)
@pytest.mark.parametrize("name", ["topological_generations", "topological_sort"])
def test_a_dag_in_any_order_is_served(name, shape):
    G = ANY_ORDER[shape]()
    assert Dispatcher.can_run(name, (G,), {}) is True
    expected = _outcome(lambda: getattr(nx, name)(G))
    _assert_same(name, _outcome(lambda: getattr(nx, name)(G, backend="graphblas")), expected, G)


# Every DAG name: NetworkX answers each through topological_sort or its generations.
EVERY_NAME = [*NAMES, "dag_longest_path_length"]


@pytest.mark.parametrize("attr", EDGE_READERS)
@pytest.mark.parametrize("name", EVERY_NAME)
def test_a_class_that_reads_its_edges_its_own_way_is_declined(name, attr):
    G = _subclassed(_own(attr))()
    reason = Dispatcher.can_run(name, (G,), {})
    assert isinstance(reason, str)
    assert attr in reason


@pytest.mark.parametrize("name", EVERY_NAME)
def test_networkx_answers_a_class_whose_neighbors_hide_an_edge(name):
    """NetworkX finds a cycle where the stored edges, which a conversion reads, are a DAG.

    It never walks 0 -> 1, so node 1 keeps an in-degree: the topological names and
    dag_longest_path_length raise, and the others say there is a cycle.
    """
    G = _subclassed(_HidesAnEdge)()
    expected = _outcome(lambda: _func(name)(G, backend="networkx"))
    assert expected is (name == "has_cycle") or expected[1] is nx.NetworkXUnfeasible
    stored = _outcome(lambda: getattr(nxapi.dag, name)(ga.DiGraph.from_networkx(G)))
    assert stored != expected
    config = nx.config.backend_priority
    before, fallback = list(config.algos), nx.config.fallback_to_nx
    config.algos, nx.config.fallback_to_nx = ["graphblas"], False
    try:
        assert _outcome(lambda: _func(name)(G)) == expected
    finally:
        config.algos, nx.config.fallback_to_nx = before, fallback


def test_a_wrong_order_is_told_from_a_right_one():
    """The checks above fail an answer that is not one."""
    G = _with([(0, 1), (0, 2), (1, 3), (2, 3)])()
    _assert_same("topological_sort", [0, 2, 1, 3], [0, 1, 2, 3], G)
    with pytest.raises(AssertionError):
        _assert_same("topological_sort", [0, 3, 1, 2], [0, 1, 2, 3], G)
    with pytest.raises(AssertionError):
        _assert_same("topological_sort", [0, 1, 1, 3], [0, 1, 2, 3], G)
    with pytest.raises(AssertionError):
        _assert_same("topological_generations", [[0], [1], [2], [3]], [[0], [2, 1], [3]], G)


def test_a_graph_without_a_cache_is_declined():
    G = nx.DiGraph([(0, 1)])
    G.__networkx_cache__ = None
    assert "__networkx_cache__" in Dispatcher.can_run("topological_sort", (G,), {})
    assert Dispatcher.can_run("has_cycle", (G,), {}) is True


@pytest.mark.parametrize("name", NAMES)
def test_an_undirected_graph(name):
    G = nx.path_graph(3)
    assert isinstance(Dispatcher.can_run(name, (G,), {}), str)
    expected = _outcome(lambda: _func(name)(G))
    assert _outcome(lambda: getattr(nxapi.dag, name)(ga.Graph.from_networkx(G))) == expected


def test_nothing_runs_until_the_first_next():
    """NetworkX raises from inside the generator, so a call alone raises nothing."""
    generations = nxapi.topological_generations(ga.Graph.from_networkx(nx.path_graph(3)))
    with pytest.raises(nx.NetworkXError, match="undirected"):
        next(generations)


# Each changes the graph `nx.path_graph(5)`, or the one under a view of it, while it is read.
MUTATIONS = {
    "add an edge to a new node": lambda G, x: G.add_edge(x, "new"),
    "add an edge back to the first node": lambda G, x: G.add_edge(x, 0),
    "add an isolated node": lambda G, x: G.add_node("new"),
    "remove the next node": lambda G, x: G.remove_node(x + 1) if x + 1 in G else None,
    "remove the last node": lambda G, x: G.remove_node(4),
    "remove an edge ahead": lambda G, x: G.remove_edge(3, 4),
    "remove the edge just walked": lambda G, x: G.remove_edge(x, x + 1) if x < 4 else None,
    "add an edge skipping ahead": lambda G, x: G.add_edge(x, 4) if x < 4 else None,
    "clear the edges": lambda G, x: G.clear_edges(),
}


def _consume(generator_func, G, mutate, at, base=None):
    """Read `generator_func(G)`, applying `mutate` to `base` (or `G`) after item `at`."""
    items = []
    try:
        for i, item in enumerate(generator_func(G)):
            items.append(item)
            if i == at:
                mutate(G if base is None else base, item if not isinstance(item, list) else item[0])
    except Exception as exc:
        return items, type(exc), str(exc)
    return items


@pytest.mark.parametrize("mutation", MUTATIONS)
@pytest.mark.parametrize("name", ["topological_generations", "topological_sort"])
@pytest.mark.parametrize("at", range(5))
def test_a_change_while_reading_is_met_as_networkx_meets_it(name, mutation, at):
    mutate = MUTATIONS[mutation]
    func = getattr(nx, name)
    expected = _consume(func, nx.path_graph(5, create_using=nx.DiGraph), mutate, at)
    got = _consume(
        lambda G: func(G, backend="graphblas"),
        nx.path_graph(5, create_using=nx.DiGraph),
        mutate,
        at,
    )
    assert got == expected


@pytest.mark.parametrize("mutation", MUTATIONS)
def test_a_change_under_a_view_is_seen(mutation):
    mutate = MUTATIONS[mutation]

    def run(func):
        base = nx.path_graph(5, create_using=nx.DiGraph)
        return _consume(func, base.subgraph(range(5)), mutate, 1, base=base)

    expected = run(nx.topological_sort)
    assert run(lambda G: nx.topological_sort(G, backend="graphblas")) == expected


def test_a_change_before_the_first_next_is_seen():
    for func in [nx.topological_sort, nx.topological_generations]:
        G = nx.path_graph(4, create_using=nx.DiGraph)
        got = func(G, backend="graphblas")
        G.add_edge(3, 0)
        with pytest.raises(nx.NetworkXUnfeasible):
            list(got)
        G = nx.path_graph(4, create_using=nx.DiGraph)
        got = func(G, backend="graphblas")
        G.add_edge(1, "new")
        H = nx.path_graph(4, create_using=nx.DiGraph)
        H.add_edge(1, "new")
        assert list(got) == list(func(H))


# Each changes `nx.path_graph(4)` under a view of it that holds a cached conversion.
_UNDER_A_VIEW = {
    "close a cycle": lambda G: G.add_edge(3, 0),
    "extend the path": lambda G: G.add_edge(3, 4),
    "remove an edge": lambda G: G.remove_edge(1, 2),
}
_VIEWS = {
    "reverse view": lambda G: G.reverse(copy=False),
    "subgraph view": lambda G: G.subgraph(range(4)),
}


@pytest.mark.parametrize("read_the_graph", [False, True])
@pytest.mark.parametrize("mutation", _UNDER_A_VIEW)
@pytest.mark.parametrize("view", _VIEWS)
@pytest.mark.parametrize("name", [*NAMES, "dag_longest_path_length"])
def test_a_view_is_not_answered_from_a_conversion_made_before_its_graph_changed(
    name, view, mutation, read_the_graph
):
    """NetworkX empties the cache of the graph that changes, and not the cache of a view of it."""
    func = _func(name)

    def run(**kwargs):
        G = nx.path_graph(4, create_using=nx.DiGraph)
        V = _VIEWS[view](G)
        _outcome(lambda: func(V, backend="graphblas"))  # caches a conversion on the view
        _UNDER_A_VIEW[mutation](G)
        if read_the_graph:  # which leaves a new token in the graph's cache
            nx.is_directed_acyclic_graph(G, backend="graphblas")
        return _outcome(lambda: func(V, **kwargs)), V

    got, V = run(backend="graphblas")
    _assert_same(name, got, run()[0], V)


@pytest.mark.parametrize("view", [None, *_VIEWS])
def test_a_current_conversion_is_kept(view):
    G = nx.path_graph(4, create_using=nx.DiGraph)
    V = G if view is None else _VIEWS[view](G)

    def read():
        for name in [*NAMES, "dag_longest_path_length"]:
            _outcome(lambda name=name: _func(name)(V, backend="graphblas"))
        return list(V.__networkx_cache__["backends"]["graphblas"].values())

    converted = read()
    again = read()
    assert converted
    assert len(again) == len(converted)
    assert all(H is K for H, K in zip(again, converted, strict=True))


# Each copies a graph, and its `__networkx_cache__` with it.
_COPIES = {
    "deepcopy": copy.deepcopy,
    "pickle": lambda G: pickle.loads(pickle.dumps(G)),  # noqa: S301 (bytes made here)
}


@pytest.mark.parametrize("how", _COPIES)
@pytest.mark.parametrize("at", range(3))
def test_a_copy_that_carries_a_cached_conversion_sees_its_own_change(how, at):
    """A copy of a graph has a copy of its cache, with the conversion, which watches nothing."""

    def run(func):
        G = nx.path_graph(5, create_using=nx.DiGraph)
        nx.is_directed_acyclic_graph(G, backend="graphblas")  # caches a conversion on G
        C = _COPIES[how](G)
        assert C.__networkx_cache__["backends"]["graphblas"]
        # An edge from a node ahead back to one already read: NetworkX meets it as it walks.
        return _consume(func, C, lambda C, x: C.add_edge(3, 0), at)

    assert run(lambda G: nx.topological_sort(G, backend="graphblas")) == run(nx.topological_sort)


def _fail_a_conversion(G):
    G.add_edge(0, 2, weight="heavy")
    with pytest.raises(NotImplementedError):
        nx.pagerank(G, backend="graphblas")
    [mark] = G.__networkx_cache__["backends"]["graphblas"].values()
    assert mark == "FAILED_TO_CONVERT"
    return mark


def _put_by_hand(value):
    def put(G):
        cache = G.__networkx_cache__.setdefault("backends", {}).setdefault("graphblas", {})
        cache[frozenset({("mine", 1)}), False] = value  # a key as NetworkX makes them
        return value

    return put


# What a graph's cache may hold where a conversion would be: NetworkX's mark of a failed one,
# or anything a user puts there.
_NOT_GRAPHS = {
    "a failed conversion": _fail_a_conversion,
    "None": _put_by_hand(None),
    "an int": _put_by_hand(0),
    "a list": _put_by_hand([0, 1]),
    "an object": _put_by_hand(object()),
}


@pytest.mark.parametrize("value", _NOT_GRAPHS)
@pytest.mark.parametrize("name", [*NAMES, "dag_longest_path_length"])
def test_a_cached_value_that_is_not_a_graph_is_passed_over(name, value):
    G = nx.DiGraph([(0, 1), (1, 2)])
    held = _NOT_GRAPHS[value](G)
    kwargs = {"weight": None} if name == "dag_longest_path_length" else {}
    assert Dispatcher.can_run(name, (G,), kwargs) is True
    assert any(v is held for v in G.__networkx_cache__["backends"]["graphblas"].values())
    if value in {"a failed conversion", "None"}:  # NetworkX would serve the rest as a graph
        func = _func(name)
        assert _outcome(lambda: func(G, backend="graphblas", **kwargs)) == _outcome(
            lambda: func(G, **kwargs)
        )


def test_a_backend_graph_is_read_as_it_was_converted():
    """A backend graph converted before its source changed is the graph asked about."""
    G = nx.path_graph(4, create_using=nx.DiGraph)
    H = Dispatcher.convert_from_nx(G)
    G.add_edge(3, 0)
    assert list(nx.topological_sort(H)) == [0, 1, 2, 3]


@pytest.mark.parametrize(
    ("kwargs", "served"),
    [
        ({}, True),  # no edge carries "weight"
        ({"weight": None}, True),
        ({"default_weight": 1.0}, False),  # NetworkX answers a float
        ({"default_weight": 2}, False),
        ({"weight": None, "default_weight": 2}, False),  # NetworkX reads the default
    ],
)
def test_dag_longest_path_length_serves_unit_weights(kwargs, served):
    G = nx.DiGraph([(0, 1), (1, 2), (0, 2)])
    assert (Dispatcher.can_run("dag_longest_path_length", (G,), kwargs) is True) is served
    if served:
        expected = nx.dag_longest_path_length(G, **kwargs)
        got = nx.dag_longest_path_length(G, backend="graphblas", **kwargs)
        assert (type(got), got) == (type(expected), expected)


def test_dag_longest_path_length_declines_a_weighted_graph():
    G = nx.DiGraph([(0, 1), (1, 2)])
    G.add_edge(0, 2, weight=5)
    assert "unweighted" in Dispatcher.can_run("dag_longest_path_length", (G,), {})
    assert Dispatcher.can_run("dag_longest_path_length", (G,), {"weight": "cost"}) is True
    H = ga.DiGraph.from_networkx(G, weight="weight")
    with pytest.raises(NotImplementedError, match="unweighted"):
        nxapi.dag_longest_path_length(H)
    assert nxapi.dag_longest_path_length(H, weight=None) == 2


def test_peeling_is_cached_for_is_acyclic():
    G = ga.DiGraph.from_networkx(nx.DiGraph([(0, 1), (1, 0)]))
    assert not nxapi.is_directed_acyclic_graph(G)
    assert G._cache["is_acyclic"] is False
    assert nxapi.dag.has_cycle(G)
