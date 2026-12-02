"""The strongly connected names against NetworkX, through each of the kernel's paths."""

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi
from graphblas_algorithms.algorithms.components import semiconnected, strongly_connected
from graphblas_algorithms.interface import Dispatcher

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

NAMES = [
    "is_attracting_component",
    "is_semiconnected",
    "is_strongly_connected",
    "number_attracting_components",
    "number_strongly_connected_components",
]
# NetworkX raises for the null graph here; the others answer.
POINTLESS_WHEN_EMPTY = {"is_semiconnected", "is_strongly_connected"}


def answer(name, G, **kwargs):
    try:
        rv = getattr(nx, name)(G, **kwargs)
    except nx.NetworkXPointlessConcept as exc:
        return ("raises", type(exc).__name__, exc.args)
    return (type(rv), rv)


def backend(G, **kwargs):
    return ga.DiGraph.from_networkx(G, **kwargs)


def shuffled(G, seed):
    """`G` with its nodes added in a random order, so that the ids say nothing of the edges."""
    nodes = list(G)
    H = G.__class__()
    H.add_nodes_from(nodes[i] for i in np.random.default_rng(seed).permutation(len(nodes)))
    H.add_edges_from(G.edges(data=True))
    return H


def chain_of_cycles(count, size, *, back=False):
    """Cycles joined one to the next by an edge, so each is a component and they form a path."""
    G = nx.DiGraph()
    for i in range(count):
        nx.add_cycle(G, range(i * size, (i + 1) * size))
        if i:
            G.add_edge(*(((i - 1) * size, i * size)[:: -1 if back else 1]))
    return G


def lollipop(blob, tail, *, upstream=False):
    """A random digraph with a long path out of it, or into it."""
    G = nx.gnm_random_graph(blob, 4 * blob, seed=blob, directed=True)
    nx.add_path(G, range(blob, blob + tail))
    G.add_edge(blob + tail - 1, 0) if upstream else G.add_edge(0, blob)
    return G


def _digraphs():
    tail = nx.DiGraph([(0, 1), (1, 2), (2, 0), (5, 2), (7, 7), (8, 9)])
    tail.add_node(11)
    weighted = nx.DiGraph()
    weighted.add_weighted_edges_from([(1, 0, 0.0), (0, 1, -1.5), (3, 4, 2.0), (4, 3, 1)])
    two_sources = nx.DiGraph([(0, 2), (1, 2), (2, 3)])
    two_sinks = nx.DiGraph([(0, 1), (0, 2)])
    # Through the cycle {1, 2, 3} every node reaches or is reached by every other.
    semi = nx.DiGraph([(0, 1), (1, 2), (2, 3), (3, 1), (3, 4), (4, 5), (5, 4)])
    return {
        "empty": nx.DiGraph(),
        "one node": nx.empty_graph(1, create_using=nx.DiGraph),
        "isolated nodes": nx.empty_graph(4, create_using=nx.DiGraph),
        "a self-loop alone": nx.DiGraph([(3, 3)]),
        "two self-loops": nx.DiGraph([(3, 3), (4, 4)]),
        "a two-cycle": nx.DiGraph([(0, 1), (1, 0)]),
        "a two-cycle with self-loops": nx.DiGraph([(0, 1), (1, 0), (0, 0), (1, 1)]),
        "a cycle with a tail, a self-loop, a pair and an isolate": tail,
        "zero and negative weights": weighted,
        "two sources": two_sources,
        "two sinks": two_sinks,
        "semiconnected through a cycle": semi,
        "string keys": nx.DiGraph([("b", "a"), ("a", "c"), ("c", "b"), ("c", "d")]),
        "tuple keys": nx.DiGraph(nx.grid_2d_graph(4, 3)),
        "a one-way grid": nx.DiGraph([(u, v) for u, v in nx.grid_2d_graph(5, 4).edges if u < v]),
        "edges toward earlier nodes": nx.DiGraph([(i + 1, i) for i in range(60)]),
        "a cycle of 50": nx.cycle_graph(50, create_using=nx.DiGraph),
        "a complete digraph": nx.complete_graph(7, create_using=nx.DiGraph),
        "a tournament": nx.DiGraph([(i, j) for i in range(8) for j in range(i + 1, 8)]),
        "a one-way path, shuffled": shuffled(nx.path_graph(300, create_using=nx.DiGraph), 4),
        "a cycle, shuffled": shuffled(nx.cycle_graph(300, create_using=nx.DiGraph), 5),
        "a chain of cycles": chain_of_cycles(30, 10),
        "a chain of cycles, backwards": chain_of_cycles(30, 10, back=True),
        "a chain of cycles, shuffled": shuffled(chain_of_cycles(30, 10), 6),
        "a wide chain of two-cycles": nx.disjoint_union_all([chain_of_cycles(50, 2)] * 40),
        "a path out of a random digraph": lollipop(200, 400),
        "a path into a random digraph": lollipop(200, 400, upstream=True),
        "gnp, shuffled": shuffled(nx.gnp_random_graph(300, 0.006, seed=7, directed=True), 7),
        "gnm, dense": nx.gnm_random_graph(200, 1200, seed=8, directed=True),
        "scale-free": nx.DiGraph(nx.scale_free_graph(300, seed=9)),
    }


DIGRAPHS = _digraphs()
CASES = [(name, graph) for name in NAMES for graph in DIGRAPHS]


@pytest.mark.parametrize(("name", "graph"), CASES)
def test_matches_networkx_on_a_networkx_graph(name, graph):
    G = DIGRAPHS[graph]
    assert answer(name, G, backend="graphblas") == answer(name, G)


@pytest.mark.parametrize(("name", "graph"), CASES)
def test_matches_networkx_on_a_backend_graph(name, graph):
    G = DIGRAPHS[graph]
    assert answer(name, backend(G)) == answer(name, G)


@pytest.mark.parametrize("name", NAMES)
def test_the_weights_of_a_weighted_backend_graph_are_not_read(name):
    G = DIGRAPHS["zero and negative weights"]
    assert answer(name, backend(G, weight="weight")) == answer(name, G)


@pytest.mark.parametrize("name", NAMES)
def test_the_null_graph(name):
    rv = answer(name, nx.DiGraph(), backend="graphblas")
    assert rv == answer(name, nx.DiGraph())
    assert (rv[0] == "raises") == (name in POINTLESS_WHEN_EMPTY)


def partition(G, labels):
    """The node sets `labels` names, keyed by node, and whether each label is its smallest id."""
    by_label = {}
    for key, i in G._key_to_id.items():
        by_label.setdefault(labels[i], set()).add(key)
    smallest = all(min(G._key_to_id[key] for key in s) == label for label, s in by_label.items())
    return {frozenset(s) for s in by_label.values()}, smallest


def labels_match(H):
    G = backend(H)
    labels = strongly_connected.component_labels(G)
    got, smallest = partition(G, labels)
    assert got == {frozenset(c) for c in nx.strongly_connected_components(H)}
    assert smallest


def random_digraphs(count):
    for seed in range(count):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(1, 80))
        G = nx.gnm_random_graph(n, int(rng.integers(0, 3 * n + 1)), seed=seed, directed=True)
        G = shuffled(G, seed)
        if seed % 3 == 0:
            node = next(iter(G))
            G.add_edge(node, node)
        yield seed, G


@pytest.mark.parametrize("graph", DIGRAPHS)
def test_each_node_is_labeled_by_its_components_smallest_id(graph):
    labels_match(DIGRAPHS[graph])


@pytest.mark.parametrize("seed", range(60))
def test_random_digraphs(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 41))
    G = nx.gnm_random_graph(n, int(rng.integers(0, 3 * n + 1)), seed=seed, directed=True)
    G = shuffled(G, seed)
    if seed % 3 == 0:
        node = next(iter(G))
        G.add_edge(node, node)
    labels_match(G)
    for name in NAMES:
        assert answer(name, G, backend="graphblas") == answer(name, G), name


# The kernel's paths: the budget decides how far trimming, the forward-backward walks and the
# coloring go before Tarjan's walk takes the rest. Letting it allow a fixed number of rounds,
# from none to every one, runs each path and each hand-over between them; 50 and 100 stop the
# wide chain's coloring after rounds that found components.
ROUNDS = [0, 1, 2, 5, 20, 50, 100, float("inf")]


def allow_rounds(monkeypatch, rounds):
    """Let each budget allow `rounds` rounds and passes, whatever they cost."""

    def spend(self, *_args):
        self.spent = getattr(self, "spent", 0) + 1
        return self.spent <= rounds

    monkeypatch.setattr(strongly_connected._Budget, "spend", spend)
    monkeypatch.setattr(strongly_connected._Budget, "pay", spend)


@pytest.mark.parametrize("rounds", ROUNDS)
@pytest.mark.parametrize("graph", DIGRAPHS)
def test_each_path_alone(monkeypatch, rounds, graph):
    allow_rounds(monkeypatch, rounds)
    H = DIGRAPHS[graph]
    labels_match(H)
    G = backend(H)
    for name in NAMES:
        assert answer(name, G) == answer(name, H), name


@pytest.mark.parametrize("rounds", ROUNDS)
def test_each_path_alone_on_random_digraphs(monkeypatch, rounds):
    allow_rounds(monkeypatch, rounds)
    for _seed, G in random_digraphs(80):
        labels_match(G)


def count_calls(monkeypatch, *names):
    calls = dict.fromkeys(names, 0)
    for name in names:
        original = getattr(strongly_connected, name)

        def counted(*args, _name=name, _original=original, **kwargs):
            calls[_name] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(strongly_connected, name, counted)
    return calls


def test_a_long_path_goes_to_the_walk_after_few_rounds(monkeypatch):
    """Trimming takes a path's two ends a round; the walk takes the rest after a few rounds."""
    calls = count_calls(monkeypatch, "plus_pair", "any_pair", "min_first", "_tarjan")
    labels_match(shuffled(nx.path_graph(5000, create_using=nx.DiGraph), 10))
    assert calls["_tarjan"] == 1
    assert calls["plus_pair"] + calls["any_pair"] + calls["min_first"] < 200


def test_a_giant_component_is_found_without_the_walk(monkeypatch):
    calls = count_calls(monkeypatch, "_tarjan", "_same_key_edges")
    G = nx.gnm_random_graph(3000, 12000, seed=11, directed=True)
    labels_match(G)
    assert calls == {"_tarjan": 0, "_same_key_edges": 0}


def test_many_small_components_are_found_by_coloring(monkeypatch):
    """Disjoint cycles: no trimming, one cycle forward-backward, the rest a few colorings."""
    calls = count_calls(monkeypatch, "_tarjan", "_same_key_edges")
    labels_match(shuffled(nx.disjoint_union_all([nx.cycle_graph(5, nx.DiGraph)] * 2000), 12))
    assert calls["_tarjan"] == 0
    assert 1 <= calls["_same_key_edges"] <= 5


def test_trimming_after_the_walks_takes_what_the_component_found_leaves_alone(monkeypatch):
    """A path from a cycle into a clique: the walks take the clique, then trimming the path.

    The path's last node loses its only edge out with the clique, then the next node, and so
    on; only the cycle is left to color.
    """
    allow_rounds(monkeypatch, float("inf"))
    colored = []
    coloring = strongly_connected._coloring

    def spy(A, budget):
        colored.append(A.nrows)
        return coloring(A, budget)

    monkeypatch.setattr(strongly_connected, "_coloring", spy)
    G = nx.complete_graph(range(100, 105), create_using=nx.DiGraph)  # where the walks start
    nx.add_cycle(G, range(4))
    nx.add_path(G, [0, *range(10, 30), 100])
    labels_match(G)
    assert colored == [4]


def test_dropping_edges_between_colors_takes_fewer_rounds(monkeypatch):
    """Each round's colors split the graph for the next, so later rounds find more at once.

    On this graph the coloring takes 7 rounds, and 13 if only the found components' edges go.
    """
    allow_rounds(monkeypatch, float("inf"))
    calls = count_calls(monkeypatch, "_same_key_edges")
    H = shuffled(nx.gnm_random_graph(2000, 2400, seed=3, directed=True), 3)
    G = backend(H)
    labels = strongly_connected._coloring(
        G.get_property("offdiag").dup(bool), strongly_connected._Budget(0)
    )
    got, smallest = partition(G, labels)
    assert got == {frozenset(c) for c in nx.strongly_connected_components(H)}
    assert smallest
    assert calls["_same_key_edges"] <= 9


def test_the_walk_takes_over_from_a_coloring_round_that_found_components(monkeypatch):
    """The nodes a round leaves are renumbered; the walk's labels for them must be mapped back."""
    calls = count_calls(monkeypatch, "_tarjan", "_same_key_edges")

    class OneRound(strongly_connected._Budget):
        def spend(self, price, touched):
            return True

        def pay(self, steps):
            self.left -= 1
            return self.left >= 0

    H = shuffled(nx.disjoint_union_all([chain_of_cycles(8, 3)] * 5), 14)
    G = backend(H)
    labels = strongly_connected._coloring(G.get_property("offdiag").dup(bool), OneRound(1))
    got, smallest = partition(G, labels)
    assert got == {frozenset(c) for c in nx.strongly_connected_components(H)}
    assert smallest
    assert calls == {"_tarjan": 1, "_same_key_edges": 1}


def test_a_coloring_round_costs_what_is_left(monkeypatch):
    """A round drops the nodes it leaves without edges, so the next passes over the rest only."""
    allow_rounds(monkeypatch, float("inf"))
    sizes = []
    color_and_root = strongly_connected._color_and_root

    def spy(A, budget):
        sizes.append(A.nrows)
        return color_and_root(A, budget)

    monkeypatch.setattr(strongly_connected, "_color_and_root", spy)
    H = nx.disjoint_union_all([nx.cycle_graph(2, nx.DiGraph)] * 500 + [chain_of_cycles(6, 3)])
    labels_match(shuffled(H, 15))
    assert sizes[0] >= 1000
    assert len(sizes) > 1
    assert max(sizes[1:]) <= 18


def test_what_was_trimmed_does_not_pay_for_coloring_what_is_left(monkeypatch):
    budgets = []
    coloring = strongly_connected._coloring

    def spy(A, budget):
        budgets.append((budget.left, A.nrows + A.nvals))
        return coloring(A, budget)

    monkeypatch.setattr(strongly_connected, "_coloring", spy)
    H = nx.disjoint_union_all([chain_of_cycles(50, 2)] * 8)
    H.add_nodes_from(range(len(H), len(H) + 20000))
    labels_match(H)
    [(left, size)] = budgets
    assert left <= size


def test_a_thin_start_to_the_walks_leaves_the_giant_component_to_coloring(monkeypatch):
    """The busiest node at the end of a long two-way tail, off a random digraph.

    The walks from it go thin along the tail and stop; what is left is mostly one giant
    component, which coloring finds, not Tarjan's walk.
    """
    rng = np.random.default_rng(18)
    n = 20000
    hub = n + 39
    path = np.r_[0, n : n + 40]
    leaves = np.arange(n + 40, n + 340)
    rows = np.r_[rng.integers(0, n, 4 * n), path[:-1], path[1:], np.full(300, hub), leaves]
    cols = np.r_[rng.integers(0, n, 4 * n), path[1:], path[:-1], leaves, np.full(300, hub)]
    G = ga.DiGraph(Matrix.from_coo(rows, cols, True, nrows=n + 340, ncols=n + 340))
    expected, _ = partition(G, strongly_connected._tarjan(G.get_property("offdiag")))
    calls = count_calls(monkeypatch, "_coloring", "_tarjan")
    got, smallest = partition(G, strongly_connected.component_labels(G))
    assert got == expected
    assert smallest
    assert calls == {"_coloring": 1, "_tarjan": 0}


def test_a_round_of_trimming_is_priced_as_what_it_costs(monkeypatch):
    """Sixteen paths: trimming takes 32 nodes a round, which costs more than the walk would."""
    calls = count_calls(monkeypatch, "plus_pair", "_tarjan")
    labels_match(nx.disjoint_union_all([nx.path_graph(300, nx.DiGraph)] * 16))
    assert calls["_tarjan"] == 1
    assert calls["plus_pair"] <= 40


def test_a_long_cycle_goes_to_the_walk_after_few_rounds(monkeypatch):
    """A walk around a cycle takes a round a node; Tarjan's walk takes over after a few.

    As NetworkX's does, it stops at the first component it completes, without labeling the rest.
    """
    calls = count_calls(monkeypatch, "any_pair", "_tarjan_components", "_tarjan")
    G = backend(shuffled(nx.cycle_graph(20000, nx.DiGraph), 16))
    assert strongly_connected.is_strongly_connected(G)
    assert calls == {"any_pair": strongly_connected._THIN, "_tarjan_components": 1, "_tarjan": 0}
    G = backend(chain_of_cycles(2000, 10))
    calls.update(any_pair=0, _tarjan_components=0)
    assert not strongly_connected.is_strongly_connected(G)
    assert calls == {"any_pair": strongly_connected._THIN, "_tarjan_components": 1, "_tarjan": 0}


def test_a_wide_strongly_connected_graph_needs_only_the_two_walks(monkeypatch):
    """A grid, two ways: the walks' rounds touch enough to cost less than Tarjan's walk would.

    Small graphs go to Tarjan's walk: on a 60 by 60 grid, two walks of 118 rounds cost more.
    """
    calls = count_calls(monkeypatch, "any_pair", "_tarjan_components")
    side = 300
    ids = np.arange(side * side).reshape(side, side)
    rows = np.concatenate([ids[:, :-1].ravel(), ids[:-1, :].ravel()])
    cols = np.concatenate([ids[:, 1:].ravel(), ids[1:, :].ravel()])
    A = Matrix.from_coo(np.r_[rows, cols], np.r_[cols, rows], True, nrows=side**2, ncols=side**2)
    assert strongly_connected.is_strongly_connected(ga.DiGraph(A))
    assert calls == {"any_pair": 2 * (2 * side - 1), "_tarjan_components": 0}


def test_semiconnected_asks_whether_the_graph_is_weakly_connected_only_when_it_pays(monkeypatch):
    """NetworkX first asks whether the graph is weakly connected; so does this, when it pays.

    Two sources or two sinks answer from the degrees. Otherwise FastSV answers before coloring
    or Tarjan's walk takes what the walks left, unless that is little: the walks take all of
    the random digraph, which is strongly connected, and leave only the chain hung from it.
    """
    calls = count_calls(monkeypatch, "_coloring", "_tarjan")
    calls["weak"] = 0
    weak = semiconnected._labels.component_labels

    def counted_weak(*args, **kwargs):
        calls["weak"] += 1
        return weak(*args, **kwargs)

    monkeypatch.setattr(semiconnected._labels, "component_labels", counted_weak)
    two_sources = nx.disjoint_union_all([nx.path_graph(50, nx.DiGraph)] * 2)
    two_chains = nx.disjoint_union_all([chain_of_cycles(20, 3)] * 2)
    one_chain = chain_of_cycles(40, 3)
    giant = nx.gnm_random_graph(3000, 30000, seed=17, directed=True)
    hung = nx.disjoint_union(giant, chain_of_cycles(10, 3))
    hung.add_edge(0, 3000)
    for H, weak_calls, rest_taken in [
        (two_sources, 0, False),
        (two_chains, 1, False),
        (one_chain, 1, True),
        (giant, 0, False),
        (hung, 0, True),
    ]:
        calls.update(weak=0, _coloring=0, _tarjan=0)
        assert semiconnected.is_semiconnected(backend(H)) == nx.is_semiconnected(H)
        assert calls["weak"] == weak_calls
        assert (calls["_coloring"] + calls["_tarjan"] > 0) == rest_taken


def test_tarjan_alone():
    for _seed, H in random_digraphs(80):
        G = backend(H)
        got, smallest = partition(G, strongly_connected._tarjan(G.get_property("offdiag")))
        assert got == {frozenset(c) for c in nx.strongly_connected_components(H)}
        assert smallest


def test_the_order_follows_the_nodes_when_the_ids_do_not():
    # Iteration order c, a, d, b; components {a, b} (ids 0, 1) and {c, d} (ids 2, 3), and c -> b.
    A = Matrix.from_coo([0, 1, 2, 3, 2], [1, 0, 3, 2, 1], True, nrows=4, ncols=4)
    G = ga.DiGraph(A, key_to_id={"c": 2, "a": 0, "d": 3, "b": 1})
    H = G.to_networkx()
    for name in NAMES:
        assert answer(name, G) == answer(name, H), name


@pytest.mark.parametrize("name", NAMES)
def test_an_undirected_graph_is_refused(name):
    with pytest.raises(nx.NetworkXNotImplemented):
        getattr(nxapi, name)(ga.Graph.from_networkx(nx.path_graph(3)))


# These yield components, or number them, in an order that may differ from NetworkX's: it walks
# each node's edges in the order they were added, which a matrix does not keep. So they are
# compared as partitions, and the condensation once renumbered.
COMPONENT_NAMES = ["attracting_components", "strongly_connected_components"]


def as_partition(components):
    """The components as a set of frozensets, each checked to be a set and to come once."""
    components = list(components)
    assert all(type(component) is set for component in components)
    parts = {frozenset(component) for component in components}
    assert len(parts) == len(components)
    return parts


@pytest.mark.parametrize("name", COMPONENT_NAMES)
@pytest.mark.parametrize("graph", DIGRAPHS)
def test_the_components_are_networkx_s(name, graph):
    G = DIGRAPHS[graph]
    expected = as_partition(getattr(nx, name)(G))
    assert Dispatcher.can_run(name, (G,), {}) is True
    assert as_partition(getattr(nx, name)(G, backend="graphblas")) == expected
    assert as_partition(getattr(nxapi, name)(backend(G))) == expected


def assert_condenses(C, G):
    """`C` is NetworkX's condensation of `G` with the components numbered in some order."""
    expected = nx.condensation(G, backend="networkx")
    assert type(C) is nx.DiGraph
    assert list(C) == list(range(len(expected)))
    assert set(C.graph) == {"mapping"}
    assert all(set(data) == {"members"} for _node, data in C.nodes(data=True))
    assert all(type(data["members"]) is set for _node, data in C.nodes(data=True))
    assert not any(data for _u, _v, data in C.edges(data=True))
    ours_ = {i: frozenset(data["members"]) for i, data in C.nodes(data=True)}
    theirs_ = {i: frozenset(data["members"]) for i, data in expected.nodes(data=True)}
    assert set(ours_.values()) == set(theirs_.values())
    assert C.graph["mapping"] == {node: i for i, members in ours_.items() for node in members}
    edges = {(ours_[u], ours_[v]) for u, v in C.edges}
    assert len(edges) == C.number_of_edges()
    assert edges == {(theirs_[u], theirs_[v]) for u, v in expected.edges}


@pytest.mark.parametrize("graph", DIGRAPHS)
def test_the_condensation_is_networkx_s_renumbered(graph):
    G = DIGRAPHS[graph]
    assert Dispatcher.can_run("condensation", (G,), {}) is True
    assert_condenses(nx.condensation(G, backend="graphblas"), G)
    assert_condenses(nxapi.condensation(backend(G)), G)


@pytest.mark.parametrize("seed", range(20))
def test_random_digraphs_are_partitioned_and_condensed(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 41))
    G = shuffled(
        nx.gnm_random_graph(n, int(rng.integers(0, 3 * n + 1)), seed=seed, directed=True), seed
    )
    for name in COMPONENT_NAMES:
        assert as_partition(getattr(nx, name)(G, backend="graphblas")) == as_partition(
            getattr(nx, name)(G)
        )
    assert_condenses(nx.condensation(G, backend="graphblas"), G)


def test_the_components_come_by_their_first_node():
    """The order this backend gives, when the ids do not follow the nodes too."""
    A = Matrix.from_coo([0, 1, 2, 3, 2], [1, 0, 3, 2, 1], True, nrows=4, ncols=4)
    G = ga.DiGraph(A, key_to_id={"c": 2, "a": 0, "d": 3, "b": 1})
    assert list(nxapi.strongly_connected_components(G)) == [{"c", "d"}, {"a", "b"}]
    assert list(nxapi.attracting_components(G)) == [{"a", "b"}]
    C = nxapi.condensation(G)
    assert [C.nodes[i]["members"] for i in C] == [{"c", "d"}, {"a", "b"}]
    assert list(C.edges) == [(0, 1)]


@pytest.mark.parametrize("name", [*COMPONENT_NAMES, "condensation"])
def test_an_undirected_graph_is_refused_by_the_components_too(name):
    """Refused at the call, before a generator is read."""
    G = ga.Graph.from_networkx(nx.path_graph(3))
    with pytest.raises(nx.NetworkXNotImplemented):
        getattr(nxapi, name)(G)


def test_a_given_scc_is_left_to_networkx():
    G = nx.DiGraph([(0, 1), (1, 0), (1, 2)])
    scc = [{2}, {0, 1}]
    reason = Dispatcher.can_run("condensation", (G,), {"scc": scc})
    assert "scc" in reason
    with pytest.raises(NotImplementedError):
        nx.condensation(G, scc, backend="graphblas")
    with pytest.raises(NotImplementedError, match="scc"):
        nxapi.condensation(G, scc)


def test_a_wrong_answer_is_told_from_a_right_one():
    """The checks above fail an answer that is not one."""
    G = nx.DiGraph([(0, 1), (1, 0), (1, 2)])
    with pytest.raises(AssertionError):
        as_partition([{0, 1}, {0, 1}])
    with pytest.raises(AssertionError):
        as_partition([frozenset({0, 1}), {2}])
    C = nx.DiGraph()
    C.graph["mapping"] = {0: 1, 1: 1, 2: 0}
    C.add_nodes_from([(0, {"members": {2}}), (1, {"members": {0, 1}})])
    C.add_edge(1, 0)
    assert_condenses(C, G)
    C.remove_edge(1, 0)
    C.add_edge(0, 1)
    with pytest.raises(AssertionError):
        assert_condenses(C, G)
