import math
from itertools import pairwise

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms import cycles
from graphblas_algorithms.interface import Dispatcher


@pytest.mark.parametrize(
    ("G", "expected"),
    [
        (nx.Graph(), math.inf),
        (nx.empty_graph(3), math.inf),
        (nx.disjoint_union(nx.balanced_tree(2, 3), nx.path_graph(4)), math.inf),
        (nx.Graph([(0, 1), (1, 2), (2, 2)]), 1),
        (nx.complete_graph(5), 3),
        (nx.disjoint_union(nx.cycle_graph(4), nx.cycle_graph(3)), 3),
        (nx.grid_2d_graph(5, 6), 4),
        (nx.petersen_graph(), 5),
        (nx.heawood_graph(), 6),
        (nx.disjoint_union(nx.cycle_graph(9), nx.cycle_graph(8)), 8),
        (nx.cycle_graph(51), 51),
    ],
)
@pytest.mark.parametrize("budget", [1, cycles._BUDGET])
def test_girth(G, expected, budget, monkeypatch):
    monkeypatch.setattr(cycles, "_BUDGET", budget)
    girth = nx.girth(G, backend="graphblas")
    assert girth == expected
    assert type(girth) is type(expected)


@pytest.mark.parametrize("budget", [1, 20, cycles._BUDGET])
def test_girth_of_random_graphs(budget, monkeypatch):
    # With a small budget, nodes are walked from in several blocks, of which some are too large.
    monkeypatch.setattr(cycles, "_BUDGET", budget)
    for seed in range(20):
        G = nx.random_labeled_tree(30, seed=seed)
        G.add_edges_from(np.random.default_rng(seed).choice(30, (seed % 4, 2), replace=False))
        G.add_nodes_from(range(30, 40))
        assert nx.girth(G, backend="graphblas") == nx.girth(G, backend="networkx")


def test_girth_of_a_directed_graph():
    with pytest.raises(nx.NetworkXNotImplemented, match="directed"):
        nx.girth(nx.DiGraph([(0, 1)]), backend="graphblas")


def test_the_library_s_girth_refuses_a_directed_graph():
    with pytest.raises(TypeError, match="undirected"):
        ga.girth(ga.DiGraph.from_networkx(nx.DiGraph([(0, 1)])))


def check_cycle(G, cycle, orientation):
    """Assert that `cycle` is one, in the form that NetworkX returns."""
    ways = {"original": {"forward"}, "reverse": {"reverse"}, "ignore": {"forward", "reverse"}}
    allowed = ways[orientation] if orientation and G.is_directed() else {"forward"}
    steps = []
    for u, v, *way in cycle:
        assert G.has_edge(u, v)
        assert len(way) == (orientation is not None)
        assert allowed.issuperset(way)
        steps.append((v, u) if way == ["reverse"] else (u, v))
    assert all(head == tail for (_, head), (tail, _) in pairwise([*steps, steps[0]]))
    assert len({tail for tail, _ in steps}) == len(steps)
    edges = {(u, v) if G.is_directed() else frozenset((u, v)) for u, v, *_ in cycle}
    assert len(edges) == len(cycle)


@pytest.mark.parametrize("orientation", [None, "original", "reverse", "ignore"])
@pytest.mark.parametrize("seed", range(40))
def test_find_cycle(seed, orientation):
    rng = np.random.default_rng(seed)
    G = nx.gnp_random_graph(8, [0.1, 0.2][seed // 2 % 2], seed=seed, directed=seed % 2 == 1)
    if seed % 5 == 0:
        G.add_edge(3, 3)
    names = rng.permutation(8).tolist()
    G = nx.relabel_nodes(G, {i: f"n{name}" for i, name in enumerate(names)})
    H = (ga.DiGraph if G.is_directed() else ga.Graph).from_networkx(G)
    for source in [None, "n0", ["n1", "n2", "n1"], ["n3", "missing"], []]:
        try:
            nx.find_cycle(G, source, orientation, backend="networkx")
        except nx.NetworkXNoCycle:
            with pytest.raises(nx.NetworkXNoCycle, match="No cycle found"):
                nx.find_cycle(H, source, orientation)
            continue
        cycle = nx.find_cycle(H, source, orientation)
        check_cycle(G, cycle, orientation)
        if source is not None:
            follow = {"reverse": nx.reverse, "ignore": nx.to_undirected}.get(orientation)
            searched = follow(G) if follow and G.is_directed() else G
            starts = [node for node in ([source] if source == "n0" else source) if node in G]
            assert any(nx.has_path(searched, start, cycle[0][0]) for start in starts)


def test_find_cycle_there_and_back():
    G = nx.DiGraph([(0, 1), (1, 2), (2, 1)])
    for orientation in [None, "original", "reverse", "ignore"]:
        cycle = nx.find_cycle(G, orientation=orientation, backend="graphblas")
        check_cycle(G, cycle, orientation)
        assert {edge[:2] for edge in cycle} == {(1, 2), (2, 1)}
    with pytest.raises(nx.NetworkXNoCycle):
        nx.find_cycle(G.to_undirected(), backend="graphblas")


def test_find_cycle_starts_near_the_source():
    G = nx.DiGraph([(0, 1), (1, 0), (2, 3), (3, 4), (4, 3), (4, 0)])
    assert nx.find_cycle(G, 2, backend="graphblas") == [(3, 4), (4, 3)]
    assert nx.find_cycle(G, 4, backend="graphblas") == [(4, 3), (3, 4)]


def test_find_cycle_with_wrong_arguments():
    G = ga.DiGraph.from_networkx(nx.DiGraph([(0, 1), (1, 0)]))
    with pytest.raises(nx.NetworkXError, match="invalid orientation"):
        nx.find_cycle(G, orientation="sideways")
    with pytest.raises(nx.NetworkXError, match="Node 7 is not in the graph"):
        nx.find_cycle(G, 7)


def test_networkx_looks_for_a_cycle_where_it_soon_meets_one():
    def is_left(G, source=None, orientation=None):
        return Dispatcher.should_run("find_cycle", (G, source, orientation), {}) is not True

    loop, ladder = nx.Graph([(0, 1), (1, 1)]), nx.ladder_graph(100)
    for orientation in [None, "original", "reverse", "ignore"]:
        assert is_left(nx.complete_graph(4), None, orientation)
        assert is_left(loop, None, orientation)
        assert not is_left(ladder, None, orientation)  # it walks along one side first
        for G in [nx.DiGraph([(0, 1), (2, 1), (0, 2)]), nx.DiGraph([(0, 1), (1, 0)])]:
            assert is_left(G, None, orientation) == (orientation == "ignore")
    for G in [nx.path_graph(5), nx.Graph()]:
        assert not is_left(G)
    late = nx.empty_graph(100)  # its only cycle is behind many nodes without edges
    late.add_edges_from([(97, 98), (98, 99), (99, 97)])
    assert not is_left(late)
    assert is_left(late, 98)
    assert is_left(nx.complete_graph(4), 2)
    for source in [7, [0, 1], iter([0])]:  # a node that is not there, and several
        assert not is_left(nx.complete_graph(4), source)


def test_the_library_s_find_cycle():
    A = Matrix.from_coo([0, 1, 2, 3], [1, 2, 1, 3], 1)
    for direction in ["out", "in", "both"]:
        assert sorted(ga.find_cycle(A, [0, 2], direction=direction)) == [1, 2]
    assert ga.find_cycle(A, [0], direction="in") == []
    assert ga.find_cycle(A.T, [3]) == [3]
    with pytest.raises(ValueError, match="got 'sideways'"):
        ga.find_cycle(A, direction="sideways")


def _independent(G, cycles):
    """Whether no cycle is a sum of others, as sets of edges."""
    bit = {frozenset(edge): 1 << i for i, edge in enumerate(G.edges)}
    pivots = {}  # by highest bit
    for cycle in cycles:
        row = sum(bit[frozenset(edge)] for edge in pairwise(cycle + cycle[:1]))
        while row and row.bit_length() in pivots:
            row ^= pivots[row.bit_length()]
        if not row:
            return False
        pivots[row.bit_length()] = row
    return True


def _check_basis(G, cycles, root=None):
    assert len(cycles) == len(G.edges) - len(G) + nx.number_connected_components(G)
    for cycle in cycles:
        assert len(set(cycle)) == len(cycle) != 2
        assert all(G.has_edge(u, v) for u, v in pairwise(cycle + cycle[:1]))
    assert _independent(G, cycles)
    if root is not None:
        # A cycle goes down two shortest paths from the root to where an edge joins them.
        distance = nx.single_source_shortest_path_length(G, root)
        for cycle in cycles:
            if cycle[0] in distance:
                assert max(map(distance.get, cycle)) - min(map(distance.get, cycle)) == (
                    len(cycle) // 2
                )


@pytest.mark.parametrize(
    "G",
    [
        nx.Graph(),
        nx.empty_graph(3),
        nx.balanced_tree(2, 3),
        nx.Graph([(0, 0)]),
        nx.Graph([(0, 1), (1, 2), (2, 2), (2, 0)]),
        nx.cycle_graph(100),
        nx.lollipop_graph(5, 40),
        nx.complete_graph(7),
        nx.grid_2d_graph(5, 6),
        nx.disjoint_union(nx.petersen_graph(), nx.cycle_graph(9)),
        nx.relabel_nodes(nx.karate_club_graph(), str),
    ],
)
def test_cycle_basis(G):
    backend = ga.Graph.from_networkx(G)
    for root in [None, *list(G)[:3]]:
        cycles = nx.cycle_basis(backend, root)
        _check_basis(G, cycles, root)
        assert cycles == ga.cycle_basis(backend, root)


def test_cycle_basis_of_random_graphs():
    for seed in range(30):
        G = nx.gnm_random_graph(40, 10 + 3 * seed, seed=seed)
        _check_basis(G, nx.cycle_basis(G, root=seed, backend="graphblas"), seed)


def test_cycle_basis_of_a_grid_is_short():
    """If ties between parents went to the first, two neighbors' ways up would never meet."""
    n = 40
    lengths = list(map(len, nx.cycle_basis(nx.grid_2d_graph(n, n), backend="graphblas")))
    assert len(lengths) == (n - 1) ** 2
    assert sum(lengths) < 0.6 * n**3  # and n**3 with the first


def test_cycle_basis_errors():
    with pytest.raises(KeyError):
        nx.cycle_basis(nx.path_graph(3), root=7, backend="graphblas")
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.cycle_basis(nx.DiGraph([(0, 1)]), backend="graphblas")
    with pytest.raises(TypeError, match="undirected"):
        ga.cycle_basis(Matrix.from_coo([0], [1], True, nrows=2, ncols=2))
