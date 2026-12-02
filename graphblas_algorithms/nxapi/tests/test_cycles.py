"""The girth against NetworkX's."""

import math

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi
from graphblas_algorithms.algorithms import cycles
from graphblas_algorithms.interface import Dispatcher

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")


def same_as_networkx(G):
    got = nx.girth(G, backend="graphblas")
    want = nx.girth(G, backend="networkx")
    assert got == want
    assert type(got) is type(want)  # an int, or the float math.inf
    return got


def chord(n, k):
    G = nx.cycle_graph(n)
    G.add_edge(0, k)
    return G


GRAPHS = {
    "null": (nx.Graph, math.inf),
    "one node": (lambda: nx.empty_graph(1), math.inf),
    "isolated nodes": (lambda: nx.empty_graph(6), math.inf),
    "path": (lambda: nx.path_graph(9), math.inf),
    "star": (lambda: nx.star_graph(7), math.inf),
    "forest": (lambda: nx.disjoint_union(nx.balanced_tree(2, 3), nx.path_graph(4)), math.inf),
    "triangle": (lambda: nx.cycle_graph(3), 3),
    "square": (lambda: nx.cycle_graph(4), 4),
    "C7": (lambda: nx.cycle_graph(7), 7),
    "C50": (lambda: nx.cycle_graph(50), 50),
    "C51": (lambda: nx.cycle_graph(51), 51),
    "K5": (lambda: nx.complete_graph(5), 3),
    "K3,3": (lambda: nx.complete_bipartite_graph(3, 3), 4),
    "petersen": (nx.petersen_graph, 5),
    "heawood": (nx.heawood_graph, 6),
    "tutte-coxeter": (lambda: nx.LCF_graph(30, [-13, -9, 7, -7, 9, 13], 5), 8),
    "grid": (lambda: nx.grid_2d_graph(5, 6), 4),
    "hexagonal": (lambda: nx.hexagonal_lattice_graph(3, 4), 6),
    "triangle and square apart": (
        lambda: nx.disjoint_union(nx.cycle_graph(4), nx.cycle_graph(3)),
        3,
    ),
    "square and pentagon apart": (
        lambda: nx.disjoint_union(nx.cycle_graph(5), nx.cycle_graph(4)),
        4,
    ),
    "C20 with a chord making a triangle": (lambda: chord(20, 2), 3),
    "C20 with a chord making a pentagon": (lambda: chord(20, 4), 5),
    "C21 with a long chord": (lambda: chord(21, 10), 11),
    "lollipop": (lambda: nx.lollipop_graph(4, 30), 3),
    "a path beside a pentagon": (
        lambda: nx.disjoint_union(nx.path_graph(40), nx.cycle_graph(5)),
        5,
    ),
    "self-loop alone": (lambda: nx.Graph([(0, 0)]), 1),
    "self-loop on a tree": (lambda: nx.Graph([(0, 1), (1, 2), (2, 2)]), 1),
    "self-loop beside a triangle": (lambda: nx.Graph([(0, 1), (1, 2), (2, 0), (5, 5)]), 1),
    "mixed keys": (lambda: nx.Graph([("a", (1, 2)), ((1, 2), 3.5), (3.5, "a")]), 3),
}


@pytest.mark.parametrize("graph", list(GRAPHS))
def test_girth(graph):
    make, expected = GRAPHS[graph]
    G = make()
    assert same_as_networkx(G) == expected


def test_a_long_tail_reaches_its_cycle():
    G = nx.path_graph(40)
    nx.add_cycle(G, [39, 40, 41, 42, 43, 44])
    assert same_as_networkx(G) == 6


@pytest.mark.parametrize("seed", range(60))
def test_random_graphs(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 40))
    if seed % 3 == 0:
        k = int(rng.integers(0, min(n, 5)))
        G = nx.random_regular_graph(k, n + (n * k) % 2, seed=seed)
    elif seed % 3 == 1:
        G = nx.gnm_random_graph(n, int(rng.integers(0, 2 * n + 1)), seed=seed)
    else:
        G = (
            nx.random_labeled_tree(n, seed=seed)
            if hasattr(nx, "random_labeled_tree")
            else nx.path_graph(n)
        )
        for _ in range(int(rng.integers(0, 3))):
            G.add_edge(*rng.choice(n, 2).tolist())
    same_as_networkx(G)


def test_small_blocks(monkeypatch):
    # Walks taken a few at a time: a later block can find a shorter cycle, at the same level
    # (an odd one after an even one) or at a lower one.
    monkeypatch.setattr(cycles, "_BUDGET", 3)
    for G in [nx.petersen_graph(), nx.cycle_graph(17), chord(30, 12), nx.heawood_graph()]:
        same_as_networkx(G)
    square_then_triangle = nx.disjoint_union(nx.cycle_graph(4), nx.cycle_graph(3))
    assert same_as_networkx(square_then_triangle) == 3
    hexagon_then_pentagon = nx.disjoint_union(nx.cycle_graph(6), nx.cycle_graph(5))
    assert same_as_networkx(hexagon_then_pentagon) == 5
    nine_then_square = nx.disjoint_union(nx.cycle_graph(9), nx.cycle_graph(4))
    assert same_as_networkx(nine_then_square) == 4


def test_a_block_that_outgrows_the_budget_is_walked_again(monkeypatch):
    # Thin nodes first, so the blocks grow, then a triangle of hubs whose block overflows: its
    # walks are taken again in smaller blocks, not skipped.
    monkeypatch.setattr(cycles, "_BUDGET", 8)
    G = nx.cycle_graph(9)
    nx.add_cycle(G, [9, 10, 11])
    G.add_edges_from((hub, 12 + 6 * (hub - 9) + leaf) for hub in [9, 10, 11] for leaf in range(6))
    assert same_as_networkx(G) == 3


@pytest.mark.parametrize("kind", [nx.DiGraph, nx.MultiGraph])
def test_directed_and_multigraphs_raise_as_in_networkx(kind):
    G = kind([(0, 1), (1, 2), (2, 0)])
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.girth(G, backend="graphblas")
    if kind is nx.DiGraph:
        with pytest.raises(nx.NetworkXNotImplemented, match="not implemented for directed type"):
            nxapi.girth(ga.DiGraph.from_networkx(G))
    else:
        assert isinstance(Dispatcher.can_run("girth", (G,), {}), str)
