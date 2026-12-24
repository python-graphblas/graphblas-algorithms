import networkx as nx
import numpy as np
import pytest
from graphblas import monoid

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms import dag, exceptions


def random_dag(seed, weights):
    """A DAG whose node order and ids say nothing of its edges."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 40))
    order = rng.permutation(n).tolist()
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    for u, v in nx.gnp_random_graph(n, rng.choice([0.05, 0.2, 0.8]), seed=seed).edges:
        G.add_edge(order[u], order[v], weight=weights(rng))
    return G


WEIGHTS = {
    "int": lambda rng: int(rng.integers(-3, 10)),
    "float": lambda rng: float(rng.uniform(-1, 3)),
    "negative": lambda rng: -int(rng.integers(1, 5)),
}


@pytest.fixture(params=[0, 6, 512], ids=["GraphBLAS", "both", "Python"], autouse=True)
def few_edges(request, monkeypatch):
    """Walk the rounds in GraphBLAS, in Python, or in each by size."""
    monkeypatch.setattr(dag, "_FEW_EDGES", request.param)


@pytest.mark.parametrize("weights", WEIGHTS)
@pytest.mark.parametrize("seed", range(10))
def test_random_dags(seed, weights):
    G = random_dag(seed, WEIGHTS[weights])
    H = ga.DiGraph.from_networkx(G, weight="weight")
    assert nx.is_directed_acyclic_graph(H) is True
    assert [set(g) for g in nx.topological_generations(H)] == [
        set(g) for g in nx.topological_generations(G)
    ]
    position = {node: i for i, node in enumerate(nx.topological_sort(H))}
    assert len(position) == len(G)
    assert all(position[u] < position[v] for u, v in G.edges)
    for kwargs in [{}, {"weight": None}, {"weight": None, "default_weight": -2.5}]:
        expected = nx.dag_longest_path_length(G, **kwargs)
        assert nx.dag_longest_path_length(H, **kwargs) == pytest.approx(expected)
        path = nx.dag_longest_path(H, **kwargs)
        weight, default = kwargs.get("weight", "weight"), kwargs.get("default_weight", 1)
        total = sum(G.edges[edge].get(weight, default) for edge in nx.utils.pairwise(path))
        assert total == pytest.approx(expected)
        assert path


@pytest.mark.parametrize(
    "edges",
    [
        [(0, 0)],
        [(0, 1), (1, 0)],
        [(0, 1), (1, 2), (2, 1), (2, 3)],
        [(4, 5), (0, 1), (1, 2), (2, 0)],
    ],
    ids=["self-loop", "both ways", "in the middle", "in a later piece"],
)
def test_a_cycle(edges):
    G = nx.DiGraph(edges)
    H = ga.DiGraph.from_networkx(G)
    assert nx.is_directed_acyclic_graph(H) is False
    assert nx.algorithms.dag.has_cycle(H) is True
    for func in (nx.dag_longest_path, nx.dag_longest_path_length):
        with pytest.raises(nx.NetworkXUnfeasible):
            func(H)
    # The generations before the cycle come first, as in NetworkX.
    ours, theirs = [], []
    for graph, seen in [(H, ours), (G, theirs)]:
        with pytest.raises(nx.NetworkXUnfeasible):
            seen.extend(map(set, nx.topological_generations(graph)))
        with pytest.raises(nx.NetworkXUnfeasible):
            list(nx.topological_sort(graph))
    reached = ga.algorithms.topological_generations(H)
    assert reached.nvals == sum(map(len, theirs))
    with pytest.raises(exceptions.Unbounded):
        ga.algorithms.dag_longest_path_lengths(H)


HAS_WIDTH = pytest.mark.skipif(
    not hasattr(nx.algorithms.dag, "antichain_width"), reason="NetworkX before 3.7"
)


@pytest.mark.parametrize("seed", range(20))
def test_antichain_width_is_the_size_of_the_largest_antichain(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(0, 10))
    names = rng.permutation(list("abcdefghi")[:n]).tolist()
    G = nx.DiGraph()
    G.add_nodes_from(names)
    ends = np.sort(rng.integers(0, max(n, 1), (int(rng.integers(0, 2 * n + 1)), 2)))
    G.add_edges_from((names[i], names[j]) for i, j in ends.tolist() if i != j)
    width = ga.antichain_width(ga.DiGraph.from_networkx(G))
    assert width == max(map(len, nx.antichains(G)))
    assert type(width) is int


def test_antichain_width_of_chains_that_share_nodes():
    """Three nodes lead into a chain of four, and three out of it. Three paths go through it."""
    edges = [(i, 3) for i in range(3)] + [(3, 4), (4, 5), (5, 6)] + [(6, i) for i in (7, 8, 9)]
    G = ga.DiGraph.from_coo(*np.transpose(edges))
    assert ga.antichain_width(G) == ga.antichain_width(ga.transitive_closure(G)) == 3


@HAS_WIDTH
@pytest.mark.parametrize("seed", range(10))
def test_antichain_width(seed):
    G = random_dag(seed, WEIGHTS["negative"])
    width = nx.algorithms.dag.antichain_width
    expected = width(G)
    assert width(G, backend="graphblas") == width(ga.DiGraph.from_networkx(G)) == expected


@HAS_WIDTH
def test_antichain_width_refuses_what_networkx_does():
    width = nx.algorithms.dag.antichain_width
    assert width(ga.DiGraph.from_networkx(nx.DiGraph())) == 0
    for edges in ([(0, 0)], [(0, 1), (1, 2), (2, 1), (3, 4)]):
        with pytest.raises(nx.NetworkXUnfeasible, match="Graph contains a cycle"):
            width(ga.DiGraph.from_networkx(nx.DiGraph(edges)))
        with pytest.raises(exceptions.Unbounded, match="cycle"):
            ga.antichain_width(ga.DiGraph.from_networkx(nx.DiGraph(edges)))
    with pytest.raises(nx.NetworkXNotImplemented):
        width(ga.Graph.from_networkx(nx.path_graph(3)))


def test_the_null_graph():
    G = ga.DiGraph.from_networkx(nx.DiGraph())
    assert list(nx.topological_generations(G)) == list(nx.topological_sort(G)) == []
    assert nx.is_directed_acyclic_graph(G) is True
    assert nx.algorithms.dag.has_cycle(G) is False
    assert nx.dag_longest_path(G) == []
    assert nx.dag_longest_path_length(G) == 0


def test_undirected_graphs():
    G = ga.Graph.from_networkx(nx.path_graph(3))
    assert nx.is_directed_acyclic_graph(G) is False
    for func in (nx.topological_generations, nx.topological_sort):
        with pytest.raises(nx.NetworkXError, match="undirected"):
            list(func(G))
    with pytest.raises(nx.NetworkXError, match="undirected"):
        nx.algorithms.dag.has_cycle(G)
    for func in (nx.dag_longest_path, nx.dag_longest_path_length):
        with pytest.raises(nx.NetworkXNotImplemented):
            func(G)


def test_library_vectors_are_the_callers_to_change():
    G = ga.DiGraph.from_networkx(nx.path_graph(4, create_using=nx.DiGraph))
    generation = ga.algorithms.topological_generations(G)
    assert generation.to_dict() == {0: 0, 1: 1, 2: 2, 3: 3}
    generation.clear()
    assert ga.algorithms.is_acyclic(G)
    assert ga.algorithms.dag_longest_path_lengths(G).reduce(monoid.max).get() == 3


def test_longest_path_topo_order_settles_ties():
    G = nx.DiGraph([(0, 1), (0, 2)])
    H = ga.DiGraph.from_networkx(G)
    for order, path in [([0, 1, 2], [0, 1]), ([0, 2, 1], [0, 2]), ([0], [0])]:
        assert nx.dag_longest_path(G, topo_order=order) == path
        assert nx.dag_longest_path(H, topo_order=iter(order)) == path


def test_an_edge_of_nan_is_not_used():
    G = ga.DiGraph.from_coo([0, 1, 0, 3], [1, 2, 2, 4], [2.0, np.nan, 1.0, np.nan])
    assert ga.dag_longest_path_lengths(G).to_dense().tolist() == [0, 2, 1, 0, 0]
    assert ga.dag_longest_path(G) == [0, 1]


def test_large_unsigned_weights_are_not_rounded():
    G = ga.DiGraph.from_coo([0, 1], [2, 2], np.array([2**60 + 1, 2**60], np.uint64))
    assert ga.dag_longest_path(G) == [0, 2]


@pytest.mark.filterwarnings("error")
def test_infinite_weights_give_no_warning():
    G = ga.DiGraph.from_coo([0, 1, 1, 3], [1, 2, 3, 2], [np.inf, -np.inf, 1.0, 1.0])
    assert ga.dag_longest_path(G, ends=[2]) == [0, 1, 3, 2]  # inf - inf is NaN: not by 1 to 2
    G = ga.DiGraph.from_coo([0, 1], [1, 2], [1e308, 1e308])
    assert ga.dag_longest_path(G) == [0, 1, 2]
