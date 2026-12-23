"""The Wiener index and its relatives against NetworkX."""

import math

import networkx as nx
import pytest

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

UNDIRECTED = ["schultz_index", "gutman_index", "hyper_wiener_index"]
WEIGHTED = ["wiener_index", *UNDIRECTED]


def weighted(G, values):
    for (u, v), w in zip(G.edges, values, strict=False):
        G.edges[u, v]["weight"] = w
    return G


def plus_node(G, node):
    G.add_node(node)
    return G


GRAPHS = {
    "one node": lambda: nx.empty_graph(1),
    "one node self-loop": lambda: nx.Graph([(0, 0)]),
    "two joined": lambda: nx.Graph([(0, 1)]),
    "path": lambda: nx.path_graph(7),
    "cycle": lambda: nx.cycle_graph(9),
    "K3,4": lambda: nx.complete_bipartite_graph(3, 4),
    "petersen": nx.petersen_graph,
    "karate": nx.karate_club_graph,
    "self-loops": lambda: nx.Graph([(0, 0), (0, 1), (1, 1), (1, 2), (2, 3), (3, 3)]),
    "mixed keys": lambda: nx.Graph([("a", 1), (1, (2, 3)), ((2, 3), "a"), ("a", 2.5)]),
    "disconnected": lambda: nx.Graph([(0, 1), (2, 3)]),
    "isolated node": lambda: plus_node(nx.path_graph(3), 9),
    "weighted ints": lambda: weighted(nx.cycle_graph(8), [2, 7, 1, 8, 2, 8, 1, 8]),
    "weighted floats": lambda: weighted(nx.cycle_graph(7), [0.1, 0.7, 1.3, 0.2, 2.9, 0.4, 0.6]),
    "weighted, some edges without": lambda: weighted(nx.path_graph(6), [4, 2]),
    "directed path": lambda: nx.path_graph(5, create_using=nx.DiGraph),
    "directed cycle": lambda: weighted(nx.cycle_graph(5, create_using=nx.DiGraph), [1, 2, 3, 4, 5]),
    "directed both ways": lambda: nx.DiGraph([(0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 0)]),
}


def assert_same(got, want):
    """NetworkX's int or infinity exactly; a float within 1e-12 of NetworkX's."""
    assert type(got) is type(want)
    if isinstance(want, int) or math.isinf(want):
        assert got == want
    else:
        assert math.isclose(got, want, rel_tol=1e-12)


def cases():
    for graph, build in GRAPHS.items():
        directed = build().is_directed()
        for name in WEIGHTED:
            if directed and name != "wiener_index":
                continue  # NetworkX refuses before dispatching
            for weight in [None, "weight"]:
                yield name, graph, weight


@pytest.mark.parametrize(("name", "graph", "weight"), list(cases()))
def test_matches_networkx(name, graph, weight):
    G = GRAPHS[graph]()
    func = getattr(nx, name)
    kwargs = {} if weight is None else {"weight": weight}
    assert_same(func(G, backend="graphblas", **kwargs), func(G, **kwargs))


def test_a_directed_graphs_integer_lengths_are_summed_exactly():
    """Past 2**53 a float sum would round; NetworkX's Python integers do not."""
    G = nx.DiGraph(weighted(nx.path_graph(5), [2**50 + 1, 3, 2**50 + 7, 5]))
    got = nx.wiener_index(G, weight="weight", backend="graphblas")
    assert_same(got, nx.wiener_index(G, weight="weight"))
    G = nx.DiGraph(weighted(nx.path_graph(60), [2**53] * 59))
    assert_same(
        nx.wiener_index(G, weight="weight", backend="graphblas"),
        nx.wiener_index(G, weight="weight"),
    )
    G = nx.DiGraph(weighted(nx.path_graph(60), [2**53 + 1] + [2**53] * 58))
    with pytest.raises(OverflowError):
        nx.wiener_index(G, weight="weight", backend="graphblas")


def test_a_directed_graphs_large_float_lengths_are_summed():
    G = nx.cycle_graph(4, create_using=nx.DiGraph)
    nx.set_edge_attributes(G, 1e19, "weight")
    expected = nx.wiener_index(G, "weight")
    assert nx.wiener_index(G, "weight", backend="graphblas") == pytest.approx(expected)


@pytest.mark.parametrize("name", WEIGHTED)
def test_integer_lengths_whose_sum_passes_2_63_are_added_in_floats(name):
    G = weighted(nx.path_graph(40), [2**53] * 39)
    func = getattr(nx, name)
    assert_same(func(G, weight="weight", backend="graphblas"), func(G, weight="weight"))


@pytest.mark.parametrize("name", WEIGHTED)
def test_the_null_graph(name):
    for cls in (nx.Graph, nx.DiGraph) if name == "wiener_index" else (nx.Graph,):
        with pytest.raises(nx.NetworkXPointlessConcept, match="null graph"):
            getattr(nx, name)(cls(), backend="graphblas")


@pytest.mark.parametrize("name", WEIGHTED)
def test_a_negative_cycle_raises_as_networkxs_dijkstra_does(name):
    G = weighted(nx.path_graph(4), [1, -1, 2])
    with pytest.raises(ValueError, match="Contradictory paths found"):
        getattr(nx, name)(G, weight="weight", backend="graphblas")


def test_a_directed_negative_edge_without_a_negative_cycle_is_answered():
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 4), (1, 2, -2), (2, 0, 5), (0, 2, 1)])
    lengths = dict(nx.floyd_warshall(G, weight="weight"))
    expected = sum(d for row in lengths.values() for d in row.values())
    assert nx.wiener_index(G, weight="weight", backend="graphblas") == expected


@pytest.mark.parametrize("name", ["schultz_index", "gutman_index"])
def test_a_node_named_weight(name):
    """NetworkX passes `weight` into the dict of degrees, so there it raises TypeError."""
    G = nx.Graph([("weight", 1), (1, 2)])
    want = getattr(nx, name)(nx.path_graph(3))
    assert_same(getattr(nx, name)(G, backend="graphblas"), want)


@pytest.mark.parametrize("name", WEIGHTED)
def test_an_edge_of_nan_is_as_if_it_were_not_there(name):
    G = nx.cycle_graph(4)
    nx.set_edge_attributes(G, 1.5, "weight")
    G.add_edge(0, 2, weight=math.nan)
    G.add_edge(3, 3, weight=math.nan)
    without = G.copy()
    without.remove_edges_from([(0, 2), (3, 3)])
    func = getattr(nx, name)
    want = func(without, weight="weight")
    assert func(G, weight="weight", backend="graphblas") == pytest.approx(want)
