"""Undirected graphs that keep a data dict for each direction of a node pair.

NetworkX reads `D.to_undirected(as_view=True)[u][v]` as the edge u->v's data where that edge
exists, else v->u's. Where both edges exist and weigh differently, its algorithms read one
weight going from u and the other going from v. A `PlanarEmbedding` reports itself undirected
but keeps a half-edge each way, and NetworkX reads its degrees as a directed graph's. A matrix
of an undirected graph holds one value per pair and reproduces neither, so the conversion
declines them and NetworkX answers. A copy (`D.to_undirected()`, `nx.Graph(D)`) holds one dict
per pair and is served.
"""

import networkx as nx
import numpy as np
import pytest
from networkx.utils.backends import _registered_algorithms

from graphblas_algorithms import interface
from graphblas_algorithms.classes import Graph
from graphblas_algorithms.interface import Dispatcher

# name: (arguments after the graph, keyword arguments). Each reads the weights, and on
# `two_way(5.0, 1.0)` as a view, a single matrix value for the pair 0-1 changes its answer.
WEIGHTED = {
    "single_source_bellman_ford_path_length": ((1,), {}),
    "all_pairs_bellman_ford_path_length": ((), {}),
    "bellman_ford_path_length": ((1, 0), {}),
    "eccentricity": ((), {"weight": "weight"}),
    "clustering": ((), {"weight": "weight"}),
    "volume": (([1],), {"weight": "weight"}),
    "wiener_index": ((), {"weight": "weight"}),
    "floyd_warshall": ((), {}),
    "k_core": ((), {}),  # returns the graph with its edge data
}


def two_way(back=5.0, there=1.0, **more):
    """A DiGraph with edges 0->1 weighing `there` and 1->0 weighing `back`, then 1->2->3->0."""
    D = nx.DiGraph()
    D.add_nodes_from(range(4))
    D.add_edge(0, 1, weight=there)
    D.add_edge(1, 0, weight=back)
    D.add_edge(1, 2, weight=1.0)
    D.add_edge(2, 3, weight=1.0)
    D.add_edge(3, 0, weight=2.0)
    D.add_edge(2, 0, weight=4.0, **more)
    D.add_edge(0, 2, weight=4.0, **more)
    return D


def answer(name, G, backend=None):
    args, kwargs = WEIGHTED.get(name, ((), {}))
    if backend is not None:
        kwargs = {**kwargs, "backend": backend}
    result = _registered_algorithms[name](G, *args, **kwargs)
    result = Dispatcher.convert_to_nx(result)
    if isinstance(result, nx.Graph):
        edges = result.edges(data=True)
        return sorted((min(u, v), max(u, v), sorted(d.items())) for u, v, d in edges), list(result)
    if not isinstance(result, dict | float | int | np.generic):
        result = dict(result)
    return result


def by_graphblas(name, G):
    """(answer, None) from this backend, or (None, its reason for not serving `name` on `G`)."""
    try:
        return answer(name, G, backend="graphblas"), None
    except NotImplementedError as exc:
        return None, str(exc.__cause__ or exc)


def declined(name, G):
    return by_graphblas(name, G)[1]


def assert_served(name, G, *, compare=True):
    got, reason = by_graphblas(name, G)
    assert reason is None, reason
    if compare:
        expected = answer(name, G, backend="networkx")
        # weighted clustering takes cube roots, and differs from NetworkX in the last bits on
        # some platforms; the other names add and compare, which is exact
        assert got == (pytest.approx(expected, rel=1e-12) if name == "clustering" else expected)


# NetworkX's own all-pairs loops call single-source names, which meet the failed conversion
# NetworkX cached for the view, and say so.
@pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs are saved:UserWarning")
@pytest.mark.parametrize("name", WEIGHTED)
def test_networkx_answers_a_view_whose_two_directions_weigh_differently(name, backend_priority):
    V = two_way().to_undirected(as_view=True)
    expected = answer(name, V, backend="networkx")
    reason = declined(name, V)
    assert reason is not None
    assert "reads 'weight' as 1.0 from 0 to 1 and as 5.0 from 1 to 0" in reason
    kind = "generators" if name == "k_core" else "algos"
    with backend_priority(kind):
        assert answer(name, two_way().to_undirected(as_view=True)) == expected


def test_one_matrix_value_would_give_other_lengths():
    """Why: going 0 to 1 NetworkX reads 0->1's 1.0, and going 1 to 0 it reads 1->0's 5.0."""
    V = two_way().to_undirected(as_view=True)
    assert V[0][1]["weight"] == 1.0
    assert V[1][0]["weight"] == 5.0
    assert nx.single_source_bellman_ford_path_length(V, 0, backend="networkx")[1] == 1.0
    assert nx.single_source_bellman_ford_path_length(V, 1, backend="networkx")[0] == 4.0  # 1-2-3-0
    # a Graph of the edges as the view reports them holds one value per pair: 1.0 both ways
    G = nx.Graph(V.edges(data=True))
    assert nx.single_source_bellman_ford_path_length(G, 1, backend="networkx")[0] == 1.0


@pytest.mark.parametrize(
    ("there", "back"),
    [(1.0, 1.0), (3, 3), (float("nan"), float("nan"))],
    ids=["float", "int", "nan"],
)
@pytest.mark.parametrize("name", WEIGHTED)
def test_a_view_whose_two_directions_agree_is_served(name, there, back):
    # NetworkX's NaN answers differ from run to run of equal graphs
    assert_served(name, two_way(back, there).to_undirected(as_view=True), compare=there == back)


def test_a_missing_weight_reads_as_1():
    D = two_way(1, 1)
    del D[1][0]["weight"]
    assert_served("single_source_bellman_ford_path_length", D.to_undirected(as_view=True))
    D[0][1]["weight"] = 2
    assert declined("single_source_bellman_ford_path_length", D.to_undirected(as_view=True))


@pytest.mark.parametrize(
    ("there", "back"),
    [(1, 1.0), (1.0, np.float64(1.0)), (True, 1), (0.5, np.float32(0.5)), (1.0, 1.0 + 2**-52)],
    ids=["int and float", "float and np.float64", "bool and int", "float and float32", "ulp"],
)
def test_values_of_another_type_or_value_are_declined(there, back):
    """NetworkX's sums keep the type of what they add, so one type is read for both."""
    V = two_way(back, there).to_undirected(as_view=True)
    reason = declined("single_source_bellman_ford_path_length", V)
    assert reason is not None
    assert f"as {there!r} from 0 to 1 and as {back!r} from 1 to 0" in reason


def test_other_attributes_do_not_count_for_the_weight():
    """Pair 0-2 holds other data each way; only 'weight' is read."""
    D = two_way(1.0, 1.0, color="red")
    D[0][2]["color"] = "blue"
    assert_served("single_source_bellman_ford_path_length", D.to_undirected(as_view=True))


@pytest.mark.parametrize(
    "name", ["all_pairs_shortest_path_length", "degree_centrality", "triangles", "core_number"]
)
def test_an_unweighted_call_is_served(name):
    """A view's structure is symmetric: u is v's neighbor exactly when v is u's."""
    assert_served(name, two_way().to_undirected(as_view=True))


def test_a_pair_the_view_filters_out_does_not_count():
    V = two_way().to_undirected(as_view=True)
    name = "single_source_bellman_ford_path_length"
    for H in [V.subgraph([1, 2, 3]), V.edge_subgraph([(1, 2), (2, 3), (3, 0), (0, 2)])]:
        assert 1 in H
        assert_served(name, H)
    for H in [V.subgraph([0, 1, 2]), V.edge_subgraph([(0, 1)]), V.copy(as_view=True)]:
        assert declined(name, H) is not None


def test_views_over_directed_views():
    D = two_way()
    name = "single_source_bellman_ford_path_length"
    assert declined(name, D.reverse(copy=False).to_undirected(as_view=True)) is not None
    # without the edge 1->0 there is no pair to read two ways
    one_way = nx.subgraph_view(D, filter_edge=lambda u, v: (u, v) != (1, 0))
    assert_served(name, one_way.to_undirected(as_view=True))


def test_a_directed_view_of_the_view_is_served():
    """It reads each direction's dict as its own edge, as a DiGraph's matrix holds it."""
    H = two_way().to_undirected(as_view=True).to_directed(as_view=True)
    assert_served("single_source_bellman_ford_path_length", H)


@pytest.mark.parametrize("copy", ["to_undirected", "Graph"])
@pytest.mark.parametrize("name", WEIGHTED)
def test_copies_are_served(name, copy):
    """A copy keeps one dict per pair: both edges' data, the edge read later winning."""
    D = two_way()
    G = D.to_undirected() if copy == "to_undirected" else nx.Graph(D)
    assert G[0][1]["weight"] == 5.0  # 1->0 comes later in D's adjacency
    assert_served(name, G)


def planar_embedding():
    ok, P = nx.check_planarity(nx.cycle_graph(5))
    assert ok
    return P


@pytest.mark.parametrize(
    "name", ["degree_centrality", "core_number", "single_source_bellman_ford_path_length"]
)
def test_networkx_answers_a_planar_embedding(name, backend_priority):
    """NetworkX's degrees of it count both half-edges: in-degree plus out-degree."""
    P = planar_embedding()
    for u, v in P.edges:
        P[u][v]["weight"] = 1.0
    expected = answer(name, P, backend="networkx")
    assert "reports itself undirected" in declined(name, P)
    assert "reports itself undirected" in declined(name, P.subgraph([0, 1, 2]))
    P = nx.PlanarEmbedding(P)  # a graph of its own, whose cache holds no failed conversion
    with backend_priority("algos"):
        assert answer(name, P) == expected
    if name == "degree_centrality":
        assert expected == dict.fromkeys(range(5), 1.0)  # 4 half-edges over n - 1 = 4


def test_planar_embedding_is_refused_at_conversion():
    P = planar_embedding()
    assert isinstance(P, nx.DiGraph)
    assert not P.is_directed()
    with pytest.raises(NotImplementedError, match="PlanarEmbedding subclasses DiGraph"):
        Dispatcher.convert_from_nx(P)


def test_an_undirected_view_of_a_planar_embedding_reads_its_half_edges():
    """`PlanarEmbedding.to_undirected(as_view=True)` raises; a view made directly does not."""
    P = planar_embedding()
    for u, v in P.edges:
        P[u][v]["weight"] = 1.0
    V = nx.graphviews.generic_graph_view(P, nx.Graph)
    name = "single_source_bellman_ford_path_length"
    assert_served(name, V)
    P[0][1]["weight"] = 3.0
    assert "from 0 to 1" in declined(name, nx.graphviews.generic_graph_view(P, nx.Graph))
    assert isinstance(Dispatcher.convert_from_nx(nx.Graph(P), edge_attrs={"weight": 1}), Graph)


def test_an_ordinary_graph_is_not_scanned(monkeypatch):
    """Only a graph that views a directed graph has two dicts per pair to compare."""
    G = nx.Graph(two_way())

    def no_scan(*args, **kwargs):
        raise AssertionError("scanned")

    monkeypatch.setattr("graphblas_algorithms.interface._same_value", no_scan)
    assert isinstance(Dispatcher.convert_from_nx(G, edge_attrs={"weight": 1}), Graph)
    with pytest.raises(AssertionError, match="scanned"):
        Dispatcher.convert_from_nx(
            two_way(float(1), float(1)).to_undirected(as_view=True), edge_attrs={"weight": 1}
        )


def reciprocal_ring(n, differ=None):
    """A DiGraph of the cycle on n nodes with an edge each way, each pair's two edges equal.

    `differ` is a pair whose back edge weighs 100.0.
    """
    D = nx.DiGraph()
    for u in range(n):
        v = (u + 1) % n
        D.add_edge(u, v, weight=float(1 + u % 3))
        D.add_edge(v, u, weight=100.0 if differ == (u, v) else float(1 + u % 3))
    return D


def counted(monkeypatch):
    calls = []
    same_value = interface._same_value

    def count(a, b):
        calls.append((a, b))
        return same_value(a, b)

    monkeypatch.setattr("graphblas_algorithms.interface._same_value", count)
    return calls


def test_a_small_subview_is_served_and_declined_by_the_pairs_it_shows(monkeypatch):
    """The differing pair 500-501 is outside the first subview and inside the second."""
    name = "single_source_bellman_ford_path_length"
    V = reciprocal_ring(1000, differ=(500, 501)).to_undirected(as_view=True)
    assert declined(name, V) is not None
    assert_served(name, V.subgraph(range(10)))
    assert_served(name, V.edge_subgraph([(0, 1), (1, 2), (2, 3)]))
    assert declined(name, V.subgraph(range(499, 504))) is not None
    assert declined(name, V.edge_subgraph([(499, 500), (500, 501)])) is not None
    # the edge filter alone, over every node
    assert_served(name, nx.subgraph_view(V, filter_edge=lambda u, v: {u, v} != {500, 501}))


def test_the_check_compares_each_pair_the_view_shows_once(monkeypatch):
    calls = counted(monkeypatch)
    n = 1000
    V = reciprocal_ring(n).to_undirected(as_view=True)
    assert Dispatcher.convert_from_nx(V, edge_attrs={"weight": 1}) is not None
    assert len(calls) == n  # n pairs, each from one end
    calls.clear()
    Dispatcher.convert_from_nx(V.subgraph(range(10)), edge_attrs={"weight": 1})
    assert len(calls) == 9  # the path 0-1-...-9
    calls.clear()
    Dispatcher.convert_from_nx(V.edge_subgraph([(0, 1), (1, 2), (2, 3)]), edge_attrs={"weight": 1})
    assert len(calls) == 3


def test_a_view_of_a_directed_view_of_an_undirected_view_is_read_as_the_outer_view_reads_it():
    """The directed view between reads both directions from one dict; the outer view does not."""
    name = "single_source_bellman_ford_path_length"
    D = two_way()
    chains = {
        "plain": lambda D: D.to_undirected(as_view=True)
        .to_directed(as_view=True)
        .to_undirected(as_view=True),
        "reverse": lambda D: D.to_undirected(as_view=True)
        .to_directed(as_view=True)
        .reverse(copy=False)
        .to_undirected(as_view=True),
    }
    for chain in chains.values():
        G = chain(D)
        assert G[0][1]["weight"] != G[1][0]["weight"]
        assert declined(name, G) is not None
        assert declined(name, G.subgraph([0, 1, 2])) is not None
        assert_served(name, G.subgraph([1, 2, 3]))
        assert_served(name, chain(two_way(1.0, 1.0)))
    # NetworkX answers the declined chain
    G = chains["plain"](D)
    assert answer(name, G, backend="networkx") == answer(
        name, D.to_undirected(as_view=True), backend="networkx"
    )
