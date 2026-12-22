"""`ego_graph` returns a subgraph, so it keeps the input's edge data whatever `distance` says.

`distance` names the attribute the radius is measured in; NetworkX reads 1 for an edge
without it, so naming one the graph does not carry makes the radius a hop count.
"""

import networkx as nx
import pytest

from graphblas_algorithms import DiGraph, Graph, nxapi
from graphblas_algorithms.interface import Dispatcher

DISTANCES = pytest.mark.parametrize(
    "distance", [None, "cost", "missing"], ids=["no distance", "the attribute", "another name"]
)


def cost_path(directed=False):
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_edge(0, 1, cost=2.0)
    G.add_edge(1, 2, cost=3.0)
    G.add_edge(2, 3, cost=9.0)
    return G


def edges(H):
    H = Dispatcher.convert_to_nx(H)
    return sorted((u, v, dict(data)) for u, v, data in H.edges(data=True))


@pytest.mark.parametrize("radius", [1, 2, 3])
@DISTANCES
@pytest.mark.parametrize("directed", [False, True], ids=["undirected", "directed"])
def test_ego_graph_matches_networkx(distance, radius, directed):
    kwargs = {} if distance is None else {"distance": distance}
    expected = nx.ego_graph(cost_path(directed), 0, radius=radius, **kwargs)
    got = nx.ego_graph(cost_path(directed), 0, radius=radius, backend="graphblas", **kwargs)
    assert edges(got) == edges(expected)
    assert sorted(Dispatcher.convert_to_nx(got)) == sorted(expected)


@pytest.mark.parametrize("radius", [1, 3])
@DISTANCES
def test_undirected_follows_the_edges_both_ways(distance, radius):
    kwargs = {"radius": radius, "undirected": True}
    if distance is not None:
        kwargs["distance"] = distance
    expected = nx.ego_graph(cost_path(True), 2, **kwargs)
    got = nx.ego_graph(cost_path(True), 2, **kwargs, backend="graphblas")
    assert edges(got) == edges(expected)
    assert sorted(Dispatcher.convert_to_nx(got)) == sorted(expected)


def test_a_named_attribute_still_measures_the_radius():
    """The first edge alone is longer than the radius, so hops and distance disagree here."""
    weighted = nx.ego_graph(cost_path(), 0, radius=2, distance="cost")
    assert edges(weighted) != edges(nx.ego_graph(cost_path(), 0, radius=2))
    got = nx.ego_graph(cost_path(), 0, radius=2, distance="cost", backend="graphblas")
    assert edges(got) == edges(weighted)


@DISTANCES
def test_a_direct_call_with_a_networkx_graph_keeps_the_data(distance):
    kwargs = {} if distance is None else {"distance": distance}
    expected = nx.ego_graph(cost_path(), 0, radius=2, **kwargs)
    assert edges(nxapi.ego_graph(cost_path(), 0, radius=2, **kwargs)) == edges(expected)


@pytest.mark.parametrize("cls", [Graph, DiGraph], ids=["Graph", "DiGraph"])
def test_a_direct_call_with_a_converted_graph_keeps_the_data(cls):
    G = cls.from_networkx(cost_path(cls is DiGraph), weight="cost")
    expected = nx.ego_graph(cost_path(cls is DiGraph), 0, radius=2, distance="cost")
    assert edges(nxapi.ego_graph(G, 0, radius=2, distance="cost")) == edges(expected)


@pytest.mark.parametrize("distance", [None, "cost"], ids=["no distance", "distance"])
def test_an_absent_source_raises_node_not_found(distance):
    """NetworkX's message comes from its shortest-path helper, which `distance` chooses."""
    with pytest.raises(nx.NodeNotFound) as theirs:
        nx.ego_graph(cost_path(), "absent", distance=distance)
    with pytest.raises(nx.NodeNotFound) as ours:
        nx.ego_graph(cost_path(), "absent", distance=distance, backend="graphblas")
    assert str(ours.value) == str(theirs.value)


@pytest.mark.parametrize(
    ("cls", "edges"),
    [
        (nx.Graph, [(0, 1, 1.0), (0, 2, -1.0), (1, 2, 1.0), (2, 3, 1.0)]),
        (nx.Graph, [(0, 1, 1), (1, 2, -1)]),
        (nx.Graph, [(0, 1, -1.0), (1, 2, -1.0)]),
        (nx.DiGraph, [(0, 1, 1.0), (1, 2, -3.0), (2, 1, 1.0), (2, 0, 4.0)]),
        (nx.DiGraph, [(0, 0, -1.0), (0, 1, 1.0), (1, 0, 1.0)]),
        (nx.DiGraph, [(0, 1, 1.0), (1, 1, -1.0), (1, 0, 1.0)]),
    ],
    ids=["undirected", "undirected-int", "uniform", "directed", "self-loop", "far-self-loop"],
)
@pytest.mark.parametrize("radius", [1.0, 100.0])
def test_a_negative_cycle_raises_what_networkx_raises(cls, edges, radius):
    """NetworkX's Dijkstra meets the cycle as a contradiction and raises ValueError."""
    G = cls()
    G.add_weighted_edges_from(edges)
    with pytest.raises(ValueError, match="Contradictory paths") as theirs:
        nx.ego_graph(G, 0, radius=radius, distance="weight")
    with pytest.raises(ValueError, match="Contradictory paths") as ours:
        nx.ego_graph(G, 0, radius=radius, distance="weight", backend="graphblas")
    assert ours.value.args == theirs.value.args


@pytest.mark.parametrize("distance", [None, "cost", "missing"])
@pytest.mark.parametrize("radius", [-1, 0, 0.5, 1.5, 2.0, float("inf"), float("nan"), None])
def test_a_radius_may_be_a_float_or_none(radius, distance):
    """1.5 allows two edges as a number of hops, and one as a sum of lengths of 1."""
    G = nx.path_graph(6)
    nx.set_edge_attributes(G, 1, "cost")
    got = nx.ego_graph(G, 0, radius, distance=distance, backend="graphblas")
    assert sorted(got) == sorted(nx.ego_graph(G, 0, radius, distance=distance))


@pytest.mark.parametrize("weight", [0, 0.0, 0.1, 3, float("inf")])
@pytest.mark.parametrize("radius", [-1, 0, 0.6, 6, 7.5, float("inf"), float("nan")])
def test_a_radius_where_every_length_is_the_same(weight, radius):
    G = nx.path_graph(9)
    nx.set_edge_attributes(G, weight, "weight")
    got = nx.ego_graph(G, 0, radius, distance="weight", backend="graphblas")
    assert sorted(got) == sorted(nx.ego_graph(G, 0, radius, distance="weight"))
