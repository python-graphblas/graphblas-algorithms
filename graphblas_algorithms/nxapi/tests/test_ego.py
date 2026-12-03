"""`ego_graph` returns a subgraph, so it keeps the input's edge data whatever `distance` says.

`distance` names the attribute the radius is measured in; NetworkX reads 1 for an edge
without it, so naming one the graph does not carry makes the radius a hop count.
"""

import math

import networkx as nx
import numpy as np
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
def test_a_negative_cycle_is_left_to_networkx(cls, edges, radius):
    """NetworkX's Dijkstra meets the cycle as a contradiction and raises ValueError."""
    G = cls()
    G.add_weighted_edges_from(edges)
    with pytest.raises(ValueError, match="Contradictory paths"):
        nx.ego_graph(G, 0, radius=radius, distance="weight")
    with pytest.raises(NotImplementedError):
        nx.ego_graph(G, 0, radius=radius, distance="weight", backend="graphblas")


def branched(directed, costs):
    """A graph whose edges carry "cost" as `costs` says, with graph data and an isolated node.

    A rebuilt graph cannot keep node data, so the backend declines a graph that has any.
    """
    G = nx.DiGraph() if directed else nx.Graph()
    G.graph["name"] = "branched"
    pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (5, 0)]
    values = {"varied": [1.0, 0.5, 2.0, 1.0, 1.5, 1.0], "equal": [1.0] * 6}.get(costs)
    for i, (u, v) in enumerate(pairs):
        G.add_edge(u, v, **({} if values is None else {"cost": values[i]}))
    G.add_node(6)  # reached by nothing
    return G


def everything(H):
    """A result's class, graph data, nodes and edges with their data; or its exception."""
    if isinstance(H, Exception):
        return type(H).__name__, str(H)
    H = Dispatcher.convert_to_nx(H)
    return (
        H.is_directed(),
        dict(H.graph),
        sorted(H.nodes(data=True)),
        sorted((u, v, sorted(d.items())) for u, v, d in H.edges(data=True)),
    )


def ego(G, **kwargs):
    try:
        return nx.ego_graph(G, 0, **kwargs)
    except Exception as exc:
        return exc


@pytest.mark.parametrize(
    "radius",
    [2.5, 2.0, 1.5, 0.5, 0.0, -0.5, -1.0, 2, math.inf, -math.inf, math.nan, np.float32(math.nan)],
    ids=repr,
)
@DISTANCES
@pytest.mark.parametrize("directed", [False, True], ids=["undirected", "directed"])
@pytest.mark.parametrize("costs", ["varied", "equal", "none"])
@pytest.mark.parametrize("center", [True, False])
@pytest.mark.parametrize("undirected", [False, True], ids=["", "undirected=True"])
def test_a_float_radius_as_networkx(radius, distance, directed, costs, center, undirected):
    """Each answer is NetworkX's: its nodes, edges, their data and the graph data.

    Without `distance` NetworkX steps while `radius > level`, so 2.5 reaches 3 edges out and
    NaN none. With it, Dijkstra drops a length `> radius`, so 2.5 reaches 2 edges out where
    each is 1 long, and NaN reaches every node.
    """
    kwargs = {"radius": radius, "center": center, "undirected": undirected}
    if distance is not None:
        kwargs["distance"] = distance
    expected = everything(ego(branched(directed, costs), **kwargs))
    assert everything(ego(branched(directed, costs), backend="graphblas", **kwargs)) == expected


@DISTANCES
@pytest.mark.parametrize("costs", ["varied", "none"])
@pytest.mark.parametrize(("radius", "reached"), [(10**400, 6), (-(10**400), 1)], ids=["+", "-"])
def test_an_int_radius_past_every_float(distance, costs, radius, reached):
    """No float holds it, so a conversion to one would raise OverflowError."""
    kwargs = {"radius": radius}
    if distance is not None:
        kwargs["distance"] = distance
    expected = everything(ego(branched(False, costs), **kwargs))
    assert len(expected[2]) == reached  # every node but the isolated one, or the center alone
    assert everything(ego(branched(False, costs), backend="graphblas", **kwargs)) == expected
