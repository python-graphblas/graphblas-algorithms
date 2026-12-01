"""The group centralities against NetworkX: unweighted."""

import networkx as nx
import pytest

from graphblas_algorithms import nxapi
from graphblas_algorithms.interface import Dispatcher

from .test_betweenness import GRAPHS

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

NAMES = ["group_closeness_centrality", "group_degree_centrality"]
DIRECTED_NAMES = ["group_in_degree_centrality", "group_out_degree_centrality"]


def groups(G):
    nodes = list(G)
    return {
        "one": nodes[:1],
        "the last": nodes[-1:],
        "every other": nodes[::2],
        "all but one": nodes[1:],
        "a member twice": nodes[:2] + nodes[:1],
    }


def outcome(func, *args, **kwargs):
    """The value and its type, or the exception's type and message."""
    try:
        value = func(*args, **kwargs)
    except Exception as exc:
        return type(exc), str(exc)
    return type(value), value


def check(name, G, S):
    func = getattr(nx, name)
    assert outcome(func, G, S, backend="graphblas") == outcome(func, G, S)


# The in and out forms on directed graphs only: NetworkX refuses the rest before dispatching.
CASES = [
    (name, graph)
    for name in NAMES + DIRECTED_NAMES
    for graph in sorted(GRAPHS)
    if graph != "empty" and (name in NAMES or GRAPHS[graph]().is_directed())
]


@pytest.mark.parametrize(("name", "graph"), CASES)
@pytest.mark.parametrize("group", list(groups(nx.path_graph(3))))
def test_matches_networkx(name, graph, group):
    G = GRAPHS[graph]()
    check(name, G, groups(G)[group])


@pytest.mark.parametrize("name", NAMES + DIRECTED_NAMES)
def test_the_null_graph(name):
    for G in (nx.Graph(), nx.DiGraph()):
        if name in NAMES or G.is_directed():
            check(name, G, [])


@pytest.mark.parametrize("name", NAMES + DIRECTED_NAMES)
@pytest.mark.parametrize(
    "S", [[], ["absent"], [0, "absent", "missing"]], ids=["empty", "absent", "late"]
)
@pytest.mark.parametrize("directed", [True, False])
def test_refuses_as_networkx_does(name, S, directed):
    """An empty group, and a member the graph does not have, as NetworkX raises for them."""
    G = nx.path_graph(4, create_using=nx.DiGraph if directed else nx.Graph)
    if name in DIRECTED_NAMES and not directed:
        with pytest.raises(nx.NetworkXNotImplemented):
            getattr(nxapi, name)(G, S)
        return
    check(name, G, S)


@pytest.mark.parametrize("name", NAMES + DIRECTED_NAMES)
def test_every_node_in_the_group(name):
    """Degree divides by 0 and raises; closeness has nothing outside and is 0."""
    G = nx.cycle_graph(4, create_using=nx.DiGraph)
    check(name, G, list(G))


def test_a_group_that_cannot_be_reached():
    """Nothing outside reaches the group, so the sum is 0 and so is the result."""
    G = nx.DiGraph([(0, 1), (0, 2), (3, 4)])
    check("group_closeness_centrality", G, [3])
    check("group_closeness_centrality", G, [0])
    check("group_closeness_centrality", G, [1, 4])


def test_closeness_on_a_larger_graph():
    G = nx.gnm_random_graph(300, 600, seed=7)
    D = nx.gnm_random_graph(300, 900, seed=8, directed=True)
    for H in (G, D):
        for S in ([0], list(range(0, 300, 7)), list(range(150))):
            check("group_closeness_centrality", H, S)
            check("group_degree_centrality", H, S)


def test_closeness_declines_weight():
    G = nx.cycle_graph(5)
    nx.set_edge_attributes(G, 2.0, "weight")
    for args, kwargs in [(([0],), {"weight": "weight"}), (([0], "weight"), {})]:
        reason = Dispatcher.can_run("group_closeness_centrality", (G, *args), kwargs)
        assert isinstance(reason, str)
        with pytest.raises(NotImplementedError) as direct:
            nxapi.group_closeness_centrality(G, *args, **kwargs)
        assert str(direct.value) == reason
    assert Dispatcher.can_run("group_closeness_centrality", (G, [0]), {}) is True
