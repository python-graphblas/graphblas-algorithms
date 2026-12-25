"""The group centralities against NetworkX: unweighted."""

import inspect

import networkx as nx
import pytest

from graphblas_algorithms import nxapi
from graphblas_algorithms.classes.digraph import to_graph

from .test_betweenness import GRAPHS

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


def check(name, G, S, **options):
    func = getattr(nx, name)
    assert outcome(func, G, S, **options, backend="graphblas") == outcome(func, G, S, **options)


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
    if name in NAMES or directed:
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


def test_closeness_with_a_negative_cycle():
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 1.0), (1, 2, -3.0), (2, 0, 1.0)])
    expected = outcome(nx.group_closeness_centrality, G, [0], weight="weight")
    assert expected[0] is ValueError
    ours = outcome(nx.group_closeness_centrality, G, [0], weight="weight", backend="graphblas")
    assert ours == expected


HAS_WF_IMPROVED = "wf_improved" in inspect.signature(nx.group_closeness_centrality).parameters


@pytest.mark.skipif(not HAS_WF_IMPROVED, reason="NetworkX 3.7 has no `wf_improved`")
@pytest.mark.parametrize("weight", [None, "weight"])
@pytest.mark.parametrize("graph", sorted(GRAPHS))
def test_closeness_without_wf_improved(graph, weight):
    G = GRAPHS[graph]()
    for S in [[], ["absent"], *groups(G).values()]:
        check("group_closeness_centrality", G, S, weight=weight, wf_improved=False)


def test_closeness_as_a_newer_networkx_asks_for_it():
    """With `wf_improved`, also where the installed NetworkX does not have it."""
    G = to_graph(nx.DiGraph([(3, 0), (0, 1), (1, 2)]))
    closeness = nxapi.group_closeness_centrality
    assert closeness(G, [0], wf_improved=True) == pytest.approx(1 / 3)
    assert closeness(G, [0], wf_improved=False) == 1
    assert closeness(G, [], wf_improved=True) == 0.0
    with pytest.raises(nx.NodeNotFound, match=r"The node\(s\) \{9\} are in S but not in G\."):
        closeness(G, [0, 9], wf_improved=True)
    # And as NetworkX 3.7 does
    assert closeness(G, [0]) == 3
    with pytest.raises(ValueError, match="sources must not be empty"):
        closeness(G, [])
    with pytest.raises(nx.NodeNotFound, match="Node 9 not found in graph"):
        closeness(G, [0, 9])


def test_closeness_on_a_larger_graph():
    G = nx.gnm_random_graph(300, 600, seed=7)
    D = nx.gnm_random_graph(300, 900, seed=8, directed=True)
    for H in (G, D):
        for S in ([0], list(range(0, 300, 7)), list(range(150))):
            check("group_closeness_centrality", H, S)
            check("group_degree_centrality", H, S)


@pytest.mark.parametrize("name", ["group_degree_centrality", *DIRECTED_NAMES])
def test_one_node_is_not_a_group(name):
    """NetworkX takes the items of the tuple for the members."""
    G = nx.DiGraph([("a", "b"), ("b", ("a", "b"))])
    with pytest.raises(TypeError, match=r"For one node, give \[\('a', 'b'\)\]"):
        getattr(nx, name)(G, ("a", "b"), backend="graphblas")
