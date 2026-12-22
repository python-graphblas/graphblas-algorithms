import inspect

import networkx as nx
import pytest

from graphblas_algorithms import Graph, nxapi
from graphblas_algorithms.interface import Dispatcher
from graphblas_algorithms.nxapi._utils import nbunch_keys
from graphblas_algorithms.utils import normalize_chunksize


def test_normalize_chunksize():
    assert normalize_chunksize(None) is None
    assert normalize_chunksize("all") is None
    assert normalize_chunksize("") is None
    assert normalize_chunksize(-1) is None
    assert normalize_chunksize("-1") is None
    assert normalize_chunksize(10, N=10) is None
    assert normalize_chunksize("1 MB", N=100) is None
    assert normalize_chunksize("1 chunk") is None
    assert normalize_chunksize("2 chunks", N=20) == 10
    assert normalize_chunksize(10) == 10
    assert normalize_chunksize(10.0) == 10
    assert normalize_chunksize("10") == 10
    assert normalize_chunksize("10.0") == 10
    assert normalize_chunksize("1_0 B") == 10
    assert normalize_chunksize("1e1") == 10
    assert normalize_chunksize("1e-2 kb") == 10
    assert normalize_chunksize("Mb") == 1000**2
    assert normalize_chunksize(" mb") == 1000**2
    assert normalize_chunksize("gib") == 1024**3
    with pytest.raises(TypeError, match="chunksize must be"):
        normalize_chunksize(object())
    with pytest.raises(ValueError, match="as a bytes"):
        normalize_chunksize("10 badbytes")
    with pytest.raises(ValueError, match="as a number"):
        normalize_chunksize("1bad0 TB")
    with pytest.raises(TypeError, match="N argument is required"):
        normalize_chunksize("10 chunks")


def test_a_graph_with_no_nodes_has_nothing_to_chunk():
    """An item size of zero (`len(G) * itemsize` for no nodes) or no items: one chunk."""
    assert normalize_chunksize("256 MiB", 0, 0) is None
    assert normalize_chunksize("1 MiB", itemsize=0) is None
    assert normalize_chunksize("1 b", itemsize=0) is None
    assert normalize_chunksize("2 chunks", itemsize=0, N=0) is None
    assert normalize_chunksize(10, itemsize=0, N=0) is None
    # A real item size still splits.
    assert normalize_chunksize("1 kb", itemsize=100, N=1000) == 10


CHUNKED = [
    ("all_pairs_shortest_path_length", "Graph"),
    ("all_pairs_shortest_path_length", "DiGraph"),
    ("all_pairs_bellman_ford_path_length", "Graph"),
    ("all_pairs_bellman_ford_path_length", "DiGraph"),
    ("square_clustering", "Graph"),  # declined for a DiGraph
]


@pytest.mark.parametrize(("name", "cls"), CHUNKED, ids=[f"{n}-{c}" for n, c in CHUNKED])
@pytest.mark.parametrize("nodes", [[], ["only"]], ids=["empty", "one node"])
def test_the_chunked_names_answer_a_graph_with_no_edges(name, cls, nodes):
    """The empty graph, and a one-node control that the guard does not answer with nothing."""
    G = getattr(nx, cls)()
    G.add_nodes_from(nodes)
    expected = getattr(nx, name)(G)
    got = getattr(nx, name)(G, backend="graphblas")
    assert dict(expected) == {
        k: dict(v) if hasattr(v, "items") else v for k, v in dict(got).items()
    }


def test_nbunch_keys_keeps_a_repeat_once_when_asked():
    G = Graph.from_networkx(nx.path_graph(3))
    nbunch = [2, 0, 2, "absent", 0]
    assert nbunch_keys(G, nbunch) == [2, 0, 2, 0]
    assert nbunch_keys(G, nbunch, unique=True) == [2, 0]


@pytest.mark.parametrize(
    ("name", "args", "parameter"),
    [
        ("betweenness_centrality", (), "weight"),
        ("betweenness_centrality_subset", ([0], [1]), "weight"),
        ("edge_betweenness_centrality", (), "weight"),
        ("edge_betweenness_centrality_subset", ([0], [1]), "weight"),
        ("group_closeness_centrality", ([0],), "weight"),
        ("global_reaching_centrality", (), "weight"),
        ("local_reaching_centrality", (0,), "weight"),
    ],
)
def test_unsupported_parameters_are_declined(name, args, parameter):
    """By position or keyword, before a conversion, and on a direct call."""
    if parameter not in inspect.signature(getattr(nx, name)).parameters:
        pytest.skip("this NetworkX does not have the parameter")
    G = nx.path_graph(3)
    func = getattr(nxapi, name)
    position = list(inspect.signature(func).parameters).index(parameter)
    assert Dispatcher.can_run(name, (G, *args), {parameter: None}) is True
    calls = [((G, *args), {parameter: "x"})]
    if inspect.signature(func).parameters[parameter].kind is not inspect.Parameter.KEYWORD_ONLY:
        calls.append(((G, *args, *[None] * (position - len(args) - 1), "x"), {}))
    for call_args, kwargs in calls:
        reason = Dispatcher.can_run(name, call_args, kwargs)
        assert reason == f"`{parameter}` is not supported"
        with pytest.raises(NotImplementedError, match=parameter):
            func(*call_args, **kwargs)


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("betweenness_centrality", ()),
        ("betweenness_centrality_subset", ([0], [3])),
        ("edge_betweenness_centrality", ()),
        ("edge_betweenness_centrality_subset", ([0], [3])),
        ("group_closeness_centrality", ([0],)),
    ],
)
def test_a_weight_that_changes_nothing_is_served(name, args):
    """An unweighted graph, values under another name, and weights that are all 1."""
    func = getattr(nx, name)
    plain = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (3, 4)])
    costs = plain.copy()
    nx.set_edge_attributes(costs, 5, "cost")
    ones = plain.copy()
    nx.set_edge_attributes(ones, 1.0, "weight")
    graphs = [
        (plain, Graph.from_networkx(plain)),
        (costs, Graph.from_networkx(costs, weight="cost")),
        (ones, Graph.from_networkx(ones, weight="weight")),
    ]
    for G, backend_graph in graphs:
        assert func(backend_graph, *args, weight="weight") == pytest.approx(
            func(G, *args, weight="weight")
        )
    weighted = plain.copy()
    nx.set_edge_attributes(weighted, 2, "weight")
    for G in (plain, Graph.from_networkx(weighted, weight="weight")):
        assert Dispatcher.can_run(name, (G, *args), {"weight": "weight"}) == (
            "`weight` is not supported"
        )
