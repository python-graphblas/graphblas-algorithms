import inspect

import networkx as nx
import pytest

from graphblas_algorithms import Graph, nxapi
from graphblas_algorithms.algorithms._chunks import normalize_chunksize
from graphblas_algorithms.interface import Dispatcher
from graphblas_algorithms.nxapi._utils import nbunch_keys

MANY = 10**12


@pytest.mark.parametrize(
    ("chunksize", "itemsize", "N", "expected"),
    [
        *((everything, 1, MANY, None) for everything in [None, "all", "", -1, "-1", "1 chunk"]),
        *((ten, 1, MANY, 10) for ten in [10, 10.0, "10", "10.", "10.0", "1_0 B", "1e1", "1e-2 kb"]),
        *((mega, 1, MANY, 1000**2) for mega in ["Mb", " mb"]),
        ("gib", 1, MANY, 1024**3),
        (10, 1, 10, None),
        ("1 MB", 1, 100, None),
        ("2 chunks", 1, 20, 10),
        ("3 chunks", 1, 20, 7),  # not 6, which makes four
        ("1 kb", 100, 1000, 10),
        ("1 b", 100, 1000, 1),  # one at a time if there is less memory than one takes, not all
        # A graph with no nodes, where a row takes no memory
        *((chunksize, 0, 0, None) for chunksize in ["256 MiB", "1 b", "2 chunks", 10]),
    ],
)
def test_normalize_chunksize(chunksize, itemsize, N, expected):
    assert normalize_chunksize(chunksize, itemsize, N) == expected


@pytest.mark.parametrize(
    ("chunksize", "error", "message"),
    [
        (object(), TypeError, "chunksize must be"),
        ("10 badbytes", ValueError, "as a bytes"),
        ("1bad0 TB", ValueError, "as a number"),
    ],
)
def test_a_chunksize_that_means_nothing(chunksize, error, message):
    with pytest.raises(error, match=message):
        normalize_chunksize(chunksize, 1, MANY)


CHUNKED = [
    ("all_pairs_shortest_path_length", "Graph"),
    ("all_pairs_shortest_path_length", "DiGraph"),
    ("all_pairs_bellman_ford_path_length", "Graph"),
    ("all_pairs_bellman_ford_path_length", "DiGraph"),
    ("square_clustering", "Graph"),
    ("square_clustering", "DiGraph"),
]


@pytest.mark.parametrize(("name", "cls"), CHUNKED, ids=[f"{n}-{c}" for n, c in CHUNKED])
@pytest.mark.parametrize("nodes", [[], ["only"]], ids=["empty", "one node"])
def test_the_chunked_names_answer_a_graph_with_no_edges(name, cls, nodes):
    """The empty graph, and a one-node control that the guard does not answer with nothing."""
    G = getattr(nx, cls)()
    G.add_nodes_from(nodes)
    expected = getattr(nx, name)(G)
    got = getattr(nx, name)(G, backend="graphblas")
    assert dict(got) == dict(expected)  # some are iterators


def test_nbunch_keys_keeps_a_repeat_once_when_asked():
    G = Graph.from_networkx(nx.path_graph(3))
    nbunch = [2, 0, 2, "absent", 0]
    assert nbunch_keys(G, nbunch) == [2, 0, 2, 0]
    assert nbunch_keys(G, nbunch, unique=True) == [2, 0]


@pytest.mark.parametrize(
    ("name", "args", "parameter"),
    [
        ("global_reaching_centrality", (), "weight"),
        ("local_reaching_centrality", (0,), "weight"),
    ],
)
def test_unsupported_parameters_are_declined(name, args, parameter):
    """By position or keyword, before a conversion."""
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
