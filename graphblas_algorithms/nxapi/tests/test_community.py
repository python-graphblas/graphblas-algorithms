import networkx as nx
import pytest

# not re-exported at NetworkX's top level
from networkx.algorithms.community import quality

SHAPES = {
    "path": lambda: nx.path_graph(4),
    "a self-loop": lambda: nx.Graph([(0, 0), (0, 1), (1, 2), (2, 3)]),
    "two self-loops": lambda: nx.Graph([(0, 0), (3, 3), (0, 1), (1, 2), (2, 3)]),
    "disconnected": lambda: nx.Graph([(0, 1), (2, 3)]),
    "directed": lambda: nx.path_graph(4, create_using=nx.DiGraph),
    "directed, a self-loop": lambda: nx.DiGraph([(0, 0), (0, 1), (1, 2), (2, 3)]),
}


@pytest.mark.parametrize("name", ["inter_community_edges", "intra_community_edges"])
@pytest.mark.parametrize("make", SHAPES.values(), ids=SHAPES)
def test_community_edge_counts_follow_networkx(make, name):
    """An undirected edge is counted once, and a self-loop in its block."""
    func = getattr(quality, name)
    partition = [{0, 1}, {2, 3}]
    assert func(make(), partition, backend="graphblas") == func(make(), partition)


def _outcome(func, *args, **kwargs):
    """The answer, or the exception's type and message."""
    try:
        return func(*args, **kwargs)
    except Exception as exc:
        return type(exc), str(exc)


@pytest.mark.parametrize(
    "partition",
    [
        lambda: [{0, 1}, {2}],
        lambda: [{0}, {1}, {2}],
        lambda: [{0, 1, 2}],
        lambda: [{0, 1}],
        lambda: [{0}, {1}],
        lambda: [{0, 1}, {1, 2}],
        lambda: [[0, 0], [1, 2]],
        lambda: [{0, 1}, {2, "absent"}],
        lambda: [{"a"}, {"b"}],
        list,
    ],
    ids=[
        "a partition",
        "a block per node",
        "one block",
        "a node left out",
        "two blocks, a node left out",
        "overlapping blocks",
        "a node twice in a block",
        "a block naming an absent node",
        "only absent nodes",
        "no blocks",
    ],
)
@pytest.mark.parametrize("make", [nx.Graph, nx.DiGraph])
def test_inter_community_edges_follows_networkx(make, partition):
    """The graph is restricted to the union of the blocks, which must then be a partition."""
    func = quality.inter_community_edges
    triangle = [(0, 1), (1, 2), (2, 0)]
    expected = _outcome(func, make(triangle), partition())
    assert _outcome(func, make(triangle), partition(), backend="graphblas") == expected
