import networkx as nx
import pytest


def _outcome(func, *args, **kwargs):
    """The answer as a plain dict, or the exception's type and message."""
    try:
        rv = func(*args, **kwargs)
    except Exception as exc:
        return type(exc), str(exc)
    return dict(rv) if hasattr(rv, "keys") else rv


def _with_isolated_node():
    G = nx.DiGraph([(0, 1), (1, 0), (1, 2)])
    G.add_node(9)
    return G


@pytest.mark.parametrize(
    "make",
    [
        lambda: nx.DiGraph([(0, 1), (1, 2)]),
        lambda: nx.DiGraph([(0, 1), (1, 0)]),
        lambda: nx.DiGraph([(0, 1), (1, 0), (1, 2)]),
        lambda: nx.DiGraph([(0, 0), (0, 1)]),
        _with_isolated_node,
    ],
    ids=["none reciprocal", "all reciprocal", "mixed", "a self-loop", "an isolated node"],
)
def test_reciprocity_follows_networkx(make):
    """An isolated node is reported, with None, as NetworkX reports it."""
    nodes = list(make())
    assert nx.overall_reciprocity(make(), backend="graphblas") == nx.overall_reciprocity(make())
    got = nx.reciprocity(make(), nodes, backend="graphblas")
    assert dict(got) == nx.reciprocity(make(), nodes)


@pytest.mark.parametrize(
    "nodes",
    [
        lambda: [0, "absent"],
        lambda: ["absent"],
        list,
        lambda: "absent",
        lambda: [0, 0, 9],
        lambda: iter([0, 9, "absent"]),
        lambda: 0,
        lambda: 9,
        lambda: 99,
        lambda: [[1]],
    ],
    ids=[
        "one present one absent",
        "only an absent node",
        "empty",
        "a string, a sequence of characters",
        "a repeat",
        "an iterator",
        "a present node",
        "an isolated node",
        "a non-iterable absent node",
        "an unhashable member",
    ],
)
@pytest.mark.parametrize("make", [_with_isolated_node, nx.DiGraph], ids=["four nodes", "null"])
def test_reciprocity_nbunch_follows_networkx(make, nodes):
    got = _outcome(nx.reciprocity, make(), nodes(), backend="graphblas")
    assert got == _outcome(nx.reciprocity, make(), nodes())
