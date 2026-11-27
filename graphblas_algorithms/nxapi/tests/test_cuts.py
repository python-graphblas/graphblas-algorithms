import networkx as nx
import pytest

SHAPES = {
    "a self-loop": lambda: nx.Graph([(0, 0), (0, 1), (1, 2), (2, 3)]),
    "directed": lambda: nx.path_graph(4, create_using=nx.DiGraph),
    "directed, a self-loop": lambda: nx.DiGraph([(0, 0), (0, 1), (1, 2), (2, 3)]),
}


@pytest.mark.parametrize(
    "name", ["volume", "normalized_cut_size", "conductance", "mixing_expansion"]
)
@pytest.mark.parametrize("make", SHAPES.values(), ids=SHAPES)
def test_cut_measures_count_edges_as_networkx_does(make, name):
    """A self-loop is in its node's degree twice; the edge count is not the stored count."""
    func = getattr(nx, name)
    args = ({0, 1},) if name == "volume" else ({0, 1}, {2, 3})
    assert func(make(), *args, backend="graphblas") == pytest.approx(func(make(), *args))


def _outcome(func, *args, **kwargs):
    """The answer, or the type of the exception it raised."""
    try:
        return func(*args, **kwargs)
    except Exception as exc:
        return type(exc)


def _weighted(edges, create_using=nx.Graph):
    G = create_using()
    G.add_weighted_edges_from(edges)
    return G


WEIGHTED = {
    "weighted": lambda: _weighted([(0, 1, 2.0), (1, 2, 5.0), (2, 3, 1.0)]),
    "weighted, a self-loop": lambda: _weighted(
        [(0, 0, 3.0), (0, 1, 2.0), (1, 2, 5.0), (2, 3, 1.0)]
    ),
    "weighted directed": lambda: _weighted(
        [(0, 1, 2.0), (1, 2, 5.0), (2, 1, 4.0), (1, 3, 3.0)], nx.DiGraph
    ),
    "weighted directed, a self-loop": lambda: _weighted(
        [(1, 1, 7.0), (0, 1, 2.0), (1, 2, 5.0), (1, 3, 3.0)], nx.DiGraph
    ),
}


@pytest.mark.parametrize(
    "name", ["volume", "normalized_cut_size", "conductance", "edge_expansion", "mixing_expansion"]
)
@pytest.mark.parametrize("make", WEIGHTED.values(), ids=WEIGHTED)
def test_weighted_cut_measures_follow_networkx(make, name):
    """A set with no outgoing weight divides by zero on both sides."""
    func = getattr(nx, name)
    args = ({0, 1},) if name == "volume" else ({0, 1}, {2, 3})
    expected = _outcome(func, make(), *args, weight="weight")
    got = _outcome(func, make(), *args, weight="weight", backend="graphblas")
    assert got == pytest.approx(expected)


HEAVY = {
    "star": lambda: _weighted([(0, 1, 2**62), (0, 2, 2**62), (0, 3, 2**62)]),
    "star and a leaf edge": lambda: _weighted(
        [(0, 1, 2**62), (0, 2, 2**62), (0, 3, 2**62), (1, 2, 2**62)]
    ),
    "directed star": lambda: _weighted(
        [(0, 1, 2**62), (0, 2, 2**62), (1, 2, 1), (2, 1, 1)], nx.DiGraph
    ),
}


@pytest.mark.parametrize(
    "name", ["normalized_cut_size", "conductance", "edge_expansion", "mixing_expansion"]
)
@pytest.mark.parametrize("make", HEAVY.values(), ids=HEAVY)
def test_float_cut_measures_add_integer_weights_in_floats(make, name):
    """Integer weights whose cut and volumes pass 2**63, which wrap in 64-bit integers."""
    func = getattr(nx, name)
    args = ({0}, set(make()) - {0})
    expected = func(make(), *args, weight="weight")
    assert func(make(), *args, weight="weight", backend="graphblas") == pytest.approx(expected)


def _square_with_a_chord():
    return nx.Graph([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("edge_expansion", ({0, 1, "absent"}, {2, 3, "gone"})),
        ("edge_expansion", ({0, "absent"},)),
        ("edge_expansion", ([0, 0],)),
        ("boundary_expansion", ({0, 1, "absent"},)),
        ("boundary_expansion", ([0, 0, 1],)),
        ("node_expansion", ([0, 0, 1],)),
    ],
    ids=[
        "edge, absent members",
        "edge, an absent member and T omitted",
        "edge, a repeat",
        "boundary, an absent member",
        "boundary, a repeat",
        "node, a repeat",
    ],
)
def test_expansions_divide_by_the_set_sizes_as_given(name, args):
    func = getattr(nx, name)
    expected = func(_square_with_a_chord(), *args)
    assert func(_square_with_a_chord(), *args, backend="graphblas") == pytest.approx(expected)
