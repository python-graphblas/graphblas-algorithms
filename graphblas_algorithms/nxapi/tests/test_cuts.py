import networkx as nx
import pytest
from graphblas import Vector

import graphblas_algorithms as ga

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
    """The answer, or the exception's type and message."""
    try:
        return func(*args, **kwargs)
    except ZeroDivisionError:
        return ZeroDivisionError  # its message differs for int and float before Python 3.14
    except Exception as exc:
        return type(exc), str(exc)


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


@pytest.mark.parametrize(
    "nodes",
    [
        lambda: [0, "absent"],
        lambda: ["absent"],
        list,
        lambda: "absent",
        lambda: [0, 0],
        lambda: [0, 2, 0, 3, 3],
        lambda: iter([0, "absent", 3]),
        lambda: 99,
        lambda: [[1]],
    ],
    ids=[
        "one present one absent",
        "only an absent node",
        "empty",
        "a string, a sequence of characters",
        "a repeat",
        "two repeats",
        "an iterator",
        "a non-iterable absent node",
        "an unhashable member",
    ],
)
@pytest.mark.parametrize("weight", [None, "weight"])
@pytest.mark.parametrize(
    "make",
    [_square_with_a_chord, WEIGHTED["weighted directed, a self-loop"]],
    ids=["undirected", "directed"],
)
def test_volume_nbunch_follows_networkx(make, weight, nodes):
    """A degree view over the nbunch skips an absent member and counts a repeat each time."""
    expected = _outcome(nx.volume, make(), nodes(), weight=weight)
    got = _outcome(nx.volume, make(), nodes(), weight=weight, backend="graphblas")
    assert got == pytest.approx(expected)


@pytest.mark.parametrize(
    "args",
    [([0, 0],), ([0, 0, 1], [2, 3]), ([0, 1], [2, 2, 3]), ([0, "absent", 0], [3, 3])],
    ids=["S repeated, T omitted", "S repeated", "T repeated", "both, an absent member"],
)
@pytest.mark.parametrize("weight", [None, "weight"])
@pytest.mark.parametrize("name", ["normalized_cut_size", "conductance"])
@pytest.mark.parametrize(
    "make",
    [lambda: nx.path_graph(4), WEIGHTED["weighted directed, a self-loop"]],
    ids=["path", "directed"],
)
def test_volume_of_each_set_counts_its_repeats(make, name, weight, args):
    """These divide by the volumes of S and T as given, a repeated member each time."""
    func = getattr(nx, name)
    expected = _outcome(func, make(), *args, weight=weight)
    assert _outcome(func, make(), *args, weight=weight, backend="graphblas") == pytest.approx(
        expected
    )


@pytest.mark.parametrize(
    "nodes", [[0, "absent"], ["absent", 0], [[1]]], ids=["absent", "absent first", "unhashable"]
)
@pytest.mark.parametrize(
    "make",
    [_square_with_a_chord, lambda: nx.cycle_graph(3, create_using=nx.DiGraph)],
    ids=["undirected", "directed"],
)
def test_node_expansion_raises_for_an_absent_member(make, nodes):
    """It reads each member's neighbors, so it raises where the cut measures skip."""
    expected = _outcome(nx.node_expansion, make(), nodes)
    got = _outcome(nx.node_expansion, make(), nodes, backend="graphblas")
    assert got == expected


DIRECTED = {
    "path": lambda: nx.path_graph(4, create_using=nx.DiGraph),
    "cycle": lambda: nx.cycle_graph(3, create_using=nx.DiGraph),
    "a self-loop": lambda: nx.DiGraph([(0, 0), (0, 1), (1, 2), (2, 0)]),
    "one node": lambda: nx.empty_graph(1, create_using=nx.DiGraph),
    "weighted": lambda: _weighted([(0, 1, 1.0), (1, 2, 2.0), (2, 0, 3.0)], nx.DiGraph),
    "undirected": lambda: nx.path_graph(4),
}


@pytest.mark.parametrize("name", ["edge_expansion", "conductance", "normalized_cut_size"])
@pytest.mark.parametrize("make", DIRECTED.values(), ids=DIRECTED)
def test_an_omitted_second_set_follows_networkx(make, name):
    """NetworkX fills an omitted T with the nodes not in S."""
    func = getattr(nx, name)
    kwargs = {"weight": "weight"} if make is DIRECTED["weighted"] else {}
    expected = _outcome(func, make(), [0], **kwargs)
    assert _outcome(func, make(), [0], backend="graphblas", **kwargs) == pytest.approx(expected)


def test_cut_size_of_a_digraph_with_an_omitted_second_set():
    """The complement of S, as NetworkX documents; NetworkX itself raises TypeError."""
    G = DIRECTED["cycle"]()
    assert nx.cut_size(G, [0], backend="graphblas") == nx.cut_size(G, [0], [1, 2])


def test_edge_expansion_with_an_omitted_second_set_on_a_digraph():
    assert nx.edge_expansion(DIRECTED["path"](), [0], backend="graphblas") == 1.0
    assert nx.edge_expansion(DIRECTED["cycle"](), [0], backend="graphblas") == 2.0
    G = DIRECTED["weighted"]()
    assert nx.edge_expansion(G, [0], weight="weight", backend="graphblas") == 4.0
    with pytest.raises(ZeroDivisionError):
        nx.edge_expansion(DIRECTED["one node"](), [0], backend="graphblas")


@pytest.mark.parametrize("create_using", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize(
    ("S", "T"),
    [([0, 1], None), ([0, 1], [2, 3]), ([0, 1, 2], [1, 2, 3]), ([0, 1, 2, 3], [0, 1, 2, 3])],
    ids=["T omitted", "disjoint", "overlapping", "every node twice"],
)
def test_an_edge_between_two_sets_is_found_once(create_using, S, T):
    """Node 3 has no edge out in the digraph, and an edge can have both ends in both sets."""
    G = create_using([(0, 1), (1, 2), (0, 2), (2, 3), (2, 2)])
    expected = nx.edge_boundary(G, S, T)
    got = nx.edge_boundary(G, S, T, backend="graphblas")
    if create_using is nx.Graph:
        expected, got = (map(frozenset, edges) for edges in (expected, got))
    assert sorted(map(sorted, got)) == sorted(map(sorted, expected))
    if T is not None:
        assert nx.cut_size(G, S, T, backend="graphblas") == nx.cut_size(G, S, T)


@pytest.mark.parametrize(
    "name", ["conductance", "cut_size", "mixing_expansion", "normalized_cut_size"]
)
def test_the_library_takes_the_rest_as_the_second_set(name):
    G = ga.Graph.from_networkx(nx.barbell_graph(3, 0))
    S, rest = G.set_to_vector({0, 1}), G.set_to_vector({2, 3, 4, 5})
    func = getattr(ga.algorithms, name)
    assert func(G, S) == func(G, S, rest) > 0


@pytest.mark.parametrize(
    "name", ["conductance", "cut_size", "mixing_expansion", "normalized_cut_size"]
)
def test_the_library_reads_only_the_structure_of_a_set(name):
    G = ga.Graph.from_networkx(nx.path_graph(4))
    func = getattr(ga.algorithms, name)
    expected = func(G, Vector.from_coo([0, 1], True, size=4), Vector.from_coo([2, 3], True, size=4))
    S, T = Vector.from_coo([0, 1], [True, False]), Vector.from_coo([2, 3], [0, 5])
    S.resize(4)
    assert func(G, S, T) == expected
