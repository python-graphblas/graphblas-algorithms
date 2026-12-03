"""laplacian_centrality against NetworkX.

The keys, their order, the errors and the value types must be NetworkX's exactly. The values must
be too when the weights are integers (NetworkX's sums are then exact, and so are this backend's
below 2**53); with float weights they agree to within 1e-12 of the graph's Laplacian energy,
since NetworkX subtracts two energies and keeps the rounding of the whole. Each call is made by
name with `backend="graphblas"` and with this backend first in NetworkX's priority, where a
decline must reach NetworkX's own answer.
"""

import math
from contextlib import contextmanager

import networkx as nx
import numpy as np
import pytest

pytestmark = pytest.mark.filterwarnings(
    "ignore:Note. conversions to backend graphs",
    "ignore:invalid value encountered",
    "ignore:overflow encountered",
)

# A relative tolerance; the absolute one is this times the energy (unnormalized) or this.
TOLERANCE = 1e-12


@contextmanager
def graphblas_first():
    """Put this backend first for algorithms; a decline goes to NetworkX."""
    config = nx.config
    saved = list(config.backend_priority.algos), config.fallback_to_nx
    config.backend_priority.algos = ["graphblas"]
    config.fallback_to_nx = False
    try:
        yield
    finally:
        config.backend_priority.algos, config.fallback_to_nx = saved


def energy(G, weight="weight"):
    """NetworkX's full Laplacian energy of an undirected `G`."""
    return float(np.sum(nx.laplacian_matrix(G, weight=weight, backend="networkx").toarray() ** 2))


def assert_same(got, expected, *, exact, scale):
    assert list(got) == list(expected)
    assert [type(value) for value in got.values()] == [type(v) for v in expected.values()]
    for node, value in expected.items():
        if math.isnan(value):
            assert math.isnan(got[node]), node
        elif exact:
            assert got[node] == value, node
        else:
            assert got[node] == pytest.approx(value, rel=TOLERANCE, abs=TOLERANCE * scale), node


def served(G, *, exact=False, **kwargs):
    """laplacian_centrality by this backend, both ways, checked against NetworkX's."""
    expected = nx.laplacian_centrality(G, backend="networkx", **kwargs)
    weight = kwargs.get("weight", "weight")
    scale = 1.0 if kwargs.get("normalized", True) or len(G) == 0 else max(1.0, energy(G, weight))
    got = nx.laplacian_centrality(G, backend="graphblas", **kwargs)
    assert_same(got, expected, exact=exact, scale=scale)
    G.__networkx_cache__.clear()
    with graphblas_first():
        assert_same(nx.laplacian_centrality(G, **kwargs), expected, exact=exact, scale=scale)
    return got, expected


def raised(G, error, match=None, **kwargs):
    """The error NetworkX raises, raised by this backend too, both ways."""
    with pytest.raises(error, match=match):
        nx.laplacian_centrality(G, backend="networkx", **kwargs)
    with pytest.raises(error, match=match):
        nx.laplacian_centrality(G, backend="graphblas", **kwargs)
    G.__networkx_cache__.clear()
    with graphblas_first(), pytest.raises(error, match=match):
        nx.laplacian_centrality(G, **kwargs)


def left_to_networkx(G, reason, **kwargs):
    """Declined: the backend says why, and NetworkX's answer (or error) comes back."""
    from graphblas_algorithms.interface import Dispatcher

    try:
        expected = ("value", nx.laplacian_centrality(G, backend="networkx", **kwargs))
    except Exception as e:
        expected = ("error", type(e), str(e))
    declined = Dispatcher.can_run("laplacian_centrality", (G,), kwargs)
    if declined is True:  # declined once converted
        with pytest.raises(NotImplementedError) as info:
            nx.laplacian_centrality(G, backend="graphblas", **kwargs)
        declined = str(info.value.__cause__)
    assert reason in declined
    G.__networkx_cache__.clear()
    with graphblas_first():
        try:
            got = ("value", nx.laplacian_centrality(G, **kwargs))
        except Exception as e:
            got = ("error", type(e), str(e))
    if expected[0] == "value" and got[0] == "value":
        assert list(got[1]) == list(expected[1])
        assert all(
            (math.isnan(a) and math.isnan(b)) or a == b
            for a, b in zip(got[1].values(), expected[1].values(), strict=True)
        )
    else:
        assert got == expected


def random_graph(seed):
    """A random undirected graph: weights of one of several kinds, self-loops, isolated nodes.

    Kinds by seed: unweighted, small integers of both signs, floats of both signs, positive
    floats with some edges missing the attribute, integer-valued floats.
    """
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 41))
    p = float(rng.choice([0.03, 0.1, 0.2, 0.4]))
    kind = seed % 5
    G = nx.Graph()
    G.add_nodes_from(rng.permutation(n).tolist())
    for u in range(n):
        for v in range(u, n):
            if rng.random() >= (p / 3 if u == v else p):
                continue
            if kind == 0:
                G.add_edge(u, v)
            elif kind == 1:
                G.add_edge(u, v, weight=int(rng.integers(-5, 10)))
            elif kind == 2:
                G.add_edge(u, v, weight=float(rng.normal(1.0, 2.0)))
            elif kind == 3:
                if rng.random() < 0.2:
                    G.add_edge(u, v, other=1)
                else:
                    G.add_edge(u, v, weight=float(rng.uniform(0.1, 3.0)))
            else:
                G.add_edge(u, v, weight=float(rng.integers(-3, 8)))
    labels = seed % 3
    if labels == 1:
        G = nx.relabel_nodes(G, {node: f"n{node}" for node in G})
    elif labels == 2:
        G = nx.relabel_nodes(G, {node: (node % 4, node) for node in G})
    return G, kind


def _random_nodelist(G, rng):
    nodes = list(G)
    count = int(rng.integers(0, len(nodes) + 1))
    return [nodes[i] for i in rng.permutation(len(nodes))[:count].tolist()]


def checked(G, *, exact=False, **kwargs):
    """`served` where NetworkX answers, `raised` where it raises."""
    try:
        nx.laplacian_centrality(G, backend="networkx", **kwargs)
    except ZeroDivisionError:
        raised(G, ZeroDivisionError, **kwargs)
    else:
        served(G, exact=exact, **kwargs)


@pytest.mark.parametrize("seed", range(330))
def test_random_graphs(seed):
    G, kind = random_graph(seed)
    nodelist = _random_nodelist(G, np.random.default_rng(10_000 + seed))
    exact = kind in {0, 1, 4}
    for normalized in (True, False):
        checked(G, normalized=normalized, exact=exact)
        checked(G, normalized=normalized, nodelist=nodelist, exact=exact)
    checked(G, weight=None, exact=True)


@pytest.mark.parametrize(
    "G",
    [
        nx.path_graph(200),
        nx.star_graph(150),
        nx.complete_graph(60),
        nx.gnm_random_graph(300, 900, seed=1),
        nx.barabasi_albert_graph(300, 3, seed=2),
        nx.karate_club_graph(),
    ],
    ids=["path", "star", "complete", "gnm", "barabasi-albert", "karate"],
)
def test_larger_graphs(G):
    for normalized in (True, False):
        served(G, normalized=normalized, exact=True, weight=None)
        served(G, normalized=normalized)


def test_larger_float_weights():
    rng = np.random.default_rng(7)
    G = nx.gnm_random_graph(250, 1500, seed=3)
    for u, v in G.edges:
        G[u][v]["weight"] = float(rng.lognormal(0.0, 1.5))
    G.add_edge(5, 5, weight=40.0)
    for normalized in (True, False):
        served(G, normalized=normalized)
        served(G, normalized=normalized, nodelist=[7, 3, 5, 200])


def test_docstring_example():
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 4), (0, 2, 2), (2, 1, 1), (1, 3, 2), (1, 4, 2), (4, 5, 1)])
    got, _ = served(G, exact=True)
    assert {v: round(c, 2) for v, c in got.items()} == {
        0: 0.7,
        1: 0.9,
        2: 0.28,
        3: 0.22,
        4: 0.26,
        5: 0.04,
    }
    got, _ = served(G, normalized=False, exact=True)
    assert got == {0: 140.0, 1: 180.0, 2: 56.0, 3: 44.0, 4: 52.0, 5: 8.0}


def test_self_loops_change_nothing():
    """NetworkX's Laplacian diagonal is the row sum less the self-loop."""
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 4), (0, 2, 2), (2, 1, 1), (1, 3, 2), (1, 4, 2), (4, 5, 1)])
    plain, _ = served(G, normalized=False, exact=True)
    G.add_edge(1, 1, weight=5)
    G.add_edge(5, 5, weight=-3)
    G.add_edge(6, 6, weight=2)
    looped, _ = served(G, normalized=False, exact=True)
    assert looped == {**plain, 6: 0.0}


def test_negative_weights_count_by_their_size_off_the_diagonal():
    """NetworkX takes |L[j, i]| off each diagonal entry, whatever the weight's sign."""
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 3), (1, 2, -2), (2, 3, 0.5)])
    got, _ = served(G, normalized=False, exact=True)
    assert got == {0: 24.0, 1: 26.0, 2: 11.0, 3: -1.0}


def test_only_self_loops_carry_weight():
    """The energy is 0: NaN for every node normalized (NetworkX's 0 / 0), else 0.0."""
    for G in (nx.Graph([(0, 0)]), nx.Graph([(0, 0), (1, 1), (2, 3)])):
        if G.number_of_edges() == 3:
            G[2][3]["weight"] = 0
        got, _ = served(G)
        assert all(math.isnan(value) for value in got.values())
        got, _ = served(G, normalized=False, exact=True)
        assert set(got.values()) == {0.0}


def test_isolated_nodes_drop_nothing():
    G = nx.path_graph(4)
    G.add_nodes_from(["a", "b"])
    got, _ = served(G, exact=True)
    assert got["a"] == got["b"] == 0.0


def test_the_null_graph():
    for normalized in (True, False):
        raised(nx.Graph(), nx.NetworkXPointlessConcept, "null graph", normalized=normalized)


@pytest.mark.parametrize(
    "weights",
    [[], [0], [1, -1], [1.0, -1.0], [2.5, -1.5, -1.0], [0.0, -0.0]],
    ids=["no edges", "zero", "ints that cancel", "floats that cancel", "halves", "zeros"],
)
def test_weights_that_sum_to_zero(weights):
    """ZeroDivisionError normalized; otherwise int 0 for every node of G, nodelist or not."""
    G = nx.Graph()
    G.add_nodes_from([3, 0])
    G.add_weighted_edges_from((i, i + 1, w) for i, w in enumerate(weights))
    raised(G, ZeroDivisionError, "zero full energy")
    got, _ = served(G, normalized=False, exact=True)
    assert got == dict.fromkeys(G, 0)
    assert all(type(value) is int for value in got.values())
    got, _ = served(G, normalized=False, nodelist=[9, 9], exact=True)
    assert list(got) == list(G)


def test_a_self_loop_is_in_the_weight_sum():
    """NetworkX's size is half the weighted degree sum, where a self-loop counts twice."""
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 0, 2), (1, 2, -2)])
    raised(G, ZeroDivisionError)
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 0, 1), (1, 2, -2)])
    served(G, exact=True)


def test_weights_that_nearly_cancel_are_left_to_networkx():
    """0.1 + 0.2 - 0.3 is not 0 in floats, and whether a sum is depends on its order."""
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 0.1), (1, 2, 0.2), (2, 3, -0.3)])
    left_to_networkx(G, "nearly cancel", normalized=False)
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 0.1), (1, 2, 0.2), (2, 3, -0.5)])
    served(G, normalized=False)


def test_large_integer_valued_float_weights():
    """Past 2**53 an integer-valued float sum may round, so its order may matter."""
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 2.0**60), (1, 2, -(2.0**60)), (2, 3, 1.0)])
    left_to_networkx(G, "nearly cancel", normalized=False)


@pytest.mark.parametrize(
    "weights",
    [[2.0**60, -(2.0**60), 2.0**12], [0.375, -0.125, -0.25], [2.0**1000, -(2.0**1000)]],
    ids=["large multiples of 2**12", "eighths", "huge"],
)
def test_weights_whose_sum_is_exact_in_any_order(weights):
    """Multiples of one power of 2 whose sizes sum to less than 2**52 of it: an exact sum.

    The huge weights sum to 0, which NetworkX finds before their squares overflow.
    """
    G = nx.Graph()
    G.add_weighted_edges_from((i, i + 1, w) for i, w in enumerate(weights))
    if sum(weights) == 0:
        raised(G, ZeroDivisionError)
        served(G, normalized=False, exact=True)
    else:
        served(G, normalized=False)


def test_weights_whose_sizes_overflow_are_left_to_networkx():
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 1e308), (1, 2, 1e308), (2, 3, -1e308), (3, 4, -1e308)])
    left_to_networkx(G, "nearly cancel")


@pytest.mark.parametrize(
    "weight",
    [float("nan"), float("inf"), -float("inf"), 1e200],
    ids=["nan", "inf", "-inf", "square overflows"],
)
def test_a_non_finite_energy_is_left_to_networkx(weight):
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, weight), (1, 2, 3.0), (3, 4, 1.0)])
    left_to_networkx(G, "Laplacian energy is")
    left_to_networkx(G, "Laplacian energy is", normalized=False)


def test_a_non_finite_self_loop_is_left_to_networkx():
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 0, float("nan")), (1, 2, 3.0)])
    left_to_networkx(G, "Laplacian energy is")


@pytest.mark.parametrize(
    "nodelist",
    [[3, 1], [4, 3, 2, 1, 0], [], [1.0], [2, True]],
    ids=["some", "all reversed", "empty", "1.0 for 1", "True for 1"],
)
def test_nodelist(nodelist):
    """The keys are nodelist's items, in its order; the values are for the whole graph."""
    G = nx.path_graph(5)
    got, _ = served(G, nodelist=nodelist, exact=True)
    assert list(got) == nodelist
    assert [type(key) for key in got] == [type(node) for node in nodelist]


@pytest.mark.parametrize(
    "nodelist",
    [[1, 9], [1, 1], [1, 1.0], [True, 1], [None]],
    ids=["missing", "repeated", "1 and 1.0", "True and 1", "None"],
)
def test_a_bad_nodelist(nodelist):
    raised(
        nx.path_graph(5), nx.NetworkXError, "duplicate nodes or nodes not in G", nodelist=nodelist
    )


@pytest.mark.parametrize(
    "nodelist",
    [(1, 2), iter([1]), np.array([1, 2]), [1, [2]], "ab"],
    ids=["tuple", "iterator", "array", "unhashable", "string"],
)
def test_a_nodelist_that_is_not_a_list_of_nodes_is_left_to_networkx(nodelist):
    G = nx.path_graph(5)
    G.add_node("ab")
    if isinstance(nodelist, list):
        left_to_networkx(G, "unhashable", nodelist=nodelist)
    else:
        reason = "nodelist; networkx serves it"
        from graphblas_algorithms.interface import Dispatcher

        assert reason in Dispatcher.can_run("laplacian_centrality", (G,), {"nodelist": nodelist})


def test_an_unhashable_node_is_declined_before_conversion():
    from graphblas_algorithms.interface import Dispatcher

    reason = Dispatcher.can_run("laplacian_centrality", (nx.path_graph(3),), {"nodelist": [[1]]})
    assert "unhashable" in reason


def test_a_directed_graph_is_left_to_networkx():
    from graphblas_algorithms.interface import Dispatcher

    G = nx.DiGraph([(0, 1), (1, 2), (2, 0), (2, 3)])
    assert "directed" in Dispatcher.can_run("laplacian_centrality", (G,), {})
    with graphblas_first():
        got = nx.laplacian_centrality(G)
    # NetworkX's own answer moves in the last bits from call to call: its directed Laplacian is
    # from an eigenvector ARPACK finds from a random start.
    assert got == pytest.approx(nx.laplacian_centrality(G, backend="networkx"), rel=1e-9)
    from graphblas_algorithms.nxapi import laplacian_centrality

    with pytest.raises(NotImplementedError, match="directed"):
        laplacian_centrality(G)


def test_walk_type_and_alpha_are_ignored_for_an_undirected_graph():
    G = nx.path_graph(5)
    served(G, walk_type="bad", alpha=5, exact=True)


def test_weight_names():
    G = nx.Graph()
    G.add_edge(0, 1, weight=2, w=5)
    G.add_edge(1, 2, w=-1)
    for weight in ("weight", "w", "absent", None):
        served(G, weight=weight, normalized=False, exact=True)


def test_bool_weights():
    G = nx.Graph()
    G.add_edge(0, 1, weight=True)
    G.add_edge(1, 2, weight=True)
    G.add_edge(2, 3, weight=False)
    served(G, exact=True)
    served(G, normalized=False, exact=True)


@pytest.mark.filterwarnings("ignore:Casting complex values to real")
@pytest.mark.parametrize("weight", [1 + 2j, 1 + 0j, np.complex64(2 - 1j)])
def test_complex_weights_are_left_to_networkx(weight):
    import graphblas_algorithms as ga
    from graphblas_algorithms import nxapi

    G = nx.path_graph(3)
    nx.set_edge_attributes(G, weight, "weight")
    reason = "Edge attribute 'weight' has complex values; networkx serves the call"
    left_to_networkx(G, reason)
    left_to_networkx(G, reason, normalized=False)
    G.add_edge(2, 3, weight=4)  # one complex weight makes the conversion complex
    left_to_networkx(G, reason, nodelist=[3, 1])
    with pytest.raises(NotImplementedError, match="complex values"):
        nxapi.laplacian_centrality(ga.Graph.from_networkx(G, weight="weight"))
    # A call that reads another attribute, or none, sees no complex value, even when NetworkX
    # serves it the complex conversion it cached.
    served(G, weight="w", exact=True)
    served(G, weight=None, exact=True)


def test_a_multigraph_is_left_to_networkx():
    from graphblas_algorithms.interface import Dispatcher

    G = nx.MultiGraph([(0, 1), (0, 1), (1, 2)])
    assert isinstance(Dispatcher.can_run("laplacian_centrality", (G,), {}), str)
