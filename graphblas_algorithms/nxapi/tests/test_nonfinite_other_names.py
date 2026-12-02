"""NaN and infinite weights in the names that read weights and are not shortest paths.

Where NetworkX's own arithmetic decides the answer, the backend follows it: the modularity
matrices, `google_matrix` and `normalized_laplacian_matrix`. Where NetworkX's answer follows the
order of its edges or differs between its versions, the call is left to NetworkX: weighted
`clustering` and `average_clustering` with a NaN weight, `hits` with any such weight, and
`pagerank` where a node's out-weights sum to +inf or -inf. A declined call is checked under
`graphblas_first`, where NetworkX answers it.
"""

import math
from contextlib import contextmanager

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi

pytestmark = [
    # NetworkX's own arithmetic meets these values with NumPy and SciPy, which warn.
    pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning"),
    pytest.mark.filterwarnings("ignore:divide by zero encountered:RuntimeWarning"),
    pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning"),
    # A graph called both ways keeps its conversion, which NetworkX notes once.
    pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs are saved:UserWarning"),
]

NAN, INF = float("nan"), float("inf")
VALUES = {"nan": (NAN,), "+inf": (INF,), "-inf": (-INF,), "+inf and -inf": (INF, -INF)}


@contextmanager
def graphblas_first():
    """The graphblas backend first in the priority, and no fallback: NetworkX answers a decline."""
    config = nx.config
    saved = list(config.backend_priority.algos), config.fallback_to_nx
    config.backend_priority.algos = ["graphblas"]
    config.fallback_to_nx = False
    try:
        yield
    finally:
        config.backend_priority.algos, config.fallback_to_nx = saved


def weighted(directed=False, values=(), seed=3, at=None):
    """A random graph on 0..7 plus an isolated node 9, weights 2.0; `values` on node `at`'s edges.

    `at` defaults to the first node with two edges, so that "+inf and -inf" share a row.
    """
    G = nx.gnp_random_graph(8, 0.5, seed=seed, directed=directed)
    nx.set_edge_attributes(G, 2.0, "weight")
    G.add_node(9)
    if at is None:
        at = next(n for n in G if len(G[n]) >= 2)
    assert len(G[at]) >= len(values)
    for value, v in zip(values, list(G[at]), strict=False):
        G[at][v]["weight"] = value
    return G


def outcome(f, *args, **kwargs):
    """The answer, or the type of the exception raised; a decline by name is raised."""
    try:
        result = f(*args, **kwargs)
    except Exception as exc:
        if isinstance(exc, NotImplementedError) and kwargs.get("backend") == "graphblas":
            raise
        return type(exc)
    if hasattr(result, "toarray"):
        return result.toarray()
    if isinstance(result, np.ndarray):
        return result
    if isinstance(result, float | np.generic):
        return {None: float(result)}
    return dict(result)


def assert_same(got, want, *, exact=False):
    """NaN and infinities where NetworkX has them; the rest within rounding.

    `exact` is a tighter tolerance for the finite entries (relative 1e-12, none absolute).
    """
    if isinstance(want, type) or isinstance(got, type):
        assert got == want
    elif isinstance(want, np.ndarray):
        assert type(got) is type(want)
        assert got.shape == want.shape
        assert np.array_equal(np.isnan(got), np.isnan(want))
        assert np.array_equal(np.isposinf(got), np.isposinf(want))
        assert np.array_equal(np.isneginf(got), np.isneginf(want))
        finite = np.isfinite(want)
        if exact:
            np.testing.assert_allclose(got[finite], want[finite], rtol=1e-12, atol=0)
        else:
            np.testing.assert_allclose(got[finite], want[finite], rtol=1e-12, atol=1e-15)
    else:
        assert got.keys() == want.keys()
        np.testing.assert_allclose(
            [got[k] for k in want], list(want.values()), rtol=0, atol=1e-7, equal_nan=True
        )


def declined_reason(f, G, *args, **kwargs):
    with pytest.raises(NotImplementedError) as info:
        f(G, *args, backend="graphblas", **kwargs)
    return str(info.value.__cause__ or info.value)


def modularity(G, **kwargs):
    return nx.modularity_matrix(G, weight="weight", **kwargs)


def directed_modularity(G, **kwargs):
    return nx.directed_modularity_matrix(G, weight="weight", **kwargs)


# name: (call, graph is directed, finite entries compared at the tighter tolerance)
SERVED = {
    "modularity_matrix": (modularity, False, True),
    "directed_modularity_matrix": (directed_modularity, True, True),
    "google_matrix": (nx.google_matrix, False, False),
    "google_matrix directed": (nx.google_matrix, True, False),
    "normalized_laplacian_matrix": (nx.normalized_laplacian_matrix, False, False),
    "normalized_laplacian_matrix directed": (nx.normalized_laplacian_matrix, True, False),
}


@pytest.mark.parametrize("value", VALUES)
@pytest.mark.parametrize("name", SERVED)
def test_served_with_networkx_arithmetic(name, value):
    f, directed, exact = SERVED[name]
    for at in [None, 0]:
        G = weighted(directed, VALUES[value], at=at)
        want = outcome(f, G, backend="networkx")
        assert_same(outcome(f, G, backend="graphblas"), want, exact=exact)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("name", ["modularity_matrix", "directed_modularity_matrix"])
def test_modularity_with_random_weights(name, seed):
    """Random weights, a self-loop and a shuffled nodelist; the rest agrees within rounding."""
    f, directed, _ = SERVED[name]
    rng = np.random.default_rng(seed)
    G = nx.gnp_random_graph(30, 0.3, seed=seed, directed=directed)
    for u, v in G.edges:
        G[u][v]["weight"] = rng.uniform(-1, 3)
    G.add_edge(3, 3, weight=rng.random())
    G.add_node(99)
    edges = list(G.edges)
    u, v = edges[rng.integers(len(edges))]
    G[u][v]["weight"] = [NAN, INF, -INF][seed % 3]
    others = [n for n in G if n not in {u, v}]
    nodelist = [u, v, *(others[i] for i in rng.choice(len(others), 18, replace=False))]
    nodelist = [nodelist[i] for i in rng.permutation(len(nodelist))]
    for kwargs in [{}, {"nodelist": nodelist}]:
        want = outcome(f, G, backend="networkx", **kwargs)
        assert_same(outcome(f, G, backend="graphblas", **kwargs), want, exact=True)


@pytest.mark.parametrize("name", ["modularity_matrix", "directed_modularity_matrix"])
def test_modularity_with_a_nodelist(name):
    """Only the weights the nodelist selects count: first without the NaN, then with it."""
    f, directed, _ = SERVED[name]
    G = weighted(directed, (NAN,), at=0)
    [v] = [v for v in G[0] if G[0][v]["weight"] != G[0][v]["weight"]]
    without = [n for n in G if n != 0]
    with_it = [v, 9, 0, *[n for n in G if n not in {0, v, 9}][:2]]
    for nodelist in (without, with_it):
        want = outcome(f, G, nodelist=nodelist, backend="networkx")
        assert_same(outcome(f, G, nodelist=nodelist, backend="graphblas"), want, exact=True)


def test_google_matrix_nan_row_with_personalization_dangling_and_nodelist():
    G = weighted(True, (NAN,))
    G.add_edge(9, 9, weight=0.0)  # a row that sums to zero is dangling
    kwargs = {
        "personalization": {n: n + 1 for n in G},
        "dangling": {n: 2 * n + 1 for n in G},
        "nodelist": sorted(G, reverse=True),
    }
    for keys in [(), ("personalization",), ("dangling",), ("nodelist",), tuple(kwargs)]:
        kw = {k: kwargs[k] for k in keys}
        want = outcome(nx.google_matrix, G, backend="networkx", **kw)
        assert_same(outcome(nx.google_matrix, G, backend="graphblas", **kw), want)


@pytest.mark.parametrize(
    "weights",
    [(1e308, 1e308), (-3.0, 1.0)],
    ids=["finite weights that sum to inf", "a negative sum"],
)
def test_normalized_laplacian_where_finite_weights_sum_to_inf_or_below_zero(weights):
    """1 / sqrt(inf) is 0, which drops the node; 1 / sqrt(-2) is NaN, on its diagonal too."""
    G = weighted(False, weights)
    want = outcome(nx.normalized_laplacian_matrix, G, backend="networkx")
    assert_same(outcome(nx.normalized_laplacian_matrix, G, backend="graphblas"), want)


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("name", ["clustering", "average_clustering"])
def test_networkx_answers_weighted_clustering_with_a_nan_weight(name, directed):
    """NetworkX scales by the first maximum it meets in edge order; a NaN first makes all NaN."""
    f = getattr(nx, name)
    for at in [0, 5]:
        G = weighted(directed, (NAN,), at=at)
        want = outcome(f, G, weight="weight", backend="networkx")
        assert "NaN weight" in declined_reason(f, G, weight="weight")
        with graphblas_first():
            assert_same(outcome(f, G, weight="weight"), want)
        # without `weight` the weights are not read
        assert_same(outcome(f, G, backend="graphblas"), outcome(f, G, backend="networkx"))


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("name", ["clustering", "average_clustering"])
def test_unweighted_clustering_of_a_graph_holding_a_nan_weight(name, directed):
    """Called directly, the backend graph keeps its weights, which `weight=None` does not read."""
    G = weighted(directed, (NAN,), at=0)
    H = (ga.DiGraph if directed else ga.Graph).from_networkx(G, weight="weight")
    got = outcome(getattr(nxapi, name), H)
    assert_same(got, outcome(getattr(nx, name), G, backend="networkx"))


@pytest.mark.parametrize("name", ["clustering", "average_clustering"])
def test_networkx_reads_the_nodes_it_is_given_once(name):
    """The check comes before `nodes` is read, so NetworkX still has every node to read."""
    f = getattr(nx, name)
    G = weighted(False, (NAN,), at=0)
    want = outcome(f, G, [0, 1, 2, 5], weight="weight", backend="networkx")
    with graphblas_first():
        assert_same(outcome(f, G, iter([0, 1, 2, 5]), weight="weight"), want)


@pytest.mark.parametrize("value", ["+inf", "-inf", "+inf and -inf"])
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("name", ["clustering", "average_clustering"])
def test_weighted_clustering_with_an_infinite_weight_is_served(name, directed, value):
    """The maximum is the same whichever edge NetworkX meets first."""
    f = getattr(nx, name)
    G = weighted(directed, VALUES[value], at=0)
    want = outcome(f, G, weight="weight", backend="networkx")
    assert_same(outcome(f, G, weight="weight", backend="graphblas"), want)


@pytest.mark.parametrize("value", VALUES)
def test_networkx_answers_hits_with_a_nonfinite_weight(value):
    """NetworkX 3.6 raises ArpackError here, later versions PowerIterationFailedConvergence."""
    G = weighted(True, VALUES[value])
    want = outcome(nx.hits, G, backend="networkx")
    assert "NaN or infinite weight" in declined_reason(nx.hits, G)
    with graphblas_first():
        assert outcome(nx.hits, G) == want


def out_weights_of_both_signs(G):
    """Whether a node's nonzero out-weights hold both signs, three or more of them."""
    for u in G:
        weights = [w for w in (d["weight"] for d in G[u].values()) if w != 0]
        if len(weights) >= 3 and min(weights) < 0 < max(weights):
            return True
    return False


def sums_to_an_infinity(G):
    return any(math.isinf(sum(d["weight"] for d in G[u].values())) for u in G)


@pytest.mark.parametrize("value", ["+inf", "-inf", "+inf and -inf", "finite sum to inf"])
@pytest.mark.parametrize("directed", [False, True])
def test_networkx_answers_pagerank_where_out_weights_sum_to_an_infinity(directed, value):
    """NetworkX 3.6 passes such a node's rank on, as a dangling node's; later versions lose it."""
    values = (1e308, 1e308) if value == "finite sum to inf" else VALUES[value]
    G = weighted(directed, values)
    want = outcome(nx.pagerank, G, backend="networkx")
    if sums_to_an_infinity(G):
        assert "sum to +inf or -inf" in declined_reason(nx.pagerank, G)
    elif out_weights_of_both_signs(G):
        assert value == "+inf and -inf"
        assert "both signs, three or more" in declined_reason(nx.pagerank, G)
    else:  # one row sums to NaN: no rank converges, here or there
        assert value == "+inf and -inf"
        assert want is nx.PowerIterationFailedConvergence
        assert outcome(nx.pagerank, G, backend="graphblas") is want
    with graphblas_first():
        assert_same(outcome(nx.pagerank, G), want)


@pytest.mark.parametrize("directed", [False, True])
def test_pagerank_with_a_nan_weight_fails_to_converge_as_networkx_does(directed):
    G = weighted(directed, (NAN,))
    assert outcome(nx.pagerank, G, backend="networkx") is nx.PowerIterationFailedConvergence
    assert outcome(nx.pagerank, G, backend="graphblas") is nx.PowerIterationFailedConvergence


def test_finite_weights_are_served_as_before():
    G = weighted(False, (5.0, 0.5))
    D = weighted(True, (5.0, 0.5))
    for f, H in [
        (lambda G, **kw: nx.clustering(G, weight="weight", **kw), G),
        (lambda G, **kw: nx.average_clustering(G, weight="weight", **kw), D),
        (nx.pagerank, D),
        (lambda G, **kw: nx.hits(G, **kw)[0], D),
    ]:
        assert_same(outcome(f, H, backend="graphblas"), outcome(f, H, backend="networkx"))


# Weights of 0 or below. NetworkX divides by the largest weight (clustering), by weight sums
# (the modularity matrices, google_matrix, pagerank) and takes their square roots
# (normalized_laplacian_matrix); a sum of weights of both signs can cancel, to 0 or to a small
# number, by the order it adds in.


def answer(f, *args, **kwargs):
    """The answer, or the exception's type and message."""
    try:
        result = f(*args, **kwargs)
    except Exception as exc:
        return type(exc), str(exc)
    return outcome(lambda: result)


def assert_networkx_s(f, G, *args, **kwargs):
    """Through the dispatcher, graphblas first: NetworkX's answer, or its exception and message."""
    want = answer(f, G, *args, backend="networkx", **kwargs)
    with graphblas_first():
        got = answer(f, G, *args, **kwargs)
    if isinstance(want, tuple) or isinstance(got, tuple):
        assert got == want
    else:
        assert_same(got, want)


def signed(directed, values, seed=0, self_loop=False):
    """A random graph on 0..7 plus an isolated node 9; each edge's weight one of `values`.

    The first edge takes `values[0]`, so a pattern whose first value is 0 holds a 0.
    """
    rng = np.random.default_rng(seed)
    G = nx.gnp_random_graph(8, 0.5, seed=seed, directed=directed)
    if self_loop:
        G.add_edge(2, 2)
    for k, (u, v) in enumerate(G.edges):
        G[u][v]["weight"] = values[0] if k == 0 else values[rng.integers(len(values))]
    G.add_node(9)
    return G


# The weights of the case that found these: ints, every one 0 or below, some of them 0.
BIG_NEGATIVE = [0, -(2**53) - 1, -(2**60) - 3, -(2**55) - 1, -(2**61) + 1, -3]
SIGNS = {
    "0 or below": [0, -1, -2, -3],
    "0 or below, floats": [0.0, -0.1, -0.2, -0.3],
    "every weight 0": [0],
    "below 0": [-1, -2.5, -3],
    "both signs": [-3, -1, 1, 2, 4],
    "both signs and 0": [-0.2, -0.1, 0.0, 0.1, 0.2],
    "both signs, cancelling": [0.1, 0.2, -0.3, -0.1],
}


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("name", ["clustering", "average_clustering"])
def test_clustering_with_a_largest_weight_of_0_is_networkx_s(name, directed, seed):
    """NetworkX divides by the largest weight, 0: ZeroDivisionError for Python numbers."""
    f = getattr(nx, name)
    for values in [BIG_NEGATIVE, SIGNS["0 or below, floats"], SIGNS["every weight 0"]]:
        G = signed(directed, values, seed)
        assert "largest weight of 0" in declined_reason(f, G, weight="weight")
        assert_networkx_s(f, G, weight="weight")
        assert answer(f, G, weight="weight", backend="networkx")[0] is ZeroDivisionError
        # unweighted, the weights are not read
        assert_same(outcome(f, G, backend="graphblas"), outcome(f, G, backend="networkx"))


@pytest.mark.parametrize("name", ["clustering", "average_clustering"])
def test_clustering_with_numpy_weights_and_a_largest_of_0_is_networkx_s(name):
    """NumPy divides by 0 with a warning, so NetworkX gives NaN or infinities, not an error."""
    f = getattr(nx, name)
    G = signed(False, [np.float64(x) for x in SIGNS["0 or below, floats"]])
    assert "largest weight of 0" in declined_reason(f, G, weight="weight")
    assert_networkx_s(f, G, weight="weight")


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("values", ["below 0", "both signs", "both signs, cancelling"])
@pytest.mark.parametrize("name", ["clustering", "average_clustering"])
def test_clustering_with_a_largest_weight_not_0_is_served(name, values, directed, seed):
    """Below 0, every weight scales to a positive one; with both signs, as NetworkX scales."""
    f = getattr(nx, name)
    G = signed(directed, SIGNS[values], seed, self_loop=seed == 1)
    want = outcome(f, G, weight="weight", backend="networkx")
    assert_same(outcome(f, G, weight="weight", backend="graphblas"), want)


MATRICES = {
    "normalized_laplacian_matrix": (nx.normalized_laplacian_matrix, "UD"),
    "modularity_matrix": (modularity, "U"),
    "directed_modularity_matrix": (directed_modularity, "D"),
    "google_matrix": (nx.google_matrix, "UD"),
}


def nodelists(name, G):
    """No nodelist; and a subset in another order, or for google_matrix every node reordered."""
    if name == "google_matrix":
        return [None, sorted(G, reverse=True)]
    return [None, [5, 3, 1, 0, 2]]


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("values", SIGNS)
@pytest.mark.parametrize("name", MATRICES)
def test_matrices_with_weights_of_0_or_below_are_networkx_s(name, values, seed):
    """Served with NetworkX's arithmetic: NaN where NetworkX has it, and its rounding.

    NaN comes from a square root of a negative sum, or a division by a sum of 0; where sums
    cancel, the rounding of NetworkX's order of addition decides the result.
    """
    f, kinds = MATRICES[name]
    for directed in [kind == "D" for kind in kinds]:
        G = signed(directed, SIGNS[values], seed, self_loop=seed == 1)
        for nodelist in nodelists(name, G):
            want = outcome(f, G, nodelist=nodelist, backend="networkx")
            got = outcome(f, G, nodelist=nodelist, backend="graphblas")
            assert_same(got, want, exact=name != "google_matrix" or values != "every weight 0")


@pytest.mark.parametrize("value", [NAN, -INF], ids=["nan", "-inf"])
@pytest.mark.parametrize("directed", [False, True])
def test_normalized_laplacian_with_a_nan_or_minus_inf_beside_a_0_weight(directed, value):
    """NetworkX's L = D - A holds no entry for an edge of weight 0, so no NaN lands there."""
    G = signed(directed, [value, 0.0, 0.0, 1.5, 2.5], seed=2)
    want = outcome(nx.normalized_laplacian_matrix, G, backend="networkx")
    assert_same(outcome(nx.normalized_laplacian_matrix, G, backend="graphblas"), want, exact=True)


@pytest.mark.parametrize("name", ["modularity_matrix", "directed_modularity_matrix"])
def test_modularity_with_a_nodelist_selecting_only_weights_of_0(name):
    """The graph's other weights are positive, but `m` of the weights selected is 0.

    NetworkX's `outer(k, k) / (2 * m)` is then NaN everywhere, also at node 9, which has no
    weight selected.
    """
    f, directed, _ = SERVED[name]
    G = nx.path_graph(5, create_using=nx.DiGraph if directed else nx.Graph)
    nx.set_edge_attributes(G, 1.0, "weight")
    G[1][2]["weight"] = G[2][3]["weight"] = 0.0
    G.add_node(9)
    for nodelist in [[3, 2, 1], [3, 2, 9, 1]]:
        want = outcome(f, G, nodelist=nodelist, backend="networkx")
        assert np.isnan(want).all()
        assert_same(outcome(f, G, nodelist=nodelist, backend="graphblas"), want)


@pytest.mark.parametrize("directed", [False, True])
def test_google_matrix_where_a_row_cancels_to_a_rounding(directed):
    """Node 0's weights sum to 2.8e-17 in NumPy's order and to 5.6e-17 left to right.

    NetworkX divides the row by the sum, so the order of addition decides its entries.
    """
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(range(9))
    G.add_weighted_edges_from([(0, 1, 0.1), (0, 2, 0.2), (0, 3, -0.3), (4, 5, 1.0)])
    want = outcome(nx.google_matrix, G, backend="networkx")
    assert want[0, 1] > 1e15
    assert_same(outcome(nx.google_matrix, G, backend="graphblas"), want)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("values", ["below 0", "both signs", "both signs, cancelling"])
def test_pagerank_with_a_negative_weight_is_networkx_s(values, directed, seed):
    """Declined only where a node's out-weights can cancel to another sum in another order."""
    G = signed(directed, SIGNS[values], seed)
    if out_weights_of_both_signs(G):
        assert "both signs, three or more" in declined_reason(nx.pagerank, G)
    else:
        assert values == "below 0"
        assert_same(
            outcome(nx.pagerank, G, backend="graphblas"), answer(nx.pagerank, G, backend="networkx")
        )
    assert_networkx_s(nx.pagerank, G)


@pytest.mark.parametrize("directed", [False, True])
def test_pagerank_where_out_weights_cancel(directed):
    """0.1 + 0.2 - 0.3 is 5.6e-17 from left to right and 2.8e-17 from right to left.

    Two out-weights sum to the same in either order, and a zero changes nothing, so a node
    whose out-weights are 1, -1 and 0 sums to 0 here as in NetworkX, and is dangling.
    """
    three = nx.DiGraph() if directed else nx.Graph()
    three.add_weighted_edges_from([(0, 1, 0.1), (0, 2, 0.2), (0, 3, -0.3), (1, 2, 1.0)])
    assert "both signs, three or more" in declined_reason(nx.pagerank, three)
    assert_networkx_s(nx.pagerank, three)
    two = nx.DiGraph() if directed else nx.Graph()
    two.add_weighted_edges_from([(0, 1, 1.0), (0, 2, -1.0), (0, 3, 0.0)])
    if directed:
        two.add_edges_from([(1, 2), (2, 3), (3, 0)], weight=1.0)
    else:
        two.add_edges_from([(1, 3), (2, 3)], weight=1.0)
    assert not out_weights_of_both_signs(two)
    for kwargs in [{}, {"personalization": {0: 1, 1: 2}, "dangling": {2: 1}}]:
        want = outcome(nx.pagerank, two, backend="networkx", **kwargs)
        assert_same(outcome(nx.pagerank, two, backend="graphblas", **kwargs), want)


def hubs_and_authorities(G, **kwargs):
    hubs, authorities = nx.hits(G, tol=1e-12, max_iter=1000, **kwargs)
    return {
        **{("hub", n): x for n, x in hubs.items()},
        **{("auth", n): x for n, x in authorities.items()},
    }


def networkx_repeats(f, G):
    """Whether NetworkX gives `f`'s answer twice.

    NetworkX 3.6 computes hits with ARPACK from a random start, so where the largest singular
    value is repeated, its vectors differ from run to run.
    """
    first, second = (answer(f, G, backend="networkx") for _ in range(2))
    if isinstance(first, tuple) or isinstance(second, tuple):
        return first == second
    return all(math.isclose(first[k], second[k], abs_tol=1e-9) for k in first)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("values", ["every weight 0", "0 or below", "below 0", "both signs"])
def test_hits_with_a_negative_weight_or_every_weight_0_is_networkx_s(values, directed, seed):
    """NetworkX divides by the largest hub value over every node, which can be 0 here."""
    G = signed(directed, SIGNS[values], seed)
    assert "negative weight, or with every weight 0" in declined_reason(nx.hits, G)
    if networkx_repeats(hubs_and_authorities, G):
        assert_networkx_s(hubs_and_authorities, G)


@pytest.mark.parametrize("directed", [False, True])
def test_hits_with_no_edges_still_answers_0(directed):
    """As the backend's notes say: NetworkX's power iteration does not converge here."""
    G = nx.empty_graph(4, create_using=nx.DiGraph if directed else nx.Graph)
    h, a = nx.hits(G, backend="graphblas")
    assert dict(h) == dict(a) == dict.fromkeys(G, 0.0)


@pytest.mark.parametrize("directed", [False, True])
def test_hits_of_the_null_graph_is_served(directed):
    G = nx.DiGraph() if directed else nx.Graph()
    assert nx.hits(G, backend="graphblas") == nx.hits(G, backend="networkx") == ({}, {})


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("values", [[1, 2, 3], [0, 1.5, 2.5], [0.5, 0.0]], ids=str)
def test_positive_weights_are_served(values, directed, seed):
    """With or without weights of 0, beside a positive one."""
    G = signed(directed, values, seed, self_loop=seed == 1)
    calls = [
        lambda G, **kw: nx.clustering(G, weight="weight", **kw),
        lambda G, **kw: nx.average_clustering(G, weight="weight", **kw),
        nx.pagerank,
        hubs_and_authorities,
        nx.normalized_laplacian_matrix,
        nx.google_matrix,
        directed_modularity if directed else modularity,
    ]
    for f in calls:
        if f is hubs_and_authorities and not networkx_repeats(f, G):
            continue
        assert_same(outcome(f, G, backend="graphblas"), outcome(f, G, backend="networkx"))
