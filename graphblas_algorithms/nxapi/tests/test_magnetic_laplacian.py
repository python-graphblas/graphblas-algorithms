import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms import DiGraph, Graph
from graphblas_algorithms.nxapi.exception import NetworkXError

pytestmark = pytest.mark.skipif(
    not hasattr(nx, "magnetic_laplacian_matrix"),
    reason="NetworkX before 3.7 has no magnetic_laplacian_matrix",
)


def graphs():
    """Directed graphs by name."""
    rng = np.random.default_rng(1)
    big = nx.gnp_random_graph(40, 0.1, seed=2, directed=True)
    for u, v in big.edges:
        big[u][v]["weight"] = float(rng.random())
    loops = nx.DiGraph([(0, 0), (0, 1), (1, 0), (1, 2), (3, 3)])
    loops.add_node(9)
    signs = nx.DiGraph()
    signs.add_weighted_edges_from([(0, 1, 2.0), (1, 0, -2.0), (1, 2, -3.0), (2, 3, 0.0)])
    ints = nx.DiGraph()
    ints.add_weighted_edges_from([(0, 1, 3), (1, 0, 4), (2, 1, 5)])
    strings = nx.DiGraph([("a", "b", {"cost": 2}), ("c", "b", {"cost": 7}), ("c", "d", {})])
    single = nx.DiGraph()
    single.add_node("x")
    return {
        "weighted": big,
        "loops_and_isolated": loops,
        "signs": signs,
        "integers": ints,
        "strings": strings,
        "single_node": single,
        "no_edges": nx.empty_graph(3, create_using=nx.DiGraph),
        "no_nodes": nx.DiGraph(),
    }


def check(G, **kwargs):
    """Compare with NetworkX for a converted graph and for a graph of ours."""
    want = nx.magnetic_laplacian_matrix(G, **kwargs)
    ours = DiGraph.from_networkx(G, weight=kwargs.get("weight", "weight"))
    for got in [
        nx.magnetic_laplacian_matrix(G, backend="graphblas", **kwargs),
        nx.magnetic_laplacian_matrix(ours, **kwargs),
    ]:
        assert type(got) is type(want)
        assert (got.format, got.dtype, got.shape) == (want.format, want.dtype, want.shape)
        assert got.data.flags.writeable
        np.testing.assert_allclose(got.toarray(), want.toarray(), atol=1e-12)


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("q", [0, 0.25, 0.5, 1 / 3])
@pytest.mark.parametrize("name", graphs())
def test_as_networkx(name, q, normalized):
    check(graphs()[name], q=q, normalized=normalized)


@pytest.mark.parametrize("weight", [None, "cost"])
def test_weight(weight):
    check(graphs()["strings"], weight=weight)


@pytest.mark.parametrize("normalized", [False, True])
def test_nodelist(normalized):
    G = graphs()["weighted"]
    order = np.random.default_rng(3).permutation(len(G)).tolist()
    for nodelist in [order, order[:15], order[:1], []]:
        check(G, nodelist=nodelist, normalized=normalized)
    check(graphs()["strings"], nodelist=("d", "b", "c"), weight="cost", normalized=normalized)


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"q": -0.1}, ValueError, "Parameter q"),
        ({"q": 0.6}, ValueError, "Parameter q"),
        ({"q": None}, TypeError, None),
        # NetworkX gives a row of zeros for these two, which looks like an accident
        ({"nodelist": [0, 1, 99]}, NetworkXError, "in nodelist is not in G"),
        ({"nodelist": [0, 1, 0]}, NetworkXError, "nodelist contains duplicates"),
    ],
)
def test_bad_arguments(kwargs, error, match):
    with pytest.raises(error, match=match):
        nx.magnetic_laplacian_matrix(graphs()["integers"], backend="graphblas", **kwargs)


@pytest.mark.parametrize("cls", [nx.Graph, nx.MultiDiGraph, Graph])
def test_refused(cls):
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.magnetic_laplacian_matrix(cls(), backend="graphblas")


def check_spectrum(G, **kwargs):
    """As `check`, for the eigenvalues, which a Hermitian solver gives to about 1e-14 here."""
    want = nx.magnetic_spectrum(G, **kwargs)
    ours = DiGraph.from_networkx(G, weight=kwargs.get("weight", "weight"))
    for got in [
        nx.magnetic_spectrum(G, backend="graphblas", **kwargs),
        nx.magnetic_spectrum(ours, **kwargs),
    ]:
        assert type(got) is type(want)
        assert (got.dtype, got.shape) == (want.dtype, want.shape)
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-10)


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("q", [0, 0.25, 0.5, 1 / 3])
@pytest.mark.parametrize("name", graphs())
def test_spectrum_as_networkx(name, q, normalized):
    check_spectrum(graphs()[name], q=q, normalized=normalized)


@pytest.mark.parametrize("weight", [None, "cost"])
def test_spectrum_weight(weight):
    G = graphs()["strings"]
    check_spectrum(G, weight=weight)
    # A graph of ours that has weights, asked for none
    ours = DiGraph.from_networkx(G, weight="cost")
    if weight is None:
        want = nx.magnetic_spectrum(G, weight=None)
        np.testing.assert_allclose(nx.magnetic_spectrum(ours, weight=None), want, atol=1e-10)


@pytest.mark.parametrize("normalized", [False, True])
def test_spectrum_of_weights_that_are_not_finite(normalized):
    G = nx.DiGraph([(0, 1, {"weight": np.nan})])
    for H, backend in [(G, "networkx"), (G, "graphblas"), (DiGraph.from_networkx(G), None)]:
        with pytest.raises(ValueError, match="infs or NaNs"):
            nx.magnetic_spectrum(H, normalized=normalized, backend=backend)


@pytest.mark.parametrize("q", [-0.1, 0.6, None])
def test_spectrum_bad_q(q):
    for G in [graphs()["integers"], nx.DiGraph()]:
        with pytest.raises(TypeError if q is None else ValueError):
            nx.magnetic_spectrum(G, q=q, backend="graphblas")


# No multigraph: NetworkX's function does not check for one, so this backend just declines it
@pytest.mark.parametrize("cls", [nx.Graph, Graph])
def test_spectrum_refused(cls):
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.magnetic_spectrum(cls(), backend="graphblas")
