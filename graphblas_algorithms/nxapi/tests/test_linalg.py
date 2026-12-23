"""The matrix-valued wrappers return what NetworkX returns: its types, shapes and values.

NetworkX's own algorithms do arithmetic on what `laplacian_matrix` and `adjacency_matrix`
return, so a GraphBLAS object here breaks callers that never asked for this backend.
"""

import inspect

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, dtypes

from graphblas_algorithms import DiGraph, Graph, nxapi
from graphblas_algorithms.nxapi.exception import NetworkXError

SPARSE_FORMATS = ["bsr", "coo", "csc", "csr", "dia", "dok", "lil"]


def dense(x):
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


def undirected():
    G = nx.Graph([(0, 1), (2, 3)])
    G.add_node(9)  # isolated
    return {
        "path": nx.path_graph(4),
        "weighted": nx.Graph([(0, 1, {"weight": 2.5}), (1, 2, {"weight": 0.5})]),
        "self_loop": nx.Graph([(0, 0), (0, 1)]),
        "single_node": nx.empty_graph(1),
        "isolated": G,
    }


def directed():
    return {
        "cycle": nx.DiGraph([(0, 1), (1, 2), (2, 0), (0, 2)]),
        "sink": nx.DiGraph([(0, 1), (1, 2)]),
        "weighted": nx.DiGraph([(0, 1, {"weight": 3.0}), (1, 0, {"weight": 1.0})]),
    }


UNDIRECTED_NAMES = [
    "adjacency_matrix",
    "laplacian_matrix",
    "normalized_laplacian_matrix",
    "modularity_matrix",
    "bethe_hessian_matrix",
    "google_matrix",
    "floyd_warshall_numpy",
]
DIRECTED_NAMES = [
    "adjacency_matrix",
    "laplacian_matrix",
    "normalized_laplacian_matrix",
    "directed_modularity_matrix",
    "google_matrix",
    "floyd_warshall_numpy",
]
# Which of them take a `weight` argument, and so have an unweighted path worth exercising.
TAKES_WEIGHT = {
    "adjacency_matrix",
    "laplacian_matrix",
    "normalized_laplacian_matrix",
    "modularity_matrix",
    "directed_modularity_matrix",
    "google_matrix",
    "floyd_warshall_numpy",
}


def call(name, G, **kwargs):
    """NetworkX's result and this backend's, through the dispatcher.

    Through `backend="graphblas"` so that NetworkX decides which edge attributes the
    conversion carries; a hand conversion would have to guess.
    """
    nx_func = getattr(nx, name)
    # NetworkX's modularity matrices divide 0/0 for a graph with no edges; nan is the answer.
    with np.errstate(divide="ignore", invalid="ignore"):
        want = nx_func(G, **kwargs)
    return want, nx_func(G, backend="graphblas", **kwargs)


NO_WEIGHT_ARG = object()


def _params(names, cases):
    """(function, case, weight, node order); a name without `weight` gets one weight, not two.

    The reversed order passes every node as `nodelist`, last first.
    """
    return [
        (name, case, weight, order)
        for name in names
        for case in sorted(cases)
        for weight in (["weight", None] if name in TAKES_WEIGHT else [NO_WEIGHT_ARG])
        for order in ("default", "reversed")
    ]


def _id(param):
    name, case, weight, order = param
    w = "-" if weight is NO_WEIGHT_ARG else str(weight)
    return f"{name}-{case}-{w}-{order}"


def _kwargs(G, weight, order):
    kwargs = {} if weight is NO_WEIGHT_ARG else {"weight": weight}
    if order == "reversed":
        kwargs["nodelist"] = list(G)[::-1]
    return kwargs


def assert_matches(name, case, want, got):
    assert type(want) is type(got), f"{name}({case}) returned {type(got)}, want {type(want)}"
    assert want.dtype == got.dtype
    assert want.shape == got.shape
    assert np.allclose(dense(want), dense(got), equal_nan=True)


@pytest.mark.parametrize("param", _params(UNDIRECTED_NAMES, undirected()), ids=_id)
def test_undirected_matches_networkx(param):
    name, case, weight, order = param
    G = undirected()[case]
    if name == "bethe_hessian_matrix":
        if G.number_of_edges() == 0:
            pytest.skip("NetworkX divides by zero deriving r when there are no edges")
        if nx.get_edge_attributes(G, "weight"):
            # Declined (`test_dispatch.py`), because NetworkX declares no edge attributes
            # for it; the asserts say when that stops being true.
            declaration = nx.utils.backends._registered_algorithms["bethe_hessian_matrix"]
            reason = (
                "NetworkX now declares edge attributes for bethe_hessian_matrix, so the "
                "weights reach this backend: remove the can_run decline and this skip"
            )
            assert declaration.edge_attrs is None, reason
            assert not declaration.preserve_edge_attrs, reason
            pytest.skip("declined for a weighted graph; NetworkX serves it")
    want, got = call(name, G, **_kwargs(G, weight, order))
    assert_matches(name, case, want, got)


@pytest.mark.parametrize("param", _params(DIRECTED_NAMES, directed()), ids=_id)
def test_directed_matches_networkx(param):
    name, case, weight, order = param
    G = directed()[case]
    want, got = call(name, G, **_kwargs(G, weight, order))
    assert_matches(name, case, want, got)


# Not compared: `google_matrix` with a proper subset as nodelist, where NetworkX raises
# `ValueError: shape mismatch` from its dangling-node broadcast.


def test_no_graphblas_object_escapes():
    """Every matrix-valued wrapper hands back a scipy or numpy object, never a GraphBLAS one."""
    import graphblas as gb

    G = nx.path_graph(4)
    gG = Graph.from_networkx(G)
    D = DiGraph.from_networkx(nx.DiGraph([(0, 1), (1, 2), (2, 0)]))
    results = {
        "adjacency_matrix": nxapi.adjacency_matrix(gG),
        "laplacian_matrix": nxapi.laplacian_matrix(gG),
        "normalized_laplacian_matrix": nxapi.normalized_laplacian_matrix(gG),
        "modularity_matrix": nxapi.modularity_matrix(gG),
        "bethe_hessian_matrix": nxapi.bethe_hessian_matrix(gG),
        "google_matrix": nxapi.google_matrix(gG),
        "floyd_warshall_numpy": nxapi.floyd_warshall_numpy(gG),
        "directed_modularity_matrix": nxapi.directed_modularity_matrix(D),
        "tournament_matrix": nxapi.tournament.tournament_matrix(D),
    }
    for name, rv in results.items():
        assert not isinstance(rv, (gb.Matrix, gb.Vector, gb.Scalar)), f"{name} returned {type(rv)}"
        assert hasattr(rv, "shape"), f"{name} returned {type(rv)}, which has no shape"


def nx_formatted(G, fmt):
    """NetworkX's answer for `adjacency_matrix(G, format=fmt)`, on any supported release.

    Before 3.7 `adjacency_matrix` has no `format`; `to_scipy_sparse_array`, which it wraps,
    has the same vocabulary and error.
    """
    if "format" in inspect.signature(nx.adjacency_matrix).parameters:
        return nx.adjacency_matrix(G, format=fmt)
    return nx.to_scipy_sparse_array(G, format=fmt)


@pytest.mark.parametrize("fmt", SPARSE_FORMATS)
def test_adjacency_matrix_sparse_formats(fmt):
    G = nx.path_graph(4)
    want = nx_formatted(G, fmt)
    got = nxapi.adjacency_matrix(Graph.from_networkx(G, weight="weight"), format=fmt)
    assert type(want) is type(got)
    assert got.format == fmt
    assert np.array_equal(dense(want), dense(got))


@pytest.mark.parametrize("fmt", ["dense", "array"])
def test_adjacency_matrix_nonsparse_formats(fmt):
    """NetworkX passes these straight to scipy's `asformat`, which gives a plain ndarray."""
    G = nx.path_graph(4)
    want = nx_formatted(G, fmt)
    got = nxapi.adjacency_matrix(Graph.from_networkx(G, weight="weight"), format=fmt)
    assert type(want) is type(got)
    assert np.array_equal(dense(want), dense(got))


@pytest.mark.parametrize("fmt", ["CSR", "nope", ""])
def test_adjacency_matrix_unknown_format(fmt):
    """The vocabulary is case sensitive, as NetworkX's is."""
    G = nx.path_graph(4)
    with pytest.raises(NetworkXError, match="Unknown sparse matrix format"):
        nx_formatted(G, fmt)
    with pytest.raises(NetworkXError, match="Unknown sparse matrix format"):
        nxapi.adjacency_matrix(Graph.from_networkx(G, weight="weight"), format=fmt)


def test_weighted_tournament_matrix():
    """Weighted, since NetworkX asks for the weights (`preserve_edge_attrs`)."""
    G = nx.DiGraph([(0, 1, {"weight": 2.5}), (1, 2, {"weight": 0.5}), (0, 2, {"weight": 1.0})])
    want = nx.tournament.tournament_matrix(G)
    got = nx.tournament.tournament_matrix(G, backend="graphblas")
    assert type(want) is type(got)
    assert want.dtype == got.dtype
    assert np.array_equal(dense(want), dense(got))


@pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")
def test_google_matrix_reads_the_structure_when_weight_is_none():
    """A weighted call leaves its conversion on the graph; `weight=None` must not read it."""
    G = nx.DiGraph([(0, 1, {"weight": 3.0}), (0, 2, {"weight": 1.0}), (1, 2, {"weight": 1.0})])
    nx.google_matrix(G, backend="graphblas")  # leaves the weighted conversion on `G`
    got = nx.google_matrix(G, weight=None, backend="graphblas")
    assert np.allclose(dense(got), dense(nx.google_matrix(G, weight=None)))


@pytest.mark.parametrize("name", ["directed_modularity_matrix", "modularity_matrix"])
@pytest.mark.parametrize(
    ("edges", "nodelist"),
    [([], None), ([], [2, 0]), ([(0, 1), (1, 2), (2, 3)], [3, 1])],
    ids=["no edges", "no edges, a subset", "a subset without edges"],
)
def test_modularity_without_edges_is_nan(name, edges, nodelist):
    """NetworkX divides by twice the edge count among the rows `nodelist` selects."""
    G = (nx.DiGraph if name == "directed_modularity_matrix" else nx.Graph)(edges)
    G.add_nodes_from(range(4))
    want, got = call(name, G, nodelist=nodelist)
    assert np.isnan(want).all()
    assert np.isnan(got).all()
    assert want.shape == got.shape


def test_floyd_warshall_numpy_unreachable_is_inf():
    """Unreachable pairs are `inf` in a fully materialized float array, not absent."""
    G = nx.Graph([(0, 1), (2, 3)])
    want = nx.floyd_warshall_numpy(G)
    got = nxapi.floyd_warshall_numpy(Graph.from_networkx(G, weight="weight"))
    assert got.dtype == want.dtype == np.float64
    assert np.isinf(got[0, 2])
    assert (np.diag(got) == 0).all()
    assert np.array_equal(want, got)


def test_floyd_warshall_numpy_nodelist_permutation():
    """A nodelist reorders an undirected result, whose upper triangle a permutation scrambles."""
    G = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 4)])
    nodelist = [4, 0, 3, 1, 2]
    want = nx.floyd_warshall_numpy(G, nodelist=nodelist)
    got = nxapi.floyd_warshall_numpy(Graph.from_networkx(G, weight="weight"), nodelist=nodelist)
    assert np.array_equal(want, got)


@pytest.mark.parametrize("name", ["laplacian_matrix", "normalized_laplacian_matrix"])
def test_laplacian_matrix_directed_unweighted(name):
    """NetworkX puts the row sums, the out-degrees, on a DiGraph's diagonal."""
    G = nx.DiGraph([(0, 1), (1, 2), (2, 0), (0, 2)])
    want = getattr(nx, name)(G, weight=None)
    got = getattr(nxapi, name)(DiGraph.from_networkx(G), weight=None)
    assert np.allclose(dense(want), dense(got))


def _weighted(cls, edges):
    return cls([(u, v, {"weight": w}) for u, v, w in edges])


@pytest.mark.parametrize(
    "G",
    [
        _weighted(nx.DiGraph, [(0, 1, 1.0), (1, 2, 0.0), (2, 0, 1.0)]),
        _weighted(nx.Graph, [(0, 1, 0.0), (1, 2, 1.0), (2, 3, 2.0), (3, 1, 1.0)]),
        _weighted(nx.DiGraph, [(0, 1, 1), (1, 2, 0), (2, 0, 1)]),
        _weighted(nx.DiGraph, [(0, 1, 1.0), (0, 2, -1.0), (1, 2, 1.0), (2, 0, 1.0)]),
        _weighted(nx.Graph, [(0, 1, 1.0), (0, 2, -1.5), (1, 2, 1.0), (2, 3, 1.0), (0, 0, 0.5)]),
    ],
    ids=["zero-edge-directed", "zero-edge", "zero-edge-int", "sum-to-zero-directed", "sum-to-zero"],
)
@pytest.mark.parametrize("order", ["default", "reversed"])
def test_normalized_laplacian_matrix_zero_degree(G, order):
    """A node whose weights sum to zero has a zero row and column, as in NetworkX."""
    want, got = call("normalized_laplacian_matrix", G, **_kwargs(G, "weight", order))
    assert_matches("normalized_laplacian_matrix", order, want, got)


@pytest.mark.parametrize("dtype", ["BOOL", "INT8", "UINT8", "UINT64"])
@pytest.mark.parametrize(
    "name", ["laplacian_matrix", "normalized_laplacian_matrix", "modularity_matrix"]
)
@pytest.mark.parametrize("nodelist", [None, list(range(200))])
def test_small_integer_types_do_not_overflow(name, dtype, nodelist):
    """A hub of degree 200, and negative entries from an unsigned matrix."""
    star = nx.star_graph(200)
    rows, cols = zip(*star.to_directed().edges, strict=True)
    A = Matrix.from_coo(rows, cols, 1, dtype=dtypes.lookup_dtype(dtype), nrows=201, ncols=201)
    kwargs = {"nodelist": nodelist, "weight": "weight"}
    want = getattr(nx, name)(star, **kwargs)
    got = getattr(nxapi, name)(Graph(A, weight="weight"), **kwargs)
    assert np.allclose(dense(got), dense(want))


def test_bethe_hessian_matrix_self_loop():
    """`r` comes from `G.degree()`, which counts a self-loop at both of its ends."""
    G = nx.Graph([(0, 0), (0, 1)])
    want = nx.bethe_hessian_matrix(G)
    got = nxapi.bethe_hessian_matrix(Graph.from_networkx(G))
    assert np.allclose(dense(want), dense(got))


@pytest.mark.parametrize("n", [0, 3])
@pytest.mark.parametrize("kwargs", [{}, {"r": 2}, {"nodelist": [9]}, {"r": 2, "nodelist": [9]}])
def test_bethe_hessian_matrix_without_edges(n, kwargs):
    """NetworkX divides by zero to get `r` before it looks at the nodes."""
    G = nx.empty_graph(n)
    try:
        want = nx.bethe_hessian_matrix(G, **kwargs)
    except (nx.NetworkXError, ZeroDivisionError) as exc:
        with pytest.raises(type(exc)):
            nxapi.bethe_hessian_matrix(Graph.from_networkx(G), **kwargs)
    else:
        assert np.allclose(dense(want), dense(nxapi.bethe_hessian_matrix(G, **kwargs)))


@pytest.mark.parametrize("dtype", [dtypes.UINT8, dtypes.INT8])
def test_bethe_hessian_matrix_with_an_integer_r_and_small_integer_weights(dtype):
    G = nx.Graph([(0, 1, {"weight": 100}), (1, 2, {"weight": 3})])
    want = nx.bethe_hessian_matrix(G, r=2)
    native = Graph.from_networkx(G, weight="weight")
    got = nxapi.bethe_hessian_matrix(Graph(native.matrix.dup(dtype), weight="weight"), r=2)
    assert np.allclose(dense(want), dense(got))


NODELIST_NAMES = [
    "adjacency_matrix",
    "bethe_hessian_matrix",
    "directed_modularity_matrix",
    "laplacian_matrix",
    "modularity_matrix",
    "normalized_laplacian_matrix",
]


def triangle(name):
    edges = [(0, 1), (1, 2), (2, 0)]
    return nx.DiGraph(edges) if name == "directed_modularity_matrix" else nx.Graph(edges)


@pytest.mark.parametrize(
    ("nodelist", "message"),
    [
        ([], "nodelist has no nodes"),
        ([0, "absent"], "Node absent in nodelist is not in G"),
        ([0, 0, "absent"], "Node absent in nodelist is not in G"),
        ([0, 0, 1], "nodelist contains duplicates"),
    ],
    ids=["empty", "absent", "absent-and-repeated", "repeated"],
)
@pytest.mark.parametrize("name", NODELIST_NAMES)
def test_a_nodelist_networkx_refuses_is_refused(name, nodelist, message):
    """A nodelist names the rows of the result, so it cannot skip, repeat or be empty."""
    for backend in ("networkx", "graphblas"):
        with pytest.raises(NetworkXError, match=message):
            getattr(nx, name)(triangle(name), nodelist=nodelist, backend=backend)


@pytest.mark.parametrize("name", NODELIST_NAMES)
def test_a_nodelist_selects_and_orders_the_rows(name):
    want, got = call(name, triangle(name), nodelist=[2, 0])
    assert np.allclose(dense(want), dense(got))


@pytest.mark.parametrize(
    "name", [*NODELIST_NAMES, "floyd_warshall_numpy", "google_matrix", "tournament_matrix"]
)
def test_the_rows_are_in_node_order_whatever_the_order_of_key_to_id(name):
    A = Matrix.from_coo([0, 1, 2, 3], [1, 2, 0, 0], [1.0, 2.0, 3.0, 4.0], nrows=4, ncols=4)
    G = DiGraph(A, key_to_id={"c": 2, "a": 0, "d": 3, "b": 1})
    if name in {"bethe_hessian_matrix", "modularity_matrix"}:
        G = G.to_undirected()
    H = G.to_networkx()
    func = nx.tournament.tournament_matrix if name == "tournament_matrix" else getattr(nx, name)
    assert list(G) == list(H)
    np.testing.assert_allclose(dense(func(G)), dense(func(H)))
    if name == "google_matrix":  # "a" and "d" have the most of each, and "d" is the last row
        by_node = {"personalization": {"a": 3, "d": 1}, "dangling": {"d": 5, "c": 1}}
        np.testing.assert_allclose(func(G, **by_node), func(H, **by_node))


@pytest.mark.parametrize("name", NODELIST_NAMES)
def test_the_nodelist_check_works_on_a_direct_call(name):
    """A wrapper called directly converts the graph itself, which the check has to follow."""
    getattr(nxapi, name)(triangle(name), nodelist=[0, 1, 2])
    with pytest.raises(NetworkXError, match="not in G"):
        getattr(nxapi, name)(triangle(name), nodelist=[0, "absent"])


@pytest.mark.parametrize("name", ["floyd_warshall_numpy", "google_matrix"])
@pytest.mark.parametrize(
    "nodelist",
    [[0, 1, 9], [0, 9, 9], [0, 0, 1]],
    ids=["absent", "absent-and-repeated", "repeated"],
)
def test_the_dense_names_refuse_a_nodelist_as_networkx_does(name, nodelist):
    """`to_numpy_array`'s rules, after floyd_warshall_numpy's own rule that every node appears."""
    with pytest.raises(NetworkXError) as theirs:
        getattr(nx, name)(nx.path_graph(3), nodelist=nodelist)
    with pytest.raises(NetworkXError) as ours:
        getattr(nx, name)(nx.path_graph(3), nodelist=nodelist, backend="graphblas")
    assert str(theirs.value).startswith(str(ours.value))


@pytest.mark.parametrize(
    "name",
    [
        "adjacency_matrix",
        "directed_modularity_matrix",
        "laplacian_matrix",
        "modularity_matrix",
        "normalized_laplacian_matrix",
        "tournament_matrix",
    ],
)
def test_the_null_graph_is_refused(name):
    directed = name in {"directed_modularity_matrix", "tournament_matrix"}
    func = nx.tournament.tournament_matrix if name == "tournament_matrix" else getattr(nx, name)
    for backend in ("networkx", "graphblas"):
        with pytest.raises(NetworkXError, match="Graph has no nodes or edges"):
            func(nx.DiGraph() if directed else nx.Graph(), backend=backend)


@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize("weight", [None, "weight"])
@pytest.mark.parametrize("oriented", [False, True])
def test_incidence_matrix(cls, weight, oriented):
    G = cls()
    G.add_weighted_edges_from([("c", "a", 2), ("a", "b", 7), ("b", "b", 3), ("d", "a", 5)])
    G.add_node("e")
    H = (DiGraph if G.is_directed() else Graph).from_networkx(G, weight="weight")
    edges = list(H.edges)
    for nodelist in [None, list("bdca"), list("edcbax")]:
        for dtype in [None, int, np.float32]:
            args = (nodelist, edges, oriented, weight)
            expected = nx.incidence_matrix(G, *args, dtype=dtype)
            for edgelist in [None, edges]:
                args = (nodelist, edgelist, oriented, weight)
                result = nx.incidence_matrix(H, *args, dtype=dtype)
                assert (type(result), result.dtype) == (type(expected), expected.dtype)
                np.testing.assert_array_equal(result.toarray(), expected.toarray())
    with pytest.raises(NetworkXError, match=r"node . or . in edgelist but not in nodelist"):
        nx.incidence_matrix(H, ["a", "b"])
    if oriented:
        with pytest.raises(OverflowError):
            nx.incidence_matrix(H, oriented=True, dtype=np.uint8)
    # The columns would be in the order of the converted graph's edges, not of G's
    with pytest.raises(NotImplementedError):
        nx.incidence_matrix(G, backend="graphblas")
    if weight is not None:
        # An integer that a float would round
        H = type(H).from_coo([0], [1], [2**60 + 1])
        for dtype in ["int64"] if oriented else ["int64", "uint64"]:
            result = nx.incidence_matrix(H, None, None, oriented, weight, dtype=dtype)
            assert result.toarray()[1].tolist() == [2**60 + 1]
        with pytest.raises(TypeError, match="real numbers"):
            nx.incidence_matrix(type(H).from_coo([0], [1], [1j]), weight=weight)


@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize("name", ["adjacency_matrix", "laplacian_matrix"])
def test_a_matrix_without_edges_is_of_floats(name, cls):
    G = nx.empty_graph(3, create_using=cls)
    expected = getattr(nx, name)(G, backend="networkx")
    result = getattr(nx, name)(G, backend="graphblas")
    assert result.dtype == expected.dtype == float
    assert result.toarray().tolist() == expected.toarray().tolist()
