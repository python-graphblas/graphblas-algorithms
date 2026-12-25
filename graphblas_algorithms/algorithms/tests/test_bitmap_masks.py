"""Products under a mask that SuiteSparse never returned from, on graphs with a hub.

A row with more than 256 entries and a mask stored as a bitmap are enough. See `axb_options`.
"""

import ast
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, semiring

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms._helpers import axb_options

PACKAGE = Path(ga.__file__).parent


@pytest.fixture(scope="module", autouse=True)
def every_product_has_options():
    """Fail at once, because without the options most of these tests never return."""
    M = Matrix.from_dense(np.ones((1, 300)))
    M.ss.config["sparsity_control"] = "bitmap"
    for mask in (M.S, M.V):
        method = axb_options(mask).get("axb_method")
        assert method in {"gustavson", "dot"}, "SuiteSparse can loop forever: see `axb_options`"
    found = [
        f"{path.relative_to(PACKAGE)}:{line}"
        for path in PACKAGE.rglob("*.py")
        if "tests" not in path.parts
        for line in products_without_options(path.read_text())
    ]
    assert not found, "SuiteSparse can loop forever: see `axb_options`"


@pytest.fixture
def hubs():
    """Three nodes joined to every one of 300 others, and a path among the first few."""
    G = nx.complete_bipartite_graph(3, 300)
    nx.add_path(G, range(5))
    return G


@pytest.mark.parametrize(
    "name", ["betweenness_centrality_subset", "edge_betweenness_centrality_subset"]
)
def test_betweenness_from_a_few_nodes(hubs, name):
    func = getattr(nx, name)
    expected = func(hubs, [0, 1], [3, 4], backend="networkx")
    assert func(hubs, [0, 1], [3, 4], backend="graphblas") == pytest.approx(expected)


def test_load():
    G = nx.Graph((u, v) for u in range(2) for v in range(2, 282))
    G.add_edges_from((u, v) for u in range(2, 282) for v in (282, 283))
    G.add_edges_from([(282, 284), (283, 284), (282, 285), (283, 285)])
    expected = nx.load_centrality(G, backend="networkx")
    assert nx.load_centrality(G, backend="graphblas") == pytest.approx(expected)


def test_triadic_census():
    # Nodes 1 to 220 are joined both ways, and all others point to node 0
    A = np.zeros((300, 300), int)
    A[1:221, 1:221] = 1
    np.fill_diagonal(A, 0)
    A[1:, 0] = 1
    census = ga.triadic_census(Matrix.from_dense(A, 0))
    assert census["120U"] == 220 * 219 // 2
    assert census["300"] == 220 * 219 * 218 // 6
    assert sum(census.values()) == 300 * 299 * 298 // 6


def test_cut_size_with_isolated_nodes():
    G = nx.star_graph(300)
    G.add_nodes_from(range(301, 1000))
    assert nx.cut_size(G, range(1, 1000), backend="graphblas") == 300


def test_clustering_of_one_node():
    G = nx.DiGraph([(1, 0), *((0, i) for i in range(2, 302)), *((i, 1) for i in range(100, 400))])
    G.add_nodes_from(range(1000))
    expected = nx.clustering(G, 0, backend="networkx")
    assert nx.clustering(G, 0, backend="graphblas") == pytest.approx(expected)


def test_scores_of_all_pairs():
    # Node 0 has ten children, and each of those 300
    child = np.arange(1, 11)
    G = ga.Graph.from_coo(np.r_[child * 0, np.repeat(child, 300)], np.arange(1, 3011))
    u, v = np.triu_indices(3011, 1)
    assert np.count_nonzero(ga.jaccard_coefficient(G, u, v) == 1) == 10 * 300 * 299 // 2
    assert np.count_nonzero(ga.adamic_adar_index(G, u, v)) == 10 * 300 * 299 // 2 + 45 + 3000


@pytest.mark.parametrize("name", ["square_clustering", "latapy_clustering"])
def test_clustering_of_all_but_the_hubs(name):
    G = nx.DiGraph((h, i) for h in range(2) for i in range(2, 300))
    G.add_edges_from([(i, h) for h, i in G.edges])
    func = getattr(nx.bipartite if name == "latapy_clustering" else nx, name)
    expected = func(G, range(2, 300), backend="networkx")
    assert func(G, range(2, 300), backend="graphblas") == pytest.approx(expected)


def test_minimum_spanning_forests():
    # The smallest graph with a row of more than 256 entries that is not full
    G = ga.Graph.from_networkx(nx.star_graph(257))
    groups = Matrix.from_coo(np.zeros(200, int), np.arange(200), 1, nrows=1, ncols=258)
    _, node, parent = ga.minimum_spanning_forest_per_group(G, groups).to_coo()
    assert node.tolist() == list(range(200))
    assert not parent.any()


@pytest.mark.parametrize("complement", [False, True])
@pytest.mark.parametrize("sparsity", ["sparse", "bitmap", "full"])
def test_axb_options(sparsity, complement):
    n = 1000
    A = Matrix.from_coo(np.zeros(900, int), np.arange(100, n), 1.0, nrows=n, ncols=n)
    B = Matrix.from_coo([0], [0], 1.0, nrows=1, ncols=n)
    columns = np.arange(0 if sparsity == "full" else 50, n)
    M = Matrix.from_coo(np.zeros(columns.size, int), columns, 1.0, nrows=1, ncols=n)
    M.ss.config["sparsity_control"] = sparsity
    mask = ~M.S if complement else M.S
    options = axb_options(mask)
    assert bool(options) == (sparsity != "sparse" and not complement)
    C = semiring.plus_first(B @ A).new(mask=mask, **options)
    assert C.nvals == (0 if complement else 900)


def products_without_options(source):
    """The lines of products under a mask that may not be complemented, without `axb_options`.

    And of reductions of rows or columns under any mask, for which there is no option.
    """
    tree = ast.parse(source)
    complements = {}  # whether a variable is one wherever it is set
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    complements.setdefault(target.id, []).append(is_complement(node.value))
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.LShift):
            call, product = node.left, node.right
            if not isinstance(call, ast.Call):
                continue
            masks = [arg for arg in call.args if is_mask(arg)]
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "new":
            call, product, masks = node, node.func.value, []
        else:
            continue
        masks += [keyword.value for keyword in call.keywords if keyword.arg == "mask"]
        if masks and getattr(getattr(product, "func", None), "attr", "").startswith("reduce_"):
            yield call.lineno
        if not masks or not any(map(is_product, ast.walk(product))):
            continue
        if is_complement(masks[0]) or all(complements.get(getattr(masks[0], "id", None), [False])):
            continue
        options = [ast.unparse(k.value) for k in call.keywords if k.arg in {None, "axb_method"}]
        if not any(x.startswith(("axb_options(", "options", "'dot'")) for x in options):
            yield call.lineno


def is_product(node):
    methods = {"mxm", "mxv", "vxm"}
    return (
        isinstance(getattr(node, "op", None), ast.MatMult) or getattr(node, "attr", None) in methods
    )


def is_complement(node):
    return isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert)


def is_mask(node):
    """Whether an argument of `C(...) << ...` is a mask, not an accumulator or `replace`."""
    return (
        is_complement(node) or getattr(node, "attr", None) in {"S", "V"} or "mask" in ast.dump(node)
    )


@pytest.mark.parametrize(
    ("source", "count"),
    [
        ("C = plus_pair(A @ B).new(mask=M.S)", 1),
        ("C(M.V, binary.plus) << plus_pair(A @ B.T)", 1),
        ("C(mask=mask) << A @ x", 1),
        ("C = plus_pair(A @ B).new(mask=M.S, **axb_options(M.S))", 0),
        ("C = plus_pair(A @ B).new(mask=~M.S)", 0),
        ("mask = ~M.S\nC = plus_pair(A @ B).new(mask=mask)", 0),
        ("mask = ~M.S\nmask = mask & N.S\nC = plus_pair(A @ B).new(mask=mask)", 1),
        ("C = A.mxm(B, plus_pair).new(mask=M.S)", 1),
        ("C(binary.plus) << A @ B", 0),
        ("C(M.S) << A", 0),
        ("v = A.reduce_rowwise(monoid.any).new(mask=m.S)", 1),
        ("v(m.S, binary.plus) << A.reduce_columnwise()", 1),
        ("v = A.reduce_rowwise().new().dup(mask=m.S)", 0),
        ("v = (A.reduce_rowwise().new() + w).new(mask=m.S)", 0),
    ],
)
def test_products_without_options(source, count):
    assert len(list(products_without_options(source))) == count
