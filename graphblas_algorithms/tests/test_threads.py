"""Threads may share a graph: nothing it holds has work left for its first reader to do.

SuiteSparse:GraphBLAS may leave a matrix with its rows unsorted, new entries unmerged or a
hypersparse index unbuilt. The first read does that work in place, and threads that do it at once
crash or spoil the matrix. Calls made at once fail only now and then, so these tests ask
SuiteSparse:GraphBLAS instead: its log of `wait` says whether there was anything left.
"""

import pickle
import subprocess
import sys
from itertools import count

import graphblas as gb
import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, Vector

import graphblas_algorithms as ga

PROPERTIES = """A AT offdiag diag U+ U- L+ L- degrees+ row_degrees- column_degrees+ total_degrees+
recip_degrees+ total_recip+ has_self_edges has_negative_edges+ has_negative_diagonal iso_value
is_iso plus_rowwise+ plus_columnwise+ max_element+ min_diagonal"""


def unfinished(x, capfd):
    """Whether SuiteSparse:GraphBLAS had work left on `x`, which this does."""
    capfd.readouterr()
    before = gb.ss.config["burble"]
    gb.ss.config["burble"] = True
    try:
        x.wait()
    finally:
        gb.ss.config["burble"] = before
    return "wait" in capfd.readouterr().out


def assert_finished(value, capfd, where):
    if isinstance(value, ga.Graph):
        assert not unfinished(value._A, capfd), f"the matrix of {where}"
        for key, cached in value._cache.items():
            assert_finished(cached, capfd, f"{where}, cached {key!r}")
    elif isinstance(value, tuple):
        for item in value:
            assert_finished(item, capfd, where)
    elif isinstance(value, (Matrix, Vector)):
        assert not unfinished(value, capfd), where


def jumbled(n=1000):
    """A matrix with a row whose columns are not in order, which newer `from_csr` would sort."""
    indptr, cols = np.array([0] + [3] * n, np.uint64), np.array([2, 0, 1], np.uint64)
    return Matrix.ss.import_csr(
        nrows=n, ncols=n, indptr=indptr, col_indices=cols, values=np.arange(3), sorted_cols=False
    )


def pending(n=1000):
    A = Matrix(int, n, n)
    A[2, 3] = 1
    A[0, 1] = 2
    return A


def hypersparse(n=10**6):
    """A few edges among a million nodes, the matrix of which gets an index when first used."""
    ids = np.random.default_rng(0).choice(n, 2000, replace=False)
    return Matrix.from_coo(ids, np.roll(ids, 1), 1, nrows=n, ncols=n)


def shuffled_networkx(cls):
    """A NetworkX graph whose adjacency is not in the order of its nodes."""
    r = np.random.default_rng(0)
    G = cls()
    G.add_nodes_from(range(200))
    G.add_weighted_edges_from(r.integers(200, size=(600, 3)).tolist())
    return G


@pytest.mark.parametrize("make", [jumbled, pending, hypersparse])
def test_unfinished_is_seen(make, capfd):
    # What the other tests rely on: these matrices have work left, and it shows
    assert unfinished(make(), capfd)


@pytest.mark.parametrize("make", [jumbled, pending, hypersparse])
def test_graph_of_a_matrix(make, capfd):
    G = ga.DiGraph(make())
    assert_finished(G, capfd, "a new graph")
    G.get_properties(PROPERTIES)
    assert_finished(G, capfd, "the graph")
    assert_finished(pickle.loads(pickle.dumps(G)), capfd, "an unpickled graph")  # noqa: S301
    assert_finished(G.to_directed(), capfd, "a directed copy")
    assert_finished(G.copy(), capfd, "a copy")


@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
def test_converted_graph(cls, capfd):
    H = shuffled_networkx(cls)
    G = (ga.DiGraph if H.is_directed() else ga.Graph).from_networkx(H, weight="weight")
    assert_finished(G, capfd, "a converted graph")
    G.get_properties(PROPERTIES)
    assert_finished(G, capfd, "the graph")
    for func in [ga.pagerank, ga.core_number if not H.is_directed() else ga.reciprocity]:
        func(G)
    assert_finished(G, capfd, "the graph after calls")
    assert_finished(G.to_undirected(), capfd, "the undirected graph")


def test_converted_rows_are_sorted():
    # The same for a converted graph, asked without the log
    G = ga.DiGraph.from_networkx(shuffled_networkx(nx.DiGraph), weight="weight")
    assert G.matrix.ss.export("csr", raw=True, sort=False)["sorted_cols"]


def test_changed_matrix(capfd):
    G = ga.DiGraph(Matrix.from_coo([0, 1], [1, 2], [1, 1], nrows=1000, ncols=1000))
    G.matrix[5, 6] = 1
    G.clear_cache()
    assert_finished(G, capfd, "after clear_cache")


def test_full_join(capfd):  # which adds edges to a graph that is made already
    G, H = (ga.DiGraph.from_coo(ids, ids + 1) for ids in (np.arange(1000), np.arange(1001, 1004)))
    H = ga.DiGraph(H.matrix[1001:, 1001:].new(), id_to_key=range(1001, 1005))
    assert_finished(ga.full_join(G, H), capfd, "the joined graph")


def test_operators_are_made_before_a_call():
    """python-graphblas makes some on first use, and other threads do not find them meanwhile.

    To import one at the top is no way out: `floordiv` takes a second to compile.
    """
    code = """if True:
        import re
        from pathlib import Path
        import graphblas as gb
        import graphblas_algorithms as ga

        for path in Path(ga.__file__).parent.rglob("*.py"):
            names = re.findall(r"\\b(binary|monoid|semiring|unary)\\.(\\w+)", path.read_text())
            for module, name in names:
                if name in getattr(gb, module)._delayed and "tests" not in path.parts:
                    print(f"{path.name}: use another operator than {module}.{name}")
        """
    command = [sys.executable, "-c", code]
    done = subprocess.run(command, capture_output=True, text=True, check=True)  # noqa: S603
    assert done.stdout == ""


def test_clear_cache_while_a_property_is_computed():
    G = ga.Graph.from_coo([0, 1], [1, 2])

    def cleared():  # as another thread may, between storing a value and reading it back
        G.clear_cache()
        return 1

    assert G._cacheit("x", cleared) == 1


def test_from_edges_while_another_thread_imports_pandas():
    pytest.importorskip("pandas")
    code = """if True:
        import sys, threading
        import graphblas_algorithms as ga
        assert "pandas" not in sys.modules
        thread = threading.Thread(target=__import__, args=["pandas"])
        thread.start()
        while "pandas" not in sys.modules:
            pass
        print(list(ga.Graph.from_edges(["a", "b"], ["b", "c"])))
        thread.join()
        """
    command = [sys.executable, "-c", code]
    done = subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603
    assert done.stdout == "['a', 'b', 'c']\n", done.stderr


@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize("view", [False, True])
@pytest.mark.parametrize("change", ["add an edge", "remove an edge"])
def test_a_networkx_graph_that_changes_while_it_is_read(cls, view, change):
    """The nodes and the name of the weight are hashed as they are read. Change the graph then."""
    moment = 0

    def tick():
        nonlocal moment
        moment -= 1
        if moment == 0:
            if change == "add an edge":
                G.add_edge(nodes[0], nodes[3], w=5.0)
            else:
                G.remove_edge(nodes[1], nodes[2])

    class Node:
        def __hash__(self):
            tick()
            return id(self)

    class Name(str):
        __slots__ = ()

        def __hash__(self):
            tick()
            return str.__hash__(self)

    def edges(H):
        rv = {(u, v): w for u, v, w in H.edges(data="w")}
        return rv if H.is_directed() else rv | {(v, u): w for (u, v), w in rv.items()}

    nodes = [Node() for _ in range(5)]
    raised = 0
    for start in count(1):
        G = cls()
        G.add_edges_from((nodes[i], nodes[(i + 1) % 5], {"w": i + 0.5}) for i in range(5))
        H = G.subgraph(nodes[:4]) if view else G
        before = edges(H)
        moment = start
        try:
            A = (ga.DiGraph if G.is_directed() else ga.Graph).from_networkx(H, weight=Name("w"))
        except RuntimeError:
            raised += 1
            continue
        finally:
            is_over, moment = moment > 0, 0
        names = list(A)
        rows, cols, values = (x.tolist() for x in A.matrix.to_coo())
        got = {(names[i], names[j]): w for i, j, w in zip(rows, cols, values, strict=True)}
        assert got in ([before] if is_over else [before, edges(H)])
        if is_over:
            break
    assert raised >= 2 * len(before)  # a node and a name are hashed for each entry
