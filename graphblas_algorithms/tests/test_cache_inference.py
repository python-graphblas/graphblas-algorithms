"""What a graph infers from the properties it has cached, against what a fresh graph computes."""

import random
import re

import graphblas as gb
import networkx as nx
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.classes import DiGraph, Graph

# The reductions to ask for: monoids, and an aggregator, whose results combine differently;
# not "any", whose answer may differ with the order it reads values in.
OPS = ["plus", "min", "max", "times", "count"]
REDUCTION = re.compile(r"[a-z]+_(rowwise|columnwise|element)[+-]$|[a-z]+_diagonal$")


def property_names(cls):
    # The class's reductions grow as they are asked for, so take its others and add our own.
    names = {name for name in cls._get_property if not REDUCTION.match(name)}
    names |= set(cls._cache_aliases)
    # `iso_value` raises KeyError after `is_iso` is cached as False; #121 rewrites both.
    names.discard("iso_value")
    for op in OPS:
        for sign in "+-":
            names |= {f"{op}_rowwise{sign}", f"{op}_columnwise{sign}", f"{op}_element{sign}"}
        names.add(f"{op}_diagonal")
    return sorted(names)


def vector_names(cls):
    """The names whose values are Vectors, which may also be asked for under a mask."""
    names = [name for name in property_names(cls) if "_rowwise" in name or "_columnwise" in name]
    names += [name for name in cls._cache_aliases if name.endswith(("degrees+", "degrees-"))]
    names += ["diag"]
    if cls is DiGraph:
        names += ["recip_degrees+", "recip_degrees-", "total_degrees+", "total_degrees-"]
    return sorted(set(names))


def algorithms(cls):
    rv = {"degree_centrality": ga.degree_centrality}
    if cls is DiGraph:
        rv.update(
            in_degree_centrality=ga.in_degree_centrality,
            out_degree_centrality=ga.out_degree_centrality,
            reciprocity=ga.reciprocity,
            overall_reciprocity=ga.overall_reciprocity,
        )
    return rv


def random_matrix(rng, cls):
    """Up to 6 nodes, any density, loops on some nodes or none, one value or several."""
    # At least one: python-graphblas 2026.11 counts the entries of a 0 by 0 matrix as 1.
    n = rng.randint(1, 6)
    dtype = rng.choice(["FP64", "INT64", "BOOL"])
    p = rng.random()
    weights = [rng.choice([-2, 1, 3])] if rng.random() < 0.3 else [-2, -1, 1, 2, 3]
    cells = {}
    for u in range(n):
        for v in range(u + 1 if cls is Graph else 0, n):
            if u != v and rng.random() < p:
                cells[u, v] = rng.choice(weights)
    if rng.random() < 0.7:
        for u in rng.sample(range(n), rng.randint(0, n)):
            cells[u, u] = rng.choice(weights)
    if cls is Graph:
        cells.update({(v, u): w for (u, v), w in list(cells.items())})
    values = [True] * len(cells) if dtype == "BOOL" else list(cells.values())
    rows = [u for u, _ in cells]
    cols = [v for _, v in cells]
    return gb.Matrix.from_coo(rows, cols, values, nrows=n, ncols=n, dtype=dtype)


def sig(value):
    """A value as plain data, with its dtype, to compare one from a cache with a fresh one."""
    if isinstance(value, (gb.Matrix, gb.Vector)):
        entries = tuple(tuple(x.tolist()) for x in value.to_coo())
        return (type(value).__name__, str(value.dtype), value.shape, entries)
    if isinstance(value, gb.Scalar):
        return ("Scalar", str(value.dtype), value.value)
    if isinstance(value, float):
        return round(value, 12)
    return value


def outcome(call, G):
    try:
        return sig(call(G))
    except Exception as exc:  # The same error as a fresh graph's is the same answer.
        return ("raised", type(exc).__name__)


def mismatches(cls, seed, trials):
    """The steps of random fill orders whose answer is not a fresh graph's."""
    rng = random.Random(seed)  # noqa: S311 (a seeded order, not a secret)
    names = property_names(cls)
    vectors = vector_names(cls)
    algos = algorithms(cls)
    wrong = []
    for _ in range(trials):
        A = random_matrix(rng, cls)
        G = cls(A.dup())
        steps = []
        for _ in range(rng.randint(1, 10)):
            x = rng.random()
            fresh = None
            if x < 0.15:
                label = rng.choice(sorted(algos))
                call = algos[label]
            elif x < 0.35:
                label = rng.sample(names, 3)
                call = lambda G, label=label: tuple(map(sig, G.get_properties(label)))  # noqa: E731
                # Each from a fresh graph of its own, as the others may be asked first.
                fresh = lambda G, label=label: tuple(  # noqa: E731
                    sig(type(G)(G._A.dup()).get_property(name)) for name in label
                )
            elif x < 0.5:
                name = rng.choice(vectors)
                ids = sorted(rng.sample(range(A.nrows), rng.randint(0, A.nrows)))
                label = (name, ids)
                mask = gb.Vector.from_coo(ids, True, size=A.nrows, dtype=bool).S
                call = lambda G, name=name, mask=mask: G.get_property(name, mask=mask)  # noqa: E731
            else:
                label = rng.choice(names)
                call = lambda G, label=label: G.get_property(label)  # noqa: E731
            fresh = fresh or call
            steps.append(label)
            got = outcome(call, G)
            expected = outcome(fresh, cls(A.dup()))
            if got != expected:
                wrong.append((A.to_coo(), str(A.dtype), list(steps), got, expected))
    return wrong


@pytest.mark.parametrize("cls", [Graph, DiGraph], ids=["Graph", "DiGraph"])
@pytest.mark.parametrize("seed", range(4))
def test_random_fill_orders_against_a_fresh_graph(cls, seed):
    assert not mismatches(cls, seed, 100)


def directed_or_not(cls, edges, n):
    rows = [u for u, _, _ in edges]
    cols = [v for _, v, _ in edges]
    A = gb.Matrix.from_coo(rows, cols, [w for _, _, w in edges], nrows=n, ncols=n)
    if cls is Graph:
        A = gb.binary.first(A | A.T).new()
    return A


@pytest.mark.parametrize("cls", [Graph, DiGraph], ids=["Graph", "DiGraph"])
@pytest.mark.parametrize("loop", [True, False], ids=["a loop", "no loop"])
@pytest.mark.parametrize(
    "first",
    [
        [counts, "has_self_edges"] if before is None else [before, counts, "has_self_edges"]
        for counts in ["count_rowwise+", "count_rowwise-", "count_columnwise+", "count_columnwise-"]
        for before in [None, "offdiag"]
    ],
    ids=" ".join,
)
@pytest.mark.parametrize("asked", ["count_element+", "count_element-"])
def test_count_element_from_the_counts_of_rows_or_columns(cls, loop, first, asked):
    edges = [(0, 1, 1.0), (0, 2, 1.0), (1, 2, 1.0)] + ([(2, 2, 1.0)] if loop else [])
    A = directed_or_not(cls, edges, 3)
    G = cls(A.dup())
    for name in first:
        G.get_property(name)
    expected = A.nvals if asked.endswith("+") else A.select("offdiag").new().nvals
    assert G.get_property(asked).value == expected


# Edges on 3 nodes, and whether a weight on the diagonal is negative.
NEGATIVE_DIAGONAL = {
    "a loop of 1, -2 off it": ([(0, 1, -2.0), (1, 2, 3.0), (2, 2, 1.0)], False),
    "a loop of 1, 3 and 4 off it": ([(0, 1, 3.0), (1, 2, 4.0), (2, 2, 1.0)], False),
    "a loop of -1, 3 and 4 off it": ([(0, 1, 3.0), (1, 2, 4.0), (2, 2, -1.0)], True),
    "a loop of -3, -2 off it": ([(0, 1, -2.0), (2, 2, -3.0)], True),
    "a loop of -2, -3 off it": ([(0, 1, -3.0), (2, 2, -2.0)], True),
}


@pytest.mark.parametrize("cls", [Graph, DiGraph], ids=["Graph", "DiGraph"])
@pytest.mark.parametrize(
    "cached",
    [
        ["min_element+"],
        ["has_negative_edges+"],
        ["min_element+", "min_element-"],
        ["has_negative_edges+", "min_element-"],
        ["has_negative_edges+", "has_negative_edges-"],
    ],
    ids=" ".join,
)
@pytest.mark.parametrize("name", list(NEGATIVE_DIAGONAL))
def test_negative_diagonal_from_what_is_cached(cls, name, cached):
    edges, expected = NEGATIVE_DIAGONAL[name]
    G = cls(directed_or_not(cls, edges, 3))
    for key in cached:
        G.get_property(key)
    assert G.get_property("has_negative_diagonal") == expected


def test_negative_edge_cycle_after_the_least_weight_is_cached():
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, -2.0), (1, 2, 3.0), (2, 2, 1.0)])  # no negative cycle
    H = DiGraph.from_networkx(G, weight="weight")
    H.get_property("min_element+")
    assert nx.negative_edge_cycle(H) is nx.negative_edge_cycle(G, backend="networkx") is False


@pytest.mark.parametrize("dtype", ["FP64", "INT64", "BOOL"])
@pytest.mark.parametrize(
    "first",
    [
        [],
        ["diag", "recip_degrees-"],
        ["diag", "recip_degrees+"],
        ["has_self_edges", "recip_degrees+"],
        ["offdiag", "recip_degrees-"],
        ["L-", "U-", "has_self_edges", "recip_degrees-"],
    ],
    ids=lambda first: " ".join(first) or "fresh",
)
def test_reciprocal_degrees_are_counts_in_any_fill_order(first, dtype):
    # Node 1 has a loop and two reciprocated edges; node 2, a loop alone.
    A = gb.Matrix.from_coo([0, 1, 1, 1, 2, 2], [1, 0, 1, 3, 2, 3], 2, nrows=4, ncols=4, dtype=dtype)
    G = DiGraph(A.dup())
    G.get_properties(first)
    mask = gb.Vector.from_coo([1, 2], True, size=4).S
    for name in ["recip_degrees+", "recip_degrees-"]:
        fresh = DiGraph(A.dup()).get_property(name)
        assert fresh.dtype == "INT64"
        assert G.get_property(name, mask=mask).isequal(fresh.dup(mask=mask), check_dtype=True)
        assert G.get_property(name).isequal(fresh, check_dtype=True)


def test_clustering_of_one_node_reads_the_cached_degrees(monkeypatch):
    G = nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3), (2, 2)])
    expected = [nx.clustering(G, node, backend="networkx") for node in G]
    extract = gb.Matrix.__getitem__
    for name in ["degrees-", "degrees+"]:
        H = Graph.from_networkx(G)
        H.get_property(name)
        rows = []

        def spy(A, index, rows=rows):
            rows.append(index)
            return extract(A, index)

        monkeypatch.setattr(gb.Matrix, "__getitem__", spy)
        assert [nx.clustering(H, node) for node in G] == pytest.approx(expected)
        monkeypatch.undo()
        # A row of each node for its triangles, and none more for its degree.
        assert len(rows) == len(G)
