"""What one function returns, another takes: sets, labels, matchings and edges.

The functions that take them are found by the names of their parameters, so a new one is tested here
from the start.
"""

import builtins
import inspect

import numpy as np
import pytest
from graphblas import Matrix, Vector, binary

import graphblas_algorithms as ga
from graphblas_algorithms import DiGraph, Graph

from .test_every_function import (
    ACYCLIC,
    CIRCUITS,
    FUNCTIONS,
    NODES,
    PARTITION,
    SPECIAL,
    N,
    matrix,
    parameters,
    plain,
    required,
)

GRAPHS = {
    "undirected": Graph(matrix(CIRCUITS, both_ways=True)),
    "bipartite": Graph(matrix(ACYCLIC, both_ways=True)),
    "directed": DiGraph(matrix(CIRCUITS)),
    "acyclic": DiGraph(matrix(ACYCLIC)),
}
LABELS = {
    "component_labels": ga.component_labels,
    "component_labels, strong": lambda G: ga.component_labels(G, strong=True),
    "condensation": lambda G: ga.condensation(G).component,
    "greedy_color": ga.greedy_color,
    "label_propagation": ga.label_propagation,
}


def takers(*names):
    return [(func, p.name) for func in FUNCTIONS for p in parameters(func)[1] if p.name in names]


TAKE_PARTITIONS = [(name, "S") for name in FUNCTIONS if SPECIAL.get(name) is PARTITION]
TAKE_LABELS = [*takers("groups", "labels"), *TAKE_PARTITIONS]
TAKE_SETS = [*NODES, *(x for x in takers("S", "T") if x not in TAKE_PARTITIONS)]


def answers(name, parameter, G, value):
    """The answer as `plain` has it, or None if the function has none for `G` or this value.

    A TypeError that is not about the kind of graph says that the value does not fit.
    """
    kwargs = required(name) | {p.name: 0 for p in parameters(name)[1] if p.name == "seed"}
    try:
        return plain(FUNCTIONS[name](G, **{**kwargs, parameter: value}))
    except TypeError as exc:
        if "Expected an undirected graph" in str(exc) or "Expected a directed graph" in str(exc):
            return None
        raise
    except (ArithmeticError, ValueError, ga.exceptions.GraphBlasAlgorithmException):
        return None


@pytest.mark.parametrize(("name", "parameter"), TAKE_LABELS)
def test_labels(name, parameter):
    found = 0
    for G in GRAPHS.values():
        for giver, give in LABELS.items():
            if giver == "greedy_color" and G.is_directed():
                continue
            labels = give(G)
            answer = answers(name, parameter, G, labels)
            found += answer is not None
            if name in SPECIAL and answer is not None:
                # the same groups as a matrix
                _, column = np.unique(labels.to_dense(), return_inverse=True)
                S = Matrix.from_coo(range(N), column, True)
                S = S.T.new() if parameter == "groups" else S
                assert answers(name, parameter, G, S) == answer
    assert found


@pytest.fixture(scope="module")
def sets():
    """Every BOOL Vector that a function returns, for each graph."""
    result = {}
    for kind, G in GRAPHS.items():
        result[kind] = {}
        for name, func in FUNCTIONS.items():
            if parameters(name)[0].name != "G":
                continue
            try:
                S = func(G, **required(name))
            except (TypeError, ValueError, ga.exceptions.GraphBlasAlgorithmException):
                continue  # not for this kind of graph
            for part in S if isinstance(S, tuple) else [S]:
                if isinstance(part, Vector) and part.dtype == "BOOL":
                    result[kind][name] = part
    assert {"ancestors", "dominating_set", "isolates"} <= result["acyclic"].keys()
    return result


@pytest.mark.parametrize(("name", "parameter"), TAKE_SETS)
def test_sets(name, parameter, sets):
    found = [
        answers(name, parameter, G, S) for kind, G in GRAPHS.items() for S in sets[kind].values()
    ]
    assert any(answer is not None for answer in found)


@pytest.mark.parametrize(("name", "parameter"), takers("matching", "cover"))
@pytest.mark.parametrize("kind", ["undirected", "bipartite"])
def test_matchings(name, parameter, kind):
    G = GRAPHS[kind]
    for seed in range(3):
        ends = ga.maximal_matching(G, seed=seed)
        pairs = [
            (i, j) for i, j in zip(*map(np.ndarray.tolist, ends.to_coo()), strict=True) if i < j
        ]
        answer = answers(name, parameter, G, ends)
        assert answer is not None
        assert answer == answers(name, parameter, G, pairs)
        assert answer or name in {"is_edge_cover", "is_perfect_matching"}


@pytest.mark.parametrize(("name", "parameter"), takers("within"))
def test_edges_within_groups(name, parameter):
    G = GRAPHS["undirected"]
    assert answers(name, parameter, G, ga.edges_within(G, ga.label_propagation(G))) is not None


def test_a_graph_that_is_a_result_has_the_names():
    G = DiGraph(matrix(ACYCLIC), id_to_key="uvwxyz")
    U = Graph(matrix(CIRCUITS, both_ways=True), id_to_key="uvwxyz")
    for result, source in [
        (ga.transitive_closure(G), G),
        (ga.transitive_closure(U), U),
        (ga.transitive_reduction(G), G),
        (ga.minimum_spanning_forest(U), U),
        (ga.maximum_spanning_forest(U), U),
    ]:
        assert type(result) is type(source)
        assert list(result) == list("uvwxyz")
    assert ga.transitive_closure(G).has_edge("u", "z")
    assert ga.shortest_path(ga.maximum_spanning_forest(U), "u", "w") == ["u", "w"]
    assert ga.is_acyclic(ga.condensation(G).graph)


def test_contract_by_the_components_is_the_condensation():
    G = DiGraph.from_coo([0, 1, 1, 2, 3], [1, 0, 2, 3, 2], n=5)
    C, component = ga.condensation(G)
    assert list(C) == [0, 1, 2]
    for labels in [component, ga.component_labels(G, strong=True)]:
        Q = ga.contract(G, labels)
        edges = ga.linalg.adjacency_matrix(Q).select("offdiag").new()
        assert edges.isequal(C.matrix)


def test_a_star_import_brings_no_modules_and_hides_no_builtins():
    names = {name: getattr(ga, name) for name in ga.__all__}
    modules = {name for name, value in names.items() if inspect.ismodule(value)}
    assert modules == {"bipartite", "exceptions"}
    assert not names.keys() & vars(builtins).keys()
    assert names.keys() >= {"Graph", "DiGraph", "pagerank", "laplacian_matrix", "ego_graph"}


def test_pairs_may_be_the_edges_of_a_graph():
    G = Graph.from_edges(["ann", "bob", "cat"], ["bob", "cat", "dan"])
    pairs = G.without_edges(["bob"], ["cat"])
    for F in (pairs, DiGraph.from_edges(["ann", "dan"], ["bob", "cat"])):
        assert ga.is_edge_cover(G, F)
        assert ga.is_perfect_matching(G, F)
    assert not ga.is_edge_cover(G, G.without_edges(["cat"], ["dan"]))
    assert not ga.is_matching(G, G)
    assert ga.is_edge_cover(G, ga.maximum_spanning_forest(G))


@pytest.mark.parametrize("func", [ga.is_edge_cover, ga.is_matching, ga.is_maximal_matching])
def test_a_matrix_of_pairs_has_the_rows_of_the_graph(func):
    """Not labels, although here the row numbers are labels of other nodes."""
    G = Graph.from_edges([3, 1, 0], [2, 0, 2], nodes=[3, 0, 2, 1])
    one_way = Matrix.from_coo([0, 3], [2, 1], True, nrows=4, ncols=4)  # 3-2 and 1-0
    both_ways = binary.any(one_way | one_way.T).new()
    for pairs in (one_way, one_way.T, both_ways):
        assert func(G, pairs)
    D = DiGraph(one_way, key_to_id=G._key_to_id)  # row 3 to row 1 is below the diagonal
    assert func(D, D.matrix)
    if func is not ga.is_edge_cover:  # as with pairs of labels
        assert not func(D, one_way.T)
        assert not func(DiGraph(both_ways), both_ways)
    lone = Matrix.from_coo([0], [3], True, nrows=4, ncols=4)  # 3-1, which is not an edge
    assert not func(G, lone)
    with pytest.raises(ValueError, match=r"is \(5, 5\), but the graph has 4 nodes"):
        func(G, Matrix(bool, 5, 5))


@pytest.mark.parametrize("func", [ga.is_edge_cover, ga.is_matching, ga.is_maximal_matching])
def test_pairs_are_not_the_letters_of_names(func):
    G = Graph.from_edges(["ab"], ["cd"])
    with pytest.raises(TypeError, match="must hold pairs of labels"):
        func(G, {"ab": "cd", "cd": "ab"})
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"u": ["ab"], "v": ["cd"]})  # is iterated over by its columns
    for pairs in (["ab", "cd"], [("ab", "cd", 1)], frame, frame.rename(columns={"u": "ab"})):
        with pytest.raises(ValueError, match=r"edge|pairs of labels"):
            func(G, pairs)
    for pairs in (G.edges, {("ab", "cd")}, [["ab", "cd"]], G.matrix, frame.itertuples(index=False)):
        assert func(G, pairs)
    assert not ga.is_edge_cover(G, frame[:0].itertuples(index=False))


@pytest.mark.parametrize("func", [ga.conductance, ga.normalized_cut_size])
@pytest.mark.parametrize("cls", [Graph, DiGraph])
def test_a_side_without_edges_is_named(func, cls):
    G = cls.from_edges([0, 1, 3], [1, 0, 4], nodes=range(6))
    every_node, lone = G.list_to_vector(range(6)), G.list_to_vector([5])
    labels = ga.component_labels(G)
    for S in (every_node, labels):
        with pytest.raises(ZeroDivisionError, match=r"every node.*\(S == k\).new\(\)"):
            func(G, S)
        with pytest.raises(ZeroDivisionError, match="there is no other side"):
            ga.edge_expansion(G, S)
    with pytest.raises(ZeroDivisionError, match="nodes in `S` add up to 0"):
        func(G, lone)
    with pytest.raises(ZeroDivisionError, match="nodes not in `S` add up to 0"):
        func(G, G.list_to_vector([0, 1, 3, 4]))
    with pytest.raises(ZeroDivisionError, match="nodes in `T` add up to 0"):
        func(G, every_node, lone)
    assert func(G, (labels == 0).new()) == 0


@pytest.mark.parametrize(("name", "parameter"), TAKE_PARTITIONS)
def test_labels_are_whole_numbers(name, parameter):
    """A score for each node would be a group for each node."""
    func, G = getattr(ga, name), GRAPHS["undirected"]
    labels = ga.label_propagation(G, seed=0)
    assert plain(func(G, labels.dup(float))) == plain(func(G, labels))
    one_half = labels.dup(float)
    one_half[0] = 0.5
    for scores in (ga.pagerank(G), one_half, Vector.from_dense(np.full(N, np.nan))):
        with pytest.raises(ValueError, match="a label is a whole number"):
            func(G, scores)


def test_a_set_is_not_labels():
    G = GRAPHS["undirected"]
    S = G.list_to_vector([0, 1, 2])
    with pytest.raises(ValueError, match=r"set of nodes.*`cut_size\(G, S\)`"):
        ga.inter_community_edges(G, S)
    in_or_out = Vector.from_scalar(False, N)
    in_or_out(S.S) << True
    assert ga.inter_community_edges(G, in_or_out) == ga.cut_size(G, S) > 0
    assert ga.inter_community_edges(G, G.list_to_vector(range(N))) == 0
    del in_or_out[N - 1]
    assert ga.inter_community_edges(G, in_or_out) > 0
    # One community, and what is inside it has a meaning
    inside = G.subgraph([0, 1, 2]).number_of_edges()
    assert ga.intra_community_edges(G, S) == inside
