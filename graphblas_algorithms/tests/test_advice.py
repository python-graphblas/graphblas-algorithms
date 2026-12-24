"""The code that an error or a warning tells the reader to write works as it stands there."""

import re
import warnings

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix

import graphblas_algorithms as ga

each_class = pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])


def run(message, start, **names):
    """What the code in `message` that begins with `start` gives, with these `names` to work on."""
    [code] = {code for code in re.findall("`(.*?)`", str(message)) if code.startswith(start)}
    exec(f"result = {code}", names)  # noqa: S102
    return names["result"]


def follow(func, *args, start="ga.", **names):
    """What the advice in the TypeError of `func(*args)` gives."""
    with pytest.raises(TypeError) as info:
        func(*args)
    return run(info.value, start, ga=ga, **names)


@each_class
@pytest.mark.parametrize(
    "pairs",
    [[("ann", "bob"), ("bob", "cat")], [(7, 5), (5, 6)], (("ann", "bob", 2), ("cat", "ann", 3))],
)
def test_a_graph_of_pairs(cls, pairs):
    G = follow(cls, pairs, start=f"ga.{cls.__name__}.from_edges(*", pairs=pairs)
    assert type(G) is cls
    expected = cls.from_edges(*map(list, zip(*pairs, strict=True)))
    assert list(G.edges(data=True)) == list(expected.edges(data=True))
    source, target = [pair[0] for pair in pairs], [pair[1] for pair in pairs]
    start = f"ga.{cls.__name__}.from_edges(source"
    H = follow(cls, pairs, start=start, source=source, target=target)
    assert list(H.edges) == list(G.edges)


@each_class
def test_another_weight_for_an_edge(cls):
    G = cls.from_edges(["ann", "bob"], ["bob", "cat"], [2, 3])
    with pytest.raises(TypeError, match="read-only") as info:
        G["ann"]["bob"]["weight"] = 9
    H = run(info.value, "G = ", G=G, u="ann", v="bob", weight=9)
    assert type(H) is cls
    assert {(u, v): d["weight"] for u, v, d in H.edges(data=True)} == {
        ("ann", "bob"): 9,
        ("bob", "cat"): 3,
    }


@pytest.mark.parametrize("name", ["personalized_pagerank", "approximate_personalized_pagerank"])
def test_one_ranking_around_several_nodes(name):
    G = ga.Graph.from_edges(["ann", "ann", "bob", "cat"], ["bob", "cat", "cat", "dan"])
    d = {"ann": 1000, "bob": 1}
    for seeds in [d, G.dict_to_vector(d)]:
        ranks = follow(getattr(ga, name), G, seeds, G=G, seeds=seeds)
        row = Matrix.from_coo([0, 0], [0, 1], [1000, 1], nrows=1, ncols=4)
        expected = ga.personalized_pagerank(G, row)[0, :].new()
        assert ranks.to_dense() == pytest.approx(expected.to_dense())
    assert getattr(ga, name)(G, G.nodes).isequal(getattr(ga, name)(G, list(G)))


def test_alpha_is_no_name():
    G = ga.Graph.from_edges(["ann"], ["bob"], [2.0])
    for call in [ga.pagerank, lambda G, name: ga.personalized_pagerank(G, ["ann"], name)]:
        for alpha in ["weight", None, {"ann": 1}]:
            with pytest.raises(TypeError, match="alpha must be a number"):
                call(G, alpha)
        assert call(G, np.float32(0.5)).isclose(call(G, 0.5))


@pytest.mark.parametrize(
    "name", ["connected_components", "is_connected", "number_connected_components"]
)
def test_the_parts_of_a_directed_graph(name):
    def in_order(result):
        return sorted(map(sorted, result)) if name == "connected_components" else result

    G = ga.DiGraph.from_edges(["ann", "bob", "cat", "eve"], ["bob", "ann", "bob", "fay"])
    for kind in ["weakly", "strongly"]:
        other = name.replace("connected", f"{kind}_connected")
        expected = in_order(getattr(nx, other)(G.to_networkx()))
        for graph in [G, G.matrix]:
            result = follow(
                lambda graph=graph: in_order(getattr(ga, name)(graph)), start=f"ga.{other}(", G=G
            )
            assert in_order(result) == expected


ONE_WAY = {
    "dag_longest_path": (),
    "dag_longest_path_lengths": (),
    "flow_hierarchy": (),
    "is_acyclic": (),
    "is_aperiodic": (),
    "lowest_common_ancestor": (0, 1),
    "lowest_common_ancestors": (),
    "moral_graph": (),
    "topological_generations": (),
    "transitive_reduction": (),
}


@pytest.mark.parametrize("name", ONE_WAY)
def test_what_has_no_meaning_without_directions(name):
    func, args = getattr(ga, name), ONE_WAY[name]
    for G in [ga.Graph.from_coo([0, 1], [1, 2]), ga.Graph.from_coo([], [], n=3)]:
        from_edges = follow(func, G, *args, start="ga.DiGraph.from_edges")
        ends = [[0, 1], [1, 2]] if name != "is_aperiodic" else [[0, 1], [1, 0]]
        func(from_edges(*ends), *args)


@each_class
def test_ids_in_place_of_row_numbers(cls):
    source, target = [10**15, 4 * 10**14], [4 * 10**14, 7]
    with pytest.raises(MemoryError, match="does not fit into memory") as info:
        cls.from_coo(source, target)
    G = run(info.value, "from_edges", from_edges=cls.from_edges)(source, target)
    assert list(G) == [10**15, 4 * 10**14, 7]
    assert len(cls.from_coo(source, target, n=run(info.value, "n="))) == 10**15 + 1
    with pytest.raises(MemoryError, match=r"If these are ids, use `from_edges`$"):
        cls.from_coo([2**60], [0])  # too many for GraphBLAS
    assert len(cls.from_coo([2**60 - 1], [0], n=2**60)) == 2**60

    source, target = [2 * 10**7, 5], [5, 6]
    with pytest.warns(UserWarning, match="a graph of 20000001 nodes, for 2 edges") as record:
        G = cls.from_coo(source, target)
    assert record[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        n = run(record[0].message, "n=")
        assert len(cls.from_coo(source, target, n=n)) == len(G) == n
        # Row numbers: in few nodes, or with edges enough
        cls.from_coo([10**7 - 1], [0])
        ends = np.arange(2 * 10**7 - 150_000, 2 * 10**7)
        cls.from_coo(ends, ends - 1)
