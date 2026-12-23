import numpy as np
import pytest
from graphblas import Vector

import graphblas_algorithms as ga

# Two triangles, joined by the edge between 2 and 3, and two more nodes joined to each other
G = ga.Graph.from_coo([0, 0, 1, 2, 3, 3, 4, 6], [1, 2, 2, 3, 4, 5, 5, 7])


def _classify(G, labels, **kwargs):
    labels = Vector.from_coo(list(labels), list(labels.values()), dtype=int, size=len(G))
    ids, found = ga.classify_nodes(G, labels, **kwargs).to_coo()
    return dict(zip(ids.tolist(), found.tolist(), strict=True))


@pytest.mark.parametrize("alpha", [None, 0.5, 0.99])
def test_a_label_for_each_node_that_one_reaches(alpha):
    expected = {0: 7, 1: 7, 2: 7, 3: 2, 4: 2, 5: 2}
    assert _classify(G, {0: 7, 5: 2}, alpha=alpha) == expected
    assert _classify(G, {0: 7, 5: 2, 7: 0}, alpha=alpha) == {**expected, 6: 0, 7: 0}
    assert _classify(G, {}, alpha=alpha) == {}


def test_a_known_label_can_be_outvoted_with_alpha():
    labels = {0: 1, 1: 1, 2: 0, 3: 1}
    assert _classify(G, labels)[2] == 0
    assert _classify(G, labels, alpha=0.1)[2] == 0
    assert _classify(G, labels, alpha=0.99)[2] == 1


def test_max_iter_is_how_far_a_label_gets():
    path = ga.Graph.from_coo(np.arange(9), np.arange(1, 10))
    for max_iter in range(5):
        assert _classify(path, {0: 3}, max_iter=max_iter) == dict.fromkeys(range(max_iter), 3)


def test_a_neighbor_counts_as_much_as_the_weight():
    path = ga.Graph.from_coo([0, 1], [1, 2], [1, 3])
    assert _classify(path, {0: 0, 2: 1}) == {0: 0, 1: 1, 2: 1}
    path = ga.Graph.from_coo([0, 1], [1, 2], [2.5, 0])
    assert _classify(path, {0: 1, 2: 0}) == {0: 1, 1: 1, 2: 0}
    path = ga.Graph.from_coo([0, 1], [1, 2], [0, 0])
    assert _classify(path, {0: 1}) == {0: 1}


def test_errors():
    with pytest.raises(ValueError, match="Negative weights"):
        _classify(ga.Graph.from_coo([0], [1], [-1]), {0: 1})
    with pytest.raises(ValueError, match="labels must not be negative; got -2"):
        _classify(G, {0: 1, 3: -2})
    for alpha in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="alpha must be between 0 and 1"):
            _classify(G, {0: 1}, alpha=alpha)
    with pytest.raises(TypeError, match="not complex"):
        _classify(ga.Graph.from_coo([0], [1], [1j]), {0: 1})


@pytest.mark.parametrize("alpha", [None, 0.5])
def test_labels_have_to_be_a_vector_of_ints_for_every_node(alpha):
    for labels in ({0: 1}, [1] * len(G), Vector.from_coo([0], [1.5], size=len(G))):
        with pytest.raises(TypeError, match="Expected labels as a Vector of int"):
            ga.classify_nodes(G, labels, alpha=alpha)
    for size in (3, 99):
        with pytest.raises(ValueError, match=f"must have a size of 8, like G; got {size}"):
            ga.classify_nodes(G, Vector.from_coo([0], [1], size=size), alpha=alpha)
    names = ga.Graph.from_edges(["ann", "bob"], ["bob", "cat"])
    labels = names.dict_to_vector({"ann": 4}, dtype=int)
    assert ga.classify_nodes(names, labels, alpha=alpha).to_dense().tolist() == [4, 4, 4]
