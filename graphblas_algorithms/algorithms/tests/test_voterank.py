from fractions import Fraction

import pytest

import graphblas_algorithms as ga

from .test_dominating import GRAPHS

PATH = ga.Graph.from_coo([0, 1, 2, 3], [1, 2, 3, 4])


def _voterank(G):
    """The definition, in fractions, so that equal votes are equal."""
    edges = list(zip(*(ids.tolist() for ids in G.matrix.to_coo()[:2]), strict=True))
    if not G.is_directed():
        edges += [(u, v) for u, v in edges if u == v]  # a self-loop has two ends
    worth = [Fraction(1)] * len(G)
    chosen = []
    while True:
        votes = [Fraction(0)] * len(G)
        for u, v in edges:
            votes[u] += worth[v]
        for node in chosen:
            votes[node] = Fraction(0)
        if not any(votes):
            return chosen
        best = votes.index(max(votes))
        chosen.append(best)
        worth[best] = Fraction(0)
        for neighbor in {v for u, v in edges if u == best}:
            worth[neighbor] = max(worth[neighbor] - Fraction(len(G), len(edges)), Fraction(0))


@pytest.mark.parametrize("G", GRAPHS.values(), ids=GRAPHS)
def test_every_node_chosen_has_the_most_votes(G):
    expected = _voterank(G)
    assert ga.voterank(G) == expected
    assert ga.voterank(G, 3) == expected[:3]


def test_the_number_of_nodes():
    assert ga.voterank(PATH) == [1, 3]
    assert ga.voterank(PATH, 1) == [1]
    assert ga.voterank(PATH, 99) == [1, 3]
    assert ga.voterank(PATH, 0) == []


def test_the_nodes_are_given_by_label():
    assert ga.voterank(ga.Graph(PATH.matrix, id_to_key=[4, 3, 2, 1, 0])) == [3, 1]
