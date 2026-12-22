import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")
NAMES = [
    "asyn_lpa_communities",
    "fast_label_propagation_communities",
    "label_propagation_communities",
]


def _votes(G, node, label, weight):
    """How much each label counts for around a node, in every edge's both directions."""
    votes = {}
    edges = [(v, data) for _, v, data in G.edges(node, data=True)]
    if G.is_directed():
        edges += [(u, data) for u, _, data in G.in_edges(node, data=True)]
    for neighbor, data in edges:
        if neighbor != node:
            votes[label[neighbor]] = votes.get(label[neighbor], 0) + data.get(weight, 1)
    return votes


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("weight", [None, "weight"])
def test_each_node_is_where_most_of_its_neighbors_are(name, weight):
    if weight and name == "label_propagation_communities":
        pytest.skip("takes no weight")
    func = getattr(nx.community, name)
    for seed in range(20):
        directed = name.startswith("fast") and seed % 2 == 1
        G = nx.gnp_random_graph(26, 0.1, seed=seed, directed=directed)
        for i, (_, _, data) in enumerate(G.edges(data=True)):
            data["weight"] = i % 5 / 4
        G = nx.relabel_nodes(G, "zyxwvutsrqponmlkjihgfedcba".__getitem__)
        H = (ga.DiGraph if directed else ga.Graph).from_networkx(G, weight="weight")
        kwargs = {} if name == NAMES[2] else {"weight": weight, "seed": seed}
        communities = list(func(H, **kwargs))
        assert nx.community.is_partition(G, communities)
        label = {node: i for i, nodes in enumerate(communities) for node in nodes}
        for node in G:
            if votes := _votes(G, node, label, weight):
                assert votes[label[node]] >= max(votes.values()) - 1e-9
            else:
                assert len(communities[label[node]]) == 1


@pytest.mark.parametrize("name", NAMES)
def test_as_many_communities_as_networkx_finds(name):
    """The three differ most in how they break ties, and a grid has many."""
    G = nx.convert_node_labels_to_integers(nx.grid_2d_graph(25, 25))
    func = getattr(nx.community, name)

    def counts(convert, **kwargs):
        rv = []
        for seed in range(6):
            H = nx.empty_graph(np.random.default_rng(seed).permutation(len(G)).tolist())
            H.add_edges_from(G.edges)
            seeds = {} if name == NAMES[2] else {"seed": seed}
            rv.append(len(list(func(convert(H), **seeds, **kwargs))))
        return np.mean(rv)

    ours = counts(ga.Graph.from_networkx)
    assert ours == pytest.approx(counts(lambda H: H, backend="networkx"), rel=0.25)


@pytest.mark.parametrize("name", NAMES)
def test_the_same_answer_twice(name):
    H = ga.Graph.from_networkx(nx.grid_2d_graph(10, 10))
    kwargs = {} if name == NAMES[2] else {"seed": 5}
    first, second = (list(getattr(nx.community, name)(H, **kwargs)) for _ in range(2))
    assert first == second


def test_what_is_not_supported():
    G = nx.path_graph(4)
    nx.set_edge_attributes(G, -1, "weight")
    H = ga.Graph.from_networkx(G, weight="weight")
    D = ga.DiGraph.from_networkx(nx.DiGraph(G), weight="weight")
    for name in NAMES[:2]:
        func = getattr(nx.community, name)
        with pytest.raises(NotImplementedError):
            func(H, weight="weight")
        assert nx.community.is_partition(G, list(func(H)))
        # NetworkX answers for its own graph
        with nx.config(backend_priority=["graphblas"]):
            assert nx.community.is_partition(G, list(func(G, weight="weight", seed=1)))
    with pytest.raises(NotImplementedError):
        nx.community.asyn_lpa_communities(D)
    with pytest.raises(NotImplementedError):
        ga.nxapi.community.asyn_lpa_communities(D)
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.community.label_propagation_communities(D)
