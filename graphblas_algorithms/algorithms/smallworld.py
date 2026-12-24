import numpy as np

from ._helpers import as_undirected_graph
from .cluster import transitivity
from .shortest_paths import average_shortest_path_length
from .swap import rewire

__all__ = ["sigma"]


def sigma(G, rounds=100, samples=10, *, seed=None):
    """How much a graph is a small world: well above 1 if it is one, and about 1 if it is random.

    In a small world the paths are about as short as in a random graph, but there are many more
    triangles, as among people. This is `(C / Cr) / (L / Lr)`, with `transitivity` for `C` and
    `average_shortest_path_length`, counting edges, for `L`. `Cr` and `Lr` are their means over
    `samples` random graphs from `rewire(G, rounds, connected=True)`.

    A graph with long paths can have a high value too: a ring of 1,000 nodes, each linked to the
    nearest four, has about 10, though its paths are 22 times as long as at random. So compare the
    paths as well, with those of `rewire(G, connected=True)`.

    The value grows with the number of nodes, so it does not compare graphs of different sizes. In a
    sparse graph it is rough, as a random one has only a few triangles, however large it is: with
    four neighbors for each of 1,000 nodes, it was from 80 to 159 for 30 seeds. More `samples` help.

    This is for small graphs, as it searches from every node of `G` and of each random graph.

    Parameters
    ----------
    G : Graph
        A connected graph. Weights and self-loops are ignored.
    rounds : int
        How often `rewire` goes over all edges to make a random graph.
    samples : int
        How many random graphs to make.
    seed : int or numpy.random.Generator, optional
        As for `numpy.random.default_rng`.

    Returns
    -------
    float
        It is inf if the random graphs have no triangle, and nan if `G` has none either.

    Raises
    ------
    NoPath
        If the graph is not connected.

    Examples
    --------
    A ring in which each knows the four nearest, and a few know somebody far away:

    >>> import graphblas_algorithms as ga
    >>> import numpy as np
    >>> person = np.arange(500)
    >>> one = np.concatenate([person, person, person[::20]])
    >>> other = np.concatenate([person + 1, person + 2, person[::20] * 7 + 100]) % 500
    >>> G = ga.Graph.from_coo(one, other, n=500)
    >>> ga.sigma(G, seed=1) > 5
    True
    """
    G = as_undirected_graph(G)
    if samples < 1:
        raise ValueError(f"samples must be at least 1; got {samples}")
    C, L = _measure(G)
    rng = np.random.default_rng(seed)
    graphs = (rewire(G, rounds, connected=True, seed=rng) for _ in range(samples))
    Cr, Lr = np.mean([_measure(R) for R in graphs], axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(C / Cr * (Lr / L))


def _measure(G):
    return transitivity(G), average_shortest_path_length(G, weighted=False)
