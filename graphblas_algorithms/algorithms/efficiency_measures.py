from graphblas import monoid

from .centrality.harmonic import harmonic_centrality
from .exceptions import NoPath
from .shortest_paths.unweighted import bidirectional_shortest_path_length

__all__ = ["efficiency", "global_efficiency"]


def efficiency(G, u, v):
    try:
        eff = 1 / bidirectional_shortest_path_length(G, u, v)
    except NoPath:
        eff = 0
    return eff


def global_efficiency(G):
    """The mean of `1 / d` over the lengths `d` between ordered pairs of distinct nodes.

    A pair with no path adds 0; the integer 0 for a graph of fewer than two nodes.
    """
    n = len(G)
    if n < 2:
        return 0
    return harmonic_centrality(G).reduce(monoid.plus).get(0) / (n * (n - 1))
