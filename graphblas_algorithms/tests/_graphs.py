"""Graphs that the tests of many functions make."""

import graphblas_algorithms as ga


def native(G, **kwargs):
    """The NetworkX graph `G` as a graph of this package, with `kwargs` for `from_networkx`."""
    return (ga.DiGraph if G.is_directed() else ga.Graph).from_networkx(G, **kwargs)
