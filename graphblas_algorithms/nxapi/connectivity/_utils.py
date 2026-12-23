from math import ceil

from ..exception import NetworkXError
from ..flow.maxflow import _only_the_algorithm


def from_scratch(bound):
    """NetworkX can reuse what an earlier call built, in graphs of its own."""
    for name in ("auxiliary", "residual"):
        if bound.get(name) is not None:
            return f"`{name}` is not supported"
    return _only_the_algorithm(bound)


def is_pair(G, s, t):
    """Whether the call is about two nodes, both of the graph, and not about the whole graph."""
    if s is None and t is None:
        return False
    if s is None or t is None:
        raise NetworkXError("Both source and target must be specified.")
    for node in (s, t):
        if node not in G:
            raise NetworkXError(f"node {node} not in graph")
    if s == t:
        raise NetworkXError("source and sink are the same node")
    return True


def up_to(cutoff, value, flow_func):
    """A flow stops at `cutoff`, except with the one function that cannot."""
    from networkx.algorithms.flow import preflow_push

    if cutoff is None or flow_func is preflow_push or not cutoff < value:
        return value
    return ceil(max(cutoff, 0))
