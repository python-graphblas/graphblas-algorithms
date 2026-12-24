from ._helpers import as_directed_graph, float_type, no_negative_weights
from .components._labels import strong_component_labels
from .exceptions import EmptyGraphError

__all__ = ["flow_hierarchy"]


@no_negative_weights
def flow_hierarchy(G, *, weighted=True):
    """The share of the edges' total weight on edges that lie on no cycle, from 0 to 1.

    An edge lies on a cycle when its ends are in the same strongly connected component. Raises
    EmptyGraphError if there are no edges, ZeroDivisionError if the weights sum to 0, and ValueError
    if one is negative.

    `weighted=False` leaves out the weights, so each edge counts as 1.
    """
    G = as_directed_graph(G, weighted=weighted)
    rows, cols, weights = G._A.to_coo()
    if len(weights) == 0:
        raise EmptyGraphError("flow_hierarchy not applicable to empty graphs")
    weights = weights.astype(float_type(G._A).np_type)
    labels = strong_component_labels(G._A)
    on_cycle = weights[labels[rows] == labels[cols]].sum()
    return 1 - on_cycle.item() / weights.sum().item()
