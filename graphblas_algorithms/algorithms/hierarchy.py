from .components.strongly_connected import component_labels

__all__ = ["flow_hierarchy"]


def flow_hierarchy(G):
    """The values of `G`'s edges, as an array, and whether each lies on a cycle.

    An edge lies on a cycle exactly when its ends are in one strongly connected component, as
    a self-loop's are.
    """
    labels = component_labels(G)
    rows, cols, values = G._A.to_coo()
    return values, labels[rows] == labels[cols]
