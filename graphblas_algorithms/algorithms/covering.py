from ._helpers import as_graph

__all__ = ["is_edge_cover"]


def is_edge_cover(G, cover):
    """Whether every node of `G` is an end of one of the pairs in `cover`.

    `cover` holds pairs of labels. As in NetworkX, they need not be edges of `G`.
    """
    G = as_graph(G, values=False)
    covered = {node for edge in cover for node in edge}
    return all(node in covered for node in G)
