from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import should_run
from ..exception import NetworkXError

__all__ = [
    "bfs_edges",
    "bfs_layers",
    "bfs_successors",
    "descendants_at_distance",
]


def _without_sort_neighbors(bound):
    # NetworkX hands `sort_neighbors` each node's neighbors in the order they were added, which
    # a matrix does not keep; and this walk runs in Python, where NetworkX's own walk of its own
    # graph is faster.
    if bound.get("sort_neighbors") is not None:
        return (
            "a walk with `sort_neighbors` hands it each node's neighbors in the order they were "
            "added, which a matrix does not keep; left to the next backend or NetworkX"
        )
    return None


def _sorted_bfs_edges(G, source, reverse, depth_limit, sort_neighbors):
    """NetworkX's breadth-first walk, asking `sort_neighbors` for each node's neighbors in turn.

    Each node's neighbors come to `sort_neighbors` in the graph's node order. For a function
    that sorts by the nodes, such as `sorted`, the tree is NetworkX's.
    """
    directed = G.is_directed()
    A = G.get_property("AT") if reverse and directed else G._A
    indptr, indices, _values = A.to_csr()
    key_to_id = G._key_to_id
    id_to_key = G.id_to_key
    kind = "digraph" if directed else "graph"

    def neighbors(node):
        try:
            i = key_to_id[node]
        except KeyError:
            # NetworkX's message is its neighbor iterator's.
            raise NetworkXError(f"The node {node} is not in the {kind}.") from None
        ids = indices[indptr[i] : indptr[i + 1]].tolist()
        return iter(sort_neighbors(id_to_key[j] for j in ids))

    # NetworkX's `generic_bfs_edges`.
    if depth_limit is None:
        depth_limit = len(G)
    seen = {source}
    n = len(G)
    depth = 0
    next_parents_children = [(source, neighbors(source))]
    while next_parents_children and depth < depth_limit:
        this_parents_children = next_parents_children
        next_parents_children = []
        for parent, children in this_parents_children:
            for child in children:
                if child not in seen:
                    seen.add(child)
                    next_parents_children.append((child, neighbors(child)))
                    yield parent, child
            if len(seen) == n:
                return
        depth += 1


def _check_source(G, source):
    # The mapping, not `G`, so that an unhashable source raises TypeError, as in NetworkX.
    if source not in G._key_to_id:
        # NetworkX's message is its neighbor iterator's.
        kind = "digraph" if G.is_directed() else "graph"
        raise NetworkXError(f"The node {source} is not in the {kind}.")


@should_run(_without_sort_neighbors)
def bfs_edges(G, source, reverse=False, depth_limit=None, sort_neighbors=None):
    """A breadth-first tree that may differ from NetworkX's (see the backend's notes).

    With `sort_neighbors`, NetworkX's walk, as `_sorted_bfs_edges` gives it.
    """
    G = to_graph(G)
    if sort_neighbors is not None:
        yield from _sorted_bfs_edges(G, source, reverse, depth_limit, sort_neighbors)
        return
    _check_source(G, source)
    yield from algorithms.bfs_edges(G, source, reverse=reverse, depth_limit=depth_limit)


@should_run(_without_sort_neighbors)
def bfs_successors(G, source, depth_limit=None, sort_neighbors=None):
    """The children in `bfs_edges`'s tree, which may differ from NetworkX's."""
    G = to_graph(G)
    if sort_neighbors is not None:
        # NetworkX's grouping of its edges by parent.
        parent = source
        children = []
        for p, c in _sorted_bfs_edges(G, source, False, depth_limit, sort_neighbors):
            if p == parent:
                children.append(c)
                continue
            yield (parent, children)
            children = [c]
            parent = p
        yield (parent, children)
        return
    _check_source(G, source)
    yield from algorithms.bfs_successors(G, source, depth_limit=depth_limit)


def bfs_layers(G, sources):
    G = to_graph(G)
    try:
        for layer in algorithms.bfs_layers(G, sources):
            yield G.vector_to_list(layer)
    except KeyError as e:
        raise NetworkXError(f"The node {e.args[0]} is not in the graph.") from e


def descendants_at_distance(G, source, distance):
    G = to_graph(G)
    try:
        v = algorithms.descendants_at_distance(G, source, distance)
    except KeyError as e:
        raise NetworkXError(f"The node {e.args[0]} is not in the graph.") from e
    return G.vector_to_nodeset(v)
