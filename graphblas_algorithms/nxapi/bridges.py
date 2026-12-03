import networkx as nx

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.components._labels import _keys_by_id
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from ._cache import has_reusable_conversion
from ._utils import should_run
from .exception import NodeNotFound

__all__ = ["bridges", "has_bridges"]


def _check(G):
    # A parallel edge is never a bridge, and a GraphBLAS matrix would merge it into one edge.
    # The dispatcher declines a multigraph before the call; a direct call refuses it here.
    if G.is_multigraph():
        raise NotImplementedError("graphblas-algorithms does not support multigraphs")


def _check_root(G, root):
    if root is not None and root not in G:
        raise NodeNotFound(f"Root node {root} is not in graph")


def _faster_from(name, what, *floors, unless=None):
    """A `should_run` rule for `name`: serve a NetworkX graph past one of `floors`.

    A floor is `(nodes, edges per node)`. NetworkX is the rival, as a decline goes to it; the
    cost weighed is the dispatched call's, conversion included. Converting costs about what
    NetworkX's whole search does, edge for edge, so a call that must convert wins only on large
    graphs with edges to spare, and on a forest (fewer edges than nodes) not at all; with no
    floors, never. A call NetworkX will give a cached conversion is served from 10000 nodes.
    `unless(G)`, if given, is the reason to leave a NetworkX graph the rule would serve to
    NetworkX all the same, or None. With `root`, NetworkX
    searches `root`'s component alone, whose size no rule sees before a walk, so such a call is
    served on a cached conversion, or where NetworkX's own `bridges` would have the graph
    converted all the same: it finds the component with the dispatched
    `node_connected_component`, which this backend serves wherever it is in that name's
    priority. Not a view there: NetworkX keeps a view's conversion when the graph under it
    changes, and takes only the component's nodes from that call, so a stale conversion would
    mislead this backend's search alone. Measured for each name on paths, trees, random graphs,
    grids, Watts-Strogatz and Barabasi-Albert graphs of 1e3 to 1e6 nodes (for the blocks, also
    cycles, barbells and a dense random graph), with NetworkX's output read in full.
    """
    least = min((nodes for nodes, _ in floors), default=None)

    def rule(bound):
        reason = weigh(bound)
        G = bound["G"]
        if reason is None and unless is not None and isinstance(G, nx.Graph):
            return unless(G)
        return reason

    def weigh(bound):
        G = bound["G"]
        if not isinstance(G, nx.Graph):
            return None
        n = len(G)
        converted = has_reusable_conversion(name, bound)
        if converted and n >= 10000:
            return None
        if bound.get("root") is not None:
            priority = nx.config.backend_priority
            # NetworkX's views hold their graph as `_graph`.
            if not hasattr(G, "_graph") and "graphblas" in priority.get(
                "node_connected_component", priority.algos
            ):
                return None
            if not converted:
                return (
                    "networkx searches the root's component alone, which may be small, and "
                    f"graphblas would first convert all {n} nodes"
                )
        if converted:
            return (
                f"networkx finds {what} in this graph of {n} nodes sooner than graphblas, "
                "even from the conversion networkx holds"
            )
        if least is not None and n >= least:
            # Half the neighbors listed (a self-loop counts half): G.number_of_edges() takes 20
            # times as long, about 0.2 s on a graph of 1e6 nodes.
            m = sum(map(len, G._adj.values())) / 2
            if any(n >= nodes and m >= per_node * n for nodes, per_node in floors):
                return None
        return f"networkx finds {what} in this graph of {n} nodes sooner than graphblas converts it"

    return rule


_bridges_rule = _faster_from("bridges", "bridges", (100_000, 1.2))
# NetworkX's has_bridges builds every chain but ends its scan of the edges at the first bridge.
_has_bridges_own_rule = _faster_from("has_bridges", "a bridge", (200_000, 2), (300_000, 1.2))


def _has_bridges_rule(bound):
    """Serve `has_bridges` wherever NetworkX's own would have the graph converted all the same.

    NetworkX's `has_bridges` takes the first of the dispatched `bridges`, which this backend
    serves by `bridges`' rule wherever it is in `bridges`' priority. Elsewhere `has_bridges`
    has floors of its own.
    """
    priority = nx.config.backend_priority
    if "graphblas" in priority.get("bridges", priority.algos) and _bridges_rule(bound) is None:
        return None
    return _has_bridges_own_rule(bound)


@not_implemented_for("directed")
@should_run(_bridges_rule)
def bridges(G, root=None):
    """Yield each bridge once, as `(u, v)` with `u` before `v` in the graph's node order.

    That is NetworkX's orientation without `root`; the bridges come sorted by `u`, then by `v`,
    where NetworkX's follow each node's adjacency. A directed graph raises at the call and a
    `root` not in `G` at the first `next()`, as NetworkX's generator does.
    """
    _check(G)
    G = to_undirected_graph(G)
    return _bridges(G, root)


def _bridges(G, root):
    _check_root(G, root)
    us, vs = algorithms.bridge_ids(G, root)
    keys, _ = G._cacheit("keys_by_id", _keys_by_id, G)
    yield from zip(keys[us].tolist(), keys[vs].tolist(), strict=True)


@not_implemented_for("directed")
@should_run(_has_bridges_rule)
def has_bridges(G, root=None):
    _check(G)
    G = to_undirected_graph(G)
    _check_root(G, root)
    return algorithms.has_bridges(G, root)
