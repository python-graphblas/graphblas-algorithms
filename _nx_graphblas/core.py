"""Keep the backend info in ``_nx_graphblas/__init__.py`` in step with the dispatcher.

Run ``python _nx_graphblas/__init__.py``, or ``make plugin-info``, after adding or removing
an algorithm. The generated blocks are delimited by ``BEGIN:``/``END:`` comments.
"""

import inspect
from pathlib import Path

# Backend protocol hooks on the Dispatcher; not algorithms.
_BACKEND_METHODS = {"convert_from_nx", "convert_to_nx", "on_start_tests", "can_run", "should_run"}

# NetworkX parameters newer than its oldest supported release. Absent from that release's
# signatures, they would count as extra there and not elsewhere, so the generated file would
# depend on which NetworkX ran the generator.
_NOT_EXTRA = {
    ("adjacency_matrix", "format"),
    ("closeness_centrality", "sp"),
    ("hits", "method"),
}

# Dispatched names newer than the oldest supported NetworkX, with the release that added each.
# The generated files list them on every version, so they do not depend on which NetworkX ran
# the generators; an older NetworkX never asks this backend for a name it does not have.
_ADDED_IN = {
    "is_cover": "3.7",
    "overlapping_modularity": "3.7",
}

# Docs for parameters beyond NetworkX's signature, keyed by ("function", "parameter") or by
# "parameter" alone; the specific key wins. The generator appends the live default.
_PARAM_DOCS = {
    ("betweenness_centrality", "chunksize"): (
        "chunksize : int or str, optional",
        (
            'Sources walked together, as a count or a memory budget such as "1 GiB" (about 64 '
            "bytes a node per source); a wider batch is faster and holds more memory."
        ),
    ),
    ("betweenness_centrality_subset", "chunksize"): (
        "chunksize : int or str, optional",
        (
            'Sources walked together, as a count or a memory budget such as "1 GiB" (about 64 '
            "bytes a node per source); a wider batch is faster and holds more memory."
        ),
    ),
    ("edge_betweenness_centrality", "chunksize"): (
        "chunksize : int or str, optional",
        (
            'Sources walked together, as a count or a memory budget such as "1 GiB" (about 128 '
            "bytes a node per source); a wider batch is faster and holds more memory."
        ),
    ),
    ("edge_betweenness_centrality_subset", "chunksize"): (
        "chunksize : int or str, optional",
        (
            'Sources walked together, as a count or a memory budget such as "1 GiB" (about 160 '
            "bytes a node per source); a wider batch is faster and holds more memory."
        ),
    ),
    "chunksize": (
        "chunksize : int or str, optional",
        "Split the computation into chunks; may specify size as string or number of rows.",
    ),
}

# NetworkX adds integer weights as Python integers; here they are 64-bit (`checked_sum_type`).
_PATH_OVERFLOW = (
    "Raises OverflowError rather than add integer weights where the number of nodes times the\n"
    "heaviest absolute weight reaches 2**62, as a length could then pass 2**63."
)
_SUM_OVERFLOW = (
    "Raises OverflowError rather than add integer weights whose absolute values sum to 2**63\n"
    "or more"
)
_NEGATIVE_EDGES = (
    "Lengths are Bellman-Ford's, so a negative edge without a negative cycle is answered where\n"
    'NetworkX\'s Dijkstra raises "Contradictory paths found".'
)

# The Wiener index and its relatives sum lengths, or terms of them, over each node's targets.
_LENGTH_SUM_OVERFLOW = (
    "Raises OverflowError rather than add integer weights where the number of nodes times the\n"
    "heaviest absolute weight reaches 2**62, or where the sum over one node's targets could\n"
    "reach 2**63."
)

_ECCENTRICITY_BOUNDS = (
    "`usebounds` bounds the eccentricities on an undirected graph whose lengths are integers;\n"
    "elsewhere every one is computed. The null graph is left to NetworkX.\n"
    + _NEGATIVE_EDGES
    + "\n"
    + _PATH_OVERFLOW
)

_BLOCKS_AUTO = (
    "A NetworkX graph that would have to be converted is left to NetworkX: with the conversion\n"
    "counted the wins were small, and no floor of nodes and edges per node kept out the losses\n"
    "on more than one kind of graph. One NetworkX has converted already is served from 10000\n"
    "nodes. A backend graph is always served."
)
_CORE_SUBGRAPH = (
    "A precomputed `core_number`, or a `k` that is not a real number, is left to NetworkX."
)

# Prose NetworkX shows under a function's documentation, for behaviour its docstring does not
# describe.
_BRIDGES_ROOT = (
    "With `root`, NetworkX searches the root's component alone, so a NetworkX graph is served\n"
    "only on a cached conversion, or, unless it is a view, where this backend serves\n"
    "`node_connected_component`, which NetworkX's own `bridges` then calls. A backend graph\n"
    "is always served; with `root`, the root's component alone is searched where a short walk\n"
    "from the root finds it."
)
_ADDITIONAL_DOCS = {
    "all_pairs_bellman_ford_path_length": _PATH_OVERFLOW,
    "articulation_points": (
        "Each cut node once, in node order, where NetworkX's follow its search.\n" + _BLOCKS_AUTO
    ),
    "average_shortest_path_length": (
        'A `method` other than None, "unweighted", "dijkstra" and "bellman-ford" is left to\n'
        'NetworkX. Lengths are Bellman-Ford\'s, with `method="dijkstra"` too, so a negative edge\n'
        "without a negative cycle is answered where NetworkX's Dijkstra raises\n"
        '"Contradictory paths found".'
    ),
    "bellman_ford_path": _PATH_OVERFLOW,
    "bellman_ford_path_length": _PATH_OVERFLOW,
    "betweenness_centrality": (
        "Unweighted: a call with `weight`, or with `k` short of every node, is left to NetworkX."
    ),
    "betweenness_centrality_subset": "Unweighted: a call with `weight` is left to NetworkX.",
    "bfs_edges": (
        "A breadth-first tree that may differ from NetworkX's, as may the order: a node's parent\n"
        "is its neighbor on the level above first in node order, and each level comes by parent,\n"
        "then child, in node order. `sort_neighbors` is left to NetworkX."
    ),
    "bfs_successors": (
        "The children in `bfs_edges`'s tree, which may differ from NetworkX's, as may the order.\n"
        "`sort_neighbors` is left to NetworkX."
    ),
    "biconnected_component_edges": (
        "Each block's edges come in an order and an orientation of their own, and a self-loop\n"
        "in one block of its node, where NetworkX lists it in the block its search meets it by,\n"
        "or not at all at a node its search starts from, so on the automatic path a NetworkX\n"
        "graph with a self-loop is left to NetworkX.\n" + _BLOCKS_AUTO
    ),
    "biconnected_components": "The blocks come in an order of their own.\n" + _BLOCKS_AUTO,
    "bridges": (
        "Each bridge comes once, as `(u, v)` with `u` before `v` in node order, by `u` and then\n"
        "`v` in node order, which may differ from the order of `G.edges()`. A NetworkX graph\n"
        "that would have to be converted is left to NetworkX, the faster there, unless it has\n"
        "100000 nodes or more and 1.2 edges per node or more; one NetworkX will give a cached\n"
        "conversion is served from 10000 nodes.\n" + _BRIDGES_ROOT
    ),
    "center": _ECCENTRICITY_BOUNDS,
    "closeness_centrality": _NEGATIVE_EDGES,
    "common_neighbor_centrality": (
        "An `alpha` other than a Python int or float, unless it equals 1, is left to NetworkX."
    ),
    "cut_size": _SUM_OVERFLOW + ".",
    "diameter": _ECCENTRICITY_BOUNDS,
    "eccentricity": "A precomputed `sp`, and the null graph, are left to NetworkX.\n"
    + _NEGATIVE_EDGES
    + "\n"
    + _PATH_OVERFLOW,
    "edge_betweenness_centrality": (
        "Unweighted: a call with `weight`, or with `k` short of every node, is left to NetworkX.\n"
        "The edges come by their first ends in node order, then by their second ends in node\n"
        "order, which may differ from the order of `G.edges()`."
    ),
    "edge_betweenness_centrality_subset": (
        "Unweighted: a call with `weight` is left to NetworkX. The edges come by their first ends\n"
        "in node order, then by their second ends in node order, which may differ from the order\n"
        "of `G.edges()`."
    ),
    "ego_graph": (
        "With `distance`, lengths are Bellman-Ford's, so a negative edge without a negative\n"
        'cycle is answered where NetworkX\'s Dijkstra raises "Contradictory paths found", and the\n'
        "call raises OverflowError rather than add integer weights where the number of nodes\n"
        "times the heaviest absolute weight reaches 2**62, as a length could then pass 2**63."
    ),
    "floyd_warshall": _PATH_OVERFLOW,
    "floyd_warshall_predecessor_and_distance": _PATH_OVERFLOW,
    "group_closeness_centrality": "Unweighted: a call with `weight` is left to NetworkX.",
    "gutman_index": 'A graph with a node named "weight" is left to NetworkX.\n'
    + _LENGTH_SUM_OVERFLOW,
    "harmonic_centrality": _NEGATIVE_EDGES,
    "has_bridges": (
        "Served wherever `bridges` would serve the call NetworkX's own `has_bridges` makes to\n"
        "it, as this backend is then in `bridges`' priority. Elsewhere a NetworkX graph that\n"
        "would have to be converted is left to NetworkX, the faster there (its scan of the edges\n"
        "stops at the first bridge), unless it has 200000 nodes or more and 2 edges per node or\n"
        "more, or 300000 nodes and 1.2 edges per node; one NetworkX will give a cached\n"
        "conversion is served from 10000 nodes.\n" + _BRIDGES_ROOT
    ),
    "harmonic_diameter": "A precomputed `sp` is left to NetworkX.\n" + _NEGATIVE_EDGES,
    "hits": (
        "A graph with nodes and no edges gets 0.0 for every node, where NetworkX's power\n"
        'iteration does not converge. `method="svd"` is left to NetworkX.'
    ),
    "hyper_wiener_index": _LENGTH_SUM_OVERFLOW,
    "is_biconnected": _BLOCKS_AUTO,
    "k_core": _CORE_SUBGRAPH,
    "k_corona": _CORE_SUBGRAPH,
    "k_crust": _CORE_SUBGRAPH,
    "k_shell": _CORE_SUBGRAPH,
    "local_efficiency": (
        "The cost is the breadth-first levels times the chunks of walks, so a node whose\n"
        "neighbors induce long paths (the hub of a wheel) is no faster than in NetworkX; the\n"
        "memory stays bounded."
    ),
    "negative_edge_cycle": _PATH_OVERFLOW,
    "periphery": _ECCENTRICITY_BOUNDS,
    "radius": _ECCENTRICITY_BOUNDS,
    "schultz_index": 'A graph with a node named "weight" is left to NetworkX.\n'
    + _LENGTH_SUM_OVERFLOW,
    "single_source_bellman_ford_path_length": _PATH_OVERFLOW,
    "volume": _SUM_OVERFLOW + ", or to 2**63 over the most times `S` names one node.",
    "wiener_index": _NEGATIVE_EDGES + "\n" + _LENGTH_SUM_OVERFLOW,
}

# A graph these names return is rebuilt from one matrix, which holds its values in one type.
# full_join rebuilds its inputs too, but leaves a weighted graph to NetworkX.
_ONE_WEIGHT_TYPE = (
    "Edge weights come back in the one type their matrix holds: mixed ints and floats, or\n"
    "`np.uint64` beside signed ints, as floats (1 as 1.0), bools mixed with numbers as\n"
    "numbers (True as 1 or 1.0), and NumPy scalars as Python numbers. A mix that would\n"
    "change a value, such as an int past 2**53 beside a float, is left to NetworkX."
)
for _name in (
    "compose",
    "disjoint_union",
    "ego_graph",
    "k_core",
    "k_corona",
    "k_crust",
    "k_shell",
    "k_truss",
    "reverse",
    "union",
):
    _doc = _ADDITIONAL_DOCS.get(_name)
    _ADDITIONAL_DOCS[_name] = _ONE_WEIGHT_TYPE if _doc is None else f"{_doc}\n{_ONE_WEIGHT_TYPE}"


def get_functions():
    from graphblas_algorithms.interface import Dispatcher

    return {
        key: val
        for key, val in sorted(vars(Dispatcher).items())
        if callable(val) and not key.startswith("_") and key not in _BACKEND_METHODS
    }


def dq_repr(s):
    """Quote like black does: double quotes unless the string itself contains one."""
    rs = repr(s)
    if rs.startswith("'") and '"' not in rs:
        return f'"{rs[1:-1]}"'
    return rs


def _format_default(value):
    return f'"{value}"' if isinstance(value, str) else repr(value)


def get_extra_parameters(functions=None):
    """Parameters our signature accepts that the NetworkX signature does not.

    Returns the table, the parameters with no entry in `_PARAM_DOCS`, and the names NetworkX
    does not dispatch (left out of the table).
    """
    from networkx.utils.backends import _registered_algorithms

    if functions is None:
        functions = get_functions()
    rv = {}
    undocumented = []
    unregistered = []
    for name, func in functions.items():
        if name not in _registered_algorithms:
            unregistered.append(name)
            continue
        nx_params = set(inspect.signature(_registered_algorithms[name].orig_func).parameters)
        our_sig = inspect.signature(func)
        params = {}
        for pname in sorted(set(our_sig.parameters) - nx_params):
            if (name, pname) in _NOT_EXTRA:
                continue
            param = our_sig.parameters[pname]
            if param.kind in (param.VAR_KEYWORD, param.VAR_POSITIONAL):
                continue
            doc = _PARAM_DOCS.get((name, pname)) or _PARAM_DOCS.get(pname)
            if doc is None:
                header, prose = f"{pname} : optional", ""
                undocumented.append(f"{name}({pname})")
            else:
                header, prose = doc
            if param.default is inspect.Parameter.empty:
                params[header] = prose
            else:
                params[header] = f"{prose} Default {_format_default(param.default)}".lstrip()
        if params:
            rv[name] = params
    return rv, undocumented, unregistered


def get_additional_docs(functions=None):
    """The `_ADDITIONAL_DOCS` entries for dispatched names, and the keys that are not one."""
    if functions is None:
        functions = get_functions()
    rv = {name: doc for name, doc in _ADDITIONAL_DOCS.items() if name in functions}
    return rv, sorted(_ADDITIONAL_DOCS.keys() - functions.keys())


def update_text(text, lines_to_add, target, indent=" " * 4):
    begin = f"# BEGIN: {target}\n"
    end = f"# END: {target}\n"
    for marker in (begin, end):
        # `index` below raises on a missing marker; a duplicate would splice into the wrong block.
        if text.count(marker) != 1:
            raise ValueError(
                f"expected {marker.strip()!r} exactly once, found {text.count(marker)}"
            )
    start = text.index(begin)
    stop = text.index(end)
    to_add = "\n".join(f"{indent}{line}" for line in lines_to_add)
    return f"{text[:start]}{begin}{to_add}\n{indent}{text[stop:]}"


def main(filepath=None):
    filepath = Path(__file__).parent / "__init__.py" if filepath is None else Path(filepath)
    orig_text = filepath.read_text()

    functions = get_functions()
    text = update_text(orig_text, [f'"{name}",' for name in sorted(functions)], "functions")

    extra_params, undocumented, unregistered = get_extra_parameters(functions)
    lines = []
    for name in sorted(extra_params):
        params = extra_params[name]
        lines.append(f'"{name}": {{')
        lines.extend(f"    {dq_repr(h)}: {dq_repr(params[h])}," for h in sorted(params))
        lines.append("},")
    text = update_text(text, lines, "extra_parameters")

    additional_docs, undispatched = get_additional_docs(functions)
    lines = [f"{dq_repr(name)}: {dq_repr(doc)}," for name, doc in sorted(additional_docs.items())]
    text = update_text(text, lines, "additional_docs")

    if undispatched:
        print("In _ADDITIONAL_DOCS but not dispatched: " + ", ".join(undispatched))
    if undocumented:
        print("No description in _PARAM_DOCS for: " + ", ".join(sorted(undocumented)))
    if unregistered:
        print("Not dispatchable in this NetworkX, so not documented: " + ", ".join(unregistered))
    if text != orig_text:
        filepath.write_text(text)
        print(f"Updated {filepath}")
    else:
        print(f"No changes needed for {filepath}")
    return text
