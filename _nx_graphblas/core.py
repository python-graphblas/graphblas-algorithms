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
    ("rich_club_coefficient", "n_samples"),
}

# Dispatched names newer than the oldest supported NetworkX, with the release that added each.
# The generated files list them on every version, so they do not depend on which NetworkX ran
# the generators; an older NetworkX never asks this backend for a name it does not have.
_ADDED_IN = {
    "butterflies": "3.7",
    "is_cover": "3.7",
    "overlapping_modularity": "3.7",
}

# Docs for parameters beyond NetworkX's signature, keyed by ("function", "parameter") or by
# "parameter" alone; the specific key wins. The generator appends the live default.
_PARAM_DOCS = {
    "chunksize": (
        "chunksize : int or str, optional",
        (
            'How many nodes to process at once: a count, or a memory size such as ``"1 GiB"``. '
            "Smaller uses less memory. ``None`` takes all at once."
        ),
    ),
}

_NEGATIVE = "Negative edge weights are allowed, but not negative cycles."
_UNWEIGHTED = "``weight`` is not supported."
_NO_WEIGHTED_NX = "Weighted NetworkX graphs are not supported."
_ONLY_ISOLATED = "Only a node with no neighbor but itself gets nan, with or without ``nodes``."
_BFS = (
    "The tree and the order of its edges may differ from NetworkX's, unless ``sort_neighbors`` "
    "is given."
)
_ONE_PATH = "Among several shortest paths, the one returned may differ from NetworkX's."
_GENERATION = "Nodes of the same generation may be in a different order from NetworkX's."
_ORDER = "Results may come in a different order from NetworkX's."
_EDGE_ORDER_AND_DIRECTION = "The order and direction of the edges may differ from NetworkX's."
_EQUAL_WEIGHTS = "Where edges have equal weights, the tree may differ from NetworkX's."
_WEIGHT_OF_1 = "If the result has weights, an edge without one gets a weight of 1."
_NO_LOOPS = "Self-loops are ignored."

# Notes NetworkX shows under its own documentation of a function: what is not supported, and
# results that visibly differ. They are reStructuredText, with a blank line between two points.
_ADDITIONAL_DOCS = {
    "all_pairs_dijkstra_path_length": _NEGATIVE,
    "all_pairs_shortest_path": _ONE_PATH,
    "articulation_points": _ORDER,
    "attracting_components": _ORDER,
    "average_shortest_path_length": _NEGATIVE,
    "bellman_ford_path": _ONE_PATH,
    "bethe_hessian_matrix": _NO_WEIGHTED_NX,
    "betweenness_centrality": _UNWEIGHTED,
    "betweenness_centrality_subset": _UNWEIGHTED,
    "bfs_edges": _BFS,
    "bfs_labeled_edges": (
        "The order of the edges, and which are tree or forward edges, may differ from NetworkX's."
    ),
    "bfs_layers": "Nodes within a layer may be in a different order from NetworkX's.",
    "bfs_successors": _BFS,
    "bfs_tree": _BFS,
    "biconnected_component_edges": _EDGE_ORDER_AND_DIRECTION,
    "biconnected_components": _ORDER,
    "bridges": _ORDER,
    "center": _NEGATIVE,
    "closeness_centrality": "``sp`` is not supported.\n\n" + _NEGATIVE,
    "color": "On a directed graph, a component's two colors may be the reverse of NetworkX's.",
    "compose": _WEIGHT_OF_1,
    "condensation": "The components may be numbered differently from NetworkX's.",
    "constraint": _ONLY_ISOLATED,
    "dag_longest_path": (
        "Among several longest paths, the one returned may differ from NetworkX's."
    ),
    "degree_mixing_matrix": "Without ``mapping``, the degrees are in increasing order.",
    "diameter": _NEGATIVE,
    "dijkstra_path_length": _NEGATIVE,
    "disjoint_union": _WEIGHT_OF_1,
    "eccentricity": _NEGATIVE,
    "edge_betweenness_centrality": _UNWEIGHTED,
    "edge_betweenness_centrality_subset": (
        _UNWEIGHTED + "\n\nScores can differ from NetworkX's, which are not always the edge's "
        "share of the shortest paths."
    ),
    "edge_bfs": _EDGE_ORDER_AND_DIRECTION,
    "edge_boundary": _ORDER,
    "effective_size": (
        _ONLY_ISOLATED + "\n\nOn a weighted or directed graph, or one with self-loops, values can "
        "differ from NetworkX's, which depend on whether ``nodes`` is given."
    ),
    "ego_graph": _NEGATIVE,
    "eulerian_circuit": "The circuit may differ from NetworkX's.",
    "eulerian_path": "The path may differ from NetworkX's.",
    "floyd_warshall_predecessor_and_distance": (
        "Among several shortest paths, the predecessors may follow a different one from NetworkX's."
    ),
    "full_join": _WEIGHT_OF_1,
    "global_reaching_centrality": _UNWEIGHTED,
    "group_closeness_centrality": _UNWEIGHTED,
    "harmonic_centrality": _NEGATIVE,
    "harmonic_diameter": _NEGATIVE,
    "isolates": _ORDER,
    "kosaraju_strongly_connected_components": "``source`` is not supported.\n\n" + _ORDER,
    "laplacian_centrality": (
        "Directed graphs are not supported.\n\n"
        "With negative weights, values differ from NetworkX's."
    ),
    "local_bridges": _ORDER,
    "local_reaching_centrality": _UNWEIGHTED,
    "maximum_spanning_edges": _EQUAL_WEIGHTS + "\n\n" + _ORDER,
    "maximum_spanning_tree": _EQUAL_WEIGHTS,
    "minimum_spanning_edges": _EQUAL_WEIGHTS + "\n\n" + _ORDER,
    "minimum_spanning_tree": _EQUAL_WEIGHTS,
    "moral_graph": "NetworkX graphs with edge or node data are not supported.",
    "multi_source_dijkstra_path_length": _NEGATIVE,
    "newman_betweenness_centrality": _UNWEIGHTED,
    "node_degree_xy": _ORDER,
    "node_redundancy": _NO_LOOPS,
    "number_of_walks": "A count that might not fit in 64 bits raises ``OverflowError``.",
    "periphery": _NEGATIVE,
    "predecessor": "The predecessors of a node may be in a different order from NetworkX's.",
    "radius": _NEGATIVE,
    "rich_club_coefficient": "``normalized=True``, the default, is not supported.",
    "robins_alexander_clustering": _NO_LOOPS,
    "shortest_path": _UNWEIGHTED + "\n\n" + _ONE_PATH,
    "simrank_similarity": _NO_WEIGHTED_NX,
    "single_source_dijkstra_path_length": _NEGATIVE,
    "single_source_shortest_path": _ONE_PATH,
    "single_target_shortest_path": _ONE_PATH,
    "strongly_connected_components": _ORDER,
    "topological_generations": _GENERATION,
    "topological_sort": _GENERATION,
    "transitive_closure": _WEIGHT_OF_1,
    "transitive_closure_dag": _WEIGHT_OF_1,
    "triadic_census": (
        "Self-loops never count. With ``nodelist``, they change some of NetworkX's counts."
    ),
    "union": _WEIGHT_OF_1,
    "wiener_index": _NEGATIVE,
}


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
                default = _format_default(param.default)
                params[header] = f"{prose} Default ``{default}``.".lstrip()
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
