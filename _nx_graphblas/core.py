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
            'Nodes processed at once, as a count or a memory size such as "1 GiB"; smaller uses '
            "less memory, None means all."
        ),
    ),
}

# NetworkX adds integer weights as Python integers; here they are 64-bit (`checked_sum_type`).
_SUM_OVERFLOW = (
    "Raises OverflowError rather than add integer weights whose absolute values sum to 2**63\n"
    "or more"
)
_NEGATIVE_EDGES = (
    "Lengths are Bellman-Ford's, so a negative edge without a negative cycle is answered where\n"
    'NetworkX\'s Dijkstra raises "Contradictory paths found". An edge\n'
    "with a weight of NaN is not used."
)

_USEBOUNDS = (
    "`usebounds` makes no difference: bounds are always used on an undirected graph without\n"
    "weights or with integer weights, and never elsewhere."
)

_ISOLATED = (
    "A node with no neighbor but itself, in either direction, is isolated and gets nan,\n"
    "whether or not ``nodes`` is given."
)

_ADDED_EDGES = "In a graph with weights, the edges it adds have a weight of 1."
_CHANGES = "A change to the graph while the result is being read is not noticed."

_CONSTANT_DEGREE = "The result is nan if all edges start, or all end, at nodes of the same degree."
_ROUNDED_DEGREES = (
    "With float weights, rounding can make equal weighted degrees count as different."
)

_BARE_EDGES = "An edge without data weighs 1 in the result when the other graph is weighted."

_ONE_PATH = "Where there are several shortest paths, the one returned may differ from NetworkX's."
_ONE_DIJKSTRA_PATH = _ONE_PATH + "\n" + _NEGATIVE_EDGES

# Prose NetworkX shows under a function's documentation, for behaviour its docstring does not
# describe.
_ADDITIONAL_DOCS = {
    "all_pairs_shortest_path": _ONE_PATH,
    "attribute_mixing_matrix": (
        "Without ``mapping``, the values are in the order in which they first occur in the nodes."
    ),
    "average_shortest_path_length": (
        '`method` makes no difference to the lengths, except that "unweighted" ignores `weight`.\n'
        "Negative edges are allowed when there is no negative cycle."
    ),
    "betweenness_centrality": "``weight`` is not supported.",
    "betweenness_centrality_subset": "``weight`` is not supported.",
    "bfs_edges": (
        "Where a node could have several parents, the first of them in node order is used, so the\n"
        "tree and the order of its edges may differ from NetworkX's. With ``sort_neighbors`` both\n"
        "are the same as NetworkX's, but the search is slower."
    ),
    "bfs_labeled_edges": (
        "The order of the edges, and which of them are tree edges and which forward edges, may\n"
        "differ from NetworkX's."
    ),
    "bfs_layers": "The nodes of a layer may come in another order than NetworkX's.",
    "bfs_successors": (
        "The children are those of the ``bfs_edges`` tree, which may differ from NetworkX's\n"
        "unless ``sort_neighbors`` is given."
    ),
    "bfs_tree": (
        "The tree is the one ``bfs_edges`` gives, which may differ from NetworkX's unless\n"
        "``sort_neighbors`` is given."
    ),
    "butterflies": "Self-loops are ignored.",
    "center": _USEBOUNDS,
    "closeness_centrality": _NEGATIVE_EDGES,
    "constraint": _ISOLATED,
    "color": "Returns a two-coloring that may differ from NetworkX's.",
    "cut_size": _SUM_OVERFLOW + ".",
    "diameter": _USEBOUNDS,
    "edge_betweenness_centrality": (
        "``weight`` is not supported. The edges may come in a different order from ``G.edges()``."
    ),
    "edge_betweenness_centrality_subset": (
        "``weight`` is not supported. Each edge's score is its share of the shortest paths, which\n"
        "NetworkX sometimes splits equally among a node's edges."
    ),
    "edge_bfs": (
        "The edges may come in another order than NetworkX's, and an edge between two nodes\n"
        "equally far from ``source`` may be crossed from its other end."
    ),
    "effective_size": (
        f"{_ISOLATED}\n"
        "Without ``nodes``, NetworkX 3.7 and earlier normalize the weights of a weighted or\n"
        "directed graph wrongly, so values differ."
    ),
    "ego_graph": (
        "With `distance`, lengths are Bellman-Ford's, so a negative edge without a negative\n"
        'cycle is answered where NetworkX\'s Dijkstra raises "Contradictory paths found", and the\n'
        "call raises OverflowError rather than add integer weights where the number of nodes\n"
        "times the heaviest absolute weight reaches 2**62, as a length could then pass 2**63."
    ),
    "eulerian_circuit": "Returns a circuit that may differ from NetworkX's.",
    "eulerian_path": "Returns a path that may differ from NetworkX's.",
    "group_closeness_centrality": "``weight`` is not supported.",
    "harmonic_centrality": _NEGATIVE_EDGES,
    "hits": "On a graph with no edges every score is 0.0, where NetworkX does not converge.",
    "kosaraju_strongly_connected_components": "``source`` is not supported.",
    "moral_graph": _ADDED_EDGES,
    "node_redundancy": "Self-loops are ignored.",
    "periphery": _USEBOUNDS,
    "predecessor": "The predecessors of a node are listed in node order.",
    "radius": _USEBOUNDS,
    "rich_club_coefficient": "``normalized=True``, the default, is not supported.",
    "robins_alexander_clustering": "Self-loops are ignored. Directed graphs are not supported.",
    "shortest_path": _ONE_DIJKSTRA_PATH,
    "single_source_shortest_path": _ONE_PATH,
    "single_target_shortest_path": _ONE_PATH,
    "topological_generations": _CHANGES,
    "topological_sort": _CHANGES,
    "transitive_closure": _ADDED_EDGES,
    "transitive_closure_dag": _ADDED_EDGES,
    "volume": _SUM_OVERFLOW + ", or to 2**63 over the most times `S` names one node.",
    "wiener_index": _NEGATIVE_EDGES,
    "all_pairs_bellman_ford_path": _ONE_PATH,
    "all_pairs_dijkstra": _ONE_DIJKSTRA_PATH,
    "all_pairs_dijkstra_path": _ONE_DIJKSTRA_PATH,
    "all_pairs_dijkstra_path_length": _NEGATIVE_EDGES,
    "bellman_ford_path": _ONE_PATH,
    "bidirectional_dijkstra": _ONE_DIJKSTRA_PATH,
    "dijkstra_path": _ONE_DIJKSTRA_PATH,
    "johnson": _ONE_PATH,
    "multi_source_dijkstra": _ONE_DIJKSTRA_PATH,
    "multi_source_dijkstra_path": _ONE_DIJKSTRA_PATH,
    "single_source_bellman_ford": _ONE_PATH,
    "single_source_bellman_ford_path": _ONE_PATH,
    "single_source_dijkstra": _ONE_DIJKSTRA_PATH,
    "single_source_dijkstra_path": _ONE_DIJKSTRA_PATH,
    "degree_assortativity_coefficient": _CONSTANT_DEGREE,
    "degree_mixing_dict": f"The degrees are in increasing order. {_ROUNDED_DEGREES}",
    "degree_mixing_matrix": (
        "Without ``mapping``, the degrees are in increasing order.\n" + _ROUNDED_DEGREES
    ),
    "degree_pearson_correlation_coefficient": _CONSTANT_DEGREE,
    "dijkstra_path_length": _NEGATIVE_EDGES,
    "laplacian_centrality": (
        "Directed graphs are not supported. With negative weights the values differ from\n"
        "NetworkX, which takes the absolute value of a weight where it removes an edge."
    ),
    "multi_source_dijkstra_path_length": _NEGATIVE_EDGES,
    "node_degree_xy": f"The pairs are in increasing order. {_ROUNDED_DEGREES}",
    "simrank_similarity": 'A NetworkX graph with an edge "weight" other than 1 is not supported.',
    "single_source_dijkstra_path_length": _NEGATIVE_EDGES,
    "global_reaching_centrality": "``weight`` is not supported.",
    "local_reaching_centrality": "``weight`` is not supported.",
    "number_of_walks": "A count that does not fit a 64-bit integer raises OverflowError.",
    "newman_betweenness_centrality": "``weight`` is not supported.",
    "compose": _BARE_EDGES,
    "condensation": "The components may be numbered in another order than NetworkX's.",
    "disjoint_union": _BARE_EDGES,
    "full_join": _BARE_EDGES,
    "union": _BARE_EDGES,
}

# A graph these names return is rebuilt from one matrix, which holds its values in one type.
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
    "full_join",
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
