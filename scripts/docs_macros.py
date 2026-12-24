"""The generated parts of the documentation site, called from the pages under `docs/`.

Zensical's macros plugin loads this module (`zensical.toml`) and calls `define_env`. A page with
`render_macros: true` in its front matter may then use `{{ algorithms() }}` and
`{{ reference("<page>") }}`. Nothing generated is committed, so a new algorithm needs no change to
the pages. If it starts a new module, `REFERENCE` can give that a better page and heading.
"""

import inspect
from functools import cache
from itertools import groupby
from pathlib import Path
from urllib.request import urlopen

import networkx as nx
from mkdocstrings import Inventory
from networkx.utils.backends import _registered_algorithms

import graphblas_algorithms as ga
from _nx_graphblas import get_info

ROOT = Path(__file__).resolve().parent.parent
NETWORKX_DOCS = "https://networkx.org/documentation/stable/"

# The modules on each page of the API reference, with the heading each gets. A module that is not
# here goes on the last page, under its own name.
REFERENCE = {
    "centrality": {
        "centrality": "Centrality",
        "link_analysis": "Link analysis",
        "vitality": "Vitality",
        "communicability_alg": "Communicability",
    },
    "clustering": {
        "cluster": "Clustering",
        "community": "Communities",
        "node_classification": "Labels for nodes",
        "core": "Cores and trusses",
    },
    "components": {
        "components": "Components",
        "traversal": "Searches",
        "dag": "Directed acyclic graphs",
        "transitive": "Transitive closure and reduction",
        "moral": "Moral graphs",
        "lowest_common_ancestors": "Lowest common ancestors",
        "euler": "Eulerian walks",
    },
    "paths": {
        "shortest_paths": "Shortest paths",
        "distance_measures": "Distance measures",
        "flow": "Flows and cuts",
        "connectivity": "Connectivity and disjoint paths",
        "resistance": "Effective resistance",
        "efficiency_measures": "Efficiency",
        "wiener": "Wiener index",
        "simple_paths": "Simple paths",
        "walks": "Walks",
    },
    "links": {
        "similarity": "Similar nodes",
        "embedding": "Vectors for nodes",
        "link_prediction": "Link prediction",
        "boundary": "Boundaries",
        "cuts": "Cuts",
        "structuralholes": "Structural holes",
        "detours": "Local bridges",
        "assortativity": "Assortativity",
    },
    "bipartite": {
        "bipartite": "Bipartite graphs",
    },
    "linalg": {
        "linalg": "Graph matrices",
    },
    "structure": {
        "operators": "Operators",
        "generators": "Subgraphs",
        "contraction": "Contraction",
        "swap": "Random graphs",
        "smallworld": "Small worlds",
        "isolate": "Isolates",
        "selfloops": "Self-loops",
        "reciprocity": "Reciprocity",
        "regular": "Regular graphs",
        "distance_regular": "Distance-regular graphs",
        "smetric": "S-metric",
        "richclub": "Rich club",
        "independent_set": "Independent sets and colorings",
        "dominating": "Dominating sets",
        "matching": "Matchings",
        "cycles": "Cycles",
        "hierarchy": "Hierarchy",
        "isomorphism": "Isomorphism",
        "tournament": "Tournaments",
        "tree": "Trees",
        "triads": "Triads",
        "graphlets": "Small subgraphs",
    },
}

# The headings of NetworkX's modules that the library has not, or under another name.
NETWORKX_TITLES = {
    "classes": "Basic functions",
    "coloring": "Independent sets and colorings",
    "convert": "Conversion",
    "convert_matrix": "Conversion",
    "covering": "Edge covers",
    "minors": "Contraction",
    "mis": "Independent sets and colorings",
    "relabel": "Renaming nodes",
}

# What to say above the table of the functions with this heading.
REMARKS = {
    "Communities": (
        "NetworkX runs `nx.community.louvain_communities`: there is no Louvain method here. "
        "[`ga.label_propagation`](groups.md#groups-with-many-edges-inside) finds groups as well, "
        "and is quick. On one graph of 150,000 edges its groups had the same modularity in a tenth "
        "of the time."
    ),
}

# In `__all__` today, but meant for this package's own use or folded into another name.
_NOT_PUBLIC = {
    "faster_could_be_isomorphic",
    "single_clustering",
    "single_generalized_degree",
    "single_square_clustering",
    "single_triangle",
    "total_triangles",
}


def _title(module):
    return module.replace("_", " ").capitalize()


def _library():
    """The library's functions by module, `{"cluster": {"triangles": <function>, ...}, ...}`.

    Those that are only in `ga.bipartite` are named so: "bipartite.density".
    """
    modules = {}
    for prefix, namespace in {"bipartite.": ga.bipartite, "": ga}.items():
        for name, obj in vars(namespace).items():
            if name.startswith("_") or name in _NOT_PUBLIC or not inspect.isfunction(obj):
                continue
            if prefix and vars(ga).get(name) is obj:
                continue
            # graphblas_algorithms.algorithms.<module>..., or .linalg.<file> and .generators.<file>
            path = obj.__module__.split(".")[1:]
            module = path[1] if path[0] == "algorithms" else path[0]
            if module.startswith("_"):
                raise ValueError(f"`ga.{prefix}{name}` is not public: a module lacks `__all__`")
            modules.setdefault(module, {})[prefix + name] = obj
    return modules


def _path(func):
    # Not `graphblas_algorithms.<name>`, which for `reciprocity` also names a module.
    return f"{func.__module__}.{func.__name__}"


def _source_url(func):
    path = Path(inspect.getsourcefile(func)).relative_to(ROOT).as_posix()
    line = inspect.getsourcelines(func)[1]
    return f"https://github.com/python-graphblas/graphblas-algorithms/blob/main/{path}#L{line}"


@cache
def _networkx_index():
    """The names in NetworkX's reference, and where each one is."""
    with urlopen(NETWORKX_DOCS + "objects.inv") as file:  # noqa: S310
        return Inventory.parse_sphinx(file, domain_filter=["py"])


def _networkx_call(name):
    """How to call the function that backends know as `name`: `nx.bipartite.density`."""
    func = _registered_algorithms[name]
    # NetworkX documents these names. Others, such as `nx.dag`, only happen to work.
    packages = (
        "approximation",
        "bipartite",
        "community",
        "connectivity",
        "node_classification",
        "tournament",
    )
    for prefix in ("nx", *(f"nx.{package}" for package in packages)):
        namespace = nx if prefix == "nx" else getattr(nx, prefix.removeprefix("nx."))
        for public in sorted(vars(namespace), key=lambda public: public != func.__name__):
            obj = getattr(namespace, public)
            # Not `obj is func`: a decorator such as `not_implemented_for` makes another object.
            where = getattr(obj, "__module__", None), getattr(obj, "__name__", None)
            if where == (func.__module__, func.__name__):
                return f"{prefix}.{public}"
    return f"{func.__module__}.{func.__name__}"


def _networkx_link(name):
    """How to call it, as a link if NetworkX's reference has it, under its module or a package."""
    call = _networkx_call(name)
    path = _registered_algorithms[name].__module__
    while "." in path:
        if item := _networkx_index().get(f"{path}.{call.rpartition('.')[2]}"):
            return f"[`{call}`]({NETWORKX_DOCS}{item.uri})"
        path = path.rpartition(".")[0]
    return f"`{call}`"


def reference(page):
    """An entry for every library function in the modules `REFERENCE` gives `page`."""
    modules = _library()
    titles = REFERENCE[page]
    if page == list(REFERENCE)[-1]:
        placed = {module for part in REFERENCE.values() for module in part}
        titles = titles | {module: _title(module) for module in sorted(modules.keys() - placed)}
    lines = []
    for module, title in titles.items():
        if len(titles) > 1:
            lines += [f"## {title}", ""]
        for name, func in sorted(modules[module].items(), key=lambda item: item[1].__name__):
            links = f"[Source]({_source_url(func)})"
            name = name.removeprefix("bipartite.")
            if name in _registered_algorithms:
                links += f" | NetworkX: {_networkx_link(name)}"
            lines += [f"::: {_path(func)}", "", links, ""]
    return "\n".join(lines)


def algorithms():
    """A table for each NetworkX module, a row for each function the backend implements."""
    titles = {module: title for part in REFERENCE.values() for module, title in part.items()}
    titles |= NETWORKX_TITLES

    def title_of(name):
        path = _registered_algorithms[name].__module__
        module = path.removeprefix("networkx.").removeprefix("algorithms.").split(".")[0]
        return titles.get(module) or _title(module)

    library = {name: func for funcs in _library().values() for name, func in funcs.items()}
    functions = get_info()["functions"]
    names = functions.keys() & _registered_algorithms.keys()
    names = sorted(names, key=lambda name: (title_of(name), _networkx_call(name)))
    lines = ['<div class="algorithms" markdown>', ""]
    for title, group in groupby(names, title_of):
        lines += [f"## {title}", ""]
        if title in REMARKS:
            lines += [REMARKS[title], ""]
        lines += ["| Function | Library | Notes |", "| - | - | - |"]
        for name in group:
            func = _registered_algorithms[name]
            prefix = "bipartite." if ".bipartite." in func.__module__ else ""
            ours = library.get(prefix + func.__name__) or library.get(name)
            ours = f"[API][{_path(ours)}]" if ours else ""
            notes = [functions[name].get("additional_docs", "")]
            notes += [
                f"`{header.split(' :')[0]}`: {prose}"
                for header, prose in functions[name].get("extra_parameters", {}).items()
            ]
            notes = "<br>".join(" ".join(note.split()) for note in notes if note)
            notes = notes.replace("|", "\\|")
            lines.append(f"| {_networkx_link(name)} | {ours} | {notes} |")
        lines.append("")
    return "\n".join([*lines, "</div>"])


def define_env(env):
    env.macro(algorithms)
    env.macro(reference)
