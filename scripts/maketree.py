#!/usr/bin/env python
"""Run this script to update the API tree in README.md when adding or removing nxapi functions."""

from io import StringIO
from pathlib import Path

import rich
from rich.tree import Tree


def trim(name):
    for prefix in ["networkx.algorithms.", "networkx.", "graphblas_algorithms.nxapi."]:
        if name.startswith(prefix):
            return name[len(prefix) :]
    raise ValueError(f"{name!r} does not begin with a recognized prefix")


def get_names():
    """Where NetworkX has each function we dispatch: `centrality.katz.katz_centrality`."""
    from networkx.utils.backends import _registered_algorithms

    from _nx_graphblas.core import get_functions

    names = []
    for name, func in get_functions().items():
        # Our modules mirror NetworkX's, for a name that the running NetworkX is too old to have.
        func = _registered_algorithms.get(name, func)
        fullname = trim(f"{func.__module__}.{func.__name__}")
        names.append(fullname if func.__name__ == name else f"{fullname} ({name})")
    return sorted(names)


README_BEGIN = '[//]: # "Begin auto-generated code"'
README_END = '[//]: # "End auto-generated code"'


def splice(path, text, begin, end):
    """Replace what lies between the `begin` and `end` markers of `path` with `text`.

    Each marker, with its newline, must appear exactly once, so a damaged or duplicated marker
    raises instead of leaving the file unchanged or splicing into the wrong block. UTF-8 on
    both sides, since the README tree is box-drawing characters.
    """
    old = path.read_text(encoding="utf-8")
    begin, end = f"{begin}\n", f"{end}\n"
    counts = {m.strip(): old.count(m) for m in (begin, end)}
    if any(n != 1 for n in counts.values()):
        found = ", ".join(f"{m!r} found {n} times" for m, n in counts.items())
        raise ValueError(f"{path}: expected each generator marker exactly once, but {found}")
    start = old.index(begin) + len(begin)
    stop = old.index(end, start)
    path.write_text(old[:start] + text + old[stop:], encoding="utf-8")


def main(print_to_console=True, readme_path=None):
    """Write the algorithm tree into README.md; a test passes the path of a copy."""
    if readme_path is None:
        readme_path = Path(__file__).parent.parent / "README.md"
    fullnames = get_names()
    tree = Tree("graphblas_algorithms.nxapi")
    subtrees = {}

    def addtree(path):
        if path in subtrees:
            rv = subtrees[path]
        elif "." not in path:
            rv = subtrees[path] = tree.add(path)
        else:
            subpath, last = path.rsplit(".", 1)
            subtree = addtree(subpath)
            rv = subtrees[path] = subtree.add(last)
        return rv

    for fullname in fullnames:
        addtree(fullname)
    if print_to_console:
        rich.print(tree)
    s = StringIO()
    rich.print(tree, file=s)
    splice(readme_path, f"\n```\n{s.getvalue()}```\n\n", README_BEGIN, README_END)
    return tree


if __name__ == "__main__":
    main()
