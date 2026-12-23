#!/usr/bin/env python
"""Run the Python examples in the documentation and compare what they print.

Every fenced `pycon` block is a doctest, and every `python` block is executed. The blocks of one
page share a namespace and run in order, in a process of their own, so each page works by itself.
The examples in docstrings, which the API reference shows, run too: each by itself.

    python scripts/check_docs.py      # README.md, CONTRIBUTING.md, pages under docs/, docstrings
    python scripts/check_docs.py docs/library.md
    python scripts/check_docs.py graphblas_algorithms/algorithms/cluster.py
"""

import contextlib
import doctest
import importlib
import io
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
# The indent lets a block sit inside a list item, an admonition or a tab.
BLOCK = re.compile(r"^( *)```(python|pycon)\b[^\n]*\n(.*?)^\1```$", re.MULTILINE | re.DOTALL)
# An example in a docstring
DOCSTRING = re.compile(r"^ +>>> ", re.MULTILINE)
FLAGS = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE | doctest.IGNORE_EXCEPTION_DETAIL


def check_docstrings(path):
    """Run the examples in the docstrings of one module; True if they all pass."""
    name = ".".join(path.resolve().relative_to(ROOT).with_suffix("").parts)
    found = doctest.DocTestFinder().find(importlib.import_module(name), globs={})
    tests = [test for test in found if test.examples]
    runner = doctest.DocTestRunner(optionflags=FLAGS)
    for test in tests:
        runner.run(test)
    failed = runner.summarize(verbose=False).failed
    print(f"{path}: {len(tests)} docstrings, {failed} failures")
    return failed == 0


def check(path):
    """Run the examples of one page; True if they all pass."""
    if path.suffix == ".py":
        return check_docstrings(path)
    text = path.read_text(encoding="utf-8")
    parser = doctest.DocTestParser()
    runner = doctest.DocTestRunner(optionflags=FLAGS)
    namespace = {"__name__": "__main__"}
    blocks = 0
    for blocks, match in enumerate(BLOCK.finditer(text), 1):  # noqa: B007
        indent, language, code = match.groups()
        code = re.sub(f"^{indent}", "", code, flags=re.MULTILINE)
        line = text.count("\n", 0, match.start(3))
        if language == "python":
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile("\n" * line + code, str(path), "exec"), namespace)  # noqa: S102
        else:
            test = parser.get_doctest(code, namespace, path.name, str(path), line)
            runner.run(test, clear_globs=False)
            namespace.update(test.globs)
    failed = runner.summarize(verbose=False).failed
    print(f"{path}: {blocks} blocks, {failed} failures")
    return failed == 0


def main(paths):
    if len(paths) == 1:
        return check(Path(paths[0]))
    ok = True
    pages = [ROOT / "README.md", ROOT / "CONTRIBUTING.md", *sorted((ROOT / "docs").rglob("*.md"))]
    modules = sorted((ROOT / "graphblas_algorithms").rglob("*.py"))
    for path in paths or pages + modules:
        text = Path(path).read_text(encoding="utf-8")
        if DOCSTRING.search(text) if Path(path).suffix == ".py" else BLOCK.search(text):
            command = [sys.executable, "-W", "ignore::UserWarning", __file__, path]
            ok &= subprocess.run(command, check=False).returncode == 0  # noqa: S603
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1:]) else 1)
