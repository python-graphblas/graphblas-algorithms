#!/usr/bin/env python
"""Run the Python examples in the documentation and compare what they print.

Every fenced `pycon` block is a doctest, and every `python` block is executed. The blocks of one
page share a namespace and run in order, in a process of their own, so each page works by itself.
The examples in docstrings, which the API reference shows, run too: each by itself. The tests of the
package run all of this, in `test_docs.py`.

    python scripts/check_docs.py                  # every page and docstring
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

ROOT = Path(__file__).resolve().parent.parent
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


def with_examples():
    """The pages and modules that have examples."""
    pages = [ROOT / "README.md", ROOT / "CONTRIBUTING.md", *sorted((ROOT / "docs").rglob("*.md"))]
    modules = sorted((ROOT / "graphblas_algorithms").rglob("*.py"))
    return [
        path
        for path in pages + modules
        if (DOCSTRING if path.suffix == ".py" else BLOCK).search(path.read_text(encoding="utf-8"))
    ]


def check_apart(path):
    """`check`, for a page in a process of its own, since some pages change settings."""
    if path.suffix == ".py":
        return check(path)
    command = [sys.executable, "-W", "ignore::UserWarning", __file__, path]
    return subprocess.run(command, check=False).returncode == 0  # noqa: S603


def main(paths):
    if len(paths) == 1:
        return check(Path(paths[0]))
    failed = [path for path in paths or with_examples() if not check_apart(Path(path))]
    return not failed


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))  # the code beside these pages, whatever is installed
    sys.exit(0 if main(sys.argv[1:]) else 1)
