#!/usr/bin/env python
"""Run the Python examples in the documentation and compare what they print.

Every fenced `pycon` block is a doctest, and every `python` block is executed. The blocks of one
page share a namespace and run in order, in a process of their own, so each page works by itself.

    python scripts/check_docs.py      # README.md, CONTRIBUTING.md and every page under docs/
    python scripts/check_docs.py docs/library.md
"""

import contextlib
import doctest
import io
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
# The indent lets a block sit inside a list item, an admonition or a tab.
BLOCK = re.compile(r"^( *)```(python|pycon)\b[^\n]*\n(.*?)^\1```$", re.MULTILINE | re.DOTALL)
FLAGS = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE | doctest.IGNORE_EXCEPTION_DETAIL


def check(path):
    """Run the examples of one page; True if they all pass."""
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
    for path in paths or [
        ROOT / "README.md",
        ROOT / "CONTRIBUTING.md",
        *sorted((ROOT / "docs").rglob("*.md")),
    ]:
        if BLOCK.search(Path(path).read_text(encoding="utf-8")):
            command = [sys.executable, "-W", "ignore::UserWarning", __file__, path]
            ok &= subprocess.run(command, check=False).returncode == 0  # noqa: S603
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1:]) else 1)
