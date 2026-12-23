"""The examples in the documentation and in docstrings print what they say."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "check_docs.py"
if not SCRIPT.exists():
    pytest.skip("an installed package has no pages to check", allow_module_level=True)

spec = importlib.util.spec_from_file_location("check_docs", SCRIPT)
check_docs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_docs)
PATHS = check_docs.with_examples()


@pytest.mark.parametrize(
    "path",
    [path for path in PATHS if path.suffix == ".py"],
    ids=lambda path: path.relative_to(check_docs.ROOT).as_posix(),
)
def test_docstrings(path):
    assert check_docs.check_docstrings(path)


def test_pages():
    """In a process of their own, since they log and set options as a user would."""
    pages = [path for path in PATHS if path.suffix == ".md"]
    command = [sys.executable, SCRIPT, *pages]
    assert subprocess.run(command, check=False).returncode == 0  # noqa: S603


@pytest.mark.parametrize("language", ["python", "pycon"])
def test_a_page_that_exits_fails(tmp_path, language):
    page = tmp_path / "page.md"
    prompt = ">>> " if language == "pycon" else ""
    page.write_text(f"```{language}\n{prompt}raise SystemExit(0)\n```\n", encoding="utf-8")
    assert not check_docs.main([page])
