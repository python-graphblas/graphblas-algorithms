"""The examples in the documentation and in docstrings print what they say."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "check_docs.py"
if not SCRIPT.exists():
    pytest.skip("an installed package has no pages to check", allow_module_level=True)

spec = importlib.util.spec_from_file_location("check_docs", SCRIPT)
check_docs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_docs)


@pytest.mark.parametrize(
    "path",
    check_docs.with_examples(),
    ids=lambda path: path.relative_to(check_docs.ROOT).as_posix(),
)
def test_examples(path):
    assert check_docs.check_apart(path)
