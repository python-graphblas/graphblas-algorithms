import pytest

from graphblas_algorithms.algorithms import _spectral


@pytest.fixture(params=["products", "solving"])
def iterate(request, monkeypatch):
    """Find small eigenvalues in this way, and not by the shortcut for small graphs."""
    by_solving = _spectral._by_solving

    def solve(*args):
        result = by_solving(*args)
        assert result[2] is None, "else products would hide it"
        return result

    monkeypatch.setattr(_spectral, "SMALL", 0)
    monkeypatch.setattr(_spectral, "_AFFORDABLE", 0)
    monkeypatch.setattr(_spectral, "_FEW", 0)
    monkeypatch.setattr(_spectral, "_by_solving", solve)
    monkeypatch.setattr(_spectral._Laplacian, "fits", request.param == "solving")
    monkeypatch.setattr(_spectral._Laplacian, "steps", 0)
    return request.param
