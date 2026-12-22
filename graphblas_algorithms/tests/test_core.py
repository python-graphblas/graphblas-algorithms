import graphblas_algorithms as ga


def test_version():
    assert ga.__version__ > "2022.11.0"
