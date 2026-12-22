import pytest


@pytest.fixture(scope="session", autouse=True)
def ic():
    """Make `ic` available everywhere during testing for easier debugging"""
    try:
        import icecream
    except ImportError:
        return
    icecream.install()
    # icecream.ic.disable()  # do ic.enable() to re-enable
    return icecream.ic


@pytest.fixture(autouse=True)
def _nx_config_stays_the_same():
    """A setting left behind makes other tests fail, or pass, in some orders only."""
    import networkx as nx

    before = repr(nx.config)
    yield
    if repr(nx.config) != before:
        pytest.fail(
            f"The test left the configuration changed.\nBefore: {before}\nAfter:  {nx.config}"
        )
