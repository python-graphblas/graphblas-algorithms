__all__ = ["not_implemented_for"]


def not_implemented_for(*graph_types):
    """NetworkX's decorator, imported when it is used: the library runs without NetworkX."""
    from networkx.utils import not_implemented_for

    return not_implemented_for(*graph_types)
