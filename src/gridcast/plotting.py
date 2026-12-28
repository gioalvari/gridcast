"""Lazy access to the optional Matplotlib dependency."""

from typing import Any


def load_pyplot() -> Any:
    """Return pyplot with a non-interactive backend.

    Matplotlib belongs to the ``reports`` extra, so runtime images that only
    serve forecasts do not install it.

    Returns
    -------
    Any
        The ``matplotlib.pyplot`` module.

    Raises
    ------
    ModuleNotFoundError
        If the ``reports`` extra is not installed.
    """
    try:
        import matplotlib
    except ModuleNotFoundError as error:
        msg = "charts require the reports extra: pip install 'gridcast[reports]'"
        raise ModuleNotFoundError(msg, name="matplotlib") from error
    matplotlib.use("Agg")
    from matplotlib import pyplot

    return pyplot
