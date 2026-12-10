"""Data sonification: map data to sound so it can be heard.

>>> from sonification import sonify_dataframe
>>> waveform, sr = sonify_dataframe(
...     {"p": [0, 1], "d": [0.1, 0.2], "v": [1, 1]}, "p", "d", "v"
... )
>>> sr
44100

``import sonification`` itself is light: the pipeline (and ``numpy``) loads on
first use of one of its names. See :mod:`sonification.dataframe`.

The chord tools this package used to re-export (``chords_to_wav``,
``register_chord_render``, ``convert``) live in ``tonal``; importing them from
here still works when ``tonal`` (>=0.0.27) is installed, with a ``DeprecationWarning``.
Import them from ``tonal.chords`` and ``tonal.converters`` instead.
"""

import importlib
import warnings

_LAZY = {
    name: "sonification.dataframe"
    for name in (
        "sonify_dataframe",
        "normalize",
        "map_features_to_audio",
        "linear_frequency",
        "stretch",
        "tone",
        "to_int16",
        "write_wav",
        "play",
    )
}

_MOVED_TO_TONAL = {
    "chords_to_wav": "tonal.chords",
    "register_chord_render": "tonal.chords",
    "convert": "tonal.converters",
}

__all__ = list(_LAZY)


def _moved_to_tonal(name: str):
    """Resolve a name that moved to ``tonal``, warning the caller."""
    home = _MOVED_TO_TONAL[name]
    warnings.warn(
        f"sonification.{name} is deprecated: use `from {home} import {name}`.",
        DeprecationWarning,
        stacklevel=3,
    )
    try:
        module = importlib.import_module(home)
    except ImportError as exc:
        # AttributeError, not ImportError, so hasattr() and getattr(..., default)
        # keep working when tonal is absent.
        raise AttributeError(
            f"{name} lives in the 'tonal' package now (tonal>=0.0.27): "
            f"pip install tonal, then `from {home} import {name}`."
        ) from exc
    return getattr(module, name)


def __getattr__(name: str):
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name]), name)
    if name in _MOVED_TO_TONAL:
        return _moved_to_tonal(name)
    raise AttributeError(f"module 'sonification' has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + list(_LAZY))
