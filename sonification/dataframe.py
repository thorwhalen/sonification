"""Turn the rows of a table into a sequence of tones.

Each row becomes one tone: one column sets its pitch, one its duration, one its
volume. Columns are min-max scaled to ``[0, 1]`` first (text columns are
label-encoded), then pitch goes through ``to_frequency`` and duration and
volume are stretched over ``duration_range`` (seconds) and ``volume_range``
(amplitude), so any numeric data can be heard without hand-tuning.

>>> table = {
...     "pitch": [0.2, 0.4, 0.6, 0.8],
...     "duration": [1, 2, 3, 4],
...     "volume": [0.5, 0.7, 0.9, 1.0],
... }
>>> waveform, sr = sonify_dataframe(table, "pitch", "duration", "volume")
>>> sr
44100
>>> round(len(waveform) / sr, 2)  # 0.1 + 0.233 + 0.367 + 0.5 seconds
1.2

``table`` is a ``pandas.DataFrame`` or any mapping of column name to values
(anything whose ``.items()`` yields ``(name, values)`` pairs).

The pipeline's steps are public too, to recombine: :func:`normalize`,
:func:`map_features_to_audio`, :func:`tone`, :func:`write_wav`, :func:`play`.
Only ``numpy`` is required; playing sound needs the ``play`` extra
(``pip install sonification[play]``).
"""

from __future__ import annotations

import wave
from collections.abc import Callable, Mapping
from numbers import Real
from typing import Any

import numpy as np

DFLT_SAMPLE_RATE = 44100
DFLT_BASE_FREQUENCY = 440.0
DFLT_FREQUENCY_SPAN = 440.0
DFLT_DURATION_RANGE = (0.1, 0.5)  # seconds
DFLT_VOLUME_RANGE = (0.2, 1.0)  # amplitude, so the quietest row is still heard
_INT16_MAX = 32767


def _column_items(table) -> list[tuple[Any, np.ndarray]]:
    """The (name, values) pairs of a DataFrame or a mapping of sequences."""

    def _as_array(values):
        array = np.asarray(values)
        if array.dtype.kind in "SU" and not isinstance(values, np.ndarray):
            # numpy wrote every value as text; a float nan among them must stay one
            array = np.asarray(values, dtype=object)
        return array

    return [(name, _as_array(values)) for name, values in table.items()]


def _missing(values: np.ndarray) -> np.ndarray:
    """Where ``values`` has no value: None, nan, NaT or pandas' NA.

    >>> _missing(np.array([2, None, float("nan"), "a"], dtype=object)).tolist()
    [False, True, True, False]
    """

    def _is_missing(value) -> bool:
        try:
            return value is None or bool(value != value)
        except TypeError:  # pandas.NA is neither equal to itself nor different
            return True

    if values.dtype.kind in "OmM":
        return np.array([_is_missing(x) for x in values.flat], dtype=bool).reshape(
            values.shape
        )
    return np.zeros(values.shape, dtype=bool)


def _min_max(values: np.ndarray) -> np.ndarray:
    """Scale to ``[0, 1]``; a constant column becomes all zeros. Missing values are nan."""
    missing = _missing(values)
    values = values.astype(float)
    values[missing] = np.nan
    if values.size == 0:
        return values
    lo, hi = np.nanmin(values), np.nanmax(values)
    if hi == lo:
        return np.where(np.isnan(values), np.nan, 0.0)
    return (values - lo) / (hi - lo)


def normalize(table) -> tuple[dict[Any, np.ndarray], dict[Any, np.ndarray]]:
    """Min-max scale numeric columns; label-encode the others, then scale them.

    Returns ``(columns, encodings)``: ``columns`` maps each column name to its
    values in ``[0, 1]``; ``encodings`` maps each encoded column to its labels,
    in code order (label ``encodings[c][k]`` became code ``k``). A missing value
    (None, nan) gets no label and stays nan.

    >>> cols, enc = normalize({"x": [10, 20, 30], "kind": ["b", "a", "b"]})
    >>> cols["x"].tolist()
    [0.0, 0.5, 1.0]
    >>> enc["kind"].tolist(), cols["kind"].tolist()
    (['a', 'b'], [1.0, 0.0, 1.0])
    >>> normalize({"x": [2, None, 10]})[0]["x"].tolist()
    [0.0, nan, 1.0]
    """
    columns, encodings = {}, {}
    for name, values in _column_items(table):
        if np.issubdtype(values.dtype, np.number) or values.dtype == bool:
            columns[name] = _min_max(values)
            continue
        present = ~_missing(values)
        numbers = values[present]
        if values.dtype != object or not all(isinstance(x, Real) for x in numbers):
            labels, numbers = np.unique(numbers.astype(str), return_inverse=True)
            encodings[name] = labels
        filled = np.full(values.shape, np.nan)
        filled[present] = numbers
        columns[name] = _min_max(filled)
    return columns, encodings


def stretch(values, value_range: tuple[float, float]) -> np.ndarray:
    """Map values in ``[0, 1]`` linearly onto ``value_range``.

    >>> stretch([0, 0.5, 1], (0, 2)).tolist()
    [0.0, 1.0, 2.0]
    """
    lo, hi = value_range
    return lo + np.asarray(values, dtype=float) * (hi - lo)


def linear_frequency(
    pitch: float,
    *,
    base: float = DFLT_BASE_FREQUENCY,
    span: float = DFLT_FREQUENCY_SPAN,
) -> float:
    """Map a pitch in ``[0, 1]`` to ``base`` .. ``base + span`` Hz.

    >>> linear_frequency(0.0), linear_frequency(0.5), linear_frequency(1.0)
    (440.0, 660.0, 880.0)
    """
    return base + pitch * span


def tone(
    *,
    frequency: float,
    duration: float,
    volume: float = 1.0,
    sample_rate: int = DFLT_SAMPLE_RATE,
    **_ignored,
) -> np.ndarray:
    """A sine tone of ``duration`` seconds at ``frequency`` Hz.

    A synth is called with keyword arguments only; it should accept ``**kwargs``
    so that parameters added later (pan, timbre...) reach it without breaking it.

    >>> w = tone(frequency=440, duration=0.5, volume=0.8, sample_rate=1000)
    >>> len(w), float(abs(w).max()) <= 0.8
    (500, True)
    """
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    return volume * np.sin(2 * np.pi * frequency * t)


def _checked_column(columns: Mapping, name, *, length: int | None) -> np.ndarray:
    """The column ``name`` as floats, with a clear error if it is unusable."""
    if name not in columns:
        raise KeyError(f"no column {name!r}; columns are {list(columns)}")
    values = np.asarray(columns[name], dtype=float)
    if values.ndim != 1:
        raise ValueError(f"column {name!r} must be one-dimensional")
    if length is not None and len(values) != length:
        raise ValueError(f"column {name!r} has {len(values)} rows, expected {length}")
    if not np.all(np.isfinite(values)):
        raise ValueError(
            f"column {name!r} has missing or infinite values; "
            "drop or fill them first (e.g. df.dropna())"
        )
    return values


def map_features_to_audio(
    columns: Mapping[Any, Any],
    pitch_col,
    duration_col,
    volume_col,
    *,
    sample_rate: int = DFLT_SAMPLE_RATE,
    to_frequency: Callable[[float], float] = linear_frequency,
    synth: Callable[..., np.ndarray] = tone,
) -> np.ndarray:
    """Concatenate one tone per row.

    Pitch values go through ``to_frequency`` (pitch to Hz); durations are in
    seconds and volumes are amplitudes, used as given. ``to_frequency`` and
    ``synth`` (called with keyword arguments only, see :func:`tone`) are the
    seams: swap them for a musical scale or another timbre.
    """
    pitches = _checked_column(columns, pitch_col, length=None)
    durations = _checked_column(columns, duration_col, length=len(pitches))
    volumes = _checked_column(columns, volume_col, length=len(pitches))
    if np.any(durations < 0):
        raise ValueError(f"column {duration_col!r} has negative durations")
    waves = [
        synth(frequency=to_frequency(p), duration=d, volume=v, sample_rate=sample_rate)
        for p, d, v in zip(pitches, durations, volumes)
    ]
    return np.concatenate(waves) if waves else np.array([])


def to_int16(waveform: np.ndarray) -> np.ndarray:
    """Peak-normalise a float waveform to 16-bit PCM samples.

    >>> to_int16(np.array([0.0, 0.5, -1.0])).tolist()
    [0, 16383, -32767]
    """
    waveform = np.asarray(waveform, dtype=float)
    if not np.all(np.isfinite(waveform)):
        raise ValueError("waveform has missing or infinite samples")
    peak = np.max(np.abs(waveform)) if waveform.size else 0.0
    if peak == 0:
        return np.zeros(waveform.shape, dtype=np.int16)
    return (waveform / peak * _INT16_MAX).astype(np.int16)


def write_wav(waveform: np.ndarray, sample_rate: int, filepath) -> None:
    """Write a mono 16-bit WAV file (standard library only, no audio backend)."""
    with wave.open(str(filepath), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(to_int16(waveform).tobytes())


def play(waveform: np.ndarray, sample_rate: int, *, wait: bool = True) -> None:
    """Play a waveform through the default output device (the ``play`` extra)."""
    try:
        import sounddevice
    except ImportError as exc:
        raise ImportError(
            "Playing sound needs the 'sounddevice' package: "
            "pip install 'sonification[play]'. "
            "Or write a file with write_wav(...) and play it with any player."
        ) from exc
    sounddevice.play(to_int16(waveform), sample_rate)
    if wait:
        sounddevice.wait()


def sonify_dataframe(
    table,
    pitch_col,
    duration_col,
    volume_col,
    *,
    sample_rate: int = DFLT_SAMPLE_RATE,
    filepath=None,
    to_frequency: Callable[[float], float] = linear_frequency,
    duration_range: tuple[float, float] = DFLT_DURATION_RANGE,
    volume_range: tuple[float, float] = DFLT_VOLUME_RANGE,
    normalizer: Callable = normalize,
    synth: Callable[..., np.ndarray] = tone,
) -> tuple[np.ndarray, int]:
    """Sonify a table: normalise it, one tone per row, optionally write a WAV.

    ``table`` is a ``pandas.DataFrame`` or any mapping of column name to values.
    After ``normalizer`` (to ``[0, 1]``), durations are stretched over
    ``duration_range`` seconds and volumes over ``volume_range``.
    Returns ``(waveform, sample_rate)``; with ``filepath``, also writes it there.
    """
    columns, _ = normalizer(table)
    columns = dict(columns)
    columns[duration_col] = stretch(columns[duration_col], duration_range)
    columns[volume_col] = stretch(columns[volume_col], volume_range)
    waveform = map_features_to_audio(
        columns,
        pitch_col,
        duration_col,
        volume_col,
        sample_rate=sample_rate,
        to_frequency=to_frequency,
        synth=synth,
    )
    if filepath is not None:
        write_wav(waveform, sample_rate, filepath)
    return waveform, sample_rate
