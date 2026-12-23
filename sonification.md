> built 2026-12-23 20:48 UTC from 5bab2f3 (main) · sonification 0.0.13. Details: build_info.json

# index.html.md

# sonification

Map data to sound, so it can be heard.

To install: `pip install sonification` (add `[play]` to play through the speakers).

```python
from sonification import sonify_dataframe

table = {
    "temperature": [12.1, 15.3, 19.8, 17.2, 13.4],
    "rainfall": [3.0, 0.5, 0.0, 1.2, 4.1],
    "wind": [20, 35, 10, 15, 40],
}
waveform, sr = sonify_dataframe(
    table, "temperature", "rainfall", "wind", filepath="data.wav"
)
```

Each row becomes one tone: here temperature sets its pitch, rainfall its duration and wind its volume. Every column is min-max scaled to `[0, 1]` first (text columns are label-encoded), then pitch maps to 440 to 880 Hz, duration to 0.1 to 0.5 seconds and volume to 0.2 to 1.0, so any numeric data can be heard without tuning. Missing values raise an error: drop or fill them first. `table` can be a `pandas.DataFrame` or any mapping of column name to values.

## Listening

`filepath=` writes a mono 16-bit WAV with the standard library alone. To play it directly, install the `play` extra (`pip install 'sonification[play]'`, which brings `sounddevice`):

```python
from sonification import play

play(waveform, sr)
```

In a notebook, `IPython.display.Audio(waveform, rate=sr)` works too.

## Changing the mapping

The pipeline’s steps are public: `normalize`, `map_features_to_audio`, `tone`, `to_int16`, `write_wav`, `play`. `sonify_dataframe` takes two strategies as keyword arguments:

- `to_frequency`: pitch in `[0, 1]` to Hz (default `linear_frequency`, 440 to 880 Hz);
- `duration_range`, `volume_range`: what `[0, 1]` maps to, in seconds and amplitude;
- `synth`: called with keyword arguments `frequency`, `duration`, `volume`, `sample_rate`, returns a waveform (default `tone`, a sine). Accept `**kwargs` so later parameters do not break it.

```python
from functools import partial
from sonification import linear_frequency, sonify_dataframe

low_and_wide = partial(linear_frequency, base=110, span=880)
waveform, sr = sonify_dataframe(
    table,
    "temperature",
    "rainfall",
    "wind",
    to_frequency=low_and_wide,
    duration_range=(0.2, 1.0),
)
```

`import sonification` stays light: `numpy` and the pipeline load on first use.

## Chords moved to `tonal`

Versions up to 0.0.11 re-exported chord tools from [`tonal`](https://github.com/thorwhalen/tonal). They now live only there:

```python
from tonal.chords import chords_to_wav, register_chord_render
from tonal.converters import convert
```

`from sonification import chords_to_wav` (and the other two) still works when `tonal` is installed, with a `DeprecationWarning` (use `tonal>=0.0.27`: older `tonal` imported `sonification.converters`). The `sonification.chords`, `sonification.converters` and `sonification.util` modules are gone.


# api.html.md

# API reference

| [`sonification`](_autosummary/sonification.html.md#module-sonification)   | Data sonification: map data to sound so it can be heard.   |
|-------------------------------------------------------------------------------------|------------------------------------------------------------|


# _autosummary/sonification.html.md

# sonification

Data sonification: map data to sound so it can be heard.

```pycon
>>> from sonification import sonify_dataframe
>>> waveform, sr = sonify_dataframe(
...     {"p": [0, 1], "d": [0.1, 0.2], "v": [1, 1]}, "p", "d", "v"
... )
>>> sr
44100
```

`import sonification` itself is light: the pipeline (and `numpy`) loads on
first use of one of its names. See [`sonification.dataframe`](_autosummary/sonification.dataframe.html.md#module-sonification.dataframe).

The chord tools this package used to re-export (`chords_to_wav`,
`register_chord_render`, `convert`) live in `tonal`; importing them from
here still works when `tonal` (>=0.0.27) is installed, with a `DeprecationWarning`.
Import them from `tonal.chords` and `tonal.converters` instead.

### Functions

| [`sonify_dataframe`](_autosummary/sonification.html.md#sonification.sonify_dataframe)(table, pitch_col, ...[, ...])   | Sonify a table: normalise it, one tone per row, optionally write a WAV.   |
|---------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------|
| [`normalize`](_autosummary/sonification.html.md#sonification.normalize)(table)                                 | Min-max scale numeric columns; label-encode the others, then scale them.  |
| [`map_features_to_audio`](_autosummary/sonification.html.md#sonification.map_features_to_audio)(columns, pitch_col, ...)   | Concatenate one tone per row.                                             |
| [`linear_frequency`](_autosummary/sonification.html.md#sonification.linear_frequency)(pitch, \*[, base, span])        | Map a pitch in `[0, 1]` to `base` .                                       |
| [`stretch`](_autosummary/sonification.html.md#sonification.stretch)(values, value_range)                     | Map values in `[0, 1]` linearly onto `value_range`.                       |
| [`tone`](_autosummary/sonification.html.md#sonification.tone)(\*, frequency, duration[, volume, ...])     | A sine tone of `duration` seconds at `frequency` Hz.                      |
| [`to_int16`](_autosummary/sonification.html.md#sonification.to_int16)(waveform)                               | Peak-normalise a float waveform to 16-bit PCM samples.                    |
| [`write_wav`](_autosummary/sonification.html.md#sonification.write_wav)(waveform, sample_rate, filepath)       | Write a mono 16-bit WAV file (standard library only, no audio backend).   |
| [`play`](_autosummary/sonification.html.md#sonification.play)(waveform, sample_rate, \*[, wait])          | Play a waveform through the default output device (the `play` extra).     |

### sonification.linear_frequency(pitch, `*`, base=440.0, span=440.0)

Map a pitch in `[0, 1]` to `base` .. `base + span` Hz.

```pycon
>>> linear_frequency(0.0), linear_frequency(0.5), linear_frequency(1.0)
(440.0, 660.0, 880.0)
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### sonification.map_features_to_audio(columns, pitch_col, duration_col, volume_col, \*, sample_rate=44100, to_frequency=<function linear_frequency>, synth=<function tone>)

Concatenate one tone per row.

Pitch values go through `to_frequency` (pitch to Hz); durations are in
seconds and volumes are amplitudes, used as given. `to_frequency` and
`synth` (called with keyword arguments only, see [`tone()`](_autosummary/sonification.html.md#sonification.tone)) are the
seams: swap them for a musical scale or another timbre.

* **Return type:**
  `ndarray`

### sonification.normalize(table)

Min-max scale numeric columns; label-encode the others, then scale them.

Returns `(columns, encodings)`: `columns` maps each column name to its
values in `[0, 1]`; `encodings` maps each encoded column to its labels,
in code order (label `encodings[c][k]` became code `k`). A missing value
(None, nan) gets no label and stays nan.

```pycon
>>> cols, enc = normalize({"x": [10, 20, 30], "kind": ["b", "a", "b"]})
>>> cols["x"].tolist()
[0.0, 0.5, 1.0]
>>> enc["kind"].tolist(), cols["kind"].tolist()
(['a', 'b'], [1.0, 0.0, 1.0])
>>> normalize({"x": [2, None, 10]})[0]["x"].tolist()
[0.0, nan, 1.0]
```

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any), `ndarray`], [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any), `ndarray`]]

### sonification.play(waveform, sample_rate, `*`, wait=True)

Play a waveform through the default output device (the `play` extra).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### sonification.sonify_dataframe(table, pitch_col, duration_col, volume_col, \*, sample_rate=44100, filepath=None, to_frequency=<function linear_frequency>, duration_range=(0.1, 0.5), volume_range=(0.2, 1.0), normalizer=<function normalize>, synth=<function tone>)

Sonify a table: normalise it, one tone per row, optionally write a WAV.

`table` is a `pandas.DataFrame` or any mapping of column name to values.
After `normalizer` (to `[0, 1]`), durations are stretched over
`duration_range` seconds and volumes over `volume_range`.
Returns `(waveform, sample_rate)`; with `filepath`, also writes it there.

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[`ndarray`, [`int`](https://docs.python.org/3/builtins/functions.html#int)]

### sonification.stretch(values, value_range)

Map values in `[0, 1]` linearly onto `value_range`.

```pycon
>>> stretch([0, 0.5, 1], (0, 2)).tolist()
[0.0, 1.0, 2.0]
```

* **Return type:**
  `ndarray`

### sonification.to_int16(waveform)

Peak-normalise a float waveform to 16-bit PCM samples.

```pycon
>>> to_int16(np.array([0.0, 0.5, -1.0])).tolist()
[0, 16383, -32767]
```

* **Return type:**
  `ndarray`

### sonification.tone(`*`, frequency, duration, volume=1.0, sample_rate=44100, \*\*\_ignored)

A sine tone of `duration` seconds at `frequency` Hz.

A synth is called with keyword arguments only; it should accept `**kwargs`
so that parameters added later (pan, timbre…) reach it without breaking it.

```pycon
>>> w = tone(frequency=440, duration=0.5, volume=0.8, sample_rate=1000)
>>> len(w), float(abs(w).max()) <= 0.8
(500, True)
```

* **Return type:**
  `ndarray`

### sonification.write_wav(waveform, sample_rate, filepath)

Write a mono 16-bit WAV file (standard library only, no audio backend).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### Modules

| [`dataframe`](_autosummary/sonification.dataframe.html.md#module-sonification.dataframe)   | Turn the rows of a table into a sequence of tones.   |
|--------------------------------------------------------------------------------------------|------------------------------------------------------|


# _autosummary/sonification.dataframe.html.md

# sonification.dataframe

Turn the rows of a table into a sequence of tones.

Each row becomes one tone: one column sets its pitch, one its duration, one its
volume. Columns are min-max scaled to `[0, 1]` first (text columns are
label-encoded), then pitch goes through `to_frequency` and duration and
volume are stretched over `duration_range` (seconds) and `volume_range`
(amplitude), so any numeric data can be heard without hand-tuning.

```pycon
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
```

`table` is a `pandas.DataFrame` or any mapping of column name to values
(anything whose `.items()` yields `(name, values)` pairs).

The pipeline’s steps are public too, to recombine: [`normalize()`](_autosummary/sonification.dataframe.html.md#sonification.dataframe.normalize),
[`map_features_to_audio()`](_autosummary/sonification.dataframe.html.md#sonification.dataframe.map_features_to_audio), [`tone()`](_autosummary/sonification.dataframe.html.md#sonification.dataframe.tone), [`write_wav()`](_autosummary/sonification.dataframe.html.md#sonification.dataframe.write_wav), [`play()`](_autosummary/sonification.dataframe.html.md#sonification.dataframe.play).
Only `numpy` is required; playing sound needs the `play` extra
(`pip install sonification[play]`).

### Functions

| [`linear_frequency`](_autosummary/sonification.dataframe.html.md#sonification.dataframe.linear_frequency)(pitch, \*[, base, span])      | Map a pitch in `[0, 1]` to `base` .                                      |
|-------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------|
| [`map_features_to_audio`](_autosummary/sonification.dataframe.html.md#sonification.dataframe.map_features_to_audio)(columns, pitch_col, ...) | Concatenate one tone per row.                                            |
| [`normalize`](_autosummary/sonification.dataframe.html.md#sonification.dataframe.normalize)(table)                               | Min-max scale numeric columns; label-encode the others, then scale them. |
| [`play`](_autosummary/sonification.dataframe.html.md#sonification.dataframe.play)(waveform, sample_rate, \*[, wait])        | Play a waveform through the default output device (the `play` extra).    |
| [`sonify_dataframe`](_autosummary/sonification.dataframe.html.md#sonification.dataframe.sonify_dataframe)(table, pitch_col, ...[, ...]) | Sonify a table: normalise it, one tone per row, optionally write a WAV.  |
| [`stretch`](_autosummary/sonification.dataframe.html.md#sonification.dataframe.stretch)(values, value_range)                   | Map values in `[0, 1]` linearly onto `value_range`.                      |
| [`to_int16`](_autosummary/sonification.dataframe.html.md#sonification.dataframe.to_int16)(waveform)                             | Peak-normalise a float waveform to 16-bit PCM samples.                   |
| [`tone`](_autosummary/sonification.dataframe.html.md#sonification.dataframe.tone)(\*, frequency, duration[, volume, ...])   | A sine tone of `duration` seconds at `frequency` Hz.                     |
| [`write_wav`](_autosummary/sonification.dataframe.html.md#sonification.dataframe.write_wav)(waveform, sample_rate, filepath)     | Write a mono 16-bit WAV file (standard library only, no audio backend).  |

### sonification.dataframe.linear_frequency(pitch, `*`, base=440.0, span=440.0)

Map a pitch in `[0, 1]` to `base` .. `base + span` Hz.

```pycon
>>> linear_frequency(0.0), linear_frequency(0.5), linear_frequency(1.0)
(440.0, 660.0, 880.0)
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### sonification.dataframe.map_features_to_audio(columns, pitch_col, duration_col, volume_col, \*, sample_rate=44100, to_frequency=<function linear_frequency>, synth=<function tone>)

Concatenate one tone per row.

Pitch values go through `to_frequency` (pitch to Hz); durations are in
seconds and volumes are amplitudes, used as given. `to_frequency` and
`synth` (called with keyword arguments only, see [`tone()`](_autosummary/sonification.dataframe.html.md#sonification.dataframe.tone)) are the
seams: swap them for a musical scale or another timbre.

* **Return type:**
  `ndarray`

### sonification.dataframe.normalize(table)

Min-max scale numeric columns; label-encode the others, then scale them.

Returns `(columns, encodings)`: `columns` maps each column name to its
values in `[0, 1]`; `encodings` maps each encoded column to its labels,
in code order (label `encodings[c][k]` became code `k`). A missing value
(None, nan) gets no label and stays nan.

```pycon
>>> cols, enc = normalize({"x": [10, 20, 30], "kind": ["b", "a", "b"]})
>>> cols["x"].tolist()
[0.0, 0.5, 1.0]
>>> enc["kind"].tolist(), cols["kind"].tolist()
(['a', 'b'], [1.0, 0.0, 1.0])
>>> normalize({"x": [2, None, 10]})[0]["x"].tolist()
[0.0, nan, 1.0]
```

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any), `ndarray`], [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any), `ndarray`]]

### sonification.dataframe.play(waveform, sample_rate, `*`, wait=True)

Play a waveform through the default output device (the `play` extra).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### sonification.dataframe.sonify_dataframe(table, pitch_col, duration_col, volume_col, \*, sample_rate=44100, filepath=None, to_frequency=<function linear_frequency>, duration_range=(0.1, 0.5), volume_range=(0.2, 1.0), normalizer=<function normalize>, synth=<function tone>)

Sonify a table: normalise it, one tone per row, optionally write a WAV.

`table` is a `pandas.DataFrame` or any mapping of column name to values.
After `normalizer` (to `[0, 1]`), durations are stretched over
`duration_range` seconds and volumes over `volume_range`.
Returns `(waveform, sample_rate)`; with `filepath`, also writes it there.

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[`ndarray`, [`int`](https://docs.python.org/3/builtins/functions.html#int)]

### sonification.dataframe.stretch(values, value_range)

Map values in `[0, 1]` linearly onto `value_range`.

```pycon
>>> stretch([0, 0.5, 1], (0, 2)).tolist()
[0.0, 1.0, 2.0]
```

* **Return type:**
  `ndarray`

### sonification.dataframe.to_int16(waveform)

Peak-normalise a float waveform to 16-bit PCM samples.

```pycon
>>> to_int16(np.array([0.0, 0.5, -1.0])).tolist()
[0, 16383, -32767]
```

* **Return type:**
  `ndarray`

### sonification.dataframe.tone(`*`, frequency, duration, volume=1.0, sample_rate=44100, \*\*\_ignored)

A sine tone of `duration` seconds at `frequency` Hz.

A synth is called with keyword arguments only; it should accept `**kwargs`
so that parameters added later (pan, timbre…) reach it without breaking it.

```pycon
>>> w = tone(frequency=440, duration=0.5, volume=0.8, sample_rate=1000)
>>> len(w), float(abs(w).max()) <= 0.8
(500, True)
```

* **Return type:**
  `ndarray`

### sonification.dataframe.write_wav(waveform, sample_rate, filepath)

Write a mono 16-bit WAV file (standard library only, no audio backend).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)


# about-this-build.html.md

# About this build

This documentation was built on **2026-12-23 20:48 UTC** from commit 5bab2f3 on branch main, for **sonification 0.0.13** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                            |
|---------------------|--------------------------------------------|
| Commit              | 5bab2f38cdfbad51a1d0fa857621dc7b9c78d89c   |
| Branch              | main                                       |
| Tags at this commit | 0.0.13                                     |
| Working tree        | clean                                      |
| Remote              | https://github.com/thorwhalen/sonification |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/sonification                                                       |
| Run          | 51434319324                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 2735d3170458b90ff9f6b52a883759eb5794725b (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme sphinxawesome_theme) |
| accent        | #874400                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

Latest release: 0.0.13, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/thorwhalen/sonification && cd sonification
git checkout 5bab2f38cdfbad51a1d0fa857621dc7b9c78d89c
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).


