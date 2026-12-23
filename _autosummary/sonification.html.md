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
first use of one of its names. See [`sonification.dataframe`](sonification.dataframe.html.md#module-sonification.dataframe).

The chord tools this package used to re-export (`chords_to_wav`,
`register_chord_render`, `convert`) live in `tonal`; importing them from
here still works when `tonal` (>=0.0.27) is installed, with a `DeprecationWarning`.
Import them from `tonal.chords` and `tonal.converters` instead.

### Functions

| [`sonify_dataframe`](#sonification.sonify_dataframe)(table, pitch_col, ...[, ...])   | Sonify a table: normalise it, one tone per row, optionally write a WAV.   |
|---------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------|
| [`normalize`](#sonification.normalize)(table)                                 | Min-max scale numeric columns; label-encode the others, then scale them.  |
| [`map_features_to_audio`](#sonification.map_features_to_audio)(columns, pitch_col, ...)   | Concatenate one tone per row.                                             |
| [`linear_frequency`](#sonification.linear_frequency)(pitch, \*[, base, span])        | Map a pitch in `[0, 1]` to `base` .                                       |
| [`stretch`](#sonification.stretch)(values, value_range)                     | Map values in `[0, 1]` linearly onto `value_range`.                       |
| [`tone`](#sonification.tone)(\*, frequency, duration[, volume, ...])     | A sine tone of `duration` seconds at `frequency` Hz.                      |
| [`to_int16`](#sonification.to_int16)(waveform)                               | Peak-normalise a float waveform to 16-bit PCM samples.                    |
| [`write_wav`](#sonification.write_wav)(waveform, sample_rate, filepath)       | Write a mono 16-bit WAV file (standard library only, no audio backend).   |
| [`play`](#sonification.play)(waveform, sample_rate, \*[, wait])          | Play a waveform through the default output device (the `play` extra).     |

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
`synth` (called with keyword arguments only, see [`tone()`](#sonification.tone)) are the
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

| [`dataframe`](sonification.dataframe.html.md#module-sonification.dataframe)   | Turn the rows of a table into a sequence of tones.   |
|--------------------------------------------------------------------------------------------|------------------------------------------------------|
