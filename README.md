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

The pipeline's steps are public: `normalize`, `map_features_to_audio`, `tone`, `to_int16`, `write_wav`, `play`. `sonify_dataframe` takes two strategies as keyword arguments:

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
