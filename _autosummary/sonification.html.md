# sonification

Data sonification tools.

Map data to sound so it can be interpreted in an auditory manner.

The chord and conversion machinery this package was built around now lives in
the `tonal` package; `sonification` re-exports it so existing imports keep
working:

```pycon
>>> from sonification import chords_to_wav, convert, register_chord_render
>>> all(callable(f) for f in (chords_to_wav, convert, register_chord_render))
True
```

Every re-exported name resolves to its `tonal` home:

```pycon
>>> chords_to_wav.__module__
'tonal.chords'
>>> register_chord_render.__module__
'tonal.chords'
>>> convert.__module__
'tonal.converters'
```

### Modules

| [`chords`](sonification.chords.html.md#module-sonification.chords)         | Tools for chords and chord progressions.   |
|--------------------------------------------------------------------------------------------|--------------------------------------------|
| [`converters`](sonification.converters.html.md#module-sonification.converters) | Convert music into various formats.        |
| [`util`](sonification.util.html.md#module-sonification.util)             | Utils for sonification.                    |
