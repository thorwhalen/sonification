"""Tests for the table-to-sound pipeline."""

import wave

import numpy as np
import pytest

from sonification.dataframe import (
    map_features_to_audio,
    normalize,
    sonify_dataframe,
    to_int16,
    write_wav,
)

TABLE = {
    "pitch": [0.2, 0.4, 0.6, 0.8],
    "duration": [1.0, 2.0, 3.0, 4.0],
    "volume": [0.5, 0.7, 0.9, 1.0],
    "label": ["x", "y", "x", "z"],
}


def test_normalize_scales_every_column_to_unit_range():
    columns, encodings = normalize(TABLE)
    for values in columns.values():
        assert values.min() == 0.0 and values.max() == 1.0
    assert set(encodings) == {"label"}
    assert list(encodings["label"]) == ["x", "y", "z"]


def test_constant_column_becomes_zeros_not_nan():
    columns, _ = normalize({"c": [3, 3, 3]})
    assert columns["c"].tolist() == [0.0, 0.0, 0.0]


def test_row_durations_set_the_length():
    sr = 1000
    waveform, _ = sonify_dataframe(
        TABLE, "pitch", "duration", "volume", sample_rate=sr, duration_range=(1, 2)
    )
    columns, _ = normalize(TABLE)
    expected = sum(int(sr * (1 + d)) for d in columns["duration"])
    assert len(waveform) == expected


def test_quietest_row_is_still_heard():
    waveform, _ = sonify_dataframe(
        TABLE, "pitch", "duration", "volume", volume_range=(0.2, 1.0)
    )
    first_tone = waveform[: int(44100 * 0.1)]
    assert abs(first_tone).max() > 0.1


def test_seams_are_used():
    calls = []

    def synth(*, frequency, duration, volume, sample_rate, **kwargs):
        calls.append(frequency)
        return np.zeros(1)

    sonify_dataframe(
        TABLE,
        "pitch",
        "duration",
        "volume",
        to_frequency=lambda p: 100 * p,
        synth=synth,
    )
    assert calls == pytest.approx([0.0, 100 / 3, 200 / 3, 100.0])


def test_missing_values_raise_instead_of_writing_silence():
    table = dict(TABLE, volume=[0.5, float("nan"), 0.9, 1.0])
    with pytest.raises(ValueError, match="volume"):
        sonify_dataframe(table, "pitch", "duration", "volume")


def test_columns_of_different_lengths_raise():
    columns = {"p": [0.1, 0.2], "d": [0.1], "v": [1.0, 1.0]}
    with pytest.raises(ValueError, match="'d'"):
        map_features_to_audio(columns, "p", "d", "v")


def test_unknown_column_names_the_columns():
    with pytest.raises(KeyError, match="columns are"):
        map_features_to_audio({"p": [0.1]}, "p", "nope", "p")


def test_empty_table_gives_empty_waveform():
    waveform, _ = sonify_dataframe({"p": [], "d": [], "v": []}, "p", "d", "v")
    assert len(waveform) == 0


def test_to_int16_handles_silence():
    assert to_int16(np.zeros(3)).tolist() == [0, 0, 0]


def test_write_wav_round_trip(tmp_path):
    path = tmp_path / "out.wav"
    waveform, sr = sonify_dataframe(
        TABLE, "pitch", "duration", "volume", sample_rate=8000, filepath=path
    )
    with wave.open(str(path)) as f:
        assert f.getframerate() == sr == 8000
        assert f.getnchannels() == 1
        assert f.getnframes() == len(waveform) > 0


def test_write_wav_accepts_str_path(tmp_path):
    write_wav(np.ones(10), 100, str(tmp_path / "a.wav"))
    assert (tmp_path / "a.wav").stat().st_size > 0


@pytest.mark.requires_pandas
def test_dataframe_input_matches_mapping_input():
    import pandas as pd

    from_df, _ = sonify_dataframe(pd.DataFrame(TABLE), "pitch", "duration", "volume")
    from_map, _ = sonify_dataframe(TABLE, "pitch", "duration", "volume")
    np.testing.assert_array_equal(from_df, from_map)
