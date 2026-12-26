import json

import pytest

from polytranscribe.infer import write_midi
from polytranscribe.prepare_mixtures import instrumental_events, preparation_order
from polytranscribe.slakh import source_dir


@pytest.mark.parametrize("prefix", ["Volumes/data/manilow/generated_data/dataset3_last_file/",
                                    "/Volumes/data/", "C:\\data\\", ""])
def test_stale_generator_paths_stay_in_current_track(tmp_path, prefix):
    track = tmp_path / "train/Track00616"
    (track / "MIDI").mkdir(parents=True)
    (track / "stems").mkdir()
    original = prefix + "Track00001"
    metadata = dict(midi_dir=original+"/MIDI", audio_dir=original+"\\stems",
                    stems={"S02": dict(is_drum=True, midi_saved=True)})
    assert source_dir(track, metadata["audio_dir"]) == track / "stems"
    assert source_dir(track, metadata["midi_dir"]) == track / "MIDI"
    with pytest.raises(FileNotFoundError, match="S02.mid"):
        instrumental_events(track, metadata, "drums")
    write_midi([(0., .5, 36)], track / "MIDI/S02.mid")
    assert instrumental_events(track, metadata, "drums") == [(0., .5, 36)]
    with pytest.raises(ValueError):
        source_dir(track, "../Track00001/MIDI")
    assert source_dir(track, "other/audio") == track / "other/audio"


def test_resume_checks_interrupted_track_without_skipping_the_cache(tmp_path):
    splits = {tmp_path / f"Track{i:05d}": "train" for i in (4, 1, 3, 2)}
    status = tmp_path / "mix_status.json"
    status.write_text(json.dumps(dict(status="in_progress", phase="slakh", completed=2, total=4)))
    order = preparation_order(splits, tmp_path)
    assert order[0][0].name == "Track00003"
    assert sorted(order) == sorted(splits.items())
    assert preparation_order(splits, None) == sorted(splits.items())
    status.write_text(json.dumps(dict(phase="vocadito", completed=2, total=4)))
    assert preparation_order(splits, tmp_path) == sorted(splits.items())
