from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from polytranscribe.calibration import tune
from polytranscribe.metrics import decode_notes
from polytranscribe.sources import bass_crop_audit
from polytranscribe.stems import config_for_stem
from polytranscribe.train import should_stop
from polytranscribe.train_shared import paired_schedule, training_pairs
from polytranscribe.validate_five import bass_tails


def test_replacement_preserves_offsets_and_unpaired_examples():
    paths = {s: Path(s) / "train_T.npz" for s in ("guitar", "piano", "vocals")}
    pairs = {paths[s]: Path(s)/"isolated"/paths[s].name for s in ("guitar", "piano")}
    windows = {s: SimpleNamespace(windows=[(path, i*256) for i in range(4)] +
                                  [(Path(s)/"train_missing.npz", 0)]) for s, path in paths.items()}
    schedule = [(s, list(range(5))) for s in paths]
    batches, counts = paired_schedule(schedule, windows, pairs, 42, 7)
    assert paired_schedule(schedule, windows, pairs, 42, 7) == (batches, counts)
    for stem, batch in batches:
        assert [t for _, t in batch] == [0, 256, 512, 768, 0]
        assert batch[-1] == windows[stem].windows[-1]
        if stem == "vocals":
            assert batch == windows[stem].windows
        else:
            assert sum(p == pairs[paths[stem]] for p, _ in batch) == 2
            assert counts[stem] == dict(eligible=4, demucs=3, isolated=2)


@pytest.mark.parametrize("label", ["val", "test"])
def test_pair_must_be_in_training_manifest(label):
    info = dict(isolated_train=["train_T"], file_splits={"train_T": label})
    with pytest.raises(ValueError, match="Invalid training pair"):
        training_pairs({"guitar": info}, {})


def test_release_calibration_keeps_attacks_and_respects_repeats():
    cfg = config_for_stem("piano")
    t = cfg.frame_seconds
    note = np.zeros((1, 80))
    note[0, 5:40] = .95
    note[0, 40:50] = .83
    onset = np.zeros_like(note)
    onset[0, 22] = 1
    ref = [(5*t, 22*t, 21), (22*t, 40*t, 21)]
    output = (note, onset, note > .9, ref)
    threshold, settings, report = tune([output], [Path("val_T")], cfg, .65, tune_release=True)
    assert report["before_release"]["note_f1"] < report["selected"]["note_f1"] == 1.
    assert settings["release_threshold"] == .9
    assert decode_notes(note, onset, cfg, threshold=threshold, **settings) == ref
    note[0, 40:50] = .4
    note[0, 50:65] = .95
    events = decode_notes(note, onset, cfg, threshold=.65, release_threshold=.3)
    assert events[1][1] == events[2][0] == 50*t


def test_bass_octave_diagnostic_does_not_relabel():
    cfg = config_for_stem("bass")
    t = cfg.frame_seconds
    note = np.zeros((cfg.pitches, 80))
    note[60 - cfg.midi_min, 5:40] = 1
    ref = [(5*t, 40*t, 72)]
    report = bass_tails([(note, note*0, note > .5, ref)], cfg, .5, {})
    assert report["unmatched_onsets_at_octave"] == {"-12": 1, "+12": 0}
    assert report["correct"] == report["predictions"] == 0
    assert bass_crop_audit(None, 44100, ref)["outside_pitches"] == [72]


def test_patience_five_includes_ties_and_resets_on_improvement():
    history = [{"epoch": i, "f1": v} for i, v in enumerate([.2, .1, .3, .2, .3, .2, .2, .1], 1)]
    assert not should_stop(history[:-1], 5, "f1")
    assert should_stop(history, 5, "f1")
