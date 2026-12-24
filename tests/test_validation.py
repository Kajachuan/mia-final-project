from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from polytranscribe import validate_five
from polytranscribe.calibration import tune
from polytranscribe.prepare_five import slakh_splits
from polytranscribe.stems import config_for_stem
from polytranscribe.train import THRESHOLDS, should_stop


def test_threshold_sweep_and_offset_direction():
    cfg = config_for_stem("guitar")
    note = np.zeros((cfg.pitches, 100))
    note[0, 10:30] = .92
    note[0, 30:50] = .73
    output = (note, note * 0, note > .8, [(10*cfg.frame_seconds, 30*cfg.frame_seconds, 40)])
    t, params, report = tune([output], [Path("val_1")], cfg, .65)
    assert t == .75 and params["fill_gap"] == .035
    assert report["endings_before"]["late"] == 1
    assert report["endings_after"]["mean_absolute_ms"] == 0
    assert report["selected"]["note_f1"] == 1
    assert set(THRESHOLDS) == {r["threshold"] for r in report["sweep"]}


def test_tuning_cannot_drop_singing_recall_to_reduce_residuals():
    cfg = config_for_stem("vocals")
    note = np.zeros((cfg.pitches, 100))
    note[0, 10:30] = .95
    note[0, 45:70] = .68
    pos = (note, note * 0, note > .5, [(a*cfg.frame_seconds, b*cfg.frame_seconds, 36)
                                       for a, b in [(10, 30), (45, 70)]])
    leak = np.minimum(note, .68)
    neg = (leak, note * 0, note > 1, [])
    files = [Path(str(i)) for i in range(5)]
    evidence = {p.stem: dict(instrumental=i>0, db=-5) for i, p in enumerate(files)}
    _, _, report = tune([pos, neg, neg, neg, neg], files, cfg, .65, evidence, -18)
    assert report["selected"]["singing_recall"] == 1
    assert any(row["note_f1"] > report["baseline"]["note_f1"] for row in report["sweep"])


def test_validation_only_selection_and_patience():
    tracks = [Path(s) / f"Track{i:05d}" for s in ["train", "validation", "test"]
              for i in range(600)]
    split = slakh_splits(tracks, 500)
    assert [list(split.values()).count(k) for k in ("train", "val", "test")] == [400, 50, 50]
    assert all(split[p] == s for p, s in slakh_splits(tracks, 100).items())
    history = [{"epoch": i + 1, "score": v} for i, v in enumerate([.1, .5, .4, .5])]
    assert should_stop(history, 2, "score")
    assert not should_stop(history, 0, "score")
    assert not should_stop(history, 3, "score")


def test_isolated_group_aligned_and_complete(tmp_path):
    track = tmp_path / "Track00001"
    sources = track / "stems"
    sources.mkdir(parents=True)
    meta = {"audio_dir": "Track00001/stems", "stems": {
        "S01": {"inst_class": "Piano"}, "S02": {"inst_class": "Piano"}}}
    sf.write(sources/"S01.wav", np.arange(20, dtype=np.float32)/30, 22050)
    assert validate_five.isolated(track, meta, "piano", 5, 4, 22050) is None
    sf.write(sources/"S02.wav", np.ones(20, np.float32)/8, 22050)
    signal = validate_five.isolated(track, meta, "piano", 5, 4, 22050)
    np.testing.assert_allclose(signal, np.arange(5, 9)/30+.125, atol=.0001)


def test_float_midi_from_cached_reference_and_missing_tails(monkeypatch):
    cfg = config_for_stem("bass")
    monkeypatch.setattr(validate_five, "pitch_features", lambda *a: np.zeros((10, cfg.pitches, 80)))
    monkeypatch.setattr(validate_five, "predict_in_chunks",
                        lambda *a, **kw: (torch.zeros((1, cfg.pitches, 80)),)*2)
    output = validate_five.from_audio(np.zeros(100, np.float32), 22050, cfg, "bass", None,
                                      torch.device("cpu"), [(0., .5, 52.)])
    assert output[2].any()
    assert validate_five.bass_tails([output], cfg, .5, {})["f1"] is None
    assert validate_five.bass_tails([(*output[:3], [(0., .5, 80)])], cfg, .5, {})["f1"] == 0
