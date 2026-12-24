from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np
import pytest
import soundfile as sf
import torch

from polytranscribe import infer, prepare_five, train_shared
from polytranscribe.features import FEATURE_VERSION
from polytranscribe.prepare_mixtures import bass_audit, reuse_cache
from polytranscribe.stems import config_for_stem
from polytranscribe.vocals import fit_vocal_floor, reject_vocals, relative_db


def test_bass_targets_and_old_cache_rejection(tmp_path, monkeypatch):
    cfg = config_for_stem("bass")
    monkeypatch.setattr(prepare_five, "pitch_features",
                        lambda *args: np.zeros((10, cfg.pitches, 25)))
    pitches = [15, 16, 23, 28, 67, 72, 84, 85, 88, 89]
    path = tmp_path / "bass.npz"
    omitted = prepare_five.cache_example(torch.zeros(32), [(0, .15, p) for p in pitches],
                                         "bass", path, torch.device("cpu"))
    assert omitted == 2
    with np.load(path) as a:
        assert a["events"][:, 2].tolist() == pitches[1:-1]
        assert (np.where(a["y"][:, 1])[0] + cfg.midi_min).tolist() == pitches[1:-1]
    assert bass_audit(Counter(pitches)) == dict(events=10, min=15, max=89,
                                               recovered=6, below=1, above=1)
    np.savez(path, x=np.zeros((10, 40, 2)), y=np.zeros((40, 2)),
             onset=np.zeros((40, 2)), events=np.empty((0, 3)))
    assert not reuse_cache(path, None, stem="bass")


def test_residual_level_before_normalization_and_training_only_calibration():
    mix = np.array([[1., 1.], [-1., -1.]])
    assert relative_db(.01 * mix + 2, mix) == pytest.approx(-40)
    evidence = {name: {"instrumental": name == "neg", "db": level}
                for name, level in zip(("pos", "neg", "held"), (-15, -50, -65))}
    floor = fit_vocal_floor(evidence, {"pos": "train", "neg": "train", "held": "val"})
    assert floor == -21
    assert reject_vocals(relative_db(.01 * mix, mix), floor)
    assert reject_vocals(relative_db(mix * 0, mix), floor)
    assert not reject_vocals(relative_db(.25 * mix, mix), floor)


def test_shuffle_covers_instruments_and_pairs_singing_with_residuals():
    class Clips:
        windows = [(Path(str(i)), 0) for i in range(8)]
        def __len__(self):
            return len(self.windows)

    evidence = {str(i): {"instrumental": i >= 2} for i in range(8)}
    data = {stem: Clips() for stem in train_shared.STEMS}
    schedule = list(train_shared.training_schedule(data, 2, 4, 42, 1, evidence))
    assert schedule == list(train_shared.training_schedule(data, 2, 4, 42, 1, evidence))
    for stem, batch in schedule:
        if stem == "vocals":
            assert sum(i >= 2 for i in batch) == 2
    assert sorted(i for stem, batch in schedule if stem == "bass" for i in batch) == list(range(8))


def test_vocal_scores_count_false_alarms_and_keep_true_singing():
    cfg = config_for_stem("vocals")
    note = np.zeros((cfg.pitches, 100))
    note[1, 10:50] = .9
    pos = (note, note * 0, note > .5, [(10*cfg.frame_seconds, 50*cfg.frame_seconds, 37)])
    neg = (note, note * 0, note > 1, [])
    files = [Path("voice"), Path("quiet"), Path("loud")]
    evidence = {p.stem: {"db": db, "instrumental": p.stem != "voice"}
                for p, db in zip(files, (-2, -40, -5))}
    _, report = train_shared.score_stem([pos, neg, neg], files, cfg, evidence, -18)
    assert report["note"]["tp"] == report["note"]["fp"] == 1
    assert report["singing_note"]["f1"] == 1
    assert report["instrumental"]["before_level_check"] == 2
    assert report["instrumental"]["false_notes_per_minute"] == pytest.approx(60/(198*cfg.frame_seconds))
    assert not report["singing_clips_blocked"]


def test_train_with_negatives_and_use_saved_floor(tmp_path, monkeypatch):
    for stem in train_shared.STEMS:
        cfg = config_for_stem(stem)
        cache = tmp_path / stem
        cache.mkdir()
        splits, evidence = {}, {}
        for split in ("train", "val", "test"):
            for negative in ([False, True] if stem == "vocals" else [False]):
                name = f"{split}_{int(negative)}"
                splits[name] = split
                evidence[name] = {"instrumental": negative, "db": -42 if negative else -7}
                events = [] if negative else [(0., .1, cfg.midi_min)]
                target = np.zeros((cfg.pitches, 16), np.uint8)
                if not negative:
                    target[0, :9] = 1
                np.savez(cache / f"{name}.npz", x=np.zeros((10, cfg.pitches, 16), np.float16),
                         y=target, onset=target, events=np.asarray(events).reshape(-1, 3))
        manifest = dict(file_splits=splits, stem=stem, feature_version=FEATURE_VERSION,
                        config=cfg.to_dict(), counts=Counter(splits.values()))
        if stem == "vocals":
            manifest["vocal_evidence"] = evidence
        (cache / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(sys, "argv", ["train_shared", "--guitar-cache", str(tmp_path / "guitar"),
        "--aux-cache", str(tmp_path), "--output", str(tmp_path), "--variant", "shared_plain",
        "--validation-only", "--calibrate", "--window-frames", "16", "--steps-per-stem", "1", "--epochs", "1"])
    train_shared.main()
    report = json.loads((tmp_path / "shared_plain.json").read_text())
    assert report["test"] is None and report["vocal_floor_db"] == -18
    assert report["validation"]["vocals"]["instrumental"]["false_notes"] == 0
    checkpoint = tmp_path / "shared_plain.pt"
    samples = np.random.default_rng(42).normal(0, .1, 12000)
    sf.write(tmp_path / "mix.wav", samples, 22050)
    sf.write(tmp_path / "residual.wav", .01 * samples, 22050)
    monkeypatch.setattr(infer, "write_midi", lambda *args, **kwargs: None)
    monkeypatch.setattr(infer, "pitch_features", lambda *args: pytest.fail("Residual reached network"))
    assert infer.transcribe_stem(tmp_path / "residual.wav", checkpoint, tmp_path / "out.mid",
                                  "vocals", mixture=tmp_path / "mix.wav") == 0
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert saved["decoders"] == report["decoders"]
    assert set(saved["decoders"]) == set(train_shared.STEMS)
    assert report["validation_macro_note_f1"] >= report["selection_macro_note_f1"]
    assert report["calibration"]["vocals"]["selected"]["false_notes"] == 0
    saved["configs"]["bass"]["midi_min"] = 28
    saved["configs"]["bass"]["midi_max"] = 67
    old = tmp_path / "old.pt"
    torch.save(saved, old)
    _, model = infer.load_model(str(old), old.stat().st_mtime_ns, "cpu")
    assert model.pitch_offsets["bass"] == 28
