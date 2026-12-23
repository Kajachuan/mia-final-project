"""Regression checks for the five-stem pilot."""

import json
import sys
from collections import Counter

import numpy as np
import pytest
import torch

from polytranscribe import train
from polytranscribe.config import Config
from polytranscribe.data import frame_targets
from polytranscribe.features import FEATURE_VERSION
from polytranscribe.infer import write_midi
from polytranscribe.slakh import source_dir, track_dirs
from polytranscribe.metrics import decode_notes
from polytranscribe.prepare_five import slakh_splits, vocal_split, vocal_files
from polytranscribe.prepare_mixtures import clip_events, reuse_cache, instrumental_events
from polytranscribe.stems import config_for_stem


def test_kaggle_slakh_metadata_and_track_selection(tmp_path, monkeypatch):
    tracks = [tmp_path / split / name for split, name in
              (("train", "Track00001"), ("validation", "Track01500"), ("test", "Track01876"))]
    for folder in [*tracks, tmp_path / "omitted" / "Track00002"]:
        (folder / "MIDI").mkdir(parents=True)
        (folder / "metadata.yaml").touch()
    track = tracks[-1]
    write_midi([(0.0, 0.5, 60)], track / "MIDI" / "S02.mid")
    meta = {"midi_dir": "Track01876/MIDI", "audio_dir": "Track01876/stems",
            "stems": {"S02": {"inst_class": "Guitar", "midi_saved": True}}}
    assert instrumental_events(track, meta, "guitar") == [(0.0, 0.5, 60)]
    assert source_dir(track, meta["audio_dir"]) == track / "stems"
    assert source_dir(track, "MIDI") == track / "MIDI"
    assert source_dir(track, "Track01876\\MIDI") == track / "MIDI"
    def no_recursive_scan(*args):
        pytest.fail("Official split selection should not walk MIDI and stems")
    monkeypatch.setattr(type(tmp_path), "rglob", no_recursive_scan)
    assert set(track_dirs(tmp_path)) == set(tracks)


def test_vocal_splits_and_singer_check(tmp_path):
    for i in range(1, 41):
        (tmp_path / f"vocadito_{i}.wav").touch()
    assert Counter(vocal_split(i) for i in range(1, 41)) == dict(train=32, val=4, test=4)
    assert vocal_split(12) == vocal_split(40) == "train"
    assert vocal_split(11) == "test"
    meta = tmp_path / "vocadito_metadata.csv"
    rows = ["track_id,singer_id"] + [f"{i},S{12 if i == 40 else i}" for i in range(1, 41)]
    meta.write_text("\n".join(rows))
    assert len(vocal_files(tmp_path)) == 40
    rows[11] = "11,S12"
    meta.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="crosses splits"):
        vocal_files(tmp_path)


def test_no_attacks_at_excerpt_boundary():
    original = [(0.95, 1.2, 40), (1.0, 1.2, 42), (2.0, 2.4, 44)]
    drums = clip_events(original, 1, 1, drums=True)
    assert len(drums) == 1 and drums[0][2] == 42 and drums[0][0] == 0
    y, onset = frame_targets(clip_events(original, 1, 1), 50, Config())
    assert y[0, 0] and not onset[0].any()
    assert y[2, 0] and onset[2, 0]


def test_split_limit_is_respected(tmp_path):
    tracks = [tmp_path / split / str(i) for split in ("train", "validation", "test") for i in range(10)]
    chosen = slakh_splits(tracks, 3)
    assert Counter(chosen.values()) == dict(train=1, val=1, test=1)


def test_only_split_at_onset_peak_and_preserve_duration():
    notes = np.ones((1, 40))
    onset = np.zeros_like(notes)
    onset[0, 15:26] = 0.8
    onset[0, 20] = 1
    cfg = Config()
    events = decode_notes(notes, onset, cfg)
    assert len(events) == 2
    assert events[0][1] == events[1][0] == 20 * cfg.frame_seconds
    assert events[0][0] == 0 and events[1][1] == 40 * cfg.frame_seconds
    assert len(decode_notes(notes, notes, cfg)) == 1


def test_truncated_cache_does_not_abort_preparation(tmp_path):
    file = tmp_path / "bad.npz"
    np.savez(file, x=np.zeros(12))
    file.write_bytes(file.read_bytes()[:-15])
    assert not reuse_cache(file, None)


def test_missing_annotation_for_rendered_source(tmp_path):
    meta = {"stems": {"S01": {"inst_class": "Bass", "audio_rendered": True}}}
    with pytest.raises(FileNotFoundError, match="Missing MIDI"):
        instrumental_events(tmp_path, meta, "bass")


@pytest.mark.parametrize("task", ["pitched", "drums"])
def test_padding_has_no_loss_or_gradient(task):
    p = torch.tensor([[[0.25, 0.9]]], requires_grad=True)
    z = torch.zeros_like(p)
    onset_loss = torch.nn.BCEWithLogitsLoss(reduction="none")
    loss = train.training_loss(p, z, z, z, torch.tensor([[True, False]]), onset_loss, task)
    loss.backward()
    assert p.grad[0, 0, 0] > 0 and p.grad[0, 0, 1] == 0
    assert float(loss.detach()) == pytest.approx(-np.log(.75) + (.25 * np.log(2) if task == "pitched" else 0))


def test_drum_resume_is_exact_and_can_be_carried_forward(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cache = tmp_path / "cache"
    cache.mkdir()
    cfg = config_for_stem("drums")
    splits = {s: s for s in ("train", "val", "test")}
    for s in splits:
        x = np.random.default_rng(42).normal(size=(1, cfg.n_mels, 43)).astype(np.float16)
        y = np.zeros((9, 43), dtype=np.uint8)
        y[0, 10] = 1
        np.savez(cache / f"{s}.npz", x=x, y=y, onset=y, events=np.array([[.1, .2, 36]]))
    manifest = dict(config=cfg.to_dict(), feature_version=FEATURE_VERSION, task="drums",
                    stem="drums", counts=dict.fromkeys(splits, 1), file_splits=splits)
    (cache / "manifest.json").write_text(json.dumps(manifest))

    def run(name, *params):
        output = tmp_path / name
        monkeypatch.setattr(sys, "argv", ["train", "--cache", str(cache), "--output", str(output),
                            "--variant", "advanced", "--epochs", "1", "--batch-size", "1",
                            "--window-frames", "16", *params])
        train.main()
        return output / "advanced_last.pt"

    direct = run("full")
    partial = run("step", "--max-runtime-minutes", "1e-9")
    complete = run("resumed", "--resume", str(partial))
    forwarded = run("next", "--resume", str(complete))
    full = torch.load(direct, weights_only=False)
    restored = torch.load(forwarded, weights_only=False)
    assert full["history"] == restored["history"]
    assert all(torch.equal(full["model"][k], restored["model"][k]) for k in full["model"])
    predict = train.predictions
    def skip_test(model, files, *args, **kwargs):
        assert not any(p.stem == "test" for p in files)
        return predict(model, files, *args, **kwargs)
    monkeypatch.setattr(train, "predictions", skip_test)
    pilot = run("pilot", "--resume", str(complete), "--validation-only")
    assert json.loads((pilot.parent / "advanced.json").read_text())["test"] is None
