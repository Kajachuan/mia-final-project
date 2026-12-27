import json
from pathlib import Path

import numpy as np
import pytest
import torch

from polytranscribe import pipeline, train, validate_five
from polytranscribe.full_run import audit_cache, matched_budget, official_files, verify_result
from polytranscribe.prepare_five import vocal_split
from polytranscribe.prepare_mixtures import make_spec
from polytranscribe.stems import TARGET_STEMS, config_for_stem


def test_plain_pipeline_routes_conditioning_and_voice_filter(tmp_path, monkeypatch):
    models = tmp_path / "models"
    (models / "drums").mkdir(parents=True)
    torch.save({"stem": "drums", "task": "drums"}, models / "drums/advanced.pt")
    pitched = {s: {} for s in TARGET_STEMS if s != "drums"}
    for v in pipeline.SHARED_VARIANTS:
        torch.save(dict(stem="shared", variant=v, configs=pitched, thresholds=pitched),
                   models / f"{v}.pt")
    assert pipeline.checkpoint_paths(models)["bass"].stem == "shared_gated"
    mixture = tmp_path / "mix.wav"
    options = []
    def separate(*args, **kwargs):
        options.append(kwargs)
        names = list(TARGET_STEMS) + (["bass_rescue"] if kwargs["rescue_bass"] else [])
        return {s: Path(s) for s in names}
    monkeypatch.setattr(pipeline, "separate", separate)
    calls = []
    def transcribe(audio, checkpoint, midi, stem=None, mixture=None, rescue_audio=None):
        if options[-1]["rescue_bass"]:
            assert rescue_audio == (Path("bass_rescue") if stem == "bass" else None)
        calls.append((checkpoint.stem, stem, mixture))
        return 0
    monkeypatch.setattr(pipeline, "transcribe_stem", transcribe)
    monkeypatch.setattr(pipeline, "midi_events", lambda *_: [])
    monkeypatch.setattr(pipeline, "write_multitrack_midi", lambda *_: None)
    result = pipeline.transcribe_mix(mixture, models, tmp_path/"out", shared_variant="shared_plain")
    assert result["shared_variant"] == "shared_plain"
    assert options == [dict(refine_instruments=True, rescue_bass=False)]
    assert calls == [("advanced", None, None) if s == "drums" else
                     ("shared_plain", s, mixture if s in ("vocals", "bass") else None)
                     for s in TARGET_STEMS]
    other = pipeline.transcribe_mix(mixture, models, tmp_path/"out", refine_instruments=False,
                                    rescue_bass=True)
    assert not other["refine_instruments"] and other["rescue_audio"] == "bass_rescue"
    assert options[-1] == dict(refine_instruments=False, rescue_bass=True)
    assert "bass_rescue" not in other["stems"]
    (models / "shared_gated.pt").unlink()
    assert pipeline.checkpoint_paths(models)["bass"].stem == "shared_plain"
    with pytest.raises(FileNotFoundError):
        pipeline.checkpoint_paths(models, "shared_gated")
    torch.save(dict(stem="shared", variant="shared_gated"), models / "shared_plain.pt")
    with pytest.raises(ValueError):
        pipeline.checkpoint_paths(models, "shared_plain")


def test_full_split_and_training_steps_do_not_read_test(tmp_path):
    root, cache = tmp_path/"slakh", tmp_path/"cache"
    for i, split in enumerate(["train", "train", "validation", "test"]):
        (root / split / f"Track{i:05d}").mkdir(parents=True)
    expected = official_files(root)
    assert list(expected.values()).count("train") == 2
    spec = make_spec(root, 0, 20., combined=True)
    for stem in TARGET_STEMS:
        folder = cache / stem
        folder.mkdir(parents=True)
        cfg = config_for_stem(stem)
        ids = dict(expected)
        extra = {}
        if stem == "vocals":
            ids.update({f"{vocal_split(i)}_vocadito_{i}": vocal_split(i) for i in range(1,41)})
            extra["vocal_evidence"] = {k: dict(instrumental=k in expected, db=-10) for k in ids}
        if stem in ("piano", "guitar"):
            (folder / "isolated").mkdir()
            (folder / "isolated/train_Track00000.npz").touch()
            extra["isolated_train"] = ["train_Track00000"]
        if stem == "bass":
            extra["range_audit"] = {"train": {}, "val": {}}
        data = dict(config=cfg.to_dict(), feature_version=train.FEATURE_VERSION,
                    input_domain="demucs_estimate_from_mix", stem=stem, file_splits=ids,
                    source=json.dumps(spec), out_of_range_notes=0, **extra,
                    counts={k: list(ids.values()).count(k) for k in ("train","val","test")})
        (folder/"manifest.json").write_text(json.dumps(data))
        for name, split in ids.items():
            path = folder / (name+".npz")
            if split == "test":
                path.touch()
                continue
            n = 33 if stem == "piano" else 16
            y = np.zeros((cfg.pitches, n))
            events = np.empty((0,3))
            if stem != "vocals" or name not in expected:
                y[0, 0] = 1
                events = np.array([[0., .1, cfg.midi_min]])
            shape = (1, cfg.n_mels, n) if stem == "drums" else (10, cfg.pitches, n)
            np.savez(path, x=np.zeros(shape), y=y, onset=y, events=events)
    audit, steps = audit_cache(cache, expected, spec, batch_size=4, window_frames=16)
    assert steps == 2 and audit["piano"]["train"]["windows"] == 6
    (root/"test"/"Track00000").mkdir()
    with pytest.raises(ValueError, match="multiple splits"):
        official_files(root)


def test_stop_after_minimum_and_equal_budget():
    def report(v, n, peak):
        rows = [dict(epoch=i, loss=.1, val_macro_note_f1=.5 if i == peak else .4,
                     training_windows={"piano": 3}) for i in range(1, n+1)]
        return dict(history=rows, variant=v, test=None, combined=True, best_epoch=peak,
                    min_epochs=15, patience=5, stopped_early=n<20)
    gated, plain = report("shared_gated", 15, 7), report("shared_plain", 20, 20)
    for row in plain["history"]:
        row["val_macro_note_f1"] = row["epoch"]/40
    for x in (gated, plain):
        verify_result(x, 20, 15, 5)
    comparison = matched_budget({"shared_gated": gated, "shared_plain": plain})
    assert comparison["epochs"] == 15 and comparison["shared_plain"]["best_epoch"] == 15
    assert not train.should_stop(gated["history"][:12], 5, "val_macro_note_f1", 15)
    assert train.should_stop(gated["history"], 5, "val_macro_note_f1", 15)
    with pytest.raises(ValueError):
        verify_result(report("shared_gated", 12, 7), 20, 15, 5)


def test_historical_panels_and_extra_instrumentals(monkeypatch):
    files = [Path(f"val_Track{i:05d}.npz") for i in range(270)]
    files.extend(Path(f"val_vocadito_{i}.npz") for i in range(33,37))
    monkeypatch.setattr(validate_five, "score_stem", lambda o, p, c, **kw: (0, list(p)))
    panels = validate_five.score_panels(files, files, None)
    assert panels["original_panel"] == files[:10] + files[270:]
    assert panels["panel_500"] == files[:50] + files[270:]
    assert panels["additional_slakh"] == files[50:270]
