import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch
import yaml

from polytranscribe import diagnose_full as diag, model, separate
from polytranscribe.features import FEATURE_VERSION
from polytranscribe.infer import write_midi
from polytranscribe.prepare_mixtures import bass_source_status, instrumental_events, make_spec
from polytranscribe.stems import config_for_stem


def test_recovery_preserves_pitch_index_and_rejects_overtones(monkeypatch):
    cfg = config_for_stem("bass")
    first = 68 - cfg.midi_min
    x = torch.zeros((1, 10, cfg.pitches, 10))
    x[:, 0, first:] = 1
    x[:, 2, first, 1] = 2
    native = torch.zeros((1, cfg.pitches, 10))
    native[:, first - 12, 2] = .9
    native[:, first - 1] = .8

    def predict(net, shifted, device, stem):
        assert stem == "bass" and torch.equal(shifted, x[:, :, 12:])
        out = torch.zeros_like(shifted[:, 0])
        out[:, first-12] = .95
        out[:, -1] = .91
        return out, out * 2

    monkeypatch.setattr(model, "predict_in_chunks", predict)
    fixed, attack = model.recover_high_bass(None, x, "cpu", cfg, native, native)
    assert torch.equal(fixed[:, :first], native[:, :first])
    assert fixed[0, first, 0] == .95 and attack[0, first, 0] == 1.9
    assert fixed[0, first, 1] == fixed[0, first, 2] == 0
    assert fixed[0, -1, 0] == .91 and not native[:, first:].any()


def test_bass_render_status_requires_two_independent_signals(tmp_path):
    (tmp_path / "MIDI").mkdir()
    (tmp_path / "stems").mkdir()
    meta = {"stems": {k: dict(inst_class="Bass", audio_rendered=False) for k in "abc"}}
    meta["stems"]["c"]["audio_rendered"] = True
    for k, pitch in zip("abc", (68, 75, 88)):
        write_midi([(0., .5, pitch)], tmp_path / "MIDI" / f"{k}.mid")
    (tmp_path / "stems/a.flac").touch()
    assert bass_source_status(tmp_path, meta) == dict(a="available", b="not_rendered", c="missing")
    assert len(instrumental_events(tmp_path, meta, "bass")) == 3
    assert [e[-1] for e in instrumental_events(tmp_path, meta, "bass",
                                                rendered_bass=True)] == [68, 88]
    specs = [make_spec(tmp_path, 0, 20, **kw)
             for kw in ({}, dict(rendered_bass=True), dict(refine_instruments=True))]
    assert len({json.dumps(s, sort_keys=True) for s in specs}) == 3


def test_ensemble_aligns_delays_and_does_not_change_other_stems(monkeypatch):
    separator = SimpleNamespace(sources=separate.STEMS, samplerate=100, audio_channels=2)
    audio = np.random.default_rng(2).normal(size=(140, 2)).astype("float32")
    monkeypatch.setattr(separate, "convert_audio", lambda x, *args: x)
    calls = []

    def apply(net, mix, **kwargs):
        calls.append((mix.shape[-1], kwargs["overlap"], kwargs["shifts"]))
        return (mix[:, None] + len(calls) - 1).expand(-1, 6, -1, -1)

    monkeypatch.setattr(separate, "apply_model", apply)
    base, refined = separate.separate_waveform(separator, audio, 100, "cpu",
                                               refine_instruments=True, return_baseline=True)
    assert calls == [(140, .25, 0), (159, .5, 0), (181, .5, 0)]
    for name in separate.STEMS:
        np.testing.assert_allclose(base[name].numpy(), audio.T, atol=1e-6)
        offset = torch.tensor(audio.mean(1)).std().item() if name in ("guitar", "piano") else 0.
        np.testing.assert_allclose(refined[name].numpy(), audio.T + offset, atol=1e-6)


def test_vocal_design_has_independent_controls_and_no_test_leakage():
    voices = [Path(f"vocadito_{i}.wav") for i in range(1, 41)]
    val = [f"Track{i:05d}" for i in range(270)]
    design = list(diag.vocal_design(voices, val))
    assert len(design) == len(set(design)) == 144
    assert {v.stem for v, *_ in design} == {f"vocadito_{i}" for i in range(33, 37)}
    for db in diag.LEVELS:
        assert [n for v, n, gain, panel in design
                if panel == "original" and gain == db] == val[2:6]
        extras = {n for v, n, gain, panel in design if panel == "expanded" and gain == db}
        assert len(extras) == 32 and extras.isdisjoint(val[:10])
    with pytest.raises(ValueError):
        list(diag.vocal_design(voices, val[:12]))


def test_validation_manifest_rejects_wrong_partition(tmp_path):
    (tmp_path / "bass").mkdir()
    mf = tmp_path / "bass/manifest.json"
    data = dict(stem="bass", feature_version=FEATURE_VERSION,
                file_splits=dict(val_Track01501="val", test_Track01876="test"))
    mf.write_text(json.dumps(data))
    assert [p.stem for p in diag.validation_files(tmp_path, "bass")] == ["val_Track01501"]
    data["file_splits"]["test_Track01876"] = "val"
    mf.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        diag.validation_files(tmp_path, "bass")


def test_bass_end_to_end_includes_false_alarms_on_negative_tracks(tmp_path):
    cfg = config_for_stem("bass")
    paths = []
    for i in range(2):
        track = tmp_path / "validation" / f"Track{i:05d}"
        (track / "MIDI").mkdir(parents=True)
        sf.write(track / "mix.wav", np.zeros(22050), 22050)
        row = {"inst_class": "Bass", "audio_rendered": False}
        (track / "metadata.yaml").write_text(yaml.safe_dump({"stems": {"S01": row}}))
        refs = [(0., .5, 70)] if not i else []
        write_midi(refs, track / "MIDI/S01.mid")
        path = tmp_path / ("val_" + track.name + ".npz")
        paths.append(path)
        np.savez(path, x=np.zeros((10, cfg.pitches, 87)), y=np.zeros((cfg.pitches, 87)),
                 onset=np.zeros((cfg.pitches, 87)), events=np.asarray(refs).reshape(-1, 3))
    fake = SimpleNamespace(cfg=lambda s: cfg, decode=lambda *a, **kw: ([], [(0., .5, 70)]))
    report = diag.bass_panel(tmp_path, paths, {"fake": fake}, "cpu")
    scores = report["results"]["fake"]
    assert scores["original_reference"]["recovered"]["high"]["tp"] == 1
    assert scores["original_reference"]["recovered"]["high"]["fp"] == 1
    assert scores["reviewed_reference"]["recovered"]["high"]["fp"] == 2
    diag.write_json(tmp_path / "scores.json", report)


def test_si_sdr_handles_silent_references_and_alignment():
    x = np.random.default_rng(15).normal(size=2600)
    estimate = torch.from_numpy(x[None] * .3)
    assert diag.separation_score(x, 100, estimate, 100) > 90
    assert diag.separation_score(0*x, 100, estimate, 100) is None
    with pytest.raises(ValueError):
        diag.separation_score(x[:-20], 100, estimate, 100)


def test_full_checkpoint_can_run_both_bass_passes(tmp_path):
    cfgs = {s: config_for_stem(s).to_dict() for s in ("bass", "guitar", "piano", "vocals")}
    m = model.build_transcriber("pitched", "shared_gated", 43)
    run = tmp_path / "runs_five"
    run.mkdir()
    common = dict(thresholds={"bass": .8}, decoders={"bass": {}})
    torch.save(dict(model=m.state_dict(), configs=cfgs, feature_version=FEATURE_VERSION,
                    stem="shared", variant="shared_gated", epoch=12, **common),
               run / "shared_gated.pt")
    (run / "shared_gated.json").write_text(json.dumps(dict(
        best_epoch=12, test=None, combined=True, **common)))
    frozen = diag.Frozen.load(tmp_path, "shared_gated", torch.device("cpu"))
    x = torch.randn(1, 10, config_for_stem("bass").pitches, 30)
    base, enhanced = frozen.decode("bass", x, recover=True)
    assert [e for e in base if e[2] < 68] == [e for e in enhanced if e[2] < 68]


def test_paired_panels_use_same_estimates_for_both_variants(tmp_path, monkeypatch):
    rng = np.random.default_rng(88)
    audio = rng.normal(0, .1, (22050, 2)).astype("float32")
    sample = tmp_path / "validation/Track01501"
    sample.mkdir(parents=True)
    sf.write(sample / "mix.wav", audio, 22050)
    (sample / "metadata.yaml").write_text("stems: {}")
    monkeypatch.setattr(diag, "isolated", lambda *a: audio.mean(1))
    calls = []

    def separate_once(*args, **kwargs):
        calls.append(kwargs)
        stems = {k: torch.from_numpy(audio.T) for k in ("guitar", "piano", "vocals")}
        return (stems, stems) if kwargs.get("return_baseline") else stems

    monkeypatch.setattr(diag, "separate_waveform", separate_once)
    fake = SimpleNamespace(cfg=config_for_stem, saved={"vocal_floor_db": -18},
                           decode=lambda *a, **kw: [(0., .5, 65)])
    models = dict.fromkeys(diag.VARIANTS, fake)
    path = tmp_path / "val_Track01501.npz"
    np.savez(path, events=np.array([(0., .5, 65)]))
    files = dict(guitar=[path], piano=[path])
    separator = SimpleNamespace(samplerate=22050)
    report = diag.instrument_panel(tmp_path, files, models, "cpu", separator)
    assert len(calls) == 1
    for row in report.values():
        assert row["paired"] == 1 and row["si_sdr_db"]["median_paired_delta"] == 0
        assert row["scores"]["refined"]["shared_plain"]["f1"] == 1
    diag.write_json(tmp_path / "instruments.json", report)
    monkeypatch.setattr(diag, "vocal_files", lambda p: [])
    monkeypatch.setattr(diag, "mix_vocal", lambda *a, **kw: audio)
    monkeypatch.setattr(diag, "vocal_design", lambda *a: [
        (Path("vocadito_33.wav"), "Track01501", 0, "original")])
    np.savez(path, events=np.empty((0, 3)), vocal_db=-32., x=np.zeros((10, 53, 86)))
    voice = tmp_path / "val_vocadito_33.npz"
    np.savez(voice, events=np.array([(0., .5, 65)]))
    report = diag.vocal_panel(tmp_path, None, [path, voice], models, "cpu", separator)
    assert len(calls) == 2
    v = report["results"]["shared_gated"]
    assert v["instrumental"]["before"] == 1 and v["instrumental"]["false_notes"] == 0
    assert v["original"]["0"]["after"]["f1"] == 1
    diag.write_json(tmp_path / "voices.json", report)
