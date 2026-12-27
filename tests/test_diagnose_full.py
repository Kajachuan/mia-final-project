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
from polytranscribe.bass_audit import activation_counts, energy_audit, energy_summary
from polytranscribe.infer import merge_upper_bass, write_midi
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


def test_bass_end_to_end_includes_false_alarms_on_negative_tracks(tmp_path, monkeypatch):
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
    monkeypatch.setattr(diag, "half_speed_bass", lambda *a: torch.ones(1, 22050))
    monkeypatch.setattr(diag, "features", lambda *a: torch.ones(1, 10, cfg.pitches, 87))
    def predict(stem, x):
        probs = np.full((cfg.pitches, 87), float(x.mean()))
        return ([(0., .5, 70)] if x.mean() else [], probs, probs)
    fake = SimpleNamespace(cfg=lambda s: cfg, predict=predict,
                           saved=dict(decoders={"bass": {}}, thresholds={"bass": .5}))
    report = diag.bass_panel(tmp_path, paths, {"fake": fake}, "cpu",
                             SimpleNamespace(samplerate=22050))
    scores = report["results"]["fake"]
    assert scores["original_reference"]["guarded"]["high"]["tp"] == 1
    assert scores["original_reference"]["guarded"]["high"]["fp"] == 1
    assert scores["reviewed_reference"]["guarded"]["high"]["fp"] == 2
    assert scores["negative_clips"] == 2
    assert scores["negative_fp"] == dict(baseline=0, half_speed=2, guarded=2)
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
    arms, _ = diag.bass_comparison(frozen, x, x * .5)
    for key in ("guarded", "half_speed"):
        assert [e for e in arms["baseline"] if e[2] < 68] == [e for e in arms[key] if e[2] < 68]


def test_half_speed_operates_before_separation_and_restores_timing(monkeypatch):
    sr = 22050
    audio = np.zeros((sr + 1, 2), dtype=np.float32)
    audio[3100] = 1.
    def identity(model, data, rate, device):
        assert rate == sr and len(data) == 2 * len(audio)
        assert np.argmax(data[:, 0]) == 6200
        return {"bass": torch.from_numpy(data.T)}
    monkeypatch.setattr(separate, "separate_waveform", identity)
    restored = separate.half_speed_bass(None, audio, sr, "cpu")
    assert restored.shape == (2, len(audio)) and restored.dtype == torch.float32
    assert restored[0].argmax().item() == 3100


def test_bass_panel_with_isolated_source_and_two_frozen_variants(tmp_path, monkeypatch):
    cfg = config_for_stem("bass")
    track = tmp_path / "validation/Track01501"
    (track / "MIDI").mkdir(parents=True)
    (track / "stems").mkdir()
    (track / "metadata.yaml").write_text("stems: {s: {inst_class: Bass}}")
    sr = cfg.sample_rate
    audio = np.sin(2*np.pi*440*np.arange(sr)/sr).astype(np.float32)
    for path in (track / "mix.wav", track / "stems/s.wav"):
        sf.write(path, audio, sr)
    refs = [(0., .5, 69)]
    write_midi(refs, track / "MIDI/s.mid")
    path = tmp_path / "val_Track01501.npz"
    np.savez(path, x=np.zeros((10, cfg.pitches, 87)), y=np.zeros((cfg.pitches, 87)),
             onset=np.zeros((cfg.pitches, 87)), events=np.array(refs, dtype=np.float32))
    def identity(model, data, rate, device):
        return {"bass": torch.from_numpy(data.T)}
    monkeypatch.setattr(separate, "separate_waveform", identity)
    monkeypatch.setattr(diag, "separate_waveform", identity)
    saved = dict(configs=dict(bass=cfg.to_dict()), thresholds=dict(bass=.7), decoders=dict(bass={}))
    models = {k: diag.Frozen(saved, model.build_transcriber("pitched", k, cfg.pitches).eval(),
                             torch.device("cpu")) for k in diag.VARIANTS}
    report = diag.bass_panel(tmp_path, [path], models, "cpu", SimpleNamespace(samplerate=sr))
    diag.write_json(tmp_path / "bass.json", report)
    assert report["levels"]["measured"] == 1
    for result in report["results"].values():
        assert result["paired_clips"] == 1 and result["negative_clips"] == 0
        assert result["activation"]["isolated"]["high"] == 1
        for key, scores in result["reviewed_reference"].items():
            assert scores["high"]["tp"] + scores["high"]["fn"] == 1


def test_bass_merge_keeps_existing_attacks_and_vetoes_octaves():
    cfg = config_for_stem("bass")
    base = [(0., .5, 48), (0., .5, 58), (.2, .45, 75)]
    extra = [(.2, .38, p) for p in (67, 68, 70, 71, 72, 75, 88)]
    attacks = np.ones((cfg.pitches, 100))
    attacks[71-cfg.midi_min, :40] = .39
    merged = merge_upper_bass(base, extra, attacks, cfg, .4)
    assert merged == sorted(base + [(.2, .38, 68), (.2, .38, 88)])
    assert len(base) == 3


def test_audit_measures_attenuation_before_peak_normalization():
    sr = 22050
    audio = np.sin(2*np.pi*220*np.arange(sr)/sr).astype(np.float32)
    ref = [(0., .4, 69), (.2, .22, 70), (0., .4, 57)]
    low = torch.from_numpy(audio[None]) * .1
    high = torch.from_numpy(audio[None])
    rows = energy_audit(ref, audio, sr, low, high, sr)
    summary = energy_summary(rows)
    assert summary["measured"] == 1 and summary["bands"] == {-12: 1}
    assert summary["baseline_db"] == pytest.approx(-20, abs=.01)
    assert summary["half_speed_db"] == pytest.approx(0, abs=.01)
    assert energy_summary(energy_audit(ref, 0*audio, sr, low, high, sr))["measured"] == 0
    cfg = config_for_stem("bass")
    probabilities = np.zeros((cfg.pitches, 100))
    probabilities[69-cfg.midi_min, 1] = .8
    assert activation_counts(ref, probabilities, cfg, .7, {}) == dict(
        high=2, active=1, short=1, simultaneous=2)


def test_stress_keeps_historical_labels_and_scores_reviewed_ones(tmp_path, monkeypatch):
    name = "Track01501"
    cfg = config_for_stem("bass")
    track = tmp_path / "validation" / name
    (track / "MIDI").mkdir(parents=True)
    sf.write(track / "mix.wav", np.zeros(22050), 22050)
    write_midi([(0., .5, 71)], track / "MIDI/s.mid")
    (track / "metadata.yaml").write_text("stems: {s: {inst_class: Bass, audio_rendered: false}}")
    reports = tmp_path / "runs_five"
    reports.mkdir()
    diag.write_json(reports / "diagnostico_fake.json",
                    dict(bass_stress=dict(crops=[dict(track=name, start=0.)]*10)))
    monkeypatch.setattr(diag, "separate_waveform", lambda *a: {"bass": None})
    monkeypatch.setattr(diag, "half_speed_bass", lambda *a: None)
    monkeypatch.setattr(diag, "features", lambda *a: None)
    monkeypatch.setattr(diag, "bass_comparison", lambda *a: (dict.fromkeys(diag.BASS_ARMS, []), {}))
    report = diag.bass_stress(tmp_path, tmp_path, [Path("val_" + name + ".npz")],
                              {"fake": SimpleNamespace(cfg=lambda s: cfg)}, "cpu",
                              SimpleNamespace(samplerate=22050))
    assert report["results"]["fake"]["guarded"]["high"]["fn"] == 10
    assert report["reviewed_results"]["fake"]["guarded"]["high"]["fn"] == 0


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
