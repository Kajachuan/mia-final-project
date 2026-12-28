from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch
import yaml

from polytranscribe import prepare_mix_bass as prep, train_multitrack_bass as pilot
from polytranscribe.diagnose_full import Frozen, write_json
from polytranscribe.features import CONTEXT_STEMS, multitrack_views
from polytranscribe.infer import decode_multitrack, load_model, transcribe_stem, write_midi
from polytranscribe.model import MultitrackBassAdapter
from polytranscribe.stems import config_for_stem
from test_mix_bass import base_model


def test_upper_attacks_need_support_and_split_repeats():
    cfg = config_for_stem("bass")
    p = np.zeros((cfg.pitches, 80))
    a = np.zeros_like(p)
    i = 68 - cfg.midi_min
    p[i-1, 4:70] = .8  # Original decoding below 68 still works without peaks.
    p[i, 8:60] = .85
    p[i+1, 1:60] = .95  # No attack
    a[i, [5, 30, 71]] = .7
    a[i, 6] = .6
    a[i+2, 8] = .8
    p[i+2, 8:10] = .95  # Too short
    events = decode_multitrack(p, a, cfg, .7, {}, .5, .65)
    assert [(round(s/cfg.frame_seconds), round(e/cfg.frame_seconds), k) for s, e, k in events] == [
        (4, 70, 67), (5, 30, 68), (30, 60, 68)]
    assert [e[2] for e in decode_multitrack(p, a, cfg, .7, {}, .5, .9)] == [67]


def test_clean_is_a_training_target_only(tmp_path, monkeypatch):
    cfg = config_for_stem("bass")
    track = tmp_path / "Track00001"
    for sub in ("stems", "MIDI"):
        (track/sub).mkdir(parents=True)
    meta = dict(stems={"s": dict(inst_class="Bass", audio_rendered=True)})
    (track/"metadata.yaml").write_text(yaml.safe_dump(meta))
    sr = cfg.sample_rate
    t = np.arange(sr)/sr
    wave = .5*np.sin(2*np.pi*220*t)
    sf.write(track/"stems/s.wav", wave, sr)
    sf.write(track/"mix.wav", wave, sr)
    write_midi([(.1, .8, 69)], track/"MIDI/s.mid")
    sources = {s: torch.Tensor(np.sin(2*np.pi*f*t))[None]
               for s, f in zip(("bass", *CONTEXT_STEMS), (110, 440, 330, 220), strict=True)}

    def separate(*args, refine_instruments):
        assert refine_instruments
        return sources

    def prepare(split):
        key = f"{split}_extended_1"
        info = prep.prepare_one(tmp_path, tmp_path, tmp_path, SimpleNamespace(samplerate=sr),
                                "cpu", (key, "extended", f"{split}_Track00001", 0), multitrack=True)
        return key, info

    monkeypatch.setattr(prep, "separate_waveform", separate)
    train, info = prepare("train")
    assert info["clean_target"]
    with np.load(tmp_path/f"{train}.npz") as data:
        assert data["clean"].shape == (5, 21, 87)
        assert data["clean"][0].mean(-1).argmax()+68 == 69
    monkeypatch.setattr(prep, "audit_sources", lambda *args: pytest.fail("Clean validation access"))
    val, info = prepare("val")
    assert not info["clean_target"]
    with np.load(tmp_path/f"{val}.npz") as data:
        assert set(data.files) == {"events"}
    x = pilot.maps(tmp_path, val, cfg)
    assert x.shape == (45, 73, 87)
    assert torch.equal(x, pilot.maps(tmp_path, train, cfg))
    assert (x[10::7].mean(-1).argmax(-1)+cfg.midi_min).tolist() == [57, 69, 81, 76, 69]
    with pytest.raises(ValueError, match="Unaligned"):
        multitrack_views(x[0, 0], x[0, 0, 2:], {s: x[0, 0] for s in CONTEXT_STEMS}, cfg, "cpu")


def test_missing_sources_and_padding_have_no_auxiliary_gradient():
    level = torch.zeros((2, 21, 4), requires_grad=True)
    attack = torch.zeros_like(level, requires_grad=True)
    spectrum = torch.ones((2, 5, 21, 4), requires_grad=True)
    valid = torch.tensor([[True, True, False, False]]*2)
    supervised = valid.clone()
    supervised[1] = False
    y = torch.zeros_like(level)
    y[:, 0, 0] = 1
    sum(pilot.losses((level, attack, spectrum), y, y, torch.zeros_like(spectrum),
                     valid, supervised)).backward()
    assert not spectrum.grad[1].any() and spectrum.grad[0, ..., 0].any()
    assert attack.grad[0, 0, 0] < 0 and attack.grad[0, 0, 1] > 0
    for t in (level, attack, spectrum):
        assert not t.grad[..., 2:].any()


def test_selection_requires_gain_without_cost_on_controls():
    def result(tp, fp=0, extra=0, total=.71):
        high = dict(tp=tp, recall=tp/351, f1=tp/300)
        main = dict(reviewed=dict(high=high, overall=dict(f1=total)),
                    historical=dict(overall=dict(f1=.71)), negatives=dict(fp=fp))
        return dict(main=main, extended=main, controls=dict(negatives=dict(fp=extra)))

    base = result(0)
    assert pilot.passes(result(36), base)
    for candidate in (result(35), result(40, fp=1), result(40, extra=1), result(40, total=.709)):
        assert not pilot.passes(candidate, base)


@pytest.mark.parametrize("variant", pilot.VARIANTS)
def test_fit_calibrate_evaluate_and_reload(tmp_path, variant, monkeypatch):
    original = base_model(tmp_path, variant)
    parent = Frozen.load(tmp_path, variant, torch.device("cpu"))
    parent.model.requires_grad_(False)
    adapter = parent.model.bass_adapter = MultitrackBassAdapter()
    cfg = parent.cfg("bass")
    rng = np.random.default_rng(12)
    x = rng.normal(size=(45, 73, 45)).astype(np.float16)
    key = "train_Track00001"
    val = "val_Track00002"
    events = np.array([[.1, .35, 72]])
    y = np.zeros((73, 45), np.uint8)
    y[56, 9:31] = 1
    np.save(tmp_path/f"{key}.npy", x)
    np.save(tmp_path/f"{val}.npy", x)
    np.savez(tmp_path/f"{key}.npz", y=y, onset=y, events=events, clean=np.ones((5, 21, 45)))
    np.savez(tmp_path/f"{val}.npz", events=events, original=events)
    monkeypatch.setattr(pilot, "STEPS", 1)
    monkeypatch.setattr(pilot, "WINDOW", 48)
    by_song = {s: [[(key, 0)]] for s in ("mono", "poly", "ordinary", "control")}
    loss = pilot.fit_epoch(parent, tmp_path, by_song, torch.optim.Adam(adapter.parameters()), 1)
    assert all(v > 0 for v in loss.values())
    assert all(p.grad is None for name, p in parent.model.named_parameters()
               if not name.startswith("bass_adapter."))
    for layer in (adapter.attack, adapter.activity, adapter.clean):
        assert any(p.grad.abs().sum() > 0 for p in layer.parameters())
    with pytest.raises(ValueError):
        pilot.calibrate(parent, tmp_path, [val])
    with pytest.raises(ValueError):
        pilot.batch(tmp_path, [(val, 0)], cfg, "cpu")
    best, sweep = pilot.calibrate(parent, tmp_path, [key])
    panel = pilot.evaluate(parent, tmp_path, [val], True, best["cuts"])
    write_json(tmp_path/"metrics.json", dict(panel=panel, sweep=sweep))
    assert "attack_05" in panel and len(sweep) == len(pilot.CUTS)
    path = tmp_path/"candidate.pt"
    pilot.save_candidate(parent, path, 1, best["cuts"])
    saved, model = load_model(str(path), path.stat().st_mtime_ns, "cpu")
    assert saved["epoch"] == pilot.PARENTS[variant] and saved["pilot_epoch"] == 1
    with torch.no_grad():
        features = torch.from_numpy(x).float()[None]
        for a, b, c in zip(original(features[:, :10], "bass"), model(features, "bass"),
                           parent.model(features, "bass"), strict=True):
            torch.testing.assert_close(a[:, :52], b[:, :52])
            torch.testing.assert_close(b, c)
        assert torch.equal(model(features[:, :10], "guitar")[0],
                           original(features[:, :10], "guitar")[0])
    audio = tmp_path/"audio.wav"
    sf.write(audio, np.zeros(cfg.sample_rate//2), cfg.sample_rate)
    with pytest.raises(ValueError, match="other"):
        transcribe_stem(audio, path, tmp_path/"bass.mid", "bass", mixture=audio)
    transcribe_stem(audio, path, tmp_path/"bass.mid", "bass", mixture=audio,
                    instrument_audio=dict.fromkeys(CONTEXT_STEMS, audio))
    assert (tmp_path/"bass.mid").is_file()
