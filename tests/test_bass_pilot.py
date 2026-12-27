from copy import deepcopy

import numpy as np
import pytest
import soundfile as sf
import torch
import yaml

from polytranscribe import bass_pilot as pilot
from polytranscribe import prepare_bass_pilot as prep
from polytranscribe.bass_audit import source_octaves
from polytranscribe.diagnose_full import Frozen, write_json, read_json
from polytranscribe.features import FEATURE_VERSION
from polytranscribe.infer import load_model, write_midi
from polytranscribe.model import UpperBassAdapter, build_transcriber
from polytranscribe.stems import config_for_stem


def tone(midi, sr=22050, amplitude=.2):
    t = np.arange(sr) / sr
    return (amplitude * np.sin(2*np.pi*440*2**((midi-69)/12)*t)).astype("float32")


@pytest.mark.parametrize("offset", [-24, -12, 0, 12])
def test_period_finds_lower_fundamental_with_strong_harmonic(offset):
    signal = tone(69+offset) + tone(81+offset, amplitude=.45)
    assert source_octaves(signal, 22050, [(0., .8, 69)])["high"] == {str(offset): 1}


def test_unreliable_octaves_are_reported_separately():
    events = [(0., .2, 69), (.1, .3, 73), (.4, .42, 68), (.5, 1., 54)]
    assert source_octaves(np.zeros(22050), 22050, events) == {
        "high": {"overlap": 2, "short": 1}, "regular": {"uncertain": 1}}


def test_source_specific_audit_and_rendered_labels(tmp_path):
    track = tmp_path / "Track00001"
    for directory in ("MIDI", "stems"):
        (track / directory).mkdir(parents=True)
    meta = {"stems": {k: dict(inst_class="Bass", audio_rendered=(k != "c")) for k in "abc"}}
    (track / "metadata.yaml").write_text(yaml.safe_dump(meta))
    sf.write(track / "mix.wav", tone(57) + tone(54), 22050)
    events = [(0., .5, 69), (0., .5, 54), (0., .5, 75)]
    for key, event in zip("abc", events):
        write_midi([event], track / f"MIDI/{key}.mid")
    for k, pitch in (("a", 57), ("b", 54)):
        sf.write(track / f"stems/{k}.wav", tone(pitch), 22050)
    cfg = config_for_stem("bass")
    path = tmp_path / "train_Track00001.npz"
    np.savez(path, x=np.zeros((10, cfg.pitches, 87), np.float16), events=np.array(sorted(events)))
    work = tmp_path / "pilot"
    work.mkdir()
    report = prep.prepare_crop(track, path, work, cfg, "cpu")
    assert report["sources"]["a"]["votes"]["high"] == {"-12": 1}
    assert report["sources"]["b"]["votes"]["regular"] == {"0": 1}
    assert report["sources"]["c"]["status"] == "not_rendered"
    assert report["original_high"] == 2 and report["high"] == 1
    with np.load(work / path.name) as data:
        assert data["events"][:, 2].tolist() == [54, 69]
        assert data["y"][69-cfg.midi_min].any() and not data["y"][75-cfg.midi_min].any()
        assert data["clean"].shape == data["x"].shape
    assert np.load(path)["events"].shape[0] == 3


def test_split_and_selection_guards(tmp_path):
    info = dict(file_splits={f"train_Track{i:05d}": "train" for i in range(4)},
                training_octave_audit={"train_Track00003": dict(outside_pitches=[69])})
    chosen = prep.train_keys(info, size=2)
    assert "train_Track00003" in chosen and chosen == prep.train_keys(info, size=2)
    info["training_octave_audit"]["test_Track02100"] = dict(outside_pitches=[70])
    with pytest.raises(ValueError):
        prep.train_keys(info, size=2)
    with pytest.raises(ValueError):
        pilot.load_batch(tmp_path, [("val_Track01558", 0, "x")], "cpu")
    with pytest.raises(ValueError):
        pilot.evaluate(None, tmp_path, ["test_Track00001"])
    base = dict(negatives=dict(fp=4), reviewed=dict(overall=dict(f1=.7), high=dict(f1=0, tp=0)),
                historical=dict(overall=dict(f1=.68)))
    better = deepcopy(base)
    better["reviewed"]["high"].update(f1=.09, tp=5)
    assert pilot.acceptable(better, base)
    better["negatives"]["fp"] = 5
    assert not pilot.acceptable(better, base)
    better["negatives"]["fp"] = 4
    better["historical"]["overall"]["f1"] = .67
    assert not pilot.acceptable(better, base)


def test_window_pairs_padding_and_penalty(tmp_path):
    y = np.zeros((73, 24), np.uint8)
    y[0, :10] = 1
    x = np.zeros((10, 73, 24), np.float16)
    keys = ["train_Track00001", "train_Track00002"]
    np.savez(tmp_path / (keys[0]+".npz"), x=x, y=y, onset=y)
    y[-1, 3:12] = 1
    np.savez(tmp_path / (keys[1]+".npz"), x=x, y=y, onset=y, clean=x+1)
    pools = pilot.window_pools(tmp_path, keys, 52)
    first, second = list(pilot.batches(pools, 1, 2))
    assert first[:2] == [(keys[1], 0, "x"), (keys[1], 0, "clean")]
    assert all(s=="x" for _, _, s in second)
    x, y, onset, valid = pilot.load_batch(tmp_path, first, "cpu", frames=32)
    assert x[1, :, :, :24].all() and not x[0].any()
    assert torch.equal(y[0], y[1]) and valid.sum().item() == 4*24
    probs = torch.full_like(y, .1)
    initial = pilot.upper_loss(probs, onset, y, onset, valid, 52)
    probs[:, :52] = .9
    probs[..., 24:] = .9
    assert pilot.upper_loss(probs, onset, y, onset, valid, 52) == initial
    probs[3, 52:, :24] = .95
    assert pilot.upper_loss(probs, onset, y, onset, valid, 52) > initial


def test_adapter_aligns_pitch_without_wrapping():
    adapter = UpperBassAdapter()
    hidden = torch.arange(73.).view(1, 1, 73, 1).expand(1, 64, -1, 8)
    inputs = []
    adapter.net[0].register_forward_pre_hook(lambda m, args: inputs.append(args[0]))
    adapter(hidden, torch.full((1, 73, 8), .3), torch.zeros(1, 73, 8), 16)
    assert inputs[0][0, ::64, 0, 0].tolist() == [52, 40, 28]
    assert inputs[0][0, ::64, -1, 0].tolist() == [72, 60, 48]


@pytest.mark.parametrize("variant", pilot.VARIANTS)
def test_warm_start_updates_only_upper_bass_and_reloads(variant, tmp_path):
    torch.manual_seed(42)
    model = build_transcriber("pitched", variant, 43)
    root = tmp_path / "runs_five"
    root.mkdir()
    cfgs = {k: config_for_stem(k).to_dict() for k in model.STEMS}
    shared = dict(decoders={s: {} for s in cfgs}, thresholds=dict.fromkeys(cfgs, .7))
    epoch = pilot.PARENTS[variant]
    torch.save(dict(stem="shared", variant=variant, epoch=epoch, configs=cfgs,
                    model=model.state_dict(), feature_version=FEATURE_VERSION, **shared),
               root / f"{variant}.pt")
    write_json(root / f"{variant}.json", dict(best_epoch=epoch, test=None, combined=True, **shared))
    parent = Frozen.load(tmp_path, variant, torch.device("cpu"))
    x = torch.randn(1, 10, 73, 24)
    with torch.no_grad():
        ref = {s: parent.model(x, stem=s) for s in model.STEMS}
    adapter = pilot.attach(parent)
    for pred, old in zip(parent.model(x, stem="bass"), ref["bass"]):
        torch.testing.assert_close(pred, old)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=.001)
    y = np.zeros((73, 24), np.uint8)
    y[54, 3:10] = 1
    key = "train_Track00001"
    np.savez(tmp_path / (key+".npz"), x=x[0].numpy(), clean=x[0].numpy()+.3, y=y, onset=y)
    pools = {pool: [(key, 0)] for pool in ("high", "paired_high", "ordinary", "controls")}
    assert pilot.fit_epoch(parent, tmp_path, pools, optimizer, 52, 1, steps=1) > 0
    path = tmp_path / "candidate" / f"{variant}.pt"
    pilot.save_model(parent, path, 1)
    saved, loaded = load_model(str(path), path.stat().st_mtime_ns, "cpu")
    assert saved["pilot_epoch"] == 1 and saved["epoch"] == epoch
    for name, param in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], param)
    with torch.no_grad():
        for stem in model.STEMS:
            n, a = loaded(x, stem=stem)
            start = 52 if stem == "bass" else 73
            assert torch.equal(n[:, :start], ref[stem][0][:, :start])
            assert torch.equal(a[:, :start], ref[stem][1][:, :start])
            if stem == "bass":
                assert not torch.equal(n[:, start:], ref[stem][0][:, start:])
    assert not (tmp_path / "test").exists()


def test_pilot_selection_and_early_stop(tmp_path, monkeypatch):
    shared = dict(source_version=388183090, test=None, feature_version=FEATURE_VERSION)
    for split, count, offset in (("train", 256, 0), ("val", 270, 1500)):
        names = {f"{split}_Track{i+offset:05d}": {} for i in range(count)}
        write_json(tmp_path / f"octaves_{split}.json",
                   dict(split=split, tracks=names, stress=list(range(10)), **shared))
    model = build_transcriber("pitched", "shared_plain", 43)
    parent = Frozen(dict(epoch=9, configs=dict(bass=config_for_stem("bass").to_dict())),
                    model.eval(), torch.device("cpu"))
    monkeypatch.setattr(Frozen, "load", lambda *a: parent)
    monkeypatch.setattr(pilot, "window_pools", lambda *a: {})
    monkeypatch.setattr(pilot, "fit_epoch", lambda *a, **kw: .2)
    epochs = iter([(0, 0), (10, 9), (5, 0), (3, 1)])
    def score(model, work, keys, stress=False, clean=False):
        if stress or clean:
            return dict(reviewed=dict(high=dict(fn=101, tp=0)))
        tp, fp = next(epochs)
        return dict(reviewed=dict(high=dict(tp=tp, fn=351-tp, f1=tp/100), overall=dict(f1=.7)),
                    historical=dict(high=dict(tp=tp, fn=403-tp), overall=dict(f1=.69)),
                    negatives=dict(clips=258, fp=fp))
    monkeypatch.setattr(pilot, "evaluate", score)
    pilot.train(tmp_path, tmp_path, tmp_path, "shared_plain")
    report = read_json(tmp_path / "shared_plain.json")
    assert report["complete"] and report["test"] is None
    assert len(report["history"]) == 3 and report["candidate_epoch"] == 1
    assert report["selected_epoch"] == 2
    assert torch.load(tmp_path / "selected/shared_plain.pt", weights_only=True)["pilot_epoch"] == 2


def test_validation_separates_controls_and_original_labels(tmp_path):
    from types import SimpleNamespace
    fake = SimpleNamespace(decode=lambda *a: [(0., .5, 71)])
    path = tmp_path / "val_Track01501.npz"
    np.savez(path, x=np.zeros((10, 73, 24)), events=np.empty((0, 3)),
             original=np.array([(0., .5, 71)]))
    result = pilot.evaluate(fake, tmp_path, [path.stem])
    assert result["negatives"] == dict(clips=1, fp=1, affected=1)
    assert result["historical"]["high"]["tp"] == 1 and result["reviewed"]["high"]["fp"] == 1
