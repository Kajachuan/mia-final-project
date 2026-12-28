import numpy as np
import pytest
import torch
import yaml

from polytranscribe import bass_false_positives as fp, train_bass_verifier as pilot
from polytranscribe.bass_verifier import VERSION, Verifier, features, filter_notes, verify
from polytranscribe.diagnose_full import Frozen, write_json, read_json
from polytranscribe.infer import load_model, write_midi
from polytranscribe.mix_bass import save
from polytranscribe.stems import config_for_stem
from test_mix_bass import base_model


def test_audit_counts_only_rendered_sources_and_exact_crops(tmp_path):
    folder = tmp_path/"validation"/"Track00001"
    (folder/"MIDI").mkdir(parents=True)
    (folder/"stems").mkdir()
    meta = dict(stems={"s1": dict(inst_class="Piano"), "s2": dict(inst_class="Guitar")})
    (folder/"metadata.yaml").write_text(yaml.safe_dump(meta))
    for source in meta["stems"]:
        write_midi([(6., 6.5, 70)], folder/f"MIDI/{source}.mid")
    (folder/"stems/s1.flac").touch()
    row = dict(song="val_Track00001", start=500, rate=100, frames=200)
    c = pilot.Clip([(1., 1.5, 70)], [], None, None)
    result = fp.audit({"clip": c}, {"clip": row}, tmp_path)
    assert result["overlapping_tags"] == {"piano": 1}
    assert result["contexts"] == {"no_bass": 1}
    assert not fp.audit({"clip": c}, {"clip": row}, tmp_path, {"clip": [.1]}, .5)["fp"]


def test_error_tags_and_injective_assignment(monkeypatch):
    notes = [(0., .3, 70), (.1, .6, 51), (0., .3, 58)]
    other = dict(piano=[(.1, .2, 58)], guitar=[(.2, .35, 70)])
    assert fp.tags((0., .6, 70), notes, other) == {
        "offset", "octave", "harmonic", "guitar", "piano_at_minus12"}
    assert fp.tags((.12, .2, 70), notes, {}) == {"timing", "harmonic", "octave"}
    assert fp.tags((.5, .6, 82), [], other) == {"unexplained"}
    events = [notes[0], notes[0], notes[1], (1., 2., 70)]
    assert sum(fp.labels(events, notes)) == 1
    with pytest.raises(ValueError):
        fp.companions(None, "test_Track00001")
    monkeypatch.setattr(fp, "companions", lambda *a: other)
    clips = {"one": pilot.Clip(events, notes, None, None)}
    meta = {"one": dict(song="val_Track00001", start=0, rate=1, frames=5)}
    result = fp.audit(clips, meta, None)
    assert result["fp"] == 2 and result["overlapping_tags"]["duplicate"] == 1
    assert result["contexts"] == {"high": 2}


def test_song_split_and_no_validation_in_training():
    data = {f"train_Track{i}": dict(song=f"train_Track{i}", high=i%2) for i in range(20)}
    data["train_extended_1"] = dict(song="train_Track0", high=1)
    split = pilot.split_songs(data)
    assert split == pilot.split_songs(dict(reversed(list(data.items()))))
    a, b = ({data[k]["song"] for k in keys} for keys in split.values())
    assert not a & b and len(a | b) == 20
    invalid = {"val_Track0": dict(song="val_Track0", high=1)}
    for fn, args in [(pilot.split_songs, (invalid,)), (pilot.fit, (invalid,)),
                     (pilot.calibrate, (invalid, {}))]:
        with pytest.raises(ValueError):
            fn(*args)


def test_real_note_filter_preserves_low_notes_and_roundtrip():
    cfg = config_for_stem("bass")
    low = (0., .21, 67)
    high = (0., cfg.frame_seconds*16, 68)
    events = [low, high, (20*cfg.frame_seconds, 40*cfg.frame_seconds, 88)]
    rng = np.random.default_rng(11)
    p = rng.random((73, 40)).astype(np.float32)
    x = rng.normal(size=(30, 73, 40)).astype(np.float32)
    f = features(events, x, p, p, cfg)
    assert f.shape == (2, 52) and not torch.equal(f[0], f[1])
    c = pilot.Clip(events, [low, high], None, f)
    net, history = pilot.fit({"train_Track0": c})
    assert history["negatives"] == history["positives"] == 1
    assert len(history["loss"]) == pilot.EPOCHS
    scores = pilot.score(net, {"train_Track1": c})
    t, grid = pilot.calibrate({"train_Track1": c}, scores)
    assert grid[0]["fp"] == grid[0]["tp"] == 1
    assert grid[0]["control_fp"] == 0
    payload = dict(version=VERSION, state=net.state_dict(), threshold=t)
    assert verify(events, x, p, p, cfg, payload) == c.filtered(scores["train_Track1"], t)
    assert verify([low], x, p, p, cfg, payload) == [low]
    assert filter_notes(events, [0., 0.], .5) == [low]
    with pytest.raises(ValueError):
        filter_notes(events, [], .8)


@pytest.mark.parametrize("variant", pilot.VARIANTS)
def test_frozen_proposals_use_only_head(tmp_path, variant):
    base_model(tmp_path, variant)
    parent = Frozen.load(tmp_path, variant, torch.device("cpu"))
    parent.model.bass_adapter = pilot.MixBassAdapter()
    file = tmp_path/"shift_-12"/f"{variant}.pt"
    arm = dict(epoch=1, cut=.5)
    save(parent, file, 1, -12, .5)
    pilot.attach(parent, tmp_path, -12, arm)
    assert not any(p.requires_grad for p in parent.model.bass_adapter.parameters())
    with pytest.raises(ValueError, match="Unexpected"):
        pilot.attach(parent, tmp_path, -12, dict(epoch=1, cut=.8))
    saved = torch.load(file, weights_only=True)
    saved["model"]["input.weight"] += 1
    torch.save(saved, file)
    with pytest.raises(ValueError, match="Changed parent"):
        pilot.attach(parent, tmp_path, -12, arm)


@pytest.mark.parametrize("instruments", [False, True])
@pytest.mark.parametrize("ok", [False, True])
def test_end_to_end_selection_and_checkpoint(tmp_path, monkeypatch, ok, instruments):
    v = "shared_plain"
    base_model(tmp_path, v)
    parent = Frozen.load(tmp_path, v, torch.device("cpu"))
    parent.model.bass_adapter = pilot.MixBassAdapter()
    proposals = tmp_path/"prior"
    for shift in (0, -12):
        save(parent, proposals/f"shift_{shift}"/f"{v}.pt", 1, shift, .5)
    tr = {f"train_Track{i}": dict(song=f"train_Track{i}", high=i%2) for i in range(20)}
    val = {"val_Track99": dict(song="val_Track99", high=1)}
    for split, rows in [("train", tr), ("val", val)]:
        for root in [tmp_path, proposals]:
            write_json(root/f"{split}.json", dict(tracks=rows, instrument_maps=list(pilot.INSTRUMENTS)))
        if instruments:
            for key in rows:
                for name in pilot.INSTRUMENTS:
                    shape = (10, parent.cfg(name).pitches, 60)
                    np.save(tmp_path/f"{key}_{name}.npy", np.zeros(shape, np.float16))
    groups = {k:list(val) for k in ("main","stress","extended","controls","isolated")}
    monkeypatch.setattr(pilot, "check_plan", lambda *a: (tr, groups))
    monkeypatch.setattr(pilot, "audit", lambda clips,*a: dict(contexts={}, overlapping_tags={},
                         fp=pilot.panel(clips)["reviewed"]["high"]["fp"]))
    high = (0., .2, 70)
    extra = (.4, .6, 73)
    raw = pilot.Clip([], [high], [high], None)
    baseline = pilot.panel({"val_Track99": raw}, historical=True)
    arm = dict(epoch=1, cut=.5, candidate=baseline)
    write_json(proposals/"summary.json", dict(complete=True, revision=pilot.REVISION, test=None))
    write_json(proposals/f"{v}.json", dict(complete=True, test=None, variant=v, baseline=baseline,
        parent_version=pilot.SOURCE, parent_epoch=pilot.PARENTS[v], arms={"0":arm, "-12":arm}))

    def predict(parent, work, keys, *, isolated=False, shift=None, cut=None):
        if shift is None:
            return {k:raw for k in keys}
        result = {}
        for k in keys:
            ref = [high] if k in val or tr[k]["high"] else []
            events = [high, extra] if k in tr else [high if ok else extra]
            result[k] = pilot.Clip(events, ref, ref, torch.ones(len(events), 52), 60)
        return result
    monkeypatch.setattr(pilot, "predict", predict)
    monkeypatch.setattr(pilot, "calibrate", lambda *a: (0., []))
    pilot.run(tmp_path, proposals, tmp_path, tmp_path, tmp_path, v, instruments=instruments)
    report = read_json(tmp_path/f"{v}.json")
    assert report["complete"] and report["test"] is None
    assert (report["selected"] == "verified") == ok
    if instruments:
        assert set(report["without_instruments"]) == set(groups)
        assert report["control_fit"]["negatives"] == report["fit"]["negatives"]
        assert report["verifier_version"] == pilot.INSTRUMENT_VERSION
    for folder in ("candidate", "selected"):
        path = tmp_path/folder/f"{v}.pt"
        saved, model = load_model(str(path), path.stat().st_mtime_ns, "cpu")
        assert ("bass_verifier" in saved) == (folder == "candidate" or ok)
        if "bass_verifier" in saved:
            assert saved["bass_verifier"]["version"] == report["verifier_version"]
            Verifier(pilot.CONTEXT_WIDTH if instruments else 52).load_state_dict(
                saved["bass_verifier"]["state"])
