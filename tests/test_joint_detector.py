import csv

import numpy as np
import pytest
import torch

from polytranscribe import joint_detector as net, joint_pilot as job
from polytranscribe import joint_report as report, joint_training as fit
from polytranscribe.diagnose_full import read_json, write_json
from polytranscribe.offsets import OffsetHead


def fake_maps(n=32):
    mix = np.zeros((10, 88, n), np.float32)
    raw, scores = {}, {}
    for s in net.STEMS:
        p = net.config_for_stem(s).pitches
        raw[s] = np.ones((10, p, n), np.float32)
        scores[s] = (np.full((p, n), .03, np.float32), np.full((p, n), .02, np.float32))
    return net.pack(mix, raw, scores), raw, scores


def test_pitch_alignment_and_supervision_masks():
    x, raw, priors = fake_maps()
    assert x.shape == (34, 88, 32)
    assert x[10, 19, 1] == x[10, 61, 1] == 1 and x[10, 62, 1] == 0
    assert x[20, 87, 1] == 1
    assert x[30, 19, 1] < 0 and x[30, 18, 1] == 0
    with pytest.raises(ValueError):
        net.pack(x[:9], raw, priors)
    model = net.JointDetector()
    out = model(torch.tensor(x[None]).float())
    level, attack, clean = out
    assert clean.shape == (1, 2, 5, 88, 32)
    level.retain_grad()
    clean.retain_grad()
    y = torch.zeros_like(level)
    valid = torch.arange(32)[None] < 26
    base = net.losses(out, y, y, valid)
    aux = net.losses(out, y, y, valid, torch.ones_like(clean), torch.tensor([[True, False]]))
    assert base[2].item() == 0 and aux[2].item() > 0
    assert torch.equal(base[0], aux[0]) and torch.equal(base[1], aux[1])
    sum(aux).backward()
    assert not level.grad[0, 0, :19].any() and not level.grad[..., 26:].any()
    assert level.grad[0, 1, :19, :26].any()
    assert clean.grad[0, 0].any() and not clean.grad[0, 1].any()
    assert not clean.grad[..., 26:].any()


def test_decode_preserves_chords_unisons_and_repeated_attacks():
    level = np.zeros((43, 45))
    level[[0, 4, 7], 3:38] = .9
    attack = np.zeros_like(level)
    attack[[0, 4, 7], 3:5] = .99
    attack[0, 16] = .98
    attack[2, 9] = .99  # Unsupported peak
    cfg = net.config_for_stem("guitar")
    p = net.peaks(level, attack)
    sel = net.select(p, .5, cfg, .5)
    events = net.decode(level, sel, cfg, .5, .5)
    assert [q for _, _, q in events[:3]] == [40, 44, 47]
    assert len(events) == 4 and events[0][1] == events[-1][0]
    assert all(0 <= a < b <= .5 for a, b, _ in events)
    assert net.decode(level, [], cfg, .5, .5) == []
    level[42, :10] = .85
    assert (42, 0) in net.select(net.peaks(level, attack), .5, cfg, .5)
    with pytest.raises(ValueError):
        net.peaks(level, attack[:, :-1])


def test_clean_available_only_in_fit_and_aligns_notes(tmp_path, monkeypatch):
    key = "train_Track00001"
    for s in job.STEMS:
        folder = tmp_path / "mixed_cache" / s
        folder.mkdir(parents=True)
        y = np.zeros((net.config_for_stem(s).pitches, 32), np.uint8)
        y[60-net.config_for_stem(s).midi_min, 1] = 1
        np.savez(folder/(key+".npz"), y=y, onset=0*y)
    monkeypatch.setattr(job, "isolated", lambda *args: np.ones(100) if args[2]=="guitar" else None)
    monkeypatch.setattr(job, "features", lambda signal, rate, cfg, dev: torch.ones(1,10,cfg.pitches,32))
    args = (tmp_path, {}, {s: [(.1,.2,60)] for s in job.STEMS}, 0., 100, 1000, 32, "cpu")
    y, clean, available = job.training_targets(tmp_path, key, *args)
    assert available == [True, False] and not clean[1].any()
    assert y[0, :, 39, 1].all() and not y[1].any()
    assert clean[0, :, 39].all() and not clean[0, :, 1].any()
    with pytest.raises(ValueError):
        job.training_targets(tmp_path, "val_Track01501", *args)


def test_fit_two_variants_restore_and_compare(tmp_path, monkeypatch):
    monkeypatch.setattr(fit, "WINDOW", 32)
    x, raw, scores = fake_maps()
    keys = ["train_Track00001", "train_Track00002"]
    refs = {s: [(.05,.25,60)] for s in net.STEMS}
    for key in keys:
        np.save(tmp_path / (key+".npy"), x)
        write_json(tmp_path / (key+".json"), dict(frames=32, seconds=.36, refs=refs, available=[True,True]))
    y = np.zeros((2, 2, 88, 32), np.uint8)
    y[0, :, 39, 4:20] = 1
    y[1, :, 39, 3:6] = 1
    np.save(tmp_path/(keys[0]+"_labels.npy"), y)
    np.save(tmp_path/(keys[0]+"_clean.npy"), np.ones((2, 5, 88, 32), np.float16))
    plan = dict(fit=keys[:1], development=keys[1:])
    detectors = {}
    for variant in fit.VARIANTS:
        fit.train(tmp_path, tmp_path, plan, variant, "cpu", epochs=1)
        detectors[variant] = fit.restore_detector(tmp_path, variant, "cpu")
        info = read_json(tmp_path/(variant+".json"))
        assert info["best_epoch"] == 1
        assert (info["history"][0]["losses"][2] > 0) == (variant == "joint_clean")
    heads = {s: OffsetHead().eval() for s in net.STEMS}
    outputs = job.predictions((x, refs, raw, scores), .36, detectors, heads)
    assert set(outputs) == set(report.ARMS)
    key = "val_Track01501"
    rows = job.evaluate(key, outputs, .36, refs, {})
    assert len(rows) == 12
    for s in job.STEMS:
        group = [r for r in rows if r["stem"] == s]
        old = {}
        for arm, name in [("baseline","baseline"), ("baseline_offset","learned")]:
            r = next(q for q in group if q["arm"]==arm)
            old[key,name] = {m+"_"+k:n for m in report.TASKS for k,n in r[m].items()}
        result = report.compare(group, [key], old)
        assert result["reproduced"] and len(result["comparisons"]) == 11
        write_json(tmp_path/"summary.json", result)
        old[key,"learned"]["notes_tp"] += 1
        assert not report.compare(group, [key], old)["reproduced"]
        with pytest.raises(ValueError):
            report.compare(group[:-1], [key], old)
    with pytest.raises(ValueError):
        fit.calibrate(detectors["joint"][0], tmp_path, [key])
    with pytest.raises(ValueError):
        fit.train(tmp_path, tmp_path, dict(fit=keys, development=keys[1:]), "joint", "cpu")


def test_offset_identity_and_plan_guard(tmp_path):
    meta = dict(source=job.SOURCE, parent=job.PARENT, epoch=job.EPOCH,
                revision="a1915e8a2a206e741bb9c5aad61d8658e41c77ae", test=None, songs={})
    write_json(tmp_path / "plan.json", meta)
    with pytest.raises(ValueError, match="song plan"):
        job.check_offsets(tmp_path, {"validation":[]})
    (tmp_path/"guitar.pt").write_bytes(b"wrong weights")
    with pytest.raises(ValueError, match="weights"):
        job.check_offsets(tmp_path, {})


def test_paired_report_uses_full_panel_without_touching_test(tmp_path):
    keys = [f"val_Track{i:05}" for i in range(270)]
    offsets = tmp_path / "offsets"
    offsets.mkdir()
    write_json(tmp_path / "plan.json", dict(songs=dict(validation=keys), revision="check",
               test=None, offset_run=job.OFFSET_RUN))
    truth = {"piano": [(.2, .45, 60)], "guitar": [(.2, .45, 60)]}
    outputs = {name: truth for name in report.ARMS}
    perfect = job.evaluate(keys[0], outputs, 1., truth, {})
    old = []
    for key in keys:
        write_json(tmp_path / (key+".json"), [dict(r, track=key) for r in perfect])
        for stem in net.STEMS:
            for arm in ("baseline", "learned"):
                old.append(dict(track=key, stem=stem, arm=arm, notes_tp=1, notes_fp=0,
                                notes_fn=0, onsets_tp=1, onsets_fp=0, onsets_fn=0))
    report.write_table(offsets / "tracks.csv", old)
    result = report.finish(tmp_path, tmp_path, offsets)
    assert result["reproduced"] and result["test"] is None
    assert result["instruments"]["piano"]["arms"]["joint"]["notes"]["f1"] == 1.
    with (tmp_path / "tracks.csv").open(encoding="utf-8-sig") as f:
        assert len(list(csv.DictReader(f))) == 3240
