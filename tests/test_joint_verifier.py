import csv

import numpy as np
import pytest
import torch

from polytranscribe import joint_verifier as net, verifier_pilot as job
from polytranscribe import verifier_training as fit, verifier_calibration as cal, verifier_report as report
from polytranscribe.diagnose_full import read_json, write_json
from polytranscribe.joint_detector import decode, peaks, select
from polytranscribe.offsets import OffsetHead
from polytranscribe.stems import config_for_stem


def fixture(key="train_Track00001", empty=False):
    maps, raw, settings = {}, {}, {}
    for i, s in enumerate(net.STEMS):
        cfg = config_for_stem(s)
        a, p = np.zeros((2, cfg.pitches, 100), np.float32)
        if not empty:
            for midi, start in [(60, 10+i), (60, 30), (64, 10), (67, 50), (70, 66)]:
                a[midi-cfg.midi_min, start:start+9] = .98
                p[midi-cfg.midi_min, start] = .9
        maps[s] = a, p
        settings[s] = dict(threshold=(.65, .75)[i], release=.7)
        raw[s] = (a, np.ones((10, *a.shape), np.float16), (a, p))
    refs = dict(guitar=[(.116, .21, 60), (.348, .42, 60), (.116, .21, 64)],
                piano=[(.128, .21, 60), (.58, .67, 67)])
    q = net.propose(maps, 1.15)
    x = net.evidence(np.zeros((34, 88, 100)), maps, q, np.ones((6, 100)))
    clip = cal.Clip(key, q, x, dict(seconds=1.15, refs=refs, outside=dict(guitar=0, piano=0)), raw)
    return clip, settings


def test_targets_preserve_chord_unison_repeats_and_empty_inputs():
    c, settings = fixture()
    assert c.proposal.targets(c.info["refs"]).tolist() == [3, 1, 1, 2, 0]
    assert c.proposal.frames[0].tolist() == [10, 11]
    for i, s in enumerate(net.STEMS):
        cfg = config_for_stem(s)
        cut = settings[s]["threshold"]
        old = select(peaks(*c.maps[s][2]), cut, cfg, 1.15)
        assert c.proposal.selected(i, c.proposal.scores, cut) == old
        assert len(decode(c.maps[s][0], old, cfg, 1.15, .7)) == 5
    prob = np.eye(4)[[3, 1, 1, 2, 0]]
    assert c.proposal.selected(0, net.marginal(prob), .5) == [(20,10),(20,30),(24,10)]
    assert c.proposal.selected(1, net.marginal(prob), .5) == [(39,11),(46,50)]
    empty, _ = fixture(empty=True)
    assert not len(empty.features)
    assert net.probabilities(net.Verifier(True), empty.features).shape == (0, 4)
    assert empty.proposal.targets(empty.info["refs"]).size == 0


def test_energy_ablation_and_out_of_range_controls():
    mix = np.ones((4000, 2), np.float32)
    src = dict(guitar=torch.full((2,8000), .1), piano=torch.ones(2,8000))
    e = net.relative_energy(mix, 4000, src, 8000, 80)
    assert e.shape == (6, 80) and e[1, 2] < e[3, 2]
    assert np.isfinite(net.relative_energy(0*mix, 4000, src, 8000, 80)).all()
    c, _ = fixture()
    model = net.Verifier(False).eval()
    x = torch.tensor(c.features).float()
    y = model(x)
    x[:, -net.ENERGY:] += 100
    assert torch.equal(model(x), y)
    assert cal.silent_windows([], 1, 20.) == set()
    assert cal.silent_windows([(.1, .97, 64)], 0, 3.) == {2}
    assert cal.unisons(c.info["refs"]["guitar"], c.info["refs"]["piano"]) == {0}


def test_split_excludes_both_prior_sets():
    ids = [f"train_Track{i:05}" for i in range(1100)]
    old = dict(fit=ids[:420], development=ids[420:500],
               validation=[f"val_Track{i:05}" for i in range(1501,1771)])
    manifests = {s: dict(file_splits=dict.fromkeys(ids, "train")) for s in net.STEMS}
    plan = job.new_split(manifests, old)
    assert plan == job.new_split(manifests, old)
    assert len(plan["fit"]) == 420 and len(plan["development"]) == 80
    assert len(set(plan["fit"]+plan["development"]+ids[:500])) == 1000
    assert plan["validation"] == old["validation"]
    manifests["guitar"]["file_splits"].pop(ids[600])
    with pytest.raises(ValueError):
        job.new_split(manifests, old)


def test_calibration_protects_unisons_and_rejects_validation():
    def row(dup, uni):
        return dict(metrics={s: dict(onset_f1=.5, note_f1=.25, recall=.5, unison=uni,
                                     duplicate=dup, silent_per_min=.5) for s in net.STEMS})
    raw, good, bad = row(.2, .5), row(.1, .49), row(0., .1)
    assert cal.choose([raw, good, bad], raw) is good
    assert cal.closest_recall([raw, good], raw) is good
    assert not cal.choose([bad], raw)["feasible"]
    with pytest.raises(ValueError, match="Training split"):
        cal.grid([fixture("val_Track01501")[0]], None, {}, {}, (.5,))


def test_train_calibrate_restore_and_score_both_arms(tmp_path, monkeypatch):
    monkeypatch.setattr(cal, "RAW_CUTS", (.65, .75))
    monkeypatch.setattr(cal, "POSTERIOR_CUTS", (.2, .5))
    torch.set_num_threads(1)
    c, settings = fixture()
    d, _ = fixture("train_Track00002")
    plan = dict(fit=[c.key], development=[d.key], detector_sha256=job.DETECTOR)
    for clip in [c, d]:
        job.cache(tmp_path, clip.key, clip, clip.info["refs"], clip is d)
    dev = job.development(tmp_path, d.key)
    heads = {s: OffsetHead().eval() for s in net.STEMS}
    models = {k: fit.train(tmp_path, tmp_path, plan, k, "cpu", epochs=1) for k in fit.VARIANTS}
    selected, sweeps = cal.calibrate([dev], [d.key], models, heads, settings)
    assert len(sweeps["energy"]) == 4
    assert selected["joint"]["metrics"]["guitar"]["duplicate"] == .5
    for k in fit.VARIANTS:
        write_json(tmp_path/(k+"_grid.json"), dict(selected=selected))
    cuts = job.frozen_cuts(tmp_path)
    outputs, scores = job.infer(d, models, heads, settings, cuts)
    assert set(outputs) == set(job.ARMS) and scores["joint"].shape == (5, 2)
    rows = job.validate(d, outputs, d.info["refs"], d.info["outside"], {})
    assert len(rows) == 8
    with pytest.raises(ValueError):
        fit.train(tmp_path, tmp_path, dict(plan, fit=[d.key]), "verified", "cpu")


def test_paired_report_and_drift_detection(tmp_path):
    keys = [f"val_Track{i:05}" for i in range(270)]
    write_json(tmp_path/"plan.json", dict(songs=dict(validation=keys), detector_run=job.RUN,
                                         test=None, revision="test"))
    for k in fit.VARIANTS:
        write_json(tmp_path/(k+"_grid.json"), dict(selected={n: dict(cuts={}, feasible=True) for n in job.ARMS}))
    d, _ = fixture(keys[0])
    refs = d.info["refs"]
    rows = job.validate(d, {a: refs for a in job.ARMS}, refs, d.info["outside"], {})
    old = []
    historical = tmp_path/"joint"
    historical.mkdir()
    for key in keys:
        write_json(tmp_path/(key+".json"), [dict(r, track=key) for r in rows])
        np.savez(tmp_path/(key+"_scores.npz"), target=np.array([1]))
        for s in net.STEMS:
            fields = {"false_"+m+"_"+k: 0 for k in report.FP_TYPES for m in report.TASKS}
            fields.update({m+"_"+k: (len(refs[s]) if k=="tp" else 0)
                           for k in ("fp","fn","tp") for m in report.TASKS})
            old.append(dict(track=key, stem=s, arm="joint_offset", **fields))
    old[0]["onsets_fp"] = 1
    report.write_table(historical/"tracks.csv", old)
    result = report.finish(tmp_path, tmp_path, historical)
    assert result["complete"] and not result["reproduced"] and len(result["differences"]) == 1
    assert result["instruments"]["piano"]["arms"]["verified"]["notes"]["f1"] == 1.
    with (tmp_path/"tracks.csv").open(encoding="utf-8-sig") as f:
        assert len(list(csv.DictReader(f))) == 2160
    assert read_json(tmp_path/"summary.json")["test"] is None
