from types import SimpleNamespace

import numpy as np
import pytest
import torch

from polytranscribe import offset_pilot as job
from polytranscribe import offsets as off
from polytranscribe.stems import config_for_stem


def clip(stem="guitar", events=None, refs=None):
    cfg = config_for_stem(stem)
    if events is None:
        events = [(.1, .32, 60), (.4, .58, 60), (.44, .95, 67), (.9, 1.005, 61)]
    if refs is None:
        refs = [(.1, .19, 60), (.4, .79, 60), (.44, 1., 67), (.9, .99, 61)]
    x = torch.randn(1, 10, cfg.pitches, 87)
    probs = np.full((cfg.pitches, 87), .4, np.float32)
    parent = SimpleNamespace(cfg=lambda s: cfg, predict=lambda s, y: (events, probs, probs))
    return job.prepare_clip(parent, stem, x, 1., refs)


def test_grid_pitches_timing_and_boundaries():
    c = clip()
    g = c.grid
    assert g.maps.shape == (4, off.CHANNELS, off.STEPS)
    for i, (a, b, _) in enumerate(c.events):
        choices = g.times[i, g.valid[i]]
        assert np.min(choices) > a
        assert np.max(choices) <= (.4 if i == 0 else 1.)
        assert min(b, 1.) in choices
    assert np.any(choices < 1.)
    assert off.simple(c.events, 1., 4.)[0] == (.1, .4, 60)
    assert off.simple(c.events, 1., .01)[0][1] > .1
    assert off.simple(c.events, 1., 2.)[1][1] > .44
    assert off.simple(c.events, 1., 2.)[-1][1] == 1.
    with pytest.raises(ValueError):
        off.replace_ends(c.events, [np.nan]*4, 1.)
    with pytest.raises(ValueError):
        off.limits([(.1, .4, 60), (.1, .3, 60)], 1.)


def test_supervision_only_for_reachable_interior_onset_matches():
    c = clip()
    rows, score = off.targets(c.grid, c.events, c.refs, 1.)
    assert list(rows) == [0, 1, 3]
    valid = c.grid.valid[rows]
    ends = c.grid.times[rows, np.where(valid, score, -1).argmax(1)]
    np.testing.assert_allclose(ends, [.19, .79, .99], atol=.012)
    refs = [(0., .3, 60), (.1, .82, 60), (.4, 1., 60), (.44, .5, 64)]
    assert not len(off.targets(c.grid, c.events, refs, 1.)[0])
    edge = clip(events=[(0., .1, 40), (.999, 1.01, 82)], refs=[(0., .2, 40)])
    assert not len(off.targets(edge.grid, edge.events, edge.refs, 1.)[0])
    assert off.learned(off.OffsetHead(), edge.grid, edge.events, 1.)[-1][1] == 1.


def test_empty_predictions_and_long_duration():
    c = clip(events=[], refs=[])
    assert job.compare(c, off.OffsetHead(), {}) == {a: [] for a in job.ARMS}
    assert off.targets(c.grid, [], [], 1.)[1].shape == (0, off.STEPS)
    cfg = config_for_stem("piano")
    y = np.ones((cfg.pitches, 1200))
    events = [(.1, 7., 24)]
    g = off.candidates(events, 12., cfg, np.zeros((10, *y.shape)), y, y)
    assert 7. in g.times[g.valid] and g.times[g.valid].max() > 7.
    assert g.times[g.valid].min() < 1.


def test_split_is_paired_deterministic_and_train_only():
    keys = {f"train_Track{i:05}": "train" for i in range(600)}
    keys["test_Track99999"] = "test"
    manifests = {s: dict(file_splits=keys.copy()) for s in job.STEMS}
    val = ["val_Track01501"]
    plan = job.split_songs(manifests, val)
    assert job.split_songs(manifests, val) == plan
    assert len(plan["fit"]) == 420 and len(plan["development"]) == 80
    assert not set(plan["fit"]) & set(plan["development"])
    assert all(k.startswith("train_") for k in plan["fit"] + plan["development"])
    with pytest.raises(ValueError):
        job.split_songs(manifests, ["val_Track00011"])
    manifests["piano"]["file_splits"].pop("train_Track00012")
    with pytest.raises(ValueError):
        job.split_songs(manifests, val)


def test_fitting_checkpoint_reload_and_paired_scoring(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    dev = "train_Track00002"
    plan = dict(fit=["train_Track00001"], development=[dev])
    test_song = "val_Track01501"
    models, clips = {}, {}
    for stem in job.STEMS:
        (tmp_path / stem).mkdir()
        c = clips[stem] = clip(stem)
        for key in [*plan["fit"], dev]:
            c.save(tmp_path / stem / (key+".npz"))
        job.train(tmp_path, tmp_path, stem, plan, torch.device("cpu"), epochs=2)
        models[stem] = job.restore(tmp_path, stem, "cpu")
        head, rule = models[stem]
        assert not head.training and "bias" in rule
        info = job.read_json(tmp_path / (stem+".json"))
        assert info["simple"] >= info["baseline"]
        assert info["learned"] == job.development_score(
            [c], lambda z: off.learned(head, z.grid, z.events, z.seconds))
    rows = job.evaluate_song(test_song, clips, models, {(60, .19): {"down"}})
    assert len(rows) == 6
    for s in job.STEMS:
        report = job.summarize(rows, s, [test_song])
        assert report["recommendation"] == "review_baseline"
        assert report["arms"]["baseline"]["onsets"]["tp"] == 4
        if s == "piano":
            assert report["arms"]["learned"]["strata"]["pedal_down"]["notes"] == 1
    job.write_json(tmp_path / "output.json", rows)
    rows[-1]["onsets"]["tp"] -= 1
    with pytest.raises(ValueError, match="attacks"):
        job.summarize(rows, "piano", [test_song])
    with pytest.raises(ValueError):
        job.train(tmp_path, tmp_path, "piano", dict(fit=[dev], development=[dev]), "cpu")


def test_comparison_requires_gain_vs_both_controls():
    a = [dict(track=str(i), notes=dict(tp=2, fp=1, fn=1)) for i in range(8)]
    b = [dict(track=str(i), notes=dict(tp=1, fp=2, fn=2)) for i in range(8)]
    gain, tie = job.difference(a, b), job.difference(a, a)
    assert gain["low_pp"] == pytest.approx(100/3)
    with pytest.raises(ValueError):
        job.difference(a, b[::-1])
    gaps = dict(learned_vs_baseline=gain, simple_vs_baseline=tie, learned_vs_simple=gain)
    assert job.recommendation(True, gaps) == "learned"
    gaps.update(simple_vs_baseline=gain, learned_vs_simple=tie)
    assert job.recommendation(True, gaps) == "simple"
    gaps.update(learned_vs_baseline=tie, simple_vs_baseline=tie)
    assert job.recommendation(True, gaps) == "baseline"


def test_report_on_full_panel_with_silent_songs(tmp_path):
    keys = [f"val_Track{i:05}" for i in range(270)]
    job.write_json(tmp_path / "plan.json", dict(songs=dict(validation=keys), revision="test", test=None))
    clips = {s: clip(s) for s in job.STEMS}
    models = {s: (off.OffsetHead(), {}) for s in job.STEMS}
    one = job.evaluate_song(keys[0], clips, models, {})
    empty = job.evaluate_song(keys[1], {s: clip(s, [], []) for s in job.STEMS}, models, {})
    for i, key in enumerate(keys):
        job.write_json(tmp_path / (key+".json"), [dict(r, track=key) for r in (empty if i else one)])
    report = job.finish(tmp_path, tmp_path)
    assert report["complete"] and report["frozen_attacks"] and report["test"] is None
    assert report["instruments"]["guitar"]["arms"]["baseline"]["onsets"]["tp"] == 4
    assert len((tmp_path / "tracks.csv").read_text(encoding="utf8").splitlines()) == 1621
    assert (tmp_path / "strata.csv").is_file()
