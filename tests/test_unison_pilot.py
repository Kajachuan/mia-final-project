import csv

import numpy as np
import pytest
import torch

from polytranscribe import unison_calibration as cal, unison_pilot as job
from polytranscribe import unison_decision as decision
from polytranscribe.diagnose_full import read_json, write_json
from polytranscribe.joint_verifier import Proposals, Verifier
from polytranscribe.offsets import OffsetHead
from test_joint_verifier import fixture


def test_contested_pairs_and_one_sided_repeats():
    _, settings = fixture()
    q = Proposals(np.array([60, 60, 60, 64, 60, 60]),
                  np.array([[1, -1], [20, 20], [31, 32], [20, 20], [90, -1], [92, -1]]),
                  np.array([[.9, 0], [.8, .9], [.9, .9], [.8, .9], [.9, 0], [.9, 0]]))
    ctx = decision.anchors(q, settings)
    assert ctx[1].tolist() == [[False,False],[True,False],[True,True],
                              [False,False],[False,False],[False,False]]
    p = np.array([[.05,.42,.52,.01]]*6)
    p[2] = [.01,.05,.04,.90]
    rule = dict(source="posterior", cuts=dict(guitar=.28,piano=.28), repeat=.12, both=.1)
    gated = decision.decide(q, p, ctx, dict(rule,repeat=0.))
    assert gated[1].tolist() == [False,True]
    active = decision.decide(q, p, ctx, rule)
    assert active.tolist() == [[True,False],[True,False],[True,True],[False,True],
                               [True,False],[True,False]]
    assert not (active.all(1) & (p[:,3] < rule["both"])).any()
    assert decision.decide(q, p, ctx, dict(rule,source="detector")).tolist() == active.tolist()
    p[1] = [.77,.22,0.,.01]
    assert decision.decide(q, p, ctx, rule)[1,0]
    assert not decision.decide(q, p, ctx, dict(rule,repeat=0.))[1,0]
    c, _ = fixture(empty=True)
    assert decision.decide(c.proposal, np.zeros((0,4)), decision.anchors(c.proposal, settings),
                           rule).shape == (0,2)


def test_no_new_left_edge_and_no_unison_from_clipped_notes():
    c, settings = fixture()
    q = c.proposal
    q.frames[0] = [0,0]
    q.scores[0] = [.5,.5]
    keep = decision.decide(q, np.eye(4)[[3]*5], decision.anchors(q, settings),
                           dict(source="posterior",cuts=dict(guitar=.24,piano=.28),repeat=.04,both=.02))
    assert not keep[0].any()
    refs = dict(guitar=[(0., .1, 60),(.2,.3,60),(.23,.4,60)],piano=[(0.,.1,60),(.22,.4,60)])
    pairs = cal.pair_indices(refs)
    assert len(pairs)==1 and pairs[0][0] > 0 and pairs[0][1] == 1
    assert cal.repeats(refs["guitar"]) == {1,2}


def test_hard_constraints_and_diagnostic_fallback():
    base = {s: dict(note_f1=.25,onset_f1=.51,recall=.5,duplicate=.14,duplicates=100,
                    unison=.6,shared=.4,repeat=.45,silent_per_min=67.) for s in job.STEMS}
    for key, value in dict(duplicate=.141,duplicates=101,silent_per_min=67.01,repeat=.43,
                           shared=.37,unison=.57,recall=.48,note_f1=.24).items():
        bad = dict(metrics=dict(base, piano={**base["piano"],key:value}))
        ok = dict(metrics=base)
        report = cal.select([bad,ok],base)
        assert report["selected"] is ok and report["feasible_count"]==1
        assert "piano_"+key in bad["violations"]
        assert cal.select([bad],base)["fallback"] == "joint"
    with pytest.raises(ValueError, match="Development"):
        cal.calibrate([], ["val_Track01501"], None, {}, {}, {})
    with pytest.raises(ValueError, match="Unexpected"):
        cal.calibrate([fixture()[0]], ["train_Track00099"], None, {}, {}, dict(guitar=.24,piano=.28))


def test_calibration_and_frozen_inference(tmp_path):
    torch.set_num_threads(1)
    clip, settings = fixture()
    clip.info["seconds"] = 3.
    clip.info["refs"]["piano"].append((.7,.8,67))
    heads = {s: OffsetHead().eval() for s in job.STEMS}
    cuts = {n:dict(guitar=.24,piano=.28) for n in job.VARIANTS}
    cuts["joint"] = dict(guitar=.65,piano=.75)
    models = {n: Verifier(n=="energy").eval() for n in job.VARIANTS}
    for n, model in models.items():
        grid = cal.calibrate([clip], [clip.key], model, heads, settings, cuts[n])
        assert len(grid["sweeps"]) == 72
        assert grid["baseline"]["guitar"]["shared"] == 1.
        write_json(tmp_path/(n+"_grid.json"),grid)
    selection = job.freeze(tmp_path)
    expected, _ = job.previous_job.infer(clip,models,heads,settings,dict(cuts,recalibrated=cuts["joint"]))
    refs = clip.info.pop("refs")
    outputs, scores = job.predict(clip,settings,models,heads,cuts,selection)
    assert all(outputs[n] == expected[n] for n in job.CONTROLS)
    assert scores["verified_classes"].shape == (5,4)
    assert set(outputs)==set(job.ARMS)
    rows = job.previous_job.validate(clip,outputs,refs,clip.info["outside"],{})
    job.annotate(rows,outputs,refs)
    assert len(rows) == 14 and rows[0]["paired_hits"] == rows[0]["paired_refs"] == 1
    assert read_json(tmp_path/"decisions.json") == selection
    grid["baseline"]["piano"]["recall"] = -1.
    write_json(tmp_path/"energy_grid.json",grid)
    with pytest.raises(ValueError,match="Inconsistent"):
        job.freeze(tmp_path)


def test_report_checks_both_previous_verifiers(tmp_path):
    clip, _ = fixture()
    clip.info["seconds"] = 3.
    refs = clip.info["refs"]
    refs["piano"].append((.7,.8,67))
    events = dict.fromkeys(job.ARMS, refs)
    rows = job.previous_job.validate(clip,events,refs,clip.info["outside"],{})
    job.annotate(rows, events, refs)
    keys = [f"val_Track{i:05}" for i in range(270)]
    write_json(tmp_path/"plan.json",dict(songs=dict(validation=keys),test=None,
               detector_run=job.previous_job.RUN,revision="abc",cuts={}))
    write_json(tmp_path/"decisions.json",{n:dict(feasible=True) for n in job.VARIANTS})
    previous = tmp_path/"old"
    previous.mkdir()
    with (previous/"tracks.csv").open("w",newline="") as f:
        fields = ["track","arm","stem","notes_tp","notes_fn","onsets_fp"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for k in keys:
            for s in job.STEMS:
                for n in job.CONTROLS:
                    writer.writerow(dict(track=k,arm=n,stem=s,notes_tp=len(refs[s]),notes_fn=0,
                                         onsets_fp=int(k==keys[0] and n=="energy" and s=="guitar")))
            write_json(tmp_path/(k+".json"),[dict(row,track=k) for row in rows])
            np.savez(tmp_path/(k+"_scores.npz"), target=np.array([1]))
    result = job.finish(tmp_path,tmp_path,previous)
    assert result["complete"] and not result["reproduced"] and not any(result["eligible"].values())
    assert len(result["differences"]) == 1 and result["differences"][0]["arm"]=="energy"
    assert result["validation"]["joint"]["metrics"]["guitar"]["shared"]==1.
