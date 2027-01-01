import csv
import numpy as np
import pytest
import torch

from polytranscribe import sustain as dsp, sustain_calibration as cal, sustain_pilot as job
from polytranscribe.diagnose_full import read_json, write_json
from polytranscribe.joint_verifier import Verifier
from polytranscribe.offsets import OffsetHead
from test_joint_verifier import fixture


def test_two_votes_are_required():
    raw = np.array([[1,1],[1,1],[0,1],[1,1]],bool)
    left = np.array([[1,0],[0,1],[0,1],[1,0]],bool)
    right = np.array([[1,0],[1,0],[0,1],[1,1]],bool)
    assert dsp.consensus(raw,left,right).tolist() == [[1,0],[1,1],[0,1],[1,1]]
    with pytest.raises(ValueError):
        dsp.consensus(raw,~left,right)


def test_long_evidence_can_reach_beyond_the_old_window_but_not_next_attack():
    clip, _ = fixture()
    cfg = dsp.config_for_stem("guitar")
    level = np.ones((cfg.pitches,360), np.float32)
    raw = np.ones((10,*level.shape), np.float16)
    maps = level,raw,(level.copy(),level.copy())
    events = [(.15,.45,60),(.16,.4,64),(.17,.27,67),(2.3,2.63,60)]
    def extend():
        return dsp.sustain(events,maps,"guitar",3.6,level_cut=.48,fraction=1.)
    extended = extend()
    assert [b for _,b,_ in extended] == [2.3,3.6,.27,3.6]
    level[60-cfg.midi_min,64:66] = 0
    assert extend()[0][1] == 2.3
    level[60-cfg.midi_min,64:100] = 0
    assert .72 < extend()[0][1] < .8
    raw[:,64-cfg.midi_min,80:] = 0
    assert .87 < extend()[1][1] < .98
    assert dsp.sustain([],maps,"guitar",3.6,level_cut=.48,fraction=1.) == []
    assert dsp.sustain(events,maps,"guitar",3.6,level_cut=.48,fraction=0.) == events


def test_recover_a_weak_repeated_attack_without_overriding_another_instrument():
    clip, _ = fixture()
    q = clip.proposal
    scores = {n:np.full_like(q.scores,.7) for n in job.VARIANTS}
    mask = np.zeros_like(q.frames, dtype=bool)
    mask[0,0] = True
    q.scores[1,0] = .55
    def apply():
        return dsp.rearticulate(clip,0,mask,scores,recover=.4,suppress=.15)
    assert apply().tolist() == [True,True,False,False,False]
    assert not mask[1,0]
    mask[1,1] = True
    assert not apply()[1]
    mask[1,1] = False
    scores["verified"][1,0] = .1
    assert not apply()[1]
    mask[1,0] = True
    scores["energy"][1,0] = .1
    activity, _, (prior,attack) = clip.maps["guitar"]
    activity[20,10:40] = prior[20,10:40] = .9
    attack[20,30] = .05
    assert not apply()[1]
    mask[1,1] = True
    assert apply()[1]


def test_transfer_and_development_separation():
    ids = [f"train_Track{i:05}" for i in range(1200)]
    manifests = {s:dict(file_splits=dict.fromkeys(ids,"train")) for s in job.STEMS}
    parts = [dict(fit=ids[k:k+420],development=ids[k+420:k+500]) for k in (0,500)]
    extra = job.transfer_keys(manifests,*parts)
    assert len(set(extra)) == 80 and set(extra)<=set(ids[1000:])
    assert extra == job.transfer_keys(manifests,*parts)
    with pytest.raises(ValueError):
        job.transfer_keys(manifests,parts[0],parts[0])
    with pytest.raises(ValueError,match="development"):
        cal.calibrate([],["val_Track01501"],0,None,None,None,None)


def test_frozen_grid_reproduces_controls_and_never_reads_refs_in_predict(tmp_path):
    torch.set_num_threads(1)
    c, settings = fixture()
    c.info["seconds"] = 2.
    c.info["refs"]["guitar"].append((.8,1.51,60))
    c.info["refs"]["piano"].append((.8,1.51,67))
    heads = {s:OffsetHead().eval() for s in job.STEMS}
    models = {n:Verifier(n=="energy").eval() for n in job.VARIANTS}
    decisions = {n:dict(rule=dict(source="detector",both=.05,repeat=.09)) for n in job.VARIANTS}
    cuts = {n:dict(guitar=.24,piano=.28) for n in job.VARIANTS}
    write_json(tmp_path/"plan.json",dict(songs=dict(development=[c.key])))
    for i,s in enumerate(job.STEMS):
        grid = cal.calibrate([c],[c.key],i,settings,models,decisions,heads[s])
        assert len(grid["grid"]) == 84 and grid["feasible_count"] > 0
        write_json(tmp_path/(s+"_grid.json"), dict(grid,stem=s,keys=[c.key]))
    policies = job.freeze(tmp_path)
    refs = c.info.pop("refs")
    expected, _ = job.prior.predict(c,settings,models,heads,cuts,decisions)
    out, scores = job.predict(c,settings,models,heads,decisions,policies)
    assert all(out[name] == expected[name] for name in job.CONTROLS)
    assert np.array_equal(scores["agreement_keep"],scores["resolved_energy_keep"]|scores["resolved_verified_keep"])
    rows = job.job.validate(c,out,refs,c.info["outside"],{})
    job.annotate(rows,out,refs)
    assert len(rows) == 16 and all(r["long_notes"]==1 for r in rows)
    assert all(k in rows[0] for k in job.EXTRA)
    write_json(tmp_path/"rows.json",rows)
    assert read_json(tmp_path/"decisions.json")==policies


@pytest.mark.parametrize("transfer",[True,False])
def test_paired_summary(tmp_path,transfer,monkeypatch):
    clip, _ = fixture()
    clip.info["seconds"] = 3.
    refs = clip.info["refs"]
    refs["piano"].append((.7,.8,67))
    events = dict.fromkeys(job.ARMS,refs)
    rows = job.job.validate(clip,events,refs,clip.info["outside"],{})
    job.annotate(rows,events,refs)
    keys = [f"val_Track{i:05}" for i in range(270)]
    extra = [f"train_Track{i:05}" for i in range(80)]
    write_json(tmp_path/"plan.json",dict(songs=dict(validation=keys,transfer=extra),
               detector_run=job.job.RUN,test=None,revision="test"))
    write_json(tmp_path/"decisions.json",{})
    monkeypatch.setattr(job.verifier_report,"contrast",lambda *args: {})
    with (tmp_path/"tracks.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=["track","stem","arm","notes_tp","notes_fn"])
        writer.writeheader()
        for key in extra if transfer else keys:
            for s in job.STEMS:
                for n in job.CONTROLS:
                    writer.writerow(dict(track=key,arm=n,stem=s,notes_tp=len(refs[s]),notes_fn=0))
            write_json(tmp_path/(key+".json"),[dict(row,track=key) for row in rows])
            np.savez(tmp_path/(key+"_scores.npz"),target=np.array([1]))
    report = job.finish(tmp_path,tmp_path,tmp_path,transfer)
    assert report["complete"] and report["clips"] == (80 if transfer else 270)
    assert report["reproduced"] is (None if transfer else True)
    assert report["checks"]["selected"]["feasible"]
