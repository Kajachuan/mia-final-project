"""Synthetic polyphony, matched-note attribution and a complete tiny validation crop."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch
import yaml

from polytranscribe import audit_bass_polyphony as audit, prepare_mix_bass as prepare
from polytranscribe.bass_polyphony import RATE, hz, measure, mono, overlap
from polytranscribe.bass_verifier import Verifier, CONTEXT_WIDTH, INSTRUMENT_VERSION
from polytranscribe.diagnose_full import write_json
from polytranscribe.infer import write_midi
from polytranscribe.model import MixBassAdapter
from polytranscribe.stems import config_for_stem
from test_mix_bass import base_model


def tone(pitch, rate=RATE):
    phase = np.arange(rate) * (2*np.pi*hz(pitch)/rate)
    return (.3*np.sin(phase) + .08*np.sin(phase*2) + .06*np.sin(phase*3)).astype("float32")


@pytest.mark.parametrize("shift", [-24, -12, 0, 12])
def test_tuning_and_level(shift):
    wave = tone(72 + shift)
    status, rows = measure({"source": wave, "bass": wave/10}, (0., 1., 72))
    assert status == str(shift)
    match = next(r for r in rows if r["shift"] == shift)
    assert match["bass_db"] - match["source_db"] == pytest.approx(-20, abs=.02)


def test_collision_and_independent_pitch():
    e = (0., .8, 72)
    notes = [e, (0., .8, 76), (.8, 1., 60)]
    wave = tone(60) + tone(64)
    assert overlap(e, notes) == [76]
    assert measure({"source": wave}, e, notes)[0] == "-12"
    assert measure({"source": tone(64)}, e, notes)[0] == "inconclusive"
    status, rows = measure({"source": tone(48)}, e, [(0., .8, 60)])
    assert status == "shared_harmonics" and all(not r["usable"] for r in rows)
    assert measure({"source": np.zeros(RATE)}, e)[0] == "inconclusive"
    assert measure({"source": wave}, (0., .04, 72)) == ("short", [])
    assert len(mono(tone(60, 44100), 44100)) == RATE
    with pytest.raises(ValueError):
        measure({"source": wave, "mix": wave[:-10]}, e)
    with pytest.raises(ValueError):
        mono(np.array([np.nan]), RATE)


def test_trace_does_not_use_onsets_as_an_activity_gate():
    ref = [(0., .2, 68), (.3, .6, 72), (.7, 1., 72), (1., 1.2, 70)]
    props = [ref[0], (.3, .45, 72), ref[2]]
    cfg = config_for_stem("bass")
    maps = np.zeros((cfg.pitches, 120))
    maps[68-cfg.midi_min, 1:5] = .9
    stages, raw, final = audit.trace(ref, props, [.9, .9, .1], .2, maps, 0*maps, cfg, .65)
    assert [s["outcome"] for s in stages] == ["kept", "end_or_assignment", "filter", "below_threshold"]
    assert stages[0]["active"] and not stages[0]["attack"]
    assert raw == {0: 0, 2: 2} and final == {0: 0}
    json.dumps([stages, raw, final], allow_nan=False)


def test_run_both_variants(tmp_path, monkeypatch):
    track = tmp_path / "validation/Track01659"
    for folder in ("MIDI", "stems"):
        (track/folder).mkdir(parents=True)
    info = dict(inst_class="Bass", audio_rendered=True, plugin_name="test")
    (track/"metadata.yaml").write_text(yaml.safe_dump(dict(stems=dict(a=info, b=info))))
    wave = tone(60, 22050)
    sf.write(track/"mix.wav", wave, 22050)
    for k in ("a", "b"):
        sf.write(track/f"stems/{k}.wav", wave/2, 22050)
        write_midi([(0., .5, 72)], track/f"MIDI/{k}.mid")

    def separate(*args, refine_instruments):
        assert refine_instruments
        return {s: torch.from_numpy(wave)[None] for s in ("bass", "guitar", "piano", "other")}

    monkeypatch.setattr(prepare, "separate_waveform", separate)
    key = "val_extended_0"
    row = dict(group="extended", song="val_Track01659", rate=22050, start=0, frames=len(wave),
               paired=False, high=1, mono=1, poly=0)
    pairs = {}
    for v in audit.PARENTS:
        folder = tmp_path / v
        (folder/"candidate").mkdir(parents=True)
        model = base_model(folder, v)
        model.bass_adapter = MixBassAdapter()
        with torch.no_grad():
            model.bass_adapter.head[-1].bias.fill_(8.)
        saved = torch.load(folder/f"runs_five/{v}.pt", weights_only=True)
        saved.update(parent_version=audit.SOURCE, proposal_version=audit.PILOT,
                     model=model.state_dict(), acoustic_shift=-12, bass_adapter=MixBassAdapter.VERSION,
                     upper_threshold=.5, bass_verifier=dict(version=INSTRUMENT_VERSION, threshold=0.2,
                                                           state=Verifier(CONTEXT_WIDTH).state_dict()))
        torch.save(saved, folder/f"candidate/{v}.pt")
        panel = {"extended": {"by_track": {key: {"high": dict(tp=0, fp=0, fn=1)}}}}
        write_json(folder/f"{v}.json", dict(test=None, complete=True, variant=v, threshold=.2,
                                           parent_epoch=saved["epoch"], proposal_cut=.5,
                                           baseline=panel, proposed=panel, verified=panel))
        pairs[v] = audit.load_pair(folder, folder, v, torch.device("cpu"))
    result = audit.audit_clip(tmp_path, tmp_path, SimpleNamespace(samplerate=22050),
                              torch.device("cpu"), pairs, key, row, tmp_path)
    write_json(tmp_path/f"{key}.json", result)
    assert len(result["tables"]["sources"]) == 2
    assert len(result["tables"]["notes"]) == 1
    assert len(result["tables"]["proposals"]) >= 2
    report = audit.summarize([(key, row)], tmp_path, tmp_path, "synthetic")
    assert report["complete"] and report["test"] is None and not report["pilot_reproduced"]
    assert report["panels"]["extended"]["supported"] == 2
    assert report["counts"]["checks"] == 6
    assert report["counts"]["stages"] == 2


def test_excludes_test_and_wrong_pilot(tmp_path):
    info = dict(complete=True, revision=audit.REVISION, test=None, verifier_version=INSTRUMENT_VERSION,
                parent_version=audit.SOURCE, proposal_version=audit.PILOT)
    write_json(tmp_path/"summary.json", info)
    write_json(tmp_path/"val.json", dict(split="test", test=None))
    with pytest.raises(ValueError, match="validation"):
        audit.plan(tmp_path)
    write_json(tmp_path/"summary.json", dict(info, revision="wrong"))
    with pytest.raises(ValueError, match="validation"):
        audit.plan(tmp_path)
