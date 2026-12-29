from collections import Counter
from types import SimpleNamespace

import mido
import numpy as np
import pytest
import soundfile as sf
import torch
import yaml

from polytranscribe import audit_instruments as job
from polytranscribe import instrument_errors as err
from polytranscribe.infer import write_midi
from polytranscribe.stems import config_for_stem


def inspect(ref, pred):
    tags = {s: err.strata(s, r, ref["piano" if s == "guitar" else "guitar"], 4.)
            for s, r in ref.items()}
    return err.audit(pred, ref, tags)


def test_exclusive_transfer_duplicate_unison_and_endings():
    g = [(.1, .5, 62), (.6, 1., 68), (1., 1.75, 70)]
    p = [(.1, .45, 62), (.6, 1., 65), (1., 1.5, 66), (2., 2.4, 67)]
    refs = dict(guitar=g, piano=p)
    predictions = dict(guitar=[g[0], (.12, .23, 62), (.6, .7, 68), p[1], p[2],
                               (1., 2.5, 70), (2.01, 2.4, 67), (2.02, 2.5, 67)],
                       piano=[p[0], p[1]])
    result = inspect(refs, predictions)
    r = result["guitar"]
    assert r["notes"] == dict(tp=1, fp=7, fn=2)
    assert r["onsets"] == dict(tp=3, fp=5, fn=0)
    assert r["false_notes"] == Counter(duration=2, ambiguous=1, other_duplicated=1,
                                       other_missed=2, unexplained=1)
    assert r["references"][1][1]["early"] == r["references"][2][1]["late"] == 1
    assert "unison" in r["references"][0][0]
    assert sum(x["missed_found_in_other"] for _, x in result["piano"]["references"]) == 2
    # No second output available: the same match has unknown duplicate/transfer status.
    single = inspect(refs, dict(guitar=predictions["guitar"]))["guitar"]
    assert single["false_notes"]["other_only"] == 3


def test_absent_instrument_and_hold_do_not_fabricate_swaps():
    out = inspect(dict(guitar=[], piano=[(0, .2, 60), (.5, 1., 63)]),
                  dict(guitar=[(0, .1, 60), (.5, .9, 63)], piano=[]))
    assert out["guitar"]["false_notes"] == Counter(boundary=1, other_missed=1)
    assert out["piano"]["notes"]["fn"] == 2
    held = inspect(dict(guitar=[(.1, 1., 60)], piano=[(.6, 1., 60)]),
                   dict(guitar=[(.6, .9, 60)], piano=[]))
    assert held["guitar"]["false_notes"]["ambiguous"] == 1
    assert not held["piano"]["references"][0][1]["missed_found_in_other"]


def test_chords_repetitions_boundaries_and_acoustic_tail():
    rate = 8000
    wave = np.sin(2*np.pi*440*np.arange(2*rate)/rate)
    notes = [(0., .1, 57), (.2, .4, 69), (.21, .5, 72), (.23, .8, 74),
             (.6, .75, 69), (1., 2., 62)]
    tags = err.strata("piano", notes, [(.1, .5, 69)], 2., clean=wave, rate=rate,
                      pedal={(69, .4): {"down"}, (69, .75): {"down", "up"}})
    assert "boundary" in tags[0] and "boundary" in tags[-1]
    assert "attack_chord_3plus" in tags[1] and "polyphonic" in tags[2]
    assert {"other_holds_pitch", "pedal_down", "tail_ge_minus12"} <= set(tags[1])
    assert {"repeat", "pedal_unknown"} <= set(tags[4])
    assert err.tail_db(wave, rate, 1.95, 69) is None
    wave[rate:] = 0
    assert err.tail_db(wave, rate, 1., 69) < -12
    assert err.tail_db(wave, rate, 1.5, 69) is None


def test_cc64_channel_and_pre_crop_state(tmp_path):
    directory = tmp_path/"MIDI"
    directory.mkdir()
    midi = mido.MidiFile(ticks_per_beat=500)
    seq = midi.add_track()
    seq.append(mido.Message("control_change", control=64, value=127, time=100))
    seq.append(mido.Message("note_on", note=60, time=100))
    seq.append(mido.Message("note_on", note=61, channel=1, time=0))
    seq.append(mido.Message("note_on", note=60, velocity=0, time=300))
    seq.append(mido.Message("note_off", note=61, channel=1, time=0))
    seq.append(mido.Message("control_change", control=64, value=0, time=50))
    seq.append(mido.Message("note_on", note=60, time=50))
    seq.append(mido.Message("note_off", note=60, time=300))
    midi.save(directory/"S01.mid")
    meta = dict(stems={"S01": dict(inst_class="Piano")})
    assert err.pedal_releases(tmp_path, meta, .15, 1.) == {
        (60, .35): {"down"}, (61, .35): {"unknown"}, (60, .75): {"up"}}


def test_transfer_transition_matrix():
    refs = dict(guitar=[(.1, .2, 60), (.3, .5, 61)], piano=[])
    original = inspect(refs, dict(guitar=[refs["guitar"][0]]))
    clean = inspect(refs, dict(guitar=[refs["guitar"][1]]))
    t = job.transitions(original["guitar"]["references"], clean["guitar"]["references"])
    assert t["correct_clean_only"] == t["correct_estimate_only"] == 1
    assert not t["correct_neither"] and not t["correct_both"]


def test_synthetic_crop_full_pipeline_and_serialization(tmp_path, monkeypatch):
    track = tmp_path/"validation"/"Track00001"
    for folder in ["MIDI", "stems"]:
        (track/folder).mkdir(parents=True)
    sr = 22050
    signals, paths, stems = {}, {}, {}
    refs = {"guitar": [(.25, .5, 60)], "piano": [(.25, .75, 65)]}
    for s, hz in zip(err.STEMS, (220, 440), strict=True):
        signal = np.sin(2*np.pi*hz*np.arange(sr)/sr)*.2
        signals[s] = torch.Tensor(signal)[None]
        stems[s] = dict(inst_class=s.capitalize(), audio_rendered=True)
        sf.write(track/f"stems/{s}.wav", signal, sr)
        write_midi(refs[s], track/f"MIDI/{s}.mid", s)
        cfg = config_for_stem(s)
        paths[s] = tmp_path/s/"val_Track00001.npz"
        paths[s].parent.mkdir()
        np.savez(paths[s], x=np.zeros((10, cfg.pitches, 87), np.float16), events=refs[s])
    (track/"metadata.yaml").write_text(yaml.safe_dump(dict(stems=stems)))
    sf.write(track/"mix.wav", sum(signals.values())[0].numpy(), sr)

    def separate(*args, refine_instruments, return_baseline):
        assert refine_instruments and return_baseline
        return signals, signals

    def decode(s, x):
        assert x.shape == (1, 10, config_for_stem(s).pitches, 87)
        return refs[s] if x.any() else []

    monkeypatch.setattr(job, "separate_waveform", separate)
    models = {v: SimpleNamespace(cfg=config_for_stem, decode=decode) for v in job.VARIANTS}
    sep = SimpleNamespace(samplerate=sr)
    rows = job.analyze(tmp_path, paths, models, sep, "cpu")
    assert len(rows) == 12 and all(r["paired"] for r in rows)
    work, output = tmp_path/"work", tmp_path/"output"
    work.mkdir()
    job.write_json(work/"val_Track00001.json", rows)
    (tmp_path/"runs_five").mkdir()
    prior = {}
    hit = dict(note=dict(tp=1, fp=0, fn=0))
    miss = dict(note=dict(tp=0, fp=0, fn=1))
    for v in models:
        prior[v] = dict(variant=v, epoch=job.PARENTS[v], test=None, validation=dict.fromkeys(err.STEMS, miss),
                        paired={s: dict(tracks=[track.name], demucs=miss, isolated=hit) for s in err.STEMS})
        job.write_json(tmp_path/"runs_five"/f"diagnostico_{v}.json", prior[v])
    monkeypatch.setattr(job, "inputs", lambda *_: {s: [p] for s, p in paths.items()})
    monkeypatch.setattr(job, "REFINED", {v: dict.fromkeys(err.STEMS, (1, 0, 0)) for v in models})
    report = job.finish(tmp_path, tmp_path, work, output, "unit-test")
    assert report["complete"] and report["reproduced"] and report["test"] is None
    assert len(report["checks"]) == 16
    assert len((output/"tracks.csv").read_text(encoding="utf-8-sig").splitlines()) == 13
    results = job.read_json(output/"summary.json")["models"]["shared_gated"]["piano"]
    assert results["all"]["demucs"]["transitions"]["correct_clean_only"] == 1
    assert results["paired"]["refined"]["notes"]["f1"] == 1.
    assert results["both_paired"]["isolated"]["clips"] == 1
    for broken in (rows[:-1], rows + rows[:1]):
        with pytest.raises(ValueError):
            job.check_rows(broken, [track.name], prior)
    with pytest.raises(ValueError, match="validation"):
        job.analyze(tmp_path, {s: tmp_path/"test_Track00001.npz" for s in err.STEMS}, models, sep, "cpu")
    np.savez(paths["guitar"], x=np.zeros((10, 43, 87)), events=[(.2, .4, 60)])
    with pytest.raises(ValueError, match="mismatch"):
        job.analyze(tmp_path, paths, models, sep, "cpu")
