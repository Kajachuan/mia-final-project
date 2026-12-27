from copy import deepcopy
import random
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch
import yaml

from polytranscribe import mix_bass as pilot, prepare_mix_bass as prep
from polytranscribe.diagnose_full import Frozen, read_json, write_json
from polytranscribe.features import FEATURE_VERSION, bass_views
from polytranscribe.infer import decode_mix_bass, load_model, transcribe_stem, write_midi
from polytranscribe.model import MixBassAdapter, build_transcriber
from polytranscribe.stems import config_for_stem


def test_grid_is_acoustic_and_preserves_midi():
    cfg = config_for_stem("bass")
    t = torch.arange(cfg.sample_rate)/cfg.sample_rate
    bass, mix = torch.sin(2*torch.pi*220*t), torch.sin(2*torch.pi*440*t)
    for shift in (-12, 0):
        maps = bass_views(bass, mix, cfg, "cpu", shift)
        assert maps.shape[:2] == (20, 73)
        assert maps[0].mean(-1).argmax()+cfg.midi_min == 57-shift
        assert maps[10].mean(-1).argmax()+cfg.midi_min == 69-shift
    with pytest.raises(ValueError):
        bass_views(bass, mix[:-2], cfg, "cpu", -12)
    notes = np.zeros((cfg.pitches, 40))
    notes[[67-cfg.midi_min, 68-cfg.midi_min], 5:30] = .6
    for cut, expected in [(.5, [67, 68]), (.8, [67])]:
        assert [p for _, _, p in decode_mix_bass(notes, notes*0, cfg, .5, {}, cut)] == expected


def test_extra_crops_exclude_old_primary_and_stress():
    events = [(2, 4, 70), (22, 25, 40), (42, 43, 72), (62, 64, 75),
              (75, 77, 70), (82, 85, 71), (82, 85, 72), (102, 104, 53)]
    blocked = [(0, 2000), (4000, 2000)]
    candidates = prep.propose(events, 12000, 100, blocked, 3, random.Random(42))
    assert candidates == prep.propose(events, 12000, 100, blocked, 3, random.Random(42))
    assert {g for g, _ in candidates} == {"extended", "controls"}
    for group, start in candidates:
        assert prep.disjoint(start, 2000, blocked)
        blocked.append((start, 2000))
        assert bool(prep.high_groups(prep.clip_events(events, start/100, 20))) == (group == "extended")
    songs = [("extended", i, j) for i in range(100) for j in range(3)]
    assert len({k for _, k, _ in prep.sample_extras(songs, "val", random.Random(42))}) == 96


def test_strata_are_one_to_one_and_use_lower_pitches():
    ref = [(0, 1, 68), (1, 2, 69), (1.5, 2.3, 40), (4, 5, 72)]
    pred = [ref[0], ref[0], ref[2], ref[1]]
    assert pilot.stratified(pred, ref) == dict(mono=dict(tp=1, notes=2), poly=dict(tp=1, notes=1))
    assert prep.high_groups(ref) == ["mono", "poly", "mono"]


def test_cache_and_extra_preparation(tmp_path, monkeypatch):
    track = tmp_path / "Track00001"
    work = tmp_path / "cache"
    work.mkdir()
    for sub in ("stems", "MIDI"):
        (track / sub).mkdir(parents=True)
    meta = {"stems": {"s": dict(inst_class="Bass", audio_rendered=True)}}
    (track / "metadata.yaml").write_text(yaml.safe_dump(meta))
    sr = 22050
    wave = np.sin(2*np.pi*220*np.arange(sr)/sr)*.3
    sf.write(track / "stems/s.wav", wave, sr)
    sf.write(track / "mix.wav", wave+.2*np.sin(2*np.pi*440*np.arange(sr)/sr), sr)
    notes = [(0., .25, 69), (.5, .75, 69), (.5, .75, 50)]
    write_midi(notes, track / "MIDI/s.mid")
    monkeypatch.setattr(prep, "separate_waveform", lambda *a: {"bass": torch.Tensor(wave)[None]})
    cached = "val_Track00001"
    np.savez(tmp_path / (cached+".npz"), events=np.asarray(sorted(notes)),
             x=np.ones((10, 73, 87), dtype=np.float16))
    def build(row):
        return prep.prepare_one(tmp_path, tmp_path, work, SimpleNamespace(samplerate=sr), "cpu", row)
    meta = build((cached, "main", cached, 0))
    assert meta["paired"] and meta["mono"] == meta["poly"] == 1
    assert (work / (cached+"_clean.npy")).is_file()
    assert torch.all(pilot.tensor(work, cached, None) == 1.)
    assert pilot.tensor(work, cached, -12).size(0) == 30
    assert not pilot.tensor(work, cached, -12, mute=True)[-10:].any()
    assert not np.array_equal(pilot.tensor(work, cached, -12), pilot.tensor(work, cached, 0))
    train = "train_extended_1"
    build((train, "extended", "train_Track00001", 0))
    x, y, onset, valid = pilot.batch(work, [(train, 0)], -12, "cpu")
    assert valid.sum() == 87 and x.shape == (1, 30, 73, pilot.WINDOW)
    assert y[0, 69-16].any() and onset[0, 69-16].any()
    with pytest.raises(ValueError):
        pilot.batch(work, [(cached, 0)], -12, "cpu")
    with pytest.raises(ValueError):
        pilot.pools(work, {cached: meta}, 52)


def plan(tmp_path):
    for split, n, offset in (("train", 256, 0), ("val", 270, 1500)):
        rows = {}
        for i in range(n):
            key = f"{split}_Track{offset+i:05d}"
            rows[key] = dict(song=key, group="main", paired=True, high=351 if i == 0 else 0,
                             start=0, frames=20)
        for group, count in [("extended", 1), ("controls", 1), ("stress", 10)]:
            if split == "train" and group != "extended":
                continue
            for j in range(count):
                rows[f"{split}_{group}_{j}"] = dict(song=key, group=group, paired=False, high=0,
                    start={"extended": 20, "controls": 40, "stress": 60}[group]+j*20, frames=20)
        write_json(tmp_path/f"{split}.json", dict(tracks=rows, split=split, source_version=prep.SOURCE,
                                                 feature_version=FEATURE_VERSION, test=None))


def test_guard_against_leakage_and_overlap(tmp_path):
    plan(tmp_path)
    train, groups = pilot.check_plan(tmp_path)
    assert len(train) == 257 and len(groups["main"]) == 270 and len(groups["stress"]) == 10
    data = read_json(tmp_path/"val.json")
    data["tracks"]["val_controls_0"]["start"] -= 1
    write_json(tmp_path/"val.json", data)
    with pytest.raises(ValueError, match="Overlapping"):
        pilot.check_plan(tmp_path)
    data["tracks"]["val_controls_0"]["song"] = "test_Track02100"
    write_json(tmp_path/"val.json", data)
    with pytest.raises(ValueError, match="Invalid crop"):
        pilot.check_plan(tmp_path)


def base_model(root, variant):
    torch.manual_seed(11)
    model = build_transcriber("pitched", variant, 43).eval()
    folder = root/"runs_five"
    folder.mkdir()
    params = {s: config_for_stem(s).to_dict() for s in model.STEMS}
    settings = dict(decoders={s: {} for s in params}, thresholds=dict.fromkeys(params, .7))
    epoch = pilot.PARENTS[variant]
    torch.save(dict(model=model.state_dict(), configs=params, variant=variant, epoch=epoch,
                    stem="shared", feature_version=FEATURE_VERSION, **settings), folder/f"{variant}.pt")
    write_json(folder/f"{variant}.json", dict(best_epoch=epoch, test=None, combined=True, **settings))
    return model


@pytest.mark.parametrize("variant", pilot.VARIANTS)
def test_real_step_reload_and_masking(tmp_path, variant, monkeypatch):
    original = base_model(tmp_path, variant)
    parent = Frozen.load(tmp_path, variant, torch.device("cpu"))
    parent.model.requires_grad_(False)
    adapter = parent.model.bass_adapter = MixBassAdapter()
    key = "train_Track00001"
    maps = np.random.default_rng(42).normal(size=(40, 73, 48)).astype(np.float16)
    y = np.zeros((73, 48), np.uint8)
    y[60, 4:25] = 1
    y[3, 13:28] = 1
    np.save(tmp_path/(key+".npy"), maps)
    np.savez(tmp_path/(key+".npz"), y=y, onset=y)
    np.save(tmp_path/"val_Track01500.npy", maps)
    np.savez(tmp_path/"val_Track01500.npz", events=np.array([[.1,.3,70]]),
             original=np.array([[.1,.3,70]]))
    keys = {key:dict(song=key)}
    # Add a negative with ordinary notes.
    key2 = "train_extended_1"
    y[60] = 0
    np.save(tmp_path/(key2+".npy"), maps)
    np.savez(tmp_path/(key2+".npz"), y=y, onset=y)
    keys[key2] = dict(song=key2)
    by_song = pilot.pools(tmp_path, keys, 52)
    monkeypatch.setattr(pilot, "STEPS", 1)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=.001)
    before = adapter.head[-1].weight.detach().clone()
    assert pilot.fit_epoch(parent, tmp_path, by_song, -12, optimizer, 1) > 0
    assert not torch.equal(before, adapter.head[-1].weight)
    assert adapter.local[0].weight.grad[:, 10:].abs().sum() > 0
    path = tmp_path/"candidate.pt"
    pilot.save(parent, path, 1, -12, .65)
    saved, restored = load_model(str(path), path.stat().st_mtime_ns, "cpu")
    assert saved["acoustic_shift"] == -12 and saved["upper_threshold"] == .65
    for k, v in original.state_dict().items():
        assert torch.equal(v, restored.state_dict()[k])
    native, views = pilot.tensor(tmp_path, key, None)[None], pilot.tensor(tmp_path, key, -12)[None]
    with torch.no_grad():
        for stem in original.STEMS:
            new = restored(views if stem == "bass" else native, stem)
            for a, b in zip(original(native, stem), new):
                n = 52 if stem == "bass" else 73
                assert torch.equal(a[:, :n], b[:, :n])
        with pytest.raises(ValueError):
            restored(native, "bass")
    panel = pilot.evaluate(parent, tmp_path, ["val_Track01500"], "main", -12, (.5, .9))
    assert panel[.5]["mono"]["notes"] == 1
    write_json(tmp_path/"metrics.json", panel)
    audio = tmp_path/"input.wav"
    sf.write(audio, np.zeros(22050), 22050)
    midi = tmp_path/"out.mid"
    with pytest.raises(ValueError, match="original mixture"):
        transcribe_stem(audio, path, midi, "bass")
    transcribe_stem(audio, path, midi, "bass", mixture=audio)
    assert midi.is_file()


@pytest.mark.parametrize("promote", [False, True])
def test_selection_keeps_supplemental_metrics_out_of_training(tmp_path, monkeypatch, promote):
    variant = "shared_plain"
    original = base_model(tmp_path, variant)
    plan(tmp_path)
    base = dict(reviewed=dict(high=dict(tp=0, fn=351, fp=4, f1=0.),
                              high_onset=dict(f1=0.), overall=dict(f1=.72)),
                historical=dict(high=dict(tp=0, fn=403), overall=dict(f1=.71)),
                negatives=dict(fp=4, clips=258))
    initialization = []
    def fit(parent, work, by_song, shift, optimizer, epoch):
        if epoch == 1:
            initialization.append(parent.model.bass_adapter.head[-1].weight.detach().clone())
        for key, param in original.state_dict().items():
            assert torch.equal(param, parent.model.state_dict()[key])
        return .2

    def evaluate(parent, work, keys, group, shift=None, cuts=(None,), *, mute=False):
        if shift is None:
            return {None: base}
        result = {}
        for t in cuts:
            item = deepcopy(base)
            item["reviewed"]["high"].update(tp=1, f1=.01)
            item["negatives"]["fp"] = 30
            if shift == -12 and promote and t == .65:
                item["negatives"]["fp"] = 4
            result[t] = item
        return result

    def diagnostics(parent, work, groups, shift=None, cut=None):
        if shift is not None:
            assert len(initialization) == 2
        return dict(stress=dict(reviewed=dict(high=dict(tp=0, fn=101))),
                    controls=dict(negatives=dict(clips=1)), extended=dict(negatives=dict(clips=0)))

    monkeypatch.setattr(pilot, "pools", lambda *args: {})
    monkeypatch.setattr(pilot, "fit_epoch", fit)
    monkeypatch.setattr(pilot, "evaluate", evaluate)
    monkeypatch.setattr(pilot, "diagnostics", diagnostics)
    pilot.train(tmp_path, tmp_path, tmp_path, variant)
    report = read_json(tmp_path/f"{variant}.json")
    assert report["complete"] and report["test"] is None
    assert torch.equal(*initialization)
    assert all(len(a["history"]) == 3 for a in report["arms"].values())
    assert report["selected_epoch"] == int(promote)
    selected = torch.load(tmp_path/"selected"/f"{variant}.pt", weights_only=True)
    assert ("bass_adapter" in selected) == promote
    if promote:
        assert selected["upper_threshold"] == .65 and selected["acoustic_shift"] == -12
    else:
        assert report["selected"] == base


def test_survey_includes_songs_outside_the_original_subset(tmp_path, monkeypatch):
    root = tmp_path / "train"
    manifest = dict(file_splits={"train_Track00001": "train", "train_Track00002": "train",
                                 "test_Track02001": "test"},
                    config=config_for_stem("bass").to_dict())
    cache = tmp_path/"mixed_cache/bass"
    cache.mkdir(parents=True)
    write_json(cache/"manifest.json", manifest)
    monkeypatch.setattr(prep, "inputs", lambda *_: {"bass": []})
    monkeypatch.setattr(prep, "train_keys", lambda _: ["train_Track00001"])
    for track in ("Track00001", "Track00002"):
        folder = root/track
        folder.mkdir(parents=True)
        sf.write(folder/"mix.wav", np.zeros(90000), 1000)
        meta = dict(stems=dict(s=dict(inst_class="bass", audio_rendered=True)))
        (folder/"metadata.yaml").write_text(yaml.safe_dump(meta))
        (folder/"stems").mkdir()
        sf.write(folder/"stems/s.wav", np.zeros(10), 1000)
        write_midi([(1., 2., 50), (61., 62., 72)], folder/"MIDI/s.mid")
    monkeypatch.setattr(prep, "excerpt_bounds", lambda *args: (0, 20000, 1000))
    _, result = prep.schedule(tmp_path, tmp_path, "train")
    assert len(result) == 3
    assert any(group == "extended" and song == "train_Track00002" and pos >= 20000
               for _, group, song, pos in result)
    with pytest.raises(ValueError):
        prep.schedule(tmp_path, tmp_path, "test")
