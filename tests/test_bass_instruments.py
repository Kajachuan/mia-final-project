"""Paired instrument-aware bass verification on synthetic inputs."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch
import yaml

from polytranscribe import pipeline, prepare_mix_bass as prep
from polytranscribe.bass_verifier import (CONTEXT_WIDTH, INSTRUMENTS, INSTRUMENT_VERSION,
                                          WIDTH, Verifier, add_instruments, verify)
from polytranscribe.diagnose_full import Frozen
from polytranscribe.infer import transcribe_stem, write_midi
from polytranscribe.model import MixBassAdapter
from polytranscribe.stems import config_for_stem, TARGET_STEMS
from polytranscribe.train_bass_verifier import Clip, extend_proposals
from test_mix_bass import base_model


def predictions(frames):
    result = {}
    for s in INSTRUMENTS:
        cfg = config_for_stem(s)
        a = np.zeros((cfg.pitches, frames), np.float32)
        result[s] = (a, a.copy(), cfg, .8)
    return result


def test_event_pitch_mapping_and_alignment():
    cfg = config_for_stem("bass")
    t = cfg.frame_seconds
    notes = [(0., 5*t, 48), (5*t, 15*t, 68), (18*t, 30*t, 88)]
    preds = predictions(30)
    guitar, attacks, g, _ = preds["guitar"]
    piano, _, p, _ = preds["piano"]
    guitar[56-g.midi_min, 5:10] = 1
    guitar[68-g.midi_min, 17:] = 1
    attacks[56-g.midi_min, 3] = .75
    piano[88-p.midi_min, 18:] = .5
    x = torch.ones(2, WIDTH)
    out = add_instruments(x, notes, preds, cfg, 30)
    assert out.shape == (2, CONTEXT_WIDTH)
    assert torch.equal(x, out[:, :WIDTH])
    assert out[0, WIDTH:WIDTH+10].tolist() == [1, 0, 0, 0, 0, 1, .5, 1, .5, .75]
    assert not out[1, WIDTH:WIDTH+5].any()  # Above guitar's upper bound
    assert out[1, WIDTH+10:WIDTH+15].tolist() == [1, .5, .5, 0, 0]
    assert add_instruments(x[:0], [], preds, cfg, 30).shape == (0, CONTEXT_WIDTH)
    with pytest.raises(ValueError, match="Both"):
        add_instruments(x, notes, dict(guitar=preds["guitar"]), cfg, 30)
    with pytest.raises(ValueError, match="Unaligned"):
        add_instruments(x, notes, predictions(27), cfg, 30)
    preds["guitar"] = (guitar, attacks, replace(g, hop_length=512), .8)
    with pytest.raises(ValueError, match="Unaligned"):
        add_instruments(x, notes, preds, cfg, 30)


def test_decisions_use_predictions_and_never_remove_low_notes():
    cfg = config_for_stem("bass")
    t = cfg.frame_seconds
    events = [(0., 10*t, 40), (0., 10*t, 70)]
    preds = predictions(30)
    net = Verifier(CONTEXT_WIDTH)
    with torch.no_grad():
        for param in net.parameters():
            param.zero_()
        net.net[0].weight[0, WIDTH+6] = 1.
        net.net[3].weight[0, 0] = 1.
        net.net[5].weight[0, 0] = -10.
        net.net[5].bias[0] = 1.
    data = dict(version=INSTRUMENT_VERSION, threshold=.5, state=net.state_dict())
    maps = np.zeros((30, cfg.pitches, 30), np.float32)
    def run():
        return verify(events, maps, maps[0], maps[1], cfg, data, preds)
    assert run() == events
    preds["guitar"][0][58-40, :10] = 1.
    assert run() == events[:1]


@pytest.mark.parametrize("variant", ["shared_plain", "shared_gated"])
def test_estimated_stems_and_frozen_models(tmp_path, variant, monkeypatch):
    base_model(tmp_path, variant)
    parent = Frozen.load(tmp_path, variant, torch.device("cpu"))
    parent.model.bass_adapter = MixBassAdapter()
    parent.model.eval().requires_grad_(False)
    track = tmp_path/"Track00001"
    (track/"stems").mkdir(parents=True)
    (track/"MIDI").mkdir()
    meta = dict(stems=dict(s=dict(inst_class="Bass", audio_rendered=True)))
    (track/"metadata.yaml").write_text(yaml.safe_dump(meta))
    wave = np.sin(2*np.pi*200*np.arange(22050)/22050).astype(np.float32)
    sf.write(track/"mix.wav", wave, 22050)
    sf.write(track/"stems/s.wav", wave, 22050)
    write_midi([(0., .5, 68)], track/"MIDI/s.mid")
    def separate(*args, refine_instruments):
        assert refine_instruments
        return {s: torch.from_numpy(wave)[None] for s in ("bass", *INSTRUMENTS)}
    monkeypatch.setattr(prep, "separate_waveform", separate)
    key = "train_extended_0"
    prep.prepare_one(tmp_path, tmp_path, tmp_path, SimpleNamespace(samplerate=22050), "cpu",
                     (key, "extended", "train_Track00001", 0), instruments=True)
    frames = np.load(tmp_path/f"{key}.npy", mmap_mode="r").shape[-1]
    clip = Clip([(0., .2, 68)], [], None, torch.zeros(1, WIDTH), frames)
    extend_proposals(parent, tmp_path, {key: clip})
    assert clip.x.shape == (1, CONTEXT_WIDTH)
    assert (clip.x[:, [WIDTH+1, WIDTH+11]] > 0).all()
    assert not clip.x.requires_grad
    # Standalone inference and full pipeline both accept the new checkpoint.
    root = tmp_path/"runs_five"
    path = root/f"{variant}.pt"
    payload = dict(parent.saved, model=parent.model.state_dict(), bass_adapter=MixBassAdapter.VERSION,
                   upper_threshold=.5, acoustic_shift=-12, bass_verifier=dict(
                       version=INSTRUMENT_VERSION, state=Verifier(CONTEXT_WIDTH).state_dict(),
                       threshold=.6))
    torch.save(payload, path)
    audio = track/"mix.wav"
    with pytest.raises(ValueError, match="guitar and piano"):
        transcribe_stem(audio, path, tmp_path/"out.mid", "bass", mixture=audio)
    transcribe_stem(audio, path, tmp_path/"out.mid", "bass", mixture=audio,
                    instrument_audio={s:audio for s in INSTRUMENTS})
    (root/"drums").mkdir()
    torch.save(dict(stem="drums", task="drums"), root/"drums/advanced.pt")
    monkeypatch.setattr(pipeline, "separate", lambda *a, **kw: {s:audio for s in TARGET_STEMS})
    seen = []
    def transcribe(wav, checkpoint, midi, stem=None, **kwargs):
        seen.append(stem)
        if stem is None:
            write_midi([], midi, "drums")
            return 0
        if stem == "bass":
            assert set(kwargs["instrument_predictions"]) == set(INSTRUMENTS)
        return transcribe_stem(wav, checkpoint, midi, stem, **kwargs)
    monkeypatch.setattr(pipeline, "transcribe_stem", transcribe)
    pipeline.transcribe_mix(audio, root, tmp_path/"full", shared_variant=variant)
    assert seen[-1] == "bass" and all(seen.count(s)==1 for s in INSTRUMENTS)
    assert (tmp_path/"full/bass.mid").read_bytes() == (tmp_path/"out.mid").read_bytes()
