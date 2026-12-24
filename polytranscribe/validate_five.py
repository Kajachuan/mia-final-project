"""Paired Slakh validation, pitch coverage and quiet vocal stress tests."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml
from demucs.pretrained import get_model

from .calibration import calibrate, endings
from .config import Config
from .data import frame_targets
from .eval_slakh import audio_file
from .features import FEATURE_VERSION, pitch_features
from .model import build_transcriber, predict_in_chunks
from .prepare_five import vocal_files, vocal_split
from .prepare_mixtures import (estimated_audio, excerpt_bounds, instrumental_events,
                               mix_vocal, clip_events)
from .separate import MODEL, separate_waveform
from .slakh import source_dir
from .train import predictions, split_files, summarize
from .train_shared import score_stem
from .vocals import relative_db


def isolated(track, meta, stem, start, frames, rate):
    """Sum exactly the sources used for this instrument at the mixed crop's offset."""
    directory = source_dir(track, meta.get("audio_dir", "stems"))
    signal = np.zeros(frames, np.float32)
    found = False
    for key, row in meta["stems"].items():
        if str(row.get("inst_class", "")).lower() != stem or row.get("is_drum", False):
            continue
        try:
            path = audio_file(directory / key)
        except FileNotFoundError:
            return None  # Exclude partial source groups from both arms.
        with sf.SoundFile(path) as src:
            if src.samplerate != rate:
                return None
            if start < len(src):
                src.seek(start)
                samples = src.read(frames, dtype="float32", always_2d=True).mean(axis=1)
                signal[:len(samples)] += samples
        found = True
    return signal if found and np.any(signal) else None


def bass_alignment(audio, rate, events):
    """Spectral peak nearest a labelled fundamental or its octave in isolated notes.

    A loud harmonic need not be the fundamental. Report evidence, never relabel.
    """
    votes = {"-12": 0, "0": 0, "+12": 0}
    for start, stop, pitch in events:
        if stop - start < .18 or sum(a < stop and b > start for a, b, _ in events) != 1:
            continue
        part = audio[round((start + .03) * rate):round(min(stop, start + .53) * rate)]
        if len(part) < 2 or np.max(np.abs(part)) < 1e-5:
            continue
        spec = np.abs(np.fft.rfft(part * np.hanning(len(part)), n=rate))
        f0 = 440 * 2 ** ((pitch - 69) / 12)
        strengths = [spec[max(1, round(f*.97)-2):round(f*1.03)+3].max()
                     for f in (f0/2, f0, 2*f0)]
        votes[("-12", "0", "+12")[int(np.argmax(strengths))]] += 1
    return votes


def from_audio(signal, rate, cfg, stem, model, device, reference):
    mono = estimated_audio(torch.from_numpy(signal[None]), rate, cfg.sample_rate)
    x = pitch_features(mono, cfg, device)
    probs, logits = predict_in_chunks(model, torch.from_numpy(x[None]).float(), device, stem=stem)
    events = [(a, b, int(p)) for a, b, p in reference]
    target, _ = frame_targets(events, x.shape[-1], cfg)
    return probs[0].numpy(), torch.sigmoid(logits[0]).numpy(), target.astype(bool), reference


def paired(root, stem, files, outputs, cfg, model, device, seconds):
    """Use the cached labels for both arms. Check crop identity before pairing."""
    estimates, clean, tracks, skipped = [], [], [], {}
    votes = {"-12": 0, "0": 0, "+12": 0}
    for file, output in zip(files, outputs, strict=True):
        name = file.stem.removeprefix("val_")
        if not output[3]:
            skipped[name] = "no reference events"
            continue
        track = root / "validation" / name
        start, frames, rate = excerpt_bounds(audio_file(track / "mix"), seconds, file.stem)
        meta = yaml.safe_load((track / "metadata.yaml").read_text(encoding="utf-8"))
        events = clip_events(instrumental_events(track, meta, stem), start/rate, frames/rate)
        ref = [(max(0, a), b, p) for a, b, p in events if cfg.midi_min <= p <= cfg.midi_max]
        if len(ref) != len(output[3]) or not np.allclose(ref, output[3], atol=1e-5, rtol=0):
            raise ValueError(f"Mismatched validation excerpt: {file.name}")
        signal = isolated(track, meta, stem, start, frames, rate)
        if signal is None:
            skipped[name] = "incomplete or silent source"
            continue
        if stem == "bass":
            for shift, count in bass_alignment(signal, rate, events).items():
                votes[shift] += count
        note, onset, _, ref = from_audio(signal, rate, cfg, stem, model, device, output[3])
        if note.shape != output[2].shape:
            skipped[name] = "different frame count"
            continue
        clean.append((note, onset, output[2], ref))
        estimates.append(output)
        tracks.append(name)
    info = {"tracks": tracks, "skipped": skipped}
    if stem == "bass":
        info["dominant_octave_votes"] = votes
    return estimates, clean, info


def quiet_voices(root, vocal_root, model, cfg, device, weights, val_files, backing_pool):
    separator = get_model(MODEL).eval()
    clips = [p for p in vocal_files(vocal_root) if vocal_split(int(p.stem.split("_")[1])) == "val"]
    cached = {p.stem: p for p in val_files}
    tracks = sorted(p.stem[4:] for p in val_files if p.stem.startswith("val_Track"))[:backing_pool]
    results = {}
    for level in (-6, -12):
        outputs, evidence = [], {}
        for path in clips:
            index = int(path.stem.split("_")[1])
            backing = root / "validation" / tracks[(index-1) % len(tracks)]
            mix = mix_vocal(path, audio_file(backing / "mix"), separator.samplerate, voice_db=level)
            voice = separate_waveform(separator, mix, separator.samplerate, device)["vocals"]
            estimate = voice.cpu().numpy()
            evidence[path.stem] = dict(db=relative_db(estimate.T, mix), instrumental=False)
            with np.load(cached["val_" + path.stem]) as data:
                ref = [tuple(map(float, event)) for event in data["events"]]
            outputs.append(from_audio(estimate.mean(axis=0), separator.samplerate, cfg, "vocals",
                                      model, device, ref))
        _, scores = score_stem(outputs, clips, cfg, evidence, weights.get("vocal_floor_db"),
                               weights["thresholds"]["vocals"], weights["decoders"]["vocals"])
        results[str(level)] = {"files": [p.stem for p in clips], "note": scores["note"],
                               "blocked": scores["singing_clips_blocked"], "levels": evidence}
    return results


def bass_tails(outputs, cfg, threshold, decoder):
    """Score pitches beyond the old range without changing the reference population."""
    tails = []
    for note, onset, target, events in outputs:
        masked = note.copy()
        masked[28-cfg.midi_min:68-cfg.midi_min] = 0
        labels = target.copy()
        labels[28-cfg.midi_min:68-cfg.midi_min] = False
        tails.append((masked, onset, labels, [e for e in events if not 28 <= e[2] <= 67]))
    counts = summarize(tails, threshold, cfg, decoder=decoder)["note"]
    return {"reference_notes": counts["tp"] + counts["fn"],
            "predictions": counts["tp"] + counts["fp"],
            "f1": counts["f1"] if counts["tp"] + counts["fn"] else None}


def extra_bass(root, files, cfg, model, device, threshold, decoder, seconds):
    """Separate stress panel. Select by reference pitch only, never by model errors."""
    outputs, crops = [], []
    separator = None
    for file in files:
        track = root / "validation" / file.stem[4:]
        meta = yaml.safe_load((track / "metadata.yaml").read_text(encoding="utf-8"))
        events = instrumental_events(track, meta, "bass")
        mix = audio_file(track / "mix")
        first, frames, rate = excerpt_bounds(mix, seconds, file.stem)
        candidates = [a for a, b, p in events if cfg.midi_min <= p <= cfg.midi_max
                      and not 28 <= p <= 67 and (b*rate <= first or a*rate >= first + frames)]
        if not candidates:
            continue
        with sf.SoundFile(mix) as src:
            start = min(len(src) - frames, max(0, round(candidates[0]*rate) - frames//2))
            src.seek(start)
            samples = src.read(frames, dtype="float32", always_2d=True)
        if separator is None:
            separator = get_model(MODEL).eval()
        bass = separate_waveform(separator, samples, rate, device)["bass"]
        ref = [(max(a, 0.), b, p) for a, b, p in clip_events(events, start/rate, frames/rate)
               if cfg.midi_min <= p <= cfg.midi_max]
        outputs.append(from_audio(bass.mean(0).cpu().numpy(), separator.samplerate, cfg,
                                  "bass", model, device, ref))
        crops.append({"track": track.name, "start": start/rate})
        if len(crops) == 10:
            break
    return {"crops": crops, **bass_tails(outputs, cfg, threshold, decoder)}


def run(slakh, vocals, cache, checkpoint, output, retune=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["feature_version"] != FEATURE_VERSION or saved["stem"] != "shared":
        raise ValueError("Expected a matching shared model")
    cfgs = {s: Config(**c) for s, c in saved["configs"].items()}
    model = build_transcriber("pitched", saved["variant"], cfgs["guitar"].pitches).to(device)
    model.pitch_offsets = {s: c.midi_min for s, c in cfgs.items()}
    model.load_state_dict(saved["model"])
    model.eval()
    splits = {s: split_files(cache / s, cfg) for s, cfg in cfgs.items()}
    manifest = json.loads((cache / "vocals" / "manifest.json").read_text())
    evidence = manifest["vocal_evidence"]
    spec = json.loads(manifest["source"])
    report = {"variant": saved["variant"], "epoch": saved["epoch"], "test": None,
              "validation": {}, "original_panel": {}, "paired": {}}
    if retune:
        saved, report["calibration"] = calibrate(model, saved, splits, device, evidence)
    for stem, cfg in cfgs.items():
        files = sorted(splits[stem]["val"])
        outputs = predictions(model, files, device, stem=stem)
        threshold = saved["thresholds"][stem]
        decoder = saved["decoders"][stem]
        vocal = evidence if stem == "vocals" else None
        kwargs = dict(evidence=vocal, floor=saved.get("vocal_floor_db"),
                      threshold=threshold, decoder=decoder)
        report["validation"][stem] = score_stem(outputs, files, cfg, **kwargs)[1]
        panel = sorted({p.stem for p in files if p.stem.startswith("val_Track")})[:10]
        sub = [(o, p) for o, p in zip(outputs, files, strict=True)
               if p.stem in panel or p.stem.startswith("val_vocadito_")]
        if sub:
            original, paths = zip(*sub)
            report["original_panel"][stem] = score_stem(original, paths, cfg, **kwargs)[1]
        if stem == "vocals":
            continue
        if stem == "bass":
            report["bass_outside_28_67"] = bass_tails(outputs, cfg, threshold, decoder)
            if not retune:
                report["bass_stress"] = extra_bass(slakh, files, cfg, model, device,
                                                   threshold, decoder, spec["seconds"])
                print("Bass stress", report["bass_stress"], flush=True)
        demucs, oracle, info = paired(slakh, stem, files, outputs, cfg, model, device,
                                      spec["seconds"])
        for name, group in (("demucs", demucs), ("isolated", oracle)):
            info[name] = summarize(group, threshold, cfg, decoder=decoder) if group else None
            if group:
                info[name]["endings"] = endings(group, cfg, threshold, decoder)
        report["paired"][stem] = info
        print("Paired validation", stem, len(oracle), "clips, F1 Demucs / isolated",
              [info[k]["note"]["f1"] if info[k] else None for k in ("demucs", "isolated")],
              info.get("dominant_octave_votes", ""), flush=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["quiet_voice_db"] = quiet_voices(
        slakh, vocals, model, cfgs["vocals"], device, saved, splits["vocals"]["val"],
        spec.get("validation_backing_pool", 10))
    print("Quiet voice (dB, F1, blocked)", [(level, r["note"]["f1"], r["blocked"])
                                            for level, r in report["quiet_voice_db"].items()], flush=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("slakh", "vocals", "cache", "checkpoint", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--retune", action="store_true")
    run(**vars(parser.parse_args()))
