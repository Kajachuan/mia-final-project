"""Pair cached estimates with aligned Slakh bass sources without altering the original run."""
import argparse
from collections import Counter
from pathlib import Path
import random
import re

import numpy as np
import soundfile as sf
import torch
import yaml
from demucs.pretrained import get_model

from .bass_audit import source_octaves
from .data import frame_targets
from .diagnose_full import VARIANTS, features, inputs, read_json, write_json
from .eval_slakh import audio_file
from .features import FEATURE_VERSION
from .infer import midi_events
from .prepare_mixtures import bass_source_status, clip_events, excerpt_bounds, instrumental_events
from .separate import MODEL, separate_waveform
from .slakh import source_dir
from .sources import isolated
from .stems import config_for_stem


def train_keys(manifest, size=256):
    """Use all high-register train crops and fill the pilot with random controls."""
    pool = sorted(k for k, v in manifest["file_splits"].items() if v == "train")
    if any(not re.fullmatch(r"train_Track[0-9]+", k) for k in pool):
        raise ValueError("Invalid training ID")
    audit = manifest["training_octave_audit"]
    if not set(audit).issubset(pool):
        raise ValueError("Octave audit contains a non-training track")
    upper = {k for k, row in audit.items() if any(68 <= p <= 88 for p in row["outside_pitches"])}
    controls = sorted(set(pool) - upper)
    if not upper or not controls or size <= len(upper) or size > len(pool):
        raise ValueError("Pilot needs both high-register training examples and controls")
    return sorted(upper.union(random.Random(42).sample(controls, size - len(upper))))


def audit_sources(track, meta, bounds):
    """Inspect each rendered source against its own MIDI before summing any audio."""
    start, frames, rate = bounds
    folder = source_dir(track, meta.get("midi_dir", "MIDI"))
    status = bass_source_status(track, meta)
    audit = {}
    total = np.zeros(frames, np.float32)
    complete = True
    for key, state in status.items():
        item = meta["stems"][key]
        row = audit[key] = dict(status=state, program=item.get("program_num"),
                                patch=str(item.get("plugin_name", "")))
        if state != "available":
            if state == "missing":
                complete = False
            continue
        events = clip_events(midi_events(folder / f"{key}.mid"), start/rate, frames/rate)
        signal = isolated(track, {**meta, "stems": {key: item}}, "bass", start, frames, rate)
        if signal is None:
            row["silent_or_unaligned"] = True
            if events:
                complete = False
            continue
        row["votes"] = source_octaves(signal, rate, events)
        total += signal
    return audit, total if complete and np.any(total) else None


def references(track, meta, bounds, cfg, rendered):
    start, frames, rate = bounds
    events = instrumental_events(track, meta, "bass", rendered_bass=rendered)
    return [(a, b, p) for a, b, p in clip_events(events, start/rate, frames/rate)
            if cfg.midi_min <= p <= cfg.midi_max]


def clipped(events):
    return [(max(0., a), b, p) for a, b, p in events]


def prepare_crop(track, cache_path, output, cfg, device):
    meta = yaml.safe_load((track / "metadata.yaml").read_text(encoding="utf-8"))
    bounds = excerpt_bounds(audio_file(track / "mix"), 20., cache_path.stem)
    historical = clipped(references(track, meta, bounds, cfg, False))
    with np.load(cache_path) as data:
        x, labels = data["x"], data["events"]
    if len(historical) != len(labels) or not np.allclose(
            np.asarray(historical).reshape(-1, 3), labels, atol=1e-5, rtol=0):
        raise ValueError(f"Unexpected cached reference for {track.name}")
    if x.shape[:2] != (10, cfg.pitches) or not np.isfinite(x).all():
        raise ValueError(f"Invalid features in {cache_path.name}")
    audit, clean = audit_sources(track, meta, bounds)
    raw = references(track, meta, bounds, cfg, True)
    y, onset = frame_targets(raw, x.shape[-1], cfg)
    events = clipped(raw)
    arrays = dict(x=x, y=y, onset=onset, events=np.array(events).reshape(-1, 3), original=labels)
    if clean is not None and events:
        pair = features(torch.from_numpy(clean[None]), bounds[2], cfg, device)[0].numpy()
        if pair.shape == x.shape and np.isfinite(pair).all() and pair.any():
            arrays["clean"] = pair.astype(np.float16)
    np.savez(output / cache_path.name, **arrays)
    return dict(sources=audit, paired="clean" in arrays, original=len(labels), reviewed=len(events),
                original_high=sum(p >= 68 for _, _, p in historical),
                high=sum(p >= 68 for _, _, p in events))


def prepare_stress(previous, slakh, allowed, output, cfg, device):
    crops = [read_json(previous / "runs_five" / f"diagnostico_{v}.json")["bass_stress"]["crops"]
             for v in VARIANTS]
    if len(crops[0]) != 10 or crops[0] != crops[1]:
        raise ValueError("Unpaired supplemental validation")
    separator = get_model(MODEL).eval()
    for i, crop in enumerate(crops[0]):
        if "val_" + crop["track"] not in allowed:
            raise ValueError("Supplementary crop outside validation")
        track = slakh / "validation" / crop["track"]
        meta = yaml.safe_load((track / "metadata.yaml").read_text(encoding="utf-8"))
        with sf.SoundFile(audio_file(track / "mix")) as src:
            rate = src.samplerate
            start = round(crop["start"] * rate)
            src.seek(start)
            audio = src.read(20 * rate, dtype="float32", always_2d=True)
        bass = separate_waveform(separator, audio, rate, device)["bass"]
        x = features(bass, separator.samplerate, cfg, device)[0].numpy()
        ref = clipped(references(track, meta, (start, len(audio), rate), cfg, True))
        np.savez(output / f"extra_{i}.npz", x=x.astype(np.float16),
                 events=np.array(ref).reshape(-1, 3))
    return crops[0]


def prepare(previous, slakh, work, output, split):
    if split not in ("train", "val"):
        raise ValueError("Only training and validation allowed")
    files = inputs(previous, slakh)["bass"]
    cache = previous / "mixed_cache" / "bass"
    info = read_json(cache / "manifest.json")
    cfg = config_for_stem("bass")
    if any(info["config"][field] != getattr(cfg, field) for field in
           ("sample_rate", "n_fft", "n_mels", "hop_length", "midi_min", "midi_max")):
        raise ValueError("Incompatible original bass cache")
    keys = train_keys(info) if split == "train" else [p.stem for p in files]
    directory = slakh / ("train" if split == "train" else "validation")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    work.mkdir(exist_ok=True, parents=True)
    output.mkdir(exist_ok=True, parents=True)
    tracks, votes = {}, {"regular": Counter(), "high": Counter()}
    print("Auditing individual sources", split, len(keys), flush=True)
    for i, key in enumerate(keys, 1):
        if not re.fullmatch(split + r"_Track[0-9]+", key):
            raise ValueError("Unexpected split")
        track = directory / key.split("_")[1]
        row = prepare_crop(track, cache / (key + ".npz"), work, cfg, device)
        tracks[key] = row
        for source in row["sources"].values():
            for group, counts in source.get("votes", {}).items():
                votes[group].update(counts)
        if i == 1 or i % 25 == 0:
            print("Audit", split, i, "/", len(keys), "high", dict(votes["high"]), flush=True)
    summary = {k: sum(row[k] for row in tracks.values())
               for k in ("original", "reviewed", "original_high", "high", "paired")}
    summary["high_clips"] = sum(row["high"] > 0 for row in tracks.values())
    summary["source_votes"] = votes
    print("Source audit complete", split, summary, flush=True)
    report = dict(split=split, source_version=388183090, test=None, feature_version=FEATURE_VERSION,
                  summary=summary, tracks=tracks)
    write_json(output / f"octaves_{split}.json", report)
    if split == "val":
        if (summary["original_high"], summary["high"], summary["high_clips"]) != (403, 351, 12):
            raise ValueError("Validation reference changed")
        report["stress"] = prepare_stress(previous, slakh, set(keys), work, cfg, device)
        write_json(output / "octaves_val.json", report)
    elif not any(r["high"] and r["paired"] for r in tracks.values()):
        raise ValueError("No aligned high training examples")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "slakh", "work", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    prepare(**vars(parser.parse_args()))
