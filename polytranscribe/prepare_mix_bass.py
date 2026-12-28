"""Build paired Slakh windows for the second bass pilot. Never read the test split."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random
import re

import numpy as np
import soundfile as sf
import torch
import yaml
from demucs.pretrained import get_model

from .bass_verifier import INSTRUMENTS
from .data import frame_targets
from .diagnose_full import VARIANTS, inputs, read_json, write_json
from .eval_slakh import audio_file
from .features import (CLEAN_MAPS, CONTEXT_STEMS, FEATURE_VERSION, bass_views,
                       multitrack_views, pitch_features, shifted_spectrum)
from .model import MultitrackBassAdapter
from .prepare_bass_pilot import audit_sources, clipped, train_keys
from .prepare_mixtures import clip_events, estimated_audio, excerpt_bounds, instrumental_events
from .separate import MODEL, separate_waveform
from .stems import config_for_stem


SOURCE = 388183090
SECONDS = 20
LIMITS = {"train": (192, 0), "val": (96, 48)}


def high_groups(events):
    """Classify high notes by any simultaneous different bass pitch after merging unisons."""
    return ["poly" if any(q != p and a < stop and b > start for a, b, q in events) else "mono"
            for start, stop, p in events if p >= 68]


def disjoint(start, length, excluded):
    return all(start + length <= a or start >= a + n for a, n in excluded)


def propose(events, total, rate, excluded, cap, rng):
    """Pick distinct positive regions, and optionally a disjoint negative, in sample units."""
    n = SECONDS * rate
    if total < n:
        return []
    blocked = list(excluded)
    options = []
    starts = set(range(0, total-n+1, n//2)) | {total-n}
    for start in sorted(starts):
        if not disjoint(start, n, blocked):
            continue
        refs = clip_events(events, start/rate, SECONDS)
        groups = high_groups(refs)
        options.append((start, set(groups), len(groups), bool(refs)))
    rng.shuffle(options)
    selected = []
    for i in range(cap):
        target = "mono" if i % 2 == 0 else "poly"
        pool = [r for r in options if r[1] and disjoint(r[0], n, blocked)]
        if not pool:
            break
        start, *_ = max(pool, key=lambda r: (target in r[1], min(r[2], 6)))
        selected.append(("extended", start))
        blocked.append((start, n))
    control = next((s for s, g, _, busy in options if busy and not g and disjoint(s, n, blocked)), None)
    if control is not None:
        selected.append(("controls", control))
    return selected


def sample_extras(candidates, split, rng):
    """One crop per song before any repeats. Cap the contribution from dense songs."""
    rng.shuffle(candidates)
    used = Counter()
    ranked = defaultdict(list)
    for group, song, start in candidates:
        rank = used[group, song]
        ranked[group].append((rank, song, start))
        used[group, song] += 1
    result = []
    for group, count in zip(("extended", "controls"), LIMITS[split], strict=True):
        for _, song, start in sorted(ranked[group], key=lambda r: r[0])[:count]:
            result.append((group, song, start))
    return result


def schedule(previous, slakh, split):
    if split not in LIMITS:
        raise ValueError("Unsupported split")
    files = inputs(previous, slakh)["bass"]
    info = read_json(previous / "mixed_cache/bass/manifest.json")
    cfg = config_for_stem("bass")
    if any(info["config"][field] != getattr(cfg, field) for field in
           ("sample_rate", "n_fft", "n_mels", "hop_length", "midi_min", "midi_max")):
        raise ValueError("Incompatible bass cache")
    keys = sorted(k for k, value in info["file_splits"].items() if value == split)
    if any(not re.fullmatch(split + r"_Track[0-9]+", key) for key in keys):
        raise ValueError("Invalid split ID")
    primary = set(train_keys(info) if split == "train" else [p.stem for p in files])
    old = defaultdict(list)
    if split == "val":
        panels = [read_json(previous / "runs_five" / f"diagnostico_{v}.json")["bass_stress"]["crops"]
                  for v in VARIANTS]
        if len(panels[0]) != 10 or panels[0] != panels[1]:
            raise ValueError("Incompatible stress crops")
        for i, row in enumerate(panels[0]):
            key = "val_" + row["track"]
            if key not in primary:
                raise ValueError("Stress crop outside validation")
            old[key].append((i, row["start"]))
    directory = slakh / ("train" if split == "train" else "validation")
    plan, candidates = [], []
    rng = random.Random(42)
    # The complete training manifest includes tracks with no high note in their original crop.
    for index, key in enumerate(keys, 1):
        track = directory / key.split("_")[1]
        path = audio_file(track / "mix")
        start, frames, rate = excerpt_bounds(path, SECONDS, key)
        excluded = [(start, frames)]
        if key in primary:
            plan.append((key, "main", key, start))
        for i, seconds in old[key]:
            pos = round(seconds * rate)
            plan.append((f"val_stress_{i}", "stress", key, pos))
            excluded.append((pos, SECONDS*rate))
        meta = yaml.safe_load((track / "metadata.yaml").read_text(encoding="utf-8"))
        events = instrumental_events(track, meta, "bass", rendered_bass=True)
        events = [e for e in events if cfg.midi_min <= e[2] <= cfg.midi_max]
        if split == "val" or any(e[2] >= 68 for e in events):
            for group, pos in propose(events, sf.info(path).frames, rate, excluded,
                                      2 if split == "train" else 3, rng):
                candidates.append((group, key, pos))
        if index == 1 or index % 100 == 0:
            print("MIDI survey", split, index, "/", len(keys), flush=True)
    for i, (group, key, pos) in enumerate(sample_extras(candidates, split, rng)):
        plan.append((f"{split}_{group}_{i}", group, key, pos))
    return directory, plan


def align_cache(bass, mix, cfg, original):
    if abs(len(bass)-len(mix)) > 1:
        raise ValueError("Unaligned mixture")
    if original is not None:
        # Rate conversion can straddle the final STFT hop by a single sample.
        if max(len(bass), cfg.n_fft)//cfg.hop_length + 1 != original.shape[-1]:
            delta = (original.shape[-1]-1)*cfg.hop_length - len(bass)
            if delta not in (1, -cfg.hop_length):
                raise ValueError("Unaligned cache")
            bass = torch.nn.functional.pad(bass, (0, 1 if delta == 1 else -1))
            mix = torch.nn.functional.pad(mix, (0, len(bass)-len(mix)))
    return bass, mix


def views(bass, mix, cfg, device, original=None):
    """Store four aligned arrays once. Reuse the exact original input in the frozen network."""
    bass, mix = align_cache(bass, mix, cfg, original)
    a = bass_views(bass, mix, cfg, device, 0)
    b = bass_views(bass, mix, cfg, device, -12)
    if original is not None:
        if a[:10].shape != original.shape:
            raise ValueError("Unexpected native feature dimensions")
        a[:10] = original
    result = np.concatenate((a, b))
    if not np.isfinite(result).all():
        raise ValueError("Invalid acoustic maps")
    return result


def prepare_one(directory, cache, work, separator, device, row, *, instruments=False,
                observe_audio=None, multitrack=False):
    name, group, song, pos = row
    cfg = config_for_stem("bass")
    track = directory / song.split("_")[1]
    meta = yaml.safe_load((track / "metadata.yaml").read_text(encoding="utf-8"))
    with sf.SoundFile(audio_file(track / "mix")) as f:
        rate = f.samplerate
        f.seek(pos)
        audio = f.read(SECONDS*rate, dtype="float32", always_2d=True)
    if not len(audio):
        raise ValueError("Empty crop")

    def reference(reviewed):
        events = instrumental_events(track, meta, "bass", rendered_bass=reviewed)
        return [e for e in clip_events(events, pos/rate, len(audio)/rate)
                if cfg.midi_min <= e[2] <= cfg.midi_max]

    raw = reference(True)
    groups = high_groups(raw)
    if (group == "extended" and not groups) or (group == "controls" and groups):
        raise ValueError("Unexpected reference group")
    arrays = dict(events=np.asarray(clipped(raw)).reshape(-1, 3))
    native, labels = None, None
    if group == "main":
        with np.load(cache / f"{song}.npz") as data:
            native, labels = data["x"], data["events"]
        hist = np.asarray(clipped(reference(False))).reshape(-1, 3)
        if hist.shape != labels.shape or not np.allclose(hist, labels, atol=1e-5, rtol=0):
            raise ValueError(f"Historical labels differ in {song}")
        arrays["original"] = labels
    mix = estimated_audio(torch.from_numpy(audio.T.copy()), rate, cfg.sample_rate)
    if instruments or multitrack:
        sources = separate_waveform(separator, audio, rate, device, refine_instruments=True)
        for stem in (INSTRUMENTS if instruments else ()):
            other = config_for_stem(stem)
            signal = estimated_audio(sources[stem], separator.samplerate, other.sample_rate)
            np.save(work / f"{name}_{stem}.npy", pitch_features(signal, other, device))
    else:
        sources = separate_waveform(separator, audio, rate, device)
    if observe_audio is not None:
        observe_audio(audio, rate, sources, separator.samplerate)
    bass = estimated_audio(sources["bass"], separator.samplerate, cfg.sample_rate)
    if multitrack:
        bass, mix = align_cache(bass, mix, cfg, native)
        context = {s: estimated_audio(sources[s], separator.samplerate, cfg.sample_rate)
                   for s in CONTEXT_STEMS}
        x = multitrack_views(bass, mix, context, cfg, device, native)
    else:
        x = views(bass, mix, cfg, device, native)
    np.save(work / f"{name}.npy", x)
    if name.startswith("train_"):
        arrays["y"], arrays["onset"] = frame_targets(raw, x.shape[-1], cfg)
        if multitrack and groups:
            # A partial/silent source group cannot supervise the clean prediction.
            _, signal = audit_sources(track, meta, (pos, len(audio), rate))
            if signal is not None:
                clean = estimated_audio(torch.from_numpy(signal[None]), rate, cfg.sample_rate)
                target = shifted_spectrum(clean, len(bass), cfg, device, CLEAN_MAPS)
                arrays["clean"] = target[:, MultitrackBassAdapter.FIRST-cfg.midi_min:]
    paired = False
    if not multitrack and name.startswith("val_") and labels is not None and np.any(labels[:, 2] >= 68):
        _, clean = audit_sources(track, meta, (pos, len(audio), rate))
        if clean is not None and raw:
            isolated = estimated_audio(torch.from_numpy(clean[None]), rate, cfg.sample_rate)
            np.save(work / f"{name}_clean.npy", views(isolated, mix, cfg, device))
            paired = True
    np.savez(work / f"{name}.npz", **arrays)
    return dict(song=song, group=group, start=pos, frames=len(audio), rate=rate, paired=paired,
                high=len(groups), mono=groups.count("mono"), poly=groups.count("poly"),
                **({"clean_target": "clean" in arrays} if multitrack else {}))


def prepare(previous, slakh, work, output, split, instruments=False, multitrack=False):
    directory, plan = schedule(previous, slakh, split)
    work.mkdir(exist_ok=True, parents=True)
    output.mkdir(exist_ok=True, parents=True)
    print("Planned", split, Counter(row[1] for row in plan), flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    separator = get_model(MODEL).eval()
    rows = {}
    for i, item in enumerate(plan, 1):
        rows[item[0]] = prepare_one(directory, previous / "mixed_cache/bass", work,
                                    separator, device, item, instruments=instruments, multitrack=multitrack)
        if i == 1 or i % 25 == 0:
            print("Mix features", split, i, "/", len(plan), flush=True)
    groups = {row["group"] for row in rows.values()}
    summary = {}
    for group in sorted(groups):
        members = [r for r in rows.values() if r["group"] == group]
        summary[group] = dict(clips=len(members), songs=len({r["song"] for r in members}),
                              **{k: sum(r[k] for r in members) for k in ("high", "mono", "poly")})
    print("Mix data", split, summary, flush=True)
    if multitrack:
        print("Clean bass targets", split, sum(r["clean_target"] for r in rows.values()), flush=True)
    write_json(output / f"{split}.json", dict(split=split, source_version=SOURCE, test=None,
               feature_version=FEATURE_VERSION, tracks=rows, summary=summary,
               instrument_maps=list(INSTRUMENTS) if instruments else [],
               **({"multitrack": MultitrackBassAdapter.VERSION} if multitrack else {})))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "slakh", "work", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--split", choices=tuple(LIMITS), required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--instruments", action="store_true")
    mode.add_argument("--multitrack", action="store_true")
    prepare(**vars(parser.parse_args()))
