"""Cache Demucs estimates from annotated mixtures for transcriber training."""

import argparse
import hashlib
import json
import math
import shutil
import time
from zipfile import BadZipFile
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.signal
import soundfile as sf
import torch
import yaml
from demucs.pretrained import get_model

from .eval_slakh import merge_same_pitch_overlaps, midi_events
from .features import FEATURE_VERSION
from .prepare_five import (VOCAL_SPLIT, cache_example, slakh_splits, vocadito_notes,
                           vocal_files, vocal_split)
from .separate import MODEL, separate_waveform
from .slakh import source_dir, track_dirs
from .sources import bass_crop_audit, isolated
from .stems import PITCH_RANGES, TARGET_STEMS, config_for_stem
from .vocals import relative_db


MIX_SCHEMA = 5
VOCAL_GAIN = 0.8
ACCOMPANIMENT_GAIN = 0.45


def excerpt_bounds(path: Path, seconds: float, key: str) -> tuple[int, int, int]:
    info = sf.info(path)
    frames = min(info.frames, max(1, round(seconds * info.samplerate)))
    room = max(0, info.frames - frames)
    fraction = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big") / 2**64
    return min(room, round(fraction * room)), frames, info.samplerate


def read_excerpt(path: Path, seconds: float, key: str) -> tuple[np.ndarray, int, float]:
    """Read a deterministic crop and return its exact start time."""
    start_frame, frames, rate = excerpt_bounds(path, seconds, key)
    with sf.SoundFile(path) as source:
        source.seek(start_frame)
        audio = source.read(frames, dtype="float32", always_2d=True)
        return audio, rate, start_frame / rate


def clip_events(events: list[tuple[float, float, int]], start: float,
                duration: float, *, drums: bool = False) -> list[tuple[float, float, int]]:
    """Retain negative pitched starts until the frame labels have been built."""
    stop = start + duration
    return [(first - start, min(duration, last - start), pitch)
            for first, last, pitch in events
            if last > start and first < stop and (not drums or first >= start)]


def estimated_audio(source: torch.Tensor, source_rate: int, target_rate: int) -> torch.Tensor:
    """Match the mono resampling and peak normalization used by inference."""
    signal = source.mean(dim=0).cpu().numpy().astype(np.float32)
    if source_rate != target_rate:
        divisor = math.gcd(source_rate, target_rate)
        signal = scipy.signal.resample_poly(signal, target_rate // divisor,
                                            source_rate // divisor).astype(np.float32)
    peak = float(np.max(np.abs(signal))) if len(signal) else 0.0
    if peak > 0:
        signal /= peak
    return torch.from_numpy(signal.copy())


def bass_source_status(track, metadata):
    """Distinguish a confirmed omitted render from an incomplete distribution."""
    directory = source_dir(track, metadata.get("audio_dir", "stems"))
    result = {}
    for key, row in metadata["stems"].items():
        if str(row.get("inst_class", "")).lower() != "bass":
            continue
        if row.get("is_drum", False):
            result[key] = "percussion"
        elif any((directory / f"{key}{ext}").is_file() for ext in (".wav", ".flac")):
            result[key] = "available"
        elif row.get("audio_rendered") is False:
            result[key] = "not_rendered"
        else:
            result[key] = "missing"
    return result


def instrumental_events(track: Path, metadata: dict, stem: str, *,
                        rendered_bass=False) -> list[tuple[float, float, int]]:
    notes = []
    midi_dir = source_dir(track, metadata.get("midi_dir", "MIDI"))
    audio_dir = source_dir(track, metadata.get("audio_dir", "stems"))
    status = bass_source_status(track, metadata) if rendered_bass and stem == "bass" else {}
    for source_id, item in metadata["stems"].items():
        if status.get(source_id) in ("not_rendered", "percussion"):
            continue
        selected = (item.get("is_drum", False) if stem == "drums"
                    else str(item.get("inst_class", "")).lower() == stem)
        if selected:
            midi_path = midi_dir / f"{source_id}.mid"
            if midi_path.is_file():
                notes.extend(midi_events(midi_path))
            elif (item.get("audio_rendered") or item.get("midi_saved") or
                  any((audio_dir / f"{source_id}{suffix}").is_file()
                      for suffix in (".flac", ".wav"))):
                raise FileNotFoundError(f"Missing MIDI for {stem}: {midi_path}")
    return sorted(notes) if stem == "drums" else merge_same_pitch_overlaps(notes)


def atomic_cache(audio: torch.Tensor, events: list[tuple[float, float, int]],
                 stem: str, path: Path, device: torch.device, *,
                 vocal_db: float | None = None) -> int:
    temporary = path.with_name(path.stem + ".partial.npz")
    try:
        omitted = cache_example(audio, events, stem, temporary, device, vocal_db=vocal_db)
        temporary.replace(path)
        return omitted
    finally:
        temporary.unlink(missing_ok=True)


def reuse_cache(path: Path, previous: Path | None, *, stem: str | None = None) -> bool:
    """Reuse complete NPZ files; an interrupted write is regenerated."""
    candidates = (path, previous) if previous else (path,)
    for candidate in candidates:
        if candidate is None or not candidate.is_file():
            continue
        try:
            with np.load(candidate) as archive:
                valid = {"x", "y", "onset", "events"}.issubset(archive.files)
                if valid:
                    x, y, onset, events = (archive[key] for key in ("x", "y", "onset", "events"))
                    valid = (x.ndim == 3 and y.ndim == 2 and x.shape[-1] == y.shape[-1] > 0
                             and onset.shape == y.shape and events.ndim == 2 and events.shape[1] == 3
                             and all(np.isfinite(a).all() for a in (x, y, onset, events)))
                    if stem:
                        cfg = config_for_stem(stem)
                        expected = (1, cfg.n_mels) if stem == "drums" else (10, cfg.pitches)
                        valid = valid and x.shape[:2] == expected and y.shape[0] == cfg.pitches
                    if stem == "vocals":
                        valid = (valid and "vocal_db" in archive and archive["vocal_db"].ndim == 0
                                 and np.isfinite(archive["vocal_db"].item()))
            if valid:
                if candidate != path:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(candidate, path)
                return True
        except (OSError, ValueError, EOFError, BadZipFile):
            pass
    return False


def bass_audit(counts: Counter) -> dict:
    low, high = PITCH_RANGES["bass"]
    return {"events": sum(counts.values()), "min": min(counts, default=None),
            "max": max(counts, default=None),
            "recovered": sum(n for p, n in counts.items() if low <= p <= high and not 28 <= p <= 67),
            "below": sum(n for p, n in counts.items() if p < low),
            "above": sum(n for p, n in counts.items() if p > high)}


PAIRED_STEMS = ("guitar", "piano")


def make_spec(slakh_root: Path, max_tracks: int, seconds: float, *, combined=False,
              rendered_bass=False, refine_instruments=False) -> dict:
    return {**({"paired_training": list(PAIRED_STEMS)} if combined else {}),
            **({"bass_reference": "exclude_confirmed_unrendered_v1"} if rendered_bass else {}),
            **({"instrument_ensemble": "aligned_3_v1"} if refine_instruments else {}),
            "schema": MIX_SCHEMA, "feature_version": FEATURE_VERSION,
            "pitch_ranges": {stem: list(bounds) for stem, bounds in PITCH_RANGES.items()},
            "vocal_negatives": "Slakh Demucs estimates",
            "separator": MODEL, "slakh_root": str(slakh_root.resolve()),
            "max_slakh_tracks": max_tracks, "seconds": seconds,
            "vocal_gain": VOCAL_GAIN, "accompaniment_gain": ACCOMPANIMENT_GAIN,
            "vocal_source": "Vocadito v3", "vocal_split": VOCAL_SPLIT, "shifts": 0,
            "validation_backing_pool": 10}


def compatible_spec(root: Path, spec: dict) -> bool:
    path = root / "mix_spec.json"
    if not path.is_file():
        return False
    try:
        return json.loads(path.read_text(encoding="utf-8")) == spec
    except (OSError, ValueError):
        return False


def mix_vocal(vocal_path: Path, accompaniment_path: Path,
              sample_rate: int, *, voice_db: float = 0.) -> np.ndarray:
    vocal, vocal_rate = sf.read(vocal_path, dtype="float32", always_2d=True)
    vocal = vocal.mean(axis=1)
    if vocal_rate != sample_rate:
        divisor = math.gcd(vocal_rate, sample_rate)
        vocal = scipy.signal.resample_poly(vocal, sample_rate // divisor,
                                           vocal_rate // divisor).astype(np.float32)
    accompaniment, backing_rate, _ = read_excerpt(
        accompaniment_path, len(vocal) / sample_rate, vocal_path.stem)
    if backing_rate != sample_rate:
        divisor = math.gcd(backing_rate, sample_rate)
        accompaniment = scipy.signal.resample_poly(accompaniment,
                                                   sample_rate // divisor,
                                                   backing_rate // divisor, axis=0).astype(np.float32)
    backing = np.zeros(len(vocal), dtype=np.float32)
    backing[:min(len(backing), len(accompaniment))] = accompaniment[:len(backing)].mean(axis=1)
    vocal /= max(float(np.max(np.abs(vocal))), 1e-8)
    backing /= max(float(np.max(np.abs(backing))), 1e-8)
    mixture = (VOCAL_GAIN * 10 ** (voice_db / 20)) * vocal + ACCOMPANIMENT_GAIN * backing
    mixture /= max(1.0, float(np.max(np.abs(mixture))) / 0.98)
    return np.repeat(mixture[:, None], 2, axis=1)


def cache_pair(track, metadata, stem, bounds, events, target, previous, device):
    """Cache a second input for an existing training crop, never a second example."""
    if not target.stem.startswith("train_") or stem not in PAIRED_STEMS:
        raise ValueError("Only training guitar/piano crops can be paired")
    with np.load(target) as data:
        if not len(data["events"]):
            return False
        labels = {key: data[key] for key in ("events", "onset", "y")}
    pair = target.parent / "isolated" / target.name
    prior = previous.parent / "isolated" / previous.name if previous else None
    if not reuse_cache(pair, prior, stem=stem):
        signal = isolated(track, metadata, stem, *bounds)
        if signal is None:
            return False
        mono = estimated_audio(torch.from_numpy(signal[None]), bounds[2],
                               config_for_stem(stem).sample_rate)
        atomic_cache(mono, events, stem, pair, device)
    with np.load(pair) as data:
        if data["y"].shape != labels["y"].shape:
            return False
        if not all(np.array_equal(data[key], label) for key, label in labels.items()):
            raise ValueError(f"Isolated crop differs from Demucs labels: {target}")
        x = data["x"]
        if not np.isfinite(x).all() or not x.any():
            return False
    return True


def preparation_order(splits, resume_root):
    """Check the interrupted track first. Validate every previous file as usual."""
    order = sorted(splits.items())
    if resume_root and (resume_root / "mix_status.json").is_file():
        status = json.loads((resume_root / "mix_status.json").read_text(encoding="utf8"))
        n = status.get("completed")
        if (status.get("phase") == "slakh" and status.get("total") == len(order)
                and isinstance(n, int) and 0 < n < len(order)):
            order.insert(0, order.pop(n))
            print(f"Resuming Slakh from {n}/{len(order)}, checking {order[0][0].name} first",
                  flush=True)
    return order


def prepare(slakh_root: Path, vocadito_root: Path, output: Path, max_tracks: int,
            seconds: float, resume_root: Path | None = None,
            separator=None, device: torch.device | None = None,
            max_runtime_minutes: float = 0, *, combined: bool = False,
            slakh_cache: Path | None = None, rendered_bass=False, refine_instruments=False) -> dict:
    """Build all five caches, reusing completed examples from an earlier run."""
    spec = make_spec(slakh_root, max_tracks, seconds, combined=combined,
                     rendered_bass=rendered_bass, refine_instruments=refine_instruments)
    output.mkdir(parents=True, exist_ok=True)
    spec_path = output / "mix_spec.json"
    if spec_path.exists() and not compatible_spec(output, spec):
        raise ValueError("Existing mixed cache has different inputs; choose a new output directory")
    if resume_root and not compatible_spec(resume_root, spec):
        raise ValueError("Previous mixed cache was built from different inputs")
    if slakh_cache is not None:
        # Only instrumental crops depend solely on their split-prefixed track ID.
        # Rebuild Vocadito, whose backing pool can change with the split sizes.
        if (resume_root or max_tracks != 0 or not combined or
                not compatible_spec(slakh_cache, {**spec, "max_slakh_tracks": 500})):
            raise ValueError("Expected the matching 500-track combined cache for a fresh full run")
    instrumental_cache = resume_root or slakh_cache
    temporary_spec = output / "mix_spec.partial.json"
    temporary_spec.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    temporary_spec.replace(spec_path)
    tracks = track_dirs(slakh_root)
    if not tracks:
        raise FileNotFoundError(f"No Slakh metadata.yaml found under {slakh_root}")
    splits = slakh_splits(tracks, max_tracks)
    print(f"Selected {len(splits)} Slakh tracks from {len(tracks)} candidates", flush=True)
    grouped = {split: sorted(track for track, label in splits.items() if label == split)
               for split in ("train", "val", "test")}
    audios = vocal_files(vocadito_root)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def get_separator():
        nonlocal separator
        if separator is None:
            separator = get_model(MODEL)
        separator.eval()
        return separator

    started = time.monotonic()

    def write_status(state: str, phase: str, completed: int, total: int):
        status = output / "mix_status.json"
        temporary = output / "mix_status.partial.json"
        temporary.write_text(json.dumps({"status": state, "phase": phase,
                                         "completed": completed, "total": total}, indent=2),
                             encoding="utf-8")
        temporary.replace(status)

    def time_exhausted() -> bool:
        return (max_runtime_minutes > 0 and
                (time.monotonic() - started) / 60 >= max_runtime_minutes)

    manifests = {stem: {"counts": Counter(), "file_splits": {}, "out_of_range_notes": 0}
                 for stem in TARGET_STEMS}
    vocal_evidence = {}
    bass_counts = {split: Counter() for split in grouped}
    paired = {stem: [] for stem in PAIRED_STEMS}
    bass_sources = {}

    def register_vocal(path, instrumental):
        with np.load(path) as archive:
            vocal_evidence[path.stem] = {"instrumental": instrumental,
                                         "db": float(archive["vocal_db"].item())}

    reused = 0
    order = preparation_order(splits, resume_root)
    write_status("in_progress", "slakh", 0, len(splits))
    for number, (track, split) in enumerate(order, 1):
        metadata = yaml.safe_load((track / "metadata.yaml").read_text(encoding="utf-8"))
        mix_path = next((track / f"mix{suffix}" for suffix in (".flac", ".wav")
                         if (track / f"mix{suffix}").is_file()), None)
        if mix_path is None:
            raise FileNotFoundError(f"Missing mixture in {track}")
        name = f"{split}_{track.name}"
        targets = {stem: output / stem / f"{name}.npz" for stem in TARGET_STEMS}
        previous = {stem: instrumental_cache / stem / f"{name}.npz" if instrumental_cache else None
                    for stem in targets}
        pending = [stem for stem in targets
                   if not reuse_cache(targets[stem], previous[stem], stem=stem)]
        reused += int(not pending)
        start_frame, frames, rate = excerpt_bounds(mix_path, seconds, name)
        start, duration = start_frame / rate, frames / rate
        refs_meta = {"rendered_bass": True} if rendered_bass else {}
        references = {stem: clip_events(instrumental_events(track, metadata, stem, **refs_meta), start,
                                        duration, drums=stem == "drums")
                      for stem in targets if stem != "vocals"}
        # The Demucs vocal residual on an instrumental mix is a hard negative.
        references["vocals"] = []
        bass_counts[split].update(pitch for _, _, pitch in references["bass"])
        if pending:
            excerpt, _, _ = read_excerpt(mix_path, seconds, name)
            model = get_separator()
            options = {"refine_instruments": True} if refine_instruments else {}
            estimates = separate_waveform(model, excerpt, rate, device, **options)
            for stem in pending:
                audio = estimated_audio(estimates[stem], model.samplerate,
                                        config_for_stem(stem).sample_rate)
                db = (relative_db(estimates[stem].T.cpu().numpy(), excerpt)
                      if stem == "vocals" else None)
                manifests[stem]["out_of_range_notes"] += atomic_cache(
                    audio, references[stem], stem, targets[stem], device, vocal_db=db)
        if combined and split == "train":
            bounds = (start_frame, frames, rate)
            for stem in PAIRED_STEMS:
                if cache_pair(track, metadata, stem, bounds, references[stem],
                              targets[stem], previous[stem], device):
                    paired[stem].append(name)
            if any(not 28 <= p <= 67 for _, _, p in references["bass"]):
                signal = isolated(track, metadata, "bass", *bounds)
                bass_sources[name] = bass_crop_audit(signal, rate, references["bass"])
        register_vocal(targets["vocals"], True)
        for stem, path in targets.items():
            if stem not in pending:
                with np.load(path) as archive:
                    kept = len(archive["events"])
                if stem != "drums":
                    manifests[stem]["out_of_range_notes"] += max(0, len(references[stem]) - kept)
            manifests[stem]["counts"][split] += 1
            manifests[stem]["file_splits"][name] = split
        if number % 10 == 0 or (resume_root and number <= 2):
            print(f"Separated and cached {number}/{len(splits)} Slakh mixtures, "
                  f"last={name}, reused={reused}", flush=True)
        write_status("in_progress", "slakh", number, len(splits))
        if time_exhausted():
            write_status("paused", "slakh", number, len(splits))
            return manifests
    print(f"Reused all five Demucs estimates for {reused}/{len(splits)} Slakh tracks", flush=True)
    write_status("in_progress", "vocadito", 0, len(audios))
    for number, vocal_path in enumerate(audios, 1):
        index = int(vocal_path.stem.split("_")[1])
        split = vocal_split(index)
        # Keep the four validation mixes identical to those from 100x10.
        pool = grouped[split][:spec["validation_backing_pool"]] if split == "val" else grouped[split]
        backing = pool[(index - 1) % len(pool)]
        mix_path = next((backing / f"mix{suffix}" for suffix in (".flac", ".wav")
                         if (backing / f"mix{suffix}").is_file()), None)
        if mix_path is None:
            raise FileNotFoundError(f"Missing mixture in {backing}")
        note_path = next(iter(vocadito_root.rglob(f"{vocal_path.stem}_notesA1.csv")), None)
        if note_path is None:
            raise FileNotFoundError(f"Missing A1 notes for {vocal_path}")
        name = f"{split}_{vocal_path.stem}"
        target = output / "vocals" / f"{name}.npz"
        old = resume_root / "vocals" / f"{name}.npz" if resume_root else None
        if not reuse_cache(target, old, stem="vocals"):
            model = get_separator()
            mixture = mix_vocal(vocal_path, mix_path, model.samplerate)
            estimate = separate_waveform(model, mixture, model.samplerate, device)["vocals"]
            audio = estimated_audio(estimate, model.samplerate,
                                    config_for_stem("vocals").sample_rate)
            manifests["vocals"]["out_of_range_notes"] += atomic_cache(
                audio, vocadito_notes(note_path), "vocals", target, device,
                vocal_db=relative_db(estimate.T.cpu().numpy(), mixture))
        else:
            with np.load(target) as archive:
                manifests["vocals"]["out_of_range_notes"] += max(
                    0, len(vocadito_notes(note_path)) - len(archive["events"]))
        register_vocal(target, False)
        manifests["vocals"]["counts"][split] += 1
        manifests["vocals"]["file_splits"][name] = split
        if number % 10 == 0:
            print(f"Separated and cached {number}/{len(audios)} vocal mixtures", flush=True)
        write_status("in_progress", "vocadito", number, len(audios))
        if time_exhausted():
            write_status("paused", "vocadito", number, len(audios))
            return manifests
    for stem, manifest in manifests.items():
        if any(manifest["counts"].get(split, 0) == 0 for split in ("train", "val", "test")):
            raise ValueError(f"No train/validation/test examples for {stem}")
        cfg = config_for_stem(stem)
        complete = {"config": cfg.to_dict(), "feature_version": FEATURE_VERSION,
                    "task": "drums" if stem == "drums" else "pitched", "stem": stem,
                    "counts": dict(manifest["counts"]),
                    "file_splits": manifest["file_splits"],
                    "out_of_range_notes": manifest["out_of_range_notes"],
                    "max_slakh_tracks": max_tracks,
                    "input_domain": "demucs_estimate_from_mix",
                    "separator": MODEL, "mix_seconds": seconds,
                    "source": json.dumps(spec, sort_keys=True),
                    "split": (VOCAL_SPLIT + " with matching Slakh accompaniment and negatives"
                              if stem == "vocals" else "Slakh2100-redux official split")}
        if stem == "vocals":
            complete["vocal_evidence"] = vocal_evidence
        if combined and stem in paired:
            if not paired[stem]:
                raise ValueError(f"Missing isolated training pairs for {stem}")
            complete["isolated_train"] = sorted(paired[stem])
            print(stem, "paired training excerpts", len(paired[stem]), flush=True)
        if stem == "bass":
            if combined:
                complete["training_octave_audit"] = bass_sources
            complete["range_audit"] = {split: bass_audit(counts)
                                       for split, counts in bass_counts.items()}
            print("Bass coverage", {s: complete["range_audit"][s] for s in ("train", "val")},
                  flush=True)
        target_manifest = output / stem / "manifest.json"
        temporary_manifest = target_manifest.with_name("manifest.partial.json")
        temporary_manifest.write_text(json.dumps(complete, indent=2), encoding="utf-8")
        temporary_manifest.replace(target_manifest)
        print(stem, complete["counts"], "excluded notes", complete["out_of_range_notes"])
    write_status("complete", "all", len(splits) + len(audios), len(splits) + len(audios))
    return manifests


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slakh-root", type=Path, required=True)
    parser.add_argument("--vocadito-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume-root", type=Path,
                        help="Previous output with compatible mix_spec.json and partial NPZ files")
    parser.add_argument("--slakh-cache", type=Path,
                        help="Reuse matching Slakh crops from the combined 500-track experiment")
    parser.add_argument("--max-slakh-tracks", type=int, default=100)
    parser.add_argument("--rendered-bass", action="store_true")
    parser.add_argument("--refine-instruments", action="store_true")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--combined", action="store_true",
                        help="Cache aligned isolated guitar and piano inputs on train only")
    parser.add_argument("--max-runtime-minutes", type=float, default=0,
                        help="Pause at an example boundary before the Kaggle session limit")
    args = parser.parse_args()
    if ((args.max_slakh_tracks not in (0,) and args.max_slakh_tracks < 3)
            or args.seconds <= 0 or args.max_runtime_minutes < 0):
        parser.error("Select at least three Slakh tracks and a positive crop length")
    prepare(args.slakh_root, args.vocadito_root, args.output,
            args.max_slakh_tracks, args.seconds, args.resume_root,
            max_runtime_minutes=args.max_runtime_minutes, combined=args.combined,
            slakh_cache=args.slakh_cache, rendered_bass=args.rendered_bass,
            refine_instruments=args.refine_instruments)


if __name__ == "__main__":
    main()
