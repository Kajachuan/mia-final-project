"""Paired, validation-only checks on the two frozen full Slakh checkpoints."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
import yaml
from demucs.pretrained import get_model

from .bass_audit import activation_counts, energy_audit, energy_summary
from .config import Config
from .eval_slakh import audio_file
from .features import FEATURE_VERSION, pitch_features
from .infer import merge_upper_bass
from .metrics import decode_notes, f1, note_scores
from .model import build_transcriber, predict_in_chunks
from .prepare_five import vocal_files, vocal_split
from .prepare_mixtures import (bass_source_status, clip_events, estimated_audio, excerpt_bounds,
                               instrumental_events, mix_vocal, read_excerpt)
from .separate import MODEL, half_speed_bass, separate_waveform
from .sources import isolated
from .train import read_cache
from .vocals import reject_vocals, relative_db


LEVELS = (0, -6, -12, -18)
VARIANTS = ("shared_plain", "shared_gated")
BASS_ARMS = ("baseline", "half_speed", "guarded")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def validation_files(cache, stem):
    info = read_json(cache / stem / "manifest.json")
    if info["feature_version"] != FEATURE_VERSION or info["stem"] != stem:
        raise ValueError(f"Incompatible cache for {stem}")
    names = sorted(k for k, v in info["file_splits"].items() if v == "val")
    if any(not key.startswith("val_") or Path(key).name != key for key in names):
        raise ValueError("Unexpected validation identifier")
    return [cache / stem / (key + ".npz") for key in names]


def inputs(previous, slakh):
    state = read_json(previous / "estado.json")
    cache = previous / "mixed_cache"
    spec = read_json(cache / "mix_spec.json")
    if (not state["complete"] or state["test"] is not None or spec["max_slakh_tracks"] != 0
            or spec["seconds"] != 20 or spec["separator"] != MODEL or spec["shifts"] != 0
            or spec.get("instrument_ensemble") or spec.get("bass_reference")
            or read_json(cache / "mix_status.json")["status"] != "complete"):
        raise ValueError("Expected the complete baseline Slakh run")
    files = {s: validation_files(cache, s) for s in ("bass", "guitar", "piano", "vocals")}
    ids = [p.stem for p in files["bass"]]
    actual = sorted("val_" + p.name for p in (slakh / "validation").glob("Track[0-9]*")
                    if p.name[5:].isdigit())
    singing = sorted(f"val_vocadito_{i}" for i in range(1, 41) if vocal_split(i) == "val")
    if len(ids) != 270 or ids != actual:
        raise ValueError("Slakh validation split mismatch")
    for stem, paths in files.items():
        if [p.stem for p in paths] != sorted(ids + (singing if stem == "vocals" else [])):
            raise ValueError(f"Unpaired validation files for {stem}")
    return files


@dataclass
class Frozen:
    saved: dict
    model: torch.nn.Module
    device: torch.device

    @classmethod
    def load(cls, previous, variant, device):
        path = previous / "runs_five" / f"{variant}.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        report = read_json(path.with_suffix(".json"))
        if (saved["feature_version"] != FEATURE_VERSION or saved["stem"] != "shared"
                or saved["variant"] != variant or saved["epoch"] != report["best_epoch"]
                or saved["thresholds"] != report["thresholds"] or not report["combined"]
                or saved["decoders"] != report["decoders"] or report["test"] is not None):
            raise ValueError(f"Expected calibrated checkpoint for {variant}")
        cfg = Config(**saved["configs"]["guitar"])
        model = build_transcriber("pitched", variant, cfg.pitches)
        model.pitch_offsets = {s: c["midi_min"] for s, c in saved["configs"].items()}
        model.load_state_dict(saved.pop("model"))
        print("Loaded", variant, "epoch", saved["epoch"], path, flush=True)
        return cls(saved, model.eval().to(device), device)

    def cfg(self, stem):
        return Config(**self.saved["configs"][stem])

    def predict(self, stem, x):
        cfg = self.cfg(stem)
        note, onset = predict_in_chunks(self.model, x, self.device, stem=stem)
        probs, attacks = note[0].numpy(), onset[0].sigmoid().numpy()
        events = decode_notes(probs, attacks, cfg, threshold=self.saved["thresholds"][stem],
                              **self.saved["decoders"][stem])
        return events, probs, attacks

    def decode(self, stem, x):
        return self.predict(stem, x)[0]


def features(signal, rate, cfg, device):
    mono = estimated_audio(signal, rate, cfg.sample_rate)
    return torch.from_numpy(pitch_features(mono, cfg, device)[None]).float()


def counts(predicted, reference, *, onsets=False):
    score = note_scores(predicted, reference, offset_ratio=None if onsets else .2)
    return {k: score[k] for k in ("tp", "fp", "fn")}


def aggregate(rows):
    totals = Counter()
    for row in rows:
        totals.update(row)
    tp, fp, fn = (totals[k] for k in ("tp", "fp", "fn"))
    prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return dict(tp=tp, fp=fp, fn=fn, precision=prec, recall=rec, f1=f1(prec, rec))


def bass_metrics(pred, ref):
    high = [e for e in pred if e[2] >= 68]
    truth = [e for e in ref if e[2] >= 68]
    return dict(overall=counts(pred, ref), high=counts(high, truth),
                high_onset=counts(high, truth, onsets=True))


def bass_summary(rows, arms=BASS_ARMS):
    return {arm: {metric: aggregate(r[arm][metric] for r in rows)
                  for metric in ("overall", "high", "high_onset")}
            for arm in arms}


def bass_comparison(model, x, alternate):
    base, native_probs, _ = model.predict("bass", x)
    candidates, alt_probs, attacks = model.predict("bass", alternate)
    cfg = model.cfg("bass")
    decoder = model.saved["decoders"]["bass"]
    # The unfiltered arm replaces only the upper register, never the lower notes.
    raw = sorted([e for e in base if e[2] < 68] + [e for e in candidates if e[2] >= 68])
    guarded = merge_upper_bass(base, candidates, attacks, cfg, decoder.get("onset_threshold", .5))
    return (dict(baseline=base, half_speed=raw, guarded=guarded),
            dict(baseline=native_probs, half_speed=alt_probs))


def score_bass_arms(predictions, ref):
    return {k: bass_metrics(events, ref) for k, events in predictions.items()}


def bass_reference(track, start, frames, rate, cfg, cached):
    meta = yaml.safe_load((track / "metadata.yaml").read_text(encoding="utf-8"))
    sources = bass_source_status(track, meta)

    def clipped(rendered):
        full = instrumental_events(track, meta, "bass", rendered_bass=rendered)
        return [(max(0., a), b, p) for a, b, p in clip_events(full, start/rate, frames/rate)
                if cfg.midi_min <= p <= cfg.midi_max]

    historical = clipped(False)
    if len(historical) != len(cached) or not np.allclose(historical, cached, rtol=0, atol=1e-5):
        raise ValueError(f"Bass reference mismatch in {track.name}")
    excluded = ("percussion", "not_rendered")
    reviewed = clipped(True) if any(s in excluded for s in sources.values()) else cached
    valid = {k: row for k, row in meta["stems"].items()
             if sources.get(k) not in excluded}
    high = any(p >= 68 for _, _, p in historical)
    signal = isolated(track, {**meta, "stems": valid}, "bass", start, frames, rate) if high else None
    audit = dict(sources=sources, isolated_available=signal is not None if high else None,
                 original_notes=len(historical), reviewed_notes=len(reviewed),
                 original_high=sum(p >= 68 for _, _, p in historical),
                 reviewed_high=sum(p >= 68 for _, _, p in reviewed))
    return reviewed, signal, audit


def bass_panel(slakh, paths, models, device, separator):
    rows = {k: [] for k in models}
    audit = {}
    energy = []
    first = next(iter(models.values()))
    cfg = first.cfg("bass")
    for i, path in enumerate(paths, 1):
        x, _, _, labels = read_cache(path)
        ref = [tuple(map(float, e)) for e in labels]
        name = path.stem[4:]
        track = slakh / "validation" / name
        bounds = excerpt_bounds(audio_file(track / "mix"), 20., path.stem)
        reviewed, signal, audit[name] = bass_reference(track, *bounds, cfg, ref)
        audio, rate, _ = read_excerpt(audio_file(track / "mix"), 20., path.stem)
        restored = half_speed_bass(separator, audio, rate, device)
        alternate = features(restored, separator.samplerate, cfg, device)
        if signal is not None and audit[name]["reviewed_high"]:
            native = separate_waveform(separator, audio, rate, device)["bass"]
            measurements = energy_audit(reviewed, signal, rate, native, restored,
                                        separator.samplerate)
            audit[name]["levels"] = energy_summary(measurements)
            energy.extend(measurements)
        clean = (features(torch.from_numpy(signal[None]), bounds[2], cfg, device)
                 if signal is not None else None)
        for variant, model in models.items():
            estimates, probs = bass_comparison(model, torch.from_numpy(x[None]), alternate)
            row = dict(track=name, **score_bass_arms(estimates, ref))
            if reviewed is not ref:
                row["reviewed"] = score_bass_arms(estimates, reviewed)
            if clean is not None:
                oracle, probs["isolated"], _ = model.predict("bass", clean)
                row["isolated"] = dict(baseline=bass_metrics(oracle, reviewed))
            row["activation"] = {
                arm: activation_counts(reviewed, p, cfg, model.saved["thresholds"]["bass"],
                                       model.saved["decoders"]["bass"]) for arm, p in probs.items()}
            rows[variant].append(row)
        if i == 1 or i % 10 == 0:
            print("Bass", i, "/", len(paths), "high clips",
                  sum(v["original_high"] > 0 for v in audit.values()), flush=True)
    results = {}
    for key, records in rows.items():
        paired = [r for r in records if "isolated" in r]
        negatives = [r.get("reviewed", r) for r in records if not audit[r["track"]]["reviewed_high"]]
        activation = {}
        for arm in ("baseline", "half_speed", "isolated"):
            counts_by_arm = Counter()
            for row in records:
                counts_by_arm.update(row["activation"].get(arm, {}))
            activation[arm] = dict(counts_by_arm)
        results[key] = dict(original_reference=bass_summary(records),
                            reviewed_reference=bass_summary([r.get("reviewed", r) for r in records]),
                            paired_estimated=bass_summary([r.get("reviewed", r) for r in paired]),
                            paired_isolated=bass_summary([r["isolated"] for r in paired], ("baseline",)),
                            negative_clips=len(negatives), activation=activation,
                            negative_fp={a: sum(r[a]["high"]["fp"] for r in negatives)
                                         for a in BASS_ARMS},
                            paired_clips=len(paired), by_track=records)
        print("Bass MIDI >=68 reviewed", key, {a: b["high"] for a, b in
              results[key]["reviewed_reference"].items()}, "negative FP", results[key]["negative_fp"],
              "activation", activation, flush=True)
    print("Bass levels relative to isolated source", energy_summary(energy), flush=True)
    return dict(clips=len(paths), source_audit=audit, levels=energy_summary(energy), results=results)


def bass_stress(previous, slakh, paths, models, device, separator):
    """Replay exactly the supplementary crops chosen before this comparison."""
    crops = [read_json(previous / "runs_five" / f"diagnostico_{key}.json")["bass_stress"]["crops"]
             for key in models]
    allowed = {p.stem[4:] for p in paths}
    if len(crops[0]) != 10 or any(c != crops[0] for c in crops):
        raise ValueError("Stress crops differ between the full checkpoints")
    cfg = next(iter(models.values())).cfg("bass")
    rows = {key: [] for key in models}
    reviewed_rows = {key: [] for key in models}
    for crop in crops[0]:
        if crop["track"] not in allowed:
            raise ValueError("Stress example outside validation")
        track = slakh / "validation" / crop["track"]
        meta = yaml.safe_load((track / "metadata.yaml").read_text(encoding="utf-8"))
        with sf.SoundFile(audio_file(track / "mix")) as source:
            rate = source.samplerate
            start = round(crop["start"] * rate)
            source.seek(start)
            audio = source.read(20 * rate, dtype="float32", always_2d=True)
        def reference(rendered):
            events = instrumental_events(track, meta, "bass", rendered_bass=rendered)
            return [(max(0., a), b, p) for a, b, p in clip_events(events, start/rate, len(audio)/rate)
                    if cfg.midi_min <= p <= cfg.midi_max]
        ref, reviewed = reference(False), reference(True)
        estimate = separate_waveform(separator, audio, rate, device)["bass"]
        x = features(estimate, separator.samplerate, cfg, device)
        restored = half_speed_bass(separator, audio, rate, device)
        alternate = features(restored, separator.samplerate, cfg, device)
        for key, model in models.items():
            estimates, _ = bass_comparison(model, x, alternate)
            rows[key].append(score_bass_arms(estimates, ref))
            reviewed_rows[key].append(score_bass_arms(estimates, reviewed))
    return dict(crops=crops[0], results={k: bass_summary(v) for k, v in rows.items()},
                reviewed_results={k: bass_summary(v) for k, v in reviewed_rows.items()})


def vocal_design(paths, val_tracks, backgrounds=8):
    """Keep the original backing as a control, add disjoint validation mixtures."""
    voices = sorted((p for p in paths if vocal_split(int(p.stem.split("_")[1])) == "val"),
                    key=lambda p: p.stem)
    tracks = sorted(val_tracks)
    pool = tracks[10:]
    n = len(voices) * backgrounds
    if len(voices) != 4 or backgrounds < 1 or n > len(pool) or len(set(tracks)) != len(tracks):
        raise ValueError("Insufficient distinct validation accompaniments or voices")
    # Uniform coverage across the remaining validation split.
    selected = [pool[i * len(pool) // n] for i in range(n)]
    for i, voice in enumerate(voices):
        index = int(voice.stem.split("_")[1])
        backings = [tracks[(index - 1) % 10], *selected[i::len(voices)]]
        for j, track in enumerate(backings):
            for db in LEVELS:
                yield voice, track, db, "original" if j == 0 else "expanded"


def vocal_panel(slakh, vocals, paths, models, device, separator):
    tracks = [p.stem[4:] for p in paths if p.stem.startswith("val_Track")]
    cfg = next(iter(models.values())).cfg("vocals")
    rows = {k: [] for k in models}
    refs = {}
    negatives = {k: Counter() for k in models}
    for path in paths:
        with np.load(path) as data:
            if path.stem.startswith("val_vocadito_"):
                refs[path.stem[4:]] = [tuple(map(float, e)) for e in data["events"]]
                continue
            if len(data["events"]):
                raise ValueError("Instrumental clip contains vocal references")
            x = torch.from_numpy(data["x"][None]).float()
            db = float(data["vocal_db"].item())
        for key, model in models.items():
            blocked = reject_vocals(db, model.saved["vocal_floor_db"])
            before = len(model.decode("vocals", x))
            negatives[key].update(dict(before=before, false_notes=0 if blocked else before,
                                       minutes=(x.shape[-1] - 1) * cfg.frame_seconds / 60))
    print("Instrumental controls", len(tracks), dict(negatives), flush=True)
    design = list(vocal_design(vocal_files(vocals), tracks))
    for i, (voice, name, level, panel) in enumerate(design, 1):
        backing = audio_file(slakh / "validation" / name / "mix")
        mix = mix_vocal(voice, backing, separator.samplerate, voice_db=level)
        estimate = separate_waveform(separator, mix, separator.samplerate, device)["vocals"]
        db = relative_db(estimate.T.cpu().numpy(), mix)
        x = features(estimate, separator.samplerate, cfg, device)
        for variant, model in models.items():
            blocked = reject_vocals(db, model.saved["vocal_floor_db"])
            notes = model.decode("vocals", x)
            ref = refs[voice.stem]
            rows[variant].append(dict(voice=voice.stem, backing=name, panel=panel,
                                      gain_db=level, relative_db=db, blocked=bool(blocked),
                                      before=counts(notes, ref), after=counts([] if blocked else notes, ref)))
        if i == 1 or i % 16 == 0:
            print("Voice", i, "/", len(design), flush=True)
    results = {}
    for key, records in rows.items():
        neg = negatives[key]
        neg["false_notes_per_minute"] = neg["false_notes"] / neg["minutes"]
        result = dict(instrumental=dict(neg, clips=len(tracks)), by_mix=records)
        for panel in ("original", "expanded"):
            result[panel] = {}
            for db in LEVELS:
                group = [r for r in records if r["panel"] == panel and r["gain_db"] == db]
                result[panel][str(db)] = dict(
                    mixes=len(group), blocked=sum(r["blocked"] for r in group),
                    before=aggregate(r["before"] for r in group),
                    after=aggregate(r["after"] for r in group))
        results[key] = result
        print("Expanded vocals", key, {k: round(v["after"]["f1"], 5)
                                         for k, v in result["expanded"].items()}, flush=True)
    return dict(unique_recordings=len(refs), mixes=len(design), results=results)


def separation_score(ref, rate, estimate, sample_rate):
    """SI-SDR on aligned mono waveforms before any transcription normalization."""
    divisor = math.gcd(rate, sample_rate)
    ref = np.asarray(ref, dtype=np.float64)
    if rate != sample_rate:
        ref = resample_poly(ref, sample_rate // divisor, rate // divisor)
    signal = estimate.mean(0).detach().cpu().numpy().astype(np.float64)
    if abs(len(ref) - len(signal)) > 1:
        raise ValueError("Unaligned source and estimate")
    frames = min(len(ref), len(signal))
    ref = ref[:frames] - ref[:frames].mean()
    signal = signal[:frames] - signal[:frames].mean()
    energy = np.dot(ref, ref)
    if energy < 1e-12:
        return None
    projection = np.dot(signal, ref) / energy * ref
    residual = signal - projection
    return float(10 * np.log10((np.dot(projection, projection) + 1e-12) /
                               (np.dot(residual, residual) + 1e-12)))


def instrument_panel(slakh, files, models, device, separator):
    stems = ("guitar", "piano")
    records = {s: [] for s in stems}
    for i, paths in enumerate(zip(*(files[s] for s in stems), strict=True), 1):
        name = paths[0].stem[4:]
        track = slakh / "validation" / name
        meta = yaml.safe_load((track / "metadata.yaml").read_text(encoding="utf-8"))
        audio, rate, start = read_excerpt(audio_file(track / "mix"), 20., paths[0].stem)
        baseline, refined = separate_waveform(separator, audio, rate, device,
                                               refine_instruments=True, return_baseline=True)
        for stem, path in zip(stems, paths, strict=True):
            cfg = next(iter(models.values())).cfg(stem)
            with np.load(path) as data:
                ref = [tuple(map(float, e)) for e in data["events"]]
            original = isolated(track, meta, stem, round(start * rate), len(audio), rate)
            row = dict(track=name, reference_notes=len(ref), si_sdr={}, notes={})
            for arm, estimates in (("baseline", baseline), ("refined", refined)):
                estimate = estimates[stem]
                if original is not None and ref:
                    row["si_sdr"][arm] = separation_score(original, rate, estimate,
                                                           separator.samplerate)
                x = features(estimate, separator.samplerate, cfg, device)
                row["notes"][arm] = {k: counts(m.decode(stem, x), ref) for k, m in models.items()}
            records[stem].append(row)
        if i == 1 or i % 10 == 0:
            print("Guitar and piano", i, "/", len(files["guitar"]), flush=True)
    results = {}
    for stem, rows in records.items():
        valid = [r["si_sdr"] for r in rows if r["si_sdr"].get("baseline") is not None
                 and r["si_sdr"].get("refined") is not None]
        if not valid:
            raise ValueError(f"No paired source available for {stem}")
        scores = {arm: {k: aggregate(r["notes"][arm][k] for r in rows) for k in models}
                  for arm in ("baseline", "refined")}
        sdr = {arm: float(np.median([v[arm] for v in valid])) for arm in scores}
        sdr["median_paired_delta"] = float(np.median([v["refined"] - v["baseline"] for v in valid]))
        results[stem] = dict(clips=len(rows), paired=len(valid), si_sdr_db=sdr,
                             scores=scores, by_track=rows)
        print(stem, "paired SI-SDR", sdr, "F1", {a: {k: v["f1"] for k, v in d.items()}
                                                 for a, d in scores.items()}, flush=True)
    return results


def run(previous, slakh, vocals, output, job):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files = inputs(previous, slakh)
    output.mkdir(parents=True, exist_ok=True)
    models = {k: Frozen.load(previous, k, device) for k in VARIANTS}
    if models["shared_plain"].saved["configs"] != models["shared_gated"].saved["configs"]:
        raise ValueError("The two models need the same input configuration")
    header = dict(test=None, source=str(previous),
                  epochs={k: m.saved["epoch"] for k, m in models.items()})
    print("Validation only", job, header, flush=True)
    if job == "bass_voice":
        separator = get_model(MODEL).eval()
        bass = bass_panel(slakh, files["bass"], models, device, separator)
        write_json(output / "bass.json", {**header, **bass})
        stress = bass_stress(previous, slakh, files["bass"], models, device, separator)
        write_json(output / "bass_stress.json", {**header, **stress})
        voice = vocal_panel(slakh, vocals, files["vocals"], models, device, separator)
        write_json(output / "vocals.json", {**header, **voice})
    elif job == "instruments":
        scores = instrument_panel(slakh, files, models, device, get_model(MODEL).eval())
        write_json(output / "instruments.json", {**header, **scores})
    else:
        raise ValueError(job)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("previous", "slakh", "vocals", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--job", choices=("bass_voice", "instruments"), required=True)
    run(**vars(parser.parse_args()))
