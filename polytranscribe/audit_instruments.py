"""Joint audit of two original Slakh models. Use only the validation recordings."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import re

from demucs.pretrained import get_model
import numpy as np
import torch
import yaml

from .bass_pilot import PARENTS
from .diagnose_full import (Frozen, VARIANTS, aggregate, features, inputs, read_json,
                            separation_score, write_json)
from .eval_slakh import audio_file
from .instrument_errors import STEMS, audit, pedal_releases, strata
from .prepare_mixtures import clip_events, instrumental_events, read_excerpt
from .separate import MODEL, separate_waveform
from .sources import isolated


SOURCE = 388183090
ARMS = ("demucs", "refined", "isolated")
FP_TYPES = ("duration", "own_duplicate_or_held", "ambiguous", "boundary",
            "other_duplicated", "other_missed", "other_only", "unexplained")
# Validation run 388730584. Check for numerical drift, never choose settings with it.
REFINED = {"shared_plain": {"guitar": (6380, 24984, 23998), "piano": (4085, 17650, 19476)},
           "shared_gated": {"guitar": (6526, 23938, 23852), "piano": (4252, 16595, 19309)}}


def paired_reference(track, meta, stem, path, start, seconds, cfg):
    events = clip_events(instrumental_events(track, meta, stem), start, seconds)
    raw = [(max(0., a), b, p) for a, b, p in events if cfg.midi_min <= p <= cfg.midi_max]
    with np.load(path, allow_pickle=False) as cached:
        ref = [(float(a), float(b), int(p)) for a, b, p in cached["events"]]
        x = torch.from_numpy(cached["x"][None]).float()
    if (x.ndim != 4 or x.shape[1:3] != (10, cfg.pitches) or not x.shape[-1]
            or len(raw) != len(ref) or not np.allclose(raw, ref, atol=1e-5, rtol=0)):
        raise ValueError(f"Cache/MIDI mismatch for {stem} in {track.name}")
    return ref, x, len(events)-len(ref)


def outcome_counts(rows):
    grouped = defaultdict(Counter)
    for tags, flags in rows:
        for tag in ["all", *tags]:
            grouped[tag].update(flags)
    return dict(grouped)


def transitions(rows, clean):
    """Each reference goes into one cell per task. Never pair predictions by position."""
    counts = Counter()
    for (_, current), (_, source) in zip(rows, clean, strict=True):
        for field in ("correct", "onset"):
            key = {(1, 1): "both", (0, 1): "clean_only", (1, 0): "estimate_only",
                   (0, 0): "neither"}[current[field], source[field]]
            counts[field + "_" + key] += 1
    return counts


def track_rows(name, refs, tags, predictions, meta):
    results = []
    for variant, arms in predictions.items():
        matched = {arm: audit(events, refs, tags) for arm, events in arms.items()}
        clean = matched["isolated"]
        for arm, channels in matched.items():
            for stem, metrics in channels.items():
                rows = metrics["references"]
                diff = (transitions(rows, clean[stem]["references"])
                        if stem in clean and arm != "isolated" else {})
                results.append(dict(track=name, variant=variant, stem=stem, arm=arm,
                    paired=stem in clean, both_paired=len(clean) == 2, **meta[stem],
                    notes=metrics["notes"], onsets=metrics["onsets"],
                    false_notes=metrics["false_notes"], false_onsets=metrics["false_onsets"],
                    strata=outcome_counts(rows), transitions=diff))
    return results


@torch.no_grad()
def analyze(slakh, paths, models, separator, device):
    key = paths["guitar"].stem
    if not re.fullmatch(r"val_Track[0-9]+", key) or any(paths[s].stem != key for s in STEMS):
        raise ValueError("Paired validation only")
    track = slakh / "validation" / key[4:]
    meta = yaml.safe_load((track / "metadata.yaml").read_text(encoding="utf-8"))
    audio, rate, start = read_excerpt(audio_file(track / "mix"), 20., key)
    seconds = len(audio) / rate
    if not seconds:
        raise ValueError("Empty crop")
    cfgs = {s: next(iter(models.values())).cfg(s) for s in STEMS}
    refs, info, tags = {}, {}, {}
    tensors = {arm: {} for arm in ARMS}
    for stem in STEMS:
        refs[stem], tensors["demucs"][stem], outside = paired_reference(
            track, meta, stem, paths[stem], start, seconds, cfgs[stem])
        info[stem] = dict(start_s=start, seconds=seconds, outside_range=outside,
                          si_sdr_demucs=None, si_sdr_refined=None, skipped=None)
    baseline, refined = separate_waveform(separator, audio, rate, device,
                                         refine_instruments=True, return_baseline=True)
    pedal = pedal_releases(track, meta, start, seconds)
    for stem, other in (("guitar", "piano"), ("piano", "guitar")):
        cfg = cfgs[stem]
        tensor = features(refined[stem], separator.samplerate, cfg, device)
        tensors["refined"][stem] = tensor
        if tensor.shape != tensors["demucs"][stem].shape:
            raise ValueError(f"Unaligned estimate {key} {stem}")
        clean = (isolated(track, meta, stem, round(start * rate), len(audio), rate)
                 if refs[stem] else None)
        if clean is None:
            info[stem]["skipped"] = "silent_or_missing" if refs[stem] else "no_reference"
        else:
            source = features(torch.from_numpy(clean[None]), rate, cfg, device)
            if source.shape == tensor.shape:
                tensors["isolated"][stem] = source
                for arm, estimates in (("demucs", baseline), ("refined", refined)):
                    info[stem]["si_sdr_"+arm] = separation_score(
                        clean, rate, estimates[stem], separator.samplerate)
            else:
                info[stem]["skipped"] = "unaligned"
                clean = None
        tags[stem] = strata(stem, refs[stem], refs[other], seconds, pedal=pedal,
                            clean=clean, rate=rate)
    # All estimated arms see only their own features. Never pass labels or clean audio to them.
    predictions = {v: {arm: {s: model.decode(s, x) for s, x in group.items()}
                       for arm, group in tensors.items()} for v, model in models.items()}
    return track_rows(track.name, refs, tags, predictions, info)


def run(previous, slakh, work, shard, workers):
    if workers not in (1, 2) or not 0 <= shard < workers:
        raise ValueError("Invalid worker")
    files = inputs(previous, slakh)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {v: Frozen.load(previous, v, device) for v in VARIANTS}
    for v, model in models.items():
        if model.saved["epoch"] != PARENTS[v] or "bass_adapter" in model.saved:
            raise ValueError("Original checkpoints required")
        if any(model.cfg(s) != models[VARIANTS[0]].cfg(s) for s in STEMS):
            raise ValueError("Different feature grids")
    separator = get_model(MODEL).eval()
    work.mkdir(exist_ok=True, parents=True)
    plan = list(range(shard, len(files["guitar"]), workers))
    for j, i in enumerate(plan, 1):
        paths = {s: files[s][i] for s in STEMS}
        rows = analyze(slakh, paths, models, separator, device)
        key = paths["guitar"].stem
        write_json(work / f"{key}.json", rows)
        if j == 1 or j % 10 == 0 or j == len(plan):
            print("Joint audit", shard, j, "/", len(plan), key, flush=True)


def totals(rows, key):
    counts = Counter()
    for row in rows:
        counts.update(row[key])
    return dict(counts)


def ratio(n, d):
    return n/d if d else None


def breakdown(rows):
    by_tag = defaultdict(Counter)
    for row in rows:
        for tag, counts in row["strata"].items():
            by_tag[tag].update(counts)
            if "missed_found_in_other" in counts:
                by_tag[tag]["missed_with_partner"] += counts["missed_onset"]
    results = {}
    for tag, c in sorted(by_tag.items()):
        n, hits = c["notes"], c["onset"]
        results[tag] = dict(notes=n, correct=c["correct"], onset=hits,
            recall=ratio(c["correct"], n), onset_recall=ratio(hits, n),
            missed_onset=c["missed_onset"], missed_with_partner=c.get("missed_with_partner"),
            missed_found_in_other=c.get("missed_found_in_other"),
            early=c["early"], late=c["late"], bad_end_rate=ratio(c["early"]+c["late"], hits),
            onset_mae_ms=ratio(c["abs_onset_ms"], hits), end_mae_ms=ratio(c["abs_end_ms"], hits))
    return results


def summarize(rows):
    scores = {m: aggregate(r[m] for r in rows) for m in ("notes", "onsets")}
    for task in ("notes", "onsets"):
        partition = totals(rows, "false_"+task)
        if sum(partition.values()) != scores[task]["fp"]:
            raise ValueError("Counts do not reconcile")
        scores["false_"+task] = {k: partition.get(k, 0) for k in FP_TYPES}
    control = [r for r in rows if r["notes"]["tp"] + r["notes"]["fn"] == 0]
    return dict(clips=len(rows), **scores, strata=breakdown(rows), transitions=totals(rows, "transitions"),
                controls=dict(clips=len(control), fp=sum(r["notes"]["fp"] for r in control)))


def write_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def flat(row):
    output = {k: v for k, v in row.items() if not isinstance(v, dict)}
    for key in ("notes", "onsets"):
        output.update({key+"_"+k: row[key][k] for k in ("tp", "fp", "fn")})
        output.update({"false_"+key+"_"+k: row["false_"+key].get(k, 0) for k in FP_TYPES})
    for k in ("correct", "onset"):
        for part in ("both", "clean_only", "estimate_only", "neither"):
            output[k+"_"+part] = row["transitions"].get(k+"_"+part, 0) if row["transitions"] else None
    all_notes = row["strata"].get("all", {})
    for field in ("early", "late", "abs_onset_ms", "abs_end_ms"):
        output[field] = all_notes.get(field, 0)
    output["missed_found_in_other"] = all_notes.get("missed_found_in_other")
    return output


def check_rows(rows, names, previous):
    if len(names) != len(set(names)) or {r["track"] for r in rows} != set(names):
        raise ValueError("Incomplete validation panel")
    keys = [(r["track"], r["variant"], r["stem"], r["arm"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate results")
    expected = set()
    for v in VARIANTS:
        for stem in STEMS:
            paired = set(previous[v]["paired"][stem]["tracks"])
            if not paired <= set(names):
                raise ValueError("Foreign source in paired panel")
            for track in names:
                for arm in ARMS:
                    if arm != "isolated" or track in paired:
                        expected.add((track, v, stem, arm))
    if set(keys) != expected:
        raise ValueError("Missing or unexpected model, source or estimate")
    for r in rows:
        if r["paired"] != (r["track"] in previous[r["variant"]]["paired"][r["stem"]]["tracks"]):
            raise ValueError("Paired reference mismatch")
        if r["both_paired"] != all(r["track"] in previous[r["variant"]]["paired"][s]["tracks"]
                                   for s in STEMS):
            raise ValueError("Joint reference mismatch")
        n = r["notes"]["tp"] + r["notes"]["fn"]
        if n != r["strata"].get("all", {}).get("notes", 0) or n != r["onsets"]["tp"] + r["onsets"]["fn"]:
            raise ValueError("Inconsistent reference counts")


def compile_report(rows, names, previous):
    check_rows(rows, names, previous)
    groups = defaultdict(list)
    for r in rows:
        for panel in ("all", "paired", "both_paired"):
            if panel == "all" and r["arm"] == "isolated":
                continue
            if panel == "all" or r[panel]:
                groups[r["variant"], r["stem"], panel, r["arm"]].append(r)
    results, strata_rows, checks = {}, [], []
    for (v, stem, panel, arm), subset in sorted(groups.items()):
        summary = summarize(subset)
        results.setdefault(v, {}).setdefault(stem, {}).setdefault(panel, {})[arm] = summary
        for tag, values in summary["strata"].items():
            strata_rows.append(dict(variant=v, stem=stem, panel=panel, arm=arm, tag=tag, **values))
        if panel == "all" or (panel == "paired" and arm != "refined"):
            if arm == "refined":
                expected = dict(zip(("tp", "fp", "fn"), REFINED[v][stem], strict=True))
            elif panel == "paired":
                expected = previous[v]["paired"][stem][arm]["note"]
            else:
                expected = previous[v]["validation"][stem]["note"]
            observed = summary["notes"]
            if expected["tp"]+expected["fn"] != observed["tp"]+observed["fn"]:
                raise ValueError("Historical note count mismatch")
            delta = {k: observed[k]-expected[k] for k in ("tp", "fp", "fn")}
            checks.append(dict(variant=v, stem=stem, arm=arm, panel=panel, **delta,
                               exact=not any(delta.values())))
    return results, strata_rows, checks


def finish(previous, slakh, work, output, revision):
    files = inputs(previous, slakh)
    historical = {v: read_json(previous / "runs_five" / f"diagnostico_{v}.json") for v in VARIANTS}
    for variant, report in historical.items():
        if report["variant"] != variant or report["epoch"] != PARENTS[variant] or report["test"] is not None:
            raise ValueError("Unexpected diagnostic history")
    names, rows = [], []
    for path in files["guitar"]:
        names.append(path.stem[4:])
        rows.extend(read_json(work / f"{path.stem}.json"))
    results, breakdowns, checks = compile_report(rows, names, historical)
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "tracks.csv", [flat(row) for row in rows])
    write_table(output / "strata.csv", breakdowns)
    write_table(output / "checks.csv", checks)
    report = dict(complete=True, source_version=SOURCE, revision=revision, test=None,
                  epochs=PARENTS, clips=len(names), models=results,
                  reproduced=all(r["exact"] for r in checks), checks=checks)
    write_json(output / "summary.json", report)
    for v in VARIANTS:
        for s in STEMS:
            r = results[v][s]
            print(v, s, "refined", r["all"]["refined"]["notes"], "FP",
                  r["all"]["refined"]["false_notes"], "paired",
                  {a: r["paired"][a]["notes"]["f1"] for a in ARMS}, flush=True)
    print("Audit complete", len(names), "historical checks", sum(c["exact"] for c in checks),
          "/", len(checks), "test", report["test"], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "slakh", "work"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    run(**vars(parser.parse_args()))
