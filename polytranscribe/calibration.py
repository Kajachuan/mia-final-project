"""Validation-only decoder calibration on fixed network outputs."""
import numpy as np

from .config import Config
from .metrics import decode_notes, matched_notes
from .train import predictions, THRESHOLDS
from .train_shared import score_stem
from .vocals import reject_vocals


def endings(outputs, cfg, threshold, decoder):
    """Signed end errors on one-to-one pitch/onset matches, before offset filtering."""
    errors = []
    early = late = 0
    for note, onset, _, reference in outputs:
        estimated = decode_notes(note, onset, cfg, threshold=threshold, **decoder)
        for i, j in matched_notes(estimated, reference, offset_ratio=None):
            start, end, _ = reference[i]
            error = estimated[j][1] - end
            tolerance = max(.05, .2 * (end - start))
            early += int(error < -tolerance)
            late += int(error > tolerance)
            errors.append(error * 1000)
    return {"matched_onsets": len(errors), "early": early, "late": late,
            "median_ms": float(np.median(errors)) if errors else None,
            "mean_absolute_ms": float(np.mean(np.abs(errors))) if errors else None}


def tune(outputs, files, cfg, threshold, evidence=None, floor=None, decoder=None, *,
         tune_release=False):
    """One coordinate sweep. Keep the original on ties and guard vocal sensitivity."""
    current = dict(threshold=threshold, onset_threshold=.5, min_duration=.07, fill_gap=.035)
    current.update(decoder or {})
    sweep = []

    def measure(settings):
        _, result = score_stem(outputs, files, cfg, evidence, floor, settings["threshold"],
                               {k: v for k, v in settings.items() if k != "threshold"})
        row = {**settings, "note_f1": result["note"]["f1"],
               "onset_f1": result["onset_note"]["f1"]}
        if evidence:
            row["false_notes"] = result["instrumental"]["false_notes"]
            row["singing_recall"] = result["singing_note"]["recall"]
        sweep.append(row)
        return row

    baseline = best = measure(current)
    for key, grid in (("threshold", THRESHOLDS), ("onset_threshold", (.3, .4, .6, .7)),
                      ("min_duration", (.035, .05, .09, .12)), ("fill_gap", (0., .02, .05, .07))):
        for value in grid:
            if current[key] == value:
                continue
            candidate = {**current, key: value}
            row = measure(candidate)
            if evidence and (row["false_notes"] > baseline["false_notes"] or
                             row["singing_recall"] < baseline["singing_recall"]):
                continue
            if row["note_f1"] > best["note_f1"]:
                current, best = candidate, row
    before_release = best
    if tune_release:
        # Keep all attacks fixed and require an improvement in complete notes.
        for value in (.2, .35, .5, .65, .8, .9):
            candidate = {**current, "release_threshold": value}
            row = measure(candidate)
            if row["note_f1"] > best["note_f1"]:
                current, best = candidate, row
    selected = current.pop("threshold")
    accepted = [o for o, f in zip(outputs, files, strict=True)
                if not evidence or not reject_vocals(evidence[f.stem]["db"], floor)]
    return selected, current, {
        "baseline": baseline, "before_release": before_release, "selected": best, "sweep": sweep,
        "endings_before": endings(accepted, cfg, threshold, decoder or {}),
        "endings_after": endings(accepted, cfg, selected, current)}


def calibrate(model, saved, splits, device, evidence=None):
    """Never modify the original checkpoint or use test files."""
    thresholds, decoders, reports = {}, {}, {}
    for stem, config in saved["configs"].items():
        files = splits[stem]["val"]
        if not files:
            raise ValueError(f"Missing validation examples for {stem}")
        outputs = predictions(model, files, device, stem=stem)
        thresholds[stem], decoders[stem], reports[stem] = tune(
            outputs, files, Config(**config), saved["thresholds"][stem],
            evidence if stem == "vocals" else None, saved.get("vocal_floor_db"),
            saved.get("decoders", {}).get(stem), tune_release=stem in ("guitar", "piano"))
        row = reports[stem]
        print("Decoder", stem, "before", row["baseline"], "after", row["selected"],
              "end errors", row["endings_after"], flush=True)
    return {**saved, "thresholds": thresholds, "decoders": decoders}, reports
