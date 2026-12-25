"""Checks and scheduling shared by the full Slakh notebook and its tests."""
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from .prepare_five import slakh_splits, vocal_split
from .slakh import track_dirs
from .stems import TARGET_STEMS, config_for_stem
from .train import should_stop, split_files
from .train_shared import training_pairs


def official_files(root: Path) -> dict[str, str]:
    """Take every ID in the official directories, without prototype fallbacks."""
    for folder in ("train", "validation", "test"):
        if not (root / folder).is_dir():
            raise FileNotFoundError(root / folder)
    tracks = track_dirs(root)
    if not tracks or len({path.name for path in tracks}) != len(tracks):
        raise ValueError("Empty Slakh root or a track occurs in multiple splits")
    labels = {"train": "train", "validation": "val", "test": "test"}
    assigned = slakh_splits(tracks, 0)
    if any(path.parent.parent != root or assigned[path] != labels[path.parent.name]
           for path in tracks):
        raise ValueError("Expected the official Slakh directories")
    return {f"{split}_{path.name}": split for path, split in assigned.items()}


def audit_cache(cache, expected, spec, batch_size=4, window_frames=256):
    """Check membership exactly. Never read test examples to compute statistics."""
    if spec["max_slakh_tracks"] != 0 or not spec.get("paired_training"):
        raise ValueError("Full combined cache required")
    caches = {s: cache / s for s in TARGET_STEMS}
    manifests, results = {}, {}
    vocal_ids = {f"{vocal_split(i)}_vocadito_{i}": vocal_split(i) for i in range(1, 41)}
    for stem, directory in caches.items():
        info = json.loads((directory / "manifest.json").read_text(encoding="utf8"))
        manifests[stem] = info
        ids = {**expected, **vocal_ids} if stem == "vocals" else expected
        if (info.get("stem") != stem or info["file_splits"] != ids or
                json.loads(info["source"]) != spec or
                info.get("input_domain") != "demucs_estimate_from_mix"):
            raise ValueError(f"Source or split mismatch for {stem}")
        cfg = config_for_stem(stem)
        groups = split_files(directory, cfg)
        evidence = info.get("vocal_evidence", {})
        if stem == "vocals" and set(evidence) != set(ids):
            raise ValueError("Missing vocal levels")
        audit = {"excluded": info["out_of_range_notes"], "counts": dict(Counter(ids.values()))}
        if stem == "bass":
            audit["range_audit"] = {s: info["range_audit"][s] for s in ("train", "val")}
        for split in ("train", "val"):
            windows = events = active = 0
            for path in groups[split]:
                with np.load(path) as archive:
                    x, y, on, ref = (archive[k] for k in ("x", "y", "onset", "events"))
                    shape = (1, cfg.n_mels) if stem == "drums" else (10, cfg.pitches)
                    if (x.ndim != 3 or x.shape[:2] != shape or not x.shape[-1]
                            or y.shape != (cfg.pitches, x.shape[-1]) or on.shape != y.shape
                            or ref.ndim != 2 or ref.shape[1] != 3
                            or not all(np.isfinite(a).all() for a in (x, y, on, ref))):
                        raise ValueError(f"Invalid cached crop: {path}")
                    if stem == "vocals":
                        row = evidence[path.stem]
                        negative = path.stem in expected
                        if (row["instrumental"] != negative or not np.isfinite(row["db"])
                                or (negative and (len(ref) or y.any() or on.any()))):
                            raise ValueError(f"Invalid vocal evidence: {path}")
                    windows += math.ceil(x.shape[-1] / window_frames)
                    events += len(ref)
                    active += int(y.any())
            if not events or not active:
                raise ValueError(f"Missing annotations for {stem} in {split}")
            audit[split] = dict(windows=windows, events=events, with_notes=active)
        if stem in ("guitar", "piano"):
            audit["isolated_train"] = len(info["isolated_train"])
        results[stem] = audit
        print(stem, audit, flush=True)
    training_pairs(manifests, caches)
    # One shuffled pass over the largest instrumental pool. Vocal windows
    # alternate positives and negatives, as in the 500-track baseline.
    steps = math.ceil(max(results[s]["train"]["windows"] for s in
                          ("guitar", "bass", "piano")) / batch_size)
    return results, steps


def verify_result(report, epochs, min_epochs, patience):
    """Reject a truncated job even when its process exited successfully."""
    rows = report["history"]
    drums = report["variant"] == "advanced"
    key = "val_note_f1" if drums else "val_macro_note_f1"
    if (report["test"] is not None or not min_epochs <= len(rows) <= epochs or not rows
            or report["patience"] != patience or report["min_epochs"] != min_epochs
            or (not drums and not report["combined"])
            or any(r["epoch"] != i or not math.isfinite(r["loss"]) or not 0 <= r[key] <= 1
                   for i, r in enumerate(rows, 1))
            or max(rows, key=lambda r: r[key])["epoch"] != report["best_epoch"]
            or report["stopped_early"] != (len(rows) < epochs)
            or (len(rows) < epochs and not should_stop(rows, patience, key, min_epochs))
            or any(should_stop(rows[:i], patience, key, min_epochs) for i in range(1, len(rows)))):
        raise ValueError(f"Invalid training report for {report['variant']}")


def matched_budget(reports):
    """Compare epoch selection scores over the same number of updates."""
    variants = ("shared_plain", "shared_gated")
    common = min(len(reports[v]["history"]) for v in variants)
    result = {"epochs": common}
    for v in variants:
        rows = reports[v]["history"][:common]
        if any(row["training_windows"] != ref["training_windows"]
               for row, ref in zip(rows, reports["shared_plain"]["history"][:common], strict=True)):
            raise ValueError("Different training mixtures in the comparison")
        best = max(rows, key=lambda row: row["val_macro_note_f1"])
        result[v] = {"best_epoch": best["epoch"], "best_f1": best["val_macro_note_f1"],
                     "last_f1": rows[-1]["val_macro_note_f1"]}
    return result
