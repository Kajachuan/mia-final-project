"""Warm-start a bass-only residual on the calibrated Slakh models."""
import argparse
from collections import Counter
from pathlib import Path
import random
import re

import numpy as np
import torch
from torch.nn import functional as F

from .diagnose_full import (Frozen, VARIANTS, aggregate, bass_metrics, read_json,
                            write_json)
from .features import FEATURE_VERSION
from .model import UpperBassAdapter
from .train import atomic_torch_save, should_stop

EPOCHS, STEPS, FRAMES, PATIENCE = 5, 200, 256, 2
LR = 1e-3
PARENTS = {"shared_plain": 9, "shared_gated": 12}


def split_keys(report, split):
    if (split not in ("train", "val") or report["split"] != split or report["test"] is not None
            or report["source_version"] != 388183090 or report["feature_version"] != FEATURE_VERSION):
        raise ValueError("Invalid pilot input")
    names = sorted(report["tracks"])
    if not names or any(not re.fullmatch(split + r"_Track[0-9]+", n) for n in names):
        raise ValueError("Wrong split in pilot")
    return names


def window_pools(work, keys, first, frames=FRAMES):
    pools = {k: [] for k in ("high", "paired_high", "controls", "ordinary")}
    for key in keys:
        if not re.fullmatch(r"train_Track[0-9]+", key):
            raise ValueError("Training examples only")
        with np.load(work / (key + ".npz")) as data:
            y = data["y"]
            paired = "clean" in data
        # Use full windows where possible, and still include the trailing frames.
        last = max(0, y.shape[1] - frames)
        starts = sorted(set(range(0, last + 1, frames)) | {last})
        for start in starts:
            target = y[:, start:start+frames]
            example = (key, start)
            if target[first:].any():
                pools["high"].append(example)
                if paired:
                    pools["paired_high"].append(example)
            else:
                pools["controls"].append(example)
                if target[:first].any():
                    pools["ordinary"].append(example)
    if not all(pools.values()):
        raise ValueError("Missing high/isolated or control training windows")
    return pools


def batches(pools, epoch, steps=STEPS):
    """One aligned pair plus two negative controls on every other batch."""
    rng = random.Random(42000 + epoch)
    for step in range(steps):
        if step % 2 == 0:
            key, start = rng.choice(pools["paired_high"])
            batch = [(key, start, "x"), (key, start, "clean")]
        else:
            batch = [(*rng.choice(pools["high"]), "x"), (*rng.choice(pools["controls"]), "x")]
        yield batch + [(*rng.choice(pools[pool]), "x") for pool in ("ordinary", "controls")]


def load_batch(work, batch, device, frames=FRAMES):
    examples = []
    for key, start, source in batch:
        if not re.fullmatch(r"train_Track[0-9]+", key):
            raise ValueError("Only training crops may enter a batch")
        with np.load(work / (key + ".npz")) as data:
            parts = [torch.from_numpy(data[k][..., start:start+frames]).float()
                     for k in (source, "y", "onset")]
        length = parts[0].shape[-1]
        if not length or any(p.shape[-1] != length for p in parts):
            raise ValueError("Unaligned paired example")
        examples.append([F.pad(p, (0, frames-length)) for p in parts] +
                        [torch.arange(frames) < length])
    return tuple(torch.stack(items).to(device) for items in zip(*examples, strict=True))


def upper_loss(note, logits, y, onset, valid, first):
    """Train only upper rows. Penalize confident false notes on both input domains."""
    y, onset = y[:, first:], onset[:, first:]
    p = note[:, first:]
    weight = 1 + 4*y + 4*(1-y)*p.detach().square()
    loss = F.binary_cross_entropy(p, y, weight=weight, reduction="none")
    loss += .25 * F.binary_cross_entropy_with_logits(
        logits[:, first:], onset, pos_weight=p.new_tensor(10.), reduction="none")
    return (loss * valid[:, None]).sum() / (valid.sum().clamp_min(1) * y.shape[1])


def evaluate(frozen, work, keys, *, stress=False, clean=False):
    panels = {"reviewed": []}
    if not stress and not clean:
        panels["historical"] = []
    negatives = Counter(clips=0, fp=0, affected=0)
    tracks = {}
    for key in keys:
        if not re.fullmatch(r"extra_[0-9]+" if stress else r"val_Track[0-9]+", key):
            raise ValueError("Unexpected validation example")
        with np.load(work / (key + ".npz")) as data:
            references = {"reviewed": data["events"]}
            if "historical" in panels:
                references["historical"] = data["original"]
            if clean and ("clean" not in data or not np.any(data["original"][:, 2] >= 68)):
                continue
            x = torch.from_numpy(data["clean" if clean else "x"][None]).float()
        predictions = frozen.decode("bass", x)
        for name, events in references.items():
            ref = [tuple(map(float, e)) for e in events]
            panels[name].append(bass_metrics(predictions, ref))
        result = panels["reviewed"][-1]
        tracks[key] = result
        high = result["high"]
        if high["tp"] + high["fn"] == 0:
            negatives.update(clips=1, fp=high["fp"], affected=int(high["fp"] > 0))
    metrics = {k: {metric: aggregate(r[metric] for r in rows)
                   for metric in ("overall", "high", "high_onset")} for k, rows in panels.items()}
    return dict(**metrics, negatives=dict(negatives), by_track=tracks)


def compact(report):
    return {k: v for k, v in report.items() if k != "by_track"}


def acceptable(candidate, baseline):
    """Require a real high-note gain without trading away full-panel accuracy."""
    return (candidate["reviewed"]["high"]["tp"] > baseline["reviewed"]["high"]["tp"]
            and candidate["reviewed"]["high"]["f1"] > baseline["reviewed"]["high"]["f1"]
            and candidate["negatives"]["fp"] <= baseline["negatives"]["fp"]
            and all(candidate[k]["overall"]["f1"] >= baseline[k]["overall"]["f1"]
                    for k in ("reviewed", "historical")))


def attach(frozen):
    frozen.model.requires_grad_(False).eval()
    adapter = UpperBassAdapter().to(frozen.device)
    frozen.model.bass_adapter = adapter
    return adapter


def fit_epoch(frozen, work, pools, optimizer, first, epoch, steps=STEPS):
    frozen.model.eval()
    adapter = frozen.model.bass_adapter
    adapter.train()
    total = 0.
    for step, batch in enumerate(batches(pools, epoch, steps), 1):
        x, y, onset, valid = load_batch(work, batch, frozen.device)
        optimizer.zero_grad(set_to_none=True)
        note, logits = frozen.model(x, stem="bass")
        loss = upper_loss(note, logits, y, onset, valid, first)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        total += float(loss.detach())
        if step == 1 or step % 50 == 0:
            print(frozen.saved["variant"], "pilot epoch", epoch, "step", step, "/", steps,
                  "loss", round(total/step, 6), flush=True)
    adapter.eval()
    return total / steps


def save_model(frozen, path, epoch):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(frozen.saved, model=frozen.model.state_dict(), pilot_epoch=epoch,
                   parent_version=388183090)
    if epoch:
        payload["bass_adapter"] = UpperBassAdapter.VERSION
    atomic_torch_save(payload, path)


def train(previous, work, output, variant):
    train_info, val_info = [read_json(output / f"octaves_{k}.json") for k in ("train", "val")]
    training, validation = split_keys(train_info, "train"), split_keys(val_info, "val")
    if (len(training) != 256 or len(validation) != 270 or len(val_info["stress"]) != 10
            or {key.split("_")[1] for key in training} & {key.split("_")[1] for key in validation}):
        raise ValueError("Pilot split mismatch")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frozen = Frozen.load(previous, variant, device)
    if frozen.saved["epoch"] != PARENTS[variant]:
        raise ValueError("Incorrect source checkpoint")
    torch.manual_seed(42)
    first = UpperBassAdapter.FIRST - frozen.cfg("bass").midi_min
    pools = window_pools(work, training, first)
    counts = {k: len(v) for k, v in pools.items()}
    print(variant, "training windows", counts, "validation", len(validation), flush=True)
    base = evaluate(frozen, work, validation)
    stress = [f"extra_{i}" for i in range(10)]
    extra = evaluate(frozen, work, stress, stress=True)
    clean = evaluate(frozen, work, validation, clean=True)
    if (base["negatives"]["clips"] != 258
            or base["reviewed"]["high"]["fn"] + base["reviewed"]["high"]["tp"] != 351
            or base["historical"]["high"]["fn"] + base["historical"]["high"]["tp"] != 403
            or extra["reviewed"]["high"]["fn"] + extra["reviewed"]["high"]["tp"] != 101):
        raise ValueError("Unexpected validation counts")
    print(variant, "baseline", compact(base), flush=True)
    selected = output / "selected" / f"{variant}.pt"
    candidate = output / "candidate" / f"{variant}.pt"
    save_model(frozen, selected, 0)
    adapter = attach(frozen)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=LR)
    report = dict(variant=variant, parent_version=388183090, parent_epoch=frozen.saved["epoch"],
                  baseline=base, baseline_stress=extra, baseline_isolated=clean, test=None,
                  windows=counts, steps=STEPS, lr=LR, patience=PATIENCE, max_epochs=EPOCHS,
                  history=[], selected_epoch=0, selected=base, complete=False)
    best_score, selected_score = -1., 0.
    for epoch in range(1, EPOCHS+1):
        loss = fit_epoch(frozen, work, pools, optimizer, first, epoch, steps=STEPS)
        scores = evaluate(frozen, work, validation)
        score = scores["reviewed"]["high"]["f1"]
        passed = acceptable(scores, base)
        row = dict(epoch=epoch, loss=loss, high_f1=score, passes=passed, **compact(scores))
        report["history"].append(row)
        print(variant, "pilot", epoch, "TP/FP", scores["reviewed"]["high"],
              "total", scores["reviewed"]["overall"]["f1"], "controls", scores["negatives"],
              "passes", passed, flush=True)
        if score > best_score:
            best_score = score
            report.update(candidate_epoch=epoch, candidate=scores)
            save_model(frozen, candidate, epoch)
        if passed and score > selected_score:
            selected_score = score
            report.update(selected_epoch=epoch, selected=scores)
            save_model(frozen, selected, epoch)
        write_json(output / f"{variant}.json", report)
        if should_stop(report["history"], PATIENCE, "high_f1", min_epochs=3):
            break
    # Supplemental and isolated scores never participate in model selection.
    for name, path in (("candidate", candidate), ("selected", selected)):
        if report[name + "_epoch"] == 0:
            report[name + "_stress"], report[name + "_isolated"] = extra, clean
            continue
        state = torch.load(path, map_location="cpu", weights_only=True)
        frozen.model.load_state_dict(state["model"])
        report[name + "_stress"] = evaluate(frozen, work, stress, stress=True)
        report[name + "_isolated"] = evaluate(frozen, work, validation, clean=True)
    report["complete"] = True
    write_json(output / f"{variant}.json", report)
    print("Pilot finished", variant, "candidate", report["candidate_epoch"],
          "selected", report["selected_epoch"], "test", report["test"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("previous", "work", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    train(**vars(parser.parse_args()))
