"""Pilot 5. Train the multitrack upper register on top of the two original Slakh encoders."""
import argparse
from pathlib import Path
import random
import re

import numpy as np
import torch
from torch.nn import functional as F

from .bass_pilot import PARENTS, acceptable
from .diagnose_full import Frozen, VARIANTS, aggregate, bass_metrics, counts, write_json
from .features import CLEAN_MAPS
from .infer import attack_peaks, decode_multitrack, decode_upper
from .mix_bass import (EPOCHS, STEPS, WINDOW, batch_keys, check_plan, pools, save,
                       stratified, summarize)
from .model import MultitrackBassAdapter, predict_in_chunks
from .prepare_mix_bass import SOURCE
from .train import atomic_torch_save, should_stop
from .train_bass_verifier import split_songs


CUTS = [(level, peak) for level in (.25, .45, .65, .85) for peak in (.2, .4, .6, .8, .95)]
FIRST = MultitrackBassAdapter.FIRST


def maps(work, key, cfg, start=0, length=None):
    x = np.load(work / f"{key}.npy", mmap_mode="r")
    if x.ndim != 3 or x.shape[:2] != (10 + MultitrackBassAdapter.CHANNELS, cfg.pitches):
        raise ValueError("Wrong multitrack cache")
    return torch.from_numpy(x[..., start:None if length is None else start+length].copy()).float()


def batch(work, windows, cfg, device):
    rows = []
    first = FIRST - cfg.midi_min
    for key, start in windows:
        if not re.fullmatch(r"train_(Track|extended_)[0-9]+", key) or start < 0:
            raise ValueError("Training crops only")
        x = maps(work, key, cfg, start, WINDOW)
        n = x.size(-1)
        shape = (cfg.pitches-first, n)
        with np.load(work / f"{key}.npz") as data:
            y, onset = [torch.from_numpy(data[k][first:, start:start+n]).float()
                        for k in ("y", "onset")]
            available = "clean" in data
            clean = (torch.from_numpy(data["clean"][..., start:start+n]).float()
                     if available else torch.zeros(len(CLEAN_MAPS), *shape))
        if (not n or y.shape != shape or onset.shape != shape
                or clean.shape != (len(CLEAN_MAPS), *shape)):
            raise ValueError("Unaligned targets")
        valid = torch.arange(WINDOW) < n
        rows.append([F.pad(t, (0, WINDOW-n)) for t in (x, y, onset, clean)]
                    + [valid, valid & available])
    return [torch.stack(items).to(device) for items in zip(*rows, strict=True)]


def losses(outputs, y, onset, clean, valid, supervised):
    level, attack, spectrum = outputs

    def masked(values, mask):
        weights = mask[:, None].expand_as(values)
        return (values * weights).sum() / weights.sum().clamp_min(1)

    def detector(logits, target, positive_weight):
        # Emphasize confident mistakes without backpropagating through the weights.
        prob = logits.detach().sigmoid()
        weights = target * positive_weight + (1-target) * (1 + 6*prob.square())
        return masked(F.binary_cross_entropy_with_logits(
            logits, target, weight=weights, reduction="none"), valid)

    reconstruction = F.smooth_l1_loss(spectrum, clean, reduction="none").mean(1)
    return (detector(level, y, 16.), detector(attack, onset, 96.),
            masked(reconstruction * (1 + 4*y), supervised))


def fit_epoch(parent, work, by_song, optimizer, epoch):
    model = parent.model.eval()
    adapter = model.bass_adapter.train()
    cfg = parent.cfg("bass")
    rng = random.Random(42000 + epoch)
    total = np.zeros(3)
    for step in range(1, STEPS+1):
        x, *targets = batch(work, batch_keys(by_song, rng), cfg, parent.device)
        with torch.no_grad():
            hidden, _, _ = model.encode_pitch(x[:, :10], "bass")
        optimizer.zero_grad(set_to_none=True)
        outputs = adapter.upper(hidden, x[:, 10:], cfg.midi_min)
        activity, attack, clean = losses(outputs, *targets)
        (activity + attack + .15*clean).backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        total += [float(v.detach()) for v in (activity, attack, clean)]
        if step == 1 or step % 100 == 0:
            print(parent.saved["variant"], "epoch", epoch, "step", step,
                  "activity attack clean", (total/step).round(6), flush=True)
    adapter.eval()
    return dict(zip(("activity", "attack", "clean"), (total/STEPS).tolist(), strict=True))


def predict(parent, x):
    note, attack = predict_in_chunks(parent.model, x[None], parent.device, stem="bass")
    return note[0].numpy(), attack[0].sigmoid().numpy()


def calibrate(parent, work, keys):
    """Song-held-out training subset only. Penalize false alarms on ordinary clips twice."""
    cfg = parent.cfg("bass")
    first = FIRST - cfg.midi_min
    totals = {pair: [] for pair in CUTS}
    negatives = dict.fromkeys(CUTS, 0)
    for key in keys:
        if not re.fullmatch(r"train_(Track|extended_)[0-9]+", key):
            raise ValueError("Calibration is limited to training songs")
        with np.load(work / f"{key}.npz") as data:
            truth = [tuple(e) for e in data["events"].tolist() if e[2] >= FIRST]
        p, a = predict(parent, maps(work, key, cfg))
        for pair in CUTS:
            events = decode_upper(p[first:], a[first:], cfg, *pair)
            totals[pair].append(counts(events, truth))
            if not truth:
                negatives[pair] += len(events)
    scores = []
    for pair, results in totals.items():
        high = aggregate(results)
        tp = high["tp"]
        score = 5*tp / max(1, 5*tp + high["fn"] + 4*(high["fp"] + negatives[pair]))
        scores.append(dict(cuts=list(pair), score=score, high=high, negative_fp=negatives[pair]))
    return max(scores, key=lambda s: (s["score"], -s["negative_fp"], -s["high"]["fp"],
                                      s["cuts"][1])), scores


def evaluate(parent, work, keys, main, cuts=None):
    cfg = parent.cfg("bass")
    first = FIRST - cfg.midi_min
    rows, history = {}, {}
    for key in keys:
        if not re.fullmatch(r"val_(Track|stress_|extended_|controls_)[0-9]+", key):
            raise ValueError("Validation only")
        with np.load(work / f"{key}.npz") as data:
            ref = [tuple(e) for e in data["events"].tolist()]
            if main:
                original = [tuple(e) for e in data["original"].tolist()]
        x = maps(work, key, cfg)
        if cuts is None:
            events, _, attack = parent.predict("bass", x[None, :10])
        else:
            level, attack = predict(parent, x)
            events = decode_multitrack(level, attack, cfg, parent.saved["thresholds"]["bass"],
                                       parent.saved["decoders"]["bass"], *cuts)
        row = rows[key] = dict(**bass_metrics(events, ref), **stratified(events, ref))
        # Count raw peaks even when they fail the activity/duration filters.
        truth = [e for e in ref if e[2] >= FIRST]
        for label, threshold in (("attack_05", .5), ("attack_calibrated", cuts[1] if cuts else .5)):
            peaks = [(j*cfg.frame_seconds, (j+1)*cfg.frame_seconds, i+FIRST)
                     for i, track in enumerate(attack[first:]) for j in attack_peaks(track, threshold)]
            row[label] = counts(peaks, truth, onsets=True)
        if main:
            history[key] = bass_metrics(events, original)
    panel = summarize(rows, history)
    for label in ("attack_05", "attack_calibrated"):
        panel[label] = aggregate(r[label] for r in rows.values())
    return panel


def save_candidate(parent, path, epoch, cuts):
    path.parent.mkdir(exist_ok=True, parents=True)
    payload = dict(parent.saved, model=parent.model.state_dict(), parent_version=SOURCE,
                   pilot_epoch=epoch, bass_adapter=MultitrackBassAdapter.VERSION,
                   acoustic_shift=-12, upper_threshold=cuts[0], upper_attack_threshold=cuts[1])
    atomic_torch_save(payload, path)


def passes(candidate, baseline):
    high = candidate["main"]["reviewed"]["high"]
    return (acceptable(candidate["main"], baseline["main"])
            and high["recall"] >= .10 and high["f1"] >= .10
            and candidate["controls"]["negatives"]["fp"] <= baseline["controls"]["negatives"]["fp"]
            and candidate["extended"]["reviewed"]["high"]["f1"]
            > baseline["extended"]["reviewed"]["high"]["f1"])


def train(previous, work, output, variant):
    training, panels = check_plan(output, multitrack=True)
    folds = split_songs(training)
    fit = {k: training[k] for k in folds["fit"]}
    supervised = sum(r["clean_target"] for r in fit.values())
    if not supervised:
        raise ValueError("No aligned clean bass in fitting songs")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parent = Frozen.load(previous, variant, device)
    if parent.saved["epoch"] != PARENTS[variant] or "bass_adapter" in parent.saved:
        raise ValueError("Expected the original Slakh checkpoint")
    parent.model.requires_grad_(False).eval()
    by_song = pools(work, fit, FIRST-parent.cfg("bass").midi_min)
    print(variant, "fit", len(fit), "clean", supervised, "calibration",
          len(folds["calibration"]), "pools", {k: len(v) for k, v in by_song.items()}, flush=True)
    path = output / f"{variant}.json"
    selected = output / "selected" / f"{variant}.pt"
    candidate = output / "candidate" / f"{variant}.pt"
    save(parent, selected, 0)
    report = dict(variant=variant, parent_version=SOURCE, parent_epoch=PARENTS[variant],
                  clean_targets=supervised, folds=folds, history=[], complete=False, test=None,
                  selected_epoch=0)
    torch.manual_seed(42)
    adapter = parent.model.bass_adapter = MultitrackBassAdapter().to(device)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=.001)
    for epoch in range(1, EPOCHS+1):
        loss = fit_epoch(parent, work, by_song, optimizer, epoch)
        best, sweep = calibrate(parent, work, folds["calibration"])
        if not report["history"] or best["score"] > report["best"]["score"]:
            report.update(best=best, candidate_epoch=epoch)
            save_candidate(parent, candidate, epoch, best["cuts"])
        report["history"].append(dict(epoch=epoch, loss=loss, score=best["score"], sweep=sweep))
        print(variant, epoch, "training calibration", best, flush=True)
        write_json(path, report)
        if should_stop(report["history"], 2, "score", min_epochs=3):
            break
    # Freeze epoch and thresholds before the first validation forward pass.
    parent.model.load_state_dict(torch.load(candidate, map_location="cpu", weights_only=True)["model"])
    cuts = report["best"]["cuts"]
    for arm in ("candidate", "baseline"):
        parent.model.bass_adapter = adapter if arm == "candidate" else None
        result = report[arm] = {}
        for group, keys in panels.items():
            result[group] = evaluate(parent, work, keys, group == "main",
                                     cuts if arm == "candidate" else None)
            print(variant, arm, group, "high", result[group]["reviewed"]["high"],
                  "controls", result[group]["negatives"], flush=True)
        write_json(path, report)
    base = report["baseline"]["main"]
    if (base["negatives"]["clips"] != 258 or base["reviewed"]["high"]["fn"] != 351
            or base["historical"]["high"]["fn"] != 403
            or report["baseline"]["controls"]["negatives"]["clips"] != len(panels["controls"])
            or report["baseline"]["extended"]["negatives"]["clips"]):
        raise ValueError("Unexpected references or original checkpoint")
    if passes(report["candidate"], report["baseline"]):
        parent.model.bass_adapter = adapter
        report["selected_epoch"] = report["candidate_epoch"]
        save_candidate(parent, selected, report["selected_epoch"], cuts)
    report["complete"] = True
    write_json(path, report)
    print("Multitrack pilot complete", variant, "selected epoch", report["selected_epoch"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "work", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    train(**vars(parser.parse_args()))
