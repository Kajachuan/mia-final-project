"""Slakh pilots 3 and 4: train event filters on proposals from frozen models."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import random
import re

import numpy as np
import torch
from torch.nn import functional as F

from .bass_false_positives import audit, labels
from .bass_pilot import PARENTS, acceptable, compact
from .bass_verifier import (CONTEXT_WIDTH, FIRST, INSTRUMENTS, INSTRUMENT_VERSION, VERSION,
                            Verifier, add_instruments, features, filter_notes, predict_instrument)
from .diagnose_full import VARIANTS, Frozen, bass_metrics, read_json, write_json
from .infer import decode_mix_bass
from .metrics import matched_notes
from .mix_bass import check_plan, save, stratified, summarize, tensor
from .model import MixBassAdapter, predict_in_chunks
from .prepare_mix_bass import SOURCE
from .train import atomic_torch_save


PILOT = 389077358
REVISION = "2d9a205d92b3c64e92d8012ae6358474ac82744e"
EPOCHS = 30


@dataclass
class Clip:
    events: list
    ref: list
    original: list | None
    x: torch.Tensor | None
    frames: int | None = None

    def filtered(self, scores, threshold):
        return filter_notes(self.events, scores, threshold)


def split_songs(training):
    """Keep all crops of each song together, with high and control songs in each fold."""
    songs = defaultdict(int)
    for key, row in training.items():
        if (not re.fullmatch(r"train_(Track|extended_)[0-9]+", key)
                or not re.fullmatch(r"train_Track[0-9]+", row["song"])):
            raise ValueError("Training songs only")
        songs[row["song"]] += row["high"]
    rng = random.Random(43)
    calibration = set()
    for positive in (False, True):
        pool = sorted(k for k, n in songs.items() if bool(n) == positive)
        if len(pool) < 2:
            raise ValueError("Not enough distinct train songs")
        calibration.update(rng.sample(pool, max(1, round(.2*len(pool)))))
    return {name: sorted(k for k, v in training.items() if (v["song"] in calibration) == held)
            for name, held in (("fit", False), ("calibration", True))}


def attach(parent, root, shift, arm):
    """Validate the complete parent, then take only the requested frozen proposal head."""
    variant = parent.saved["variant"]
    path = root / f"shift_{shift}" / f"{variant}.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    expected = dict(variant=variant, epoch=PARENTS[variant], parent_version=SOURCE,
                    pilot_epoch=arm["epoch"], upper_threshold=arm["cut"], acoustic_shift=shift,
                    bass_adapter=MixBassAdapter.VERSION)
    if any(saved.get(k) != v for k, v in expected.items()):
        raise ValueError("Unexpected pilot 2 proposal checkpoint")
    parent.model.bass_adapter = None
    state = saved["model"]
    for name, param in parent.model.state_dict().items():
        if not torch.equal(state[name], param.cpu()):
            raise ValueError(f"Changed parent weights: {name}")
    head = MixBassAdapter()
    head.load_state_dict({k.removeprefix("bass_adapter."): v for k, v in state.items()
                          if k.startswith("bass_adapter.")})
    parent.model.bass_adapter = head.to(parent.device).requires_grad_(False).eval()


@torch.no_grad()
def predict(parent, work, keys, *, isolated=False, shift=None, cut=None):
    result = {}
    cfg = parent.cfg("bass")
    for key in keys:
        with np.load(work / f"{key}.npz") as data:
            ref = list(map(tuple, data["events"].tolist()))
            old = list(map(tuple, data["original"].tolist())) if "original" in data else None
        maps = tensor(work, key + ("_clean" if isolated else ""), shift)
        if shift is None:
            result[key] = Clip(parent.decode("bass", maps[None]), ref, old, None)
            continue
        p, a = predict_in_chunks(parent.model, maps[None], parent.device, stem="bass")
        note, attack = p[0].numpy(), a[0].sigmoid().numpy()
        events = decode_mix_bass(note, attack, cfg, parent.saved["thresholds"]["bass"],
                                 parent.saved["decoders"]["bass"], cut)
        x = features(events, maps.numpy(), note, attack, cfg)
        result[key] = Clip(events, ref, old, x, note.shape[1])
    return result


def extend_proposals(parent, work, clips):
    """Append model outputs only. Isolated diagnostics use the same mixture companions."""
    cfg = parent.cfg("bass")
    for key, clip in clips.items():
        if not len(clip.x):
            clip.x = clip.x.new_empty((0, CONTEXT_WIDTH))
            continue
        if not clip.frames:
            raise ValueError("Expected the bass prediction frame count")
        predictions = {}
        for stem in INSTRUMENTS:
            maps = np.load(work / f"{key}_{stem}.npy")
            predictions[stem] = predict_instrument(
                parent.model, maps, parent.device, stem, parent.cfg(stem),
                parent.saved["thresholds"][stem])
        clip.x = add_instruments(clip.x, clip.events, predictions, cfg, clip.frames)


def panel(clips, scores=None, cut=None, *, historical=False):
    rows, history = {}, {}
    for key, clip in clips.items():
        events = clip.filtered(scores[key], cut) if scores is not None else clip.events
        rows[key] = dict(**bass_metrics(events, clip.ref), **stratified(events, clip.ref))
        if historical:
            history[key] = bass_metrics(events, clip.original)
    return summarize(rows, history)


def fit(clips):
    """Use actual false proposals, including those on positive crops, as hard negatives."""
    if not clips or any(not k.startswith("train_") for k in clips):
        raise ValueError("Expected train proposals")
    torch.manual_seed(43)
    x = torch.cat([c.x for c in clips.values()])
    y = torch.tensor([hit for c in clips.values() for hit in labels(c.events, c.ref)],
                     dtype=torch.float32)
    positives = int(y.sum())
    negatives = len(y)-positives
    print("Verifier fit", positives, "true and", negatives, "false proposals", flush=True)
    if not positives or not negatives or len(y) != len(x):
        raise ValueError("Verifier needs matched and unmatched training proposals")
    net = Verifier(x.size(1))
    net.center.copy_(x.mean(0))
    net.scale.copy_(x.std(0).clamp_min(.01))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.02)
    pos_weight = torch.tensor(min(20., negatives/positives))
    losses = []
    for epoch in range(EPOCHS):
        total = 0.
        for ids in torch.randperm(len(x)).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(net(x[ids]), y[ids], pos_weight=pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
            optimizer.step()
            total += loss.item()*len(ids)
        losses.append(total/len(y))
    return net.eval(), dict(positives=positives, negatives=negatives, loss=losses)


@torch.no_grad()
def score(net, clips):
    return {k: net(c.x).sigmoid().tolist() for k, c in clips.items()}


def calibrate(clips, scores):
    """Favor precision on held-out train songs. The validation set never selects a cut."""
    if not clips or any(not key.startswith("train_") for key in clips):
        raise ValueError("Calibration is restricted to train")
    grid = []
    for cut in (0., .1, .2, .3, .4, .5, .6, .7, .8, .85, .9, .925, .95, .975, .99, .995, .999):
        tp = fp = fn = controls = 0
        for key, clip in clips.items():
            keep = [e for e in clip.filtered(scores[key], cut) if e[2] >= FIRST]
            truth = [e for e in clip.ref if e[2] >= FIRST]
            matches = len(matched_notes(keep, truth))
            tp += matches
            fp += len(keep)-matches
            fn += len(truth)-matches
            if not truth:
                controls += len(keep)
        grid.append(dict(cut=cut, tp=tp, fp=fp, fn=fn, control_fp=controls,
                         f05=5*tp/max(1, 5*tp+4*fp+fn)))
    best = max(grid, key=lambda r: (r["f05"], -r["control_fp"], -r["fp"], r["cut"]))
    return best["cut"], grid


def run(previous, proposals, slakh, work, output, variant, instruments=False):
    training, groups = check_plan(output)
    metadata = {}
    for split in ("train", "val"):
        manifest = read_json(output / f"{split}.json")
        if instruments and manifest.get("instrument_maps") != list(INSTRUMENTS):
            raise ValueError("Missing instrument estimates in the preparation stage")
        rows = manifest["tracks"]
        if rows != read_json(proposals / f"{split}.json")["tracks"]:
            raise ValueError("Different excerpts from pilot 2")
        metadata.update(rows)
    prior = read_json(proposals / f"{variant}.json")
    summary = read_json(proposals / "summary.json")
    if (not summary["complete"] or summary["revision"] != REVISION or summary["test"] is not None
            or not prior["complete"] or prior["variant"] != variant or prior["test"] is not None
            or prior["parent_version"] != SOURCE or prior["parent_epoch"] != PARENTS[variant]):
        raise ValueError("Wrong pilot 2 output")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parent = Frozen.load(previous, variant, device)
    parent.model.requires_grad_(False)
    if parent.saved["epoch"] != PARENTS[variant] or "bass_adapter" in parent.saved:
        raise ValueError("Original parents required")
    selected = output / "selected" / f"{variant}.pt"
    save(parent, selected, 0)
    folds = split_songs(training)
    report = dict(variant=variant, parent_version=SOURCE, parent_epoch=PARENTS[variant],
                  proposal_version=PILOT, complete=False, test=None, folds=folds,
                  baseline={}, proposal_audit={}, proposed={}, verified={}, verified_audit={})
    report["verifier_version"] = INSTRUMENT_VERSION if instruments else VERSION
    path = output / f"{variant}.json"
    for group, keys in groups.items():
        clips = predict(parent, work, keys, isolated=group == "isolated")
        report["baseline"][group] = panel(clips, historical=group == "main")
    base = report["baseline"]["main"]
    if base["reviewed"] != prior["baseline"]["reviewed"]:
        raise ValueError("Original baseline changed")
    write_json(path, report)

    # Audit both alignments before fitting. The -12 generator is fixed in advance.
    for shift in (0, -12):
        arm = prior["arms"][str(shift)]
        attach(parent, proposals, shift, arm)
        main = predict(parent, work, groups["main"], shift=shift, cut=arm["cut"])
        raw = panel(main, historical=True)
        details = audit(main, metadata, slakh)
        assert details["fp"] == raw["reviewed"]["high"]["fp"]
        changed = [k for k, row in raw["by_track"].items()
                   if row["high"] != arm["candidate"]["by_track"][k]["high"]]
        report["proposal_audit"][str(shift)] = dict(
            **details, metrics=compact(raw), changed_counts_vs_pilot2=changed)
        print(variant, "audit", shift, details["contexts"], details["overlapping_tags"],
              "changed clips", len(changed), flush=True)
        write_json(path, report)

    arm = prior["arms"]["-12"]

    def propose(keys, isolated=False):
        return predict(parent, work, keys, isolated=isolated, shift=-12, cut=arm["cut"])

    fit_data = propose(folds["fit"])
    report["fit_audit"] = audit(fit_data, metadata, slakh)
    calibration = propose(folds["calibration"])
    if instruments:
        # Matched control: reproduce pilot 3 on identical proposals, folds and seed.
        control, report["control_fit"] = fit(fit_data)
        control_cut, report["control_calibration"] = calibrate(calibration, score(control, calibration))
        report.update(control_threshold=control_cut, without_instruments={})
        print(variant, "frozen guitar and piano predictions", flush=True)
        extend_proposals(parent, work, fit_data)
        extend_proposals(parent, work, calibration)
    net, report["fit"] = fit(fit_data)
    threshold, report["calibration"] = calibrate(calibration, score(net, calibration))
    report.update(threshold=threshold, proposal_cut=arm["cut"], proposal_shift=-12)
    print(variant, "calibrated threshold", threshold, flush=True)
    payload = dict(parent.saved, model=parent.model.state_dict(), parent_version=SOURCE,
                   pilot_epoch=arm["epoch"], proposal_version=PILOT, acoustic_shift=-12,
                   upper_threshold=arm["cut"], bass_adapter=MixBassAdapter.VERSION,
                   bass_verifier=dict(version=report["verifier_version"], state=net.state_dict(),
                                      threshold=threshold))
    candidate = output / "candidate" / f"{variant}.pt"
    candidate.parent.mkdir(exist_ok=True)
    atomic_torch_save(payload, candidate)
    write_json(path, report)
    for group, keys in groups.items():
        clips = main if group == "main" else propose(keys, group == "isolated")
        if instruments:
            report["without_instruments"][group] = panel(
                clips, score(control, clips), control_cut, historical=group == "main")
            extend_proposals(parent, work, clips)
        scores = score(net, clips)
        raw = panel(clips, historical=group == "main")
        filtered = panel(clips, scores, threshold, historical=group == "main")
        report["proposed"][group] = raw
        report["verified"][group] = filtered
        report["verified_audit"][group] = audit(clips, metadata, slakh, scores, threshold)
        if group == "main":
            ok = acceptable(filtered, base)
            report["selected"] = "verified" if ok else "baseline"
            if ok:
                atomic_torch_save(payload, selected)
        print(variant, group, "verified", filtered["reviewed"]["high"],
              "controls", filtered["negatives"], flush=True)
    report["complete"] = True
    write_json(path, report)
    print("Verifier complete", variant, report["selected"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "proposals", "slakh", "work", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--instruments", action="store_true")
    run(**vars(parser.parse_args()))
