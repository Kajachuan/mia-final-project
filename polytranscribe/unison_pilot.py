"""Third joint pilot: frozen checkpoints, development-only decision calibration."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from . import verifier_pilot as previous_job
from . import verifier_report
from .diagnose_full import read_json, write_json
from .instrument_errors import STEMS
from .joint_training import restore_detector
from .joint_verifier import marginal, probabilities
from .metrics import matched_notes
from .offset_pilot import restore as offset_head
from .unison_calibration import assess, calibrate, pair_indices
from .unison_decision import anchors, decide, render_mask
from .verifier_training import VARIANTS, restore


RUN = 391173628
HASHES = {
    "verified.pt": "fa28f94e09b83bbe12ed740a10ff459822573fe6d0b30c4d67c8582c3232238c",
    "energy.pt": "b1263f966add471f00bef7973f78be0cb3d1bb627fbd544a6721301382c2f021",
    "plan.json": "7bec5544d6b3e40883ad5f77de19b856e5d0a5901554a0bc5bd9f04a2f66e3a8",
    "summary.json": "ba11f6d10c715ae8395b718e466b813a9d54957457a00aeabb21d67aa7181f64",
    "tracks.csv": "23d91a3bfd9f137a4670abfc15a66981128680fb78892db1f0e36dd43476647a",
}
CONTROLS = ("joint", *VARIANTS)
ARMS = (*CONTROLS, *("gate_"+n for n in VARIANTS), *("resolved_"+n for n in VARIANTS))


def check_weights(verifier, songs):
    for filename, digest in HASHES.items():
        if hashlib.sha256((verifier/filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected verifier artifact {filename}")
    old = read_json(verifier/"plan.json")
    summary = read_json(verifier/"summary.json")
    if (old["songs"] != songs or old["detector_sha256"] != previous_job.DETECTOR
            or not summary["complete"] or not summary["reproduced"] or summary["test"] is not None):
        raise ValueError("Mismatched verifier split or detector")
    for name in VARIANTS:
        restore(verifier, name, "cpu", old)
    return {n: summary["cuts"][n] for n in CONTROLS}


def setup(previous, offsets, joint, verifier, slakh, output, revision):
    songs = previous_job.setup(previous, offsets, joint, slakh, output, revision)
    cuts = check_weights(verifier, songs)
    meta = read_json(output/"plan.json")
    meta.update(verifier_run=RUN, verifier_sha256=HASHES, cuts=cuts, training=False)
    write_json(output/"plan.json", meta)
    return {k: songs[k] for k in ("development", "validation")}


def freeze(output):
    grids = {n: read_json(output/(n+"_grid.json")) for n in VARIANTS}
    if grids["verified"]["baseline"] != grids["energy"]["baseline"]:
        raise ValueError("Inconsistent development controls on the two devices")
    selection = {n: g["selected"] for n, g in grids.items()}
    write_json(output/"decisions.json", selection)
    return selection


def predict(clip, settings, models, heads, cuts, decisions):
    context = anchors(clip.proposal, settings)
    masks = {"joint": context[0]}
    scores = dict(joint=clip.proposal.scores, frames=clip.proposal.frames, midi=clip.proposal.midi)
    for name in VARIANTS:
        p = probabilities(models[name], clip.features)
        scores[name+"_classes"] = p
        scores[name] = marginal(p)
        thresholds = np.array([cuts[name][s] for s in STEMS], dtype=np.float32)
        masks[name] = (clip.proposal.frames >= 0) & (scores[name] >= thresholds)
        rule = decisions[name]["rule"]
        for prefix, policy in (("gate_", dict(rule, repeat=0.)), ("resolved_", rule)):
            key = prefix+name
            masks[key] = decide(clip.proposal, p, context, policy)
            scores[key] = masks[key]
    cache = {}
    return {n: render_mask(clip, masks[n], heads, settings, cache) for n in ARMS}, scores


def annotate(rows, outputs, refs):
    pairs = pair_indices(refs)
    for arm, events in outputs.items():
        g, p = [dict(matched_notes(events[s], refs[s], offset_ratio=None)) for s in STEMS]
        shared = sum(i in g and j in p for i, j in pairs)
        for row in rows:
            if row["arm"] == arm:
                r = refs[row["stem"]]
                hits = g if row["stem"] == "guitar" else p
                row.update(paired_refs=len(pairs), paired_hits=shared,
                           start_refs=sum(a == 0 for a, _, _ in r),
                           start_hits=sum(r[i][0] == 0 for i in hits))


def validation_metrics(report, output, arms=ARMS):
    with (output/"tracks.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    metrics = {}
    for name in arms:
        panel = [r for r in rows if r["arm"] == name and r["stem"] == "guitar"]
        shared = sum(int(r["paired_hits"]) for r in panel)/sum(int(r["paired_refs"]) for r in panel)
        metrics[name] = {}
        for s in STEMS:
            m = report["instruments"][s]["arms"][name]
            metrics[name][s] = dict(
                note_f1=m["notes"]["f1"], onset_f1=m["onsets"]["f1"], recall=m["onsets"]["recall"],
                unison=m["strata"]["unison"]["onset_recall"], repeat=m["strata"]["repeat"]["onset_recall"],
                shared=shared, duplicate=m["duplicate_per_100"]/100 if m["duplicate_per_100"] is not None else None,
                duplicates=m["false_onsets"]["other_duplicated"], silent_per_min=m["silent_fp_min"])
    return metrics


def finish(work, output, verifier):
    choices = read_json(output/"decisions.json")
    selection = dict(verifier_run=RUN, cuts=read_json(output/"plan.json")["cuts"],
                     decisions=choices, development_feasible={n: choices[n]["feasible"] for n in VARIANTS})
    report = verifier_report.finish(
        work, output, verifier, arms=ARMS, history={a: a for a in CONTROLS}, selection=selection,
        extra_fields=("paired_refs", "paired_hits", "start_refs", "start_hits"))
    metrics = validation_metrics(report, output)
    report["validation"] = {a: dict(metrics=m, **assess(m, metrics["joint"])) for a, m in metrics.items()}
    report["eligible"] = {n: report["reproduced"] and choices[n]["feasible"] and
                          report["validation"]["resolved_"+n]["feasible"] for n in VARIANTS}
    write_json(output/"summary.json", report)
    return report


@torch.no_grad()
def run(args, device):
    meta = read_json(args.output/"plan.json")
    if meta["verifier_run"] != RUN or meta["training"] or meta["test"] is not None:
        raise ValueError("Expected frozen verifier pilot")
    songs = meta["songs"]
    predictor = None
    if args.stage != "prepare":
        heads = {s: offset_head(args.offsets, s, device)[0] for s in STEMS}
        if args.stage == "calibrate":
            name = VARIANTS[args.shard]
            model = restore(args.verifier, name, device, meta)
            _, settings = restore_detector(args.joint, "joint", device)
            keys = songs["development"]
            clips = (previous_job.development(args.work, k) for k in keys)
            print("GPU", args.shard, name, "frozen verifier", len(keys), flush=True)
            grid = calibrate(clips, keys, model, heads, settings, meta["cuts"][name])
            write_json(args.output/(name+"_grid.json"), grid)
            print(name, "admissible", grid["feasible_count"], "selected", grid["selected"], flush=True)
            return
        decisions = read_json(args.output/"decisions.json")
        models = {n: restore(args.verifier, n, device, meta) for n in VARIANTS}

        def predictor(clip, settings):
            return predict(clip, settings, models, heads, meta["cuts"], decisions)

    previous_job.process(args.previous, args.offsets, args.joint, args.slakh, args.work, args.output,
                         songs, device, args.shard, args.stage == "validate", predictor=predictor,
                         development_only=True, annotate=annotate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "offsets", "joint", "verifier", "slakh", "work", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--stage", choices=("prepare", "calibrate", "validate"), required=True)
    parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible GPU per worker")
    print("GPU", args.shard, torch.cuda.get_device_name(0), args.stage, flush=True)
    run(args, torch.device("cuda:0"))


if __name__ == "__main__":
    main()
