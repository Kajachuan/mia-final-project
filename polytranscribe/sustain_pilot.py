"""Fourth joint pilot. Reuse every checkpoint and tune decisions only on development."""
import argparse
import hashlib
from pathlib import Path
import random
import re

import torch

from . import unison_pilot as prior
from . import verifier_pilot as job
from . import verifier_report
from .diagnose_full import read_json, write_json
from .instrument_errors import STEMS
from .joint_training import restore_detector
from .offset_pilot import restore as offset_head
from .sustain import decode, proposals, rearticulate, sustain
from .sustain_calibration import calibrate
from .unison_calibration import assess
from .verifier_training import VARIANTS, restore


RUN = 391197731
HASHES = {
    "decisions.json": "406fc3f994ea6c66eefba395c7faf1f3e5b42a0dd5ece3adad5f9a209507b827",
    "plan.json": "4c68106f8038a849f01414600632d422e58e12d16785aca41cebd7343cd278e8",
    "tracks.csv": "0195a53e483cdadba7fa1b12d4ee23fed74ea6eb9bb9decf4e738931afd2c1e8",
}
CONTROLS = ("joint", "resolved_verified", "resolved_energy")
ARMS = (*CONTROLS, "agreement", "reattack", "sustain", "combined", "selected")
EXTRA = ("paired_refs", "paired_hits", "start_refs", "start_hits", "added", "removed",
         "extended", "long_notes", "long_correct", "long_onset", "long_early", "long_late",
         "short_notes", "short_correct", "repeat_correct")


def transfer_keys(manifests, first, second):
    used = set(first["fit"]+first["development"]+second["fit"]+second["development"])
    pool = set.intersection(*[{k for k, split in manifests[s]["file_splits"].items()
                              if split == "train" and re.fullmatch(r"train_Track[0-9]+", k)}
                             for s in STEMS])
    if len(used) != 1000 or not used <= pool or len(pool-used) < 80:
        raise ValueError("Expected 80 unused songs for the auxiliary panel")
    return sorted(random.Random(44).sample(sorted(pool-used), 80))


def check_prior(unison, songs):
    for filename, digest in HASHES.items():
        if hashlib.sha256((unison/filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected third pilot artifact {filename}")
    plan = read_json(unison/"plan.json")
    if plan["songs"] != songs or plan["verifier_run"] != prior.RUN or plan["test"] is not None:
        raise ValueError("Mismatched third pilot")
    return read_json(unison/"decisions.json")


def setup(previous, offsets, joint, verifier, unison, slakh, output, revision):
    prior.setup(previous, offsets, joint, verifier, slakh, output, revision)
    meta = read_json(output/"plan.json")
    songs = meta["songs"]
    rules = check_prior(unison, songs)
    manifests = {s: read_json(previous/"mixed_cache"/s/"manifest.json") for s in STEMS}
    songs["transfer"] = transfer_keys(manifests, read_json(joint/"plan.json")["songs"], songs)
    meta.update(unison_run=RUN, unison_sha256=HASHES, previous_decisions=rules,
                transfer_seed=44, transfer_seen_by_parent=True)
    write_json(output/"plan.json", meta)
    return {k: songs[k] for k in ("development","validation","transfer")}


def freeze(output):
    policies = {}
    for s in STEMS:
        grid = read_json(output/(s+"_grid.json"))
        if grid["stem"] != s or grid["keys"] != read_json(output/"plan.json")["songs"]["development"]:
            raise ValueError("Wrong development split or instrument")
        selected = grid["selected"]
        if selected["violations"]:
            raise ValueError("Cannot promote a failed decision")
        # Measure all three interventions even if development preferred a partial/no-op rule.
        active = selected if (selected["tail"]["fraction"] and selected["attack"]["recover"]
                              and selected["attack"]["suppress"]) else grid["diagnostic"]
        policies[s] = {k: {field: row[field] for field in ("attack", "tail", "violations")}
                       for k, row in (("selected",selected), ("ablation",active))}
    write_json(output/"decisions.json", policies)
    return policies


def predict(clip, settings, models, heads, decisions, policies):
    masks, scores = proposals(clip, settings, models, decisions)
    for name in ("reattack", "selected"):
        masks[name] = masks["agreement"].copy()
    outputs = {a: {} for a in ARMS}
    for i, s in enumerate(STEMS):
        active, selected = policies[s]["ablation"], policies[s]["selected"]
        for name, rule in (("reattack", active), ("selected", selected)):
            masks[name][:, i] = rearticulate(clip, i, masks["agreement"], scores, **rule["attack"])
        cache = {}
        for name, mask in masks.items():
            key = mask[:, i].tobytes()
            if key not in cache:
                cache[key] = decode(clip, i, mask[:, i], heads[s], settings)
            outputs[name][s] = cache[key]
        for src, dst, rule in (("agreement", "sustain", active), ("reattack", "combined", active),
                               ("selected", "selected", selected)):
            outputs[dst][s] = sustain(outputs[src][s], clip.maps[s], s, clip.info["seconds"], **rule["tail"])
    scores.update({name+"_keep": mask for name, mask in masks.items()})
    return outputs, scores


def annotate(rows, outputs, refs):
    prior.annotate(rows, outputs, refs)
    for row in rows:
        s, name = row["stem"], row["arm"]
        base = {(a,p):b for a,b,p in outputs["agreement"][s]}
        current = {(a,p):b for a,b,p in outputs[name][s]}
        row.update(added=len(current.keys()-base.keys()), removed=len(base.keys()-current.keys()),
                   extended=sum(current[k] > base[k]+1e-6 for k in current.keys() & base.keys()))
        for field in EXTRA[7:]:
            tag, metric = field.split("_")
            row[field] = row["strata"].get(tag, {}).get(metric, 0)


def finish(work, output, unison, transfer=False):
    meta = read_json(output/"plan.json")
    folder = output/"transfer" if transfer else output
    if transfer:
        folder.mkdir(exist_ok=True)
        write_json(folder/"plan.json", meta)
    selection = dict(unison_run=RUN, verifier_run=prior.RUN, panel="transfer" if transfer else "validation",
                     policies=read_json(output/"decisions.json"), training=False)
    report = verifier_report.finish(work, folder, unison, arms=ARMS, history={a:a for a in CONTROLS},
                                    selection=selection, extra_fields=EXTRA, transfer=transfer)
    metrics = prior.validation_metrics(report, folder, ARMS)
    report["checks"] = {a:dict(metrics=m, **assess(m,metrics["joint"])) for a,m in metrics.items()}
    for s in STEMS:
        arms = report["instruments"][s]["arms"]
        for src, dst in (("agreement","sustain"),("reattack","combined")):
            if arms[src]["onsets"] != arms[dst]["onsets"]:
                raise ValueError("Release adjustment changed attacks")
        for a in ARMS:
            long = arms[a]["strata"].get("long", {})
            print(s, a, "long", long.get("recall"), "early", long.get("early"),
                  "late", long.get("late"), "repeat", metrics[a][s]["repeat"], flush=True)
    write_json(folder/"summary.json", report)
    return report


@torch.no_grad()
def run(args, device):
    meta = read_json(args.output/"plan.json")
    if meta["unison_run"] != RUN or meta["training"] or meta["test"] is not None:
        raise ValueError("Expected frozen unison checkpoints")
    songs = meta["songs"]
    predictor = None
    if args.stage != "prepare":
        models = {n: restore(args.verifier, n, device, meta) for n in VARIANTS}
        decisions = meta["previous_decisions"]
        if args.stage == "calibrate":
            s = STEMS[args.shard]
            head = offset_head(args.offsets, s, device)[0]
            _, settings = restore_detector(args.joint, "joint", device)
            keys = songs["development"]
            clips = (job.development(args.work,k) for k in keys)
            grid = calibrate(clips, keys, args.shard, settings, models, decisions, head)
            write_json(args.output/(s+"_grid.json"), dict(grid, stem=s, keys=keys))
            print("GPU", args.shard, s, "admissible", grid["feasible_count"], grid["selected"], flush=True)
            return
        policies = read_json(args.output/"decisions.json")
        heads = {s: offset_head(args.offsets, s, device)[0] for s in STEMS}

        def predictor(clip, settings):
            return predict(clip, settings, models, heads, decisions, policies)

    job.process(args.previous, args.offsets, args.joint, args.slakh, args.work, args.output,
                songs, device, args.shard, args.stage != "prepare", predictor=predictor,
                development_only=True, annotate=annotate, transfer=args.stage=="transfer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "offsets", "joint", "verifier", "slakh", "work", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--stage", choices=("prepare", "calibrate", "validate", "transfer"), required=True)
    parser.add_argument("--shard", type=int, choices=(0,1), required=True)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible GPU per worker")
    print("GPU", args.shard, torch.cuda.get_device_name(0), args.stage, flush=True)
    run(args, torch.device("cuda:0"))


if __name__ == "__main__":
    main()
