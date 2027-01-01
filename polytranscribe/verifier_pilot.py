"""Second joint pilot. Only the verifier and thresholds change."""
import argparse
import hashlib
from pathlib import Path
import random
import re

from demucs.pretrained import get_model
import numpy as np
import torch
import yaml

from .audit_instruments import paired_reference
from .diagnose_full import Frozen, read_json, write_json
from .eval_slakh import audio_file
from .instrument_errors import STEMS, pedal_releases
from .joint_detector import predict
from .joint_pilot import evaluate, from_estimates, setup as previous_setup
from .joint_training import restore_detector
from .joint_verifier import Proposals, evidence, marginal, probabilities, propose, relative_energy, render
from .offset_pilot import EPOCH, PARENT, restore as offset_head
from .prepare_mixtures import read_excerpt
from .separate import MODEL, separate_waveform
from .verifier_calibration import Clip, calibrate, closest_recall, silent_windows
from .verifier_training import SEED, VARIANTS, restore, train


RUN = 390769130
DETECTOR = "4dea98747c1614f6bcbd8c78bc4bfd4e3bc045dbf0b58275b9842c9af60d885d"
ARMS = ("joint", "recalibrated", *VARIANTS)


def new_split(manifests, old):
    """Hold out every song seen by the joint and offset heads during fitting or tuning."""
    excluded = set(old["fit"]+old["development"])
    pools = [{k for k, v in manifests[s]["file_splits"].items()
              if v == "train" and re.fullmatch(r"train_Track[0-9]+", k)} for s in STEMS]
    pool = sorted(pools[0]-excluded)
    if (pools[0] != pools[1] or len(pool) < 500 or len(excluded) != 500
            or len(set(old["validation"])) != 270 or not excluded <= pools[0]):
        raise ValueError("Expected 500 new paired train songs")
    draw = random.Random(SEED).sample(pool, 500)
    return dict(fit=sorted(draw[80:]), development=sorted(draw[:80]),
                validation=old["validation"], detector_sha256=DETECTOR)


def setup(previous, offsets, joint, slakh, output, revision):
    old = previous_setup(previous, offsets, slakh, output, revision)
    for filename, digest in (
            ("joint.pt", DETECTOR),
            ("joint.json", "c4a2c1bd09f3936323233ea1e3c1078fdd22daec525caacadda12f4611765804"),
            ("tracks.csv", "3d744ae6516c9b0381fb5ac7d4ee20b789d128b40e7c895930e9a2ce66ee75a2")):
        if hashlib.sha256((joint/filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Wrong joint pilot artifact {filename}")
    report = read_json(joint/"summary.json")
    if (not report["complete"] or not report["reproduced"] or report["test"] is not None
            or read_json(joint/"plan.json")["songs"] != old
            or read_json(joint/"joint.json")["best_epoch"] != 14):
        raise ValueError("Mismatched joint pilot")
    restore_detector(joint, "joint", "cpu")
    manifests = {s: read_json(previous/"mixed_cache"/s/"manifest.json") for s in STEMS}
    plan = new_split(manifests, old)
    meta = read_json(output/"plan.json")
    meta.update(songs={k: plan[k] for k in old}, seed=SEED, detector_run=RUN,
                detector_sha256=DETECTOR, detector_epoch=14)
    write_json(output/"plan.json", meta)
    return meta["songs"]


def cache(work, key, clip, refs, dev):
    np.save(work/(key+"_features.npy"), clip.features)
    np.save(work/(key+"_targets.npy"), clip.proposal.targets(refs))
    if dev:
        arrays = {}
        for s, (level, raw, priors) in clip.maps.items():
            arrays[s+"_level"], arrays[s+"_raw"], arrays[s+"_priors"] = level, raw, np.stack(priors)
        np.savez(work/(key+".npz"), **vars(clip.proposal), **arrays)
        write_json(work/(key+".json"), dict(clip.info, refs=refs))


def development(work, key):
    if not key.startswith("train_"):
        raise ValueError("Expected development song from train")
    with np.load(work/(key+".npz"), allow_pickle=False) as z:
        proposal = Proposals(z["midi"], z["frames"], z["scores"])
        maps = {s: (z[s+"_level"], z[s+"_raw"], z[s+"_priors"]) for s in STEMS}
    return Clip(key, proposal, np.load(work/(key+"_features.npy"), allow_pickle=False),
                read_json(work/(key+".json")), maps)


@torch.no_grad()
def detect(key, audio, rate, device, parent, separator, model):
    """No MIDI, labels or isolated signals are available to either detector."""
    estimates = separate_waveform(separator, audio, rate, device, refine_instruments=True)
    x, _, raw, priors = from_estimates(parent, estimates, separator.samplerate, audio, rate, device)
    energy = relative_energy(audio, rate, estimates, separator.samplerate, x.shape[-1])
    maps = predict(model, x)
    seconds = len(audio)/rate
    proposal = propose(maps, seconds)
    features = evidence(x, maps, proposal, energy)
    inputs = {s: (maps[s][0], raw[s], priors[s]) for s in STEMS}
    return Clip(key, proposal, features, dict(seconds=seconds), inputs)


def infer(clip, models, heads, settings, cutoffs):
    """Each arm re-decodes after selection so a removed event cannot truncate a note."""
    scores = {name: marginal(probabilities(m, clip.features)) for name, m in models.items()}
    scores["joint"] = scores["recalibrated"] = clip.proposal.scores
    outputs = {}
    for name in ARMS:
        outputs[name] = {
            s: render(i, clip.proposal, scores[name], cutoffs[name][s], clip.info["seconds"],
                      clip.maps[s][0], settings[s]["release"], heads[s], *clip.maps[s][1:])
            for i, s in enumerate(STEMS)}
    return outputs, scores


def validate(clip, outputs, refs, outside, pedal):
    seconds = clip.info["seconds"]
    rows = evaluate(clip.key, outputs, seconds, refs, pedal)
    for row in rows:
        s = row["stem"]
        bins = silent_windows(refs[s], outside[s], seconds)
        row.update(outside=outside[s], silent_seconds=len(bins),
                   silent_attacks=sum(int(t) in bins for t, _, _ in outputs[row["arm"]][s]))
    return rows


def fit(work, output, plan, joint, offsets, device, shard):
    name = VARIANTS[shard]
    model = train(work, output, plan, name, device)
    heads = {s: offset_head(offsets, s, device)[0] for s in STEMS}
    _, settings = restore_detector(joint, "joint", device)
    clips = [development(work, k) for k in plan["development"]]
    print(name, "calibrating with frozen offsets", len(clips), flush=True)
    selected, sweeps = calibrate(clips, plan["development"], {name: model}, heads, settings)
    matched = {k: closest_recall(rows, selected["joint"]) for k, rows in sweeps.items()}
    write_json(output/(name+"_grid.json"), dict(selected=selected, matched_recall=matched, sweeps=sweeps))
    print(name, "development selection", selected, flush=True)


def frozen_cuts(output):
    grids = [read_json(output/(v+"_grid.json"))["selected"] for v in VARIANTS]
    cuts = {}
    for name in ARMS:
        candidates = [row[name]["cuts"] for row in grids if name in row]
        if not candidates or any(c != candidates[0] for c in candidates):
            raise ValueError("Missing or inconsistent development thresholds")
        cuts[name] = candidates[0]
    return cuts


@torch.no_grad()
def process(previous, offsets, joint, slakh, work, output, plan, device, shard, validation,
            *, predictor=None, development_only=False, annotate=None, transfer=False):
    if transfer and (not validation or predictor is None):
        raise ValueError("Transfer requires a frozen predictor")
    if validation and predictor is None:
        cuts = frozen_cuts(output)
        models = {n: restore(output, n, device, plan) for n in VARIANTS}
        heads = {s: offset_head(offsets, s, device)[0] for s in STEMS}

        def predictor(clip, settings):
            events, scores = infer(clip, models, heads, settings, cuts)
            return events, {k: scores[k] for k in ("joint", *VARIANTS)}
    parent = Frozen.load(previous, PARENT, device)
    if parent.saved["epoch"] != EPOCH or "bass_adapter" in parent.saved:
        raise ValueError("Expected original Slakh checkpoint")
    model, settings = restore_detector(joint, "joint", device)
    separator = get_model(MODEL).eval()
    train_keys = plan["development"] if development_only else plan["fit"]+plan["development"]
    keys = plan["validation"] if validation else train_keys
    part, prefix = ("validation", "val") if validation else ("train", "train")
    if transfer:
        keys = plan["transfer"]
        if set(keys).intersection(plan["fit"]+plan["development"]):
            raise ValueError("Overlapping transfer songs")
        part, prefix = "train", "train"
    keys = keys[shard::2]
    work.mkdir(parents=True, exist_ok=True)
    for idx, key in enumerate(keys, 1):
        if not re.fullmatch(prefix+r"_Track[0-9]+", key):
            raise ValueError("Wrong song split")
        track = slakh/part/key.split("_")[1]
        audio, rate, start = read_excerpt(audio_file(track/"mix"), 20., key)
        clip = detect(key, audio, rate, device, parent, separator, model)
        if validation:
            outputs, scores = predictor(clip, settings)
        meta = yaml.safe_load((track/"metadata.yaml").read_text(encoding="utf-8"))
        refs, outside = {}, {}
        seconds = clip.info["seconds"]
        for s in STEMS:
            path = previous/"mixed_cache"/s/(key+".npz")
            refs[s], _, outside[s] = paired_reference(track, meta, s, path, start, seconds, parent.cfg(s))
        if validation:
            pedal = pedal_releases(track, meta, start, seconds)
            rows = validate(clip, outputs, refs, outside, pedal)
            if annotate is not None:
                annotate(rows, outputs, refs)
            write_json(work/(key+".json"), rows)
            # Anonymous per-candidate scores for post-hoc diagnostics, never used to choose cuts.
            np.savez_compressed(work/(key+"_scores.npz"), target=clip.proposal.targets(refs), **scores)
        else:
            clip.info["outside"] = outside
            cache(work, key, clip, refs, key in plan["development"])
        if idx == 1 or idx % 10 == 0 or idx == len(keys):
            print("GPU", shard, "transfer" if transfer else part, idx, "/", len(keys),
                  key, len(clip.features), "candidates", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "offsets", "joint", "slakh", "work", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--stage", choices=("prepare", "fit", "validate"), required=True)
    parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Each process needs exactly one GPU")
    device = torch.device("cuda:0")
    print("GPU", args.shard, torch.cuda.get_device_name(0), args.stage, flush=True)
    meta = read_json(args.output/"plan.json")
    plan = dict(meta["songs"], detector_sha256=meta["detector_sha256"])
    if args.stage == "fit":
        fit(args.work, args.output, plan, args.joint, args.offsets, device, args.shard)
    else:
        process(args.previous, args.offsets, args.joint, args.slakh, args.work, args.output,
                plan, device, args.shard, args.stage == "validate")


if __name__ == "__main__":
    main()
