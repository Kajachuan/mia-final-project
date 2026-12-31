"""Prepare and evaluate paired joint detectors from a single Slakh mix."""
import argparse
import hashlib
from pathlib import Path
import re

from demucs.pretrained import get_model
import numpy as np
import torch
import yaml

from .audit_instruments import outcome_counts, paired_reference
from .diagnose_full import Frozen, features, read_json, write_json
from .eval_slakh import audio_file
from .features import CLEAN_MAPS
from .instrument_errors import STEMS, audit, pedal_releases, strata
from .joint_detector import GRID, align, detect, pack
from .joint_training import VARIANTS, restore_detector, train
from .offset_pilot import EPOCH, PARENT, SOURCE, make_plan, restore
from .offsets import candidates, learned
from .prepare_mixtures import read_excerpt
from .separate import MODEL, separate_waveform
from .sources import isolated
from .stems import config_for_stem


OFFSET_RUN = 390711579
WEIGHTS = {
    "guitar": "0f8059fc879ebbf29d6131a13f4b68f11a31811014f48cfbcd6485a7cfd6d93e",
    "piano": "2053511ab414c34e84dd64e96d928692d8189dec4c3520da9a13b9a5da341b82",
}


def check_offsets(offsets, plan):
    meta = read_json(offsets / "plan.json")
    if (meta["songs"] != plan or meta["parent"] != PARENT or meta["source"] != SOURCE
            or meta["epoch"] != EPOCH or meta["test"] is not None
            or meta["revision"] != "a1915e8a2a206e741bb9c5aad61d8658e41c77ae"):
        raise ValueError("Wrong offset pilot or song plan")
    for stem in STEMS:
        digest = hashlib.sha256((offsets / (stem+".pt")).read_bytes()).hexdigest()
        if digest != WEIGHTS[stem]:
            raise ValueError(f"Wrong offset weights for {stem}")
        restore(offsets, stem, "cpu")


def setup(previous, offsets, slakh, output, revision):
    plan = make_plan(previous, slakh, output, revision)
    check_offsets(offsets, plan)
    info = read_json(output / "plan.json")
    write_json(output / "plan.json", dict(info, offset_run=OFFSET_RUN, offset_weights=WEIGHTS))
    return plan


def training_targets(previous, key, track, meta, refs, start, frames, rate, n, device):
    if not re.fullmatch(r"train_Track[0-9]+", key):
        raise ValueError("Clean targets are limited to training")
    clean, available, labels = [], [], []
    for s in STEMS:
        with np.load(previous / "mixed_cache" / s / (key+".npz"), allow_pickle=False) as f:
            # Cached binary attacks distinguish held notes at the left boundary.
            labels.append(align(s, np.stack([f["y"], f["onset"]])))
        signal = isolated(track, meta, s, round(start*rate), frames, rate) if refs[s] else None
        available.append(signal is not None)
        if signal is None:
            target = np.zeros((len(CLEAN_MAPS), GRID.pitches, n), dtype=np.float16)
        else:
            x = features(torch.from_numpy(signal[None]), rate, config_for_stem(s), device)
            target = align(s, x[0].numpy()[list(CLEAN_MAPS)]).astype(np.float16)
        clean.append(target)
    labels, clean = np.stack(labels, axis=1), np.stack(clean)
    if labels.shape[-1] != n or clean.shape[-1] != n or not np.isfinite(clean).all():
        raise ValueError("Unaligned training targets")
    return labels, clean, available


@torch.no_grad()
def extract(parent, separator, audio, rate, device):
    """Inference inputs come exclusively from the mixture."""
    estimates = separate_waveform(separator, audio, rate, device, refine_instruments=True)
    return from_estimates(parent, estimates, separator.samplerate, audio, rate, device)


@torch.no_grad()
def from_estimates(parent, estimates, estimate_rate, audio, rate, device):
    """Reuse the same unnormalized separation for detector and verifier."""
    raw, frozen, priors = {}, {}, {}
    for s in STEMS:
        cfg = parent.cfg(s)
        expected = config_for_stem(s)
        if any(getattr(cfg, field) != getattr(expected, field) for field in
               ("midi_min", "midi_max", "sample_rate", "n_fft", "n_mels", "hop_length")):
            raise ValueError("Unexpected frozen feature grid")
        x = features(estimates[s], estimate_rate, cfg, device)
        raw[s] = x[0].numpy()
        events, level, attack = parent.predict(s, x)
        frozen[s], priors[s] = events, (level, attack)
    mix = features(torch.from_numpy(audio.T.copy()), rate, GRID, device)[0].numpy()
    return pack(mix, raw, priors), frozen, raw, priors


def predictions(inputs, seconds, detectors, heads):
    x, frozen, raw, priors = inputs
    original = {"baseline": frozen}
    for name, (model, settings) in detectors.items():
        original[name] = detect(model, x, settings, seconds)
    results = original.copy()
    for name, channels in original.items():
        corrected = {}
        for s in STEMS:
            events = channels[s]
            # The frozen offset predictors always receive the same kind of
            # acoustic inputs and parent probabilities as in their training.
            grid = candidates(events, seconds, config_for_stem(s), raw[s], *priors[s])
            new = learned(heads[s], grid, events, seconds)
            if [(a, p) for a, _, p in new] != [(a, p) for a, _, p in events]:
                raise ValueError("Offset correction changed attacks")
            corrected[s] = new
        results[name+"_offset"] = corrected
    return results


def evaluate(key, outputs, seconds, refs, pedal):
    tags = {s: strata(s, refs[s], refs[other], seconds, pedal=pedal)
            for s, other in (STEMS, STEMS[::-1])}
    rows = []
    for name, events in outputs.items():
        for s, result in audit(events, refs, tags).items():
            rows.append(dict(track=key, stem=s, arm=name,
                             strata=outcome_counts(result["references"]),
                             **{k: result[k] for k in ("notes", "onsets", "false_notes", "false_onsets")}))
    return rows


@torch.no_grad()
def process(previous, slakh, offsets, work, output, plan, shard, device, validation):
    if validation:
        keys = plan["validation"]
        heads = {s: restore(offsets, s, device)[0] for s in STEMS}
        detectors = {v: restore_detector(output, v, device) for v in VARIANTS}
    else:
        keys = plan["fit"] + plan["development"]
    prefix, part = ("val", "validation") if validation else ("train", "train")
    if any(not re.fullmatch(prefix+r"_Track[0-9]+", k) for k in keys):
        raise ValueError("Wrong song split")
    fit = set(plan["fit"])
    work.mkdir(parents=True, exist_ok=True)
    parent = Frozen.load(previous, PARENT, device)
    if parent.saved["epoch"] != EPOCH or "bass_adapter" in parent.saved:
        raise ValueError("Original gated model required")
    parent.model.requires_grad_(False)
    separator = get_model(MODEL).eval()
    keys = keys[shard::2]
    for i, key in enumerate(keys, 1):
        track = slakh / part / key.split("_")[1]
        meta = yaml.safe_load((track / "metadata.yaml").read_text(encoding="utf8"))
        audio, rate, start = read_excerpt(audio_file(track / "mix"), 20., key)
        seconds = len(audio)/rate
        inputs = extract(parent, separator, audio, rate, device)
        x = inputs[0]
        refs = {}
        for s in STEMS:
            path = previous / "mixed_cache" / s / (key+".npz")
            refs[s], cached, _ = paired_reference(track, meta, s, path, start, seconds, parent.cfg(s))
            if cached.shape[-1] != x.shape[-1]:
                raise ValueError(f"Feature alignment failed for {key} {s}")
        if validation:
            events = predictions(inputs, seconds, detectors, heads)
            pedal = pedal_releases(track, meta, start, seconds)
            row = evaluate(key, events, seconds, refs, pedal)
        else:
            np.save(work / (key+".npy"), x)
            row = dict(refs=refs, seconds=seconds, frames=x.shape[-1])
            if key in fit:
                labels, clean, row["available"] = training_targets(
                    previous, key, track, meta, refs, start, len(audio), rate, x.shape[-1], device)
                np.save(work / (key+"_labels.npy"), labels)
                np.save(work / (key+"_clean.npy"), clean)
        write_json(work / (key+".json"), row)
        if i == 1 or i % 10 == 0 or i == len(keys):
            print("GPU", shard, part, i, "/", len(keys), key, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "slakh", "offsets", "work", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
    parser.add_argument("--stage", choices=("prepare", "fit", "validate"), required=True)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Assign one visible GPU per worker")
    device = torch.device("cuda:0")
    plan = read_json(args.output / "plan.json")["songs"]
    print("GPU", args.shard, torch.cuda.get_device_name(0), args.stage, flush=True)
    if args.stage == "fit":
        train(args.work, args.output, plan, VARIANTS[args.shard], device)
    else:
        process(args.previous, args.slakh, args.offsets, args.work, args.output, plan,
                args.shard, device, args.stage == "validate")


if __name__ == "__main__":
    main()
