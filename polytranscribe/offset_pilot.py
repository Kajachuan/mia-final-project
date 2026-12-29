"""Train offset heads separately on Slakh train, then evaluate once on validation."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import random
import re

from demucs.pretrained import get_model
import numpy as np
import torch
import yaml

from .audit_instruments import (REFINED, SOURCE, breakdown, outcome_counts, paired_reference,
                                write_table)
from .diagnose_full import Frozen, aggregate, counts, features, inputs, read_json, write_json
from .eval_slakh import audio_file
from .instrument_errors import STEMS, audit, pedal_releases, strata
from .offsets import Candidates, OffsetHead, candidates, learned, offset_loss, simple, targets
from .prepare_mixtures import read_excerpt
from .separate import MODEL, separate_waveform
from .train import atomic_torch_save, should_stop


PARENT = "shared_gated"
EPOCH = 12
ARMS = ("baseline", "simple", "learned")
ONSET_HITS = {"guitar": 14004, "piano": 9630}  # Joint audit 390099339
SEED = 42


def split_songs(manifests, val, size=500, development=80):
    pools = [sorted(k for k, v in manifests[s]["file_splits"].items() if v == "train")
             for s in STEMS]
    if (pools[0] != pools[1] or not 0 < development < size <= len(pools[0])
            or any(not re.fullmatch(r"train_Track[0-9]+", k) for k in pools[0])
            or any(not re.fullmatch(r"val_Track[0-9]+", k) for k in val)
            or len(set(val)) != len(val)
            or {k[6:] for k in pools[0]} & {k[4:] for k in val}):
        raise ValueError("Incompatible paired song splits")
    draw = random.Random(SEED).sample(pools[0], size)
    return dict(fit=sorted(draw[development:]), development=sorted(draw[:development]),
                validation=sorted(val))


def make_plan(previous, slakh, output, revision):
    files = inputs(previous, slakh)
    manifests = {s: read_json(previous / "mixed_cache" / s / "manifest.json") for s in STEMS}
    plan = split_songs(manifests, [f.stem for f in files["guitar"]])
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "plan.json", dict(songs=plan, source=SOURCE, parent=PARENT,
                                         epoch=EPOCH, revision=revision, seed=SEED, test=None))
    return plan


@dataclass
class Clip:
    events: list
    refs: list
    seconds: float
    grid: Candidates

    def save(self, path):
        np.savez(path, events=np.asarray(self.events, dtype=float).reshape(-1, 3),
                 refs=np.asarray(self.refs, dtype=float).reshape(-1, 3), seconds=self.seconds,
                 maps=self.grid.maps, valid=self.grid.valid, times=self.grid.times)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            def events(name):
                return [(float(a), float(b), int(p)) for a, b, p in f[name]]
            return cls(events("events"), events("refs"), float(f["seconds"].item()),
                       Candidates(f["maps"], f["times"], f["valid"]))


def prepare_clip(parent, stem, x, seconds, reference):
    events, prob, onset = parent.predict(stem, x)
    grid = candidates(events, seconds, parent.cfg(stem), x[0].numpy(), prob, onset)
    return Clip(events, reference, seconds, grid)


def compare(clip, head, rule):
    arms = dict(baseline=clip.events, simple=simple(clip.events, clip.seconds, **rule),
                learned=learned(head, clip.grid, clip.events, clip.seconds))
    for events in arms.values():
        if [(a, p) for a, _, p in events] != [(a, p) for a, _, p in clip.events]:
            raise ValueError("Changed frozen pitches or attacks")
    return arms


def training_data(work, stem, keys, device):
    batches = []
    for key in keys:
        clip = Clip.load(work / stem / (key+".npz"))
        rows, labels = targets(clip.grid, clip.events, clip.refs, clip.seconds)
        if len(rows):
            batches.append((clip.grid.maps[rows], labels, clip.grid.valid[rows]))
    if not batches:
        raise ValueError("No uncensored, reachable onset matches")
    return tuple(torch.from_numpy(np.concatenate(group)).to(device)
                 for group in zip(*batches, strict=True))


def development_score(clips, predict):
    # Micro F1 with a fresh one-to-one assignment for each song.
    return aggregate(counts(predict(c), c.refs) for c in clips)["f1"]


def calibrate(clips):
    rules = [dict(scale=s, bias=b) for s in (1., .85, 1.15, .7, 1.3, .55, 1.5)
             for b in (0., -.025, .025, -.05, .05, -.075, .075)]
    scores = [development_score(clips, lambda c: simple(c.events, c.seconds, **r))
              for r in rules]
    best = int(np.argmax(scores))
    return rules[best], scores[best]


def train(work, output, stem, plan, device, epochs=20):
    if (set(plan["fit"]) & set(plan["development"])
            or any(not re.fullmatch(r"train_Track[0-9]+", key)
                   for key in plan["fit"] + plan["development"])):
        raise ValueError("Training and development must be disjoint Slakh train songs")
    torch.manual_seed(SEED)
    maps, labels, mask = training_data(work, stem, plan["fit"], device)
    dev = [Clip.load(work / stem / (k+".npz")) for k in plan["development"]]
    baseline = development_score(dev, lambda c: c.events)
    rule, simple_f1 = calibrate(dev)
    print(stem, "fitting", len(maps), "matches, dev baseline", baseline,
          "simple", rule, simple_f1, flush=True)
    head = OffsetHead().to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.01)
    best, history = -1., []
    for epoch in range(1, epochs+1):
        head.train()
        running = 0.
        for batch in torch.randperm(len(maps), device=device).split(128):
            optimizer.zero_grad(set_to_none=True)
            logits = head(maps[batch].float())
            loss = offset_loss(logits, labels[batch], mask[batch])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite offset loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
            optimizer.step()
            running += loss.item()*len(batch)
        score = development_score(dev, lambda c: learned(head, c.grid, c.events, c.seconds))
        history.append(dict(epoch=epoch, loss=running/len(maps), f1=score))
        print(stem, "development", history[-1], flush=True)
        if score > best:
            best = score
            payload = dict(stem=stem, parent=PARENT, source=SOURCE, parent_epoch=EPOCH,
                           epoch=epoch, rule=rule, state=head.state_dict())
            atomic_torch_save(payload, output / f"{stem}.pt")
            best_epoch = epoch
        if should_stop(history, 4, "f1", min_epochs=6):
            break
    write_json(output / f"{stem}.json", dict(train_examples=len(maps), history=history,
               best_epoch=best_epoch, baseline=baseline, simple=simple_f1, learned=best, rule=rule))


def restore(output, stem, device):
    data = torch.load(output / f"{stem}.pt", map_location="cpu", weights_only=True)
    selection = read_json(output / f"{stem}.json")
    if ((data["stem"], data["source"], data["parent"], data["parent_epoch"]) !=
            (stem, SOURCE, PARENT, EPOCH) or data["epoch"] != selection["best_epoch"]
            or data["rule"] != selection["rule"]):
        raise ValueError("Offset checkpoint mismatch")
    head = OffsetHead()
    head.load_state_dict(data["state"])
    return head.eval().to(device), data["rule"]


def evaluate_song(key, clips, models, pedal):
    rows = []
    refs = {s: c.refs for s, c in clips.items()}
    tags = {s: strata(s, c.refs, refs["piano" if s == "guitar" else "guitar"],
                      c.seconds, pedal=pedal) for s, c in clips.items()}
    predictions = {s: compare(c, *models[s]) for s, c in clips.items()}
    for arm in ARMS:
        scores = audit({s: p[arm] for s, p in predictions.items()}, refs, tags)
        for stem, values in scores.items():
            rows.append(dict(track=key, stem=stem, arm=arm, notes=values["notes"],
                             onsets=values["onsets"], strata=outcome_counts(values["references"])))
    return rows


@torch.no_grad()
def process(previous, slakh, work, output, plan, shard, device, validation=False):
    keys = plan["validation"] if validation else plan["fit"] + plan["development"]
    part = "validation" if validation else "train"
    pattern = r"val_Track[0-9]+" if validation else r"train_Track[0-9]+"
    if any(not re.fullmatch(pattern, key) for key in keys):
        raise ValueError("Unexpected song ID")
    models = {s: restore(output, s, device) for s in STEMS} if validation else None
    parent = Frozen.load(previous, PARENT, device)
    if parent.saved["epoch"] != EPOCH or "bass_adapter" in parent.saved:
        raise ValueError("Expected original gated epoch 12")
    parent.model.requires_grad_(False)
    separator = get_model(MODEL).eval()
    for s in STEMS:
        (work / s).mkdir(exist_ok=True, parents=True)
    keys = keys[shard::2]
    for i, key in enumerate(keys, 1):
        track = slakh / part / key.split("_")[1]
        meta = yaml.safe_load((track / "metadata.yaml").read_text(encoding="utf8"))
        audio, rate, start = read_excerpt(audio_file(track / "mix"), 20., key)
        seconds = len(audio)/rate
        estimates = separate_waveform(separator, audio, rate, device, refine_instruments=True)
        clips = {}
        for s in STEMS:
            cfg = parent.cfg(s)
            path = previous / "mixed_cache" / s / (key+".npz")
            refs, cached, _ = paired_reference(track, meta, s, path, start, seconds, cfg)
            x = features(estimates[s], separator.samplerate, cfg, device)
            if x.shape != cached.shape:
                raise ValueError(f"Unaligned {key} {s}")
            clips[s] = prepare_clip(parent, s, x, seconds, refs)
            if not validation:
                clips[s].save(work / s / (key+".npz"))
        if validation:
            pedal = pedal_releases(track, meta, start, seconds)
            write_json(work / (key+".json"), evaluate_song(key, clips, models, pedal))
        if i == 1 or i % 10 == 0 or i == len(keys):
            print("GPU", shard, part, i, "/", len(keys), key, flush=True)


def difference(rows, other, draws=5000):
    """Paired song bootstrap of the change in micro F1, in percentage points."""
    if [r["track"] for r in rows] != [r["track"] for r in other]:
        raise ValueError("Unpaired validation")
    rng = np.random.default_rng(SEED)
    idx = rng.integers(len(rows), size=(draws, len(rows)))
    def scores(panel):
        x = np.array([[r["notes"][k] for k in ("tp", "fp", "fn")] for r in panel])
        tp, fp, fn = x[idx].sum(1).T
        return 200*tp / np.maximum(1, 2*tp + fp + fn)
    gap = scores(rows)-scores(other)
    low, high = np.quantile(gap, [.025, .975])
    delta = (aggregate(r["notes"] for r in rows)["f1"] -
             aggregate(r["notes"] for r in other)["f1"])
    return dict(delta_pp=100*delta, low_pp=float(low), high_pp=float(high))


def recommendation(reproduced, gains):
    if not reproduced:
        return "review_baseline"
    def passes(arm):
        gain = gains[arm+"_vs_baseline"]
        return gain["delta_pp"] >= 2 and gain["low_pp"] > 0
    if passes("learned") and gains["learned_vs_simple"]["low_pp"] > 0:
        return "learned"
    return "simple" if passes("simple") else "baseline"


def summarize(rows, stem, keys):
    panels = {a: [r for r in rows if r["stem"] == stem and r["arm"] == a] for a in ARMS}
    for panel in panels.values():
        if [r["track"] for r in panel] != keys:
            raise ValueError("Incomplete validation panel")
        for r, base in zip(panel, panels["baseline"], strict=True):
            if r["onsets"] != base["onsets"]:
                raise ValueError("Frozen attacks changed")
            for metric in ("fp", "fn"):
                if r["notes"]["tp"]+r["notes"][metric] != r["onsets"]["tp"]+r["onsets"][metric]:
                    raise ValueError("Inconsistent event counts")
    arms = {a: dict(notes=aggregate(r["notes"] for r in group),
                    onsets=aggregate(r["onsets"] for r in group), strata=breakdown(group))
            for a, group in panels.items()}
    base = arms["baseline"]
    reproduced = (tuple(base["notes"][k] for k in ("tp", "fp", "fn")) == REFINED[PARENT][stem]
                  and base["onsets"]["tp"] == ONSET_HITS[stem])
    gains = {a+"_vs_"+b: difference(panels[a], panels[b])
             for a, b in (("simple", "baseline"), ("learned", "baseline"), ("learned", "simple"))}
    return dict(arms=arms, comparisons=gains, reproduced=reproduced,
                recommendation=recommendation(reproduced, gains))


def finish(work, output):
    meta = read_json(output / "plan.json")
    keys = meta["songs"]["validation"]
    if len(keys) != 270 or len(set(keys)) != 270 or meta["test"] is not None:
        raise ValueError("Expected 270 validation songs")
    rows = [r for k in keys for r in read_json(work / (k+".json"))]
    if len(rows) != len(keys)*len(STEMS)*len(ARMS):
        raise ValueError("Unexpected validation rows")
    results = {s: summarize(rows, s, keys) for s in STEMS}
    flat = []
    groups = []
    for s, result in results.items():
        for arm, data in result["arms"].items():
            for tag, stats in data["strata"].items():
                groups.append(dict(stem=s, arm=arm, tag=tag, **stats))
        print(s, "F1", {a: d["notes"]["f1"] for a, d in result["arms"].items()},
              result["comparisons"], "recommendation", result["recommendation"], flush=True)
    for row in rows:
        counts_row = {m+"_"+k: row[m][k] for m in ("notes", "onsets") for k in ("tp", "fp", "fn")}
        timing = row["strata"].get("all", {})
        flat.append(dict(track=row["track"], stem=row["stem"], arm=row["arm"], **counts_row,
                         **{k: timing.get(k, 0) for k in ("early", "late", "abs_end_ms")}))
    write_table(output / "tracks.csv", flat)
    write_table(output / "strata.csv", groups)
    report = dict(complete=True, clips=len(keys), revision=meta["revision"], source=SOURCE,
                  test=None, frozen_attacks=True, bootstrap_draws=5000, instruments=results)
    write_json(output / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "slakh", "work", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
    parser.add_argument("--stage", choices=("prepare", "fit", "validate"), required=True)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Assign one visible CUDA device to each process")
    device = torch.device("cuda:0")
    plan = read_json(args.output / "plan.json")["songs"]
    print("GPU", args.shard, torch.cuda.get_device_name(0), args.stage, flush=True)
    if args.stage == "fit":
        train(args.work, args.output, STEMS[args.shard], plan, device)
    else:
        process(args.previous, args.slakh, args.work, args.output, plan, args.shard,
                device, validation=args.stage == "validate")


if __name__ == "__main__":
    main()
