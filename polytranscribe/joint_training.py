"""Train the two joint detectors on the same song split and minibatches."""
import random

import numpy as np
import torch

from .diagnose_full import aggregate, counts, read_json, write_json
from .instrument_errors import STEMS
from .joint_detector import JointDetector, decode, losses, peaks, predict, select
from .offset_pilot import EPOCH, PARENT, SEED, SOURCE
from .stems import config_for_stem
from .train import atomic_torch_save, should_stop


VARIANTS = ("joint", "joint_clean")
WINDOW = 256
BATCH = 12
CUTS = (.15, .25, .35, .45, .55, .65, .75, .85, .92)
RELEASES = (.25, .4, .55, .7, .85)


def windows(lengths, epoch):
    rng = random.Random(SEED+epoch)
    plan = []
    for key, frames in lengths.items():
        # Stratified random starts include both ends of the recording.
        count = max(1, (frames+WINDOW-1)//WINDOW)
        last = max(0, frames-WINDOW)
        for i in range(count):
            pos = int((i+rng.random())*(last+1)/count)
            plan.append((key, pos))
    rng.shuffle(plan)
    return plan


def batch(work, schedule, device, supervised):
    inputs, labels, masks, clean, available = [], [], [], [], []
    for key, start in schedule:
        if not key.startswith("train_") or start < 0:
            raise ValueError("Training windows only")

        def crop(suffix):
            data = np.load(work / (key+suffix), mmap_mode="r", allow_pickle=False)
            x = data[..., start:start+WINDOW]
            if not x.shape[-1]:
                raise ValueError("Empty window")
            return np.pad(x, [(0, 0)]*(x.ndim-1) + [(0, WINDOW-x.shape[-1])])

        inputs.append(crop(".npy"))
        labels.append(crop("_labels.npy"))
        info = read_json(work / (key+".json"))
        masks.append(np.arange(WINDOW)+start < info["frames"])
        if supervised:
            clean.append(crop("_clean.npy"))
            available.append(info["available"])

    def stack(items):
        return torch.from_numpy(np.stack(items)).to(device)

    y, onset = stack(labels).float().unbind(1)
    return (stack(inputs).float(), y, onset, stack(masks),
            stack(clean).float() if supervised else None,
            stack(available) if supervised else None)


def fit_epoch(model, optimizer, work, lengths, epoch, device, supervised):
    model.train()
    schedule = windows(lengths, epoch)
    totals = np.zeros(3)
    for i in range(0, len(schedule), BATCH):
        x, *targets = batch(work, schedule[i:i+BATCH], device, supervised)
        optimizer.zero_grad(set_to_none=True)
        terms = losses(model(x), *targets)
        loss = terms[0] + 1.5*terms[1] + .15*terms[2]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        totals += np.array([t.item() for t in terms])*len(x)
        if i == 0 or i % (BATCH*100) == 0:
            print("Clean supervision", supervised, "epoch", epoch, "window", i+1,
                  "/", len(schedule), "loss", loss.item(), flush=True)
    return (totals/len(schedule)).tolist()


def calibrate(model, work, keys):
    """Tune attacks first, then releases at fixed attacks. Development songs only."""
    records = {s: [] for s in STEMS}
    for key in keys:
        if not key.startswith("train_"):
            raise ValueError("Do not calibrate on validation")
        info = read_json(work / (key+".json"))
        x = np.load(work / (key+".npy"), allow_pickle=False)
        for s, (level, attack) in predict(model, x).items():
            records[s].append((level, peaks(level, attack), info["refs"][s], info["seconds"]))
    settings = {}
    for stem, clips in records.items():
        cfg = config_for_stem(stem)
        hop = cfg.frame_seconds

        def onset_score(threshold):
            rows = []
            for _, p, refs, seconds in clips:
                events = [(f*hop, (f+1)*hop, j+cfg.midi_min)
                          for j, f in select(p, threshold, cfg, seconds)]
                rows.append(counts(events, refs, onsets=True))
            return aggregate(rows)["f1"]

        score, threshold = max((onset_score(cut), cut) for cut in CUTS)
        choices = [(level, select(p, threshold, cfg, seconds), refs, seconds)
                   for level, p, refs, seconds in clips]

        def complete_score(release):
            return aggregate(counts(decode(level, selected, cfg, seconds, release), refs)
                             for level, selected, refs, seconds in choices)["f1"]

        full, release = max((complete_score(cut), cut) for cut in RELEASES)
        settings[stem] = dict(threshold=threshold, release=release, onset_f1=score, note_f1=full)
    # Pick a single checkpoint for both instruments and both release conditions.
    value = sum(.7*d["onset_f1"] + .3*d["note_f1"] for d in settings.values())/len(STEMS)
    return settings, value


def train(work, output, plan, variant, device, epochs=20):
    if (variant not in VARIANTS or set(plan["fit"]) & set(plan["development"])
            or any(not k.startswith("train_") for k in plan["fit"]+plan["development"])):
        raise ValueError("Expected disjoint Slakh training songs")
    supervised = variant == "joint_clean"
    info = {k: read_json(work / (k+".json")) for k in plan["fit"]}
    lengths = {k: d["frames"] for k, d in info.items()}
    coverage = np.sum([d["available"] for d in info.values()], axis=0).tolist()
    if supervised and not all(coverage):
        raise ValueError("Missing clean training targets")
    print(variant, "clean crops available", coverage, "fit songs", len(info), flush=True)
    torch.manual_seed(SEED)
    model = JointDetector().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=.01)
    history, best = [], -1.
    for epoch in range(1, epochs+1):
        losses_epoch = fit_epoch(model, optimizer, work, lengths, epoch, device, supervised)
        settings, score = calibrate(model, work, plan["development"])
        history.append(dict(epoch=epoch, losses=losses_epoch, settings=settings, score=score))
        print(variant, "development", history[-1], flush=True)
        if score > best:
            best, best_epoch = score, epoch
            atomic_torch_save(dict(state=model.state_dict(), variant=variant, epoch=epoch,
                                   settings=settings, parent=PARENT, parent_epoch=EPOCH,
                                   source=SOURCE), output / (variant+".pt"))
        write_json(output / (variant+".json"), dict(history=history, best_epoch=best_epoch,
                   clean_coverage=coverage, seed=SEED, supervised=supervised))
        if should_stop(history, 4, "score", min_epochs=6):
            break


def restore_detector(output, variant, device):
    data = torch.load(output / (variant+".pt"), map_location="cpu", weights_only=True)
    info = read_json(output / (variant+".json"))
    index = info["best_epoch"]-1
    if ((data["variant"], data["parent"], data["parent_epoch"], data["source"]) !=
            (variant, PARENT, EPOCH, SOURCE) or data["epoch"] != index+1
            or data["settings"] != info["history"][index]["settings"]):
        raise ValueError("Mismatched joint detector")
    model = JointDetector()
    model.load_state_dict(data["state"])
    return model.to(device).eval(), data["settings"]
