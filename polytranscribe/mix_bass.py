"""Paired mixture experiment on frozen Slakh parents with held-out diagnostic panels."""
import argparse
from collections import defaultdict
from pathlib import Path
import random
import re

import numpy as np
import torch
from torch.nn import functional as F

from .bass_pilot import PARENTS, acceptable, compact
from .diagnose_full import Frozen, VARIANTS, aggregate, bass_metrics, read_json, write_json
from .features import FEATURE_VERSION
from .infer import decode_mix_bass
from .metrics import matched_notes
from .model import MixBassAdapter, MultitrackBassAdapter, predict_in_chunks
from .prepare_mix_bass import SOURCE, disjoint, high_groups
from .train import atomic_torch_save, should_stop


EPOCHS, STEPS, WINDOW = 5, 200, 256
CUTS = (.35, .5, .65, .8, .9, .97)
SHIFTS = (0, -12)


def check_plan(output, *, multitrack=False):
    splits = {}
    for split in ("train", "val"):
        report = read_json(output / f"{split}.json")
        if report.get("multitrack") != (MultitrackBassAdapter.VERSION if multitrack else None):
            raise ValueError("Wrong pilot feature layout")
        if (report["split"] != split or report["source_version"] != SOURCE
                or report["feature_version"] != FEATURE_VERSION or report["test"] is not None):
            raise ValueError("Invalid data provenance")
        rows = splits[split] = report["tracks"]
        intervals = defaultdict(list)
        for key, r in rows.items():
            song, group = r["song"], r["group"]
            if (not re.fullmatch(split + r"_Track[0-9]+", song)
                    or group not in (("main", "extended") if split == "train"
                                     else ("main", "stress", "extended", "controls"))
                    or (key != song if group == "main" else
                        not re.fullmatch(f"{split}_{group}_[0-9]+", key))):
                raise ValueError("Invalid crop ID")
            if r["frames"] <= 0 or r["start"] < 0:
                raise ValueError("Invalid interval")
            intervals[song].append(r)
        for song, items in intervals.items():
            previous = []
            for r in sorted(items, key=lambda x: x["group"] in ("controls", "extended")):
                if r["group"] in ("extended", "controls") and not disjoint(
                        r["start"], r["frames"], previous):
                    raise ValueError("Overlapping new crop")
                previous.append((r["start"], r["frames"]))
    train, val = splits["train"], splits["val"]
    if {r["song"][6:] for r in train.values()} & {r["song"][4:] for r in val.values()}:
        raise ValueError("Cross-split song")
    groups = {g: [k for k, r in val.items() if r["group"] == g]
              for g in ("main", "stress", "extended", "controls")}
    if multitrack:
        if any(r["clean_target"] for r in val.values()):
            raise ValueError("Clean supervision is restricted to training")
    else:
        groups["isolated"] = [k for k in groups["main"] if val[k]["paired"]]
    if (sum(r["group"] == "main" for r in train.values()) != 256 or len(train) <= 256
            or len(groups["main"]) != 270 or len(groups["stress"]) != 10
            or not groups["extended"] or not groups["controls"]
            or sum(val[k]["high"] for k in groups.get("isolated", groups["main"])) != 351):
        raise ValueError("Missing pilot panel")
    return train, groups


def pools(work, training, first):
    by_song = {label: defaultdict(list) for label in ("mono", "poly", "control", "ordinary")}
    for key, row in training.items():
        if not re.fullmatch(r"train_(Track|extended_)[0-9]+", key):
            raise ValueError("Training windows only")
        with np.load(work / f"{key}.npz") as data:
            y = data["y"]
        last = max(0, y.shape[-1]-WINDOW)
        for left in sorted(set(range(0, last+1, WINDOW)) | {last}):
            ref = y[:, left:left+WINDOW]
            high = ref[first:].any(axis=0)
            if high.any():
                simultaneous = ref.sum(axis=0) > 1
                kinds = [kind for kind, mask in (("mono", ~simultaneous), ("poly", simultaneous))
                         if (high & mask).any()]
            else:
                kinds = ["control"] + (["ordinary"] if ref.any() else [])
            for kind in kinds:
                by_song[kind][row["song"]].append((key, left))
    if not all(by_song.values()):
        raise ValueError("Missing training window type")
    return {k: list(songs.values()) for k, songs in by_song.items()}


def batch_keys(by_song, rng):
    # Select a song uniformly first, then one of its windows.
    return [rng.choice(rng.choice(by_song[k])) for k in ("mono", "poly", "ordinary", "control")]


def tensor(work, name, shift, start=0, length=None, *, mute=False):
    maps = np.load(work / f"{name}.npy", mmap_mode="r")
    if maps.shape[0] != 40 or shift not in (None, *SHIFTS):
        raise ValueError("Unexpected mix input")
    x = maps[..., start:None if length is None else start+length]
    parts = [x[:10]]
    if shift is not None:
        parts.append(x[:20] if shift == 0 else x[20:40])
    values = torch.from_numpy(np.concatenate(parts)).float()
    if mute:
        values[-10:] = 0
    return values


def batch(work, windows, shift, device):
    rows = []
    for key, start in windows:
        if not re.fullmatch(r"train_(Track|extended_)[0-9]+", key):
            raise ValueError("Training windows only")
        x = tensor(work, key, shift, start, WINDOW)
        with np.load(work / f"{key}.npz") as data:
            labels = [torch.from_numpy(data[k][:, start:start+WINDOW]).float()
                      for k in ("y", "onset")]
        n = x.size(-1)
        if not n or any(a.shape != x.shape[1:] for a in labels):
            raise ValueError("Unaligned batch")
        rows.append([F.pad(a, (0, WINDOW-n)) for a in (x, *labels)] + [torch.arange(WINDOW) < n])
    return [torch.stack(items).to(device) for items in zip(*rows, strict=True)]


def fit_epoch(parent, work, by_song, shift, optimizer, epoch):
    parent.model.eval()
    adapter = parent.model.bass_adapter
    adapter.train()
    first = adapter.FIRST - parent.cfg("bass").midi_min
    rng = random.Random(42000+epoch)
    total = 0.
    for step in range(1, STEPS+1):
        x, y, onset, valid = batch(work, batch_keys(by_song, rng), shift, parent.device)
        optimizer.zero_grad(set_to_none=True)
        note, logits = parent.model(x, stem="bass")
        y, p = y[:, first:], note[:, first:]
        # Counter class imbalance while penalizing confident false alarms on ordinary bass.
        weights = 1 + 9*y + 5*(1-y)*p.detach().square()
        loss = F.binary_cross_entropy(p, y, weight=weights, reduction="none")
        loss += .3 * F.binary_cross_entropy_with_logits(
            logits[:, first:], onset[:, first:], pos_weight=p.new_tensor(20.), reduction="none")
        loss = (loss * valid[:, None]).sum() / (valid.sum() * y.size(1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        total += float(loss.detach())
        if step == 1 or step % 100 == 0:
            print(parent.saved["variant"], "shift", shift, "epoch", epoch, "step", step,
                  "loss", round(total/step, 6), flush=True)
    adapter.eval()
    return total / STEPS


def stratified(predictions, reference):
    """Match once, then attribute each true positive to exactly one reference stratum."""
    high = [e for e in reference if e[2] >= 68]
    guesses = [e for e in predictions if e[2] >= 68]
    matched = {i for i, _ in matched_notes(guesses, high)}
    groups = high_groups(reference)
    return {k: dict(tp=sum(i in matched for i, group in enumerate(groups) if group == k),
                    notes=groups.count(k)) for k in ("mono", "poly")}


def summarize(rows, history):
    result = dict(by_track=rows)
    for name, source in (("reviewed", rows), ("historical", history)):
        if source:
            result[name] = {k: aggregate(r[k] for r in source.values())
                            for k in ("high", "high_onset", "overall")}
    for k in ("mono", "poly"):
        tp = sum(row[k]["tp"] for row in rows.values())
        n = sum(row[k]["notes"] for row in rows.values())
        result[k] = dict(tp=tp, notes=n, recall=tp/n if n else None)
    negative = [r["high"]["fp"] for r in rows.values() if r["high"]["tp"]+r["high"]["fn"] == 0]
    result["negatives"] = dict(clips=len(negative), fp=sum(negative),
                               affected=sum(n > 0 for n in negative))
    return result


def evaluate(parent, work, keys, group, shift=None, cuts=(None,), *, mute=False):
    if group not in ("main", "stress", "extended", "controls", "isolated") or not keys:
        raise ValueError("Expected a nonempty validation panel")
    if (shift is None and (cuts != (None,) or mute)) or (shift is not None and None in cuts):
        raise ValueError("Invalid upper-register calibration")
    cfg = parent.cfg("bass")
    rows, history = ({t: {} for t in cuts} for _ in range(2))
    for key in keys:
        if not re.fullmatch(r"val_(Track|stress_|extended_|controls_)[0-9]+", key):
            raise ValueError("Validation windows only")
        name = key + ("_clean" if group == "isolated" else "")
        x = tensor(work, name, shift, mute=mute)[None]
        with np.load(work / f"{key}.npz") as data:
            ref = [tuple(row) for row in data["events"].tolist()]
            if group == "main":
                original = [tuple(row) for row in data["original"].tolist()]
        if shift is None:
            native = parent.decode("bass", x)
        else:
            p, a = predict_in_chunks(parent.model, x, parent.device, stem="bass")
            notes, attacks = p[0].numpy(), a[0].sigmoid().numpy()
        for t in cuts:
            pred = native if shift is None else decode_mix_bass(
                notes, attacks, cfg, parent.saved["thresholds"]["bass"],
                parent.saved["decoders"]["bass"], t)
            rows[t][key] = dict(**bass_metrics(pred, ref), **stratified(pred, ref))
            if group == "main":
                history[t][key] = bass_metrics(pred, original)
    return {t: summarize(rows[t], history[t]) for t in cuts}


def rank(panel):
    # Resolve F1 ties with the number of false alarms, then onset-only F1.
    r = panel["reviewed"]
    return (r["high"]["f1"], -panel["negatives"]["fp"], -r["high"]["fp"],
            r["high_onset"]["f1"], r["overall"]["f1"])


def save(parent, path, epoch, shift=None, cut=None):
    path.parent.mkdir(exist_ok=True, parents=True)
    payload = dict(parent.saved, model=parent.model.state_dict(), parent_version=SOURCE,
                   pilot_epoch=epoch)
    if epoch:
        payload.update(bass_adapter=MixBassAdapter.VERSION, acoustic_shift=shift, upper_threshold=cut)
    atomic_torch_save(payload, path)


def diagnostics(parent, work, groups, shift=None, cut=None):
    data = {group: evaluate(parent, work, keys, group, shift, (cut,))[cut]
            for group, keys in groups.items() if group != "main"}
    if shift is not None:
        data["without_mix"] = evaluate(parent, work, groups["main"], "main", shift, (cut,),
                                       mute=True)[cut]
    return data


def train(previous, work, output, variant):
    training, groups = check_plan(output)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parent = Frozen.load(previous, variant, device)
    if parent.saved["epoch"] != PARENTS[variant] or "bass_adapter" in parent.saved:
        raise ValueError("Expected the original Slakh checkpoint")
    parent.model.requires_grad_(False).eval()
    by_song = pools(work, training, MixBassAdapter.FIRST-parent.cfg("bass").midi_min)
    counts = {k: dict(songs=len(v), windows=sum(map(len, v))) for k, v in by_song.items()}
    print(variant, "training pools", counts, flush=True)
    base = evaluate(parent, work, groups["main"], "main")[None]
    extra = diagnostics(parent, work, groups)
    if (base["negatives"]["clips"] != 258 or base["reviewed"]["high"]["fn"] != 351
            or base["reviewed"]["high"]["tp"] or base["historical"]["high"]["fn"] != 403
            or base["historical"]["high"]["tp"]
            or sum(extra["stress"]["reviewed"]["high"][k] for k in ("tp", "fn")) != 101
            or extra["controls"]["negatives"]["clips"] != len(groups["controls"])
            or extra["extended"]["negatives"]["clips"]):
        raise ValueError("Check the source checkpoint and original references")
    print(variant, "baseline", compact(base), flush=True)
    selected = output / "selected" / f"{variant}.pt"
    save(parent, selected, 0)
    report = dict(variant=variant, parent_epoch=PARENTS[variant], parent_version=SOURCE,
                  pools=counts, baseline=base, baseline_diagnostics=extra, test=None,
                  selected_epoch=0, selected_shift=None, selected_cut=None, selected=base,
                  arms={}, complete=False)
    path = output / f"{variant}.json"
    # Both arms start from the exact same frozen parent, initializer and sampling schedule.
    for shift in SHIFTS:
        torch.manual_seed(42)
        adapter = MixBassAdapter().to(device)
        parent.model.bass_adapter = adapter
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=.001)
        arm = report["arms"][str(shift)] = dict(history=[])
        candidate = output / f"shift_{shift}" / f"{variant}.pt"
        for epoch in range(1, EPOCHS+1):
            loss = fit_epoch(parent, work, by_song, shift, optimizer, epoch)
            panels = evaluate(parent, work, groups["main"], "main", shift, CUTS)
            best = max(panels, key=lambda t: rank(panels[t]))
            scores = panels[best]
            arm["history"].append(dict(epoch=epoch, loss=loss, cut=best,
                high_f1=scores["reviewed"]["high"]["f1"],
                cuts={str(t): dict(**compact(panel), passes=acceptable(panel, base))
                      for t, panel in panels.items()}))
            if "candidate" not in arm or rank(scores) > rank(arm["candidate"]):
                arm.update(candidate=scores, epoch=epoch, cut=best)
                save(parent, candidate, epoch, shift, best)
            for cut, panel in panels.items():
                if acceptable(panel, base) and rank(panel) > rank(report["selected"]):
                    report.update(selected=panel, selected_epoch=epoch, selected_shift=shift,
                                  selected_cut=cut)
                    save(parent, selected, epoch, shift, cut)
            print(variant, "shift", shift, "epoch", epoch, "cut", best, "high",
                  scores["reviewed"]["high"], "controls", scores["negatives"],
                  "selected", report["selected_epoch"], flush=True)
            write_json(path, report)
            if should_stop(arm["history"], 2, "high_f1", min_epochs=3):
                break
    # No supplemental or isolated results enter early stopping, ranking or calibration.
    for shift in SHIFTS:
        arm = report["arms"][str(shift)]
        saved = torch.load(output / f"shift_{shift}" / f"{variant}.pt",
                           map_location="cpu", weights_only=True)
        parent.model.load_state_dict(saved["model"])
        arm["diagnostics"] = diagnostics(parent, work, groups, shift, arm["cut"])
    if report["selected_epoch"]:
        saved = torch.load(selected, map_location="cpu", weights_only=True)
        parent.model.load_state_dict(saved["model"])
        report["selected_diagnostics"] = diagnostics(
            parent, work, groups, report["selected_shift"], report["selected_cut"])
    else:
        report["selected_diagnostics"] = extra
    report["complete"] = True
    write_json(path, report)
    print("Mix pilot complete", variant, "selected shift", report["selected_shift"],
          "epoch", report["selected_epoch"], "test", report["test"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "work", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    train(**vars(parser.parse_args()))
