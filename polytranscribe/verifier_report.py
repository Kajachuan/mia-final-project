"""Paired validation against the standard joint detector with frozen offsets."""
import csv

import numpy as np

from .audit_instruments import FP_TYPES, summarize, write_table
from .diagnose_full import read_json, write_json
from .instrument_errors import STEMS
from .joint_report import TASKS, contrast
from .verifier_pilot import ARMS, RUN, frozen_cuts
from .verifier_training import VARIANTS


def metrics(panel, opposite):
    result = summarize(panel)
    # Retain official controls for historical continuity and report true MIDI negatives separately.
    clean = [r for r in panel if not r["outside"] and not (r["notes"]["tp"]+r["notes"]["fn"])]
    hits = sum(r["onsets"]["tp"] for r in opposite)
    seconds = sum(r["silent_seconds"] for r in panel)
    fp = sum(r["silent_attacks"] for r in panel)
    result.update(negative_clips=len(clean), negative_fp=sum(r["onsets"]["fp"] for r in clean),
                  excluded_clips=sum(bool(r["outside"]) for r in panel),
                  silent_seconds=seconds, silent_fp=fp, silent_fp_min=60*fp/seconds if seconds else None,
                  duplicate_per_100=100*result["false_onsets"]["other_duplicated"]/hits if hits else None)
    return result


def finish(work, output, joint, *, arms=ARMS, history=None, selection=None, extra_fields=(),
           transfer=False):
    meta = read_json(output/"plan.json")
    panel_name, size = ("transfer", 80) if transfer else ("validation", 270)
    keys = meta["songs"][panel_name]
    if (len(keys) != size or len(set(keys)) != size or meta["test"] is not None
            or meta["detector_run"] != RUN):
        raise ValueError("Expected complete evaluation split")
    if transfer:
        history = {}
    else:
        if history is None:
            history = {"joint": "joint_offset"}
        with (joint/"tracks.csv").open(encoding="utf-8-sig", newline="") as f:
            old = {(r["track"], r["stem"], r["arm"]): r for r in csv.DictReader(f)
                   if r["arm"] in history.values()}
    panels = {(s, name): [] for s in STEMS for name in arms}
    differences, flat, strata = [], [], []
    candidates = {}
    for key in keys:
        rows = read_json(work/(key+".json"))
        if len(rows) != len(panels) or {(r["stem"], r["arm"]) for r in rows} != set(panels):
            raise ValueError("Incomplete evaluation")
        with np.load(work/(key+"_scores.npz"), allow_pickle=False) as data:
            candidates.update({key+"_"+k: data[k] for k in data.files})
        controls = {r["stem"]: r["notes"] for r in rows if r["arm"] == "joint"}
        for r in rows:
            s, name = r["stem"], r["arm"]
            if transfer:
                count = controls[s]["tp"]+controls[s]["fn"]
            else:
                base = old[key, s, history.get(name, history["joint"])]
                count = int(base["notes_tp"])+int(base["notes_fn"])
            if (r["track"] != key or any(r[m]["tp"]+r[m]["fn"] != count for m in TASKS)
                    or r["notes"]["tp"]+r["notes"]["fp"] != r["onsets"]["tp"]+r["onsets"]["fp"]):
                raise ValueError("Unpaired references or events")
            panels[s, name].append(dict(r, transitions={}))
            line = {k: r[k] for k in ("track", "stem", "arm", "outside", "silent_seconds", "silent_attacks")}
            line.update({k: r[k] for k in extra_fields})
            for task in TASKS:
                values = {task+"_"+k: v for k, v in r[task].items()}
                values.update({"false_"+task+"_"+k: r["false_"+task].get(k, 0) for k in FP_TYPES})
                line.update(values)
            for tag in ("unison", "attack_chord_3plus", "repeat"):
                for field in ("onset", "notes"):
                    line[tag+"_"+field] = r["strata"].get(tag, {}).get(field, 0)
            if name in history:
                for k, v in line.items():
                    if k in base and k not in ("track", "arm", "stem") and v != int(base[k]):
                        differences.append(dict(track=key, stem=s, arm=name, metric=k, current=v, old=int(base[k])))
            flat.append(line)
    results = {}
    for s, other in zip(STEMS, STEMS[::-1]):
        scores = {}
        for name in arms:
            summary = metrics(panels[s, name], panels[other, name])
            scores[name] = summary
            for tag, stats in summary["strata"].items():
                strata.append(dict(stem=s, arm=name, tag=tag, **stats))
            print(s, name, "note F1", summary["notes"]["f1"], "onset F1", summary["onsets"]["f1"],
                  "duplicates/100", summary["duplicate_per_100"], "silent FP/min", summary["silent_fp_min"],
                  "negative FP", summary["negative_fp"], "unison recall",
                  summary["strata"].get("unison", {}).get("onset_recall"), flush=True)
        pairs = [(a, b) for i, a in enumerate(arms) for b in arms[:i]]
        comparisons = {a+"_vs_"+b: {m: contrast(panels[s, a], panels[s, b], m) for m in TASKS}
                       for a, b in pairs}
        results[s] = dict(arms=scores, comparisons=comparisons)
    if selection is None:
        selection = dict(cuts=frozen_cuts(output), development_feasible={
            name: read_json(output/(name+"_grid.json"))["selected"][name]["feasible"]
            for name in VARIANTS})
    report = dict(complete=True, revision=meta["revision"], detector_run=RUN, clips=len(keys),
                  reproduced=None if transfer else not differences, differences=differences, **selection,
                  instruments=results, bootstrap_draws=5000, test=None)
    write_table(output/"tracks.csv", flat)
    write_table(output/"strata.csv", strata)
    np.savez_compressed(output/"scores.npz", **candidates)
    write_json(output/"summary.json", report)
    return report
