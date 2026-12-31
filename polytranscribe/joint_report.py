"""Paired validation contrasts for the two detectors and fixed offset heads."""
import csv

from .audit_instruments import FP_TYPES, summarize, write_table
from .diagnose_full import read_json, write_json
from .instrument_errors import STEMS
from .joint_pilot import OFFSET_RUN
from .joint_training import VARIANTS
from .offset_pilot import SOURCE, difference


DETECTORS = ("baseline", *VARIANTS)
ARMS = (*DETECTORS, *(d+"_offset" for d in DETECTORS))
TASKS = ("notes", "onsets")


def contrast(left, right, metric):
    def panel(group):
        return [dict(track=r["track"], notes=r[metric]) for r in group]
    return difference(panel(left), panel(right))


def compare(rows, keys, previous):
    panels = {a: [r for r in rows if r["arm"] == a] for a in ARMS}
    for arm, group in panels.items():
        if [r["track"] for r in group] != keys:
            raise ValueError("Incomplete or unpaired evaluation")
        for row, base in zip(group, panels["baseline"], strict=True):
            size = base["notes"]["tp"] + base["notes"]["fn"]
            for k in TASKS:
                if row[k]["tp"] + row[k]["fn"] != size:
                    raise ValueError("Reference set changed")
            if row["notes"]["tp"]+row["notes"]["fp"] != row["onsets"]["tp"]+row["onsets"]["fp"]:
                raise ValueError("Attack and note counts disagree")
    for detector in DETECTORS:
        for raw, corrected in zip(panels[detector], panels[detector+"_offset"], strict=True):
            if raw["onsets"] != corrected["onsets"]:
                raise ValueError("Offset head changed attacks")
    checks = []
    for name, prior in (("baseline", "baseline"), ("baseline_offset", "learned")):
        for r in panels[name]:
            reference = previous[r["track"], prior]
            for task in TASKS:
                for k, n in r[task].items():
                    if n != int(reference[task+"_"+k]):
                        checks.append(dict(arm=name, track=r["track"], metric=task+"_"+k,
                                           current=n, historical=int(reference[task+"_"+k])))
    stats = {a: summarize([dict(r, transitions={}) for r in group]) for a, group in panels.items()}
    pairs = [(d+"_offset", d) for d in DETECTORS]
    for d in VARIANTS:
        pairs.extend([(d, "baseline"), (d+"_offset", "baseline_offset"), (d+"_offset", "baseline")])
    pairs.extend([("joint_clean", "joint"), ("joint_clean_offset", "joint_offset")])
    changes = {a+"_vs_"+b: {k: contrast(panels[a], panels[b], k) for k in TASKS}
               for a, b in pairs}
    return dict(arms=stats, comparisons=changes, reproduced=not checks, differences=checks)


def finish(work, output, offsets):
    meta = read_json(output / "plan.json")
    keys = meta["songs"]["validation"]
    if (len(keys) != 270 or len(set(keys)) != 270 or meta["test"] is not None
            or meta["offset_run"] != OFFSET_RUN):
        raise ValueError("Invalid validation plan")
    rows = [r for key in keys for r in read_json(work / (key+".json"))]
    if len(rows) != len(keys)*len(ARMS)*len(STEMS):
        raise ValueError("Unexpected validation row count")
    with (offsets / "tracks.csv").open(encoding="utf-8-sig", newline="") as f:
        historical = list(csv.DictReader(f))
    models, groups = {}, []
    for s in STEMS:
        old = {(r["track"], r["arm"]): r for r in historical if r["stem"] == s}
        model = models[s] = compare([r for r in rows if r["stem"] == s], keys, old)
        print(s, "reproduced", model["reproduced"], flush=True)
        for name, scores in model["arms"].items():
            print(s, name, "onset F1", scores["onsets"]["f1"], "note F1",
                  scores["notes"]["f1"], "silent FP", scores["controls"]["fp"], flush=True)
            for tag, metrics in scores["strata"].items():
                groups.append(dict(stem=s, arm=name, tag=tag, **metrics))
    flat = []
    for r in rows:
        line = dict(track=r["track"], stem=r["stem"], arm=r["arm"])
        for task in TASKS:
            line.update({task+"_"+k: v for k, v in r[task].items()})
            line.update({"false_"+task+"_"+k: r["false_"+task].get(k, 0) for k in FP_TYPES})
        line.update({k: r["strata"].get("all", {}).get(k, 0)
                     for k in ("early", "late", "abs_end_ms", "abs_onset_ms")})
        flat.append(line)
    write_table(output / "tracks.csv", flat)
    write_table(output / "strata.csv", groups)
    report = dict(complete=True, source=SOURCE, offset_run=OFFSET_RUN, revision=meta["revision"],
                  clips=len(keys), test=None, bootstrap_draws=5000, instruments=models,
                  reproduced=all(r["reproduced"] for r in models.values()))
    write_json(output / "summary.json", report)
    return report
