"""Score a fixed grid on development songs, with per-instrument hard constraints."""
from collections import Counter

from .instrument_errors import REPEAT, STEMS, attribution, matches
from .joint_verifier import probabilities
from .metrics import matched_notes
from .unison_decision import anchors, decide, render_mask, rules
from .verifier_calibration import silent_windows, unisons


def pair_indices(refs):
    """One-to-one true unisons, excluding notes clipped at the start."""
    ids = [[i for i, (t, _, _) in enumerate(refs[s]) if t > 0] for s in STEMS]
    g, p = [[refs[s][i] for i in indices] for s, indices in zip(STEMS, ids)]
    return [(ids[0][i], ids[1][j]) for i, j in matched_notes(p, g, offset_ratio=None)]


def repeats(ref):
    last, indices = {}, set()
    for i, (t, _, pitch) in enumerate(ref):
        if pitch in last and 0 < t-last[pitch] <= REPEAT:
            indices.add(i)
        last[pitch] = t
    return indices


def count_clip(clip, masks, heads, settings, totals):
    refs, outside, seconds = (clip.info[k] for k in ("refs", "outside", "seconds"))
    pairs = pair_indices(refs)
    groups = {s: (unisons(refs[s], refs[o]), repeats(refs[s]),
                  silent_windows(refs[s], outside[s], seconds)) for s, o in (STEMS, STEMS[::-1])}
    rendered, counts = {}, {}
    for mask, total in zip(masks, totals, strict=True):
        events = render_mask(clip, mask, heads, settings, rendered)
        stats = {}
        for i, s in enumerate(STEMS):
            key = s, mask[:, i].tobytes()
            if key not in counts:
                onset, note = matches(events[s], refs[s])
                _, cross = attribution(events[s], refs[s], refs[STEMS[1-i]], onset)
                uni, rep, windows = groups[s]
                base = dict(n=len(refs[s]), k=len(events[s]), onset=len(onset), note=len(note),
                            unison=len(uni), unison_hit=len(uni.intersection(onset)),
                            repeat=len(rep), repeat_hit=len(rep.intersection(onset)),
                            inactive=len(windows), silent=sum(int(t) in windows for t, _, _ in events[s]))
                counts[key] = base, set(onset), set(cross)
            stats[s] = counts[key]
        shared = sum(g in stats["guitar"][1] and p in stats["piano"][1] for g, p in pairs)
        for s, other in (STEMS, STEMS[::-1]):
            base, _, cross = stats[s]
            opposite = stats[other][1]
            total[s].update(base, pairs=len(pairs), shared=shared,
                            duplicate=len(cross & opposite), opposite=len(opposite))


def scores(counts):
    result = {}
    for s, c in counts.items():
        if not all(c[k] for k in ("n", "unison", "repeat", "pairs", "inactive")):
            raise ValueError("Incomplete development controls")
        result[s] = dict(note_f1=2*c["note"]/(c["n"]+c["k"]),
                         onset_f1=2*c["onset"]/(c["n"]+c["k"]), recall=c["onset"]/c["n"],
                         unison=c["unison_hit"]/c["unison"], repeat=c["repeat_hit"]/c["repeat"],
                         shared=c["shared"]/c["pairs"],
                         duplicate=c["duplicate"]/c["opposite"] if c["opposite"] else None,
                         duplicates=c["duplicate"], silent_per_min=60*c["silent"]/c["inactive"])
    return result


def assess(metrics, baseline):
    violations, utility = {}, 0.
    for s in STEMS:
        m, b = metrics[s], baseline[s]
        if b["duplicate"] is None:
            raise ValueError("No opposite hits for the reference")
        if m["duplicate"] is None:
            violations[s+"_missing_opposite"] = 1
            utility -= 1.
            continue
        for key, tolerance in (("note_f1", .005), ("recall", .015), ("repeat", .01),
                               ("unison", .02), ("shared", .02)):
            if m[key] < b[key]-tolerance:
                violations[s+"_"+key] = b[key]-tolerance-m[key]
        for key in ("duplicate", "duplicates", "silent_per_min"):
            if m[key] > b[key]:
                violations[s+"_"+key] = m[key]-b[key]
        utility += (.65*m["note_f1"] + .35*m["onset_f1"] - .12*m["duplicate"]
                    - .02*m["silent_per_min"]/(20+b["silent_per_min"]))
    return dict(feasible=not violations, violations=violations, score=utility/2)


def select(rows, baseline):
    """Keep the control if every rule fails. Still measure a labelled diagnostic."""
    for r in rows:
        r.update(assess(r["metrics"], baseline))
    passing = [r for r in rows if r["feasible"]]
    selected = max(passing or rows, key=lambda r: r["score"])
    return dict(selected=selected, feasible_count=len(passing), sweeps=rows,
                baseline=baseline, fallback=None if passing else "joint")


def calibrate(clips, keys, model, heads, settings, cuts):
    if not keys or len(set(keys)) != len(keys) or any(not k.startswith("train_") for k in keys):
        raise ValueError("Development songs only")
    grid = list(rules(cuts))
    totals = [{s: Counter() for s in STEMS} for _ in range(1+len(grid))]
    for idx, (clip, key) in enumerate(zip(clips, keys, strict=True), 1):
        if clip.key != key:
            raise ValueError("Unexpected development clip")
        prob = probabilities(model, clip.features)
        context = anchors(clip.proposal, settings)
        masks = [context[0]]+[decide(clip.proposal, prob, context, rule) for rule in grid]
        count_clip(clip, masks, heads, settings, totals)
        if idx == 1 or idx % 10 == 0:
            print("calibration", idx, "/", len(keys), key, flush=True)
    rows = [dict(rule=r, metrics=scores(c)) for r, c in zip(grid, totals[1:], strict=True)]
    return select(rows, scores(totals[0]))
