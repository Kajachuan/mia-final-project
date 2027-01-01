"""Development-only joint search for attack and duration policies, one instrument per GPU."""
from collections import Counter
from itertools import product

from .instrument_errors import STEMS, attribution, matches
from .sustain import decode, proposals, rearticulate, sustain
from .unison_calibration import repeats
from .verifier_calibration import silent_windows, unisons


ATTACKS = [dict(recover=r, suppress=s) for r, s in product((0., .25, .4, .55), (0., .12, .22))]
TAILS = [dict(level_cut=0., fraction=0.)]+[
    dict(level_cut=c, fraction=f) for c,f in product((.32, .48, .64), (.65, 1.))]


def group_indices(ref, seconds):
    long, short = set(), set()
    for j, (a, b, _) in enumerate(ref):
        if a > 0 and b < seconds-1e-5:
            if b-a >= .5:
                long.add(j)
            if b-a < .15:
                short.add(j)
    return long, short


def accumulate(clip, i, settings, models, decisions, head, totals):
    masks, scores = proposals(clip, settings, models, decisions)
    base = masks["agreement"]
    s, other = STEMS[i], STEMS[1-i]
    seconds, refs = clip.info["seconds"], clip.info["refs"]
    ref = refs[s]
    long, short = group_indices(ref, seconds)
    repeated, shared = repeats(ref), unisons(ref, refs[other])
    silent = silent_windows(ref, clip.info["outside"][s], seconds)
    cache = {}
    for ia, attack in enumerate(ATTACKS):
        keep = rearticulate(clip, i, base, scores, **attack)
        k = keep.tobytes()
        if k not in cache:
            events = decode(clip, i, keep, head, settings)
            onset, _ = matches(events, ref)
            _, cross = attribution(events, ref, refs[other], onset)
            common = dict(n=len(ref), k=len(events), hits=len(onset), unison=len(shared),
                          unison_hits=len(shared.intersection(onset)), repeat=len(repeated),
                          repeat_hits=len(repeated.intersection(onset)), cross=len(cross),
                          silent=sum(int(a) in silent for a, _, _ in events),
                          added=int((keep & ~base[:, i]).sum()), removed=int((~keep & base[:, i]).sum()))
            cache[k] = []
            for tail in TAILS:
                adjusted = sustain(events, clip.maps[s], s, seconds, **tail)
                _, full = matches(adjusted, ref)
                cache[k].append(dict(common, notes=len(full), long=len(long), short=len(short),
                                     long_hits=len(long.intersection(full)), short_hits=len(short.intersection(full)),
                                     extended=sum(b > old[1]+1e-6 for old, (_, b, _) in zip(events, adjusted))))
        for it, stats in enumerate(cache[k]):
            totals[ia, it].update(stats)


def metrics(c):
    return dict(note_f1=2*c["notes"]/max(1,c["n"]+c["k"]),
                onset_f1=2*c["hits"]/max(1,c["n"]+c["k"]),
                recall=c["hits"]/max(1,c["n"]), **{
                    tag: c[tag+"_hits"]/max(1,c[tag]) for tag in ("long","short","repeat","unison")})


def select(totals):
    base = totals[0, 0]
    if not all(base[k] for k in ("long", "short", "repeat", "unison")):
        raise ValueError("Missing development strata")
    b = metrics(base)
    rows = []
    for (ia, it), c in totals.items():
        m = metrics(c)
        violations = [k for k, tol in (("note_f1", 0.), ("long", 0.), ("repeat", .002),
                                        ("short", .003), ("unison", .002), ("recall", .003))
                      if m[k] < b[k]-tol]
        violations.extend(k for k in ("cross", "silent") if c[k] > base[k])
        score = (.50*m["note_f1"] + .20*m["long"] + .15*m["repeat"] + .15*m["onset_f1"])
        rows.append(dict(attack=ATTACKS[ia], tail=TAILS[it], counts=dict(c),
                         metrics=m, violations=violations, score=score))
    feasible = [r for r in rows if not r["violations"]]
    best = max(feasible, key=lambda r: r["score"])
    # Always measure active rules in the ablation, even if development chooses no change.
    probe = max((r for r in rows if r["tail"]["fraction"] and
                 r["attack"]["recover"] and r["attack"]["suppress"]), key=lambda r: r["score"])
    return dict(selected=best, diagnostic=probe, feasible_count=len(feasible), grid=rows)


def calibrate(clips, keys, i, settings, models, decisions, head):
    if not keys or len(set(keys)) != len(keys) or any(not k.startswith("train_") for k in keys):
        raise ValueError("Expected development songs only")
    totals = {(a, t): Counter() for a in range(len(ATTACKS)) for t in range(len(TAILS))}
    for j, (clip, key) in enumerate(zip(clips, keys, strict=True), 1):
        if clip.key != key:
            raise ValueError("Unexpected development song")
        accumulate(clip, i, settings, models, decisions, head, totals)
        if j == 1 or j % 10 == 0:
            print(STEMS[i], "development", j, "/", len(keys), flush=True)
    return select(totals)
