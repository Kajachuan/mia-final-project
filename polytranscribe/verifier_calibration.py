"""Calibrate only on development, with the offset predictors and both outputs active."""
from dataclasses import dataclass

import numpy as np

from .instrument_errors import STEMS, attribution, matches, near, pitch_index
from .joint_verifier import Proposals, marginal, probabilities, render


RAW_CUTS = (.45, .55, .60, .65, .70, .75, .80, .85, .90)
POSTERIOR_CUTS = (.12, .16, .20, .24, .28, .32, .36, .40, .45, .50, .55, .60, .70)


def silent_windows(refs, outside, seconds):
    # Do not call out-of-range music silence. Only count whole one-second bins.
    return {i for i in range(int(seconds)) if not outside and
            not any(a < i+1.05 and b > i-.05 for a, b, _ in refs)}


def unisons(refs, other):
    index = pitch_index(other)
    return {i for i, (a, _, p) in enumerate(refs)
            if a > 0 and any(t > 0 and near(t, a) for t, _ in index[p])}


@dataclass
class Clip:
    key: str
    proposal: Proposals
    features: np.ndarray
    info: dict
    maps: dict  # activity, raw spectrum and priors


def evaluate_cuts(clip, model, heads, settings, cuts):
    refs, seconds = clip.info["refs"], clip.info["seconds"]
    proposal = clip.proposal
    scores = proposal.scores if model is None else marginal(probabilities(model, clip.features))
    data, hits, links = [], [], []
    for i, s in enumerate(STEMS):
        ref, other = refs[s], refs[STEMS[1-i]]
        silence = silent_windows(ref, clip.info["outside"][s], seconds)
        same = unisons(ref, other)
        data.append([])
        hits.append([])
        links.append([])
        for cut in cuts:
            events = render(i, proposal, scores, cut, seconds, clip.maps[s][0],
                            settings[s]["release"], heads[s], *clip.maps[s][1:])
            onset, full = matches(events, ref)
            _, cross = attribution(events, ref, other, onset)
            hits[i].append(set(onset))
            links[i].append(set(cross))
            data[i].append([len(ref), len(events), len(onset), len(full), len(same),
                            len(same.intersection(onset)), len(silence),
                            sum(int(t) in silence for t, _, _ in events)])
    # A cross-match counts as a duplicate only if the opposite output also hit it.
    dup = [[[len(g & p) for p in hits[1]] for g in links[0]],
           [[len(g & p) for p in links[1]] for g in hits[0]]]
    return np.array(data), np.array(dup)


def grid(clips, model, heads, settings, cuts):
    total = np.zeros((2, len(cuts), 8), dtype=np.int64)
    duplicate = np.zeros((2, len(cuts), len(cuts)), dtype=np.int64)
    for clip in clips:
        if not clip.key.startswith("train_"):
            raise ValueError("Training split only")
        counts, cross = evaluate_cuts(clip, model, heads, settings, cuts)
        total += counts
        duplicate += cross
    if not (total[:, 0, 0] > 0).all():
        raise ValueError("Missing development references")
    rows = []
    for a, g in enumerate(cuts):
        for b, p in enumerate(cuts):
            metrics = {}
            for i, s in enumerate(STEMS):
                n, k, hit, full, u, uh, duration, silent = map(int, total[i, (a, b)[i]])
                other_hits = int(total[1-i, (b, a)[i], 2])
                metrics[s] = dict(onset_f1=2*hit/(n+k), note_f1=2*full/(n+k),
                                  recall=hit/n, unison=uh/max(1, u),
                                  duplicate=int(duplicate[i, a, b])/max(1, other_hits),
                                  silent_per_min=60*silent/max(1, duration))
            rows.append(dict(cuts=dict(guitar=g, piano=p), metrics=metrics))
    return rows


def choose(rows, reference):
    """Prefer fewer duplicates at comparable recall, including real unisons."""
    for row in rows:
        penalty = value = 0.
        for s in STEMS:
            m, r = row["metrics"][s], reference["metrics"][s]
            # Penalize regressions beyond 1.5 pp recall, 2 pp unison and 0.5 pp note F1.
            for key, tolerance in (("recall", .015), ("unison", .02), ("note_f1", .005)):
                penalty += max(0., r[key]-tolerance-m[key])
            value += (.65*m["note_f1"] + .35*m["onset_f1"] - .12*m["duplicate"]
                      - .02*m["silent_per_min"]/(20+r["silent_per_min"]))
        row.update(score=value/2, shortfall=penalty, feasible=penalty == 0.)
    # If no pair passes, report the smallest shortfall, explicitly flagged for review.
    return max(rows, key=lambda r: (-r["shortfall"], r["score"]))


def calibrate(clips, keys, models, heads, settings):
    if [c.key for c in clips] != keys or len(set(keys)) != len(keys) or not keys:
        raise ValueError("Incomplete development panel")
    raw = grid(clips, None, heads, settings, RAW_CUTS)
    original = {s: settings[s]["threshold"] for s in STEMS}
    anchor = next(row for row in raw if row["cuts"] == original)
    report = {"joint": anchor, "recalibrated": choose(raw, anchor)}
    sweeps = {"recalibrated": raw}
    for name, model in models.items():
        sweeps[name] = grid(clips, model, heads, settings, POSTERIOR_CUTS)
        report[name] = choose(sweeps[name], anchor)
    return report, sweeps


def closest_recall(rows, reference):
    """Secondary comparison at the nearest joint recall on the development grid."""
    def distance(row):
        return sum(abs(row["metrics"][s]["recall"] - reference["metrics"][s]["recall"])
                   for s in STEMS)
    return min(rows, key=lambda row: (distance(row), -row["score"]))
