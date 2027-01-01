"""Joint decisions from the four frozen probabilities. No annotations at inference."""
from itertools import product

import numpy as np

from .instrument_errors import REPEAT, STEMS, TOL
from .joint_detector import GRID
from .joint_verifier import marginal, render


def rules(cuts):
    # A detector-anchored family can resolve leakage without moving single attacks.
    # The other family can recover misses, but must also pass the recall constraints.
    for both, repeat in product((.005, .02, .05, .09, .14, .20), (.04, .09)):
        yield dict(source="detector", both=both, repeat=repeat)
        for dg, dp in ((0., 0.), (.02, .02), (.04, .04), (0., .04), (.04, 0.)):
            yield dict(source="posterior", both=both, repeat=repeat,
                       cuts=dict(guitar=round(cuts["guitar"]+dg, 4), piano=round(cuts["piano"]+dp, 4)))


def anchors(proposal, settings):
    """Only previous strong peaks of the same instrument and pitch can support re-attacks."""
    raw = np.array([settings[s]["threshold"] for s in STEMS], dtype=np.float32)
    strong = (proposal.frames >= 0) & (proposal.scores >= raw)
    repeated = np.zeros_like(strong)
    for i in range(2):
        previous = {}
        for j in np.argsort(proposal.frames[:, i]):
            frame = proposal.frames[j, i]
            if frame < 0:
                continue
            pitch = proposal.midi[j]
            if pitch in previous:
                gap = (frame-previous[pitch])*GRID.frame_seconds
                repeated[j, i] = TOL < gap <= REPEAT
            if strong[j, i]:
                previous[pitch] = frame
    return strong, repeated


def decide(proposal, prob, context, rule):
    """Allow two accepted attacks only with explicit evidence for the shared class."""
    strong, repeated = context
    evidence = marginal(prob)
    bonus = repeated * rule["repeat"]
    if rule["source"] == "detector":
        keep = strong.copy()
    elif rule["source"] == "posterior":
        cuts = np.array([rule["cuts"][s] for s in STEMS])
        keep = (proposal.frames >= 0) & (evidence + bonus >= cuts)
        # A clipped sustain at t=0 is not evidence of a new attack.
        keep = np.where(proposal.frames == 0, strong, keep)
    else:
        raise ValueError("Unknown decision rule")
    contested = np.flatnonzero(keep.all(axis=1) & (prob[:, 3] < rule["both"]))
    # A repeat can influence ownership but never override the shared-class veto.
    left, right = (evidence[contested] + bonus[contested]).T
    piano = (right > left) | ((right == left) &
                             (proposal.scores[contested, 1] > proposal.scores[contested, 0]))
    keep[contested, (~piano).astype(int)] = False
    return keep


def render_mask(clip, mask, heads, settings, cache=None):
    """Decode after every distinct choice, including the frozen offset correction."""
    events = {}
    for i, s in enumerate(STEMS):
        key = (s, mask[:, i].tobytes())
        if cache is not None and key in cache:
            events[s] = cache[key]
        else:
            events[s] = render(i, clip.proposal, mask, .5, clip.info["seconds"],
                               clip.maps[s][0], settings[s]["release"], heads[s], *clip.maps[s][1:])
            if cache is not None:
                cache[key] = events[s]
    return events
