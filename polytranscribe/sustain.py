"""Frozen, pitch-local evidence for releases and re-attacks from a single mix."""
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from .instrument_errors import REPEAT, STEMS, TOL
from .joint_detector import GRID
from .joint_verifier import marginal, probabilities, render
from .offsets import limits, replace_ends
from .stems import config_for_stem
from .unison_decision import anchors, decide
from .verifier_training import VARIANTS


def consensus(original, left, right):
    """Remove a proposal only if both restricted masks remove it."""
    if any(x.shape != original.shape or np.any(x & ~original) for x in (left, right)):
        raise ValueError("Expected subsets of the original detector")
    return left | right


def proposals(clip, settings, models, decisions):
    context = anchors(clip.proposal, settings)
    masks = {"joint": context[0]}
    scores = dict(joint=clip.proposal.scores, midi=clip.proposal.midi, frames=clip.proposal.frames)
    for name in VARIANTS:
        p = probabilities(models[name], clip.features)
        scores[name+"_classes"] = p
        scores[name] = marginal(p)
        masks["resolved_"+name] = decide(clip.proposal, p, context, decisions[name]["rule"])
    masks["agreement"] = consensus(context[0], masks["resolved_verified"], masks["resolved_energy"])
    return masks, scores


def envelope(acoustic):
    # Log spectral maps share a normalization. Keep both the fundamental and overtones.
    return .6*acoustic[0].astype(np.float32) + .4*acoustic[1].astype(np.float32)


def rearticulate(clip, i, original, scores, *, recover, suppress):
    """Respect paired decisions. Require a previous accepted attack, with no cascading rescues."""
    stem = STEMS[i]
    cfg = config_for_stem(stem)
    q = clip.proposal
    out = original[:, i].copy()
    if not recover and not suppress:
        return out
    level, acoustic, (prior, attack) = clip.maps[stem]
    spectrum = envelope(acoustic)
    frames = q.frames[:, i]
    confidence = np.stack([scores[n][:, i] for n in VARIANTS])
    # Block both members of a disputed pair, as well as nearby cross-instrument peaks.
    occupied = {}
    for j in np.flatnonzero(original[:, 1-i]):
        occupied.setdefault(q.midi[j], []).append(q.frames[j, 1-i])
    next_frame, future = {}, {}
    order = np.argsort(frames)
    for j in order[::-1]:
        pitch = q.midi[j]
        future[j] = next_frame.get(pitch, np.inf)
        if out[j]:
            next_frame[pitch] = frames[j]
    previous, last_added = {}, {}
    for j in order:
        f, pitch = int(frames[j]), q.midi[j]
        if f < 0:
            continue
        gap = (f-previous.get(pitch, -np.inf))*cfg.frame_seconds
        if (.08 <= gap <= REPEAT and f >= 6
                and not any(abs(f-t)*cfg.frame_seconds <= TOL for t in occupied.get(pitch, ()))):
            p = int(pitch)-cfg.midi_min
            prior_peak = attack[p, f-2:f+4].max()
            rise = spectrum[p, f:f+5].max() - spectrum[p, f-6:f-2].min()
            valley = level[p, f-6:f-1].min()
            continuous = min(valley, prior[p, f-6:f-1].mean())
            if (out[j] and suppress and confidence[:, j].max() < suppress
                    and continuous >= .55 and prior_peak < .45 and rise < .12):
                out[j] = False
            elif (not out[j] and recover and confidence[:, j].min() >= recover
                  and q.scores[j, i] >= .45 and prior_peak >= .35 and (rise >= .15 or valley < .35)
                  and (future[j]-f)*cfg.frame_seconds >= .08
                  and (f-last_added.get(pitch, -np.inf))*cfg.frame_seconds >= .08):
                out[j] = True
                last_added[pitch] = f
                continue
        if out[j]:
            previous[pitch] = f
    return out


def sustain(events, maps, stem, seconds, *, level_cut, fraction):
    """Follow continuous pitch evidence beyond an early prediction up to the next attack."""
    if not events or not fraction:
        return list(events)
    hop = GRID.frame_seconds
    cfg = config_for_stem(stem)
    level, acoustic, (prior, _) = maps
    # Bridge only brief dips (up to four frames). No extension across a sustained gap.
    activity = maximum_filter1d(.65*level.astype(np.float32) + .35*prior, size=5, axis=-1)
    power = uniform_filter1d(envelope(acoustic), size=5, axis=-1)
    ends = []
    for (a, b, pitch), cap in zip(events, limits(events, seconds), strict=True):
        end = b
        if a > 0 and cap-a >= .42 and b-a >= .14 and cap-b >= .05:
            p = pitch-cfg.midi_min
            start = int(round(a/hop))
            stop = min(power.shape[-1], int(np.ceil(cap/hop)))
            anchor = power[p, start:min(stop, start+12)].max()
            # Use the local pre-attack floor to avoid treating another pitch's tail as sustain.
            floor = power[p, max(0, start-10):start+1].min()
            threshold = anchor - max(.28, .80*(anchor-floor))
            supported = (activity[p, start:stop] >= level_cut) & (power[p, start:stop] >= threshold)
            drop = np.flatnonzero(~supported[5:])
            edge = min(cap, (start+5+int(drop[0]))*hop) if len(drop) else cap
            if edge-a >= .42 and edge-b >= .05:
                end = b + fraction*(edge-b)
        ends.append(end)
    return replace_ends(events, ends, seconds)


def decode(clip, i, keep, head, settings):
    stem = STEMS[i]
    mask = np.zeros_like(clip.proposal.frames, dtype=bool)
    mask[:, i] = keep
    level, acoustic, priors = clip.maps[stem]
    return render(i, clip.proposal, mask, .5, clip.info["seconds"], level,
                  settings[stem]["release"], head, acoustic, priors)
