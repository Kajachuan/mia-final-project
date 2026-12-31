"""Joint activity/attack detection from a mixture, its two estimates and frozen scores."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter1d
import torch
from torch import nn
import torch.nn.functional as F

from .features import CLEAN_MAPS
from .instrument_errors import STEMS
from .model import ResidualBlock
from .stems import config_for_stem


GRID = config_for_stem("piano")
CHANNELS = 34


def region(stem):
    cfg = config_for_stem(stem)
    start = cfg.midi_min - GRID.midi_min
    return slice(start, start + cfg.pitches)


def align(stem, values):
    if values.shape[-2] != config_for_stem(stem).pitches:
        raise ValueError("Pitch range mismatch")
    full = np.zeros((*values.shape[:-2], GRID.pitches, values.shape[-1]), dtype=values.dtype)
    full[..., region(stem), :] = values
    return full


def pack(mixture, estimates, priors):
    """Map all sources to the same MIDI grid. Never accept clean targets here."""
    if mixture.ndim != 3 or mixture.shape[:2] != (10, GRID.pitches):
        raise ValueError("Invalid mixture")
    audio = [mixture, *(align(s, estimates[s]) for s in STEMS)]
    # Keep logit evidence even below the old decoding threshold. Gaps in the
    # guitar range are masked separately by the network and loss.
    scores = []
    for task in (0, 1):
        for s in STEMS:
            p = np.clip(priors[s][task], 1e-6, 1-1e-6)
            scores.append(align(s, np.clip(np.log(p/(1-p)), -6, 6)/6))
    x = np.concatenate([*audio, np.stack(scores)]).astype(np.float16)
    if x.shape != (CHANNELS, GRID.pitches, mixture.shape[-1]) or not np.isfinite(x).all():
        raise ValueError("Invalid joint feature maps")
    return x


def valid_pitches():
    mask = torch.zeros((2, GRID.pitches, 1), dtype=torch.bool)
    for i, s in enumerate(STEMS):
        mask[i, region(s)] = True
    return mask


class JointDetector(nn.Module):
    """Shared two-instrument context with independent, polyphonic output logits."""
    def __init__(self):
        super().__init__()
        self.register_buffer("ranges", valid_pitches(), persistent=False)
        self.register_buffer("pitch", torch.linspace(-1, 1, GRID.pitches)[None, :, None],
                             persistent=False)
        self.front = nn.Sequential(nn.Conv2d(CHANNELS + 3, 32, 1), nn.GELU(),
                                   ResidualBlock(32, 1), ResidualBlock(32, 2))
        self.octaves = nn.Conv2d(32, 32, 3, dilation=(12, 1), padding=(12, 1))
        self.context = nn.Sequential(ResidualBlock(32, 4), ResidualBlock(32, 8))
        self.onset = nn.Conv2d(32, 2, 1)
        self.activity = nn.Sequential(nn.Conv2d(34, 32, 3, padding=1), nn.GELU(),
                                      nn.Conv2d(32, 2, 1))
        self.spectrum = nn.Conv2d(32, 2*len(CLEAN_MAPS), 1)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:3] != (CHANNELS, GRID.pitches):
            raise ValueError("Expected joint pitch features")
        pos = torch.cat((self.ranges.float(), self.pitch)).expand(len(x), -1, -1, x.size(-1))
        h = self.front(torch.cat((x, pos), dim=1))
        h = self.context(h + self.octaves(h))
        # Soft priors, not a candidate mask. A missed pitch can still be proposed.
        attack = self.onset(h) + 3*x[:, -2:]
        level = self.activity(torch.cat((h, attack.sigmoid()), dim=1)) + 3*x[:, -4:-2]
        spectrum = self.spectrum(h).unflatten(1, (2, len(CLEAN_MAPS)))
        return level, attack, spectrum


def losses(outputs, y, onset, valid, clean=None, available=None):
    level, attack, spectrum = outputs
    mask = valid[:, None, None, :] & valid_pitches().to(valid.device)

    def mean(x, keep):
        return x.masked_fill(~keep, 0.).sum() / keep.sum().clamp_min(1)

    def detection(logits, target, weight):
        # Emphasize strong false positives, including notes of the other instrument.
        strength = target*weight + (1-target)*(1 + 5*logits.detach().sigmoid().square())
        values = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        return mean(values*strength, mask)

    aux = level.new_zeros(())
    if clean is not None:
        keep = mask & available[:, :, None, None]
        error = F.smooth_l1_loss(spectrum, clean, reduction="none").mean(2)
        aux = mean(error*(1+4*y), keep)
    return detection(level, y, 10.), detection(attack, onset, 52.), aux


@dataclass
class Peaks:
    pitch: np.ndarray
    frame: np.ndarray
    score: np.ndarray


def peaks(activity, attack, floor=.12):
    """Require local activity support but allow attacks outside old note segments."""
    if activity.shape != attack.shape or not np.isfinite(activity).all() or not np.isfinite(attack).all():
        raise ValueError("Invalid detector output")
    peak = maximum_filter1d(attack, 9, axis=1, mode="constant")
    # Reward activity from the attack through the following four frames.
    support = maximum_filter1d(activity, 5, axis=1, origin=-2, mode="constant")
    confidence = attack * np.sqrt(support)
    maxima = (attack == peak) & (confidence >= floor)
    maxima[:, 1:] &= attack[:, 1:] > attack[:, :-1]
    # Match a possible held note at the start of the excerpt only with strong support.
    carried = (activity[:, 0] >= .65) & ~maxima[:, :5].any(1)
    maxima[carried, 0] = True
    confidence[carried, 0] = activity[carried, 0]
    pitch, frame = np.nonzero(maxima)
    return Peaks(pitch, frame, confidence[pitch, frame])


def select(peaks, threshold, cfg, seconds):
    indices = np.flatnonzero((peaks.score >= threshold) &
                             (peaks.frame*cfg.frame_seconds < seconds))
    return [(int(peaks.pitch[i]), int(peaks.frame[i])) for i in indices]


def decode(activity, selected, cfg, seconds, release):
    """End a note at a sustained decline, the next same-pitch attack or the crop."""
    hop = cfg.frame_seconds
    held = maximum_filter1d(activity, 3, axis=1, mode="nearest") >= release
    future, ends, events = {}, {}, []
    for pitch, frame in reversed(selected):
        if pitch not in ends:
            ends[pitch] = np.flatnonzero(np.r_[~held[pitch], True])
        cuts = ends[pitch]
        # Allow a short lag between the attack and steady activation.
        first = frame + int(np.argmax(activity[pitch, frame:frame+5]))
        end = int(cuts[np.searchsorted(cuts, first)])
        stop = min(max(frame+3, end-1)*hop, future.get(pitch, seconds))
        start = frame*hop
        if not 0 <= start < stop <= seconds:
            raise ValueError("Invalid joint note interval")
        events.append((start, stop, pitch+cfg.midi_min))
        future[pitch] = start
    return sorted(events)


@torch.no_grad()
def predict(model, x):
    device = next(model.parameters()).device
    tensor = torch.as_tensor(x, dtype=torch.float32, device=device)
    level, attack, _ = model.eval()(tensor[None])
    return {s: (level[0, i, region(s)].sigmoid().cpu().numpy(),
                attack[0, i, region(s)].sigmoid().cpu().numpy())
            for i, s in enumerate(STEMS)}


def detect(model, x, settings, seconds):
    output = predict(model, x)
    events = {}
    for s, (activity, attack) in output.items():
        cfg = config_for_stem(s)
        chosen = select(peaks(activity, attack), settings[s]["threshold"], cfg, seconds)
        events[s] = decode(activity, chosen, cfg, seconds, settings[s]["release"])
    return events
