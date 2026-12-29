"""Compare end times at fixed pitch and onset. No reference is needed at inference."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .metrics import matched_notes


STEPS = 160
CHANNELS = 20
MIN_SECONDS = .023


def limits(events, seconds):
    """Never extend through a new attack on the same pitch or beyond the crop."""
    future = {}
    bounds = np.empty(len(events), dtype=np.float64)
    for i in reversed(range(len(events))):
        a, b, pitch = events[i]
        bounds[i] = future.get(pitch, seconds)
        if not a < bounds[i] or not a < b:
            raise ValueError("Invalid event order or duration")
        future[pitch] = a
    return bounds


def replace_ends(events, ends, seconds):
    bounds = limits(events, seconds)
    if len(events) != len(ends) or not np.isfinite(ends).all():
        raise ValueError("Expected one finite end per prediction")
    return [(a, min(cap.item(), max(a + MIN_SECONDS, float(end))), pitch)
            for (a, _, pitch), end, cap in zip(events, ends, bounds, strict=True)]


def simple(events, seconds, scale=1., bias=0.):
    """One affine duration correction per instrument, in seconds."""
    return replace_ends(events, [a + (b-a)*scale + bias for a, b, _ in events], seconds)


@dataclass
class Candidates:
    maps: np.ndarray
    times: np.ndarray
    valid: np.ndarray


def candidates(events, seconds, cfg, acoustic, activity, attack):
    """Sample pitch-aligned temporal evidence around each frozen prediction.

    Include context before the attack and beyond the proposed end. Long notes
    use a coarser grid. The existing end and the last legal time are candidates.
    """
    if acoustic.shape != (10, cfg.pitches, activity.shape[-1]) or activity.shape != attack.shape:
        raise ValueError("Misaligned offset features")
    start, end, pitch = np.asarray(events, dtype=np.float64).reshape(-1, 3).T
    start, end = start[:, None], end[:, None]
    cap = limits(events, seconds)[:, None]
    duration = end - start
    hop = cfg.frame_seconds
    step = np.maximum(hop, duration / 112)
    delta = np.arange(-8, STEPS-8)[None] * step
    times = start + delta
    original = np.minimum(end, cap)
    row = np.arange(len(events))
    times[row, np.abs(times-original).argmin(1)] = original[:, 0]
    # The first candidate reaching the cap remains eligible, later ones are context only.
    hits = times >= cap
    replace = hits & (hits.cumsum(1) == 1)
    times = np.where(replace, cap, times)
    valid = (times >= np.minimum(start + MIN_SECONDS, cap)) & (times <= cap)
    valid[row, np.abs(times-original).argmin(1)] = True
    idx = np.rint(times/hop).astype(int).clip(0, activity.shape[-1]-1)
    p = pitch.astype(int)[:, None] - cfg.midi_min
    within = (times >= 0) & (times < seconds)
    # Keep the full acoustic tail visible even if a re-attack limits the choices.
    local = np.concatenate((acoustic, activity[None], attack[None]), axis=0)
    local = local[:, p, idx].transpose(1, 0, 2) * within[:, None]
    extra = np.stack(np.broadcast_arrays(
        np.tanh((times-start)/.25), np.tanh((times-original)/.12),
        np.tanh((cap-times)/.15), np.log1p(duration*10), (pitch[:, None]-60)/36,
        np.log1p(np.maximum(times-start, 0)*10), valid, within), axis=1)
    maps = np.concatenate((local, extra), axis=1).astype(np.float16)
    if not np.isfinite(maps).all() or not valid.any(1).all():
        raise ValueError("Invalid offset grid")
    return Candidates(maps, times, valid)


def targets(grid, events, refs, seconds):
    """Supervise onset matches only. Exclude censored MIDI intervals at both edges."""
    pairs = [(i, j) for i, j in matched_notes(events, refs, offset_ratio=None)
             if refs[i][0] > 0 and refs[i][1] < seconds - 1e-5]
    rows = np.array([j for i, j in pairs], dtype=int)
    truth = np.asarray([refs[i] for i, j in pairs]).reshape(-1, 3)
    tolerance = np.maximum(.05, .2*(truth[:, 1]-truth[:, 0]))
    error = np.abs(grid.times[rows] - truth[:, 1, None]) / tolerance[:, None]
    # A re-attack or a very long sustain may make a hit impossible.
    good = (error <= 1) & grid.valid[rows]
    keep = good.any(1)
    score = .8*good + .2*np.exp(-.5*error**2)
    return rows[keep], score[keep].astype(np.float32)


class OffsetHead(nn.Module):
    """Per-note, noncausal temporal network predicting the utility of each end."""
    def __init__(self):
        super().__init__()
        self.input = nn.Conv1d(CHANNELS, 48, 1)
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.Conv1d(48, 48, 5, padding=d*2, dilation=d), nn.BatchNorm1d(48),
            nn.GELU(), nn.Dropout(.1), nn.Conv1d(48, 48, 1)) for d in (1, 2, 4, 8, 16))
        self.output = nn.Conv1d(48, 1, 1)

    def forward(self, maps):
        x = self.input(maps)
        for block in self.blocks:
            x = x + block(x)
        return self.output(x).squeeze(1)


def offset_loss(logits, target, valid):
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return ((loss*valid).sum(1) / valid.sum(1).clamp_min(1)).mean()


@torch.no_grad()
def choose(head, maps, valid):
    head.eval()
    device = next(head.parameters()).device
    choices = []
    for i in range(0, len(maps), 256):
        x = torch.as_tensor(maps[i:i+256], device=device, dtype=torch.float32)
        mask = torch.as_tensor(valid[i:i+256], device=device)
        logits = head(x)
        if not torch.isfinite(logits).all() or not mask.any(1).all():
            raise ValueError("Invalid scores or empty candidate set")
        choices.append(logits.masked_fill(~mask, -torch.inf).argmax(1).cpu())
    return torch.cat(choices).numpy() if choices else np.empty(0, dtype=int)


def learned(head, grid, events, seconds):
    indices = choose(head, grid.maps, grid.valid)
    return replace_ends(events, grid.times[np.arange(len(indices)), indices], seconds)
