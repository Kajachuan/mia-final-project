"""Four-way verification of coincident guitar/piano proposals from one mixture."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .instrument_errors import STEMS
from .joint_detector import GRID, align, decode, peaks
from .metrics import matched_notes
from .offsets import candidates, learned
from .stems import config_for_stem


FLOOR = .35
CONTEXT = np.arange(-10, 16)
ENERGY = 6
CHANNELS = 34 + 4 + 5 + ENERGY


def relative_energy(mix, rate, estimates, estimate_rate, frames):
    """Local and clip ratios before per-stem peak normalization, plus local mix level."""
    times = np.arange(frames) * GRID.frame_seconds

    def power(signal, sr):
        y = np.asarray(signal, dtype=np.float64)
        if y.ndim != 1 or not len(y) or not np.isfinite(y).all():
            raise ValueError("Invalid signal")
        acc = np.r_[0., np.cumsum(y*y)]
        left, right = [np.rint((times+t)*sr).astype(int).clip(0, len(y)) for t in (-.035, .035)]
        return (acc[right]-acc[left])/np.maximum(1, right-left), acc[-1]/len(y)

    def ratio(a, b):
        return np.clip(np.log10((a+1e-12)/(b+1e-12))/6, -1., 1.)

    local, total = power(mix.mean(axis=1), rate)
    rows = [ratio(local, total)]
    for stem in STEMS:
        channel, avg = power(estimates[stem].mean(0).detach().cpu().numpy(), estimate_rate)
        rows.extend([ratio(channel, local), np.full(frames, ratio(avg, total))])
    rows.append(rows[1]-rows[3])
    return np.asarray(rows, np.float32)


@dataclass
class Proposals:
    midi: np.ndarray
    frames: np.ndarray  # N x 2, -1 means no candidate for this instrument
    scores: np.ndarray

    def selected(self, i, confidence, cut):
        cfg = config_for_stem(STEMS[i])
        keep = (self.frames[:, i] >= 0) & (confidence[:, i] >= cut)
        return sorted((int(p)-cfg.midi_min, int(f))
                      for p, f in zip(self.midi[keep], self.frames[keep, i]))

    def targets(self, refs):
        # One-to-one matching per output. 0 neither, 1 guitar, 2 piano, 3 both.
        target = np.zeros(len(self.midi), dtype=np.int64)
        for i, s in enumerate(STEMS):
            indices = np.flatnonzero(self.frames[:, i] >= 0)
            events = [(self.frames[j, i]*GRID.frame_seconds,
                       (self.frames[j, i]+1)*GRID.frame_seconds, int(self.midi[j])) for j in indices]
            for _, pos in matched_notes(events, refs[s], offset_ratio=None):
                target[indices[pos]] |= 1 << i
        return target


def propose(maps, seconds):
    """Pair nearby peaks once, retaining each original frame and every re-attack."""
    by_pitch = {}
    for i, s in enumerate(STEMS):
        p = peaks(*maps[s])
        for pitch, f, score in zip(p.pitch, p.frame, p.score):
            if score >= FLOOR and f*GRID.frame_seconds < seconds:
                key = int(pitch)+config_for_stem(s).midi_min
                by_pitch.setdefault(key, [{}, {}])[i][int(f)] = float(score)
    notes, frames, scores = [], [], []
    for pitch, (g, p) in sorted(by_pitch.items()):
        # Closest available counterpart within 50 ms, with deterministic ties.
        edges = sorted((abs(a-b), a, b) for a in g for b in p
                       if abs(a-b)*GRID.frame_seconds <= .05)
        pairs, taken = {}, set()
        for _, a, b in edges:
            if a not in pairs and b not in taken:
                pairs[a] = b
                taken.add(b)
        group = [(a, pairs.get(a, -1)) for a in g] + [(-1, b) for b in p if b not in taken]
        for a, b in group:
            notes.append(pitch)
            frames.append((a, b))
            scores.append((g.get(a, 0.), p.get(b, 0.)))
    return Proposals(np.asarray(notes, int), np.asarray(frames, int).reshape(-1, 2),
                     np.asarray(scores, np.float32).reshape(-1, 2))


def evidence(x, maps, proposals, energy):
    """N x channels x time. All channels are available before reference matching."""
    midi, frames = proposals.midi, proposals.frames
    anchor = frames.max(1)
    t = anchor[:, None]+CONTEXT
    idx = t.clip(0, x.shape[-1]-1)
    pitch = midi[:, None]-GRID.midi_min
    channels = [x[:, pitch, idx]]
    for s in STEMS:
        channels.append(align(s, np.stack(maps[s]))[:, pitch, idx])
    channels.extend([np.broadcast_to(((midi-60)/40.)[None, :, None], (1, *t.shape)),
                     np.broadcast_to(proposals.scores.T[:, :, None], (2, *t.shape)),
                     (frames.T[:, :, None] == t) & (frames.T[:, :, None] >= 0),
                     energy[:, idx]])
    y = np.concatenate(channels).transpose(1, 0, 2)
    y *= ((t >= 0) & (t < x.shape[-1]))[:, None]
    if y.shape != (len(midi), CHANNELS, len(CONTEXT)) or not np.isfinite(y).all():
        raise ValueError("Invalid verifier input")
    return y.astype(np.float16)


class Verifier(nn.Module):
    """Identical initialization for both arms. Mask relative energy in the ablation."""
    def __init__(self, energy):
        super().__init__()
        self.energy = energy
        self.net = nn.Sequential(
            nn.Conv1d(CHANNELS, 48, 1), nn.GELU(),
            nn.Conv1d(48, 48, 5, padding=2), nn.GroupNorm(6, 48), nn.GELU(),
            nn.Conv1d(48, 48, 5, dilation=2, padding=4), nn.GELU(),
            nn.AdaptiveAvgPool1d(3), nn.Flatten(), nn.Dropout(.15), nn.Linear(144, 4))

    def forward(self, x):
        if not self.energy:
            x = x.clone()
            x[:, -ENERGY:] = 0
        return self.net(x)


@torch.no_grad()
def probabilities(model, features):
    if not len(features):
        return np.empty((0, 4), np.float32)
    device = next(model.parameters()).device
    x = torch.as_tensor(features, dtype=torch.float32, device=device)
    model.eval()
    result = torch.cat([model(chunk).softmax(1) for chunk in x.split(1024)])
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite verifier prediction")
    return result.cpu().numpy()


def marginal(prob):
    # Both probabilities can be high on true unisons.
    return prob[:, 1:3] + prob[:, 3:4]


def render(i, proposal, confidence, cutoff, seconds, activity, release, head, raw, priors):
    cfg = config_for_stem(STEMS[i])
    chosen = proposal.selected(i, confidence, cutoff)
    events = decode(activity, chosen, cfg, seconds, release)
    grid = candidates(events, seconds, cfg, raw, *priors)
    corrected = learned(head, grid, events, seconds)
    if [(t, p) for t, _, p in corrected] != [(t, p) for t, _, p in events]:
        raise ValueError("Offset correction altered attacks")
    return corrected
