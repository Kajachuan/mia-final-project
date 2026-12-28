"""Filter decoded upper-bass proposals using only signals accessible at inference."""
import numpy as np
import torch
from torch import nn

from .model import MixBassAdapter


FIRST = MixBassAdapter.FIRST
VERSION = "bass_note_verifier_v1"
WIDTH = 52


def features(events, maps, note, attack, cfg):
    """Use the same event spans, acoustic contrast and bass context at train and test."""
    if (maps.shape != (30, *note.shape) or note.shape != attack.shape
            or note.shape[0] != cfg.pitches or FIRST - cfg.midi_min < 24):
        raise ValueError("Incompatible verifier inputs")
    output = []
    first = FIRST - cfg.midi_min
    radius = max(1, round(.05 / cfg.frame_seconds))
    for start, stop, pitch in events:
        if pitch < FIRST:
            continue
        i = int(pitch) - cfg.midi_min
        a, b = round(start / cfg.frame_seconds), round(stop / cfg.frame_seconds)
        if not (first <= i < cfg.pitches and 0 <= a < b <= note.shape[1]):
            raise ValueError("Invalid upper-bass event")
        # The original encoder supplies native maps, then the shifted bass and mix.
        span = slice(a, b)
        edge = slice(max(0, a-radius), a+radius+1)
        before = slice(max(0, a-radius), max(a, 1))
        after = slice(max(b-1, 0), b+radius)
        p = note[i, span]
        lower = note[:first, span]
        row = [pitch-FIRST, np.log(stop-start), p.mean(), p.max(), p.min(),
               note[i, before].mean(), note[i, after].mean(), attack[i, edge].max(),
               attack[i, span].mean(), lower.max(), lower.max(0).mean(),
               (lower >= .5).sum(0).mean()]
        for d in (12, 19, 24):
            row.extend([note[i-d, span].mean(), note[i-d, span].max(), attack[i-d, edge].max()])
        row.append(note[first:, span].sum(0).mean())
        for block in (0, 10, 20):
            x = maps[block:block+10]
            values = x[:, i, span].mean(1)
            row.extend([*values[[0, 1, 2, 4, 5, 6, 7]], x[0, i, edge].max() - x[0, i, before].mean(),
                        values[0]-x[0, i-12, span].mean(), values[0]-x[0, i-19, span].mean()])
        output.append(row)
    result = torch.tensor(output, dtype=torch.float32).reshape(len(output), WIDTH)
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite verifier features")
    return result


class Verifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))
        self.net = nn.Sequential(nn.Linear(WIDTH, 32), nn.GELU(), nn.Dropout(.2),
                                 nn.Linear(32, 12), nn.GELU(), nn.Linear(12, 1))

    def forward(self, x):
        return self.net(((x-self.center)/self.scale).clamp(-6, 6)).squeeze(-1)


def filter_notes(events, scores, threshold):
    if len(scores) != sum(p >= FIRST for _, _, p in events):
        raise ValueError("Unaligned verifier scores")
    values = iter(scores)
    return [e for e in events if e[2] < FIRST or next(values) >= threshold]


@torch.no_grad()
def verify(events, maps, note, attack, cfg, payload):
    if payload["version"] != VERSION or not 0 <= payload["threshold"] <= 1:
        raise ValueError("Invalid bass verifier")
    model = Verifier()
    model.load_state_dict(payload["state"])
    scores = model.eval()(features(events, maps, note, attack, cfg)).sigmoid().tolist()
    return filter_notes(events, scores, payload["threshold"])
