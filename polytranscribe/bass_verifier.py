"""Filter decoded upper-bass proposals using only signals accessible at inference."""
import numpy as np
import torch
from torch import nn

from .model import MixBassAdapter, predict_in_chunks


FIRST = MixBassAdapter.FIRST
VERSION = "bass_note_verifier_v1"
WIDTH = 52
INSTRUMENT_VERSION = "bass_note_verifier_v2"
INSTRUMENTS = ("guitar", "piano")
OFFSETS = (0, -12)
CONTEXT_WIDTH = WIDTH + len(INSTRUMENTS)*len(OFFSETS)*5


@torch.no_grad()
def predict_instrument(model, maps, device, stem, cfg, threshold):
    """Run the same frozen network and note/attack heads used at inference."""
    if stem not in INSTRUMENTS or maps.ndim != 3 or maps.shape[:2] != (10, cfg.pitches):
        raise ValueError("Invalid companion instrument maps")
    x = torch.as_tensor(maps, dtype=torch.float32)
    notes, onsets = predict_in_chunks(model, x[None], device, stem=stem)
    return notes[0].numpy(), onsets[0].sigmoid().numpy(), cfg, threshold


def add_instruments(x, events, predictions, cfg, frames):
    """Append guitar and piano evidence in output MIDI coordinates, even on the -12 grid."""
    if predictions is None or set(predictions) != set(INSTRUMENTS):
        raise ValueError("Both guitar and piano predictions are required")
    high = [e for e in events if e[2] >= FIRST]
    if x.shape != (len(high), WIDTH):
        raise ValueError("Mismatched bass proposals")
    blocks = [x]
    for stem in INSTRUMENTS:
        notes, attacks, other, threshold = predictions[stem]
        if (other.frame_seconds != cfg.frame_seconds or notes.shape != attacks.shape
                or notes.ndim != 2 or notes.shape[0] != other.pitches
                or abs(notes.shape[1]-frames) > 1 or not notes.shape[1]
                or not 0 < threshold <= 1):
            raise ValueError(f"Unaligned {stem} predictions")
        # A one-sample resampling difference can straddle the last hop.
        n = notes.shape[1]
        radius = max(1, round(.05 / cfg.frame_seconds))
        values = np.zeros((len(high), len(OFFSETS), 5), dtype=np.float32)
        for j, (start, end, pitch) in enumerate(high):
            left = min(round(start / cfg.frame_seconds), n-1)
            right = min(round(end / cfg.frame_seconds), n)
            for k, offset in enumerate(OFFSETS):
                i = int(pitch)+offset-other.midi_min
                if 0 <= i < other.pitches:
                    p = notes[i, left:right]
                    onset = attacks[i, max(0, left-radius):left+radius+1]
                    # The availability flag distinguishes silence from out-of-range pitches.
                    values[j, k] = (1., p.mean(), p.max(), (p >= threshold).mean(), onset.max())
        if not np.isfinite(values).all():
            raise ValueError("Invalid instrument probabilities")
        blocks.append(torch.from_numpy(values).flatten(1))
    return torch.cat(blocks, dim=1)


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
    def __init__(self, width=WIDTH):
        super().__init__()
        if width not in (WIDTH, CONTEXT_WIDTH):
            raise ValueError("Unexpected verifier width")
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.net = nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Dropout(.2),
                                 nn.Linear(32, 12), nn.GELU(), nn.Linear(12, 1))

    def forward(self, x):
        return self.net(((x-self.center)/self.scale).clamp(-6, 6)).squeeze(-1)


def filter_notes(events, scores, threshold):
    if len(scores) != sum(p >= FIRST for _, _, p in events):
        raise ValueError("Unaligned verifier scores")
    values = iter(scores)
    return [e for e in events if e[2] < FIRST or next(values) >= threshold]


@torch.no_grad()
def verify(events, maps, note, attack, cfg, payload, predictions=None):
    if payload["version"] not in (VERSION, INSTRUMENT_VERSION) or not 0 <= payload["threshold"] <= 1:
        raise ValueError("Invalid bass verifier")
    x = features(events, maps, note, attack, cfg)
    if payload["version"] == INSTRUMENT_VERSION:
        x = add_instruments(x, events, predictions, cfg, note.shape[1])
    model = Verifier(x.size(1))
    model.load_state_dict(payload["state"])
    scores = model.eval()(x).sigmoid().tolist()
    return filter_notes(events, scores, payload["threshold"])
