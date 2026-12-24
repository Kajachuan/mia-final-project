"""Aligned Slakh source groups and non-destructive bass diagnostics."""
import numpy as np
import soundfile as sf

from .eval_slakh import audio_file
from .slakh import source_dir


def isolated(track, meta, stem, start, frames, rate):
    """Sum exactly the sources used for this instrument at the mixed crop's offset."""
    directory = source_dir(track, meta.get("audio_dir", "stems"))
    signal = np.zeros(frames, np.float32)
    found = False
    for key, row in meta["stems"].items():
        if str(row.get("inst_class", "")).lower() != stem or row.get("is_drum", False):
            continue
        try:
            path = audio_file(directory / key)
        except FileNotFoundError:
            return None  # Exclude partial source groups from both arms.
        with sf.SoundFile(path) as src:
            if src.samplerate != rate:
                return None
            if start < len(src):
                src.seek(start)
                samples = src.read(frames, dtype="float32", always_2d=True).mean(axis=1)
                signal[:len(samples)] += samples
        found = True
    return signal if found and np.any(signal) else None


def bass_alignment(audio, rate, events, *, outside_only=False):
    """Spectral peak nearest a labelled fundamental or its octave in isolated notes.

    A loud harmonic need not be the fundamental. Report evidence, never relabel.
    """
    votes = {"-12": 0, "0": 0, "+12": 0}
    for start, stop, pitch in events:
        if outside_only and 28 <= pitch <= 67:
            continue
        start = max(0., start)
        if stop - start < .18 or sum(a < stop and b > start for a, b, _ in events) != 1:
            continue
        part = audio[round((start + .03) * rate):round(min(stop, start + .53) * rate)]
        if len(part) < 2 or np.max(np.abs(part)) < 1e-5:
            continue
        spec = np.abs(np.fft.rfft(part * np.hanning(len(part)), n=rate))
        f0 = 440 * 2 ** ((pitch - 69) / 12)
        if 2 * f0 >= rate / 2:
            continue
        strengths = [spec[max(1, round(f*.97)-2):round(f*1.03)+3].max()
                     for f in (f0/2, f0, 2*f0)]
        votes[("-12", "0", "+12")[int(np.argmax(strengths))]] += 1
    return votes


def bass_crop_audit(signal, rate, events):
    """Keep the MIDI labels intact. Isolated harmonics alone cannot establish pitch."""
    outside = [int(p) for _, _, p in events if not 28 <= p <= 67]
    result = {"outside_pitches": outside, "source_available": signal is not None}
    if signal is not None:
        result["votes"] = bass_alignment(signal, rate, events)
        result["outside_votes"] = bass_alignment(signal, rate, events, outside_only=True)
    return result
