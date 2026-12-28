"""Diagnostic spectral evidence for Slakh notes, including simultaneous sources.

Never move a MIDI label. Compare unnormalised signals in identical windows.
These narrow-band levels include any coincident energy, not source attribution.
"""
from math import gcd

import numpy as np
from scipy.signal import resample_poly

RATE = 11025
FFT = 4096
SHIFTS = (-24, -12, 0, 12)
HARMONICS = np.arange(1, 7)


def mono(signal, rate):
    x = np.asarray(signal, dtype=np.float32)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid audit waveform")
    g = gcd(RATE, rate)
    return resample_poly(x, RATE // g, rate // g) if rate != RATE else x


def hz(pitch):
    return 440. * 2. ** ((pitch - 69.) / 12.)


def overlap(event, notes):
    start, stop, pitch = event
    return sorted({p for a, b, p in notes if a < stop and b > start and p != pitch})


def spectra(bank, start, stop):
    """One to five Hann windows fully inside the event. Use the same gain for all stems."""
    shortest = min(map(len, bank.values()))
    if max(map(len, bank.values())) - shortest > 2:
        raise ValueError("Misaligned audit stems")
    left = max(0, round(start * RATE))
    end = min(shortest, round(stop * RATE))
    size = min(round(.16 * RATE), end - left)
    if size < .06 * RATE:
        return None
    count = min(5, 1 + int((end - left - size) / (.04 * RATE)))
    offsets = np.linspace(left, end - size, count).round().astype(int)
    window = np.hanning(size)
    samples = np.stack([[x[i:i+size] for i in offsets] for x in bank.values()])
    amplitude = abs(np.fft.rfft(samples * window, n=FFT, axis=2)) * (2. / window.sum())
    return offsets, size, 20 * np.log10(np.maximum(1e-6, amplitude))


def band(db, freq, resolution):
    """Peak amplitude and local prominence over two flanking frequency bands."""
    width = max(resolution * .65, freq * .015)
    delta = np.abs(np.arange(db.shape[-1]) * RATE / FFT - freq)
    nearby = (delta >= width + 1.7 * resolution) & (delta <= width + 3.7 * resolution)
    peak = db[..., delta <= width].max(axis=-1)
    return peak, peak - np.median(db[..., nearby], axis=-1)


def measure(bank, event, others=()):
    """Score the first signal against competing same-source MIDI notes at each shift.

    A harmonic shared with any simultaneous candidate is not independent evidence.
    Require a prominent fundamental plus a second partial, and abstain on octave ties.
    """
    start, stop, pitch = event
    spec = spectra(bank, start, stop)
    if spec is None:
        return "short", []
    offsets, size, db = spec
    resolution = RATE / size
    windows = [(i / RATE, (i + size) / RATE) for i in offsets]
    rows = []
    for shift in SHIFTS:
        fundamental = hz(pitch + shift)
        # Assume a common tuning within one rendered source, never across instruments.
        competing = [(a, b, hz(p + shift)) for a, b, p in others
                     if a < stop and b > start and p != pitch]
        peaks, contrasts, free = [], [], []
        for harmonic in HARMONICS:
            f = fundamental * harmonic
            if f >= RATE / 2 - 200:
                break
            peak, contrast = band(db, f, resolution)
            peaks.append(peak)
            contrasts.append(contrast[0])
            # Include high-order harmonics of low simultaneous fundamentals.
            conflicts = [(a, b) for a, b, other in competing
                         if abs(f - other * max(1, round(f / other))) <= max(1.6*resolution, .02*f)]
            free.append([not any(a < hi and b > lo for a, b in conflicts) for lo, hi in windows])
        levels = np.array(peaks)
        unique = np.array(free)
        support = (levels[:, 0] > -85) & (np.array(contrasts) >= 9) & unique
        # Check subharmonics to avoid treating a strong overtone as a new fundamental.
        lower, lower_contrast = band(db[0], fundamental / 2, resolution)
        sub = (lower_contrast >= 9) & (lower > levels[0, 0] - 12)
        sustained = support[0] & (support.sum(axis=0) >= 2) & ~sub
        row = dict(shift=shift, hz=round(fundamental, 2), windows=len(offsets),
                   usable=int(unique[0].sum()), evidence=int(sustained.sum()),
                   partials=int(support.sum(axis=0).max()), lower_peak=int(sub.sum()),
                   prominence_db=round(float(np.median(contrasts[0])), 2))
        for name, value in zip(bank, levels[0], strict=True):
            row[name + "_db"] = round(float(np.median(value)), 2)
        rows.append(row)
    candidates = [r for r in rows if r["evidence"] * 2 >= r["windows"]]
    if len(candidates) == 1:
        status = str(candidates[0]["shift"])
    elif candidates:
        status = "ambiguous"
    elif not any(r["usable"] for r in rows):
        status = "shared_harmonics"
    else:
        status = "inconclusive"
    return status, rows
