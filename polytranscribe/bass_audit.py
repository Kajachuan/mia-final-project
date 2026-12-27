"""Diagnostics on original-time bass estimates. References never drive inference."""
import math
from collections import Counter

import numpy as np
from scipy.signal import correlate, find_peaks, resample_poly


def periodic_pitch(samples, rate):
    """Shortest strong period of a pitched excerpt, independent of the MIDI label."""
    x = np.asarray(samples, dtype=np.float64)
    x = x - x.mean()
    if np.sqrt(np.mean(x*x)) < 1e-5:
        return None
    limit = min(len(x) // 3, math.ceil(rate / 25))
    # Normalize both overlapping windows at each lag. Require three cycles.
    power = np.r_[0., np.cumsum(x*x)]
    lags = np.arange(limit+1)
    norm = np.sqrt(power[len(x)-lags] * (power[-1] - power[lags]))
    corr = correlate(x, x, mode="full", method="fft")[len(x)-1:len(x)+limit]
    score = corr / np.maximum(norm, 1e-12)
    peaks, _ = find_peaks(score, height=.75)
    peaks = peaks[peaks >= rate / 1800]
    if not len(peaks):
        return None
    lag = int(peaks[score[peaks] >= score[peaks].max() - .04][0])
    a, b, c = score[lag-1:lag+2]
    lag += .5 * (a-c) / (a-2*b+c) if a-2*b+c else 0.
    return 69. + 12. * math.log2(rate / lag / 440.)


def source_octaves(signal, rate, events):
    """Separate controls from high notes and reject overlap within this source."""
    results = {"high": Counter(), "regular": Counter()}
    for start, stop, pitch in events:
        votes = results["high" if pitch >= 68 else "regular"]
        if sum(a < stop and b > start for a, b, _ in events) != 1:
            votes["overlap"] += 1
            continue
        left = max(0., start) + .025
        right = min(left + .35, stop - .01)
        if right - left < .08:
            votes["short"] += 1
            continue
        fundamental = periodic_pitch(signal[round(left*rate):round(right*rate)], rate)
        if fundamental is None:
            votes["uncertain"] += 1
            continue
        delta = fundamental - pitch
        octave = 12 * round(delta / 12)
        key = str(octave) if abs(octave) <= 24 and abs(delta-octave) <= .5 else "other"
        votes[key] += 1
    return {k: dict(v) for k, v in results.items()}


def activation_counts(reference, probabilities, cfg, threshold, decoder):
    """Count high labels with activity inside their interval, before note decoding."""
    result = Counter(high=0, active=0, short=0, simultaneous=0)
    minimum = decoder.get("min_duration", .07)
    for start, end, pitch in reference:
        if pitch < 68:
            continue
        first = max(0, math.ceil(start / cfg.frame_seconds))
        stop = math.ceil(end / cfg.frame_seconds)
        row = probabilities[int(pitch) - cfg.midi_min, first:stop]
        result["high"] += 1
        result["active"] += int(np.any(row >= threshold))
        result["short"] += int(end - start < minimum)
        result["simultaneous"] += int(any(a < end and b > start and p != pitch
                                          for a, b, p in reference))
    return dict(result)


def energy_audit(reference, isolated, rate, native, restored, model_rate):
    """Compare local levels before normalization, allowing for octave ambiguity.

    Pick the strongest of three bands on the isolated source only. A spectral
    peak can also be a harmonic or a simultaneous note, not a revised label.
    """
    if rate != model_rate:
        divisor = math.gcd(rate, model_rate)
        isolated = resample_poly(isolated, model_rate // divisor, rate // divisor)
    signals = [isolated, *(t.detach().cpu().numpy().mean(axis=0) for t in (native, restored))]
    length = min(map(len, signals))
    if max(map(len, signals)) - length > 1:
        raise ValueError("Unaligned estimates in bass audit")
    audio = np.stack([s[:length] for s in signals])
    # At least 60 ms of signal. Limit each measurement to the first 300 ms.
    shifts = np.array([-24, -12, 0])
    rows = []
    for start, end, pitch in reference:
        if pitch < 68:
            continue
        section = audio[:, round(start * model_rate):round(min(start + .3, end) * model_rate)]
        n = section.shape[1]
        if n < .06 * model_rate:
            continue
        spectrum = np.abs(np.fft.rfft(section * np.hanning(n), n=model_rate))
        hz = 440 * 2 ** ((pitch + shifts - 69) / 12)
        levels = np.stack([spectrum[:, max(1, round(f*.97)-2):round(f*1.03)+3].max(axis=1)
                           for f in hz], axis=1)
        band = int(levels[0].argmax())
        peak = levels[0, band]
        if peak / n < 1e-6:
            continue
        delta = 20 * np.log10(np.maximum(levels[1:, band], 1e-12) / peak)
        rows.append(dict(band=int(shifts[band]), baseline_db=float(delta[0]),
                         half_speed_db=float(delta[1])))
    return rows


def energy_summary(rows):
    return dict(measured=len(rows), bands=dict(Counter(r["band"] for r in rows)),
                **{k: float(np.median([r[k] for r in rows])) if rows else None
                   for k in ("baseline_db", "half_speed_db")})
