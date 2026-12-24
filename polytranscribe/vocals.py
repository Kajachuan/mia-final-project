"""Vocal presence evidence measured before the separated stem is normalized."""

import math

import numpy as np


def relative_db(estimate, mixture) -> float:
    """Compare AC RMS on mono waveforms, each in [samples, channels] layout."""
    def rms(samples):
        mono = np.asarray(samples, dtype=np.float64)
        if mono.ndim == 2:
            mono = mono.mean(axis=1)
        return float(mono.std()) if mono.size else 0.0

    level, reference = rms(estimate), rms(mixture)
    if not math.isfinite(level + reference):
        raise ValueError("Non-finite vocal or mixture level")
    if min(level, reference) < 1e-8:
        return -120.0
    return 20 * math.log10(max(1e-6, level / reference))


def fit_vocal_floor(evidence: dict, splits: dict) -> float | None:
    """Only reject very faint estimates, with 6 dB headroom below training vocals."""
    levels = [row["db"] for name, row in evidence.items()
              if splits[name] == "train" and not row["instrumental"] and row["db"] > -120]
    return min(-18.0, min(levels) - 6.0) if levels else None


def reject_vocals(level: float, floor: float | None) -> bool:
    return level <= -120.0 or (floor is not None and level < floor)
