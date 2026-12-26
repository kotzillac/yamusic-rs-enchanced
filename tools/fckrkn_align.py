"""Estimate a constant sample offset from several shared waveform windows."""

import numpy as np
from scipy import signal


def align(base, alternate, rate, max_shift_seconds):
    """Return offset, alternate-to-base gain, and median anchor correlation."""
    if (rate <= 0 or not np.isfinite(max_shift_seconds) or max_shift_seconds < 0):
        raise ValueError("invalid alignment search range")
    window = min(rate, min(len(base), len(alternate)) // 3)
    if window < rate // 4:
        raise ValueError("unreliable alignment: audio is too short")
    radius = int(max_shift_seconds * rate)
    agreement = max(1, round(rate * 0.002))
    peak_neighborhood = max(1, round(rate * 0.025))
    anchors = []
    for start in np.unique(np.linspace(0, len(base) - window, 21, dtype=int)):
        left = max(0, start - radius)
        right = min(len(alternate), start + radius + window)
        if right - left < window:
            continue
        reference = np.array(base[start:start + window], dtype=np.float64)
        reference -= reference.mean()
        reference_energy = np.dot(reference, reference)
        if reference_energy < window * 1e-8:
            continue
        search = np.asarray(alternate[left:right], dtype=np.float64)
        sums = np.cumsum(np.r_[0, search])
        squares = np.cumsum(np.r_[0, search * search])
        energy = squares[window:] - squares[:-window]
        energy -= (sums[window:] - sums[:-window]) ** 2 / window
        correlation = signal.correlate(search, reference, mode="valid", method="fft")
        correlation /= np.sqrt(reference_energy * np.maximum(energy, window * 1e-8))
        best = int(np.argmax(correlation))
        score = float(correlation[best])
        if score < 0.7 or energy[best] < window * 1e-8:
            continue
        rival = max(
            correlation[:max(0, best - peak_neighborhood)].max(initial=-1),
            correlation[best + peak_neighborhood + 1:].max(initial=-1),
        )
        if rival > score - 0.06:
            continue
        gain = np.sqrt(reference_energy / energy[best])
        anchors.append((start, left + best - start, gain, score))

    if len(anchors) < 3:
        raise ValueError("unreliable alignment: fewer than three distinct waveform matches")
    anchors = np.asarray(anchors)
    offset = int(round(np.median(anchors[:, 1])))
    matching = anchors[np.abs(anchors[:, 1] - offset) <= agreement]
    if (len(matching) < 3 or len(anchors) - len(matching) > 1
            or np.ptp(matching[:, 0]) < (len(base) - window) * 0.45):
        raise ValueError("unreliable alignment: matches do not support one constant shift")
    offset = int(round(np.median(matching[:, 1])))
    gain = float(np.median(matching[:, 2]))
    confidence = min(1.0, float(np.median(matching[:, 3])))
    return offset, gain, confidence
