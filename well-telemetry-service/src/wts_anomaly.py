"""Streaming-style anomaly checks for sensor time series.

* Spikes: causal robust z-score against the median and MAD of the
  preceding window (no look-ahead, so it behaves the same in real time).
* Stuck sensors: a run of identical readings longer than `flat_len`.
"""

from __future__ import annotations

import numpy as np


def robust_spikes(values, window: int = 30, threshold: float = 6.0) -> list[int]:
    x = np.asarray(values, dtype=float)
    flagged = []
    for i in range(window, len(x)):
        ref = x[i - window:i]
        med = np.median(ref)
        mad = np.median(np.abs(ref - med))
        scale = 1.4826 * mad if mad > 0 else (np.std(ref) or 1e-12)
        if abs(x[i] - med) / scale > threshold:
            flagged.append(i)
    return flagged


def stuck_runs(values, flat_len: int = 20, tol: float = 0.0) -> list[tuple[int, int]]:
    """(start, end_inclusive) index ranges where the value does not change."""
    x = np.asarray(values, dtype=float)
    runs, start = [], 0
    for i in range(1, len(x) + 1):
        if i == len(x) or abs(x[i] - x[i - 1]) > tol:
            if i - start >= flat_len:
                runs.append((start, i - 1))
            start = i
    return runs
