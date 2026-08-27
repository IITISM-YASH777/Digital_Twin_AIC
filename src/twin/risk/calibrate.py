"""Probability calibration and calibration measurement.

The expected-cost ranking in rank/expected_cost.py multiplies P(defect) by money.
That multiplication is only meaningful if the probability means what it says: if
the alerts the twin scores at 4% really do go wrong about four times in a
hundred. A model can rank perfectly and still be badly calibrated, and a
badly-calibrated probability makes expected cost a decorative number.

So: isotonic regression fitted on a HELD-OUT calibration slice (production days
15-16), never on the training days and never on the test days, with Expected
Calibration Error reported and a reliability diagram plotted.
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression

#: ECE is computed on equal-FREQUENCY bins. With a base rate near 0.1%, equal
#: width bins would put ~99% of the mass in the first bin and report a
#: flatteringly small error.
N_BINS = 15


class ProbabilityCalibrator:
    """Isotonic map from raw model probability to calibrated probability."""

    def __init__(self, out_of_bounds="clip"):
        self.iso_ = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True,
                                       out_of_bounds=out_of_bounds)
        self.fitted_ = False

    def fit(self, p_raw, y_true):
        p_raw = np.asarray(p_raw, dtype=np.float64)
        y_true = np.asarray(y_true).astype(np.float64)
        ok = np.isfinite(p_raw) & np.isfinite(y_true)
        self.iso_.fit(p_raw[ok], y_true[ok])
        self.fitted_ = True
        return self

    def transform(self, p_raw) -> np.ndarray:
        p_raw = np.asarray(p_raw, dtype=np.float64)
        if not self.fitted_:
            return p_raw
        return np.clip(self.iso_.predict(p_raw), 0.0, 1.0)

    __call__ = transform


def _equal_frequency_bins(p, n_bins):
    edges = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] -= 1e-12
    edges[-1] += 1e-12
    edges = np.unique(edges)
    return np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2), \
        len(edges) - 1


def expected_calibration_error(p, y, n_bins=N_BINS) -> float:
    """Weighted mean |confidence - accuracy| over equal-frequency bins."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y).astype(np.float64)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    if p.size == 0:
        return float("nan")

    idx, n = _equal_frequency_bins(p, n_bins)
    total = 0.0
    for b in range(n):
        m = idx == b
        if not m.any():
            continue
        total += m.mean() * abs(float(p[m].mean()) - float(y[m].mean()))
    return float(total)


def reliability_curve(p, y, n_bins=N_BINS):
    """(mean predicted, observed frequency, bin weight) for the diagram."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y).astype(np.float64)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    idx, n = _equal_frequency_bins(p, n_bins)
    pred, obs, w = [], [], []
    for b in range(n):
        m = idx == b
        if not m.any():
            continue
        pred.append(float(p[m].mean()))
        obs.append(float(y[m].mean()))
        w.append(float(m.mean()))
    return np.array(pred), np.array(obs), np.array(w)


def brier_score(p, y) -> float:
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y).astype(np.float64)
    ok = np.isfinite(p) & np.isfinite(y)
    return float(np.mean((p[ok] - y[ok]) ** 2))
