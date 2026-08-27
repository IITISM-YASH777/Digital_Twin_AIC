"""Quantile ensemble over margin-to-specification.

The model predicts a CONTINUOUS quantity -- normalised margin to specification --
rather than a binary defect label, for three reasons worth stating in the README:

  * Defects are rare. At station-visit level the positive rate is under 0.1%.
    A classifier on that label spends its capacity learning the base rate.
  * Margin is dense. Every single visit carries a real-valued outcome, so every
    row is informative, including the 99.9% that were fine.
  * The quantile spread IS the uncertainty estimate. No separate variance head,
    no bootstrap, no ensemble-of-ensembles.

P(defect) = P(margin < 0) is then read off the predicted quantile curve.

HistGradientBoostingRegressor handles NaN natively, learning a default split
direction per feature. That is the entire mechanism behind graceful degradation
at sensor-poor stations: no imputation step, no fallback model, no code path
that special-cases a dark station.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor

QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)

#: Quantiles used to fit the lower-tail Gaussian. Defects live far below the
#: median, so the fit is anchored on the low side and the upper quantiles are
#: reported but not used to locate the crossing.
TAIL_QUANTILES = (0.05, 0.10, 0.25, 0.50)

DEFAULT_PARAMS = dict(
    max_iter=120,
    learning_rate=0.10,
    max_leaf_nodes=31,
    min_samples_leaf=40,
    l2_regularization=1.0,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=12,
)


class QuantileMarginModel:
    """One HistGradientBoostingRegressor per quantile."""

    def __init__(self, quantiles=QUANTILES, random_state=0, **params):
        self.quantiles = tuple(quantiles)
        self.random_state = random_state
        self.params = {**DEFAULT_PARAMS, **params}
        self.models_ = {}
        self.feature_names_ = None
        self.n_iter_ = {}

    # ------------------------------------------------------------------ fit
    def fit(self, X, y, feature_names=None, sample_weight=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        ok = np.isfinite(y)
        X, y = X[ok], y[ok]
        w = None if sample_weight is None else np.asarray(
            sample_weight, dtype=np.float64)[ok]
        self.feature_names_ = list(feature_names) if feature_names is not None else None

        for q in self.quantiles:
            m = HistGradientBoostingRegressor(
                loss="quantile", quantile=q,
                random_state=self.random_state, **self.params)
            m.fit(X, y, sample_weight=w)
            self.models_[q] = m
            self.n_iter_[q] = int(m.n_iter_)
        return self

    # -------------------------------------------------------------- predict
    def predict_quantiles(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        out = np.column_stack([self.models_[q].predict(X) for q in self.quantiles])
        # Quantile regressors are fitted independently and can cross at the
        # tails. Enforcing monotonicity is standard and costs nothing.
        return np.maximum.accumulate(out, axis=1)

    def predict_margin(self, X) -> np.ndarray:
        """Median predicted margin."""
        qs = self.predict_quantiles(X)
        return qs[:, self.quantiles.index(0.50)]

    def predict_some(self, X, quantiles) -> np.ndarray:
        """Predict a SUBSET of the quantiles, in the given order.

        P(defect) only needs the four lower quantiles, and each quantile is a
        separate 120-tree ensemble. Skipping the upper three cuts live inference
        cost by 43% for an identical answer.
        """
        X = np.asarray(X, dtype=np.float64)
        out = np.column_stack([self.models_[q].predict(X) for q in quantiles])
        return np.maximum.accumulate(out, axis=1)

    def tail_fit(self, X) -> tuple:
        """Fit a Gaussian to the predicted lower quantiles.

        Returns (mu, sigma) per row. A defect at station level is roughly a
        1-in-2000 event, which sits below the 5th percentile the model actually
        predicts, so P(margin < 0) has to be read from an extrapolated tail
        rather than by interpolating between quantiles. Least-squares on
        (Phi^-1(tau), q_tau) over the lower quantiles is stable and its
        assumptions are visible; the isotonic step in calibrate.py then corrects
        whatever the Gaussian shape gets wrong.
        """
        y = self.predict_some(X, TAIL_QUANTILES)
        z = norm.ppf(np.array(TAIL_QUANTILES))

        z_mean = z.mean()
        zc = z - z_mean
        denom = float((zc * zc).sum())
        sigma = (y * zc).sum(axis=1) / denom
        mu = y.mean(axis=1) - sigma * z_mean
        sigma = np.maximum(sigma, 1e-4)
        return mu, sigma

    def predict_defect_proba(self, X) -> np.ndarray:
        """P(margin < 0), uncalibrated."""
        mu, sigma = self.tail_fit(X)
        return norm.cdf((0.0 - mu) / sigma)

    def predict_interval(self, X, lo=0.05, hi=0.95) -> tuple:
        qs = self.predict_quantiles(X)
        return qs[:, self.quantiles.index(lo)], qs[:, self.quantiles.index(hi)]

    # ------------------------------------------------------------------ i/o
    def summary(self) -> dict:
        return {
            "quantiles": list(self.quantiles),
            "n_features": len(self.feature_names_ or []),
            "iterations": dict(self.n_iter_),
            "params": {k: v for k, v in self.params.items()},
        }


class BaseRateModel:
    """Baseline B0 -- predicts the training base rate for every row.

    Included as a model rather than a special case in the harness so it flows
    through exactly the same calibration and ranking code as the real one.
    """

    def __init__(self):
        self.rate_ = 0.0

    def fit(self, X, y, feature_names=None):
        y = np.asarray(y, dtype=np.float64)
        self.rate_ = float(np.nanmean(y < 0.0))
        return self

    def predict_defect_proba(self, X) -> np.ndarray:
        return np.full(len(X), self.rate_, dtype=np.float64)

    def predict_margin(self, X) -> np.ndarray:
        return np.zeros(len(X), dtype=np.float64)
