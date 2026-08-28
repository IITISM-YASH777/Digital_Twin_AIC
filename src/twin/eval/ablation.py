"""Ablations.

A1 is the one that matters. Round 1 claimed that time pressure is the coupling
variable between bottlenecks and defects, and that because the build sequence is
known in advance, pressure is calculable before the vehicle arrives. A1 removes
every pressure-derived feature, refits, and reports the change in PR-AUC.

If that number comes back near zero, the thesis is wrong and docs/RESULTS.md
says so. The value of running the experiment is that it could fail.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..risk import dropout as D
from ..risk.model import QuantileMarginModel

#: Features removed by A1. The numerator of pressure -- planned work content --
#: is deliberately LEFT IN: it is the process plan, which any model would have,
#: and keeping it makes A1 a clean test of whether the forward-simulated
#: available-time denominator adds anything beyond knowing how much work the
#: variant needs. Removing it too would confound the ablation with removing
#: basic build-plan awareness.
PRESSURE_FEATURES = (
    "time.pressure_now",
    "time.pressure_ewma_10",
    "time.pressure_forecast_at_arrival",
    "time.pressure_max_upstream_5",
    "time.predicted_available_s",
)


def is_pressure_feature(name: str) -> bool:
    return name in PRESSURE_FEATURES


@dataclass
class Ablation:
    key: str
    title: str
    question: str
    drop_channels: tuple = ()
    drop_features: tuple = ()
    rank_by: str = "expected_cost"
    refit: bool = True
    removed: list = field(default_factory=list)


ABLATIONS = (
    Ablation(
        key="A1",
        title="no pressure features",
        question="Is forward-simulated time pressure actually load-bearing, or "
                 "is the rest of the feature set doing the work?",
        drop_features=PRESSURE_FEATURES,
    ),
    Ablation(
        key="A2",
        title="time channel only",
        question="What does a fully dark plant get on day one, before any "
                 "instrumentation spend?",
        drop_channels=("param", "machine", "vision"),
    ),
    Ablation(
        key="A3",
        title="no vision channel",
        question="What does the camera retrofit proposal actually buy?",
        drop_channels=("vision",),
    ),
    Ablation(
        key="A4",
        title="rank by probability, not expected cost",
        question="Does PFMEA severity weighting capture more money than ranking "
                 "on probability alone, at an identical alert budget?",
        refit=False,
        rank_by="probability",
    ),
)


def prepare(ablation: Ablation, X, names, owner):
    """Apply an ablation's feature surgery. Returns (X, names, owner)."""
    Xa, na, oa = np.asarray(X), list(names), list(owner)
    removed = []
    if ablation.drop_channels:
        keep_before = set(na)
        Xa, na, oa = D.drop_channels(Xa, na, oa, ablation.drop_channels)
        removed += sorted(keep_before - set(na))
    if ablation.drop_features:
        wanted = set(ablation.drop_features)
        Xa, na, oa, gone = D.drop_features(Xa, na, oa, lambda nm: nm in wanted)
        removed += gone
    ablation.removed = removed
    return Xa, na, oa


def fit(ablation: Ablation, X_train, y_train, names, owner, random_state=0,
        cached=None, sample_weight=None, **params):
    """Fit the ablated model, or return a cached one (A2 is fitted at train
    time so the ten-minute reproduce budget pays for it once)."""
    if cached is not None:
        return cached
    Xa, na, _ = prepare(ablation, X_train, names, owner)
    return QuantileMarginModel(random_state=random_state, **params).fit(
        Xa, y_train, feature_names=na, sample_weight=sample_weight)


def transform(ablation: Ablation, X, names, owner):
    Xa, _, _ = prepare(ablation, X, names, owner)
    return Xa
