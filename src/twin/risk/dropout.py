"""Channel-block dropout augmentation.

During training, whole CHANNEL BLOCKS are NaN'd out at random. Not individual
features -- blocks, because that is how instrumentation actually fails: a
station does not lose its torque peak and keep its torque spread, it loses the
parameter channel because nobody ever retrofitted a gauge, or because the
controller dropped off the network for twenty minutes.

Without this, the model would lean on the parameter channel wherever it exists
and fall apart on the 45% of stations that do not have one. With it, the model
is forced to stay useful on the time channel alone -- which is exactly what
ablation A2 measures and what the day-one rollout tier depends on commercially.

The augmented copy is CONCATENATED to the clean training set rather than
replacing it, so the model sees both regimes and does not pay for robustness
with accuracy at the well-instrumented stations.
"""
from __future__ import annotations

import numpy as np

DROP_P = {"param": 0.30, "machine": 0.20, "vision": 0.40}

#: With this probability a row loses everything except the time channel,
#: simulating a station that has gone fully dark.
P_ALL_DARK = 0.10


def apply(X, owner, rng, drop_p=None, p_all_dark=P_ALL_DARK):
    """Return a copy of X with whole channel blocks NaN'd out per row."""
    X = np.array(X, dtype=np.float64, copy=True)
    drop_p = {**DROP_P, **(drop_p or {})}
    owner = np.asarray(owner)
    n = X.shape[0]

    for channel, p in drop_p.items():
        cols = np.flatnonzero(owner == channel)
        if cols.size == 0:
            continue
        hit = rng.random(n) < p
        X[np.ix_(hit, cols)] = np.nan

    dark = rng.random(n) < p_all_dark
    non_time = np.flatnonzero(owner != "time")
    if non_time.size:
        X[np.ix_(dark, non_time)] = np.nan
    return X


def augment(X, y, owner, rng, drop_p=None, p_all_dark=P_ALL_DARK, w=None):
    """Clean rows plus one dropped-out copy."""
    Xa = apply(X, owner, rng, drop_p, p_all_dark)
    Xo, yo = np.vstack([X, Xa]), np.concatenate([y, y])
    if w is None:
        return Xo, yo
    return Xo, yo, np.concatenate([w, w])


def channel_columns(owner) -> dict:
    owner = np.asarray(owner)
    return {c: np.flatnonzero(owner == c) for c in dict.fromkeys(owner.tolist())}


def mask_channels(X, owner, channels):
    """Blank whole channels. Used by the ablations, not by training."""
    X = np.array(X, dtype=np.float64, copy=True)
    owner = np.asarray(owner)
    for c in channels:
        cols = np.flatnonzero(owner == c)
        if cols.size:
            X[:, cols] = np.nan
    return X


def drop_channels(X, names, owner, channels):
    """Physically REMOVE whole channels, returning (X, names, owner).

    Ablations remove information; they must not hand the learner a column that
    is NaN in every single row. sklearn's histogram binner cannot fit a bin
    mapper on an all-NaN feature and raises, and even if it could, a constant
    column is noise the tree has to spend splits rejecting. Dropping is the
    honest encoding of "this plant does not have that instrumentation".
    """
    owner = np.asarray(owner)
    keep = np.flatnonzero(~np.isin(owner, list(channels)))
    return (np.asarray(X)[:, keep],
            [names[i] for i in keep],
            [str(owner[i]) for i in keep])


def drop_features(X, names, owner, predicate):
    """Remove individual features by name. Ablation A1 uses this to strip every
    pressure-derived feature while leaving the rest of the time channel."""
    keep = [i for i, nm in enumerate(names) if not predicate(nm)]
    removed = [nm for nm in names if predicate(nm)]
    return (np.asarray(X)[:, keep],
            [names[i] for i in keep],
            [owner[i] for i in keep],
            removed)


def mask_features(X, names, predicate):
    """Blank individual features by name. Ablation A1 uses this to remove every
    pressure-derived feature while leaving the rest of the time channel intact."""
    X = np.array(X, dtype=np.float64, copy=True)
    cols = [i for i, nm in enumerate(names) if predicate(nm)]
    if cols:
        X[:, cols] = np.nan
    return X, cols
