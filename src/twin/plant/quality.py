"""GROUND TRUTH -- true margin-to-specification generation.

For every quality characteristic c that station s applies to vehicle v:

    margin(c, v) = tolerance_half_width
                 - |bias(c, v)|
                 - noise(c, v)

    bias(c, v)   = b_pressure(pressure)      nonlinear, knee near 1.0
                 + b_wear(tool_wear)         equipment degradation class
                 + b_lot(lot_deviation)      material / supplier class
                 + b_env(ambient)            environmental class, paint-weighted
                 + b_skill(skill, fatigue)   operator variation class

    defect := margin < 0

Everything is carried in NORMALISED units -- fractions of the tolerance half
width -- so a 0.55 mm weld nugget window and an 18 um paint film window are on
one scale. The normalised margin

    m = 1 - bias_fraction - noise_fraction

is exactly the regression target the twin's quantile model predicts, and
P(defect) = P(m < 0) falls straight out of the predicted quantiles. That is why
the model regresses a dense continuous quantity instead of classifying a ~2%
binary label.

The five driver functions live in hidden.py. This module only combines them,
reduces each vehicle-station visit to its worst characteristic, and attributes
the cause.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .hidden import BIAS_SCALE, CAUSES, f_env, f_lot, f_pressure, f_skill, f_wear

#: Measurement noise on an emitted process value, as a fraction of tolerance.
#: This is gauge R&R, separate from the process noise that drives the margin.
GAUGE_NOISE_FRACTION = 0.035


@dataclass
class QualityResult:
    """Per (vehicle, station) truth. Stations with no characteristic carry NaN.

    Arrays are (n_vehicles, n_stations) unless noted.
    """
    margin_norm: np.ndarray        # worst normalised margin at that visit
    defect: np.ndarray             # bool: worst characteristic went out of spec
    worst_char: np.ndarray         # int index into cfg.characteristics, -1 if none
    cause: np.ndarray              # int index into CAUSES, -1 if no characteristic
    bias_frac: np.ndarray          # summed bias of the worst characteristic
    has_char: np.ndarray           # bool: station applies at least one characteristic
    # Per-station process-parameter summaries, used by the param channel at
    # instrumented stations. Reduced here so the full per-characteristic table
    # (2.3M rows over 20 days) is never materialised.
    param_peak_z: np.ndarray       # worst |z| vs the characteristic's own window
    param_mean_z: np.ndarray       # mean signed z across the station's characteristics
    param_spread_z: np.ndarray     # spread of z across them
    n_char: np.ndarray             # (n_stations,) characteristic count


def generate_quality(cfg, char_truth, day, rng: np.random.Generator) -> QualityResult:
    """Vectorised over vehicles, looped over the ~120 characteristics.

    `day` is a plant.world.DayResult; `char_truth` comes from
    hidden.derive_characteristic_truth.
    """
    n_veh, n_st = day.t_arrive.shape

    worst_m = np.full((n_veh, n_st), np.inf, dtype=np.float64)
    worst_c = np.full((n_veh, n_st), -1, dtype=np.int64)
    worst_cause = np.full((n_veh, n_st), -1, dtype=np.int64)
    worst_bias = np.zeros((n_veh, n_st), dtype=np.float64)

    z_sum = np.zeros((n_veh, n_st), dtype=np.float64)
    z_sqsum = np.zeros((n_veh, n_st), dtype=np.float64)
    z_peak = np.zeros((n_veh, n_st), dtype=np.float64)
    n_char = np.zeros(n_st, dtype=np.int64)

    for ct in char_truth:
        si = ct.station_index
        n_char[si] += 1

        # --- the five causes, each on a 0..1.5 "how bad is it" scale --------
        drivers = np.empty((5, n_veh), dtype=np.float64)
        drivers[0] = f_pressure(day.pressure[:, si])
        drivers[1] = f_wear(day.wear_fraction[:, si])
        drivers[2] = f_lot(day.lot_deviation[:, ct.family_index])
        drivers[3] = f_env(day.temp_c[:, si], day.humidity[:, si])
        drivers[4] = f_skill(day.skill[:, si], day.fatigue[:, si])

        contrib = ct.sens[:, None] * drivers            # (5, n_veh)
        bias = BIAS_SCALE * contrib.sum(axis=0)         # >= 0 by construction

        noise = np.abs(rng.normal(0.0, ct.noise_sd, size=n_veh))
        m = 1.0 - bias - noise

        better = m < worst_m[:, si]
        worst_m[better, si] = m[better]
        worst_c[better, si] = ct.index
        worst_bias[better, si] = bias[better]
        worst_cause[better, si] = np.argmax(contrib[:, better], axis=0)

        # --- what an in-station gauge would read ---------------------------
        # Signed z against the tolerance window: the process value drifts in the
        # characteristic's own fixed direction as bias grows.
        z = ct.direction * (bias + noise) + rng.normal(0.0, GAUGE_NOISE_FRACTION, n_veh)
        z_sum[:, si] += z
        z_sqsum[:, si] += z * z
        np.maximum(z_peak[:, si], np.abs(z), out=z_peak[:, si])

    has_char = n_char > 0
    cnt = np.maximum(n_char, 1).astype(np.float64)
    mean_z = z_sum / cnt
    var_z = np.maximum(z_sqsum / cnt - mean_z ** 2, 0.0)

    nan_cols = ~has_char
    margin = np.where(nan_cols[None, :], np.nan, worst_m)
    defect = np.where(nan_cols[None, :], False, worst_m < 0.0)

    return QualityResult(
        margin_norm=margin,
        defect=defect,
        worst_char=worst_c,
        cause=worst_cause,
        bias_frac=np.where(nan_cols[None, :], np.nan, worst_bias),
        has_char=has_char,
        param_peak_z=np.where(nan_cols[None, :], np.nan, z_peak),
        param_mean_z=np.where(nan_cols[None, :], np.nan, mean_z),
        param_spread_z=np.where(nan_cols[None, :], np.nan, np.sqrt(var_z)),
        n_char=n_char,
    )


def cause_decomposition(quality: QualityResult) -> dict:
    """Share of realised defects owned by each cause.

    scripts/generate_dataset.py asserts this is NOT degenerate -- if one cause
    owned most defects, the four-class attribution story would be theatre and
    the pressure ablation would be measuring a tautology instead of a mechanism.
    """
    causes = quality.cause[quality.defect]
    total = causes.size
    if total == 0:
        return {c: 0.0 for c in CAUSES}
    return {c: float((causes == i).sum()) / total for i, c in enumerate(CAUSES)}


def per_vehicle_defect(quality: QualityResult) -> np.ndarray:
    """A vehicle is defective if any station committed a defect on it."""
    return quality.defect.any(axis=1)
