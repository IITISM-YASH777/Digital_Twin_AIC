"""The twin's own forward discrete-event simulation.

This is the module that makes the thing a twin rather than a dashboard. Given

  * the estimated current state of the line (kernel/state.py), and
  * the build sequence for the next 90 minutes, which the plant already
    published and which is therefore legitimately known in advance,

it rolls the line forward and returns, for every (station, vehicle) pair that
has not happened yet:

    predicted_arrival_time
    predicted_available_time     blocking downstream AND starving upstream, so
                                 delay propagates in both directions
    predicted_pressure
    forecast_confidence          widens with horizon distance and with the
                                 staleness of the inputs it was built from

It is a DIFFERENT, SIMPLER MODEL than the plant. It has no operator fatigue
curve, no tool wear counter, no lot quality, no ambient drift -- it has one
scalar efficiency per station, estimated from observed cycle times, and the
dispersion of that estimate. Forecast error is therefore real and is measured
honestly as metric M6, including at the 90-minute horizon where it looks worst.

Cost: roughly 130 vehicles x 42 stations for a full horizon. The recursion is
sequential by construction -- blocking couples stations forwards and vehicles
backwards -- so the sweep is a tight scalar loop over preallocated numpy
buffers, with every per-vehicle quantity (service times, variance propagation,
confidence) computed vectorised outside it. Measured at ~6 ms; the gate is 150.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import pressure as P
from .state import STALE_SUSPECT_S, StateSnapshot


@dataclass
class Forecast:
    """Per (vehicle, station) prediction. Rows are vehicles in build order.

    `valid[j, i]` is False where station i is behind vehicle j -- already built,
    nothing to predict.
    """
    t_now: float
    vin: np.ndarray                  # (n_veh,)
    variant: np.ndarray              # (n_veh,)
    start_station: np.ndarray        # (n_veh,) first station still ahead of it
    arrival_time: np.ndarray         # (n_veh, n_st)
    available_time: np.ndarray
    pressure: np.ndarray
    confidence: np.ndarray
    arrival_sd: np.ndarray
    valid: np.ndarray

    def horizon_minutes(self) -> np.ndarray:
        """Minutes from now until each predicted arrival."""
        return (self.arrival_time - self.t_now) / 60.0

    def for_vehicle(self, vin: int) -> dict:
        j = int(np.flatnonzero(self.vin == vin)[0])
        m = self.valid[j]
        return dict(
            station_id=np.flatnonzero(m) + 1,
            arrival_time=self.arrival_time[j, m],
            pressure=self.pressure[j, m],
            confidence=self.confidence[j, m],
        )

    def at_station(self, station_id: int) -> dict:
        i = station_id - 1
        m = self.valid[:, i]
        return dict(
            vin=self.vin[m],
            variant=self.variant[m],
            arrival_time=self.arrival_time[m, i],
            pressure=self.pressure[m, i],
            confidence=self.confidence[m, i],
        )


def _assemble_vehicles(cfg, snap: StateSnapshot, sequence, in_flight: dict):
    """Who is in the forecast, and where does each of them start?

    Two populations, and the first matters more: vehicles already inside the
    line are the ones arriving at downstream stations soonest, so they are the
    ones an alert can still act on.
    """
    vins, variants, starts, ready = [], [], [], []

    seq_variant = {int(v): int(x) for v, x in zip(sequence.vin, sequence.variant)}

    for vin, last_station in sorted(in_flight.items()):
        nxt = last_station + 1
        if nxt >= cfg.n_stations:
            continue
        vins.append(int(vin))
        variants.append(seq_variant.get(int(vin), 0))
        starts.append(nxt)
        # It left the upstream station when that station last went free.
        ready.append(float(snap.t_free[last_station]))

    seen = set(vins)
    for vin, var, rel in zip(sequence.vin, sequence.variant, sequence.release_s):
        if int(vin) in seen or rel < snap.t_now - 1e-9:
            continue
        vins.append(int(vin))
        variants.append(int(var))
        starts.append(0)
        ready.append(float(rel))

    order = np.argsort(np.asarray(vins), kind="mergesort")   # VIN order == build order
    return (np.asarray(vins)[order], np.asarray(variants, dtype=np.int64)[order],
            np.asarray(starts, dtype=np.int64)[order],
            np.asarray(ready, dtype=np.float64)[order])


def run(cfg, snap: StateSnapshot, sequence, in_flight: dict,
        horizon_min: float = 90.0) -> Forecast:
    """Roll the line forward. Returns predictions for the whole horizon."""
    n_st = cfg.n_stations
    takt = cfg.takt_s
    cap = cfg.buffer_capacity

    vin, variant, start_station, ready = _assemble_vehicles(
        cfg, snap, sequence, in_flight)
    n_veh = vin.size
    if n_veh == 0:
        z = np.zeros((0, n_st))
        return Forecast(snap.t_now, vin, variant, start_station, z, z, z, z, z,
                        np.zeros((0, n_st), dtype=bool))

    # --- vectorised prep, outside the sequential sweep ---------------------
    # Estimated service time: the process plan scaled by the station's observed
    # efficiency. No fatigue curve, no wear counter -- the twin does not have
    # them and does not pretend to.
    est_service = cfg.work_content[:, variant].T * snap.efficiency[None, :]

    # Per-station sd of that estimate, inflated where the inputs are stale.
    stale_factor = 1.0 + np.minimum(snap.staleness_s / STALE_SUSPECT_S, 8.0)
    step_sd = (cfg.work_content[:, variant].T
               * snap.efficiency_sd[None, :] * stale_factor[None, :])
    # A station believed to be down carries much larger arrival uncertainty.
    step_sd = np.where(snap.up[None, :], step_sd, step_sd + takt)

    arrival = np.zeros((n_veh, n_st), dtype=np.float64)
    avail_a = np.zeros((n_veh, n_st), dtype=np.float64)
    press_a = np.zeros((n_veh, n_st), dtype=np.float64)
    t_start = np.zeros((n_veh, n_st), dtype=np.float64)
    valid = np.zeros((n_veh, n_st), dtype=bool)

    t_free = snap.t_free.copy()
    blocked_ewma = snap.blocked_ewma.copy()
    starved_ewma = snap.starved_ewma.copy()

    alpha = P.EWMA_ALPHA
    floor = P.FLOOR_FRACTION * takt
    ceil_ = P.MAX_WINDOW_FRACTION * takt
    rec_amort = P.RECOVERY_AMORTISE_UNITS
    rec_cap = P.RECOVERY_CAP_FRACTION * takt
    work = cfg.work_content

    # --- the sequential sweep ---------------------------------------------
    for j in range(n_veh):
        i0 = int(start_station[j])
        prev_depart = float(ready[j])
        # Where the unit entered the line, for transit lateness. For an
        # in-flight unit we only know where it is now, so we reconstruct the
        # nominal entry from its current position.
        entry_ref = prev_depart - i0 * takt
        var_j = int(variant[j])

        for i in range(i0, n_st):
            arrive = prev_depart
            free = t_free[i]

            late = (arrive - entry_ref) - i * takt
            comp = late / rec_amort
            if comp < 0.0:
                comp = 0.0
            elif comp > rec_cap:
                comp = rec_cap
            avail = takt - blocked_ewma[i] + starved_ewma[i] - comp
            if avail < floor:
                avail = floor
            elif avail > ceil_:
                avail = ceil_

            w = work[i, var_j]
            start = arrive if arrive > free else free
            starved = arrive - free
            if starved < 0.0:
                starved = 0.0
            finish = start + est_service[j, i]

            if i < n_st - 1:
                jb = j - int(cap[i])
                if jb >= 0 and start_station[jb] <= i + 1:
                    gate = t_start[jb, i + 1]
                    depart = finish if finish > gate else gate
                else:
                    depart = finish
            else:
                depart = finish
            blocked = depart - finish

            arrival[j, i] = arrive
            avail_a[j, i] = avail
            press_a[j, i] = w / avail
            t_start[j, i] = start
            valid[j, i] = True

            blocked_ewma[i] += alpha * (blocked - blocked_ewma[i])
            starved_ewma[i] += alpha * (starved - starved_ewma[i])
            t_free[i] = depart
            prev_depart = depart

    # --- uncertainty, vectorised ------------------------------------------
    # Arrival-time variance accumulates along the path the unit still has to
    # travel, so the interval widens with horizon distance by construction
    # rather than by a fitted fudge factor.
    var_step = np.where(valid, step_sd ** 2, 0.0)
    arrival_var = np.cumsum(var_step, axis=1)
    arrival_sd = np.sqrt(arrival_var)
    confidence = np.where(valid, 1.0 / (1.0 + arrival_sd / takt), np.nan)

    horizon_s = horizon_min * 60.0
    beyond = (arrival - snap.t_now) > horizon_s
    valid &= ~beyond

    nan = lambda a: np.where(valid, a, np.nan)
    return Forecast(
        t_now=snap.t_now, vin=vin, variant=variant, start_station=start_station,
        arrival_time=nan(arrival), available_time=nan(avail_a),
        pressure=nan(press_a), confidence=nan(confidence),
        arrival_sd=nan(arrival_sd), valid=valid,
    )


def pressure_forecast(forecast: Forecast, station_id: int, horizon_min: float = 90.0,
                      bins: int = 30) -> np.ndarray:
    """Predicted pressure at one station, binned onto a time grid.

    This is what the floor view's forward heatmap draws: station x next 90
    minutes, so a supervisor sees the excursion before the vehicle carrying it
    reaches the station.
    """
    i = station_id - 1
    m = forecast.valid[:, i]
    edges = np.linspace(0.0, horizon_min, bins + 1)
    out = np.full(bins, np.nan, dtype=np.float64)
    if not m.any():
        return out
    mins = (forecast.arrival_time[m, i] - forecast.t_now) / 60.0
    vals = forecast.pressure[m, i]
    idx = np.clip(np.searchsorted(edges, mins, side="right") - 1, 0, bins - 1)
    for b in range(bins):
        sel = idx == b
        if sel.any():
            out[b] = float(np.nanmax(vals[sel]))
    return out


def pressure_grid(cfg, forecast: Forecast, horizon_min: float = 90.0,
                  bins: int = 30) -> np.ndarray:
    """(n_stations, bins) heatmap of predicted pressure.

    Vectorised as a single scatter-maximum rather than 42 x 30 masked reductions.
    The per-station version was 16% of the live tick budget, which is the
    difference between hitting 60x replay and not.
    """
    n_st = cfg.n_stations
    out = np.full((n_st, bins), -np.inf, dtype=np.float64)

    valid = forecast.valid & np.isfinite(forecast.pressure)
    if not valid.any():
        return np.where(np.isneginf(out), np.nan, out)

    rows, cols = np.nonzero(valid)
    mins = (forecast.arrival_time[rows, cols] - forecast.t_now) / 60.0
    b_idx = np.clip((mins / horizon_min * bins).astype(np.int64), 0, bins - 1)
    flat = cols * bins + b_idx
    np.maximum.at(out.reshape(-1), flat, forecast.pressure[rows, cols])
    return np.where(np.isneginf(out), np.nan, out)
