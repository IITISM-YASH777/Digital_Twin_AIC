"""The twin's estimate of the line's current state, from telemetry only.

Everything here is inferred. The plant knows its operators' fatigue curves and
its tools' wear counters; the twin sees cycle times that are a little longer
than they were an hour ago and has to work out what that implies.

What is maintained per station:
    t_free            when the station is next expected to be free
    efficiency        observed service time / planned work content, EWMA a=0.2
    efficiency_var    dispersion of that ratio -- feeds forecast confidence
    blocked_ewma      per-unit seconds lost to downstream saturation
    starved_ewma      per-unit seconds gained waiting for work
    buffer_level      units sitting downstream of the station
    staleness_s       seconds since this station last published anything
    up                whether the station is believed to be running

MISSING DATA IS CARRIED FORWARD WITH AN EXPLICIT STALENESS COUNTER rather than
imputed away. During the 20-minute comms outage the plant injects once per day,
a station's estimates freeze and its staleness climbs; the forward simulator
widens that station's confidence interval accordingly instead of pretending the
last known value is still fresh. A twin that silently imputes is a twin that
lies confidently.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import pressure as P

#: A station that has published nothing for this long is treated as suspect and
#: its forecast confidence is discounted. Two takts of silence on a line that
#: publishes every unit is already anomalous.
STALE_SUSPECT_S = 150.0

#: Beyond this, the station is treated as down rather than merely quiet.
STALE_DOWN_S = 600.0

#: EWMA weight, matching the plant's own smoothing so the two pressure series
#: are not separated by a filtering artefact.
ALPHA = P.EWMA_ALPHA


@dataclass
class StateSnapshot:
    """Immutable view handed to the forward simulator and the feature builder."""
    t_now: float
    t_free: np.ndarray
    efficiency: np.ndarray
    efficiency_sd: np.ndarray
    blocked_ewma: np.ndarray
    starved_ewma: np.ndarray
    buffer_level: np.ndarray
    staleness_s: np.ndarray
    up: np.ndarray
    pressure_now: np.ndarray
    pressure_ewma: np.ndarray
    last_vin: np.ndarray
    n_seen: np.ndarray

    @property
    def any_stale(self) -> bool:
        return bool((self.staleness_s > STALE_SUSPECT_S).any())


class LineState:
    """Rolling state estimate. Feed it telemetry in timestamp order."""

    def __init__(self, cfg):
        n = cfg.n_stations
        self.cfg = cfg
        self.n = n
        self.t_now = -np.inf

        # Efficiency starts at 1.0: absent evidence, believe the process plan.
        self.efficiency = np.ones(n, dtype=np.float64)
        self.efficiency_m2 = np.full(n, 0.02, dtype=np.float64)   # EWMA of squared dev
        self.blocked_ewma = np.zeros(n, dtype=np.float64)
        self.starved_ewma = np.zeros(n, dtype=np.float64)
        self.pressure_ewma = np.full(n, np.nan, dtype=np.float64)
        self.pressure_now = np.full(n, np.nan, dtype=np.float64)

        self.t_free = np.full(n, -np.inf, dtype=np.float64)
        self.last_seen = np.full(n, -np.inf, dtype=np.float64)
        self.last_vin = np.full(n, -1, dtype=np.int64)
        self.n_seen = np.zeros(n, dtype=np.int64)
        self.buffer_level = np.zeros(n, dtype=np.float64)
        self.fault_active = np.zeros(n, dtype=bool)

        # Entry time per VIN, for transit lateness. Bounded: vehicles are
        # dropped once they leave the line.
        self._entry_time = {}
        self._depart_station = {}

    # ------------------------------------------------------------------ feed
    def ingest(self, frame) -> "LineState":
        """Fold a batch of visit records into the estimate.

        Records must be in timestamp order. Any field may be NaN.
        """
        if len(frame) == 0:
            return self

        st = frame["station_id"].to_numpy().astype(np.int64) - 1
        vin = frame["vin"].to_numpy().astype(np.int64)
        var = frame["variant"].to_numpy().astype(np.int64)
        ts = frame["ts"].to_numpy().astype(np.float64)
        t_entry = frame["t_entry"].to_numpy().astype(np.float64)
        t_exit = frame["t_exit"].to_numpy().astype(np.float64)
        cyc = frame["cycle_time_s"].to_numpy().astype(np.float64)
        blk = frame["blocked_s"].to_numpy().astype(np.float64)
        srv = frame["starved_s"].to_numpy().astype(np.float64)
        buf = frame["buffer_out"].to_numpy().astype(np.float64)
        fault = frame["fault_code"].to_numpy().astype(np.float64)

        planned = self.cfg.work_content                      # (n, 3)
        takt = self.cfg.takt_s
        floor = P.FLOOR_FRACTION * takt
        ceil_ = P.MAX_WINDOW_FRACTION * takt
        rec_amort = P.RECOVERY_AMORTISE_UNITS
        rec_cap = P.RECOVERY_CAP_FRACTION * takt

        for k in range(st.size):
            i = int(st[k])
            self.t_now = max(self.t_now, float(ts[k]))

            # Entry into the line: remember it for transit lateness.
            if i == 0 and np.isfinite(t_entry[k]):
                self._entry_time[int(vin[k])] = float(t_entry[k])

            seen_anything = False

            if np.isfinite(t_exit[k]):
                self.t_free[i] = float(t_exit[k])
                seen_anything = True
            if np.isfinite(buf[k]):
                self.buffer_level[i] = float(buf[k])
            if np.isfinite(fault[k]):
                self.fault_active[i] = fault[k] > 0

            # --- service time and efficiency ------------------------------
            if np.isfinite(cyc[k]) and np.isfinite(blk[k]):
                service = max(cyc[k] - blk[k], 1e-3)
                plan = planned[i, int(var[k])]
                ratio = service / plan
                # Guard against a stuck-at or wildly corrupt sample poisoning
                # the estimate the forward simulator depends on.
                if 0.2 < ratio < 5.0:
                    dev = ratio - self.efficiency[i]
                    self.efficiency[i] += ALPHA * dev
                    self.efficiency_m2[i] += ALPHA * (dev * dev - self.efficiency_m2[i])
                    seen_anything = True

            if np.isfinite(blk[k]):
                self.blocked_ewma[i] += ALPHA * (blk[k] - self.blocked_ewma[i])
                seen_anything = True
            if np.isfinite(srv[k]):
                self.starved_ewma[i] += ALPHA * (srv[k] - self.starved_ewma[i])
                seen_anything = True

            # --- realised pressure for this visit -------------------------
            entry = self._entry_time.get(int(vin[k]))
            if entry is not None and np.isfinite(t_entry[k]):
                late = (t_entry[k] - entry) - i * takt
                # Scalar form of kernel.pressure.available_time. Called once per
                # telemetry record -- roughly 800k times over a full build -- so
                # it is inlined rather than routed through the array API, which
                # spent more time boxing scalars into ndarrays than computing.
                comp = late / rec_amort
                if comp < 0.0:
                    comp = 0.0
                elif comp > rec_cap:
                    comp = rec_cap
                avail = (takt - self.blocked_ewma[i] + self.starved_ewma[i] - comp)
                if avail < floor:
                    avail = floor
                elif avail > ceil_:
                    avail = ceil_
                p = float(planned[i, int(var[k])] / avail)
                self.pressure_now[i] = p
                prev = self.pressure_ewma[i]
                self.pressure_ewma[i] = p if not np.isfinite(prev) else \
                    prev + ALPHA * (p - prev)

            if seen_anything:
                self.last_seen[i] = float(ts[k])
                self.last_vin[i] = int(vin[k])
                self.n_seen[i] += 1

            self._depart_station[int(vin[k])] = i
            if i == self.n - 1:
                self._entry_time.pop(int(vin[k]), None)
                self._depart_station.pop(int(vin[k]), None)

        return self

    # ------------------------------------------------------------- snapshot
    def snapshot(self, t_now: float | None = None) -> StateSnapshot:
        t = self.t_now if t_now is None else float(t_now)
        staleness = np.where(np.isfinite(self.last_seen), t - self.last_seen, np.inf)
        up = (~self.fault_active) & (staleness < STALE_DOWN_S)
        return StateSnapshot(
            t_now=t,
            t_free=np.where(np.isfinite(self.t_free), self.t_free, t).copy(),
            efficiency=self.efficiency.copy(),
            efficiency_sd=np.sqrt(np.maximum(self.efficiency_m2, 1e-6)),
            blocked_ewma=self.blocked_ewma.copy(),
            starved_ewma=self.starved_ewma.copy(),
            buffer_level=self.buffer_level.copy(),
            staleness_s=staleness,
            up=up,
            pressure_now=self.pressure_now.copy(),
            pressure_ewma=self.pressure_ewma.copy(),
            last_vin=self.last_vin.copy(),
            n_seen=self.n_seen.copy(),
        )

    def entry_time_of(self, vin: int):
        return self._entry_time.get(int(vin))

    def in_flight(self) -> dict:
        """VIN -> index of the last station it was seen departing."""
        return dict(self._depart_station)
