"""What-if scenarios.

This is what proves the thing is a twin and not a dashboard: the same forward
simulator that produced the forecast is re-run against a counterfactual line and
the pressure delta is reported. Nothing is refitted, nothing is looked up -- the
model of the world is executed again under different inputs.

Three scenarios:

  RE-SEQUENCE     reorder the next 20 vehicles to de-cluster high-content
                  variants. The cheapest intervention on this list: it costs
                  nothing but scheduling attention, and clustered V3s are the
                  main source of pressure excursions on this line.
  ADD BUFFER      raise buffer capacity before a chosen station. Capital spend,
                  and only possible during a maintenance window.
  SLOW A STATION  inject a slowdown and watch it propagate. Not a proposal --
                  a stress test, and the clearest demonstration that delay
                  moves in both directions.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..ingest.opcua_adapter import BuildSequence
from ..kernel import forward_sim as FS


@dataclass
class ScenarioResult:
    key: str
    title: str
    description: str
    baseline_mean_pressure: float
    scenario_mean_pressure: float
    baseline_over_one: float
    scenario_over_one: float
    baseline_peak: float
    scenario_peak: float
    per_station_delta: np.ndarray
    detail: dict
    #: Same statistics restricted to the (vehicle, station) cells the scenario
    #: actually touched. A mean over all 3,800 cells in the horizon washes a
    #: real local effect down to zero, which makes a genuine improvement look
    #: like no improvement.
    affected_cells: int = 0
    affected_baseline: float = float("nan")
    affected_scenario: float = float("nan")
    peak_delta: float = float("nan")

    @property
    def mean_delta(self) -> float:
        return self.scenario_mean_pressure - self.baseline_mean_pressure

    @property
    def over_one_delta(self) -> float:
        return self.scenario_over_one - self.baseline_over_one

    def as_dict(self) -> dict:
        return dict(
            key=self.key, title=self.title, description=self.description,
            baseline_mean_pressure=self.baseline_mean_pressure,
            scenario_mean_pressure=self.scenario_mean_pressure,
            mean_delta=self.mean_delta,
            baseline_share_over_1=self.baseline_over_one,
            scenario_share_over_1=self.scenario_over_one,
            share_over_1_delta=self.over_one_delta,
            baseline_peak=self.baseline_peak,
            scenario_peak=self.scenario_peak,
            peak_delta=self.peak_delta,
            affected_cells=self.affected_cells,
            affected_baseline=self.affected_baseline,
            affected_scenario=self.affected_scenario,
            per_station_delta=[float(x) for x in self.per_station_delta],
            detail=self.detail,
        )


def _stats(fc: FS.Forecast):
    p = fc.pressure[fc.valid]
    p = p[np.isfinite(p)]
    if p.size == 0:
        return float("nan"), float("nan"), float("nan")
    return float(p.mean()), float((p > 1.0).mean()), float(p.max())


def _per_station(fc: FS.Forecast, n_stations: int) -> np.ndarray:
    out = np.full(n_stations, np.nan)
    for i in range(n_stations):
        col = fc.pressure[fc.valid[:, i], i]
        col = col[np.isfinite(col)]
        if col.size:
            out[i] = float(col.mean())
    return out


def _result(key, title, description, base, scen, cfg, detail):
    b_mean, b_over, b_peak = _stats(base)
    s_mean, s_over, s_peak = _stats(scen)
    delta = _per_station(scen, cfg.n_stations) - _per_station(base, cfg.n_stations)

    # Cells the scenario actually moved, by more than float noise.
    shared = base.valid & scen.valid
    if shared.shape == scen.pressure.shape:
        diff = np.where(shared, scen.pressure - base.pressure, np.nan)
        touched = np.isfinite(diff) & (np.abs(diff) > 1e-9)
    else:
        touched = np.zeros_like(shared)

    n_touched = int(touched.sum())
    aff_b = float(base.pressure[touched].mean()) if n_touched else float("nan")
    aff_s = float(scen.pressure[touched].mean()) if n_touched else float("nan")

    return ScenarioResult(key=key, title=title, description=description,
                          baseline_mean_pressure=b_mean,
                          scenario_mean_pressure=s_mean,
                          baseline_over_one=b_over, scenario_over_one=s_over,
                          baseline_peak=b_peak, scenario_peak=s_peak,
                          per_station_delta=delta, detail=detail,
                          affected_cells=n_touched,
                          affected_baseline=aff_b, affected_scenario=aff_s,
                          peak_delta=s_peak - b_peak)


# --------------------------------------------------------------------------- 1
def resequence(cfg, snap, sequence, in_flight, n_ahead=20, horizon_min=90.0):
    """De-cluster high-content variants across the next `n_ahead` releases.

    The reorder is a deterministic interleave: sort the window's variants so
    that high-content units are spread as evenly as the mix allows, then
    reassign them to the existing release slots. Total model mix over the window
    is unchanged -- this buys pressure relief with sequencing alone, no capital
    spend and no change to what the plant owes its customers today.
    """
    base = FS.run(cfg, snap, sequence, in_flight, horizon_min)

    upcoming = np.flatnonzero(sequence.release_s >= snap.t_now)[:n_ahead]
    if upcoming.size < 4:
        return _result("resequence", "Re-sequence next 20 vehicles",
                       "not enough un-released vehicles in the horizon",
                       base, base, cfg, {"n_moved": 0})

    variants = sequence.variant[upcoming].copy()
    order = np.argsort(-variants, kind="mergesort")     # high content first
    spread = np.empty_like(order)
    # Deal the sorted variants round-robin into evenly spaced slots.
    n = order.size
    stride = max(int(np.ceil(n / max(int((variants > 0).sum()), 1))), 1)
    slots, used = [], np.zeros(n, dtype=bool)
    for start in range(stride):
        for j in range(start, n, stride):
            if not used[j]:
                slots.append(j)
                used[j] = True
    spread[np.asarray(slots)] = order
    new_variants = variants[spread]

    seq2 = BuildSequence(sequence.vin.copy(), sequence.variant.copy(),
                         sequence.release_s.copy())
    seq2.variant[upcoming] = new_variants
    scen = FS.run(cfg, snap, seq2, in_flight, horizon_min)

    moved = int((new_variants != variants).sum())
    return _result(
        "resequence", "Re-sequence next 20 vehicles",
        f"De-clustered high-content variants across the next {upcoming.size} "
        f"releases; {moved} units changed slot, model mix unchanged.",
        base, scen, cfg,
        {"n_moved": moved, "n_window": int(upcoming.size),
         "variants_before": variants.tolist(),
         "variants_after": new_variants.tolist()})


# --------------------------------------------------------------------------- 2
def add_buffer(cfg, snap, sequence, in_flight, station_id, extra=4,
               horizon_min=90.0):
    """Raise the buffer capacity downstream of `station_id`."""
    base = FS.run(cfg, snap, sequence, in_flight, horizon_min)

    cfg2 = _clone_with_buffer(cfg, station_id, extra)
    scen = FS.run(cfg2, snap, sequence, in_flight, horizon_min)

    old = int(cfg.buffer_capacity[station_id - 1])
    return _result(
        "add_buffer", f"Add {extra} buffer slots after station {station_id}",
        f"Buffer after station {station_id} raised from {old} to {old + extra} "
        f"units. Capital spend, and only installable during a maintenance window.",
        base, scen, cfg, {"station_id": station_id, "from": old, "to": old + extra})


def _clone_with_buffer(cfg, station_id, extra):
    """Shallow clone of the line config with one buffer enlarged.

    The forward simulator reads `buffer_capacity` only, so mutating a copy of
    that array is enough and avoids re-parsing the YAML per scenario.
    """
    import copy
    cfg2 = copy.copy(cfg)
    cap = cfg.buffer_capacity.copy()
    cap[station_id - 1] = max(1, cap[station_id - 1] + extra)
    cfg2.buffer_capacity = cap
    return cfg2


# --------------------------------------------------------------------------- 3
def slow_station(cfg, snap, sequence, in_flight, station_id, factor=1.5,
                 horizon_min=90.0):
    """Stress test: make one station `factor` times slower and watch it spread.

    Upstream stations block, downstream stations starve, and both show up in the
    per-station pressure delta. If delay only ever moved one way, this scenario
    would show a one-sided profile.
    """
    base = FS.run(cfg, snap, sequence, in_flight, horizon_min)

    snap2 = replace(snap, efficiency=snap.efficiency.copy())
    snap2.efficiency[station_id - 1] *= factor
    scen = FS.run(cfg, snap2, sequence, in_flight, horizon_min)

    return _result(
        "slow_station", f"Station {station_id} runs {factor:.0%} of nominal speed",
        f"Injected a {(factor - 1) * 100:.0f}% slowdown at station {station_id}. "
        "Upstream blocks, downstream starves.",
        base, scen, cfg, {"station_id": station_id, "factor": factor})


def run_all(cfg, snap, sequence, in_flight, buffer_station=None,
            slow_target=None, horizon_min=90.0):
    """All three, for the manager view."""
    n = cfg.n_stations
    buffer_station = buffer_station or int(np.argmax(cfg.buffer_capacity < 3) + 1)
    slow_target = slow_target or max(2, n // 2)
    return [
        resequence(cfg, snap, sequence, in_flight, horizon_min=horizon_min),
        add_buffer(cfg, snap, sequence, in_flight, buffer_station,
                   horizon_min=horizon_min),
        slow_station(cfg, snap, sequence, in_flight, slow_target,
                     horizon_min=horizon_min),
    ]
