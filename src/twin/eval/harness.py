"""Metrics M1-M6.

This package is the ONLY part of the codebase permitted to read the plant's
ground-truth artefacts, and it reads them through published parquet rather than
by importing the simulator (tests/test_isolation.py enforces both halves). It
scores predictions that were already made; it never participates in making them.

  M1  PR-AUC, at station-visit level and at vehicle level. Not ROC-AUC: with a
      0.1% positive rate, ROC is flattering to the point of being misleading.
  M2  Brier score and Expected Calibration Error, measured on the TEST days,
      which the isotonic calibrator never saw.
  M3  Precision@k and Recall@k at k = 10 alerts per shift -- the alert-fatigue
      budget. A supervisor will not action eighty alerts.
  M4  Lead time: how much warning, in minutes and in vehicles, before the defect
      was committed. Median and p10.
  M5  Cohort containment: vehicles that entered the line carrying an undetected
      defect, twin-assisted versus the reactive status quo B2.
  M6  Forecast fidelity: predicted versus actual arrival time, MAE by horizon
      bucket. Reported even at 90 minutes, where it looks worst.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..risk import calibrate as C

ALERT_BUDGET_PER_SHIFT = 10
HORIZON_BUCKETS = ((0.0, 15.0), (15.0, 45.0), (45.0, 90.0))


def average_precision(y_true, score) -> float:
    """PR-AUC by the step-wise definition, written out so every baseline,
    ablation and gate provably computes the same quantity."""
    y = np.asarray(y_true).astype(bool)
    s = np.asarray(score, dtype=np.float64)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, y.size + 1)
    return float((precision * y).sum() / y.sum())


def precision_recall_at_k(y_true, score, groups, k=ALERT_BUDGET_PER_SHIFT):
    """Top-k per group (one group = one shift), pooled.

    Ranking globally and taking k*n_shifts would let a single bad shift consume
    the whole week's alert budget, which is not how a floor team works.
    """
    y = np.asarray(y_true).astype(bool)
    s = np.asarray(score, dtype=np.float64)
    g = np.asarray(groups)

    chosen = np.zeros(y.size, dtype=bool)
    for grp in np.unique(g):
        m = np.flatnonzero(g == grp)
        sm = s[m]
        sm = np.where(np.isfinite(sm), sm, -np.inf)
        top = m[np.argsort(-sm, kind="mergesort")[:k]]
        chosen[top] = True

    n_alerts = int(chosen.sum())
    hits = int((y & chosen).sum())
    precision = hits / n_alerts if n_alerts else float("nan")
    recall = hits / int(y.sum()) if y.sum() else float("nan")
    return precision, recall, n_alerts, hits


#: Bootstrap replicates for the PR-AUC interval. With ~100 positives in the test
#: set a point estimate on its own is close to meaningless -- per-day PR-AUC on
#: this data ranges over two orders of magnitude -- so the interval is reported
#: everywhere the point estimate is.
N_BOOTSTRAP = 300


def bootstrap_pr_auc(y_true, score, n=N_BOOTSTRAP, seed=12345):
    """Percentile bootstrap interval for PR-AUC, resampling rows."""
    y = np.asarray(y_true).astype(bool)
    s = np.asarray(score, dtype=np.float64)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    if y.sum() < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    vals = np.empty(n, dtype=np.float64)
    m = y.size
    for b in range(n):
        idx = rng.integers(0, m, size=m)
        vals[b] = average_precision(y[idx], s[idx])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


@dataclass
class MetricSet:
    """One scored configuration -- the full model, a baseline, or an ablation."""
    name: str
    n_rows: int = 0
    n_defects: int = 0
    base_rate: float = float("nan")
    pr_auc: float = float("nan")             # M1 station-visit level
    pr_auc_lo: float = float("nan")
    pr_auc_hi: float = float("nan")
    pr_auc_vehicle: float = float("nan")     # M1 vehicle level
    lift_over_base: float = float("nan")
    brier: float = float("nan")              # M2
    ece: float = float("nan")                # M2
    precision_at_k: float = float("nan")     # M3
    precision_lift: float = float("nan")
    recall_at_k: float = float("nan")        # M3
    n_alerts: int = 0
    n_alert_hits: int = 0
    lead_median_min: float = float("nan")    # M4
    lead_p10_min: float = float("nan")
    lead_median_vehicles: float = float("nan")
    cohort_exposed: float = float("nan")     # M5
    containment_vs_b2: float = float("nan")
    extra: dict = field(default_factory=dict)

    def as_row(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "extra"}


def score(name, meta, y_true_defect, proba, truth_quality=None, cfg=None,
          k=ALERT_BUDGET_PER_SHIFT, bootstrap=True) -> MetricSet:
    """Compute M1-M4 for one set of predictions."""
    y = np.asarray(y_true_defect).astype(bool)
    p = np.asarray(proba, dtype=np.float64)

    ms = MetricSet(name=name, n_rows=int(y.size), n_defects=int(y.sum()),
                   base_rate=float(y.mean()) if y.size else float("nan"))
    ms.pr_auc = average_precision(y, p)
    if bootstrap:
        ms.pr_auc_lo, ms.pr_auc_hi = bootstrap_pr_auc(y, p)
    ms.lift_over_base = ms.pr_auc / ms.base_rate if ms.base_rate > 0 else float("nan")
    ms.brier = C.brier_score(p, y)
    ms.ece = C.expected_calibration_error(p, y)

    shift = meta["shift"].to_numpy() if "shift" in meta else np.zeros(y.size)
    groups = meta["day"].astype(str).to_numpy() + "-" + pd.Series(shift).astype(str).to_numpy()
    ms.precision_at_k, ms.recall_at_k, ms.n_alerts, ms.n_alert_hits = \
        precision_recall_at_k(y, p, groups, k)
    # The number a floor supervisor actually cares about: of the ten things
    # flagged this shift, how much more likely is one to carry a real defect
    # than ten station visits picked at random?
    ms.precision_lift = (ms.precision_at_k / ms.base_rate
                         if ms.base_rate > 0 else float('nan'))

    # --- M1 at vehicle level ------------------------------------------------
    # A vehicle is at risk if ANY station on it is; combine independently.
    veh = pd.DataFrame({"day": meta["day"].to_numpy(), "vin": meta["vin"].to_numpy(),
                        "p": np.clip(p, 0.0, 1.0 - 1e-12), "y": y})
    agg = veh.groupby(["day", "vin"]).agg(
        p=("p", lambda s: 1.0 - float(np.prod(1.0 - s))), y=("y", "any"))
    ms.pr_auc_vehicle = average_precision(agg["y"].to_numpy(), agg["p"].to_numpy())

    # --- M4 lead time -------------------------------------------------------
    if truth_quality is not None:
        lead = _lead_times(meta, y, p, groups, truth_quality, k, cfg)
        ms.lead_median_min = lead["median_min"]
        ms.lead_p10_min = lead["p10_min"]
        ms.lead_median_vehicles = lead["median_vehicles"]
    return ms


def _lead_times(meta, y, p, groups, truth_quality, k, cfg) -> dict:
    """Minutes and vehicles of warning before the defect was committed.

    Only alerts that were actually raised (inside the per-shift budget) AND
    turned out to be real defects count. A warning nobody saw is not a warning.
    """
    chosen = np.zeros(y.size, dtype=bool)
    for grp in np.unique(groups):
        m = np.flatnonzero(groups == grp)
        sm = np.where(np.isfinite(p[m]), p[m], -np.inf)
        chosen[m[np.argsort(-sm, kind="mergesort")[:k]]] = True

    hit = np.flatnonzero(chosen & y)
    if hit.size == 0:
        return dict(median_min=float("nan"), p10_min=float("nan"),
                    median_vehicles=float("nan"))

    key = meta.iloc[hit][["day", "vin", "station_id", "t_now"]].copy()
    tq = truth_quality[["day", "vin", "station_id", "t_depart"]]
    merged = key.merge(tq, on=["day", "vin", "station_id"], how="left")
    lead_s = (merged["t_depart"].to_numpy() - merged["t_now"].to_numpy())
    lead_s = lead_s[np.isfinite(lead_s)]
    if lead_s.size == 0:
        return dict(median_min=float("nan"), p10_min=float("nan"),
                    median_vehicles=float("nan"))

    takt = cfg.takt_s if cfg is not None else 60.0
    return dict(
        median_min=float(np.median(lead_s) / 60.0),
        p10_min=float(np.percentile(lead_s, 10) / 60.0),
        median_vehicles=float(np.median(lead_s) / takt),
    )


#: An alert names a STATION that is about to be under time pressure, not one
#: doomed vehicle. The floor response is to go and watch that station. This is
#: how long that attention is assumed to last. Containment is reported at 0 too
#: -- credit only for the exact vehicle -- so the sensitivity is visible rather
#: than buried in a constant.
WATCH_WINDOW_S = 1800.0


def cohort_containment(meta, y, p, groups, truth_quality, defects, cfg,
                       k=ALERT_BUDGET_PER_SHIFT,
                       watch_window_s=WATCH_WINDOW_S) -> dict:
    """M5 -- how many vehicles entered the line carrying an undetected defect.

    The reactive status quo (B2) finds defects at end of line. Between the
    moment a defect is committed at station s and the moment it surfaces, every
    unit that passed station s under the same conditions is a member of the
    EXPOSED COHORT. That population is the cost of latency.

    Twin-assisted containment assumes one thing, stated plainly: an alert raised
    before a unit reaches a station sends a supervisor to watch THAT STATION for
    `watch_window_s`, and any defect committed there during the watch is caught
    at commit rather than running its full latent window.

    It does not assume the check always succeeds, it gives the twin no credit
    for stations it never alerted on, and with watch_window_s=0 it collapses to
    the strictest possible reading -- credit only where the twin named the exact
    vehicle. Both are reported.
    """
    chosen = np.zeros(len(y), dtype=bool)
    for grp in np.unique(groups):
        m = np.flatnonzero(groups == grp)
        sm = np.where(np.isfinite(p[m]), p[m], -np.inf)
        chosen[m[np.argsort(-sm, kind="mergesort")[:k]]] = True

    alerted = set(map(tuple, meta.loc[chosen, ["day", "vin", "station_id"]]
                      .to_numpy().tolist()))
    # Station watches opened by those alerts: (day, station) -> sorted alert times.
    watches = {}
    if watch_window_s > 0:
        sub = meta.loc[chosen, ["day", "station_id", "pred_arrival"]]
        for d, st, ta in sub.to_numpy():
            watches.setdefault((int(d), int(st)), []).append(float(ta))
        for key in watches:
            watches[key] = np.sort(np.asarray(watches[key]))

    tq = truth_quality
    exposed_b2, exposed_twin, n = 0.0, 0.0, 0
    for row in defects.itertuples(index=False):
        station = int(row.commit_station) + 1
        tc, td = float(row.commit_time), float(row.detect_time)
        if not np.isfinite(td):
            td = float(tq["t_depart"].max())          # escaped: exposed to the end

        same = tq[(tq["station_id"] == station) & (tq["day"] == row.day)]
        window = same[(same["t_depart"] > tc) & (same["t_depart"] <= td)]
        cohort = float(len(window))

        contained = (int(row.day), int(row.vin), station) in alerted
        if not contained and watch_window_s > 0:
            times = watches.get((int(row.day), station))
            if times is not None:
                j = int(np.searchsorted(times, tc, side="right")) - 1
                contained = j >= 0 and (tc - times[j]) <= watch_window_s

        exposed_b2 += cohort
        exposed_twin += 0.0 if contained else cohort
        n += 1

    containment = (1.0 - exposed_twin / exposed_b2) if exposed_b2 > 0 else float("nan")
    return dict(n_defects=n, exposed_b2=exposed_b2, exposed_twin=exposed_twin,
                containment=containment,
                mean_cohort_b2=exposed_b2 / n if n else float("nan"))


def forecast_fidelity(cfg, source, days, seq_factory, cadence_s=1200.0,
                      horizon_min=90.0) -> dict:
    """M6 -- predicted arrival time versus actual, MAE by horizon bucket.

    Reported at all three buckets including 45-90 minutes, where the twin's
    single-efficiency-per-station model is at its weakest. That degradation is
    the honest boundary of the forward simulation and hiding it would make every
    other number here less believable, not more.
    """
    from ..kernel import forward_sim as FS
    from ..kernel.state import LineState

    buckets = {f"{int(a)}-{int(b)}min": [] for a, b in HORIZON_BUCKETS}
    naive = {k: [] for k in buckets}

    for day in days:
        src = source.restrict_to_days([day])
        if len(src) == 0:
            continue
        full = src.window(src.t_min, src.t_max)
        seq = seq_factory(full, cfg.takt_s)

        actual = {}
        for vin, sid, te in zip(full["vin"].to_numpy(), full["station_id"].to_numpy(),
                                full["t_entry"].to_numpy()):
            if np.isfinite(te):
                actual[(int(vin), int(sid))] = float(te)

        t = src.t_min + cadence_s
        state = LineState(cfg)
        t_prev = src.t_min
        while t < src.t_max:
            state.ingest(src.window(t_prev, t))
            snap = state.snapshot(t)
            fc = FS.run(cfg, snap, seq.horizon(t, horizon_min),
                        state.in_flight(), horizon_min)
            if fc.vin.size:
                obs_cycle = float(np.nanmean(
                    src.window(t - 1800.0, t)["cycle_time_s"].to_numpy()))
                lead = fc.horizon_minutes()
                for j in range(fc.vin.size):
                    i0 = int(fc.start_station[j])
                    ready = fc.arrival_time[j, i0]
                    vin = int(fc.vin[j])
                    for i in np.flatnonzero(fc.valid[j]):
                        pred = fc.arrival_time[j, i]
                        a = actual.get((vin, int(i) + 1))
                        if a is None or not np.isfinite(pred):
                            continue
                        h = lead[j, i]
                        for (lo, hi), name in zip(HORIZON_BUCKETS, buckets):
                            if lo <= h < hi:
                                buckets[name].append(abs(pred - a))
                                naive[name].append(
                                    abs(ready + (i - i0) * obs_cycle - a))
                                break
            t_prev, t = t, t + cadence_s

    out = {}
    for name in buckets:
        tw = np.asarray(buckets[name])
        nv = np.asarray(naive[name])
        out[name] = dict(
            n=int(tw.size),
            twin_mae_s=float(tw.mean()) if tw.size else float("nan"),
            persistence_mae_s=float(nv.mean()) if nv.size else float("nan"),
            improvement=float(1.0 - tw.mean() / nv.mean()) if tw.size else float("nan"),
        )
    return out
