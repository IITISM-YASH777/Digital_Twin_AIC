#!/usr/bin/env python
"""Run the plant for 20 production days and publish the dataset.

This is one of only two modules allowed to import twin.plant (the other is
gen_configs.py); tests/test_isolation.py enforces that. Everything it writes
falls into two clearly separated groups:

  telemetry_*.parquet   masked, noisy, partial. The twin may read these.
  truth_*.parquet       ground truth. Only src/twin/eval may read these, and
                        only to score predictions that were already made.

Phase gate P1: `make data` must produce 20 days, land the per-vehicle defect
rate inside [1.5%, 3.5%], and show a cause decomposition that is not degenerate.
Those are asserted here rather than eyeballed, so a tuning change that quietly
breaks them fails the build instead of the presentation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from twin.config import load_line, seed_for                      # noqa: E402
from twin.plant.emit import emit_ticks, emit_visits              # noqa: E402
from twin.plant.hidden import CAUSES, HiddenState, derive_characteristic_truth  # noqa: E402
from twin.plant.inspection import inspect, summarise             # noqa: E402
from twin.plant.quality import (cause_decomposition, generate_quality,  # noqa: E402
                                per_vehicle_defect)
from twin.plant.world import simulate_day                        # noqa: E402

N_DAYS = 20
TRAIN_DAYS = list(range(1, 15))      # 1..14
CALIB_DAYS = [15, 16]
TEST_DAYS = [17, 18, 19, 20]
REPLAY_DAY = 17                      # the day the live demo replays at 60x

DEFECT_RATE_MIN, DEFECT_RATE_MAX = 0.015, 0.035

#: Gauge error on a recorded measurement, as a fraction of tolerance
#: half width. The model therefore trains on a noisy label and is scored
#: against the true margin, which is the realistic arrangement.
GAUGE_LABEL_NOISE = 0.035
MAX_SINGLE_CAUSE_SHARE = 0.60
MIN_LIVE_CAUSES = 4
MIN_CAUSE_SHARE = 0.03

# Telemetry values are float32; timestamps stay float64 so second-level
# arithmetic over a 20-day horizon does not lose resolution.
F64_COLUMNS = {"ts", "t_entry", "t_exit"}


def _to_frame(rec: dict) -> pd.DataFrame:
    out = {}
    for k, v in rec.items():
        v = np.asarray(v)
        if k in F64_COLUMNS:
            out[k] = v.astype(np.float64)
        elif v.dtype.kind == "f":
            out[k] = v.astype(np.float32)
        else:
            out[k] = v
    return pd.DataFrame(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--line", default="config/line_alpha.yaml")
    ap.add_argument("--days", type=int, default=N_DAYS)
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--no-ticks", action="store_true",
                    help="skip the 1 Hz replay stream (faster; UI demo needs it)")
    args = ap.parse_args(argv)

    assert set(TRAIN_DAYS) & set(TEST_DAYS) == set(), "train/test overlap"
    assert set(CALIB_DAYS) & set(TEST_DAYS) == set(), "calibration/test overlap"
    assert max(TRAIN_DAYS) < min(CALIB_DAYS) < min(TEST_DAYS), \
        "splits must be chronological: a twin cannot train on the future"

    cfg = load_line(args.line)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    print(cfg.summary())
    print(f"simulating {args.days} days -> {out.relative_to(ROOT)}/")

    # Characteristic causal structure is fixed for the plant, not per day.
    rng_quality = np.random.default_rng(seed_for("quality"))
    char_truth = derive_characteristic_truth(cfg, rng_quality)
    rng_inspect = np.random.default_rng(seed_for("inspection"))
    rng_emit = np.random.default_rng(seed_for("emission"))
    # Gauge error draws from its own stream so that adding or removing the
    # measurement feed cannot shift the plant's own quality outcomes.
    rng_gauge = np.random.default_rng(seed_for("gauge"))

    visits, defects, truth_rows, vehicles, labels = [], [], [], [], []
    records = []
    ticks_frame = None
    t_start = time.time()
    n_veh_total = 0
    n_defective = 0

    for day in range(1, args.days + 1):
        rng_day = np.random.default_rng(seed_for("hidden_state") + day)
        hidden = HiddenState(cfg, rng_day, day)
        d = simulate_day(cfg, hidden, rng_day, day,
                         t0=(day - 1) * 86400.0, vin_start=(day - 1) * 100000)
        q = generate_quality(cfg, char_truth, d, rng_quality)
        insp = inspect(cfg, d, q, rng_inspect)

        visits.append(_to_frame(emit_visits(cfg, d, q, rng_emit)))
        defects.append(_to_frame(insp))

        # The plant's QA record: what the inspection bays logged, plus the cause
        # code a quality engineer assigned after investigating. That is a HUMAN
        # LABEL held in the QA system, not the simulator's hidden state, so the
        # product may read it -- unlike truth_*.parquet. It carries no margin,
        # no true pressure and no hidden driver values.
        rec = {k: v for k, v in insp.items() if k != "cause"}
        rec["cause_code"] = insp["cause"]
        records.append(_to_frame(rec))

        n_veh, n_st = d.t_arrive.shape
        truth_rows.append(pd.DataFrame({
            "day": np.full(n_veh * n_st, day, dtype=np.int64),
            "vin": np.repeat(d.vin[:, None], n_st, axis=1).ravel(),
            "station_id": np.tile(np.arange(1, n_st + 1), (n_veh, 1)).ravel(),
            "margin_norm": q.margin_norm.ravel().astype(np.float32),
            "defect": q.defect.ravel(),
            "cause": q.cause.ravel().astype(np.int8),
            "true_pressure": d.pressure.ravel().astype(np.float32),
            "true_available_s": d.available_time_s.ravel().astype(np.float32),
            "t_depart": d.t_depart.ravel(),
        }))
        # The plant's quality-measurement historian: what a gauge or an
        # inspection bay actually recorded, gauge error included. This is a
        # legitimate training input -- it is measurement, not hidden state --
        # and it is the same feed a real deployment would learn from. Only
        # stations that apply a characteristic produce a reading.
        meas_mask = q.has_char[None, :] & np.ones((n_veh, 1), dtype=bool)
        mv, ms = np.nonzero(meas_mask)
        gauge = rng_gauge.normal(0.0, GAUGE_LABEL_NOISE, size=mv.size)
        labels.append(pd.DataFrame({
            "day": np.full(mv.size, day, dtype=np.int64),
            "vin": d.vin[mv],
            "station_id": (ms + 1).astype(np.int64),
            "measured_margin_norm": (q.margin_norm[mv, ms] + gauge).astype(np.float32),
        }))

        vehicles.append(pd.DataFrame({
            "day": np.full(n_veh, day, dtype=np.int64),
            "vin": d.vin, "variant": d.variant, "shift": d.shift,
            "defective": per_vehicle_defect(q),
            "t_enter": d.t_arrive[:, 0], "t_exit": d.t_depart[:, -1],
        }))

        n_veh_total += n_veh
        n_defective += int(per_vehicle_defect(q).sum())

        if day == REPLAY_DAY and not args.no_ticks:
            ticks_frame = _to_frame(emit_ticks(cfg, d, q, rng_emit))

        if day % 5 == 0 or day == args.days:
            print(f"  day {day:2d}/{args.days}  "
                  f"{time.time() - t_start:5.1f}s elapsed")

    visits = pd.concat(visits, ignore_index=True)
    defects = pd.concat(defects, ignore_index=True)
    truth = pd.concat(truth_rows, ignore_index=True)
    vehicles = pd.concat(vehicles, ignore_index=True)
    labels = pd.concat(labels, ignore_index=True)
    records = pd.concat(records, ignore_index=True)

    # ---------------------------------------------------------------- gates
    rate = n_defective / n_veh_total
    dec = {}
    causes = defects["cause"].to_numpy()
    for i, c in enumerate(CAUSES):
        dec[c] = float((causes == i).mean()) if causes.size else 0.0

    print("\n--- realised plant behaviour -------------------------------------")
    print(f"vehicles              {n_veh_total:,}")
    print(f"per-vehicle defect rate {rate:.3%}   "
          f"[gate {DEFECT_RATE_MIN:.1%} - {DEFECT_RATE_MAX:.1%}]")
    print(f"committed defects     {len(defects):,}")
    print("cause decomposition:")
    for c, v in sorted(dec.items(), key=lambda kv: -kv[1]):
        print(f"    {c:<10} {v:6.1%}")
    print("detection mix:")
    for k, v in summarise({k: defects[k].to_numpy() for k in defects}).items():
        print(f"    {k:<20} {v:.3f}" if isinstance(v, float) else f"    {k:<20} {v}")

    assert DEFECT_RATE_MIN <= rate <= DEFECT_RATE_MAX, (
        f"per-vehicle defect rate {rate:.3%} outside the required "
        f"[{DEFECT_RATE_MIN:.1%}, {DEFECT_RATE_MAX:.1%}] band -- retune "
        "hidden.BIAS_SCALE")
    top = max(dec.values())
    live = sum(1 for v in dec.values() if v >= MIN_CAUSE_SHARE)
    assert top <= MAX_SINGLE_CAUSE_SHARE, (
        f"cause decomposition is degenerate: one cause owns {top:.1%} of "
        "defects. Four-class attribution would be theatre and the pressure "
        "ablation would measure a tautology.")
    assert live >= MIN_LIVE_CAUSES, (
        f"only {live} causes clear {MIN_CAUSE_SHARE:.0%} of defects; "
        f"need {MIN_LIVE_CAUSES}")

    # ---------------------------------------------------------------- write
    visits.to_parquet(out / "telemetry_visits.parquet", index=False)
    defects.to_parquet(out / "truth_defects.parquet", index=False)
    truth.to_parquet(out / "truth_quality.parquet", index=False)
    vehicles.to_parquet(out / "truth_vehicles.parquet", index=False)
    labels.to_parquet(out / "labels_margin.parquet", index=False)
    records.to_parquet(out / "quality_records.parquet", index=False)
    if ticks_frame is not None:
        ticks_frame.to_parquet(out / "telemetry_ticks.parquet", index=False)

    meta = dict(
        line=cfg.id, line_config=str(cfg.source_path.relative_to(ROOT)),
        n_days=args.days, n_vehicles=int(n_veh_total), n_stations=cfg.n_stations,
        takt_s=cfg.takt_s, defect_rate=rate, n_defects=int(len(defects)),
        cause_decomposition=dec,
        detection_mix={k: float(v) for k, v in
                       summarise({k: defects[k].to_numpy() for k in defects}).items()},
        splits=dict(train=TRAIN_DAYS, calibrate=CALIB_DAYS, test=TEST_DAYS),
        replay_day=REPLAY_DAY,
        seed_master=int(seed_for("hidden_state") - 3001),
        generated_s=round(time.time() - t_start, 2),
    )
    (out / "dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n--- written ------------------------------------------------------")
    rows = {"telemetry_visits.parquet": len(visits),
            "telemetry_ticks.parquet": 0 if ticks_frame is None else len(ticks_frame),
            "truth_defects.parquet": len(defects),
            "truth_quality.parquet": len(truth),
            "truth_vehicles.parquet": len(vehicles),
            "labels_margin.parquet": len(labels),
            "quality_records.parquet": len(records)}
    for f in sorted(out.glob("*.parquet")):
        print(f"    {f.name:<28} {f.stat().st_size / 1e6:7.1f} MB  "
              f"{rows.get(f.name, 0):>10,} rows")
    print("    dataset_meta.json")
    print(f"\nP1 gate PASSED in {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
