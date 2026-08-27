"""PFMEA severity-weighted alert ranking.

A calibrated probability tells you how likely a defect is. It does not tell you
whether to care. An 0.8% chance of a cosmetic orange-peel defect at a paint
booth and an 0.8% chance of an under-torqued suspension joint are the same
number and completely different problems.

    expected_cost = P(defect)
                    x SUM_d  P(escape to detection point d)
                             x cost_d
                             x severity_weight

The escape probabilities follow the plant's inspection topology, which is
process data everyone on site has: where the inspection bays are, and which
stations self-check. A defect committed at station 35 has no mid-line
inspection ahead of it, so it is worth materially more to catch early than an
identical defect at station 8. That asymmetry is invisible to a probability
ranking and is exactly what ablation A4 measures.

The DETECTION RATES below are the twin's own declared assumptions, not the
plant's true constants -- the twin has no access to those, and a real deployment
would estimate them from historical escape data. They are stated in
docs/ASSUMPTIONS.md and are deliberately conservative.

GRADE BANDS, and this wording matters:

    Grade A  act now      -- the human lead decides outright
    Grade B  evaluate     -- the human lead reviews the cause
    Grade C  monitor

The system recommends. The human decides. There is no write path to the line
anywhere in this codebase.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

#: The twin's assumed detection efficacy at each inspection point. Estimated
#: from historical escape rates in a real deployment; declared here.
ASSUMED_P_IN_STATION = 0.15      # full-tier stations only
ASSUMED_P_MID_LINE = 0.40
ASSUMED_P_END_OF_LINE = 0.90

#: Mid-line rework costs less than an end-of-line teardown but far more than
#: catching it in the station. Stated as a fraction of the EOL cost because the
#: PFMEA sheet carries three cost columns, not four.
MID_LINE_COST_FRACTION = 0.60

#: PFMEA detection rank runs 1 (obvious) to 10 (undetectable). It scales how
#: much of the nominal detection probability actually materialises.
def detection_multiplier(rank):
    return np.clip(1.15 - 0.06 * np.asarray(rank, dtype=np.float64), 0.30, 1.0)


GRADE_A, GRADE_B, GRADE_C = "A", "B", "C"


@dataclass
class CostModel:
    """Per-station expected cost of one defect, before probability."""
    station_ids: np.ndarray
    cost_given_defect: np.ndarray       # (n_stations,) currency
    top_failure_mode: list              # (n_stations,) worst mode by cost
    top_severity: np.ndarray
    n_modes: np.ndarray
    grade_a_threshold: float = float("nan")
    grade_b_threshold: float = float("nan")

    def per_row(self, station_id) -> np.ndarray:
        idx = np.asarray(station_id, dtype=np.int64) - 1
        return self.cost_given_defect[idx]

    def expected_cost(self, station_id, p_defect) -> np.ndarray:
        return self.per_row(station_id) * np.asarray(p_defect, dtype=np.float64)

    def grade(self, expected_cost) -> np.ndarray:
        ec = np.asarray(expected_cost, dtype=np.float64)
        out = np.full(ec.shape, GRADE_C, dtype=object)
        out[ec >= self.grade_b_threshold] = GRADE_B
        out[ec >= self.grade_a_threshold] = GRADE_A
        return out

    def mode_of(self, station_id):
        return self.top_failure_mode[int(station_id) - 1]


def build(cfg, pfmea: pd.DataFrame) -> CostModel:
    """Reduce the PFMEA sheet to a per-station expected cost of one defect."""
    sheet = pfmea[pfmea["line"] == cfg.id]
    n = cfg.n_stations

    mid_after = cfg.mid_line_inspection_after
    cost = np.zeros(n, dtype=np.float64)
    top_mode = ["-"] * n
    top_sev = np.zeros(n, dtype=np.float64)
    n_modes = np.zeros(n, dtype=np.int64)

    for station, grp in sheet.groupby("station_id", sort=True):
        i = int(station) - 1
        if i < 0 or i >= n:
            continue

        det_mult = detection_multiplier(grp["detection_rank"].to_numpy())
        p_in = (ASSUMED_P_IN_STATION * det_mult) if cfg.has_param[i] else np.zeros(len(grp))
        p_mid = (ASSUMED_P_MID_LINE * det_mult) if station <= mid_after \
            else np.zeros(len(grp))
        p_eol = ASSUMED_P_END_OF_LINE * det_mult

        c_in = grp["cost_instation"].to_numpy(dtype=np.float64)
        c_eol = grp["cost_eol"].to_numpy(dtype=np.float64)
        c_field = grp["cost_field"].to_numpy(dtype=np.float64)
        c_mid = c_eol * MID_LINE_COST_FRACTION

        # Probability the defect first surfaces at each point.
        s_in = p_in
        s_mid = (1 - p_in) * p_mid
        s_eol = (1 - p_in) * (1 - p_mid) * p_eol
        s_field = (1 - p_in) * (1 - p_mid) * (1 - p_eol)

        sev_w = grp["severity_1_10"].to_numpy(dtype=np.float64) / 10.0
        per_mode = (s_in * c_in + s_mid * c_mid + s_eol * c_eol
                    + s_field * c_field) * sev_w

        # Any of the station's characteristics could be the one that goes out of
        # spec, so the expected cost GIVEN a defect at that station is the mean
        # across its modes. The worst mode is carried separately for the
        # narrative, where naming the specific failure is what makes the alert
        # actionable.
        cost[i] = float(per_mode.mean())
        j = int(np.argmax(per_mode))
        top_mode[i] = str(grp["failure_mode"].to_numpy()[j])
        top_sev[i] = float(grp["severity_1_10"].to_numpy()[j])
        n_modes[i] = len(grp)

    model = CostModel(
        station_ids=np.arange(1, n + 1),
        cost_given_defect=cost,
        top_failure_mode=top_mode,
        top_severity=top_sev,
        n_modes=n_modes,
    )
    return model


def fit_grade_thresholds(model: CostModel, expected_cost, a_quantile=0.99,
                         b_quantile=0.90) -> CostModel:
    """Set the A/B/C cut points from a reference distribution.

    Fitted on the calibration slice and then frozen, so grades on the test days
    are not defined by the test days' own distribution.

    Grade A sits at the 99th percentile deliberately. The floor sees the top
    dozen candidates out of roughly eight hundred, so a 90th-percentile cut
    would paint every row on screen red and the grade would carry no
    information. "Act now" has to be rare to mean anything.
    """
    ec = np.asarray(expected_cost, dtype=np.float64)
    ec = ec[np.isfinite(ec)]
    if ec.size:
        model.grade_a_threshold = float(np.quantile(ec, a_quantile))
        model.grade_b_threshold = float(np.quantile(ec, b_quantile))
    return model


def rank_alerts(meta: pd.DataFrame, p_defect, model: CostModel,
                by: str = "expected_cost") -> pd.DataFrame:
    """Score and order candidate alerts.

    `by="expected_cost"` is the product ranking. `by="probability"` is ablation
    A4, which keeps everything else identical.
    """
    p = np.asarray(p_defect, dtype=np.float64)
    station = meta["station_id"].to_numpy()
    ec = model.expected_cost(station, p)

    out = meta.copy()
    out["p_defect"] = p
    out["cost_given_defect"] = model.per_row(station)
    out["expected_cost"] = ec
    out["grade"] = model.grade(ec)
    out["failure_mode"] = [model.mode_of(s) for s in station]
    out["rank_score"] = ec if by == "expected_cost" else p
    return out.sort_values("rank_score", ascending=False, kind="mergesort")


def cost_captured(ranked: pd.DataFrame, y_true, groups, k=10) -> float:
    """Total realised cost of the true defects caught inside the alert budget.

    This is the number ablation A4 compares: at an identical alert budget, how
    much money does each ranking actually capture?
    """
    y = np.asarray(y_true).astype(bool)
    g = np.asarray(groups)
    score = ranked["rank_score"].to_numpy()
    cost = ranked["cost_given_defect"].to_numpy()

    total = 0.0
    for grp in np.unique(g):
        m = np.flatnonzero(g == grp)
        sm = np.where(np.isfinite(score[m]), score[m], -np.inf)
        top = m[np.argsort(-sm, kind="mergesort")[:k]]
        total += float(cost[top][y[top]].sum())
    return total
