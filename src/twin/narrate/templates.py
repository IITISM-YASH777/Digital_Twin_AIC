"""Deterministic narration. No API key, no network, no variance.

This is the DEFAULT path. `make demo` runs entirely on these templates, so the
prototype behaves identically on a venue wifi that has fallen over.

Every number that appears in the prose is taken from the structured alert, and
the phrasing is chosen by thresholds on those same numbers -- so the sentence a
supervisor reads is a rendering of the alert, not an interpretation of it.
"""
from __future__ import annotations

MODE_PHRASES = {
    "undersized_weld_nugget": "an undersized weld nugget",
    "under_torqued_joint": "an under-torqued joint",
    "closure_gap_out_of_spec": "a closure gap out of specification",
    "sealant_bead_discontinuity": "a break in the sealant bead",
    "film_thickness_out_of_spec": "paint film thickness out of specification",
    "orange_peel_defect": "an orange-peel finish defect",
    "harness_chafe_risk": "a harness routed close enough to chafe",
    "clip_not_fully_engaged": "a trim clip that does not fully engage",
    "glass_bond_height_out_of_spec": "glass bond height out of specification",
    "fluid_underfill": "an under-filled fluid circuit",
    "wheel_alignment_out_of_spec": "wheel alignment out of specification",
}

GRADE_ACTION = {
    "A": "Act now: send someone to the station before this unit reaches it.",
    "B": "Evaluate: worth a look at the cause before the next high-content run.",
    "C": "Monitor: no action needed unless it persists.",
}

COVERAGE_NOTE = {
    "dark": "This station has no process instrumentation, so the call rests on "
            "timing and the build plan alone.",
    "partial": "This station reports machine state but no process parameters.",
    "full": "",
}


def _pressure_clause(p) -> str:
    if p is None:
        return "Predicted time pressure is unavailable."
    if p >= 1.15:
        return (f"Predicted time pressure is {p:.2f} -- well past the point where "
                "the operator has to rush or the line has to stop")
    if p >= 1.0:
        return (f"Predicted time pressure is {p:.2f}, just over the line where "
                "work content stops fitting the available window")
    if p >= 0.92:
        return (f"Predicted time pressure is {p:.2f}, close enough to the limit "
                "that a short upstream stop would push it over")
    return f"Predicted time pressure is {p:.2f}, inside the normal band"


def _confidence_clause(c) -> str:
    if c is None:
        return ""
    if c >= 0.75:
        return "Forecast confidence is high."
    if c >= 0.5:
        return "Forecast confidence is moderate."
    return ("Forecast confidence is low -- the inputs behind it are stale or the "
            "unit is far out.")


def narrate(alert: dict) -> str:
    """One paragraph a floor supervisor can act on without training."""
    grade = alert.get("grade", "C")
    station = alert.get("station_id")
    name = alert.get("station_name", "")
    vin = alert.get("vin")
    variant = alert.get("variant", "")
    p = alert.get("p_defect")
    lead = alert.get("lead_min")
    mode = MODE_PHRASES.get(alert.get("failure_mode", ""), "an out-of-spec condition")
    cost = alert.get("expected_cost")
    coverage = alert.get("coverage", "full")

    head = (f"Station {station}"
            + (f" ({name})" if name else "")
            + f" -- {variant} unit {vin}"
            + (f" arrives in about {lead:.0f} minutes" if lead is not None else "")
            + ".")

    body = (_pressure_clause(alert.get("pred_pressure"))
            + f", and the model puts the chance of {mode} at {p:.1%}"
            if p is not None else _pressure_clause(alert.get("pred_pressure")))
    body += "."

    money = (f" Weighted by how late this failure mode is normally caught and how "
             f"much it costs when it escapes, that is worth {cost:,.0f} per unit "
             f"of expected loss.") if cost is not None else ""

    note = COVERAGE_NOTE.get(coverage, "")
    conf = _confidence_clause(alert.get("forecast_confidence"))

    parts = [head, body + money, conf, note, GRADE_ACTION.get(grade, "")]
    return " ".join(p for p in parts if p).strip()


def narrate_cohort(summary: dict) -> str:
    """The sentence that goes above the cohort panel."""
    n = summary.get("n_members", 0)
    in_line = summary.get("n_still_in_line", 0)
    station = summary.get("station_id")
    window = summary.get("window_minutes", 0)
    trig = summary.get("trigger_vin")
    return (f"Unit {trig} failed at end of line and was attributed to station "
            f"{station}. {n} units passed that station inside the "
            f"{window:.0f}-minute drift window and were built under the same "
            f"conditions. {in_line} of them are still on the line and can be "
            f"pulled; the rest have already shipped to the yard.")


def narrate_scenario(result) -> str:
    """One line under a what-if control.

    Leads with the AFFECTED cells rather than the horizon mean. A re-sequence
    that fixes one high-content station moves perhaps forty of four thousand
    cells; quoting the horizon mean would report that as no change at all.
    """
    n = getattr(result, "affected_cells", 0)
    if n == 0:
        return (f"{result.title}: no change to predicted pressure anywhere in "
                "the horizon under current line conditions.")

    ab = result.affected_baseline
    a_s = result.affected_scenario
    direction = "down" if a_s < ab else "up"
    peak = result.peak_delta
    return (f"{result.title}: {n:,} of the predicted station visits change. "
            f"Across those, mean pressure goes {direction} from {ab:.3f} to "
            f"{a_s:.3f}, peak pressure moves {peak:+.3f}, and the share of all "
            f"visits above 1.0 goes from {result.baseline_over_one:.1%} to "
            f"{result.scenario_over_one:.1%}.")
