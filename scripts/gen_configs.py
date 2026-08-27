#!/usr/bin/env python
"""Generate config/line_alpha.yaml, config/line_beta.yaml and config/pfmea.csv.

Run once; the OUTPUT is what is checked in and read by the rest of the system.
This script exists so that the provenance of every station attribute is a
readable rule rather than 42 hand-typed dictionaries.

What goes in the YAML is strictly ENGINEERING data -- the things a process
engineer at the plant would hand you on day one:
    layout, zones, takt, buffer positions and capacities, automation class,
    sensor coverage tier, nominal cycle time, per-variant work content,
    the quality characteristic list with drawing tolerances, part families.

What deliberately does NOT go in the YAML is the plant's causal structure --
how strongly each hidden cause (pressure, tool wear, lot deviation, ambient,
operator skill) moves each characteristic. Those sensitivities are derived
inside src/twin/plant/hidden.py from the seed, so there is no file on disk for
the twin to accidentally read. See docs/ARCHITECTURE.md, "The isolation rule".
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SEEDS = yaml.safe_load((ROOT / "config" / "seeds.yaml").read_text(encoding="utf-8"))

# --- characteristic kinds -----------------------------------------------------
# nominal, tolerance half width, unit, part family, failure mode, PFMEA numbers.
KINDS = {
    "weld_nugget": dict(
        nominal=5.20, tol=0.55, unit="mm", family="weld_consumables",
        mode="undersized_weld_nugget", sev=9, det=8,
        c_in=120, c_eol=1400, c_field=26000),
    "bolt_torque": dict(
        nominal=48.0, tol=6.0, unit="Nm", family="fasteners",
        mode="under_torqued_joint", sev=8, det=7,
        c_in=60, c_eol=700, c_field=14000),
    "gap_flush": dict(
        nominal=3.80, tol=0.70, unit="mm", family="closures",
        mode="closure_gap_out_of_spec", sev=5, det=3,
        c_in=110, c_eol=900, c_field=3400),
    "sealant_bead": dict(
        nominal=7.50, tol=1.40, unit="mm", family="sealant",
        mode="sealant_bead_discontinuity", sev=6, det=8,
        c_in=70, c_eol=850, c_field=9500),
    "paint_film": dict(
        nominal=105.0, tol=18.0, unit="um", family="paint_basecoat",
        mode="film_thickness_out_of_spec", sev=4, det=4,
        c_in=180, c_eol=1600, c_field=2900),
    "orange_peel": dict(
        nominal=6.50, tol=1.80, unit="idx", family="paint_clearcoat",
        mode="orange_peel_defect", sev=3, det=3,
        c_in=160, c_eol=1400, c_field=1900),
    "harness_clearance": dict(
        nominal=12.0, tol=3.5, unit="mm", family="harness",
        mode="harness_chafe_risk", sev=8, det=9,
        c_in=90, c_eol=1100, c_field=19000),
    "clip_engagement": dict(
        nominal=62.0, tol=14.0, unit="N", family="trim_clips",
        mode="clip_not_fully_engaged", sev=4, det=5,
        c_in=35, c_eol=320, c_field=2600),
    "glass_bond": dict(
        nominal=9.00, tol=1.60, unit="mm", family="glass",
        mode="glass_bond_height_out_of_spec", sev=8, det=6,
        c_in=150, c_eol=1800, c_field=21000),
    "fluid_fill": dict(
        nominal=4.60, tol=0.35, unit="L", family="fluids",
        mode="fluid_underfill", sev=7, det=6,
        c_in=45, c_eol=480, c_field=8200),
    "alignment_toe": dict(
        nominal=0.12, tol=0.09, unit="deg", family="suspension",
        mode="wheel_alignment_out_of_spec", sev=6, det=4,
        c_in=55, c_eol=520, c_field=4100),
}

ZONE_KINDS = {
    "body": ["weld_nugget", "weld_nugget", "bolt_torque", "gap_flush", "sealant_bead"],
    "paint": ["paint_film", "orange_peel", "sealant_bead"],
    "final_assembly": ["bolt_torque", "harness_clearance", "clip_engagement",
                       "glass_bond", "fluid_fill", "alignment_toe", "gap_flush"],
}

BODY_NAMES = [
    "Underbody framing", "Front floor set", "Rear floor set", "Bodyside left",
    "Bodyside right", "Framing gate", "Roof set", "Respot A", "Respot B",
    "Cowl and dash", "Door hang left", "Door hang right", "Hood and decklid",
    "Body finish and gap set",
]
PAINT_NAMES = [
    "Pretreatment", "E-coat dip", "E-coat cure", "Sealer apply",
    "Primer booth", "Basecoat booth", "Clearcoat booth", "Paint cure and inspect",
]
FINAL_NAMES = [
    "Trim line entry", "Headliner and pillar trim", "Main harness route",
    "Instrument panel set", "Glass urethane and set", "Door trim left",
    "Door trim right", "Carpet and console", "Seat set", "Chassis marriage",
    "Suspension front", "Suspension rear", "Exhaust and heat shield",
    "Fuel and brake lines", "Wheels and torque", "Fluid fill",
    "Battery and electrical", "Bumper fascia set", "Alignment and headlamp aim",
    "Final line inspect",
]


def _mult(rng, high_content):
    """Per-variant work-content multiplier for a station."""
    if high_content:
        return {"V1": 1.0,
                "V2": round(float(rng.uniform(1.10, 1.18)), 3),
                "V3": round(float(rng.uniform(1.32, 1.38)), 3)}
    base2 = rng.uniform(1.01, 1.08)
    base3 = base2 + rng.uniform(0.01, 0.07)
    return {"V1": 1.0, "V2": round(float(base2), 3), "V3": round(float(base3), 3)}


def build_line(line_id, zones, takt_s, coverage_mix, automation_mix,
               n_chars, buffers, high_content_stations, camera_share, seed):
    rng = np.random.default_rng(seed)
    stations = []
    sid = 0
    for zone, names in zones:
        for nm in names:
            sid += 1
            stations.append(dict(id=sid, zone=zone, name=nm))

    n = len(stations)

    # Coverage and automation are correlated in a real patchwork plant: the dark
    # stations are overwhelmingly the manual ones nobody ever retrofitted.
    auto_score = rng.uniform(0, 1, n)
    order = np.argsort(-auto_score)          # high score -> more automated
    n_full = int(round(coverage_mix["full"] * n))
    n_part = int(round(coverage_mix["partial"] * n))
    cov = np.empty(n, dtype=object)
    cov[order[:n_full]] = "full"
    cov[order[n_full:n_full + n_part]] = "partial"
    cov[order[n_full + n_part:]] = "dark"

    n_h = int(round(automation_mix["H"] * n))
    n_hm = int(round(automation_mix["HM"] * n))
    aut = np.empty(n, dtype=object)
    aut[order[:n_h]] = "H"
    aut[order[n_h:n_h + n_hm]] = "HM"
    aut[order[n_h + n_hm:]] = "M"

    # Camera retrofit candidates: only dark/partial stations are worth a camera,
    # because a full-tier station already reports process parameters.
    poor_ids = [i for i in range(n) if cov[i] in ("dark", "partial")]
    n_cam = int(round(camera_share * len(poor_ids)))
    cam = set(int(x) for x in rng.choice(poor_ids, size=n_cam, replace=False))

    for i, st in enumerate(stations):
        st["coverage"] = str(cov[i])
        st["automation"] = str(aut[i])
        st["camera_retrofit"] = i in cam
        # Line balancing equalises WORK CONTENT across stations -- that is what
        # balancing is for. Automation class therefore drives variability and
        # fatigue exposure (see plant/world.py, plant/hidden.py), not mean
        # loading. Every station is planned at ~0.85 of takt, which leaves the
        # recovery headroom a 42-station serial line needs to absorb stops.
        hc = st["id"] in high_content_stations
        # The nine high-content stations are balanced down only partially: they
        # are deliberately left as the places where a V3 pushes work content
        # past takt. That excursion is the phenomenon the twin exists to see
        # coming, so balancing it away would delete the problem.
        st["nominal_cycle_s"] = round(
            float(takt_s * 0.85 * (0.92 if hc else 1.0) * rng.uniform(0.98, 1.02)), 1)
        st["variant_mult"] = _mult(rng, hc)

    # --- quality characteristics ------------------------------------------
    # Weight stations so paint and final assembly carry more characteristics.
    w = np.array([{"body": 1.0, "paint": 0.8, "final_assembly": 1.15}[s["zone"]]
                  for s in stations])
    w = w * rng.uniform(0.5, 1.5, n)
    counts = np.floor(w / w.sum() * n_chars).astype(int)
    counts = np.minimum(counts, 6)
    guard = 0
    while counts.sum() < n_chars and guard < 10000:      # re-spread after the cap
        j = int(rng.integers(0, n))
        if counts[j] < 6:
            counts[j] += 1
        guard += 1

    chars = []
    cid = 0
    for i, st in enumerate(stations):
        pool = ZONE_KINDS[st["zone"]]
        for _ in range(int(counts[i])):
            cid += 1
            kind = str(rng.choice(pool))
            k = KINDS[kind]
            chars.append(dict(
                id=f"C{cid:03d}",
                station=st["id"],
                kind=kind,
                name=f"{kind}_s{st['id']:02d}_{cid:03d}",
                part_family=k["family"],
                nominal=float(k["nominal"]),
                tol_half_width=round(float(k["tol"] * rng.uniform(0.85, 1.15)), 4),
                unit=k["unit"],
            ))

    families = sorted({c["part_family"] for c in chars})
    n_body = len(zones[0][1])
    n_paint = len(zones[1][1])

    return dict(
        line=dict(
            id=line_id,
            takt_s=float(takt_s),
            shifts_per_day=2,
            shift_hours=8,
            break_minutes_into_shift=[120, 240, 360],
            variant_mix={"V1": 0.60, "V2": 0.30, "V3": 0.10},
            variant_cluster_strength=0.45,
            sequence_known_ahead_min=90,
            mid_line_inspection_after=n_body + n_paint,
            zones={z: [s["id"] for s in stations if s["zone"] == z] for z, _ in zones},
        ),
        part_families=families,
        buffers=buffers,
        stations=stations,
        characteristics=chars,
    )


def write_yaml(doc, path, header):
    text = yaml.safe_dump(doc, sort_keys=False, width=100, default_flow_style=False)
    path.write_text(header + text, encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)}  "
          f"({len(doc['stations'])} stations, {len(doc['characteristics'])} characteristics)")


def write_pfmea(docs, path):
    rng = np.random.default_rng(SEEDS["streams"]["layout"] + 77)
    rows = []
    for doc in docs:
        for c in doc["characteristics"]:
            k = KINDS[c["kind"]]
            j = float(rng.uniform(0.85, 1.15))
            rows.append(dict(
                line=doc["line"]["id"],
                station_id=c["station"],
                characteristic_id=c["id"],
                failure_mode=k["mode"],
                severity_1_10=k["sev"],
                cost_instation=round(k["c_in"] * j, 2),
                cost_eol=round(k["c_eol"] * j, 2),
                cost_field=round(k["c_field"] * j, 2),
                detection_rank=k["det"],
            ))
    with path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {path.relative_to(ROOT)}  ({len(rows)} failure modes)")


HEADER_A = """# GENERATED by scripts/gen_configs.py -- edit that script, not this file.
#
# Reference line "alpha": 42 stations, mixed-model, patchwork sensor coverage.
# ENGINEERING DATA ONLY. The plant's causal structure is NOT here by design;
# see docs/ARCHITECTURE.md, "The isolation rule".
"""

HEADER_B = """# GENERATED by scripts/gen_configs.py -- edit that script, not this file.
#
# Second plant "beta": 34 stations, longer takt, and a markedly less mature
# sensor estate (40% dark vs 20% at alpha). Loading this file instead of
# line_alpha.yaml is the entire portability demo -- no code changes.
"""


def main():
    seed = SEEDS["streams"]["layout"]

    alpha = build_line(
        line_id="alpha",
        zones=[("body", BODY_NAMES), ("paint", PAINT_NAMES),
               ("final_assembly", FINAL_NAMES)],
        takt_s=60.0,
        coverage_mix={"full": 0.55, "partial": 0.25, "dark": 0.20},
        automation_mix={"H": 0.25, "HM": 0.35, "M": 0.40},
        n_chars=120,
        buffers=[
            dict(id="B1", after_station=6,  capacity=5),    # intra body
            dict(id="B2", after_station=14, capacity=12),   # body -> paint
            dict(id="B3", after_station=18, capacity=4),    # intra paint
            dict(id="B4", after_station=22, capacity=10),   # paint -> final
            dict(id="B5", after_station=30, capacity=6),    # intra final
            dict(id="B6", after_station=37, capacity=3),    # intra final
        ],
        # V3 carries ~1.35x work content at these nine final-assembly stations.
        high_content_stations={25, 26, 28, 31, 33, 35, 37, 39, 41},
        camera_share=0.45,
        seed=seed,
    )

    beta = build_line(
        line_id="beta",
        zones=[("body", BODY_NAMES[:11]), ("paint", PAINT_NAMES[:7]),
               ("final_assembly", FINAL_NAMES[:16])],
        takt_s=72.0,
        coverage_mix={"full": 0.30, "partial": 0.30, "dark": 0.40},
        automation_mix={"H": 0.15, "HM": 0.30, "M": 0.55},
        n_chars=92,
        buffers=[
            dict(id="B1", after_station=11, capacity=8),    # body -> paint
            dict(id="B2", after_station=15, capacity=3),    # intra paint
            dict(id="B3", after_station=18, capacity=7),    # paint -> final
            dict(id="B4", after_station=26, capacity=5),    # intra final
        ],
        high_content_stations={20, 22, 24, 27, 29, 31, 33},
        camera_share=0.20,
        seed=seed + 500,
    )

    write_yaml(alpha, ROOT / "config" / "line_alpha.yaml", HEADER_A)
    write_yaml(beta, ROOT / "config" / "line_beta.yaml", HEADER_B)
    write_pfmea([alpha, beta], ROOT / "config" / "pfmea.csv")

    for doc in (alpha, beta):
        cov, aut = {}, {}
        for s in doc["stations"]:
            cov[s["coverage"]] = cov.get(s["coverage"], 0) + 1
            aut[s["automation"]] = aut.get(s["automation"], 0) + 1
        n = len(doc["stations"])
        print(f"  {doc['line']['id']}: coverage "
              f"{ {k: f'{v / n:.0%}' for k, v in sorted(cov.items())} }  "
              f"automation { {k: f'{v / n:.0%}' for k, v in sorted(aut.items())} }  "
              f"cameras {sum(s['camera_retrofit'] for s in doc['stations'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
