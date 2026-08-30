# DigitalTwin.ai

**A forward-simulating digital twin of a mixed-model vehicle assembly line that
predicts where bottlenecks will form and which vehicles will carry defects,
before the vehicle reaches the station.**

Accenture Innovation Challenge 2026, Round 2, Problem Track 4.

---

## What this is

The claim, in one sentence:

> **Time pressure per station per vehicle is the coupling variable between
> bottlenecks and defects, and because the build sequence is published ninety
> minutes ahead, that pressure is calculable before the vehicle arrives.**

When a high-content variant reaches a station that was already tight, the
operator either rushes or the line stops. Either way the unit gets built closer
to the edge of tolerance. Nobody finds out until end of line, by which time
dozens more units have passed the same station under the same conditions.

This prototype computes that pressure ahead of time by running its own forward
discrete-event simulation of the line, uses it to predict margin-to-specification
per vehicle per station, ranks the resulting alerts by PFMEA severity-weighted
expected cost, and — when something does escape — reconstructs the exposed cohort
so the units still on the line can be pulled.

Everything is measured against a plant simulator the twin is mechanically
prevented from seeing.

## Quickstart

Three commands, tested from a clean clone. Python 3.10+, CPU only, no GPU.

```bash
pip install -r requirements.txt
python make.py reproduce
python make.py demo
```

`reproduce` runs the full pipeline under a fixed seed — generate 20 production
days, train, evaluate, write `docs/RESULTS.md`. It is not fast: there are four
full model fits to pay for (the main model plus ablations A1, A2 and A3), each
of which is seven quantile ensembles. Budget 20-30 minutes and see
LIMITATIONS 12c for the measured breakdown.

`python make.py reproduce-fast` runs the identical pipeline at a reduced fit
size for a smoke test in a few minutes. Its numbers are labelled in the report
as not matching the published results, because it is a different model.

`demo` serves the three persona views on <http://127.0.0.1:8000>.

GNU make works too (`make reproduce`), but is not installed by default on
Windows, so every target is mirrored by `python make.py <target>`. Run
`python make.py help` for the list.

Nothing reaches the network at any point. No CDN, no API key, no build step.

## Architecture

Two simulators, strictly separated. This is the single rule the codebase is
organised around.

```
              ground truth                                 the product
  ┌─────────────────────────────────┐        ┌───────────────────────────────────┐
  │        src/twin/plant/          │        │        src/twin/kernel/           │
  │  operator fatigue, tool wear,   │        │  state estimate from telemetry    │
  │  lot deviation, ambient drift,  │        │  its OWN forward simulation       │
  │  operator skill                 │        │  the pressure definition          │
  │  true margin-to-spec            │        │                                   │
  │  p<1 inspection                 │        │  no access to anything left       │
  │  emit ──── masked, noisy, ──────┼───────▶│                                   │
  └─────────── partial stream ──────┘        └───────────────────────────────────┘
```

**`tests/test_isolation.py` is the most important test in this repository.** It
walks the abstract syntax tree of every module that ships as product and fails if
any of them imports the ground-truth simulator, references it as a string, or
opens one of its artefacts. Without it, every number in `docs/RESULTS.md` would
be self-graded — one accidental import during debugging would silently turn a
forecast into a memory, and nothing else in the pipeline would notice.

The evaluation harness is the one exception, and only for reading published truth
artefacts. Even it cannot import the simulator.

Full detail in [docs/ARCHITECTURE.md](ARCHITECTURE.md).

## The mechanism

**Pressure.** `pressure(station, vehicle) = required_work_content(station,
variant) / available_time(station, vehicle)`. The numerator is the process plan,
known before the vehicle exists. The denominator comes out of the forward
simulation: takt, minus blocking from downstream buffer saturation, minus
schedule recovery after an upstream stop, plus idle from starving, clamped to the
station's physical work-zone window. Above 1.0 the operator must rush or the line
must stop.

**Why it is predictive rather than descriptive.** The plant's bias function has a
knee near pressure 1.0 — flat below 0.90, steep above it. A lagging cycle-time
control chart only moves once the cycle has already run long, by which point the
vehicle is built. A forward simulation sees the excursion coming.

**The target.** The model regresses *normalised margin-to-specification*, not a
binary defect label. Defects are 0.065% of station visits, so a classifier spends
its capacity learning the base rate; margin is dense, every visit carries a real
value, and the seven-quantile spread gives an uncertainty estimate for free.
`P(defect) = P(margin < 0)` is read off an extrapolated Gaussian lower tail and
then isotonically calibrated on a held-out slice.

**Graceful degradation.** `HistGradientBoostingRegressor` handles NaN natively, so
a dark station's missing channels are passed straight to the model. There is no
imputation step, no fallback model, and no code path that special-cases a dark
station. Channel-block dropout during training is what stops the model leaning on
instrumentation it will not always have.

**The LLM is not a source of quantitative truth.** Narration is deterministic
templates by default. The optional LLM path extracts every numeral from the
generated prose and checks it against the input JSON; a violation is rejected,
counted, and replaced with the template.

## Key features

| | What it does | Where |
|---|---|---|
| **Forward simulation** | The twin runs its own discrete-event simulation of the next 90 minutes and returns predicted arrival time, available time and pressure for every station-vehicle pair. Under 150 ms for a 42-station horizon. | `kernel/forward_sim.py` |
| **Pressure as the coupling variable** | One definition, shared by both simulators — work content over available time. Above 1.0 the operator rushes or the line stops. | `kernel/pressure.py` |
| **Risk on margin, not labels** | Seven-quantile gradient-boosted ensemble regressing normalised margin-to-specification; `P(defect)` read off the tail, isotonically calibrated. | `risk/model.py` |
| **Graceful degradation** | Dark stations pass NaN straight to the model — no imputation, no fallback path. Channel-block dropout in training stops it leaning on instrumentation it will not always have. | `risk/dropout.py` |
| **Expected-cost alert ranking** | Alerts ordered by PFMEA severity-weighted expected cost, not probability, and graded A / B / C. Captures 52% more cost than probability ranking at the same alert budget. | `rank/expected_cost.py` |
| **Latent-defect cohort trace** | One click reconstructs every VIN that passed the implicated station inside the drift window, with per-VIN risk and current line position. | `trace/cohort.py` |
| **What-if re-simulation** | Re-sequence the next 20 vehicles, add buffer capacity, or inject a slowdown — each re-runs the forward simulation and returns a pressure delta. This is what makes it a twin rather than a dashboard. | `scenario/whatif.py` |
| **Three personas, one model** | Floor supervisor (real time), plant manager (shift and week), leadership (investment case) — all reading the same underlying state. | `api/views.py` |
| **Narration with a numeral guardrail** | Deterministic templates by default. The optional LLM path checks every numeral in the generated prose against the input JSON and rejects the output if any is invented. | `narrate/llm.py` |
| **Mechanically enforced integrity** | The product cannot import, name, or read the ground-truth simulator. Enforced by AST walk, not by convention. | `tests/test_isolation.py` |

## Implementation

Python 3.10+, CPU only, 8,092 lines across 57 modules. No GPU, no torch, no
Omniverse, no build step, no network access at any point.

| Layer | Built with |
|---|---|
| Plant simulator | Custom discrete-event core: vehicle-major recursion with exact finite-buffer blocking, `max(finish, start[i+1][j-B])`. Five hidden causal variables the twin never sees. |
| Twin forward sim | An independent, deliberately simpler DES using cycle-time distributions estimated from telemetry — not the plant's true parameters. Forecast error is therefore real and is measured (M6). |
| Risk model | `sklearn.ensemble.HistGradientBoostingRegressor`, `loss="quantile"`, one fit per quantile in `[0.05 … 0.95]`; isotonic calibration on a held-out slice. |
| Telemetry | OPC-UA-shaped record contracts behind an abstract `TelemetrySource`; the shipped implementation replays parquet. Swapping in a live client is one class. |
| Serving | FastAPI + WebSocket, static vanilla HTML/CSS/JS. No npm, no React, no CDN — the venue wifi will fail and it will not matter. |
| Determinism | Every stochastic component draws from `config/seeds.yaml`. An un-seeded `random` call is treated as a bug. |
| Tests | 88 tests under pytest, 43 of them isolation assertions. |

Dependencies are pinned to majors in `requirements.txt`: numpy, pandas,
scikit-learn, scipy, fastapi, uvicorn, pyyaml, pyarrow, matplotlib, pytest.

## Results

Full detail, every number generated by `make evaluate`, in
[docs/RESULTS.md](RESULTS.md). Lead with the ablation:

**A1 — remove every pressure-derived feature and refit.** PR-AUC on held-out test
days drops from 0.00933 to 0.00353, **-62.2%**. The Round 1 thesis
survived an experiment designed to be able to refute it. Had it not, that file
would say so.

Against the baselines, on test days with a 0.065% base rate:

| | PR-AUC | lift | precision@10/shift | lift |
|---|---|---|---|---|
| DigitalTwin.ai | 0.00933 | 14.3x | 0.037 | 58x |
| B1 Western Electric SPC | 0.00086 | 1.3x | 0.000 | — |
| B0 base rate | 0.00081 | 1.2x | 0.000 | — |

Median warning before the defect is committed: **23.1 minutes**, about
23 vehicles. Ranking by PFMEA expected cost instead of probability
captures **52% more cost** at an identical alert budget.

PR-AUC is noisy at this base rate — around a hundred positives, per-day values
spanning two orders of magnitude — so every estimate carries a bootstrap 95%
interval and the intervals are wide. The headline above has a 95% interval of
[0.00264, 0.02528]. Read them, and see LIMITATIONS 5 and 12b: we
observed run-to-run variation in this metric of roughly the width of its own
interval and did not fully isolate the cause.

## What this prototype does not do

* **No vision inference.** The vision channel is a documented stub with a real
  interface. This is item 1 in [docs/LIMITATIONS.md](LIMITATIONS.md) and it is
  said out loud in the demo.
* **No real OPC-UA connection.** An abstract source with a replay implementation.
* **No real plant data.** A simulated plant with tuned constants, every one of
  them listed in [docs/ASSUMPTIONS.md](ASSUMPTIONS.md).
* **No causal attribution beyond four defect classes.**
* **No write path to the line.** The system recommends; the human decides. There
  is no code path that writes to a PLC, changes a set point, or re-sequences the
  actual build.

Cohort containment is our weakest measured result — 1.0% at ten alerts per shift,
3.2% at a hundred — and the business case leans on it. It is the number to
challenge first. We publish the whole budget sweep rather than the flattering
point.

## Scaling path

**Sensor maturity tiers.** A brownfield plant does not start instrumented. Day
one on a fully dark plant — nothing but entry and exit timestamps — is ablation
A2, measured rather than projected. Each retrofit tier adds a measured increment,
shown on `/leadership`.

**Second plant.** `config/line_beta.yaml` is 34 stations, 72-second takt, 40%
dark. Loading it is the entire portability change; no code moves.

**Shadow-mode validation.** The `TelemetrySource` abstraction means the twin can
be pointed at a historian and scored against outcomes that already happened,
before it is pointed at anything live. Predictive claims should be validated that
way for a full production cycle before anyone is asked to act on an alert — false
alarms erode floor trust faster than they build it.

## Repository layout

```
config/          line_alpha.yaml, line_beta.yaml, pfmea.csv, seeds.yaml
src/twin/
  plant/         GROUND TRUTH — isolated
  ingest/        telemetry contracts, OPC-UA-shaped source
  kernel/        state estimate, forward simulation, pressure definition
  channels/      time / param / machine / vision, NaN where unavailable
  risk/          features, dropout, quantile model, calibration
  rank/          PFMEA severity-weighted expected cost
  trace/         latent defect cohort
  scenario/      what-if re-simulation
  narrate/       deterministic templates, optional LLM + numeral guardrail
  eval/          M1-M6, baselines, ablations, report generation
  api/           FastAPI + WebSocket, three persona aggregations
web/             vanilla HTML/CSS/JS, no build step, no CDN
scripts/         generate_dataset, train, evaluate, run_demo, gen_configs
tests/           test_isolation.py <- the important one
docs/            ARCHITECTURE, ASSUMPTIONS, LIMITATIONS, RESULTS, DEMO_SCRIPT
```

## Running the tests

```bash
python make.py test
```

Beyond the isolation test: DES conservation (no vehicle created, destroyed or
overtaken; buffer capacity never exceeded), pressure monotonicity and boundary
behaviour, forecast accuracy against a persistence baseline with a latency
budget, cohort reconstruction verified against ground truth, the LLM numeral
guardrail, and byte-identical reproducibility under a fixed seed.
