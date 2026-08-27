# Architecture

## The isolation rule

There are two simulators in this repository and they are strictly separated.
Everything else is scaffolding around that separation.

```
                    ground truth                            the product
   ┌──────────────────────────────────────┐   ┌──────────────────────────────────┐
   │            src/twin/plant/           │   │        src/twin/kernel/          │
   │                                      │   │                                  │
   │  world.py     discrete-event sim     │   │  state.py       line state from  │
   │  hidden.py    fatigue, tool wear,    │   │                 telemetry only   │
   │               lot deviation,         │   │  forward_sim.py its OWN forward  │
   │               ambient, skill         │   │                 simulation       │
   │  quality.py   true margin-to-spec    │   │  pressure.py    the definition   │
   │  inspection.py  p<1 detection        │   │                                  │
   │  emit.py ─────────────────────────┐  │   │                                  │
   └───────────────────────────────────│──┘   └──────────────────────────────────┘
                                       │                       ▲
                       masked, noisy,  │                       │
                       partial stream  └───────────────────────┘
```

The plant carries hidden state the twin can never see: operator fatigue curves,
tool wear counters, incoming part lot deviation, ambient drift, individual
operator skill. It generates true margin-to-specification through a hidden
causal process and emits a masked, noisy, partial telemetry stream. The kernel
consumes that stream and nothing else.

**This is enforced mechanically.** `tests/test_isolation.py` walks the abstract
syntax tree of every module that ships as part of the product and fails if any
of them:

* imports `twin.plant`, by absolute or relative import,
* references `"twin.plant"` as a string, which would let `importlib` bypass the
  AST check,
* opens one of the plant's ground-truth artefacts.

Two allow-listed exceptions, both tooling rather than product:
`scripts/generate_dataset.py` (runs the plant to produce the dataset) and
`scripts/gen_configs.py` (writes the engineering config). A third exemption
applies only to the *artefact* rule: `src/twin/eval/` and `scripts/evaluate.py`
must read ground truth, because you cannot score a forecast without the outcome.
They are still forbidden from importing the simulator — even the scorer reaches
truth through published parquet.

There is also a reverse check: the plant must not import the product's
modelling code, or ground truth would be contaminated by the thing being graded.

### Why this matters more than it looks

Without it, every number in `docs/RESULTS.md` would be self-graded. A single
accidental import — one convenient lookup of a wear counter during debugging —
would silently turn a forecast into a memory, and nothing else in the pipeline
would notice. The test is cheap. The claim it protects is the whole submission.

### What the two simulators deliberately do NOT share

The plant's causal structure — how strongly each hidden cause moves each quality
characteristic — is derived inside `plant/hidden.py` from the seed. It is never
written to a config file, so there is no artefact on disk for the twin to read
even by accident.

They DO share `config/line_*.yaml` and `kernel/pressure.py`, and both are
deliberate:

* The YAML holds engineering data only — layout, takt, buffer positions and
  capacities, automation class, sensor coverage tier, nominal cycle time,
  per-variant work content, drawing tolerances. A process engineer hands you all
  of this on day one.
* `pressure.py` holds the *definition* of pressure. One definition, two sets of
  inputs: the plant feeds it quantities it knows exactly, the twin feeds it
  quantities it estimated. That is what makes the forecast comparable to the
  realised value at all.

## Data flow

```
gen_configs.py ──> config/line_alpha.yaml, line_beta.yaml, pfmea.csv
                                │
generate_dataset.py ────────────┴──> artifacts/
   plant.world      DES, 20 days           telemetry_visits.parquet   (twin may read)
   plant.hidden     hidden state           telemetry_ticks.parquet    (twin may read)
   plant.quality    true margin            labels_margin.parquet      (twin may read)
   plant.inspection p<1 detection          truth_quality.parquet      (eval only)
   plant.emit       mask + noise + faults  truth_defects.parquet      (eval only)
                                           truth_vehicles.parquet     (eval only)
                                │
train.py ───────────────────────┤
   ingest.ReplaySource          │  telemetry in
   kernel.LineState             │  state estimate
   kernel.forward_sim           │  90-minute forecast
   channels.*                   │  time / param / machine / vision
   risk.features                │  one row per (vehicle, station) at ~20 min lead
   risk.dropout                 │  channel-block augmentation
   risk.model                   │  7-quantile HGBR over margin-to-spec
   risk.calibrate               │  isotonic on days 15-16
                                └──> artifacts/model.pkl
                                │
evaluate.py ────────────────────┴──> docs/RESULTS.md, docs/figures/
   eval.harness    M1-M6
   eval.baselines  B0 base rate, B1 Western Electric SPC, B2 reactive
   eval.ablation   A1 no pressure, A2 time only, A3 no vision, A4 rank by p
   eval.report     writes every number from a metric object

run_demo.py ──> api.server ──> web/  floor · manager · leadership
```

## The mechanism, end to end

1. **Pressure is defined** as `required_work_content(station, variant) /
   available_time(station, vehicle)`. The numerator is the process plan and is
   known before the vehicle exists. The denominator comes out of a forward
   discrete-event simulation: takt, minus blocking from downstream buffer
   saturation, minus schedule recovery after an upstream stop, plus idle from
   starving, clamped to a physical work-zone window.

2. **The plant makes pressure matter.** `b_pressure` in `plant/hidden.py` is
   nonlinear with a knee near 1.0 — flat below 0.90, curving through 1.0, steep
   above it. That shape is why a forward-simulated forecast carries information
   a lagging cycle-time control chart does not: by the time cycle time moves,
   the vehicle is already built.

3. **The twin estimates the line** from telemetry alone — one efficiency scalar
   per station plus its dispersion, blocked and starved seconds per unit, buffer
   levels, staleness. Missing data is carried forward with an explicit staleness
   counter, never imputed.

4. **The twin forward-simulates** the next 90 minutes using the published build
   sequence, producing predicted arrival time, available time, pressure and a
   confidence that widens with horizon distance and input staleness.

5. **The risk model** regresses normalised margin-to-specification with a
   seven-quantile gradient-boosting ensemble. `P(defect) = P(margin < 0)` is read
   off an extrapolated Gaussian lower tail, then isotonically calibrated.

6. **Alerts are ranked by PFMEA severity-weighted expected cost**, not by
   probability, and graded A / B / C. The system recommends; the human decides.

7. **Cohort tracing** answers the latent-defect problem directly: given a defect
   attributed to a station, reconstruct every vehicle that passed inside the
   drift window, score it, and say where it is now.

## Graceful degradation

There is no imputation step, no fallback model, and no code path that
special-cases a dark station. `HistGradientBoostingRegressor` handles NaN
natively by learning a default split direction per feature, so a station with no
parameter channel simply arrives with NaNs and is scored on what it does have.

Channel-block dropout during training is what makes that work in practice: whole
channels are NaN'd out at random so the model cannot learn to depend on
instrumentation it will not always have. Ablation A2 measures the floor — the
time channel alone, which is what a fully dark plant gets on day one.

## Determinism

Every stochastic component draws its seed through `twin.config.seed_for`, which
reads `config/seeds.yaml`. An un-seeded `random` or `np.random` call anywhere in
the codebase is a bug; `tests/test_determinism.py` runs the pipeline twice and
compares hashes, and also asserts that no two declared seed streams share a
value.

## Performance

The two hot paths were profiled rather than guessed at.

| path | cost | note |
|---|---|---|
| Twin forward simulation | ~11 ms | 42 stations, 90-minute horizon. Gate is 150 ms. |
| Live scoring tick | ~220 ms | state + forecast + features + 4 quantile ensembles + ranking |
| Feature build, 20 days | ~100 s | 800k rows x 37 features |
| Dataset generation, 20 days | ~22 s | 19,200 vehicles through a 42-station DES |

The DES recursions are sequential by construction — blocking couples stations
forwards and vehicles backwards — so they are tight scalar loops over
preallocated numpy buffers, with everything around them vectorised. Two
optimisations came directly out of profiling: `channels/recent.py` was rewritten
from pandas groupby to `np.bincount` reductions after it turned out to be half
the feature-build cost, and live inference predicts only the four lower
quantiles it actually needs.
