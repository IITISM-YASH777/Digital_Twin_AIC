# Limitations

Stated limits are worth more than discovered ones. This is the list we would
want a judge to read before they go looking.

---

## 1. The vision channel is a stub. We do not run vision inference.

`src/twin/channels/vision_ch.py` has the real interface and a documented
synthetic implementation. In production the channel returns an 8-dimensional
embedding from a small CNN (MobileNetV3-Small backbone) trained on
BlenderProc-rendered synthetic station imagery with domain randomisation.

Here the embedding is synthesised in the plant's emitter from the plant's
observable action trace — hand-in-zone dwell, reach count, part-presence
confidence, tool-pickup latency — plus calibrated noise matched to the error
profile such a model would have. Those four traces are things a camera genuinely
can observe. What is synthesised is the *encoder*, not new information about the
line, and the swap in a real deployment is one class on the plant side.

The channel itself does no synthesis: it reads a published tag like any other,
which is exactly what it would do in production.

**Consequence:** every number that depends on the vision channel — the full
model, and the gap between it and ablation A3 — is contingent on that encoder
existing and performing as assumed. The camera-retrofit line in the rollout tier
table is the least trustworthy row on the leadership view.

## 2. There is no real OPC-UA connection

`ingest/opcua_adapter.py` defines an abstract `TelemetrySource` and one
implementation, `ReplaySource`, which replays published parquet. The interface
is shaped like an OPC-UA subscription and the schema is declared in
`ingest/schema.py`, but nothing here has spoken to a real server. Tag naming,
namespace handling, certificate exchange, session recovery and historian
back-fill are all unaddressed.

## 3. The plant is simulated, and we tuned it

No real plant data was used. Several constants in the plant simulator were
tuned to make the line behave plausibly — the balance point, the ambient
variance, the global bias scale, the station MTBF. `docs/ASSUMPTIONS.md` marks
each one. The defect rate and the cause decomposition are asserted rather than
eyeballed, but they were asserted against a band we were told to hit.

The honest framing: this measures whether the *mechanism* works on a world where
the mechanism is present, not whether the mechanism is present in any real
plant. The A1 ablation is the strongest available evidence and it is evidence
about this simulated line.

## 4. Cohort containment is our weakest measured result

1.0% at ten alerts per shift, rising to only 3.2% at a hundred. The alert budget
is the binding constraint, not the model: against a 0.065% base rate, ten alerts
a shift cannot reach most defects. We report the full budget sweep rather than
the single flattering number, and we report the exact-vehicle-only reading
(0.4%) alongside the 30-minute station-watch reading.

The business case leans on this figure, so it is the number to challenge first.

## 5. PR-AUC is noisy at this base rate

Around a hundred positives in the test set. Per-day PR-AUC on this data ranges
over two orders of magnitude. Every point estimate carries a percentile bootstrap
95% interval and the intervals are wide. The A1 ablation gap is large relative to
the interval; most of the other differences are not.

## 6. Attribution is a lookup, not an inference

`trace/cohort.py` takes the committing station from the published inspection
record. A real deployment would have to attribute a failure mode back to the
stations that apply that characteristic — which is exactly what
`config/pfmea.csv` encodes, so the data is there, but the inference is not
implemented. The cohort *reconstruction* is genuinely telemetry-only and is
verified against ground truth; the *attribution* upstream of it is not.

## 6b. Cause attribution on the manager view is a human label, not an inference

The product reads a `cause_code` from the plant's QA record — the code a quality
engineer assigns after investigating a defect. In this simulation that code is
always correct, because it is written from the simulator's own dominant cause.

Real root-cause coding is slower, frequently incomplete, and sometimes wrong.
A twin that inferred the cause from telemetry — which channel was most anomalous
at the committing station at the committing time — would be a stronger product
and is not implemented here. The isolation test forced this boundary to be
explicit rather than letting the view quietly read simulator state.

## 7. Only four defect classes

The plant generates equipment degradation, material/supplier, environmental and
operator variation, with time pressure cutting across all four. Real root-cause
analysis is finer-grained and frequently finds interactions that do not decompose
into a single dominant cause. The manager view reports a dominant cause per
station; that is a simplification.

## 8. Quality labels assume complete measurement

Every characteristic is assumed recorded on every unit. True for automated
gauging, optimistic for manual checks. A real deployment would train on a
partially observed label set and would need to handle measurement-selection
bias, which we do not.

## 9. The twin's forward model has no fatigue state — and it costs us

The twin models a station as one efficiency scalar plus its dispersion. The
plant models operator fatigue that rises faster under sustained pressure above
1.0. That gap shows up directly in what-if scenario 1: re-sequencing to
de-cluster high-content variants moves 931 predicted station visits but barely
changes predicted pressure, because in the twin's model each unit's pressure is
dominated by its own work content rather than by the run it sits in.

In the plant, clustering matters through fatigue. The twin cannot see that
benefit, so it under-values the cheapest intervention available. We report the
near-zero result rather than tuning the scenario until it looks good.

## 10. Buffer scenario shows no effect under current conditions

Adding buffer capacity changes nothing on the replay day because blocking is
already near zero — the line is not buffer-constrained at that moment. That is
correct behaviour, not a broken scenario, but it means the control does not
demonstrate anything on this data. It would matter on a day with a long stop.

## 11. No write path to the line, by design — and no closed loop either

The system recommends; the human decides. There is no code path that writes to a
PLC, changes a set point, or re-sequences the actual build. That is deliberate
and correct for a prototype. It also means the *value* of the recommendations is
never realised in the simulation: containment is modelled as a supervisor
responding to an alert, not measured by actually intervening.

## 12. Single line, single plant, one replay day in the UI

The portability demo loads a second config (`line_beta.yaml`, 34 stations, 72 s
takt, 40% dark) and shows the twin's structures adapt with no code change. It
does not train and evaluate a second full model on that line, which is what
would actually prove transfer.

## 12b. Reproducibility is verified for the data, not end to end for the model

`tests/test_determinism.py` runs the plant pipeline twice and asserts
byte-identical output, and it passes: the simulated world is bit-reproducible
under a fixed seed. Gradient-boosting fits were also checked and are
reproducible within a single process.

What is NOT verified is that two independent `make reproduce` runs on different
machines produce identical model metrics. Boosted-tree fits parallelise
histogram construction, so floating-point reduction order can in principle
depend on thread scheduling. Treat differences of the order of the reported
bootstrap intervals between runs as expected rather than as a bug.

## 12c. `make reproduce` does not hit the ten-minute target on the machine it
was built on

The measured end-to-end time is recorded in `docs/RESULTS.md` and in the README,
and it is longer than ten minutes here. Two reasons, and only one of them is
ours:

* The pipeline performs **four** full model fits — the main model plus ablations
  A1, A2 and A3 — each of which is seven independent quantile ensembles, and
  sample weights roughly double the cost of every tree because a weighted
  hessian is no longer constant. That is the honest cost of running the
  ablations rather than asserting them.
* This repository lives inside a continuously syncing cloud-storage folder, and
  the pipeline writes about 190 MB of parquet and cached features per run. The
  same fits measured in isolation take roughly half the wall clock they take
  inside a full run.

`make reproduce-fast` runs the identical pipeline at a reduced fit size for a
quick smoke test. Its numbers are deliberately labelled as not matching the
published results, because the fast path is a different model and pretending
otherwise would be the exact failure mode the rest of this document is trying
to avoid.

## 13. Timing constants are directional

Recovery compression horizon, station watch window, cohort drift window, staleness
thresholds — all chosen for plausibility, none fitted. Several materially affect
reported numbers. The two that matter most (station watch, alert budget) are
reported as sensitivity sweeps rather than single values.

## 14. Design decisions taken for simplicity, with the alternative noted

Per the build brief: where a decision was genuinely ambiguous we chose the
simpler option and recorded the alternative here.

* **Buffer levels are inferred from timestamps** rather than read from a PLC tag,
  which is why they survive at a dark station. A real plant would often have the
  tag.
* **Blocking is modelled as blocking-after-service** with a finite buffer. Real
  lines also have blocking-before-service and mixed disciplines.
* **Stops attach to a vehicle visit** rather than a wall-clock instant, which
  keeps the DES recursion exact in a single pass. A wall-clock event calendar
  would be more faithful and considerably slower.
* **Expected cost per station is the mean across its failure modes** rather than
  the worst. Using the worst would inflate every alert on multi-characteristic
  stations.
* **The line is simulated per day from an empty state.** Two shifts run
  continuously within a day, but the line clears overnight. Real plants carry
  work in progress across days.
