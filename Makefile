# DigitalTwin.ai -- AIC 2026 Round 2, Problem Track 4
#
# Windows users without GNU make: every target below is mirrored by
#   python make.py <target>        (or make.bat <target>)
# The two entry points call the same commands.

PY ?= python
LINE ?= config/line_alpha.yaml

.DEFAULT_GOAL := help
.PHONY: help setup data train evaluate demo test reproduce clean

help:  ## Show available targets
	@$(PY) make.py help

setup:  ## Create venv deps (pip install into the active interpreter)
	$(PY) -m pip install -r requirements.txt

data:  ## Generate 20 production days of plant ground truth + masked telemetry
	$(PY) scripts/generate_dataset.py --line $(LINE)

train:  ## Fit the quantile ensemble + isotonic calibration
	$(PY) scripts/train.py

evaluate:  ## Baselines + ablations + write docs/RESULTS.md and docs/figures/
	$(PY) scripts/evaluate.py

demo:  ## Serve the three persona views on :8000 with test-day replay
	$(PY) scripts/run_demo.py

test:  ## Run the test suite (test_isolation.py is the important one)
	$(PY) -m pytest

reproduce:  ## data -> train -> evaluate, fixed seed, end to end
	$(PY) make.py reproduce

clean:  ## Remove generated artefacts (keeps configs and source)
	$(PY) make.py clean
