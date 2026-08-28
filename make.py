#!/usr/bin/env python
"""Cross-platform task runner mirroring the Makefile.

GNU make is not present on a stock Windows machine and the judging laptop may be
one, so every Makefile target is also reachable as:

    python make.py <target>

Both entry points shell out to the same commands, so there is exactly one
definition of what `reproduce` means.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
LINE = os.environ.get("LINE", "config/line_alpha.yaml")

TARGETS = {
    "setup":     ("Install dependencies into the active interpreter",
                  [[PY, "-m", "pip", "install", "-r", "requirements.txt"]]),
    "data":      ("Generate 20 production days of ground truth + masked telemetry",
                  [[PY, "scripts/generate_dataset.py", "--line", LINE]]),
    "train":     ("Fit the quantile ensemble + isotonic calibration",
                  [[PY, "scripts/train.py"]]),
    "evaluate":  ("Baselines + ablations + write docs/RESULTS.md and figures",
                  [[PY, "scripts/evaluate.py"]]),
    "demo":      ("Serve the three persona views on :8000 with test-day replay",
                  [[PY, "scripts/run_demo.py"]]),
    "test":      ("Run the test suite (test_isolation.py is the important one)",
                  [[PY, "-m", "pytest"]]),
    "reproduce": ("data -> train -> evaluate, fixed seed, end to end",
                  [[PY, "scripts/generate_dataset.py", "--line", LINE],
                   [PY, "scripts/train.py"],
                   [PY, "scripts/evaluate.py"]]),
    "reproduce-fast": ("same pipeline at reduced fit size -- quick smoke run, "
                       "numbers will NOT match docs/RESULTS.md",
                       [[PY, "scripts/generate_dataset.py", "--line", LINE],
                        [PY, "scripts/train.py", "--fast"],
                        [PY, "scripts/evaluate.py", "--fast"]]),
}

GENERATED = ["artifacts", "docs/figures", "docs/RESULTS.md"]


def _run(cmd: list[str]) -> int:
    print("\033[35m$ " + " ".join(str(c) for c in cmd) + "\033[0m", flush=True)
    return subprocess.call(cmd, cwd=ROOT)


def target_clean() -> int:
    for rel in GENERATED:
        p = ROOT / rel
        if p.is_dir():
            shutil.rmtree(p)
            print(f"removed dir  {rel}")
        elif p.exists():
            p.unlink()
            print(f"removed file {rel}")
    return 0


def target_help() -> int:
    print("DigitalTwin.ai -- available targets\n")
    width = max(len(k) for k in TARGETS) + 2
    for name, (doc, _) in TARGETS.items():
        print(f"  {name:<{width}} {doc}")
    print(f"  {'clean':<{width}} Remove generated artefacts (keeps configs and source)")
    print(f"  {'help':<{width}} This message")
    print("\nUsage:  python make.py <target>      (or: make <target>)")
    return 0


def main(argv: list[str]) -> int:
    name = argv[1] if len(argv) > 1 else "help"
    if name == "help":
        return target_help()
    if name == "clean":
        return target_clean()
    if name not in TARGETS:
        print(f"unknown target: {name}\n")
        target_help()
        return 2

    doc, cmds = TARGETS[name]
    t0 = time.time()
    for cmd in cmds:
        rc = _run(cmd)
        if rc != 0:
            print(f"\n[make.py] target '{name}' FAILED at: {' '.join(str(c) for c in cmd)}")
            return rc
    print(f"\n[make.py] {name} completed in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
