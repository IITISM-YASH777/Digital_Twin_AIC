#!/usr/bin/env python
"""Serve the three persona views on :8000 with test-day replay at 60x.

Phase gate P6. Requires `make data` and `make train` to have run; the server
loads the trained model and the published telemetry and refuses to start
without them, rather than booting into an empty demo.
"""
from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

REQUIRED = ("artifacts/telemetry_visits.parquet", "artifacts/model.pkl",
            "artifacts/results.json")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    missing = [r for r in REQUIRED if not (ROOT / r).exists()]
    if missing:
        print("cannot start the demo, these artefacts are missing:")
        for m in missing:
            print(f"    {m}")
        print("\nrun:  python make.py reproduce")
        return 2

    import uvicorn
    url = f"http://{args.host}:{args.port}/"
    print(f"DigitalTwin.ai -- serving on {url}")
    print("    /floor       real-time supervisor view")
    print("    /manager     shift and week")
    print("    /leadership  investment case")
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    uvicorn.run("twin.api.server:app", host=args.host, port=args.port,
                log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
