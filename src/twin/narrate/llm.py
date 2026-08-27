"""Optional LLM narration, with a numeral guardrail.

The default narration path is deterministic templates. This module is used only
when ANTHROPIC_API_KEY is present, and it is wrapped in the one mechanism that
makes an LLM safe to put in front of a quantitative product:

    THE LLM IS NOT A SOURCE OF QUANTITATIVE TRUTH.

It receives a structured JSON alert and returns prose. Before that prose is
shown to anyone, every numeral in it is extracted and checked against the
numerals in the input JSON. If the model invented a number, rounded one into
something that no longer matches, or hallucinated a station id, the output is
REJECTED and the deterministic template is shown instead. The rejection is
logged and counted.

This is the difference between "we used an LLM" and "we used an LLM without
putting a fabricated torque figure on a supervisor's screen".
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

from . import templates

MODEL = "claude-sonnet-5"
MAX_TOKENS = 400
TIMEOUT_S = 12.0

#: Matches integers, decimals, percentages and thousands-separated numbers.
NUMERAL = re.compile(r"-?\d[\d,]*\.?\d*")

#: Numerals a narrator may legitimately introduce without them appearing in the
#: input: small ordinals and round figures used in ordinary prose.
ALLOWED_FREE_NUMERALS = {"0", "1", "2", "3", "4", "5", "10", "100"}

SYSTEM_PROMPT = """You write one short paragraph for a vehicle assembly line \
supervisor, from a JSON alert produced by a digital twin.

Rules, without exception:
- Use ONLY numbers that appear in the JSON. Never compute, round, convert or \
invent a number. If you want to express a magnitude you do not have, use words.
- Do not name a cause the JSON does not name.
- Plain English, no jargon, no bullet points, three sentences at most.
- End with what the supervisor should do, matching the grade: A act now, \
B evaluate the cause, C monitor.
- The system recommends; the supervisor decides. Never phrase anything as an \
instruction the line will execute automatically."""


@dataclass
class NarrationStats:
    attempted: int = 0
    accepted: int = 0
    rejected: int = 0
    unavailable: int = 0
    rejections: list = field(default_factory=list)

    @property
    def rejection_rate(self) -> float:
        return self.rejected / self.attempted if self.attempted else 0.0

    def as_dict(self) -> dict:
        return dict(attempted=self.attempted, accepted=self.accepted,
                    rejected=self.rejected, unavailable=self.unavailable,
                    rejection_rate=self.rejection_rate,
                    examples=self.rejections[:5])


STATS = NarrationStats()


def _numerals(text: str) -> set:
    out = set()
    for m in NUMERAL.findall(text or ""):
        s = m.strip().rstrip(".").replace(",", "")
        if not s or s in ("-", "."):
            continue
        try:
            f = float(s)
        except ValueError:
            continue
        # Normalise so "0.041" and "0.0410" compare equal, and integers do not
        # pick up a spurious ".0".
        out.add(f"{f:g}")
    return out


def _payload_numerals(payload: dict) -> set:
    out = set()

    def walk(v):
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)
        elif isinstance(v, bool):
            return
        elif isinstance(v, (int, float)):
            f = float(v)
            out.add(f"{f:g}")
            # A narrator may legitimately render 0.0412 as 4.12% or 4%, and
            # 18432.0 as 18,432. Admit those renderings of the SAME value.
            out.add(f"{f * 100:g}")
            out.add(f"{round(f, 2):g}")
            out.add(f"{round(f, 1):g}")
            out.add(f"{round(f):g}")
            out.add(f"{round(f * 100, 1):g}")
            out.add(f"{round(f * 100):g}")
        elif isinstance(v, str):
            out.update(_numerals(v))

    walk(payload)
    return out


def check_numerals(text: str, payload: dict):
    """Return (ok, offending numerals). This is the guardrail."""
    used = _numerals(text)
    allowed = _payload_numerals(payload) | ALLOWED_FREE_NUMERALS
    bad = sorted(used - allowed)
    return (len(bad) == 0), bad


def available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def narrate(alert: dict, stats: NarrationStats = STATS) -> tuple:
    """Return (text, source). `source` is "llm", "template-fallback" or
    "template" so the UI can label where the sentence came from."""
    fallback = templates.narrate(alert)
    if not available():
        stats.unavailable += 1
        return fallback, "template"

    stats.attempted += 1
    try:
        text = _call(alert)
    except Exception as exc:                     # network, auth, rate limit
        stats.rejected += 1
        stats.rejections.append({"vin": alert.get("vin"), "reason": f"{type(exc).__name__}"})
        return fallback, "template-fallback"

    ok, bad = check_numerals(text, alert)
    if not ok:
        stats.rejected += 1
        stats.rejections.append({"vin": alert.get("vin"),
                                 "reason": "numerals not in input",
                                 "offending": bad, "text": text[:200]})
        return fallback, "template-fallback"

    stats.accepted += 1
    return text.strip(), "llm"


def _call(alert: dict) -> str:
    """Single Anthropic Messages call. Imported lazily so the package has no
    hard dependency on the SDK -- requirements.txt does not list it, and the
    default path never touches this function."""
    try:
        import anthropic
    except ImportError as exc:
        raise RuntimeError("anthropic SDK not installed") from exc

    client = anthropic.Anthropic(timeout=TIMEOUT_S)
    msg = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": json.dumps(alert, default=float)}],
    )
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
