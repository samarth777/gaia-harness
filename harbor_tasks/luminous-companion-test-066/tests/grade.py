"""Harbor verifier for the Gaia DR4 tasks: compares /app/answer.json with /tests/expected.json.

Writes a fractional reward (weighted share of passed checks) to /logs/verifier/reward.txt
and a per-check breakdown to /logs/verifier/grading.json."""

import json
import math
import sys
from pathlib import Path

ANSWER = Path(sys.argv[1] if len(sys.argv) > 1 else "/app/answer.json")
EXPECTED = Path(sys.argv[2] if len(sys.argv) > 2 else "/tests/expected.json")
LOGS = Path(sys.argv[3] if len(sys.argv) > 3 else "/logs/verifier")


def number(x):
    if isinstance(x, bool):
        raise ValueError("boolean where a number is required")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError("non-finite number")
    return v


def check(kind, got, want, tol):
    if kind == "rel":
        return abs(number(got) - want) <= tol * abs(want)
    if kind == "abs":
        return abs(number(got) - want) <= tol
    if kind == "exact":
        return str(got).strip().lower() == str(want).strip().lower()
    if kind == "bool":
        if not isinstance(got, bool):
            raise ValueError("expected true or false")
        return got == want
    if kind == "list_abs":
        if not isinstance(got, list) or len(got) != len(want):
            raise ValueError(f"expected a list of {len(want)} numbers")
        return all(abs(number(g) - w) <= tol for g, w in zip(got, want))
    raise ValueError(f"unknown check kind {kind}")


def main():
    spec = json.loads(EXPECTED.read_text())
    LOGS.mkdir(parents=True, exist_ok=True)
    results, total, earned = [], 0.0, 0.0
    try:
        answer = json.loads(ANSWER.read_text())
        if not isinstance(answer, dict):
            raise ValueError("answer.json must contain a JSON object")
    except Exception as exc:  # missing or malformed answer scores zero
        answer, error = None, f"unreadable answer: {exc}"
    else:
        error = None
    for c in spec["checks"]:
        total += c["weight"]
        ok, why = False, None
        if answer is not None:
            if c["key"] not in answer:
                why = "missing key"
            else:
                try:
                    ok = bool(check(c["kind"], answer[c["key"]], c["value"], c.get("tol", 0)))
                except Exception as exc:
                    why = str(exc)
        earned += c["weight"] * ok
        results.append(dict(key=c["key"], passed=ok, weight=c["weight"], error=why))
    reward = round(earned / total, 6) if total else 0.0
    (LOGS / "reward.txt").write_text(f"{reward}\n")
    (LOGS / "grading.json").write_text(json.dumps(dict(reward=reward, error=error, checks=results), indent=1))
    print(f"reward={reward}")


if __name__ == "__main__":
    main()
