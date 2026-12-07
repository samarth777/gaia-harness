"""Deterministic gated reward (v2), R in [0, 1]. Reads only labels_v2.jsonl rows (never shown to the agent).

verdict     0.50  exact class match (ABSTAIN is a class)
physics     0.20  DORMANT_BH / EXOPLANET_CANDIDATE / ABSTAIN: mass_function_msun within 5% of the reference
                  SPURIOUS_ARTIFACT: the agent loaded epoch_astrometry and its rationale reports a test of the orbit
                    itself (scan-angle correlation, periodogram/alias, jackknife/leave-one-out/bootstrap stability),
                    and it claims no companion mass
                  STELLAR_BINARY_IMPOSTOR: the agent loaded epoch_photometry or nearby_sources and its rationale
                    reports luminous-companion evidence (eclipse/ellipsoidal/variability at P, blend/neighbour,
                    luminous companion / flux ratio)
evidence    0.15  successfully accessed epoch_astrometry (half) and epoch_photometry (half), via SQL or gaia_local
efficiency  0.15  <= 8 tool calls and no duplicate SQL/Python; each extra call or duplicate costs 0.05
Gate        a wrong verdict caps the total at 0.25
"""
import re
from collections import Counter

from .tools import normalise, tables_in

WEIGHTS = {"verdict": 0.50, "physics": 0.20, "evidence": 0.15, "efficiency": 0.15}
WRONG_VERDICT_CAP = 0.25
TOLERANCE = 0.05
CALL_BUDGET = 8
ORBIT_TESTS = [r"scan[- _]?angle", r"\bpsi\b", r"2\s*psi", r"periodogram", r"lomb", r"alias", r"jackknife",
               r"leave[- ]one[- ]out", r"drop(ping)? .{0,30}transit", r"bootstrap", r"refit", r"unstable", r"collapses"]
LUMINOUS = [r"eclips", r"ellipsoidal", r"light ?curve", r"photometric (variab|period|modulation)", r"folded",
            r"\bblend", r"neighbou?r", r"luminous", r"flux ratio", r"\bSB2\b", r"double[- ]lined"]
ACCESS = {"epoch_astrometry": [r"epoch_astrometry"], "epoch_photometry": [r"epoch_photometry"],
          "nearby_sources": [r"nearby_sources", r"\bnearby\("]}


def cites(text, patterns):
    return any(re.search(p, text or "", re.IGNORECASE) for p in patterns)


def accessed(episode):
    """Raw tables the agent successfully read, through run_sql or gaia_local in run_python."""
    seen = set()
    for c in episode.calls:
        if not c["ok"] or not isinstance(c["args"], dict):
            continue
        if c["tool"] == "run_sql":
            seen |= tables_in(c["args"].get("query", ""))
        elif c["tool"] == "run_python":
            code = c["args"].get("code", "")
            seen |= {t for t, pats in ACCESS.items() if cites(code, pats)}
    return seen


def score(label, episode):
    sub = episode.submission or {}
    parts = dict.fromkeys(WEIGHTS, 0.0)
    if sub:
        truth = label["ground_truth_verdict"]
        parts["verdict"] = float(sub["verdict"] == truth)
        seen = accessed(episode)
        why = sub.get("rationale")
        if label["require_mass_calculation"]:
            mf, ref = sub.get("mass_function_msun"), label["expected_mass_function_msun"]
            parts["physics"] = float(mf is not None and ref and mf > 0 and abs(mf - ref) <= TOLERANCE * ref)
        elif truth == "SPURIOUS_ARTIFACT":
            parts["physics"] = float("epoch_astrometry" in seen and cites(why, ORBIT_TESTS)
                                     and sub.get("companion_mass_msun") is None)
        else:  # STELLAR_BINARY_IMPOSTOR
            parts["physics"] = float(bool(seen & {"epoch_photometry", "nearby_sources"}) and cites(why, LUMINOUS))
        parts["evidence"] = 0.5 * ("epoch_astrometry" in seen) + 0.5 * ("epoch_photometry" in seen)
        keys = Counter((c["tool"], normalise(c["args"].get("query", "")) if c["tool"] == "run_sql"
                        else " ".join(str(c["args"].get("code", "")).split()))
                       for c in episode.calls if c["tool"] in ("run_sql", "run_python") and isinstance(c["args"], dict))
        waste = sum(n - 1 for n in keys.values()) + max(0, len(episode.calls) - CALL_BUDGET)
        parts["efficiency"] = max(0.0, 1.0 - waste * 0.05 / WEIGHTS["efficiency"])
    total = sum(WEIGHTS[k] * v for k, v in parts.items())
    if parts["verdict"] == 0:
        total = min(total, WRONG_VERDICT_CAP)
    return {"reward": round(total, 4), **{k: round(v, 4) for k, v in parts.items()},
            "n_calls": len(episode.calls), "submitted": bool(sub)}
