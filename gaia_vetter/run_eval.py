"""Run a policy over tasks.jsonl and report accuracy, per-class F1 and reward parts.

Policies:
  reference   scripted astronomer (reference.py): one run_python analysis of the raw epoch data
              (single-star vs orbit BIC, scan-angle harmonics, leave-one-transit-out, Lomb-Scargle at P,
              neighbours) then a threshold decision; thresholds tuned on train only
  orbit_only  shortcut probe: reads only orbital_solutions, decides on the mass function alone
  model       any OpenAI-compatible chat-completions endpoint with tool calling (+ image if --vision)
              env: GAIA_MODEL_URL, GAIA_MODEL_NAME, GAIA_MODEL_TOKEN or GAIA_MODEL_TOKEN_FILE (optional)

  python -m gaia_vetter.run_eval --policy reference --split eval
"""
import argparse
import json
import os
import statistics
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from .reward import score
from .tasks import load_labels, load_tasks, messages
from .tools import MAX_CALLS, TOOL_SCHEMAS, VERDICTS, Episode

def rows_of(out):
    return [] if out.startswith("[] (no rows)") else json.loads(out.split("\n")[0])


def mass_function(ep, r):
    out = ep.call("run_python", {"code": f"print(({r['semi_major_axis']}/{r['parallax']})**3/({r['period']}/365.25)**2)"})
    return float(out.strip())


def orbit_only_policy(ep):
    r = rows_of(ep.call("run_sql", {"query": f"SELECT period, semi_major_axis, parallax FROM orbital_solutions WHERE source_id = {ep.case['source_id']}"}))[0]
    mf = mass_function(ep, r)
    v = "DORMANT_BH" if mf > 1.0 else "EXOPLANET_CANDIDATE" if mf < 1e-3 else "STELLAR_BINARY_IMPOSTOR"
    ep.call("submit_verdict", {"verdict": v, "mass_function_msun": mf, "rationale": f"f(M)={mf:.3g}"})


def chat(msgs, retries=4):
    headers = {"Content-Type": "application/json"}
    token = os.environ.get("GAIA_MODEL_TOKEN")
    if not token and os.environ.get("GAIA_MODEL_TOKEN_FILE"):
        token = Path(os.path.expanduser(os.environ["GAIA_MODEL_TOKEN_FILE"])).read_text().strip()
    if token:
        headers["Authorization"] = "Bearer " + token
    body = json.dumps({"model": os.environ["GAIA_MODEL_NAME"], "messages": msgs, "tools": TOOL_SCHEMAS,
                       "tool_choice": "auto"}).encode()
    for attempt in range(retries):
        try:
            with urlopen(Request(os.environ["GAIA_MODEL_URL"], data=body, headers=headers), timeout=180) as r:
                return json.load(r)["choices"][0]["message"]
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(3 * 2 ** attempt)


def model_policy(ep, task, transcript, vision):
    msgs = messages(task, vision)
    for _ in range(MAX_CALLS + 2):
        msg = {k: v for k, v in chat(msgs).items() if k in ("role", "content", "tool_calls")}
        msgs.append(msg)
        calls = msg.get("tool_calls") or []
        if not calls:
            msgs.append({"role": "user", "content": "Continue: use the tools and finish with submit_verdict."})
        for tc in calls:
            out = ep.call(tc["function"]["name"], tc["function"].get("arguments") or "{}")
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": out})
            if ep.done:
                break
        if ep.done:
            break
    # Drop the base64 image from the saved transcript.
    transcript[:] = [m if m["role"] != "user" or isinstance(m["content"], str) else
                     {"role": "user", "content": m["content"][0]["text"] + " [image attached]"} for m in msgs]


THRESHOLDS = None


def f1(pairs):
    out = {}
    for c in VERDICTS:
        tp = sum(p == c and t == c for t, p in pairs)
        fp = sum(p == c and t != c for t, p in pairs)
        fn = sum(p != c and t == c for t, p in pairs)
        out[c] = round(2 * tp / (2 * tp + fp + fn), 3) if tp + fp + fn else None
    return out


def run_one(task, label, policy, vision):
    ep, transcript, error, diag = Episode(task), [], None, None
    try:
        if policy == "reference":
            from . import reference
            diag = reference.run(ep, THRESHOLDS or reference.DEFAULT)
        elif policy == "orbit_only":
            orbit_only_policy(ep)
        else:
            model_policy(ep, task, transcript, vision)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    s = score(label, ep)
    return {"task_id": task["task_id"], "source_id": task["source_id"], "truth": label["ground_truth_verdict"],
            "pred": (ep.submission or {}).get("verdict"), **s, "error": error, "calls": ep.calls,
            "submission": ep.submission, "transcript": transcript, "diagnostics": diag}


def summarise(results, policy, split):
    pairs = [(r["truth"], r["pred"]) for r in results]
    neg = [r for r in results if r["truth"] in ("STELLAR_BINARY_IMPOSTOR", "SPURIOUS_ARTIFACT")]
    labels = load_labels()
    return {
        "policy": policy, "model": os.environ.get("GAIA_MODEL_NAME") if policy == "model" else None,
        "split": split, "n": len(results), "class_counts": dict(Counter(r["truth"] for r in results)),
        "accuracy": round(sum(t == p for t, p in pairs) / len(pairs), 3),
        "per_class_f1": f1(pairs),
        "impostor_false_positive_rate": round(sum(r["pred"] in ("DORMANT_BH", "EXOPLANET_CANDIDATE") for r in neg) / max(1, len(neg)), 3),
        "mean_reward": round(statistics.mean(r["reward"] for r in results), 3),
        "mean_parts": {k: round(statistics.mean(r[k] for r in results), 3) for k in ("verdict", "physics", "evidence", "efficiency")},
        "raw_data_check_rate": round(sum(r["evidence"] == 1 for r in results) / len(results), 3),
        "accuracy_by_regime": {g: round(statistics.mean(r["truth"] == r["pred"] for r in results
                                                        if labels[r["task_id"]]["regime"] == g), 3)
                               for g in sorted({labels[r["task_id"]]["regime"] for r in results})},
        "median_tool_calls": statistics.median(r["n_calls"] for r in results),
        "errors": sum(bool(r["error"]) for r in results),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["reference", "orbit_only", "model"], default="reference")
    ap.add_argument("--thresholds", type=Path, help="JSON thresholds for the reference policy")
    ap.add_argument("--split", choices=["train", "eval", "all"], default="eval")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    global THRESHOLDS
    THRESHOLDS = json.loads(a.thresholds.read_text()) if a.thresholds else None
    tasks, labels = load_tasks(a.split)[: a.limit], load_labels()
    with ThreadPoolExecutor(a.workers) as ex:
        results = list(ex.map(lambda t: run_one(t, labels[t["task_id"]], a.policy, not a.no_vision), tasks))
    summary = summarise(results, a.policy, a.split)
    print(json.dumps(summary, indent=2))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"summary": summary, "results": results}, indent=1, default=str))


if __name__ == "__main__":
    main()
