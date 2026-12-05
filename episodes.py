"""Stateful offline companion-vetting episodes. A trusted adapter reads/writes one JSON per turn."""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from functools import cached_property
from importlib.metadata import version
from pathlib import Path

from ingest import ROOT, verify
from triage import VERDICTS, packet, physics, visuals

BENCH = ROOT / "benchmark"
STAGES = ("initial", "followup")
GUIDE = {
    "inspect_case": "Catalog solution and competing fits for the same source (days, mas).",
    "physics": "Photocentre displacement and mass function.",
    "visuals": "Return available PNGs as base64.",
    "fit_astrometry": "Transit-level along-scan single-star and Keplerian fits.",
    "inspect_diagnostics": "Along-scan residuals and fixed-shape transit-deletion sensitivity.",
    "request_observation": "Set kind to radial_velocities, multi_epoch_spectroscopy, or pipeline_audit.",
    "fit_rv": "Independent relative RV fit with one offset per instrument.",
    "compare_orbits": "Test astrometry-only predictions against independently fitted RVs.",
    "fit_joint": "Joint physical dark-companion astrometry and RV fit.",
    "inspect_spectra": "Inspect supplied spectrum or published spectroscopic finding.",
    "inspect_audit": "Read the supplied pipeline investigation for this signal.",
}
COST = {
    "fit_astrometry": 2,
    "fit_rv": 2,
    "fit_joint": 4,
    "compare_orbits": 2,
    "inspect_diagnostics": 2,
}
TASK = (
    "Triage this particular orbit using returned evidence. Send one JSON object per turn: "
    '{"tool":"inspect_case"} or {"tool":"request_observation","kind":"radial_velocities"} or '
    '{"verdict":"abstain","reason":"...","evidence":["e1"],"next_observation":"radial_velocities"}. '
    "Allowed verdicts: "
    + ", ".join(VERDICTS)
    + ". Optional subtype: planet or black_hole. "
    "Cite evidence IDs supporting the decision. An unavailable observation can be proposed as a next step."
)
KINDS = ("radial_velocities", "multi_epoch_spectroscopy", "pipeline_audit")


def read(path):
    return json.loads(path.read_text())


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


class Episode:
    def __init__(
        self, signal, stage, calls=12, compute=18, observations=1, dataset=ROOT
    ):
        self.signal, self.stage = signal, stage
        self.dataset = dataset
        self.case = read(dataset / "data/cases.json")[signal["packet"]]
        self.remaining = dict(calls=calls, compute=compute, observations=observations)
        self.history = []
        self.cache = {}
        self.unlocked = set()

    @cached_property
    def analysis(self):
        from science import OrbitAnalysis

        return OrbitAnalysis(
            self.dataset / self.signal.get("epoch_file", ""),
            self.signal["source_id"],
            self.dataset / self.signal.get("rv_file", ""),
        )

    def state(self):
        return dict(
            protocol=1,
            task=TASK,
            tools=GUIDE,
            remaining=dict(self.remaining),
            snapshot_date=self.signal["snapshot_date"],
            evidence_policy=self.stage,
            history=list(self.history),
        )

    def execute(self, tool, kind):
        signal = self.signal
        if tool == "inspect_case":
            with (self.dataset / "data" / (signal["release"] + ".csv")).open() as f:
                rows = [
                    r
                    for r in csv.DictReader(f)
                    if r["source_id"] == signal["source_id"]
                ]
            alternatives = [
                dict(
                    fit=r.get("solution_type", r.get("nss_solution_type")),
                    period_days=float(r["period"]),
                )
                for r in rows
            ]
            return dict(
                measurements=packet(self.case)["measurements"],
                selected_fit=signal["fit"],
                solutions=alternatives,
                epochs_available="epoch_file" in signal,
                host_mass_msun=signal.get("host_msun"),
            )
        if tool == "physics":
            return physics(self.case)
        if tool == "visuals":
            return visuals(self.case, self.dataset / "data")
        if tool == "request_observation":
            holding = signal["holdings"].get(kind)
            if (
                self.stage == "initial"
                or not holding
                or holding["available_by"] > signal["snapshot_date"]
            ):
                return {"available": False, "requested": kind}
            if self.remaining["observations"] <= 0:
                return {"available": False, "reason": "observation budget exhausted"}
            self.remaining["observations"] -= 1
            self.unlocked.add(kind)
            return {
                "available": True,
                "kind": kind,
                "mode": signal["holdings"][kind]["mode"],
            }
        need = {
            "inspect_spectra": "multi_epoch_spectroscopy",
            "inspect_audit": "pipeline_audit",
            "fit_rv": "radial_velocities",
            "compare_orbits": "radial_velocities",
            "fit_joint": "radial_velocities",
        }
        if tool in need and need[tool] not in self.unlocked:
            return dict(available=False, requires=need[tool])
        if tool in ("inspect_spectra", "inspect_audit"):
            holding = signal["holdings"][need[tool]]
            if "spectrum_file" in holding:
                from science import broadening

                return broadening(self.dataset / holding["spectrum_file"])
            return dict(mode=holding["mode"], finding=holding["finding"])
        if (
            tool
            in ("fit_astrometry", "inspect_diagnostics", "compare_orbits", "fit_joint")
            and "epoch_file" not in signal
        ):
            return {"available": False, "reason": "No epoch measurements in bundle"}
        if tool == "fit_astrometry":
            return self.analysis.independent("astrometry")[0]
        if tool == "inspect_diagnostics":
            from science import residual_plot

            diagnostic = self.analysis.diagnostics()
            diagnostic["residual_plot"] = residual_plot(diagnostic["points"])
            return diagnostic
        if tool == "fit_rv":
            return self.analysis.independent("rv")[0]
        if tool == "compare_orbits":
            return self.analysis.compare()
        if tool == "fit_joint":
            from science import companion_mass

            result = dict(self.analysis.joint())
            if signal.get("host_msun"):
                result["conditional_mass_mjup"] = companion_mass(
                    result, signal["host_msun"]
                )
            return result
        raise ValueError("Unknown tool")

    def step(self, action):
        if not isinstance(action, dict):
            raise ValueError("Expected an object")
        if "verdict" in action:
            required = {"verdict", "reason", "evidence"}
            if not required <= action.keys() or action.keys() - required - {
                "next_observation",
                "subtype",
            }:
                raise ValueError("Invalid submission fields")
            evidence = action["evidence"]
            known = {
                h["id"] for h in self.history if h["result"].get("available", True)
            }
            if (
                action["verdict"] not in VERDICTS
                or not isinstance(action["reason"], str)
                or not action["reason"].strip()
                or not isinstance(evidence, list)
                or not evidence
                or not all(isinstance(e, str) and e in known for e in evidence)
                or (
                    "next_observation" in action
                    and action["next_observation"] not in KINDS
                )
            ):
                raise ValueError(
                    "Invalid verdict, reason, citation or next observation"
                )
            if "subtype" in action and (
                action["verdict"] != VERDICTS[0]
                or action["subtype"] not in ("planet", "black_hole")
            ):
                raise ValueError("Invalid physical subtype")
            return action
        tool = action.get("tool")
        if not isinstance(tool, str) or tool not in GUIDE:
            raise ValueError("Unknown tool")
        request = tool == "request_observation"
        if set(action) != ({"tool", "kind"} if request else {"tool"}) or (
            request and action["kind"] not in KINDS
        ):
            raise ValueError("Invalid tool arguments")
        key = canonical(
            [
                action,
                sorted(self.unlocked)
                if tool
                in (
                    "fit_rv",
                    "inspect_spectra",
                    "inspect_audit",
                    "fit_joint",
                    "compare_orbits",
                )
                else [],
            ]
        )
        cached = key in self.cache
        cost = 0 if cached else COST.get(tool, 1)
        if self.remaining["calls"] < 1 or self.remaining["compute"] < cost:
            raise ValueError("Tool budget exhausted")
        self.remaining["calls"] -= 1
        self.remaining["compute"] -= cost
        if not cached:
            self.cache[key] = self.execute(tool, action.get("kind"))
        self.history.append(
            dict(
                id=f"e{len(self.history) + 1}",
                action=action,
                result=self.cache[key],
                cached=cached,
                remaining=dict(self.remaining),
            )
        )
        return None


def run(signal, stage, adapter, budgets, timeout, dataset=ROOT):
    ep = Episode(signal, stage, *budgets, dataset=dataset)
    answers = []
    while True:
        try:
            if callable(adapter):
                action = adapter(ep.state())
            else:
                proc = subprocess.run(
                    adapter,
                    input=canonical(ep.state()),
                    text=True,
                    capture_output=True,
                    timeout=timeout,
                    check=True,
                )
                action = json.loads(proc.stdout)
            answers.append(action)
            final = ep.step(action)
            if final:
                status = "valid"
                break
        except (ValueError, TypeError, OSError, subprocess.SubprocessError) as exc:
            status, final = "invalid", {"error": str(exc)}
            break
    return dict(
        stage=stage,
        actions=answers,
        history=ep.history,
        remaining=ep.remaining,
        status=status,
        submission=final,
    )


def score(trace, r):
    ans = trace["submission"]
    cited = {
        h["action"]["tool"]
        for h in trace["history"]
        if h["id"] in ans.get("evidence", [])
    }
    early = trace["stage"] == "initial"
    verdict = ans.get("verdict")
    expected = r["early" if early else "late"]
    support = (
        bool(cited & {"inspect_case", "fit_astrometry", "physics"})
        if early
        else r["decisive_tool"] in cited
    )
    follow = ans.get("next_observation") == r["next_observation"]
    subtype_ok = "subtype" not in ans or ans["subtype"] == r.get("subtype")
    return dict(
        physical=r["physical"],
        expected=expected,
        physical_correct=verdict == r["physical"],
        decision_correct=verdict == expected,
        evidence_supported=support,
        next_step_correct=follow,
        subtype_correct=subtype_ok if "subtype" in ans else None,
        rubric_pass=verdict == expected
        and subtype_ok
        and support
        and (not early or follow),
    )


def demo(s):
    """Scripted integration policy. Never reads case identity, rubric or private labels."""
    h = s["history"]

    def call(t, **args):
        return dict(tool=t, **args)

    if not h:
        return call("inspect_case")
    case = h[0]["result"]
    seen = {item["action"]["tool"]: item for item in h}
    requests = {
        i["action"]["kind"]: i["result"]["available"]
        for i in h
        if i["action"]["tool"] == "request_observation"
    }
    if "physics" not in seen:
        return call("physics")
    if case["epochs_available"] and "fit_astrometry" not in seen:
        return call("fit_astrometry")
    if case["epochs_available"]:
        kind = "radial_velocities"
    elif case["selected_fit"].startswith("OrbitalTargetedSearch"):
        kind = "pipeline_audit"
    else:
        kind = "multi_epoch_spectroscopy"
    if kind not in requests:
        return call("request_observation", kind=kind)
    if not requests[kind]:
        return dict(
            verdict="abstain",
            reason="The fitted photocentre motion alone leaves competing explanations.",
            evidence=[h[0]["id"], seen["physics"]["id"]],
            next_observation=kind,
        )
    path = {
        "radial_velocities": ["fit_rv", "compare_orbits", "fit_joint"],
        "pipeline_audit": ["inspect_audit"],
        "multi_epoch_spectroscopy": ["inspect_spectra"],
    }[kind]
    for tool in path:
        if tool not in seen:
            return call(tool)
    last = seen[path[-1]]
    evidence = [last["id"]]
    if kind == "radial_velocities":
        m = last["result"].get("conditional_mass_mjup", 0)
        if not 0 < m < 13:
            return dict(
                verdict="abstain",
                reason="Mass point estimate is outside the demo's planetary range.",
                evidence=evidence,
            )
        return dict(
            verdict="planet_or_black_hole",
            subtype="planet",
            evidence=evidence,
            reason=f"Under the dark-companion assumption the joint fit gives {m:.1f} Jupiter masses; the independent periods differ.",
        )
    if kind == "pipeline_audit":
        return dict(
            verdict="spurious_artifact",
            reason=last["result"]["finding"],
            evidence=evidence,
        )
    if "finding" not in last["result"]:
        return dict(
            verdict="abstain",
            reason="The supplied spectral order requires independent corroboration.",
            evidence=evidence,
        )
    return dict(
        verdict="binary_impostor", reason=last["result"]["finding"], evidence=evidence
    )


def summary(traces):
    report = {
        "episodes": len(traces),
        "unscored": sum("score" not in t for t in traces),
    }
    for stage in STAGES:
        rows = [t for t in traces if t["stage"] == stage and "score" in t]
        if not rows:
            continue
        covered = [t for t in rows if t["submission"].get("verdict") in VERDICTS[:3]]
        ratio = lambda n, d: n / d if d else None
        per_class = {}
        for v in VERDICTS[:3]:
            true = sum(t["score"]["physical"] == v for t in rows)
            predicted = sum(t["submission"].get("verdict") == v for t in rows)
            hit = sum(
                t["score"]["physical"] == t["submission"].get("verdict") == v
                for t in rows
            )
            per_class[v] = dict(
                count=true, purity=ratio(hit, predicted), completeness=ratio(hit, true)
            )
        report[stage] = dict(
            cases=len(rows),
            valid=sum(t["status"] == "valid" for t in rows),
            rubric_pass=sum(t["score"]["rubric_pass"] for t in rows),
            coverage=len(covered) / len(rows),
            accuracy_when_classified=ratio(
                sum(t["score"]["physical_correct"] for t in covered), len(covered)
            ),
            mean_cost={
                k: sum(
                    t["initial_state"]["remaining"][k] - t["remaining"][k] for t in rows
                )
                / len(rows)
                for k in ("calls", "compute", "observations")
            },
            by_class=per_class,
        )
    return report


def signatures(dataset):
    from ingest import digest

    inputs = verify(dataset)
    paths = [
        "episodes.py",
        "science.py",
        "triage.py",
        "ingest.py",
    ]
    files = [
        "benchmark/signals.json",
        "benchmark/rubrics.json",
        "data/cases.json",
        "observations/manifest.json",
    ]
    files += [
        str(p.relative_to(dataset)) for p in (dataset / "data" / "plots").glob("*.png")
    ]
    return dict(
        protocol=1,
        python=platform.python_version(),
        packages={
            k: version(k)
            for k in ("numpy", "scipy", "astropy", "astroquery", "matplotlib")
        },
        inputs={
            **{k: v["sha256"] for k, v in inputs.items()},
            **{p: digest(ROOT / p) for p in sorted(paths)},
            **{p: digest(dataset / p) for p in files},
        },
    )


def split(group):
    # Stable across releases when curators assign the same canonical group to a physical system.
    n = int(fingerprint(group)[:8], 16) % 100
    return "train" if n < 70 else "validation" if n < 85 else "test"


def main():
    import os
    import tempfile

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=ROOT, help="Curated bundle root")
    sub = p.add_subparsers(dest="mode", required=True)
    runp = sub.add_parser("run")
    runp.add_argument("--output", type=Path, required=True)
    runp.add_argument(
        "--case",
        action="append",
        help="Opaque case ID; default: three reference systems",
    )
    runp.add_argument("--stage", choices=[*STAGES, "both"], default="both")
    runp.add_argument("--policy", choices=["demo", "catalog"], default="demo")
    for name, default in (
        ("calls", 12),
        ("compute", 18),
        ("observations", 1),
        ("timeout", 60),
    ):
        runp.add_argument("--" + name, type=int, default=default)
    runp.add_argument("adapter", nargs=argparse.REMAINDER)
    for command in ("replay", "export"):
        q = sub.add_parser(command)
        q.add_argument("file", type=Path)
        if command == "replay":
            q.add_argument(
                "--verify-tools",
                action="store_true",
                help="Re-execute valid traces offline without a model",
            )
        if command == "export":
            q.add_argument(
                "--reviewed",
                type=Path,
                required=True,
                help="JSON list of approved trace hashes",
            )
    args = p.parse_args()

    if args.mode != "run":
        log = read(args.file)
        if log["digest"] != fingerprint(
            {k: v for k, v in log.items() if k != "digest"}
        ):
            p.error("Trace integrity mismatch")
        if args.mode == "replay":
            if args.verify_tools:
                ds = args.dataset.resolve()
                if signatures(ds) != log["environment"]:
                    p.error(
                        "Bundle, source code or dependency versions differ from the recorded run"
                    )
                records = read(ds / "benchmark/signals.json")
                for t in log["episodes"]:
                    if t["status"] != "valid":
                        continue
                    e = Episode(
                        records[t["case"]],
                        t["stage"],
                        **t["initial_state"]["remaining"],
                        dataset=ds,
                    )
                    for action in t["actions"]:
                        final = e.step(action)
                    if (
                        fingerprint(e.history) != fingerprint(t["history"])
                        or final != t["submission"]
                    ):
                        p.error("Offline tool results diverged on " + t["case"])
            print(json.dumps(log["summary"], indent=2))
            for t in log["episodes"]:
                print(
                    json.dumps(
                        dict(
                            case=t["case"],
                            stage=t["stage"],
                            trace_hash=fingerprint(t),
                            actions=t["actions"],
                            submission=t["submission"],
                        )
                    )
                )
        else:
            approved = set(read(args.reviewed))
            for t in log["episodes"]:
                if (
                    fingerprint(t) in approved
                    and t["split"] == "train"
                    and t["status"] == "valid"
                ):
                    state = dict(t["initial_state"])
                    for i, event in enumerate(t["history"]):
                        print(
                            canonical(
                                dict(
                                    input=state,
                                    target=t["actions"][i],
                                    group=t["group"],
                                )
                            )
                        )
                        state = dict(
                            state,
                            history=t["history"][: i + 1],
                            remaining=event["remaining"],
                        )
                    print(
                        canonical(
                            dict(input=state, target=t["submission"], group=t["group"])
                        )
                    )
        return
    if args.output.exists():
        p.error("Choose a new run file")
    budgets = [args.calls, args.compute, args.observations]
    if min(budgets) < 0 or args.timeout <= 0:
        p.error("Invalid budget or timeout")
    dataset = args.dataset.resolve()
    signals = read(dataset / "benchmark/signals.json")
    rubrics = read(dataset / "benchmark/rubrics.json")
    groups = {}
    for sig in signals.values():
        group = sig["group"]
        label = sig.get("split", split(group))
        if groups.setdefault(group, label) != label or label not in (
            "train",
            "test",
            "validation",
            "development",
        ):
            p.error("Every physical system must occupy one valid split")
    ids = args.case or list(rubrics) or list(signals)
    if len(set(ids)) != len(ids) or any(i not in signals for i in ids):
        p.error("Unknown or duplicate case")
    adapter = args.adapter[1:] if args.adapter[:1] == ["--"] else args.adapter

    def catalog(state):
        if not state["history"]:
            return {"tool": "inspect_case"}
        return dict(
            verdict="abstain",
            reason="Catalog alone cannot identify the companion.",
            evidence=["e1"],
        )

    policy = adapter or (demo if args.policy == "demo" else catalog)
    traces = []
    environment = signatures(dataset)
    for k in ids:
        for stage in STAGES if args.stage == "both" else [args.stage]:
            s = signals[k]
            t = run(s, stage, policy, budgets, args.timeout, dataset)
            t.update(
                case=k,
                group=s["group"],
                split=s.get("split", split(s["group"])),
                initial_state=Episode(s, stage, *budgets, dataset=dataset).state(),
            )
            if k in rubrics:
                t["score"] = score(t, rubrics[k])
            traces.append(t)
    output = dict(
        environment=environment,
        episodes=traces,
        summary=summary(traces),
        policy="external adapter" if adapter else args.policy,
        curator_sources={k: signals[k]["holdings"] for k in ids},
    )
    output["digest"] = fingerprint(output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=args.output.parent, delete=False
    ) as f:
        json.dump(output, f, allow_nan=False)
    try:
        os.link(f.name, args.output)
    finally:
        os.unlink(f.name)
    print(json.dumps(output["summary"], indent=2))
    if any(t["status"] != "valid" for t in traces):
        sys.exit(1)


if __name__ == "__main__":
    main()
