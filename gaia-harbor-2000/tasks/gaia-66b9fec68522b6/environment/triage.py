"""Provider-neutral JSON harness. Python 3.9+ standard library."""
import argparse
import base64
import json
import math
import subprocess
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
VERDICTS = ("planet_or_black_hole","binary_impostor","spurious_artifact","abstain")
FIELDS = {"period_days","period_error_days","eccentricity","parallax_mas","photocentre_semimajor_mas",
          "photocentre_semimajor_error_mas","ruwe","g_mag"}
TOOLS = ("physics","visuals")
TASK = ("Triage the cause of this particular orbital signal. Choose planet_or_black_hole, "
        "binary_impostor (a stellar companion mimics the target), spurious_artifact "
        "(a false fit), or abstain if ambiguous or outside these classes. "
        "Reply with exactly one JSON object: {\"tool\":\"physics\"} or {\"tool\":\"visuals\"} "
        "or {\"verdict\":\"...\",\"reason\":\"short evidence-based explanation\"}. "
        "Each tool can be used once. Use only the provided evidence.")

def packet(case):
    measurements = {k:v for k,v in case.items() if k in FIELDS}
    if not all(type(v) in (float,int) and math.isfinite(v) for v in measurements.values()):
        raise ValueError("Measurements must be finite numbers. Omit unavailable values.")
    return {"task":TASK, "measurements":measurements,
            "available_images":sorted(case.get("images",{})), "history":[]}

def physics(m):
    axis, plx, days = (m.get(k,0) for k in ("photocentre_semimajor_mas","parallax_mas","period_days"))
    if min(axis,plx,days) <= 0:
        return {"available":False,"reason":"Positive photocentre axis, parallax and period required"}
    au = axis/plx
    return {"photocentre_semimajor_au":au, "photocentric_mass_function_msun":au**3/(days/365.25)**2,
            "interpretation":"Point estimate using uncorrected catalog parallax. Flux from a luminous companion can shrink the photocentre orbit. This value alone cannot determine the companion type or validate the fit."}

def visuals(case, directory):
    images = {}
    for kind, name in case.get("images",{}).items():
        if kind not in ("residual","wobble"):
            raise ValueError("Image kind must be residual or wobble")
        path = (directory/name).resolve()
        path.relative_to(directory.resolve())
        content = path.read_bytes()
        if not content.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Expected a PNG")
        images[kind] = {"mime":"image/png","base64":base64.b64encode(content).decode()}
    return {"images":images}

def run(case, command, directory):
    state = packet(case)
    used = []
    for _ in range(len(TOOLS)+1):
        try:
            reply = subprocess.run(command,input=json.dumps(state,allow_nan=False),text=True,
                                   capture_output=True,timeout=60,check=True)
            action = json.loads(reply.stdout)
            if isinstance(action,dict) and set(action)=={"verdict","reason"}:
                if action["verdict"] in VERDICTS and isinstance(action["reason"],str) and action["reason"].strip():
                    return dict(status="valid",tools=used,**action)
            if not isinstance(action,dict) or set(action)!={"tool"}:
                break
            tool = action["tool"]
            if tool not in TOOLS or tool in used:
                break
            used.append(tool)
            value = physics(state["measurements"]) if tool=="physics" else visuals(case,directory)
            state["history"].append({"tool":tool,"result":value})
        except (ValueError,OSError,subprocess.SubprocessError) as exc:
            return dict(status="error",error=type(exc).__name__,tools=used)
    return dict(status="invalid",tools=used)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases",type=Path,default=DATA/"cases.json")
    p.add_argument("--labels",type=Path,default=DATA/"labels.json")
    p.add_argument("mode",choices=["packets","sft","run","evaluate"])
    p.add_argument("adapter",nargs=argparse.REMAINDER)
    args = p.parse_args()
    cases = json.loads(args.cases.read_text())
    scored = args.mode == "evaluate"
    if scored or args.mode == "sft":
        labels = json.loads(args.labels.read_text())
        if set(labels)!=set(cases) or any(r["verdict"] not in VERDICTS[:3] for r in labels.values()):
            p.error("Provide one valid gold verdict per case")
    if args.mode in ("evaluate","run") and not args.adapter:
        p.error("Supply adapter executable and arguments")
    correct = valid = covered = 0
    for key,case in cases.items():
        if args.mode in ("packets","sft"):
            record = {"input":packet(case)}
            if args.mode=="sft":
                record["target_verdict"] = labels[key]["verdict"]
        else:
            record = run(case,args.adapter,args.cases.parent)
            if scored:
                match = record.get("verdict")==labels[key]["verdict"]
                record["reward"] = int(match)
                correct += int(match)
                valid += int(record["status"]=="valid")
                covered += int(record["status"]=="valid" and record["verdict"]!="abstain")
        print(json.dumps(dict(case_id=key,**record),allow_nan=False))
    if scored:
        print(json.dumps(dict(cases=len(cases),correct=correct,valid=valid,classified=covered,
                              accuracy=correct/len(cases) if cases else None,
                              accuracy_when_classified=correct/covered if covered else None)))

if __name__ == "__main__":
    main()
