"""Run as verifier user. Accept only evidence returned for this episode."""
import json
import math
import os
import sys
from pathlib import Path

def grade(key, answer, events):
    if not isinstance(answer,dict) or set(answer)!={"results","decision","evidence"}:
        return 0.
    cited=answer["evidence"]
    if not isinstance(cited,list) or not all(isinstance(e,str) for e in cited):
        return 0.
    observed={e["evidence_id"]:e["tool"] for e in events}
    if any(e not in observed for e in cited):
        return 0.
    tools={observed[e] for e in cited}
    needed=set(key["tools"])
    evidence=len(tools & needed)/len(needed)
    results=answer["results"]
    if not isinstance(results,dict) or set(results)!=set(key["values"]):
        return 0.
    hits=[]
    for name,expected in key["values"].items():
        value=results[name]
        if type(expected) is int:
            hits.append(type(value) in (int,float) and value==expected)
        else:
            hits.append(type(value) in (int,float) and math.isfinite(value) and math.isclose(value,expected,rel_tol=0.001,abs_tol=(1e-15 if name=="mass_function_msun" else 1e-7)))
    # A decision earns credit only if all required evidence was actually queried and cited.
    return evidence*(.75*sum(hits)/len(hits))+.25*int(evidence==1 and answer["decision"]==key["decision"])

def verify(key_path,answer_path,log_path):
    key=json.loads(Path(key_path).read_text())
    try:
        path=Path(answer_path)
        if not path.is_file() or path.is_symlink() or path.stat().st_size>32768:
            return 0.
        events=[json.loads(s) for s in Path(log_path).read_text().splitlines()]
        return grade(key,json.loads(path.read_text()),events)
    except (FileNotFoundError,ValueError,TypeError,OverflowError,RecursionError):
        return 0.
if __name__=="__main__":
    score=verify(Path(__file__).with_name("key.json"),"/work/answer.json","/run/gaia-audit/events.jsonl")
    Path("/logs/verifier").mkdir(parents=True,exist_ok=True)
    Path("/logs/verifier/reward.txt").write_text(f"{score:.10f}\n")
