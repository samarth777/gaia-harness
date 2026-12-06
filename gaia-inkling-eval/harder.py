"""Select four held-out sources per challenge and execute the frozen manifest."""
import json
from pathlib import Path
import time
import os
import getpass
from concurrent.futures import ThreadPoolExecutor
import math
import run
from tools_gaia import measure

def load(path):
    return json.loads(path.read_text())

def difficulty(row):
    family=row["family"]
    p=load(run.BASE/"tasks"/row["task"]/"environment/packet.json")
    if family=="transit-influence":return len(p["transits"])
    if family=="rv-scheduling":return p["inspect_astrometry"]["eccentricity"]
    if family=="dark-companion":
        return measure(p,"physics")["photocentric_mass_function_msun"]/p["stellar_context"]["host_mass_msun"]
    fits=measure(p,"scan_periods")["fits"]
    best=min(fits,key=lambda v:v["train_chi2"])
    return best["holdout_chi2"]/min(v["holdout_chi2"] for v in fits)

def select():
    rows=[json.loads(line) for line in (run.BASE/"manifest.jsonl").read_text().splitlines()]
    picks=[]
    for family in ("dark-companion","transit-influence","period-search","rv-scheduling"):
        eligible=[dict(r,difficulty=difficulty(r)) for r in rows if r["family"]==family and r["split"]=="holdout"]
        picks.extend(sorted(eligible,key=lambda v:(-v["difficulty"],v["task"]))[:4])
    return picks

if __name__=="__main__":
    run.RUN=run.HERE/time.strftime("hard-%Y%m%d-%H%M%S")
    run.RUN.mkdir()
    cases=select()
    (run.RUN/"selection.json").write_text(json.dumps(cases,indent=2))
    run.EXTRA_CALCULATOR_FUNCTIONS={"sin":math.sin,"cos":math.cos,"radians":math.radians}
    # Add the elementary trig operations needed by the RV prompt to the same arithmetic tool.
    # The parser still only evaluates numeric operations.
    run.SYSTEM=run.SYSTEM.replace("exp, abs, pi","exp, abs, sin, cos, radians, pi")
    run.KEY=os.getenv("OPENROUTER_API_KEY") or getpass.getpass("OpenRouter credential: ")
    with ThreadPoolExecutor(6) as pool:
        results=list(pool.map(run.run,[r["task"] for r in cases]))
    (run.RUN/"results.json").write_text(json.dumps({"model":run.MODEL,"results":results},indent=2))
    print(run.RUN)
