"""Oracle analysis. The agent environment does not contain this module."""
import json
import math
import os
import subprocess
from pathlib import Path

def interpret(family, data):
    if family == "orbit-agreement":
        ast,rv=data["inspect_astrometry"],data["inspect_rv"]
        diff=abs(ast["period_days"]-rv["period_days"])
        z=diff/math.hypot(ast["period_error_days"],rv["period_error_days"])
        return {"period_gap_days":diff,"period_gap_sigma":z}, "period_consistent" if z<=3 else "investigate_period"
    if family=="alternative-fits":
        a,b=data["inspect_astrometry"],data["inspect_alternative"]
        ratio=max(a["period_days"],b["period_days"])/min(a["period_days"],b["period_days"])
        shift=abs(a["axis_mas"]-b["axis_mas"])/a["axis_mas"]
        return {"period_ratio":ratio,"fractional_axis_shift":shift},"sensitive" if ratio>1.10 or shift>.20 else "stable_within_rule"
    if family=="double-lined":
        rv=data["inspect_rv"]
        q=rv["k1_kms"]/rv["k2_kms"]
        a=sum(data["binary_dynamics"].values())
        mass=a**3/(rv["period_days"]/365.25)**2
        return {"mass_ratio":q,"total_mass_sin3i_msun":mass,"primary_mass_sin3i_msun":mass/(1+q)},"similar_masses" if .8<=q<=1.25 else "unequal_masses"
    if family=="rv-scheduling":
        visits=data["predict_visits"]["visits"]
        pairs=[(abs(a["signed_rv_over_K"]-b["signed_rv_over_K"]),a["visit"],b["visit"]) for i,a in enumerate(visits) for b in visits[i+1:]]
        delta,i,j=max(pairs,key=lambda p:(p[0],-p[1],-p[2]))
        a=data["inspect_astrometry"]
        k=2*math.pi*(a["axis_mas"]/a["parallax_mas"])*1731.4568368055554*math.sin(math.radians(a["inclination_deg"]))/(a["period_days"]*math.sqrt(1-a["eccentricity"]**2))
        return {"first_visit":i,"second_visit":j,"swing_kms":delta*k},"resolvable" if delta*k>=.15 else "higher_precision_needed"
    if family=="dark-companion":
        f=data["physics"]["photocentric_mass_function_msun"]
        m=data["stellar_context"]["host_mass_msun"]
        lo,hi=0.,1.
        while hi**3/(hi+m)**2<f: hi*=2
        for _ in range(100):
            mid=(lo+hi)/2
            if mid**3/(m+mid)**2<f:lo=mid
            else:hi=mid
        jup=1047.35*(hi+lo)/2
        return {"mass_function_msun":f,"conditional_mass_mjup":jup},"low_mass_followup" if jup<13 else "higher_mass_followup"
    if family=="scan-angle":
        a,b=data["inspect_scan_harmonic"],data["inspect_orbital_signal"]
        sh=abs(a["amplitude_mas"])/a["standard_error_mas"]
        so=abs(b["axis_mas"])/b["standard_error_mas"]
        return {"harmonic_snr":sh,"orbital_snr":so},"review_scan_dependence" if sh>=3 else ("weak_orbit" if so<5 else "retain_for_followup")
    if family=="period-search":
        base=data["fit_single_star"]; best=min(data["scan_periods"]["fits"],key=lambda r:r["train_chi2"])
        dbic=base["chi2"]-best["train_chi2"]-4*math.log(base["fit_count"])
        ratio=best["holdout_chi2"]/base["holdout_chi2"]
        return {"best_period_days":best["period_days"],"delta_bic":dbic,"holdout_ratio":ratio},"retain_period_candidate" if dbic>=10 and ratio<1 else "insufficient_support"
    base=data["fit_single_star"]
    best=max(data["inspect_influence"]["deletions"],key=lambda r:abs(r["deleted_parallax_mas"]-base["parallax_mas"]))
    shift=best["deleted_parallax_mas"]-base["parallax_mas"]
    return {"transit":best["transit"],"signed_shift_mas":shift,"residual_sigma":best["residual_sigma"]},"review_transit" if abs(shift)>=.05 else "stable_within_rule"

def main():
    def call(tool):
        return json.loads(subprocess.check_output(["gaia",tool]))
    case=call("inspect_case")
    replies=[case]+[call(t) for t in case["result"]["tools"] if t!="inspect_case"]
    values,decision=interpret(case["result"]["family"],{r["tool"]:r["result"] for r in replies})
    (Path(os.environ.get("GAIA_WORKDIR", "/work")) / "answer.json").write_text(json.dumps({"results":values,"decision":decision,"evidence":[r["evidence_id"] for r in replies]}))
if __name__=="__main__":main()
