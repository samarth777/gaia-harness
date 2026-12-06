"""Harbor transport for the Gaia harness. Operations expose measurements and fits."""
import math
import numpy as np
from science import AU_DAY_KMS, REF, OrbitAnalysis, linear, phase
from triage import physics

GRID = (90, 130, 190, 280, 420, 630, 950, 1400)
TOOLS = {
    "orbit-agreement": ["inspect_case", "inspect_astrometry", "inspect_rv"],
    "alternative-fits": ["inspect_case", "inspect_astrometry", "inspect_alternative"],
    "double-lined": ["inspect_case", "inspect_rv", "binary_dynamics"],
    "rv-scheduling": ["inspect_case", "inspect_astrometry", "predict_visits"],
    "dark-companion": ["inspect_case", "physics", "stellar_context"],
    "scan-angle": ["inspect_case", "inspect_scan_harmonic", "inspect_orbital_signal"],
    "period-search": ["inspect_case", "fit_single_star", "scan_periods"],
    "transit-influence": ["inspect_case", "fit_single_star", "inspect_influence"],
}

class BinnedOrbit(OrbitAnalysis):
    """Use the original science engine with already binned, accepted transits."""
    def __init__(self, transits):
        self.al = np.asarray(transits, dtype=float).T

def measure(packet, tool):
    family = packet["family"]
    if tool not in TOOLS[family]:
        raise ValueError("This observation or operation is unavailable")
    if tool == "inspect_case":
        return {"release":"DR4","family":family,"tools":TOOLS[family],
                "context":packet["context"],"case":packet["case"]}
    if tool in ("inspect_astrometry","inspect_rv","inspect_alternative","stellar_context",
                "inspect_scan_harmonic","inspect_orbital_signal"):
        return packet[tool]
    if tool == "physics":
        return physics(packet["measurements"])
    if tool == "binary_dynamics":
        r=packet["inspect_rv"]
        # Projected component orbits have sizes K P sqrt(1-e^2)/(2 pi).
        factor=r["period_days"]*math.sqrt(1-r["eccentricity"]**2)/(2*math.pi*AU_DAY_KMS)
        return {"a1_sini_au":r["k1_kms"]*factor,"a2_sini_au":r["k2_kms"]*factor}
    if tool == "predict_visits":
        r=packet["inspect_astrometry"]
        p,e=r["period_days"],r["eccentricity"]
        w=math.radians(r["omega_deg"])
        offsets=packet["visits_days_after_periastron"]
        x,y,radius=phase(REF+np.array(offsets),p,e,0.)
        v=(x/radius+e)*np.cos(w)-y/radius*np.sin(w)
        return {"visits":[{"visit":i+1,"delay_days":d,"signed_rv_over_K":float(f)} for i,(d,f) in enumerate(zip(offsets,v))]}
    orbit=BinnedOrbit(packet["transits"])
    t,y,s,sn,cs,_=orbit.al
    design=orbit.base
    cut=int(.75*len(t))
    if tool=="fit_single_star":
        use=slice(None,cut) if family=="period-search" else slice(None)
        b,res=linear(design[use],y[use],s[use])
        return {"fit_count":len(res),"chi2":float(res@res),"parallax_mas":float(b[4]),
                "full_count":len(t),"time_span_days":float(t[-1]-t[0]),
                "holdout_chi2":float(np.sum(((design[cut:]@b-y[cut:])/s[cut:])**2)) if family=="period-search" else None}
    if tool=="scan_periods":
        out=[]
        for p in GRID:
            angle=2*np.pi*(t-REF)/p
            co,si=np.cos(angle),np.sin(angle)
            a=np.column_stack([design,sn*co,cs*co,sn*si,cs*si])
            b,res=linear(a[:cut],y[:cut],s[:cut])
            out.append({"period_days":p,"train_chi2":float(res@res),
                        "holdout_chi2":float(np.sum(((a[cut:]@b-y[cut:])/s[cut:])**2))})
        return {"fits":out,"test_count":len(t)-cut,"parameters_added":4}
    if tool=="inspect_influence":
        b,res=linear(design,y,s)
        out=[]
        for i in range(len(t)):
            use=np.arange(len(t))!=i
            deleted,_=linear(design[use],y[use],s[use])
            out.append({"transit":i+1,"mjd_tcb":float(t[i]),"residual_sigma":float(-res[i]),
                        "deleted_parallax_mas":float(deleted[4])})
        return {"deletions":out}
    raise ValueError("Unknown action")
