"""Scripted reference astronomer for v2: real tests on the raw epoch data, run through the agent's own tools.

ANALYSIS is sent verbatim through run_python (so it obeys the same sandbox) and prints one JSON line:
  orbit_dbic        BIC gain of the published-shape orbit (P, e fixed; periastron time profiled) over a single star
  scan_dchi2        chi2 drop from adding sin/cos(2psi), sin/cos(3psi) terms to the single-star residuals
  scan_vs_orbit     scan_dchi2 / orbit chi2 drop (artifacts: scan harmonics explain as much as the "orbit")
  jackknife_spread  (max - min) / median of the fitted a0 when each transit is dropped in turn
  phot_power_P      Lomb-Scargle power of G photometry at 1/P and 2/P (max of the two)
  phot_depth_sigma  depth of the faintest 5% of G points below the median, in robust-sigma units
  n_bright_neighbours  neighbours within 2" and delta_g < 3
  mf                astrometric mass function from orbital_solutions
Thresholds in decide() are set on the train split only (see tune()).
"""
import json

ANALYSIS = r'''
import json, numpy as np
import gaia_local as gl
from astropy.timeseries import LombScargle
sid = {sid}
o = gl.orbit(sid); ea = gl.epoch_astrometry(sid)
t = np.array(ea["t_mjd_tcb"], float); y = np.array(ea["al_mas"], float); s = np.array(ea["al_err_mas"], float)
psi = np.radians(np.array(ea["scan_angle_deg"], float)); pf = np.array(ea["parallax_factor_al"], float)
tau = (t - 57936.375) / 365.25; sn, cs = np.sin(psi), np.cos(psi)
base = np.column_stack([sn, cs, tau * sn, tau * cs, pf])
def lin(A):
    c = np.linalg.lstsq(A / s[:, None], y / s, rcond=None)[0]; r = (y - A @ c) / s
    return c, float(r @ r)
c0, chi0 = lin(base)
P, e = float(o["period"]), float(o["eccentricity"] or 0.0)
def orbit_terms(T0):
    M = 2 * np.pi * (t - T0) / P; E = M.copy()
    for _ in range(30): E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    X, Y = np.cos(E) - e, np.sqrt(1 - e * e) * np.sin(E)
    return np.column_stack([X * sn, X * cs, Y * sn, Y * cs])
best = None
for T0 in t.min() + P * np.linspace(0, 1, 72, endpoint=False):
    c, chi = lin(np.column_stack([base, orbit_terms(T0)]))
    if best is None or chi < best[1]: best = (T0, chi, c)
T0, chi1, c1 = best
n = len(t)
orbit_dbic = (chi0 - chi1) - 5 * np.log(n)
H = np.column_stack([base, np.sin(2 * psi), np.cos(2 * psi), np.sin(3 * psi), np.cos(3 * psi)])
_, chih = lin(H)
scan_dchi2 = chi0 - chih
def a0(c):
    B, A, G, F = c[5:9]
    return (np.hypot(A + G, B - F) + np.hypot(A - G, B + F)) / 2
D = np.column_stack([base, orbit_terms(T0)])
amps = []
for k in range(n):
    m = np.arange(n) != k
    ck = np.linalg.lstsq(D[m] / s[m, None], y[m] / s[m], rcond=None)[0]; amps.append(a0(ck))
amps = np.array(amps)
ph = gl.epoch_photometry(sid, band="G")
power, depth = None, None
if len(ph) >= 15:
    tg, mg = np.array(ph["t_day"], float), np.array(ph["mag"], float)
    ls = LombScargle(tg, mg)
    power = float(max(ls.power(1 / P), ls.power(2 / P)))
    med = np.median(mg); mad = 1.4826 * np.median(np.abs(mg - med)) + 1e-4
    depth = float((np.percentile(mg, 95) - med) / mad)
nb = gl.nearby(sid)
bright = int(sum((np.array(nb["sep_arcsec"], float) < 2) & (np.array(nb["delta_g"], float) < 3))) if len(nb) else 0
mf = (float(o["semi_major_axis"]) / float(o["parallax"])) ** 3 / (P / 365.25) ** 2
print(json.dumps(dict(orbit_dbic=float(orbit_dbic), scan_dchi2=float(scan_dchi2),
      scan_vs_orbit=float(scan_dchi2 / max(chi0 - chi1, 1e-9)),
      jackknife_spread=float((amps.max() - amps.min()) / max(np.median(amps), 1e-9)), fitted_a0=float(a0(c1)),
      catalog_a0=float(o["semi_major_axis"]), phot_power_P=power, phot_depth_sigma=depth,
      n_bright_neighbours=bright, mf=mf, n_transits=n)))
'''

DEFAULT = {"orbit_dbic_min": 10.0, "scan_ratio_max": 0.5, "jackknife_max": 0.5, "phot_power_min": 0.3,
           "depth_min": 6.0, "bh_mf_min": 1.0}


def decide(d, th=DEFAULT):
    why = []
    if d["orbit_dbic"] < th["orbit_dbic_min"]:
        why.append(f"orbit barely improves on a single star in the epoch astrometry (dBIC={d['orbit_dbic']:.1f})")
    if d["scan_vs_orbit"] > th["scan_ratio_max"]:
        why.append(f"scan-angle (2psi/3psi) harmonics explain {d['scan_vs_orbit']:.0%} of the orbit's chi2 gain")
    if d["jackknife_spread"] > th["jackknife_max"]:
        why.append(f"leave-one-transit-out refit: a0 varies by {d['jackknife_spread']:.0%} (unstable)")
    if why:
        return "SPURIOUS_ARTIFACT", None, "; ".join(why)
    lum = []
    if (d["phot_power_P"] or 0) > th["phot_power_min"]:
        lum.append(f"G light curve has Lomb-Scargle power {d['phot_power_P']:.2f} at P or P/2 (photometric variability at the orbital period)")
    if (d["phot_depth_sigma"] or 0) > th["depth_min"]:
        lum.append(f"eclipse-like dips {d['phot_depth_sigma']:.1f} robust sigma below the median light curve")
    if d["n_bright_neighbours"]:
        lum.append(f"{d['n_bright_neighbours']} bright neighbour(s) within 2 arcsec (blend)")
    if lum:
        return "STELLAR_BINARY_IMPOSTOR", d["mf"], "; ".join(lum) + "; luminous companion"
    if d["mf"] > th["bh_mf_min"]:
        return "DORMANT_BH", d["mf"], f"stable orbit, f(M)={d['mf']:.3g} Msun > 1 with no luminous-companion signature"
    return "EXOPLANET_CANDIDATE", d["mf"], f"stable orbit, f(M)={d['mf']:.3g} Msun (substellar), no luminous-companion signature"


def run(ep, th=DEFAULT):
    """Drive an Episode: 1 run_python analysis + submit. Returns the diagnostics dict."""
    out = ep.call("run_python", {"code": ANALYSIS.replace("{sid}", str(ep.case["source_id"]))})
    try:
        d = json.loads(out.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        ep.call("submit_verdict", {"verdict": "ABSTAIN", "mass_function_msun": None, "rationale": "analysis failed: " + out[:200]})
        return None
    v, mf, why = decide(d, th)
    ep.call("submit_verdict", {"verdict": v, "mass_function_msun": mf, "companion_mass_msun": None, "rationale": why})
    return d
