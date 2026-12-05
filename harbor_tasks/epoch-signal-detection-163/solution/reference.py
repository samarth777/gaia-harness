"""Reference calculations for the Gaia DR4 Harbor tasks.

The same module computes the graded answers during the build and is copied into each task's
solution/ directory, where solve.py uses it to read the task's inputs. It depends only on numpy and scipy.
"""

import math

import numpy as np
from scipy.optimize import brentq, least_squares

GM_SUN_KM3_S2 = 1.32712440018e11
AU_KM = 149597870.7
DAY_S = 86400.0
YEAR_D = 365.25
MJUP_MSUN = 1 / 1047.5654
PLANET_MAX_MJUP = 13.0
BD_MAX_MJUP = 80.0
REF_MJD = 57936.375  # J2017.5 in MJD (TCB), the DR4 reference epoch
J2010_MJD = 55197.0  # origin of obs_time_tcb

# Spectrograph menu for the RV follow-up family: (name, per-epoch precision m/s, relative cost)
INSTRUMENTS = [
    ("LAMOST-MRS", 1000.0, 1),
    ("APOGEE", 100.0, 2),
    ("CHIRON", 15.0, 3),
    ("HARPS", 2.0, 5),
]
DETECTION_SIGMA = 5.0


def companion_class(m2_msun):
    mj = m2_msun / MJUP_MSUN
    if mj < PLANET_MAX_MJUP:
        return "planet"
    if mj < BD_MAX_MJUP:
        return "brown_dwarf"
    return "star"


def solve_m2(f, m1, sin_i=1.0):
    """Solve (m2 sin i)^3 / (m1 + m2)^2 = f for m2 in solar masses."""
    g = lambda m2: (m2 * sin_i) ** 3 / (m1 + m2) ** 2 - f
    hi = 1.0
    while g(hi) < 0:
        hi *= 2
    return brentq(g, 1e-12, hi, xtol=1e-14, rtol=1e-12)


# ---------- catalog families ----------

def astrometric_mass_function(sol):
    a, sa = sol["semi_major_axis"], sol["semi_major_axis_error"]
    plx, splx = sol["parallax"], sol["parallax_error"]
    p, sp = sol["period"], sol["period_error"]
    a0_au = a / plx
    f = a0_au ** 3 / (p / YEAR_D) ** 2
    rel = math.sqrt((3 * sa / a) ** 2 + (3 * splx / plx) ** 2 + (2 * sp / p) ** 2)
    return dict(
        a0_au=a0_au,
        astrometric_mass_function_msun=f,
        astrometric_mass_function_rel_err=rel,
        parallax_over_error=plx / splx,
        distance_reliable=bool(plx / splx >= 10),
    )


def spectroscopic_mass_function(sol, m1):
    k, p, e = sol["semi_amplitude_primary"], sol["period"], sol["eccentricity"]
    f = (1 - e * e) ** 1.5 * k ** 3 * p * DAY_S / (2 * math.pi * GM_SUN_KM3_S2)
    a1sini = k * p * DAY_S * math.sqrt(1 - e * e) / (2 * math.pi) / AU_KM
    m2min = solve_m2(f, m1)
    return dict(
        mass_function_msun=f,
        a1_sini_au=a1sini,
        m2_min_msun=m2min,
        m2_min_class=companion_class(m2min),
    )


def dark_companion(sol, m1):
    a0_au = sol["semi_major_axis"] / sol["parallax"]
    f = a0_au ** 3 / (sol["period"] / YEAR_D) ** 2
    m2 = solve_m2(f, m1)
    return dict(
        a0_au=a0_au,
        m2_dark_msun=m2,
        m2_dark_mjup=m2 / MJUP_MSUN,
        companion_class=companion_class(m2),
    )


def rv_followup(sol, m1):
    dc = dark_companion(sol, m1)
    e, p = sol["eccentricity"], sol["period"]
    sini = abs(math.sin(math.radians(sol["inclination"])))
    k_ms = 2 * math.pi * dc["a0_au"] * AU_KM * sini / (p * DAY_S * math.sqrt(1 - e * e)) * 1000
    usable = [(cost, name) for name, prec, cost in INSTRUMENTS if k_ms >= DETECTION_SIGMA * prec]
    return dict(
        m2_dark_msun=dc["m2_dark_msun"],
        k1_predicted_ms=k_ms,
        instrument=min(usable)[1] if usable else "none",
    )


def luminous_companion(sol):
    a, sa = sol["semi_major_axis"], sol["semi_major_axis_error"]
    plx, splx = sol["parallax"], sol["parallax_error"]
    k, sk = sol["semi_amplitude_primary"], sol["semi_amplitude_primary_error"]
    p, sp = sol["period"], sol["period_error"]
    e, se = sol["eccentricity"], sol["eccentricity_error"]
    inc, sinc = math.radians(sol["inclination"]), math.radians(sol["inclination_error"])
    a0 = a / plx
    a1 = k * p * DAY_S * math.sqrt(1 - e * e) / (2 * math.pi * abs(math.sin(inc))) / AU_KM
    r = a0 / a1
    rel = math.sqrt(
        (sa / a) ** 2 + (splx / plx) ** 2 + (sk / k) ** 2 + (sp / p) ** 2
        + (sinc / math.tan(inc)) ** 2 + (e * se / (1 - e * e)) ** 2
    )
    sr = r * rel
    z = (r - 1) / sr
    verdict = "luminous_companion" if z < -3 else "inconsistent" if z > 3 else "consistent_with_dark"
    return dict(a0_au=a0, a1_au=a1, ratio=r, ratio_err=sr, verdict=verdict)


def eclipse_ephemeris(sol, window_start):
    p = sol["period"]
    t1, t2 = sol["eclipse_time_primary"], sol["eclipse_time_secondary"]
    n = math.floor((window_start - t1) / p) + 1
    nxt = [t1 + (n + j) * p for j in range(3)]
    phase2 = ((t2 - t1) / p) % 1.0
    ecosw = math.pi / 2 * (phase2 - 0.5)
    return dict(
        next_primary_eclipses=nxt,
        secondary_phase=phase2,
        ecosw_approx=ecosw,
        eccentric=bool(abs(phase2 - 0.5) > 0.01),
        primary_duration_hours=sol["eclipse_duration_primary"] * 24,
    )


# ---------- epoch astrometry ----------

def bin_transits(rows):
    """rows: dict of equal-length arrays (CCD level). Returns transit-binned arrays."""
    sid = np.asarray(rows["transit_id"])
    al = np.asarray(rows["centroid_pos_al"], float)
    err = np.asarray(rows["centroid_pos_error_al"], float)
    ang = np.radians(np.asarray(rows["scan_pos_angle"], float))
    t = np.asarray(rows["obs_time_tcb"], float)
    used = np.asarray(rows["used_by_agis_al"]).astype(str)
    used = np.isin(np.char.lower(used), ["true", "1"])
    good = used & np.isfinite(al + err + ang + t) & (err > 0)
    out = []
    for tr in np.unique(sid[good]):
        m = good & (sid == tr)
        w = 1 / err[m] ** 2
        mean = lambda v: float(np.average(v[m], weights=w))
        bary = float(np.asarray(rows["obs_time_bary_corr"], float)[m][0])
        pf = float(np.asarray(rows["parallax_factor_al"], float)[m][0])
        out.append([J2010_MJD + (mean(t) + bary) / 86400e9, mean(al), 1 / math.sqrt(w.sum()),
                    mean(np.sin(ang)), mean(np.cos(ang)), pf])
    out = np.array(sorted(out))
    return out.T  # t_mjd, al_mas, sigma_mas, sin, cos, parallax_factor


def _base(t, sn, cs, pf):
    dt = (t - REF_MJD) / YEAR_D
    return np.column_stack([sn, cs, sn * dt, cs * dt, pf])


def _wls(a, y, s):
    coef = np.linalg.lstsq(a / s[:, None], y / s, rcond=None)[0]
    r = (y - a @ coef) / s
    return coef, float(r @ r)


def _kepler_xy(t, period, e, phi):
    m = (t - REF_MJD) * 2 * np.pi / period + phi
    u = m.copy()
    for _ in range(30):
        u -= (u - e * np.sin(u) - m) / (1 - e * np.cos(u))
    return np.cos(u) - e, np.sqrt(1 - e * e) * np.sin(u)


def fit_epochs(t, y, s, sn, cs, pf, pmin=20.0, pmax=2500.0):
    n = len(t)
    base = _base(t, sn, cs, pf)
    _, chi0 = _wls(base, y, s)
    span = t.max() - t.min()
    freqs = np.arange(1 / pmax, 1 / pmin, 0.05 / span)
    chis = np.empty(len(freqs))
    for i, f in enumerate(freqs):
        c, sw = np.cos(2 * np.pi * f * t), np.sin(2 * np.pi * f * t)
        chis[i] = _wls(np.column_stack([base, c * sn, c * cs, sw * sn, sw * cs]), y, s)[1]
    order = np.argsort(chis)
    seeds, picked = [], []
    for i in order:  # up to 4 distinct periodogram peaks
        if all(abs(freqs[i] - f) > 1 / span for f in picked):
            picked.append(freqs[i])
            if len(picked) == 4:
                break

    def resid(q):
        x, z = _kepler_xy(t, q[0], q[1], q[2])
        a = np.column_stack([base, x * sn, x * cs, z * sn, z * cs])
        coef = np.linalg.lstsq(a / s[:, None], y / s, rcond=None)[0]
        return (y - a @ coef) / s

    best = None
    for f in picked:
        for e0 in (0.05, 0.3, 0.6):
            for ph in np.linspace(0, 2 * np.pi, 4, endpoint=False):
                try:
                    r = least_squares(resid, [1 / f, e0, ph],
                                      bounds=([pmin, 0.0, -50], [pmax * 1.2, 0.95, 50]),
                                      x_scale=[1 / f * 0.01, 0.1, 1.0], max_nfev=300)
                except ValueError:
                    continue
                if best is None or r.cost < best.cost:
                    best = r
    period, e, phi = best.x
    x, z = _kepler_xy(t, period, e, phi)
    a = np.column_stack([base, x * sn, x * cs, z * sn, z * cs])
    coef, chi1 = _wls(a, y, s)
    b, a_, g, f_ = coef[5], coef[6], coef[7], coef[8]
    # coefficients multiply (x sin, x cos, y sin, y cos): x-term holds (B, A), y-term holds (G, F)
    axis = (np.hypot(a_ + g, b - f_) + np.hypot(a_ - g, b + f_)) / 2
    dbic = chi0 - chi1 - 7 * math.log(n)
    return dict(
        n_transits=int(n),
        period_days=float(period),
        eccentricity=float(e),
        photocentre_semimajor_mas=float(axis),
        parallax_mas=float(coef[4]),
        chi2_single_star=float(chi0),
        chi2_orbit=float(chi1),
        delta_bic=float(dbic),
        reduced_chi2_orbit=float(chi1 / max(1, n - 12)),
    )


DETECTION_DBIC = 50.0  # see build notes: calibrated on DR4 Orbital solutions vs no-NSS controls


def detect(fit):
    return bool(fit["delta_bic"] > DETECTION_DBIC)
