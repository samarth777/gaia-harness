"""Deterministic one-companion fits to transit-binned AL positions and relative RVs."""

from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.optimize import least_squares

BASE = Path(__file__).resolve().parent
REF = 57936.375  # MJD TCB, J2017.5
AU_DAY_KMS = 149597870.7 / 86400


def epochs(path, source):
    table = Table.read(path, format="votable")
    rows = []
    for r in table[table["source_id"] == int(source)]:

        def arr(k):
            return np.ma.asarray(r[k], dtype=float).filled(np.nan)

        al, err, scan, t = map(
            arr,
            (
                "centroid_pos_al",
                "centroid_pos_error_al",
                "scan_pos_angle",
                "obs_time_tcb",
            ),
        )
        good = (
            (arr("used_by_agis_al") == 1) & np.isfinite(al + err + scan + t) & (err > 0)
        )
        if not good.any():
            continue
        w = 1 / err[good] ** 2
        mean = lambda v: np.average(v[good], weights=w)
        theta = np.deg2rad(scan)
        rows.append(
            [
                55197 + (mean(t) + float(r["obs_time_bary_corr"])) / 86400e9,
                mean(al),
                1 / np.sqrt(w.sum()),
                mean(np.sin(theta)),
                mean(np.cos(theta)),
                float(r["parallax_factor_al"]),
            ]
        )
    if len(rows) < 15:
        raise ValueError("Insufficient accepted epoch transits")
    return np.array(rows).T


def phase(t, period, e, phi):
    m = ((t - REF) * 2 * np.pi / period + phi + np.pi) % (2 * np.pi) - np.pi
    u = m.copy()
    for _ in range(14):
        u -= (u - e * np.sin(u) - m) / (1 - e * np.cos(u))
    x, y = np.cos(u) - e, np.sqrt(1 - e * e) * np.sin(u)
    return x, y, 1 - e * np.cos(u)


def solve(f, starts, lo, hi):
    fits = [
        least_squares(f, x, bounds=(lo, hi), x_scale="jac", max_nfev=400)
        for x in starts
    ]
    ok = [fit for fit in fits if fit.success and np.isfinite(fit.cost)]
    if not ok:
        raise ValueError("No converged local fit")
    return min(ok, key=lambda fit: fit.cost)


def information(fit, dof):
    # Local linear uncertainties, inflated when the measured scatter exceeds formal errors.
    _, s, vt = np.linalg.svd(fit.jac, full_matrices=False)
    if s[-1] <= s[0] * 1e-10 or dof <= 0:
        return None
    return ((vt.T / s**2) @ vt) * max(1, 2 * fit.cost / dof)


def linear(a, y, s):
    coef = np.linalg.lstsq(a / s[:, None], y / s, rcond=None)[0]
    return coef, (a @ coef - y) / s


class OrbitAnalysis:
    def __init__(self, epoch_file, source, rv_file):
        self.epoch_file, self.source, self.rv_file = epoch_file, source, rv_file

    @cached_property
    def al(self):
        return epochs(self.epoch_file, self.source)

    @cached_property
    def rv_data(self):
        rv = Table.read(self.rv_file, format="ascii.csv")
        t, y, s = (np.asarray(rv[k], float) for k in ("epoch", "rv", "rv_err"))
        if not np.all(np.isfinite(t + y + s) & (s > 0)):
            raise ValueError("Invalid RV measurements")
        instruments, index = np.unique(rv["instrument"], return_inverse=True)
        return t, y, s, instruments, np.eye(len(instruments))[index]

    @property
    def t(self):
        return self.rv_data[0]

    @property
    def y(self):
        return self.rv_data[1]

    @property
    def s(self):
        return self.rv_data[2]

    @property
    def instruments(self):
        return self.rv_data[3]

    @property
    def offsets(self):
        return self.rv_data[4]

    @cached_property
    def base(self):
        t, _, _, sn, cs, pf = self.al
        return np.column_stack(
            [sn, cs, sn * (t - REF) / 365.25, cs * (t - REF) / 365.25, pf]
        )

    @lru_cache(maxsize=2)
    def independent(self, kind):
        sky = kind == "astrometry"
        t, y, s = self.al[:3] if sky else (self.t, self.y, self.s)
        base = self.base if sky else self.offsets
        null_res = linear(base, y, s)[1]

        def profile(q):
            period, e, phi = q
            x, z, r = phase(t, period, e, phi)
            if sky:
                sn, cs = self.al[3:5]
                terms = [x * sn, x * cs, z * sn, z * cs]
            else:
                terms = [x / r + e, z / r]
            return linear(np.column_stack([base, *terms]), y, s)

        starts = [[p, 0.3, h] for p in np.geomspace(90, 1200, 11) for h in (0, 2.8)]
        fit = solve(lambda q: profile(q)[1], starts, [50, 0.001, -20], [2000, 0.93, 20])
        coef, res = profile(fit.x)
        dof = len(t) - len(coef) - 3
        cov = information(fit, dof)
        period, e, phi = fit.x
        out = dict(
            period_days=period,
            period_error_days=None if cov is None else np.sqrt(cov[0, 0]),
            eccentricity=e,
            mean_anomaly_ref_rad=phi % (2 * np.pi),
            count=len(t),
            chi2=float(res @ res),
            null_chi2=float(null_res @ null_res),
            dof=dof,
            delta_bic=float(
                null_res @ null_res
                - res @ res
                - (len(coef) + 3 - base.shape[1]) * np.log(len(t))
            ),
        )
        if sky:
            b, a, g, f = coef[-4:]
            axis = (np.hypot(a + g, b - f) + np.hypot(a - g, b + f)) / 2
            out.update(parallax_mas=coef[4], photocentre_semimajor_mas=axis)
        else:
            out.update(
                semi_amplitude_kms=np.hypot(*coef[-2:]),
                offsets_kms=dict(
                    zip(map(str, self.instruments), coef[: base.shape[1]])
                ),
            )
        return out, coef, res

    def diagnostics(self):
        out, coef, res = self.independent("astrometry")
        t, y, s, sn, cs, _ = self.al
        orbital = y + res * s - self.base @ coef[:5]
        # Conditional orbit amplitude stability, re-fitting nuisance terms after dropping each transit.
        designs = np.column_stack([self.base, orbital])
        scales = []
        for k in range(len(t)):
            keep = np.arange(len(t)) != k
            scales.append(linear(designs[keep], y[keep], s[keep])[0][-1])
        return dict(
            count=len(t),
            max_abs_standardized_residual=max(abs(res)),
            leave_one_transit_fixed_shape_scale_range=[min(scales), max(scales)],
            points=[
                dict(mjd_tcb=a, scan_deg=b, residual_mas=c, sigma_mas=d)
                for a, b, c, d in zip(t, np.rad2deg(np.arctan2(sn, cs)), -res * s, s)
            ],
        )

    @lru_cache(maxsize=1)
    def joint(self):
        sky, lin, _ = self.independent("astrometry")
        rv = self.independent("rv")[0]
        t, y, s, sn, cs, _ = self.al

        def predictions(q):
            p, e, phi, axis, inc, w, node, plx = q
            x, z, _ = phase(t, p, e, phi)
            u, v = (
                x * np.cos(w) - z * np.sin(w),
                (x * np.sin(w) + z * np.cos(w)) * np.cos(inc),
            )
            al = axis * (
                (np.sin(node) * u + np.cos(node) * v) * sn
                + (np.cos(node) * u - np.sin(node) * v) * cs
            )
            x, z, r = phase(self.t, p, e, phi)
            k = (
                2
                * np.pi
                * (axis / plx)
                * AU_DAY_KMS
                * np.sin(inc)
                / (p * np.sqrt(1 - e * e))
            )
            vel = k * ((x / r + e) * np.cos(w) - z / r * np.sin(w))
            return (
                linear(self.base[:, :4], y - al - self.base[:, 4] * plx, s)[1],
                linear(self.offsets, self.y - vel, self.s)[1],
                k,
            )

        starts = [
            [
                p,
                sky["eccentricity"],
                sky["mean_anomaly_ref_rad"],
                sky["photocentre_semimajor_mas"],
                inc,
                w,
                n,
                sky["parallax_mas"],
            ]
            for p in (sky["period_days"], rv["period_days"])
            for inc in (0.9, 2.2)
            for w, n in ((0, 0), (np.pi, 0), (0, np.pi), (np.pi, np.pi))
        ]
        fit = solve(
            lambda q: np.concatenate(predictions(q)[:2]),
            starts,
            [50, 0.001, -25, 0.0001, 0.001, -25, -25, 0.001],
            [2000, 0.93, 25, 100, np.pi - 0.001, 25, 25, 1000],
        )
        p, e, phi, axis, i, w, n, plx = fit.x
        al, vel, k = predictions(fit.x)
        dof = len(al) + len(vel) - len(fit.x) - 4 - len(self.instruments)
        cov = information(fit, dof)
        return dict(
            period_days=p,
            period_error_days=None if cov is None else np.sqrt(cov[0, 0]),
            eccentricity=e,
            photocentre_semimajor_mas=axis,
            parallax_mas=plx,
            inclination_deg=np.rad2deg(i),
            semi_amplitude_kms=k,
            chi2_al=float(al @ al),
            chi2_rv=float(vel @ vel),
            dof=dof,
            assumption="dark secondary; photocentre tracks primary",
        )

    def compare(self):
        sky, coef, _ = self.independent("astrometry")
        rv = self.independent("rv")[0]
        b, a, g, f = coef[-4:]
        axis = sky["photocentre_semimajor_mas"]
        cos_i = np.clip((a * g - b * f) / axis**2, -1, 1)
        # Recover omega modulo pi from the projected ellipse.
        omega = (np.arctan2(b - f, a + g) - np.arctan2(b + f, a - g)) / 2
        p, e = sky["period_days"], sky["eccentricity"]
        x, z, r = phase(self.t, p, e, sky["mean_anomaly_ref_rad"])
        k = (
            2
            * np.pi
            * axis
            / sky["parallax_mas"]
            * AU_DAY_KMS
            * np.sqrt(1 - cos_i**2)
            / (p * np.sqrt(1 - e * e))
        )
        pred = k * ((x / r + e) * np.cos(omega) - z / r * np.sin(omega))
        costs = []
        for sign in (-1, 1):
            res = linear(self.offsets, self.y - sign * pred, self.s)[1]
            costs.append(float(res @ res))
        return dict(
            astrometry_period_days=p,
            rv_period_days=rv["period_days"],
            astrometry_predicted_k_kms=k,
            rv_fitted_k_kms=rv["semi_amplitude_kms"],
            predicted_rv_chi2_by_node=costs,
            rv_free_chi2=rv["chi2"],
            assumption="dark companion; only instrument offsets fitted to predicted RV",
        )


def companion_mass(joint, host_msun):
    from scipy.optimize import brentq

    f = (joint["photocentre_semimajor_mas"] / joint["parallax_mas"]) ** 3 / (
        joint["period_days"] / 365.25
    ) ** 2
    mass = brentq(lambda m: m**3 / (host_msun + m) ** 2 - f, 0, 1000)
    return mass * 1047.35


def broadening(path):
    """Fit a velocity broadening kernel to one normalized, equally log-spaced spectral order."""
    from scipy.signal import find_peaks

    table = Table.read(path, format="ascii.csv")
    wave, flux, template, sigma = (
        np.asarray(table[k], float)
        for k in ("wavelength_nm", "flux", "template_flux", "sigma")
    )
    dlog = np.diff(np.log(wave))
    if (
        len(wave) < 200
        or not np.all(np.isfinite(wave + flux + template + sigma))
        or min(sigma) <= 0
        or min(dlog) <= 0
        or not np.allclose(dlog, dlog[0], rtol=1e-3, atol=0)
    ):
        raise ValueError(
            "Expected aligned, normalized, log-spaced spectrum and template"
        )
    half = 30
    design = np.lib.stride_tricks.sliding_window_view(1 - template, 2 * half + 1)[
        :, ::-1
    ]
    core = slice(half, -half)
    kernel = np.linalg.lstsq(
        design / sigma[core, None], (1 - flux[core]) / sigma[core], rcond=0.001
    )[0]
    velocity = np.arange(-half, half + 1) * dlog.mean() * 299792.458
    peaks, _ = find_peaks(kernel, prominence=max(0.1 * kernel.max(), 1e-8))
    return dict(
        velocity_kms=velocity.tolist(),
        kernel=kernel.tolist(),
        candidate_peaks_kms=velocity[peaks].tolist(),
        caveat="Single-order peaks require checks across epochs and against blends.",
    )


def residual_plot(points):
    import base64
    import io

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, 3.2), layout="constrained")
    FigureCanvasAgg(fig)
    for ax, key, label in zip(
        fig.subplots(1, 2),
        ("mjd_tcb", "scan_deg"),
        ("Epoch (MJD TCB)", "Scan angle (deg)"),
    ):
        ax.errorbar(
            [p[key] for p in points],
            [p["residual_mas"] for p in points],
            yerr=[p["sigma_mas"] for p in points],
            fmt=".",
            color="#196985",
            alpha=0.7,
        )
        ax.axhline(0, color="0.4", lw=0.7)
        ax.set(xlabel=label, ylabel="AL residual (mas)")
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110)
    return dict(mime="image/png", base64=base64.b64encode(buffer.getvalue()).decode())
