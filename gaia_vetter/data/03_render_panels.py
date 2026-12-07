"""Render a 1024x384 three-panel diagnostic PNG per case (resumable, cached, parallel).

Left    DR4 residual image (DataLink RESIDUAL_IMAGE, FITS) - arcsinh stretch, 0.5" and 1.0" rings
Centre  sky-projected photocentre orbit from the Campbell elements in orbital_solutions
Right   G/BP/RP epoch photometry (DataLink EPOCH_PHOTOMETRY), or a summary-photometry panel

Panels contain only quantities the agent can also query; no label, rule or table-origin text.

  python gaia_vetter/data/03_render_panels.py [--workers 6] [--limit N]
"""
import argparse
import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
from astropy.io import fits  # noqa: E402
from astropy.io.votable import parse_single_table  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
BUILD, SNAP, PANELS = HERE / "build", HERE / "snapshot", HERE / "panels"
CACHE = BUILD / "datalink"
DL = "https://gea.esac.esa.int/data-server/data"
PIX_ARCSEC = 8.333333333333334e-6 * 3600  # residual-image pixel scale from the FITS WCS
PRODUCTS = {"RESIDUAL_IMAGE": ("fits", {"FORMAT": "FITS", "DATA_STRUCTURE": "DATAMODEL_STANDARD"}),
            "EPOCH_PHOTOMETRY": ("xml", {"FORMAT": "votable", "VALID_DATA": "false"})}
session = requests.Session()
import threading  # noqa: E402
RENDER_LOCK = threading.Lock()  # matplotlib mathtext is not thread-safe; downloads stay parallel


def fetch(sid, kind):
    """Return cached bytes, or None when DR4 has no such product for the source."""
    ext, params = PRODUCTS[kind]
    path, absent = CACHE / f"{sid}_{kind}.{ext}", CACHE / f"{sid}_{kind}.absent"
    if path.exists():
        return path.read_bytes()
    if absent.exists():
        return None
    for attempt in range(5):
        try:
            r = session.get(DL, params={"RETRIEVAL_TYPE": kind, "ID": sid, "RELEASE": "Gaia DR4", **params}, timeout=120)
            if r.status_code == 200 and len(r.content) > 200:
                path.write_bytes(r.content)
                return r.content
            if r.status_code in (200, 204, 404) or b"No data" in r.content or b"not found" in r.content.lower():
                absent.write_text(str(r.status_code))
                return None
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"DataLink {kind} failed for {sid}")


def residual_panel(ax, raw):
    ax.set_title("DR4 residual image", fontsize=10)
    if raw is None:
        ax.text(0.5, 0.5, "No DR4 residual\nimage available", ha="center", va="center", fontsize=11, color="0.4",
                transform=ax.transAxes)
        ax.set_xticks([]); ax.set_yticks([])
        return
    img = fits.open(io.BytesIO(raw))["FLUX_MAP"].data.astype(float)
    img = np.nan_to_num(img)
    scale = np.nanpercentile(np.abs(img), 99) or 1.0
    n = img.shape[0]
    half = n * PIX_ARCSEC / 2
    ax.imshow(np.arcsinh(img / (0.05 * scale)), origin="lower", cmap="magma", extent=[half, -half, -half, half])
    for r, ls in [(0.5, "-"), (1.0, "--")]:
        ax.add_patch(Circle((0, 0), r, fill=False, color="cyan", ls=ls, lw=1))
        ax.text(r * 0.71, r * 0.71, f'{r}"', color="cyan", fontsize=7)
    ax.set_xlabel(r"$\Delta\alpha^*$ [arcsec]", fontsize=8); ax.set_ylabel(r"$\Delta\delta$ [arcsec]", fontsize=8)
    ax.tick_params(labelsize=7)


def orbit_panel(ax, o):
    ax.set_title("Photocentre orbit (Campbell elements)", fontsize=10)
    a0, e = o["semi_major_axis"], o["eccentricity"] or 0.0
    w, W, i = (np.radians(o[k] or 0.0) for k in ("arg_periastron", "pos_ascending_node", "inclination"))
    A = a0 * (np.cos(w) * np.cos(W) - np.sin(w) * np.sin(W) * np.cos(i))
    B = a0 * (np.cos(w) * np.sin(W) + np.sin(w) * np.cos(W) * np.cos(i))
    F = -a0 * (np.sin(w) * np.cos(W) + np.cos(w) * np.sin(W) * np.cos(i))
    G = -a0 * (np.sin(w) * np.sin(W) - np.cos(w) * np.cos(W) * np.cos(i))
    E = np.linspace(0, 2 * np.pi, 400)
    X, Y = np.cos(E) - e, np.sqrt(1 - e ** 2) * np.sin(E)
    ra, de = B * X + G * Y, A * X + F * Y
    ax.plot(ra, de, color="tab:blue", lw=1.5)
    ax.plot(ra[0], de[0], "o", color="tab:red", ms=5, label="periastron")
    ax.plot(0, 0, "+", color="k", ms=8, label="barycentre")
    lim = 1.15 * max(np.abs(ra).max(), np.abs(de).max(), 1e-3)
    ax.set_xlim(lim, -lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xlabel(r"$\Delta\alpha^*$ [mas]", fontsize=8); ax.set_ylabel(r"$\Delta\delta$ [mas]", fontsize=8)
    ax.tick_params(labelsize=7); ax.legend(fontsize=7, loc="upper right")
    txt = (f"P = {o['period']:.1f} d\ne = {e:.2f}\n$a_0$ = {a0:.3f} mas\ni = {o['inclination'] or float('nan'):.0f}°\n"
           f"$\\varpi$ = {o['parallax']:.3f} mas")
    ax.text(0.02, 0.02, txt, transform=ax.transAxes, fontsize=7, va="bottom",
            bbox=dict(boxstyle="round", fc="white", alpha=0.8))


def photometry_panel(ax, raw, g):
    ax.set_title("Epoch photometry (G / BP / RP)", fontsize=10)
    t = None
    if raw is not None:
        try:
            t = parse_single_table(io.BytesIO(raw)).to_table().to_pandas()
        except Exception:
            t = None
    if t is None or not len(t):
        ax.text(0.5, 0.55, "No DR4 epoch photometry", ha="center", va="center", fontsize=11, color="0.4",
                transform=ax.transAxes)
        ax.text(0.5, 0.35, f"G = {g['phot_g_mean_mag']:.2f}   BP-RP = {g['bp_rp'] if g['bp_rp'] is not None else float('nan'):.2f}",
                ha="center", va="center", fontsize=9, transform=ax.transAxes)
        ax.set_xticks([]); ax.set_yticks([])
        return
    for band, col, off in [("g", "k", 0.0), ("bp", "tab:blue", 0.3), ("rp", "tab:red", -0.3)]:
        tt, m = pd.to_numeric(t[f"{band}_obs_time"], errors="coerce"), pd.to_numeric(t[f"{band}_mag"], errors="coerce")
        ok = np.isfinite(tt) & np.isfinite(m)
        if ok.sum():
            ax.plot(tt[ok], m[ok] - np.median(m[ok]) + off, ".", ms=3, color=col,
                    label=f"{band.upper()} (median {np.median(m[ok]):.2f}){'' if off == 0 else f' {off:+.1f}'}")
    ax.invert_yaxis()
    ax.set_xlabel("BJD - 2455197.5 [d]", fontsize=8); ax.set_ylabel(r"$\Delta$mag (offset)", fontsize=8)
    ax.tick_params(labelsize=7); ax.legend(fontsize=6, loc="lower right")


def render(sid, o, g, flags):
    out = PANELS / f"{sid}.png"
    if out.exists():
        return "cached"
    res = fetch(sid, "RESIDUAL_IMAGE") if flags.get("has_residual_image") in (True, "true", "True", 1) else None
    phot = fetch(sid, "EPOCH_PHOTOMETRY") if flags.get("has_epoch_photometry") in (True, "true", "True", 1) else None
    with RENDER_LOCK:
        fig = Figure(figsize=(10.24, 3.84), dpi=100)
        axes = fig.subplots(1, 3)
        residual_panel(axes[0], res)
        orbit_panel(axes[1], o)
        photometry_panel(axes[2], phot, g)
        fig.suptitle(f"Gaia DR4 source_id {sid}", fontsize=9, y=0.995)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        tmp = out.with_suffix(".tmp.png")
        fig.savefig(tmp, dpi=100)
    tmp.rename(out)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--split", choices=["train", "eval"])
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    PANELS.mkdir(exist_ok=True)
    db = duckdb.connect(str(SNAP / "gaia_dr4_mirror.duckdb"), read_only=True)
    cases = pd.read_parquet(BUILD / "cases.parquet")
    cases = cases[cases.split == a.split] if a.split else cases
    cases = cases[: a.limit]
    orb = {r["source_id"]: r for r in db.sql("SELECT * FROM orbital_solutions").df().to_dict("records")}
    gs = {r["source_id"]: r for r in db.sql("SELECT * FROM gaia_source").df().to_dict("records")}
    fl = {r["source_id"]: r for r in db.sql("SELECT * FROM all_source_flags").df().to_dict("records")}
    t0, status = time.time(), {}
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(render, s, orb[s], gs[s], fl.get(s, {})): s for s in cases.source_id}
        for n, f in enumerate(as_completed(futs), 1):
            try:
                status[futs[f]] = f.result()
            except Exception as e:
                status[futs[f]] = f"FAILED {e}"
                print("FAILED", futs[f], e, flush=True)
            if n % 100 == 0:
                print(f"{n}/{len(futs)} panels {time.time() - t0:.0f}s", flush=True)
    bad = [s for s, v in status.items() if v.startswith("FAILED")]
    print(f"rendered {len(status) - len(bad)}/{len(status)}; failed {len(bad)} (rerun to retry)")


if __name__ == "__main__":
    main()
