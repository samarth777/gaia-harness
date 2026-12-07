"""Render v2 raw-data panels (1024x384) to gaia_vetter/panels_v2/<anonymised id>.png.

Left    DR4 residual image (arcsinh, 0.5"/1.0" rings) or "not available"
Centre  along-scan residuals of a 5-parameter single-star fit vs time, coloured by scan angle (raw evidence only;
        no orbit model, no derived flags)
Right   raw G/BP/RP epoch photometry vs time
Titles use the anonymised id only.
"""
import importlib.util
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rp", Path(__file__).with_name("03_render_panels.py"))
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)
OUT = HERE / "panels_v2"
DB = HERE.parent / "gaia_workbench" / "mirror.duckdb"
LOCK = threading.Lock()


def residuals(ea):
    t, y, s = ea.t_mjd_tcb.values, ea.al_mas.values, ea.al_err_mas.values
    psi = np.radians(ea.scan_angle_deg.values)
    tau = (t - 57936.375) / 365.25
    A = np.column_stack([np.sin(psi), np.cos(psi), tau * np.sin(psi), tau * np.cos(psi), ea.parallax_factor_al.values])
    c = np.linalg.lstsq(A / s[:, None], y / s, rcond=None)[0]
    return t, y - A @ c, s, ea.scan_angle_deg.values


def render(hid, gaia_sid, ea, ph):
    out = OUT / f"{hid}.png"
    if out.exists():
        return "cached"
    res_path = rp.CACHE / f"{gaia_sid}_RESIDUAL_IMAGE.fits"
    res = res_path.read_bytes() if res_path.exists() else None
    with LOCK:
        fig = Figure(figsize=(10.24, 3.84), dpi=100)
        ax = fig.subplots(1, 3)
        rp.residual_panel(ax[0], res)
        t, r, s, psi = residuals(ea)
        ax[1].set_title("AL residuals, single-star fit", fontsize=10)
        sc = ax[1].scatter(t - 57936.375, r, c=psi, cmap="twilight", s=10, vmin=0, vmax=360, zorder=3)
        ax[1].errorbar(t - 57936.375, r, yerr=s, fmt="none", ecolor="0.7", lw=0.6, zorder=2)
        ax[1].axhline(0, color="0.5", lw=0.6)
        ax[1].set_xlabel("t - J2017.5 [d]", fontsize=8); ax[1].set_ylabel("AL residual [mas]", fontsize=8)
        ax[1].tick_params(labelsize=7)
        cb = fig.colorbar(sc, ax=ax[1], pad=0.01); cb.set_label("scan angle [deg]", fontsize=7); cb.ax.tick_params(labelsize=6)
        ax[2].set_title("Epoch photometry (G / BP / RP)", fontsize=10)
        if ph is None or not len(ph):
            ax[2].text(0.5, 0.5, "No DR4 epoch photometry", ha="center", va="center", color="0.4", transform=ax[2].transAxes)
            ax[2].set_xticks([]); ax[2].set_yticks([])
        else:
            for band, col, off in [("G", "k", 0.0), ("BP", "tab:blue", 0.3), ("RP", "tab:red", -0.3)]:
                d = ph[ph.band == band]
                if len(d):
                    ax[2].plot(d.t_day, d.mag - d.mag.median() + off, ".", ms=3, color=col, label=f"{band} {off:+.1f}" if off else band)
            ax[2].invert_yaxis(); ax[2].legend(fontsize=6, loc="lower right")
            ax[2].set_xlabel("BJD - 2455197.5 [d]", fontsize=8); ax[2].set_ylabel(r"$\Delta$mag (offset)", fontsize=8)
            ax[2].tick_params(labelsize=7)
        fig.suptitle(f"Gaia DR4 candidate {hid}", fontsize=9, y=0.995)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        tmp = out.with_suffix(".tmp.png")
        fig.savefig(tmp, dpi=100)
    tmp.rename(out)
    return "ok"


def main():
    OUT.mkdir(exist_ok=True)
    labels = {r["source_id"]: r["gaia_source_id"] for r in map(json.loads, open(HERE / "labels_v2.jsonl"))}
    db = duckdb.connect(str(DB), read_only=True)
    ea = db.sql("SELECT * FROM epoch_astrometry").df()
    ph = db.sql("SELECT * FROM epoch_photometry").df()
    ea_g, ph_g = dict(tuple(ea.groupby("source_id"))), dict(tuple(ph.groupby("source_id")))
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(lambda h: render(h, labels[h], ea_g[h], ph_g.get(h)), labels))
    print(pd.Series(res).value_counts().to_dict())


if __name__ == "__main__":
    main()
