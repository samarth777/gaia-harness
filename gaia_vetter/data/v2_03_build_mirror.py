"""Build the v2 agent-visible mirror (gaia_workbench/mirror.duckdb) plus tasks/labels.

Agent-visible (all keyed by a salted hash of source_id; no coordinates, no precomputed verdict flags):
  gaia_source(source_id, parallax, parallax_error, pmra, pmdec, phot_g_mean_mag, bp_rp, ruwe,
              astrometric_excess_noise, teff, logg, mh, distance_gspphot)
  orbital_solutions(source_id, period, ..., parallax, gof, significance)          one row per star
  epoch_astrometry(source_id, transit, t_mjd_tcb, scan_angle_deg, al_mas, al_err_mas, parallax_factor_al, n_ccd)
  epoch_photometry(source_id, band, t_day, mag, flux_over_error)                 t_day = BJD - 2455197.5
  nearby_sources(source_id, sep_arcsec, delta_g, bp_rp)                          Gaia sources within 5"
Hidden: spurious_signal, vari_classifier_result, ipd_* flags, all_source_flags, nss_vim_fl, ESA tables.
"""
import hashlib
import io
import json
import secrets
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from astropy.io.votable import parse_single_table

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
BUILD, V2 = HERE / "build", HERE / "build" / "v2"
DL = BUILD / "datalink"
WORKBENCH = ROOT / "gaia_workbench"
ORBIT_COLS = ["period", "period_error", "eccentricity", "eccentricity_error", "semi_major_axis",
              "semi_major_axis_error", "inclination", "inclination_error", "arg_periastron", "pos_ascending_node",
              "t_periastron", "parallax", "parallax_error", "gof", "significance"]
GS_COLS = ["parallax", "parallax_error", "pmra", "pmdec", "phot_g_mean_mag", "bp_rp", "ruwe",
           "astrometric_excess_noise", "teff", "logg", "mh", "distance_gspphot"]
PROMPT = ("Vet Gaia DR4 orbital candidate source_id={sid}. The attached image shows the DR4 residual image, the "
          "along-scan astrometric residuals from a single-star fit, and the raw G/BP/RP epoch photometry. "
          "Work like an astronomer: query the local DR4 mirror (run_sql, or gaia_local inside run_python), test "
          "the competing explanations on the raw epoch data with astropy/numpy/scipy (scan-angle systematics, "
          "orbit stability, photometric variability at the orbital period, blending neighbours, companion mass "
          "and luminosity), and compute the astrometric mass function. Then call submit_verdict with one of "
          "DORMANT_BH, EXOPLANET_CANDIDATE, STELLAR_BINARY_IMPOSTOR, SPURIOUS_ARTIFACT, or ABSTAIN if the data "
          "cannot decide.")


def salt():
    p = V2 / "id_salt.txt"
    if not p.exists():
        p.write_text(secrets.token_hex(16))
    return p.read_text().strip()


def hid(sid, s):
    return int.from_bytes(hashlib.blake2b(f"{s}:{sid}".encode(), digest_size=8).digest(), "big") >> 2


def table(path):
    raw = path.read_bytes()
    return parse_single_table(io.BytesIO(raw)).to_table()


def astrometry_rows(sid):
    p = DL / f"{sid}_EPOCH_ASTROMETRY.xml"
    if not p.exists():
        return None
    t = table(p)
    rows = []
    for k, r in enumerate(t):
        arr = lambda c: np.ma.asarray(r[c], dtype=float).filled(np.nan).ravel()
        al, err, scan, tt = arr("centroid_pos_al"), arr("centroid_pos_error_al"), arr("scan_pos_angle"), arr("obs_time_tcb")
        used = arr("used_by_agis_al")
        n = min(map(len, (al, err, scan, tt, used)))
        al, err, scan, tt, used = al[:n], err[:n], scan[:n], tt[:n], used[:n]
        good = (used == 1) & np.isfinite(al + err + scan + tt) & (err > 0)
        if not good.any():
            continue
        w = 1 / err[good] ** 2
        th = np.radians(scan[good])
        rows.append(dict(transit=k,
                         t_mjd_tcb=55197 + (np.average(tt[good], weights=w) + float(r["obs_time_bary_corr"])) / 86400e9,
                         scan_angle_deg=float(np.degrees(np.arctan2(np.average(np.sin(th), weights=w),
                                                                    np.average(np.cos(th), weights=w))) % 360),
                         al_mas=float(np.average(al[good], weights=w)), al_err_mas=float(1 / np.sqrt(w.sum())),
                         parallax_factor_al=float(r["parallax_factor_al"]), n_ccd=int(good.sum())))
    return pd.DataFrame(rows) if len(rows) >= 15 else None


def photometry_rows(sid):
    p = DL / f"{sid}_EPOCH_PHOTOMETRY.xml"
    if not p.exists():
        return None
    t = table(p).to_pandas()
    out = []
    for band in ("g", "bp", "rp"):
        d = pd.DataFrame({"band": band.upper(), "t_day": pd.to_numeric(t[f"{band}_obs_time"], errors="coerce"),
                          "mag": pd.to_numeric(t[f"{band}_mag"], errors="coerce"),
                          "flux_over_error": pd.to_numeric(t[f"{band}_flux_over_error"], errors="coerce")})
        out.append(d.dropna(subset=["t_day", "mag"]))
    return pd.concat(out, ignore_index=True)


def main():
    s = salt()
    cases = pd.read_parquet(V2 / "cases.parquet")
    gs = pd.read_parquet(V2 / "gaia_source.parquet").drop_duplicates("source_id").set_index("source_id")
    nss = pd.read_parquet(V2 / "nss_orbits.parquet")
    bh = pd.read_parquet(BUILD / "bh_two_body_orbit.parquet").set_index("source_id")
    nb = pd.read_parquet(V2 / "neighbours.parquet") if (V2 / "neighbours.parquet").exists() else pd.DataFrame(
        columns=["target_id", "sep_arcsec", "phot_g_mean_mag", "bp_rp"])

    keep, orbits, ast, pho, srcs, near, dropped = [], [], [], [], [], [], {}
    for c in cases.itertuples():
        sid = int(c.source_id)
        if sid not in gs.index:
            dropped[sid] = "no gaia_source row"; continue
        if c.orbit_source == "bh_table":
            o = bh.loc[sid, ORBIT_COLS].to_dict()
        else:
            m = nss[(nss.source_id == sid) & (nss.solution_type == c.solution_type)]
            if not len(m):
                dropped[sid] = "no matching NSS row"; continue
            o = m.iloc[0][ORBIT_COLS].to_dict()
        if not (o["parallax"] > 0 and o["period"] > 0 and o["semi_major_axis"] > 0):
            dropped[sid] = "invalid orbit"; continue
        a = astrometry_rows(sid)
        if a is None:
            dropped[sid] = "no epoch astrometry"; continue
        h = hid(sid, s)
        orbits.append({"source_id": h, **o})
        ast.append(a.assign(source_id=h))
        p = photometry_rows(sid)
        if p is not None:
            pho.append(p.assign(source_id=h))
        g = gs.loc[sid]
        srcs.append({"source_id": h, **{k: g[k] for k in GS_COLS}})
        n = nb[nb.target_id == sid]
        near.append(pd.DataFrame({"source_id": h, "sep_arcsec": n.sep_arcsec.values,
                                  "delta_g": n.phot_g_mean_mag.values - g["phot_g_mean_mag"], "bp_rp": n.bp_rp.values}))
        keep.append((c, h, o))

    WORKBENCH.mkdir(exist_ok=True)
    db_path = WORKBENCH / "mirror.duckdb"
    db_path.unlink(missing_ok=True)
    db = duckdb.connect(str(db_path))
    frames = {"gaia_source": pd.DataFrame(srcs), "orbital_solutions": pd.DataFrame(orbits),
              "epoch_astrometry": pd.concat(ast, ignore_index=True),
              "epoch_photometry": pd.concat(pho, ignore_index=True) if pho else pd.DataFrame(),
              "nearby_sources": pd.concat(near, ignore_index=True)}
    for name, df in frames.items():
        cols = ["source_id"] + [c for c in df.columns if c != "source_id"]
        db.register("df", df[cols])
        db.execute(f"CREATE TABLE {name} AS SELECT * FROM df ORDER BY source_id")
        db.unregister("df")
    db.close()

    order = np.random.default_rng(2).permutation(len(keep))  # task ids carry no class/regime order
    tasks, labels = [], []
    for k, i in enumerate(order):
        c, h, o = keep[i]
        tid = f"gaia_v2_{k:04d}"
        mf = (o["semi_major_axis"] / o["parallax"]) ** 3 / (o["period"] / 365.25) ** 2
        tasks.append({"task_id": tid, "source_id": h, "split": c.split,
                      "image_path": f"gaia_vetter/panels_v2/{h}.png", "prompt": PROMPT.format(sid=h)})
        labels.append({"task_id": tid, "source_id": h, "gaia_source_id": int(c.source_id),
                       "ground_truth_verdict": c.verdict, "regime": c.regime,
                       "expected_mass_function_msun": None if c.verdict == "SPURIOUS_ARTIFACT" else float(mf),
                       "require_mass_calculation": c.verdict in ("DORMANT_BH", "EXOPLANET_CANDIDATE", "ABSTAIN"),
                       "label_source": c.rule})
    tasks.sort(key=lambda t: t["task_id"])
    labels.sort(key=lambda t: t["task_id"])
    for name, rows in [("tasks_v2.jsonl", tasks), ("labels_v2.jsonl", labels)]:
        (HERE / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = pd.DataFrame(labels).merge(pd.DataFrame(tasks)[["task_id", "split"]]).groupby(
        ["regime", "ground_truth_verdict", "split"]).size()
    print(summary.to_string())
    print(f"{len(tasks)} tasks; dropped {len(dropped)}:", pd.Series(dropped).value_counts().to_dict())
    (V2 / "build_report.json").write_text(json.dumps({"dropped": {str(k): v for k, v in dropped.items()}}, indent=1))


if __name__ == "__main__":
    main()
