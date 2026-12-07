"""Fetch everything v2 needs for build/v2/cases.parquet (cached, resumable, parallel).

- gaia_source rows and NSS orbit rows via TAP id lookups (BH-table orbits come from the BH table)
- DataLink per star: EPOCH_ASTROMETRY, EPOCH_PHOTOMETRY, RESIDUAL_IMAGE  -> build/datalink/
- neighbours within 5" via batched TAP cone searches                   -> build/v2/neighbours.parquet

  python -I gaia_vetter/data/v2_02_fetch.py [--workers 10]
"""
import argparse
import importlib.util
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parents[1]
BUILD = HERE / "build"
V2 = BUILD / "v2"


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


v1 = load("v1sel", "02_select_freeze.py")
rp = load("rp", "03_render_panels.py")
rp.PRODUCTS["EPOCH_ASTROMETRY"] = ("xml", {"FORMAT": "votable", "VALID_DATA": "false"})

GAIA_SOURCE = ("source_id,ra,dec,parallax,parallax_error,pmra,pmdec,phot_g_mean_mag,bp_rp,ruwe,"
               "astrometric_excess_noise,teff,logg,mh,distance_gspphot")
CONE_ARCSEC, CONE_BATCH = 5.0, 10


def cached_lookup(name, table, cols, ids, extra=""):
    """Incremental: only ids not already in build/v2/<name>.parquet are queried."""
    path = V2 / f"{name}.parquet"
    have = pd.read_parquet(path) if path.exists() else None
    todo = sorted(set(map(int, ids)) - (set(have.source_id) if have is not None else set()))
    if todo:
        new = v1.lookup(table, cols, todo, extra)
        if new is not None and new.num_rows:
            new = new.to_pandas()
            have = new if have is None else pd.concat([have, new], ignore_index=True)
            have.to_parquet(path, index=False)
    return have


def cones(targets):
    """targets: DataFrame source_id, ra, dec. Returns neighbour rows (excluding the target itself)."""
    path = V2 / "neighbours.parquet"
    done_path = V2 / "neighbours.done.json"
    done = set(json.loads(done_path.read_text())) if done_path.exists() else set()
    parts = [pd.read_parquet(path)] if path.exists() else []
    todo = targets[~targets.source_id.isin(done)]
    batches = [todo.iloc[i:i + CONE_BATCH] for i in range(0, len(todo), CONE_BATCH)]
    r = CONE_ARCSEC / 3600

    def one(b):
        circles = " OR ".join(f"1=CONTAINS(POINT(ra,dec), CIRCLE({x.ra:.8f},{x.dec:.8f},{r:.10f}))" for x in b.itertuples())
        t = v1.tap(f"SELECT source_id, ra, dec, phot_g_mean_mag, bp_rp FROM gaiadr4.gaia_source WHERE {circles}").to_pandas()
        rows = []
        for x in b.itertuples():
            dra = (t.ra - x.ra) * np.cos(np.radians(x.dec))
            sep = np.hypot(dra, t.dec - x.dec) * 3600
            m = (sep <= CONE_ARCSEC) & (t.source_id != x.source_id)
            rows.append(pd.DataFrame({"target_id": x.source_id, "neighbour_id": t.source_id[m], "sep_arcsec": sep[m],
                                      "phot_g_mean_mag": t.phot_g_mean_mag[m], "bp_rp": t.bp_rp[m]}))
        return b.source_id.tolist(), pd.concat(rows) if rows else pd.DataFrame()

    t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        for n, (ids, df) in enumerate(ex.map(one, batches), 1):
            parts.append(df)
            done |= set(ids)
            if n % 5 == 0 or n == len(batches):
                pd.concat(parts).to_parquet(path, index=False)
                done_path.write_text(json.dumps(sorted(map(int, done))))
                print(f"  cones {n}/{len(batches)} {time.time() - t0:.0f}s", flush=True)
    return pd.concat(parts) if parts else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    rp.CACHE.mkdir(parents=True, exist_ok=True)
    cases = pd.read_parquet(V2 / "cases.parquet")
    ids = cases.source_id.tolist()
    gs = cached_lookup("gaia_source", "gaia_source", GAIA_SOURCE, ids)
    planet = cases[cases.orbit_source == "nss"]
    orb = cached_lookup("nss_orbits", "nss_two_body_orbit", v1.ORBIT + ",solution_type", planet.source_id,
                        "AND semi_major_axis IS NOT NULL")
    print("gaia_source rows", len(gs), "nss orbit rows", len(orb), flush=True)

    t0, failed = time.time(), []
    jobs = [(s, k) for k in ("EPOCH_ASTROMETRY", "EPOCH_PHOTOMETRY", "RESIDUAL_IMAGE") for s in ids]
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(rp.fetch, s, k): (s, k) for s, k in jobs}
        for n, f in enumerate(as_completed(futs), 1):
            try:
                f.result()
            except Exception as e:
                failed.append(futs[f])
                print("FAILED", futs[f], str(e)[:100], flush=True)
            if n % 100 == 0:
                print(f"datalink {n}/{len(jobs)} {time.time() - t0:.0f}s failed={len(failed)}", flush=True)
    nb = cones(gs[["source_id", "ra", "dec"]])
    print(f"done: datalink failed {len(failed)}; neighbours rows {len(nb)}")


if __name__ == "__main__":
    main()
