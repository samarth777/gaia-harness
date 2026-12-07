"""Select the four classes and freeze a label-blinded DuckDB mirror.

Inputs: build/scan/*.parquet (01_scan_partitions.py), ESA performance-verification tables
(BhTwoBodyOrbit, GaiaExoplanetCandidates) and NssVimFl from the CDN, and TAP id lookups.

Label rules (one row per source; priority BH > EXO > SPURIOUS > IMPOSTOR):
  DORMANT_BH               bh_two_body_orbit confidence_level == 1 (all 26)
  EXOPLANET_CANDIDATE      gaia_exoplanet_candidates row with empty comments and an astrometric
                           NSS orbit; dropped if it trips a spurious or impostor rule
  SPURIOUS_ARTIFACT        astrometric NSS orbit AND (astro_scanangle_ampl3_over_error >= 10
                           OR phot_g_scanangle_ampl2_over_error >= 10 OR source in nss_vim_fl)
  STELLAR_BINARY_IMPOSTOR  astrometric NSS orbit AND (vari classifier ECL OR ipd_frac_multi_peak > 5)
                           plus exoplanet-table rows ESA commented SB2/SB2?/SIB/DIB
Negatives are drawn to match the EXO+BH (log P, log mass function) distribution, so the orbit-only
physics cannot separate them; the flags have to be checked. Split: l < 180 train, l >= 180 eval (balanced subsample).
"""
import io
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import requests

HERE = Path(__file__).resolve().parents[1]
BUILD = HERE / "build"
SNAP = HERE / "snapshot"
sys.path.insert(0, str(HERE.parent / "harbor_build"))
from remote import get  # noqa: E402

CDN = "https://cdn.gea.esac.esa.int/Gaia/gdr4/"
TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
RNG = np.random.default_rng(20261206)
TARGET = {"train": {"EXOPLANET_CANDIDATE": 800, "STELLAR_BINARY_IMPOSTOR": 800, "SPURIOUS_ARTIFACT": 600},
          "eval": {"EXOPLANET_CANDIDATE": 110, "STELLAR_BINARY_IMPOSTOR": 110, "SPURIOUS_ARTIFACT": 110}}
ASTRO_PREF = ["Orbital", "AstroSpectroSB1", "OrbitalAlternative", "OrbitalPoorlyConstrained", "VIMO", "AstroSpectroSB2"]
IMPOSTOR_COMMENTS = {"SB2", "SB2?", "SIB", "DIB"}

# Agent-visible columns. Pipeline/provenance metadata (solution_type, subtype, flags, bit_index,
# solution_id, original_solution_types, *_origin, healpix_id, astrometric_params ...) is never copied.
GAIA_SOURCE = ("source_id,ra,dec,l,b,ref_epoch,parallax,parallax_error,pmra,pmdec,phot_g_mean_mag,bp_rp,"
               "ruwe,astrometric_excess_noise,ipd_frac_multi_peak,ipd_frac_odd_win,ipd_gof_harmonic_amplitude,"
               "teff,logg,mh,distance_gspphot")
ORBIT = ("source_id,period,period_error,eccentricity,eccentricity_error,semi_major_axis,semi_major_axis_error,"
         "inclination,inclination_error,arg_periastron,pos_ascending_node,t_periastron,parallax,parallax_error,"
         "gof,significance")
SPURIOUS = ("source_id,astro_scanangle_ampl3_over_error,astro_scanangle_ampl5_over_error,astro_scanangle_red_chi2,"
            "phot_g_scanangle_ampl2_over_error,phot_g_scanangle_ampl4_over_error,phot_g_scanangle_red_chi2,phot_g_freq_fap")
FLAGS = ("source_id,has_residual_image,has_epoch_photometry,has_epoch_astrometry,phot_variable_flag,"
         "phot_variable_best_class,non_single_star")
VARI = "source_id,classifier_best_class_name,classifier_best_class_prob"
VARI_DEDUP = """SELECT source_id,
       CASE WHEN bool_or(classifier_best_class_name = 'ECL') THEN 'ECL'
            ELSE arg_max(classifier_best_class_name, classifier_best_class_prob) END AS classifier_best_class_name,
       max(classifier_best_class_prob) AS classifier_best_class_prob
FROM {src} GROUP BY source_id"""


def tap(query, retries=5):
    for attempt in range(retries):
        try:
            r = requests.post(TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query},
                              timeout=300)
            if r.ok and not r.content.lstrip().startswith(b"<"):
                return pacsv.read_csv(io.BytesIO(r.content), convert_options=pacsv.ConvertOptions(
                    column_types={"source_id": pa.int64()}, strings_can_be_null=True))
            err = r.text[:300]
        except requests.RequestException as e:
            err = str(e)
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"TAP failed: {err}\n{query[:200]}")


def lookup(table, cols, ids, extra="", batch=300):
    ids = sorted({int(i) for i in ids})
    chunks = [ids[i:i + batch] for i in range(0, len(ids), batch)]
    q = lambda c: f"SELECT {cols} FROM gaiadr4.{table} WHERE source_id IN ({','.join(map(str, c))}) {extra}"
    t0, parts = time.time(), []
    with ThreadPoolExecutor(4) as ex:
        for n, t in enumerate(ex.map(lambda c: tap(q(c)), chunks), 1):
            if t.num_rows:
                parts.append(t)
            if n % 20 == 0 or n == len(chunks):
                print(f"  {table}: {n}/{len(chunks)} batches, {time.time() - t0:.0f}s", flush=True)
    return pa.concat_tables(parts, promote_options="permissive") if parts else None


def incremental_lookup(name, table, cols, ids, batch=1000):
    """Cached id lookup that only queries ids not already in build/<name>.parquet."""
    path = BUILD / f"{name}.parquet"
    have = pq.read_table(path) if path.exists() else None
    known = set(have.column("source_id").to_pylist()) if have is not None else set()
    # Ids that TAP returned no row for are remembered too, so they are not re-queried.
    miss_path = BUILD / f"{name}.missing.json"
    missing = set(json.loads(miss_path.read_text())) if miss_path.exists() else set()
    todo = set(map(int, ids)) - known - missing
    if todo:
        print(f"{name}: looking up {len(todo)} new ids", flush=True)
        new = lookup(table, cols, todo, batch=batch)
        if new is not None:
            have = new if have is None else pa.concat_tables([have, new.cast(have.schema)])
            pq.write_table(have, path)
        got = set(new.column("source_id").to_pylist()) if new is not None else set()
        miss_path.write_text(json.dumps(sorted(missing | (todo - got))))
    return have


def cached(name, fn):
    path = BUILD / f"{name}.parquet"
    if not path.exists():
        pq.write_table(fn(), path)
    return pq.read_table(path)


def vim_ids():
    rels = [l.split()[0].removeprefix("./") for l in
            get(CDN + "Non-single_stars/NssVimFl/_data_file_sizes.txt").text.splitlines() if ".parquet" in l]
    with ThreadPoolExecutor(16) as ex:
        parts = list(ex.map(lambda r: pq.read_table(io.BytesIO(get(CDN + "Non-single_stars/NssVimFl/" + r).content),
                                                     columns=["source_id"]), rels))
    return pa.concat_tables(parts)


def galactic_l(ra, dec):
    # IAU J2000 -> Galactic rotation; avoids an astropy dependency for millions of rows.
    ra, dec = np.radians(ra), np.radians(dec)
    R = np.array([[-0.0548755604, -0.8734370902, -0.4838350155],
                  [0.4941094279, -0.4448296300, 0.7469822445],
                  [-0.8676661490, -0.1980763734, 0.4559837762]])
    v = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    g = R @ v
    return np.degrees(np.arctan2(g[1], g[0])) % 360


def matched_sample(pool, target_bins, n):
    """Draw n rows from pool so its (log P, log mass-function) histogram follows target_bins."""
    if len(pool) <= n:
        return pool
    w = target_bins.get_weights(pool)
    w = w / w.sum()
    idx = RNG.choice(len(pool), size=n, replace=False, p=w)
    return pool.iloc[np.sort(idx)]


class Bins:
    def __init__(self, ref):
        self.p = np.quantile(np.log10(ref["period"]), np.linspace(0, 1, 9))
        self.a = np.quantile(np.log10(ref["mf"]), np.linspace(0, 1, 9))
        h, _, _ = np.histogram2d(np.log10(ref["period"]), np.log10(ref["mf"]), [self.p, self.a])
        self.h = (h + 0.5) / (h + 0.5).sum()

    def get_weights(self, df):
        i = np.clip(np.searchsorted(self.p, np.log10(df["period"])) - 1, 0, len(self.p) - 2)
        j = np.clip(np.searchsorted(self.a, np.log10(df["mf"])) - 1, 0, len(self.a) - 2)
        inside = ((np.log10(df["period"]) >= self.p[0]) & (np.log10(df["period"]) <= self.p[-1]) &
                  (np.log10(df["mf"]) >= self.a[0]) & (np.log10(df["mf"]) <= self.a[-1]))
        counts = df.groupby([i, j]).size()
        dens = np.array([counts[(a, b)] for a, b in zip(i, j)], float)
        return np.where(inside, self.h[i, j] / dens, 0.0) + 1e-12


def main():
    BUILD.mkdir(exist_ok=True)
    SNAP.mkdir(exist_ok=True)
    con = duckdb.connect()
    scan = con.sql(f"SELECT * FROM read_parquet('{BUILD}/scan/*.parquet')").df()
    print("astrometric NSS rows scanned:", len(scan), "partitions:", scan.partition.nunique(), flush=True)
    # One orbit row per source: preferred astrometric solution family.
    scan["pref"] = scan.solution_type.map({s: i for i, s in enumerate(ASTRO_PREF)}).fillna(99)
    scan = scan[scan.parallax > 0].sort_values(["source_id", "pref"]).drop_duplicates("source_id")
    scan["l"] = galactic_l(scan.ra.values, scan.dec.values)
    scan["split"] = np.where(scan.l < 180, "train", "eval")
    scan["mf"] = (scan.semi_major_axis / scan.parallax) ** 3 / (scan.period / 365.25) ** 2

    bh = cached("bh_two_body_orbit", lambda: pq.read_table(io.BytesIO(get(
        CDN + "Performance_verification/BhTwoBodyOrbit/data/BhTwoBodyOrbit.parquet").content))).to_pandas()
    exo = cached("gaia_exoplanet_candidates", lambda: pq.read_table(io.BytesIO(get(
        CDN + "Performance_verification/GaiaExoplanetCandidates/data/GaiaExoplanetCandidates.parquet").content))).to_pandas()
    vim = set(cached("nss_vim_fl_ids", vim_ids).column("source_id").to_pylist())
    reserved = set(bh.source_id) | set(exo.source_id)  # never used as generic negatives

    bh1 = scan[scan.source_id.isin(bh[bh.confidence_level == 1].source_id)].assign(verdict="DORMANT_BH", rule="bh_two_body_orbit.confidence_level=1")
    missing_bh = set(bh[bh.confidence_level == 1].source_id) - set(bh1.source_id)
    # BHs whose only NSS rows are spectroscopic: take the orbit from ESA's BH table instead.
    bh_fill = bh[bh.source_id.isin(missing_bh) & (bh.semi_major_axis > 0)].copy()
    bh_fill["solution_type"] = "BH_TABLE"
    bh_fill["l"] = galactic_l(bh_fill.ra.values, bh_fill.dec.values)
    bh_fill["split"] = np.where(bh_fill.l < 180, "train", "eval")
    bh1 = pd_concat([bh1, bh_fill[["source_id", "solution_type", "ra", "dec", "period", "eccentricity",
                                   "semi_major_axis", "parallax", "significance", "l", "split"]]
                     .assign(mf=lambda d: (d.semi_major_axis / d.parallax) ** 3 / (d.period / 365.25) ** 2)
                     .assign(verdict="DORMANT_BH", rule="bh_two_body_orbit.confidence_level=1 (orbit from BH table)")])
    exo_ok = exo[(exo.comments.fillna("") == "")]
    exo_pool = scan[scan.source_id.isin(exo_ok.source_id)]
    exo_imp = scan[scan.source_id.isin(exo[exo.comments.isin(IMPOSTOR_COMMENTS)].source_id)]

    spur_mask = (scan.sa3 >= 10) | (scan.ph2 >= 10) | scan.source_id.isin(vim)
    spur_pool = scan[spur_mask & ~scan.source_id.isin(reserved)]
    ecl_mask = scan.vclass.fillna("").str.startswith("ECL")

    # ipd_frac_multi_peak lives in gaia_source (586 GB): look it up by id for the ECL pool,
    # exoplanet candidates and a random sample of other astrometric orbits.
    rest = scan[~spur_mask & ~ecl_mask & ~scan.source_id.isin(reserved)]
    # Deterministic ~1% probe keyed on source_id, so cached lookups stay valid as the scan grows.
    probe = rest[(rest.source_id.values.astype(np.uint64) * np.uint64(2654435761) % np.uint64(1000)) < 9]
    ipd_ids = set(probe.source_id) | set(scan[ecl_mask].source_id) | set(exo_pool.source_id)
    ipd = incremental_lookup("ipd_lookup", "gaia_source", "source_id,ipd_frac_multi_peak,ruwe", ipd_ids).to_pandas()
    multi = set(ipd[ipd.ipd_frac_multi_peak > 5].source_id)
    imp_mask = (ecl_mask | scan.source_id.isin(multi)) & ~spur_mask
    imp_pool = scan[imp_mask & ~scan.source_id.isin(reserved)]

    # Self-consistent labels: an exoplanet candidate that trips a negative rule is dropped.
    exo_pool = exo_pool[~exo_pool.source_id.isin(set(spur_pool.source_id) | set(scan[imp_mask].source_id))]
    dropped_exo = int(scan.source_id.isin(exo_ok.source_id).sum() - len(exo_pool))
    ref = Bins(pd_concat([exo_pool, bh1]))

    chosen = [bh1]
    for split, targets in TARGET.items():
        for verdict, pool, rule in [
            ("EXOPLANET_CANDIDATE", exo_pool, "gaia_exoplanet_candidates (no ESA comment)"),
            ("SPURIOUS_ARTIFACT", spur_pool, None),
            ("STELLAR_BINARY_IMPOSTOR", imp_pool, None),
        ]:
            p = pool[pool.split == split]
            if verdict == "STELLAR_BINARY_IMPOSTOR":
                extra = exo_imp[exo_imp.split == split].assign(rule="gaia_exoplanet_candidates.comments in SB2/SIB/DIB")
                take = matched_sample(p, ref, targets[verdict] - len(extra))
                take = pd_concat([extra, take.assign(rule=None)])
            elif verdict == "EXOPLANET_CANDIDATE":
                take = p.sample(n=min(len(p), targets[verdict]), random_state=11).assign(rule=rule)
            else:
                take = matched_sample(p, ref, targets[verdict]).assign(rule=None)
            chosen.append(take.assign(verdict=verdict))
    cases = pd_concat(chosen).drop_duplicates("source_id")
    print(cases.groupby(["split", "verdict"]).size())

    ids = list(cases.source_id)
    gs = lookup("gaia_source", GAIA_SOURCE, ids)
    orb_all = lookup("nss_two_body_orbit", ORBIT + ",solution_type", ids, "AND semi_major_axis IS NOT NULL")
    sp = lookup("spurious_signal", SPURIOUS, ids)
    fl = lookup("all_source_flags", FLAGS, ids)
    va = lookup("vari_classifier_result", VARI, ids)
    con.register("cases", cases[["source_id", "solution_type"]])
    con.register("orb_all", orb_all)
    orb = con.sql(f"""SELECT {ORBIT.replace('source_id', 'o.source_id')} FROM orb_all o JOIN cases c
                      ON o.source_id = c.source_id AND o.solution_type = c.solution_type""").to_arrow_table()
    fill = bh[bh.source_id.isin(cases[cases.solution_type == "BH_TABLE"].source_id)][ORBIT.split(",")]
    if len(fill):
        orb = pa.concat_tables([orb, pa.Table.from_pandas(fill, preserve_index=False).cast(orb.schema)])
    vim_tab = pa.table({"source_id": pa.array(sorted(set(ids) & vim), pa.int64())})

    db_path = SNAP / "gaia_dr4_mirror.duckdb"
    db_path.unlink(missing_ok=True)
    db = duckdb.connect(str(db_path))
    for name, t in [("gaia_source", gs), ("orbital_solutions", orb), ("spurious_signal", sp),
                    ("all_source_flags", fl), ("vari_classifier_result", va), ("nss_vim_fl", vim_tab)]:
        db.register("t", t)
        # vari_classifier_result has one row per classifier; keep one row per source (ECL wins).
        db.execute(f"CREATE TABLE {name} AS " + (VARI_DEDUP.format(src="t") if name == "vari_classifier_result" else "SELECT * FROM t"))
        db.unregister("t")
    # Final consistency: every case has exactly one orbit row and a gaia_source row with parallax > 0.
    n = db.execute("SELECT count(*), count(DISTINCT source_id) FROM orbital_solutions").fetchone()
    assert n[0] == n[1], "duplicate orbit rows"
    keep = {r[0] for r in db.execute("""SELECT o.source_id FROM orbital_solutions o JOIN gaia_source g USING (source_id)
                                         WHERE o.parallax > 0 AND o.period > 0 AND o.semi_major_axis > 0""").fetchall()}
    db.close()
    cases = cases[cases.source_id.isin(keep)]
    cases[["source_id", "verdict", "split", "rule", "l"]].to_parquet(BUILD / "cases.parquet", index=False)
    report = {"scanned_rows": int(len(scan)), "missing_bh_without_astrometric_orbit": sorted(map(int, missing_bh)),
              "exo_dropped_for_tripping_negative_rules": dropped_exo,
              "pool_sizes": {"exo": int(len(exo_pool)), "spurious": int(len(spur_pool)), "impostor": int(len(imp_pool)),
                             "spurious_from_vim": int(spur_pool.source_id.isin(vim).sum())},
              "final": cases.groupby(["split", "verdict"]).size().rename("n").reset_index().to_dict("records")}
    (BUILD / "select_report.json").write_text(json.dumps(report, indent=1, default=int))
    print(json.dumps(report, indent=1, default=int))


def pd_concat(frames):
    import pandas as pd
    return pd.concat([f for f in frames if len(f)], ignore_index=True)


if __name__ == "__main__":
    main()
