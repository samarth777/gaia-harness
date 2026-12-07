"""v2 class selection (~600 stars) with negatives matched to positives on (log P, log f(M), log parallax, G, BP-RP).

Two physical regimes, each holding several classes so the mass function alone cannot decide:
  BH-like   (ESA bh_two_body_orbit, all 126 candidates, orbit taken from the BH table itself)
            confidence 1                                   -> DORMANT_BH
            confidence 2                                   -> ABSTAIN
            refuted: eclipsing / luminous companion        -> STELLAR_BINARY_IMPOSTOR
            refuted: scan angle / no signal / bad bootstrap
                     / implausible eccentricity            -> SPURIOUS_ARTIFACT
            refuted: inconsistent with RV / in literature  -> ABSTAIN (evidence is not in the data)
  planet-like
            gaia_exoplanet_candidates, no ESA comment      -> EXOPLANET_CANDIDATE   (N_EXO)
            ESA comment SB2/SB2?/SIB/DIB                   -> STELLAR_BINARY_IMPOSTOR
            NSS orbit + (vari ECL or ipd_frac_multi_peak>5)-> STELLAR_BINARY_IMPOSTOR (NN-matched to EXO)
            NSS orbit + scan-angle amplitude >= 10         -> SPURIOUS_ARTIFACT       (NN-matched to EXO)
The precomputed flags define these labels but are NOT shown to the agent in v2; the agent gets raw epoch data.
Output: build/v2/cases.parquet
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
BUILD = HERE / "build"
OUT = BUILD / "v2"
spec = importlib.util.spec_from_file_location("v1sel", Path(__file__).with_name("02_select_freeze.py"))
v1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v1)

N_EXO, N_IMP, N_SPUR = 180, 120, 120
REFUTED = {"eclipsing": "STELLAR_BINARY_IMPOSTOR", "luminous companion": "STELLAR_BINARY_IMPOSTOR",
           "too large scan angle signal": "SPURIOUS_ARTIFACT", "no astrometric signal": "SPURIOUS_ARTIFACT",
           "bad bootstrap": "SPURIOUS_ARTIFACT", "implausibly large eccentricity": "SPURIOUS_ARTIFACT",
           "inconsistent with RV": "ABSTAIN", "refuted in literature": "ABSTAIN"}


IMP_POOL_SAMPLE = 3000  # impostor pool is ~15k; photometry is looked up for a fixed random subsample


def features(df):
    return np.column_stack([np.log10(df.period), np.log10(df.mf), np.log10(df.parallax),
                            df.phot_g_mean_mag, df.bp_rp])


def nn_match(targets, pool, n):
    """Greedy nearest-neighbour matching without replacement in standardised feature space."""
    if len(pool) == 0:
        return pool
    ft, fp = features(targets), features(pool)
    mu, sd = ft.mean(0), ft.std(0) + 1e-9
    ft, fp = (ft - mu) / sd, (fp - mu) / sd
    order = np.random.default_rng(5).permutation(len(ft))
    taken = np.zeros(len(fp), bool)
    picks = []
    for k in np.resize(order, n):
        d = np.linalg.norm(fp - ft[k], axis=1)
        d[taken] = np.inf
        j = int(np.argmin(d))
        if not np.isfinite(d[j]):
            break
        taken[j] = True
        picks.append(j)
    return pool.iloc[picks]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    import duckdb
    scan = duckdb.sql(f"SELECT * FROM read_parquet('{BUILD}/scan/*.parquet')").df()
    scan["pref"] = scan.solution_type.map({s: i for i, s in enumerate(v1.ASTRO_PREF)}).fillna(99)
    scan = scan[scan.parallax > 0].sort_values(["source_id", "pref"]).drop_duplicates("source_id")
    scan["mf"] = (scan.semi_major_axis / scan.parallax) ** 3 / (scan.period / 365.25) ** 2
    scan["l"] = v1.galactic_l(scan.ra.values, scan.dec.values)
    print("scanned astrometric sources:", len(scan), "partitions:", scan.partition.nunique(), flush=True)

    bh = pd.read_parquet(BUILD / "bh_two_body_orbit.parquet")
    exo = pd.read_parquet(BUILD / "gaia_exoplanet_candidates.parquet")
    reserved = set(bh.source_id) | set(exo.source_id)

    # --- BH-like regime: every ESA BH candidate with a usable astrometric orbit in the BH table.
    b = bh[(bh.semi_major_axis > 0) & (bh.parallax > 0) & (bh.period > 0)].copy()
    b["verdict"] = np.select([b.confidence_level == 1, b.confidence_level == 2],
                             ["DORMANT_BH", "ABSTAIN"], default=b.refute_reason.map(REFUTED).fillna("ABSTAIN"))
    b["rule"] = "bh_two_body_orbit confidence=" + b.confidence_level.astype(str) + \
        np.where(b.refute_reason.fillna("") != "", " refute_reason=" + b.refute_reason.fillna(""), "")
    b["orbit_source"] = "bh_table"
    b["mf"] = (b.semi_major_axis / b.parallax) ** 3 / (b.period / 365.25) ** 2
    b["l"] = v1.galactic_l(b.ra.values, b.dec.values)

    # --- planet-like regime.
    spur_mask = (scan.sa3 >= 10) | (scan.ph2 >= 10)
    ecl_mask = scan.vclass.fillna("") == "ECL"
    rest = scan[~spur_mask & ~ecl_mask & ~scan.source_id.isin(reserved)]
    probe = rest[(rest.source_id.values.astype(np.uint64) * np.uint64(2654435761) % np.uint64(1000)) < 9]
    exo_ok = exo[exo.comments.fillna("") == ""]
    exo_pool = scan[scan.source_id.isin(exo_ok.source_id)]
    ipd = v1.incremental_lookup("ipd_lookup", "gaia_source", "source_id,ipd_frac_multi_peak,ruwe",
                                set(probe.source_id) | set(scan[ecl_mask].source_id) | set(exo_pool.source_id)).to_pandas()
    multi = set(ipd[ipd.ipd_frac_multi_peak > 5].source_id)
    imp_mask = (ecl_mask | scan.source_id.isin(multi)) & ~spur_mask
    exo_pool = exo_pool[~exo_pool.source_id.isin(set(scan[spur_mask | imp_mask].source_id))]
    # Planet hosts are drawn from the brightness range the artefact pool covers (artefacts are mostly G>13), so G
    # and colour do not separate the classes; negatives are then nearest-neighbour matched to these hosts.
    spur_ids = set(scan[spur_mask & ~scan.source_id.isin(reserved)].source_id)
    phot = v1.incremental_lookup("phot_lookup", "gaia_source", "source_id,phot_g_mean_mag,bp_rp",
                                 set(exo_pool.source_id) | spur_ids, batch=300).to_pandas().drop_duplicates("source_id")
    g_spur = phot[phot.source_id.isin(spur_ids)].phot_g_mean_mag
    lo, hi = g_spur.quantile(0.10), g_spur.quantile(0.90)
    exo_pool = exo_pool.merge(phot, on="source_id").query("@lo <= phot_g_mean_mag <= @hi").drop(
        columns=["phot_g_mean_mag", "bp_rp"])
    exo_take = exo_pool.sample(n=min(N_EXO, len(exo_pool)), random_state=11).assign(
        verdict="EXOPLANET_CANDIDATE", rule="gaia_exoplanet_candidates (no ESA comment)")
    sb2 = scan[scan.source_id.isin(exo[exo.comments.isin(v1.IMPOSTOR_COMMENTS)].source_id)].assign(
        verdict="STELLAR_BINARY_IMPOSTOR", rule="gaia_exoplanet_candidates comment SB2/SIB/DIB")
    imp_pool = scan[imp_mask & ~scan.source_id.isin(reserved)]
    imp_pool = imp_pool.sample(n=min(IMP_POOL_SAMPLE, len(imp_pool)), random_state=13)
    spur_pool = scan[spur_mask & ~scan.source_id.isin(reserved)]
    # Brightness/colour differ strongly between artefact, impostor and planet-host populations, so match on them too.
    phot = v1.incremental_lookup("phot_lookup", "gaia_source", "source_id,phot_g_mean_mag,bp_rp",
                                 set(imp_pool.source_id) | set(spur_pool.source_id) | set(exo_take.source_id),
                                 batch=300).to_pandas().drop_duplicates("source_id")
    add = lambda d: d.merge(phot, on="source_id", how="inner").dropna(subset=["phot_g_mean_mag", "bp_rp"])
    exo_take, imp_pool, spur_pool = add(exo_take), add(imp_pool), add(spur_pool)
    imp_take = nn_match(exo_take, imp_pool, N_IMP).assign(verdict="STELLAR_BINARY_IMPOSTOR")
    imp_take["rule"] = np.where(imp_take.vclass.fillna("") == "ECL", "vari ECL", "ipd_frac_multi_peak>5")
    spur_take = nn_match(exo_take, spur_pool, N_SPUR).assign(verdict="SPURIOUS_ARTIFACT",
                                                             rule="scan-angle amplitude >= 10")
    planet = pd.concat([exo_take, sb2, imp_take, spur_take], ignore_index=True).assign(orbit_source="nss")

    cols = ["source_id", "verdict", "rule", "orbit_source", "solution_type", "period", "mf", "parallax", "l"]
    b["solution_type"] = "BH_TABLE"
    cases = pd.concat([b[cols], planet[cols]], ignore_index=True).drop_duplicates("source_id")
    cases["regime"] = np.where(cases.orbit_source == "bh_table", "bh_like", "planet_like")
    cases["split"] = np.where(cases.l < 180, "train", "eval")
    cases.to_parquet(OUT / "cases.parquet", index=False)

    def q(df, v):
        x = df[df.verdict == v]
        return {k: [round(float(np.quantile(np.log10(x[k]), p)), 2) for p in (0.1, 0.5, 0.9)] for k in ("period", "mf", "parallax")} if len(x) else {}
    report = {"pools": {"exo": len(exo_pool), "impostor": len(imp_pool), "spurious": len(spur_pool)},
              "counts": cases.groupby(["regime", "split", "verdict"]).size().rename("n").reset_index().to_dict("records"),
              "log10_quantiles_planet_like": {v: q(planet, v) for v in planet.verdict.unique()}}
    (OUT / "select_report.json").write_text(json.dumps(report, indent=1, default=int))
    print(cases.groupby(["regime", "verdict", "split"]).size().to_string())
    print(json.dumps(report["log10_quantiles_planet_like"], indent=1))


if __name__ == "__main__":
    main()
