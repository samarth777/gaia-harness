"""Freeze public DR4 tables for a label-blinded, source-level pilot."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import hashlib
import json

import duckdb
import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parent / "snapshot"
TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
CDN = "https://cdn.gea.esac.esa.int/Gaia/gdr4/Performance_verification/"
FIELDS = {
    "gaia_source": "source_id,ra,dec,l,ref_epoch,parallax,parallax_error,phot_g_mean_mag,bp_rp,ruwe,ipd_frac_multi_peak",
    "orbital_solutions": "source_id,solution_type,period,eccentricity,semi_major_axis,inclination,arg_periastron,pos_ascending_node,semi_amplitude_primary,semi_amplitude_secondary,gof",
    "spurious_signal": "source_id,astro_scanangle_ampl3_over_error,phot_g_scanangle_ampl2_over_error",
    "all_source_flags": "source_id,has_residual_image,has_epoch_photometry,has_epoch_astrometry,phot_variable_flag,non_single_star",
    "vari_classifier_result": "source_id,classifier_best_class_name",
}
def response(url, **params):
    r = requests.get(url, params=params, timeout=120)
    r.raise_for_status()
    return r.content

def main():
    ROOT.mkdir(exist_ok=True)
    labels = {}
    provenance = {}
    for name in ("BhTwoBodyOrbit", "GaiaExoplanetCandidates"):
        url = f"{CDN}{name}/data/{name}.parquet"
        raw = response(url)
        provenance[url] = hashlib.sha256(raw).hexdigest()
        for row in pq.read_table(BytesIO(raw)).to_pylist():
            cls = None
            if name == "BhTwoBodyOrbit" and row["confidence_level"] == 1:
                cls = "DORMANT_BH"
            if name == "GaiaExoplanetCandidates":
                cls = {"SB2":"STELLAR_BINARY_IMPOSTOR","SPURIOUS":"SPURIOUS_ARTIFACT"}.get(row["comments"])
                if row["gaia_confirmed_id"]:
                    cls = "EXOPLANET_CANDIDATE"
            if cls:
                labels[row["source_id"]] = cls
    ids = ",".join(map(str,sorted(labels)))
    def fetch(item):
        alias,fields = item
        table = "nss_two_body_orbit" if alias=="orbital_solutions" else alias
        query = f"SELECT {fields} FROM gaiadr4.{table} WHERE source_id IN ({ids})"
        raw = response(TAP, REQUEST="doQuery",LANG="ADQL",FORMAT="csv",QUERY=query)
        result = csv.read_csv(BytesIO(raw),convert_options=csv.ConvertOptions(column_types={"source_id":pa.int64()}))
        if result.column_names != fields.split(","):
            raise ValueError(f"Unexpected {table} response: {raw[:300]!r}")
        pq.write_table(result, ROOT/(alias+".parquet"))
        return alias,{"query":query,"sha256":hashlib.sha256(raw).hexdigest(),"rows":len(result)}
    with ThreadPoolExecutor(4) as pool:
        provenance.update(dict(pool.map(fetch,FIELDS.items())))
    db = duckdb.connect(str(ROOT/"gaia_dr4_mirror.duckdb"))
    for table in FIELDS:
        db.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM read_parquet(?)",[str(ROOT/(table+".parquet"))])
    db.close()
    rows=pq.read_table(ROOT/"gaia_source.parquet").to_pylist()
    cases=[dict(source_id=r["source_id"],verdict=labels[r["source_id"]],split="train" if r["l"]<180 else "eval") for r in rows]
    assert len(cases)==len({c["source_id"] for c in cases})
    pq.write_table(pa.Table.from_pylist(cases),ROOT/"labels.parquet")
    (ROOT/"provenance.json").write_text(json.dumps(provenance,indent=2))
    print(f"Frozen {len(cases)} cases; {len(labels)-len(cases)} missing main-source rows.")
if __name__=="__main__":main()
