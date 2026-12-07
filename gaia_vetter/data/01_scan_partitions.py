"""Scan every DR4 CDN sky partition for candidate negatives (resumable).

For each region/sector partition we read the small NssTwoBodyOrbit file in full, then
range-read only the needed columns of SpuriousSignal and VariClassifierResult and keep
rows for sources that have an *astrometric* orbit (semi_major_axis not null). Output per
partition: build/scan/<partition>.parquet with orbit summary + spurious + vari class.

  python gaia_vetter/data/01_scan_partitions.py [--workers 10] [--every 1]
"""
import argparse
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "harbor_build"))
from remote import Remote, get  # noqa: E402  (range-request reader written earlier)

CDN = "https://cdn.gea.esac.esa.int/Gaia/gdr4/"
OUT = Path(__file__).resolve().parents[1] / "build" / "scan"
NSS_COLS = ["source_id", "solution_type", "ra", "dec", "period", "eccentricity", "semi_major_axis",
            "parallax", "significance"]


def size_of(rel):
    return int(get(CDN + rel, headers={"Range": "bytes=0-0"}).headers["Content-Range"].split("/")[1])


def columns(rel, cols, ids):
    t = pq.ParquetFile(Remote(rel, size_of(rel))).read(columns=cols)
    return t.filter(pc.is_in(t["source_id"], value_set=ids))


def scan(rel):
    name = rel.split("/")[-1].removeprefix("NssTwoBodyOrbit_").removesuffix(".parquet")
    out = OUT / f"{name}.parquet"
    if out.exists():
        return name, "cached"
    nss = pq.read_table(io.BytesIO(get(CDN + "Non-single_stars/NssTwoBodyOrbit/" + rel).content), columns=NSS_COLS)
    nss = nss.filter(pc.is_valid(nss["semi_major_axis"]))
    ids = pa.array(sorted(set(nss["source_id"].to_pylist())), pa.int64())
    if len(ids) == 0:
        pq.write_table(nss.append_column("partition", pa.array([], pa.string())), out)
        return name, 0
    sp = columns("SpuriousSignal/" + rel.replace("NssTwoBodyOrbit", "SpuriousSignal"),
                 ["source_id", "astro_scanangle_ampl3_over_error", "phot_g_scanangle_ampl2_over_error"], ids)
    va = columns("Variability/VariClassifierResult/" + rel.replace("NssTwoBodyOrbit", "VariClassifierResult"),
                 ["source_id", "classifier_best_class_name"], ids)
    import duckdb
    con = duckdb.connect()
    con.register("nss", nss); con.register("sp", sp); con.register("va", va)
    t = con.execute("""SELECT n.*, s.astro_scanangle_ampl3_over_error AS sa3, s.phot_g_scanangle_ampl2_over_error AS ph2,
                              v.classifier_best_class_name AS vclass, ? AS partition
                       FROM nss n LEFT JOIN sp s USING (source_id) LEFT JOIN va v USING (source_id)""", [name]).to_arrow_table()
    tmp = out.with_suffix(".tmp")
    pq.write_table(t, tmp)
    tmp.rename(out)
    return name, t.num_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--every", type=int, default=1, help="scan every Nth partition")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rels = [l.split()[0].removeprefix("./") for l in
            get(CDN + "Non-single_stars/NssTwoBodyOrbit/_data_file_sizes.txt").text.splitlines() if ".parquet" in l]
    rels = rels[:: a.every]
    t0, done, failed = time.time(), 0, []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(scan, r): r for r in rels}
        for f in as_completed(futs):
            done += 1
            try:
                f.result()
            except Exception as e:  # retried on the next run
                failed.append(futs[f])
                print("FAILED", futs[f], type(e).__name__, str(e)[:120], flush=True)
            if done % 50 == 0:
                print(f"{done}/{len(rels)} partitions, {time.time() - t0:.0f}s, {len(failed)} failed", flush=True)
    print(f"done {done}, failed {len(failed)}")


if __name__ == "__main__":
    main()
