"""Extract CCD-level epoch astrometry from DR4 Golden Sample files for Orbital sources and no-NSS controls.

Only the columns the tasks need are range-read from each 300 MB Parquet file."""
import json, random, re, hashlib
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow as pa, pyarrow.compute as pc
from concurrent.futures import ThreadPoolExecutor
from remote import CDN, Remote, listing, get

HERE = Path(__file__).parent
COLS = ["source_id", "transit_id", "obs_time_tcb", "obs_time_bary_corr", "scan_pos_angle",
        "parallax_factor_al", "centroid_pos_al", "centroid_pos_error_al", "used_by_agis_al", "g_mag"]
REGIONS = ["('000', '001')", "('31222', '001')", "('5322', '001')", "('901111', '001')"]

nss = pd.read_parquet(HERE / "cache/nss_all.parquet", columns=["source_id", "solution_type"])
orbital = set(nss[nss.solution_type == "Orbital"].source_id)
any_nss = set(nss.source_id)
probe = json.load(open(HERE / "cache/golden_ids_probe.json"))
acc = {p.split("/")[-1]: (p, n) for p, n in listing("Non-single_stars/NssAccelerationAstro")}
out_dir = HERE / "cache/epochs"; out_dir.mkdir(exist_ok=True)
manifest = []

for reg in REGIONS:
    files = probe[reg]
    p, n, ids = max(files, key=lambda f: len(set(f[2]) & orbital))
    r = re.search(r"region=([^/]+)/sector_(\d+)", p).groups()
    # Exclude acceleration solutions in the same region from the controls.
    accel = set()
    for name, (ap, an) in acc.items():
        if f"region={r[0]}/sector_{r[1]}/" in ap:
            accel |= set(pq.read_table(pa.BufferReader(get(CDN + ap).content), columns=["source_id"])["source_id"].to_pylist())
    ids = set(ids)
    pos = sorted(ids & orbital)
    neg = sorted(ids - any_nss - accel)
    random.Random(reg).shuffle(neg)
    keep = set(pos) | set(neg[:500])
    print(reg, p.split("/")[-1], "orbital", len(pos), "controls", len(neg), "accel excluded", len(ids & accel), flush=True)
    t = pq.ParquetFile(Remote(p, n, block=8_000_000)).read(columns=COLS)
    t = t.filter(pc.is_in(t["source_id"], value_set=pa.array(sorted(keep), pa.int64())))
    rows = []
    for rec in t.to_pylist():
        k = len(rec["centroid_pos_al"])
        for c in range(k):
            rows.append(dict(source_id=rec["source_id"], transit_id=rec["transit_id"], ccd=c,
                             obs_time_tcb=rec["obs_time_tcb"][c], obs_time_bary_corr=rec["obs_time_bary_corr"],
                             scan_pos_angle=rec["scan_pos_angle"][c], parallax_factor_al=rec["parallax_factor_al"],
                             centroid_pos_al=rec["centroid_pos_al"][c], centroid_pos_error_al=rec["centroid_pos_error_al"][c],
                             used_by_agis_al=rec["used_by_agis_al"][c], g_mag=rec["g_mag"]))
    df = pd.DataFrame(rows)
    f = out_dir / (p.split("/")[-1])
    df.to_parquet(f)
    manifest.append(dict(file=f.name, url=CDN + p, sha256_local=hashlib.sha256(f.read_bytes()).hexdigest(),
                         orbital=len(pos), controls=min(500, len(neg))))
(out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
