"""Download an evenly spaced subset of DR4 NssTwoBodyOrbit shards and the matching NssMasses shards."""
import json, hashlib, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from remote import CDN, get, listing

N_SHARDS = int(sys.argv[1]) if len(sys.argv) > 1 else 120
cache = Path(__file__).parent / "cache" / "catalog"
cache.mkdir(parents=True, exist_ok=True)
nss = listing("Non-single_stars/NssTwoBodyOrbit")
masses = {p.split("/")[-1].replace("NssMasses", "X"): p for p, _ in listing("Non-single_stars/NssMasses")}
picked = [nss[i * len(nss) // N_SHARDS] for i in range(N_SHARDS)]


def fetch(rel):
    p = cache / rel.split("/")[-1]
    if not p.exists():
        p.write_bytes(get(CDN + rel).content)
    return {"file": p.name, "url": CDN + rel, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


jobs = []
for rel, _ in picked:
    jobs.append(rel)
    m = masses.get(rel.split("/")[-1].replace("NssTwoBodyOrbit", "X"))
    if m:
        jobs.append(m)
with ThreadPoolExecutor(8) as pool:
    rows = list(pool.map(fetch, jobs))
(cache / "manifest.json").write_text(json.dumps(rows, indent=1))
print(len(rows), "files")
