from pathlib import Path
import requests,re,hashlib,json,io
from concurrent.futures import ThreadPoolExecutor
import pyarrow.parquet as pq
import os
cache=Path(os.environ.get('GAIA_BUILD_CACHE','/tmp/gaia-rl-cache'))
cache.mkdir(parents=True,exist_ok=True)
base='https://cdn.gea.esac.esa.int/Gaia/gdr4/'
def fetch(rel):
 p=cache/rel.split('/')[-1]
 if not p.exists():
  r=requests.get(base+rel,timeout=60);r.raise_for_status();p.write_bytes(r.content)
 return dict(file=p.name,url=base+rel,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def manifest(folder):
 return [x.split()[0].removeprefix('./') for x in requests.get(base+folder+'/_data_file_sizes.txt',timeout=20).text.splitlines() if '.parquet' in x]
folder='Non-single_stars/NssTwoBodyOrbit'
paths=manifest(folder)
# Sample across the whole published list, with no selection on candidate dispositions.
selected=[folder+'/'+paths[i*len(paths)//64] for i in range(64)]
for folder in ('Performance_verification/GaiaExoplanetCandidates','Performance_verification/BhTwoBodyOrbit'):
 selected.extend(folder+'/'+x for x in manifest(folder))
with ThreadPoolExecutor(6) as pool: rows=list(pool.map(fetch,selected))
(cache/'catalog.json').write_text(json.dumps(rows))
print('catalog files',len(rows))

name='NssOrbitalAlternativeValidationCriteriaK1A0'
fetch(f'Performance_verification/{name}/data/{name}.parquet')
