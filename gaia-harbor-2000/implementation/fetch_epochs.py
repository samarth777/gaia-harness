import io, json, os, pathlib
from concurrent.futures import ThreadPoolExecutor
import requests, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
root="https://cdn.gea.esac.esa.int/Gaia/gdr4/Golden_sample/EpochAstrometryGoldenSample/"
class Remote(io.RawIOBase):
    def __init__(self,url,n):
        self.url,self.n,self.pos=url,n,0
        self.s=requests.Session()
        self.cache={}
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=(0,self.pos,self.n)[whence]+offset
        return self.pos
    def read(self,n=-1):
        start=self.pos
        stop=min(self.n,self.pos+n if n>=0 else self.n)
        if start>=stop:return b''
        if stop-start>60_000_000:raise ValueError(('oversize range',stop-start))
        self.pos=stop
        if (start,stop) in self.cache:return self.cache[start,stop]
        with self.s.get(self.url,headers={'Range':f'bytes={start}-{stop-1}','Accept-Encoding':'identity'},stream=True,timeout=20) as r:
            if r.status_code!=206 or r.headers.get('Content-Range','').split('/')[0]!=f'bytes {start}-{stop-1}':raise ValueError((r.status_code,r.headers.get('Content-Range'),start,stop))
            buf=r.content
        assert len(buf)==stop-start
        self.cache[start,stop]=buf
        return buf
import hashlib,math,numpy as np
cache=pathlib.Path(os.environ.get('GAIA_BUILD_CACHE','/tmp/gaia-rl-cache'))
cache.mkdir(parents=True,exist_ok=True)
lines=requests.get(root+'_data_file_sizes.txt',timeout=30).text.splitlines()
cols=['source_id','transit_id','obs_time_tcb','obs_time_bary_corr','centroid_pos_al','centroid_pos_error_al','scan_pos_angle','parallax_factor_al','used_by_agis_al']
def collect(j):
 path,n=lines[(2*j+1)*len(lines)//16].split()
 url=root+path[2:]; f=Remote(url,int(n));pf=pq.ParquetFile(f)
 rg=next(i for i in reversed(range(pf.num_row_groups)) if pf.metadata.row_group(i).num_rows>=20000)
 table=pf.read_row_group(rg,columns=cols)
 ids=table['source_id'].to_numpy()
 chosen=sorted(set(ids)-{min(ids),max(ids)},key=lambda x:hashlib.sha256(str(x).encode()).digest())[:240]
 table=table.filter(pc.is_in(table['source_id'],value_set=pa.array(chosen)))
 systems={}
 for r in table.to_pylist():
  a=np.asarray(r['centroid_pos_al'],float); e=np.asarray(r['centroid_pos_error_al'],float)
  t=np.asarray(r['obs_time_tcb'],float); ang=np.deg2rad(np.asarray(r['scan_pos_angle'],float))
  ok=np.asarray(r['used_by_agis_al'])==True
  mask=ok&np.isfinite(a+e+t+ang)&(e>0)
  if not mask.any() or not np.isfinite(r['parallax_factor_al']): continue
  w=1/e[mask]**2
  av=lambda x:float(np.average(x[mask],weights=w))
  obs=[55197+(av(t)+r['obs_time_bary_corr'])/86400e9,av(a),float(1/np.sqrt(sum(w))),av(np.sin(ang)),av(np.cos(ang)),r['parallax_factor_al']]
  if np.isfinite(obs).all():systems.setdefault(str(r['source_id']),[]).append([round(v,10) for v in obs])
 systems={s:sorted(obs) for s,obs in systems.items() if len(obs)>=40}
 (cache/f'epochs-{j}.json').write_text(json.dumps(dict(url=url,row_group=rg,systems=systems)))
 print(j,len(systems),flush=True)
with ThreadPoolExecutor(3) as pool:list(pool.map(collect,range(8)))
