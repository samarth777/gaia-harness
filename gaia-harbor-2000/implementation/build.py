"""Build self-contained Harbor task folders from cached ESA data."""
import hashlib
import json
import math
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from prompts import PROMPTS
from reference import interpret
from tools_gaia import TOOLS, measure

ROOT=Path(__file__).resolve().parent.parent
SRC=ROOT/"implementation"
CACHE=Path(os.environ.get("GAIA_BUILD_CACHE","/tmp/gaia-rl-cache"))
ESA="https://cdn.gea.esac.esa.int/Gaia/gdr4/"
VALID="NssOrbitalAlternativeValidationCriteriaK1A0"
def hashed(text):return hashlib.sha256(str(text).encode()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,data):p.write_text(json.dumps(data,allow_nan=False,separators=(",",":"))+"\n")
def link(src,p):
    if p.exists():return
    try:os.link(src,p)
    except OSError:shutil.copyfile(src,p)

def catalog():
    index=read(CACHE/"catalog.json")
    fits=defaultdict(dict); refs={}
    columns=['source_id','solution_type','period','period_error','semi_major_axis','parallax','inclination','arg_periastron','eccentricity','semi_amplitude_primary','semi_amplitude_secondary']
    for f in index:
        if not f['file'].startswith('NssTwoBodyOrbit'):continue
        for r in pq.ParquetFile(CACHE/f['file']).read(columns=columns).to_pylist():
            sid=str(r['source_id']);fits[sid][r['solution_type']]=r;refs[sid]=f['url']
    return fits,refs

def numbers(row, keys):
    return all(isinstance(row.get(k),(float,int)) and math.isfinite(row[k]) for k in keys)
def positive(row,keys):return numbers(row,keys) and all(row[k]>0 for k in keys)

def prepare():
    fits,refs=catalog()
    valrows=pq.ParquetFile(CACHE/(VALID+'.parquet')).read(columns=['source_id','solution_type','scanangle_ampl_h3','scanangle_ampl_h3_error','semi_major_axis_h3','semi_major_axis_h3_error','m1_g_rp_eem']).to_pylist()
    val={str(r['source_id']):r for r in valrows if r['solution_type']=='OrbitalAlternative'}
    vu=ESA+'Performance_verification/'+VALID+'/data/'+VALID+'.parquet'
    exo=pq.ParquetFile(CACHE/'GaiaExoplanetCandidates.parquet').read(columns=['source_id','gaia_candidate_id']).to_pylist()
    cand={str(r['source_id']) for r in exo if 'ASOI' in r['gaia_candidate_id']}
    used=set()
    families={}
    def choose(family,items):
        picked=[]
        for sid,context,packet,urls in items:
            if sid in used:continue
            used.add(sid);picked.append((sid,context,packet,urls))
            if len(picked)==250:break
        if len(picked)!=250:raise RuntimeError((family,len(picked)))
        families[family]=picked
    order=sorted(fits,key=lambda s:(s not in cand,hashed(s)))
    def packets(family):
        for s in order:
            rows=fits[s];a=rows.get('Orbital',{});b=rows.get('OrbitalAlternative',{});rv=rows.get('SB1',{});v=val.get(s,{})
            urls=[refs[s]]
            if family=='dark-companion':
                if not positive(b,['period','parallax','semi_major_axis']) or not positive(v,['m1_g_rp_eem']):continue
                urls.append(vu)
                data={'measurements':{'period_days':b['period'],'parallax_mas':b['parallax'],'photocentre_semimajor_mas':b['semi_major_axis']},'stellar_context':{'host_mass_msun':v['m1_g_rp_eem']}}
            elif family=='alternative-fits':
                if not all(positive(x,['period','semi_major_axis']) for x in (a,b)):continue
                data={k:{'period_days':r['period'],'axis_mas':r['semi_major_axis']} for k,r in [('inspect_astrometry',a),('inspect_alternative',b)]}
            elif family=='orbit-agreement':
                if not all(positive(x,['period','period_error']) for x in (a,rv)):continue
                data={k:{'period_days':r['period'],'period_error_days':r['period_error']} for k,r in [('inspect_astrometry',a),('inspect_rv',rv)]}
            elif family=='double-lined':
                r=next((rows[k] for k in ('SB2','AstroSpectroSB2','EclipsingSpectroSB2') if k in rows),{})
                if not positive(r,['period','semi_amplitude_primary','semi_amplitude_secondary']) or not numbers(r,['eccentricity']) or not 0<=r['eccentricity']<1:continue
                data={'inspect_rv':{'k1_kms':r['semi_amplitude_primary'],'k2_kms':r['semi_amplitude_secondary'],'period_days':r['period'],'eccentricity':r['eccentricity']}}
            elif family=='rv-scheduling':
                if not positive(a,['period','semi_major_axis','parallax']) or not numbers(a,['inclination','eccentricity','arg_periastron']) or not 0<=a['eccentricity']<.9:continue
                rng=random.Random(int(s))
                data={'inspect_astrometry':{'period_days':a['period'],'axis_mas':a['semi_major_axis'],'parallax_mas':a['parallax'],'inclination_deg':a['inclination'],'eccentricity':a['eccentricity'],'omega_deg':a['arg_periastron']},
                      'visits_days_after_periastron':sorted(round(rng.uniform(.01,.99)*a['period'],6) for _ in range(8))}
            yield s,'Published Gaia DR4 catalog fit(s).',data,urls
    for family in ('double-lined','dark-companion','orbit-agreement','alternative-fits','rv-scheduling'):
        choose(family,packets(family))
    def scans():
        for s in sorted(val,key=hashed):
            v=val[s]
            if positive(v,['scanangle_ampl_h3_error','semi_major_axis_h3_error']) and numbers(v,['scanangle_ampl_h3','semi_major_axis_h3']):
                yield s,'Published K1A0 third-harmonic validation analysis.',{'inspect_scan_harmonic':{'amplitude_mas':v['scanangle_ampl_h3'],'standard_error_mas':v['scanangle_ampl_h3_error']},'inspect_orbital_signal':{'axis_mas':v['semi_major_axis_h3'],'standard_error_mas':v['semi_major_axis_h3_error']}},[vu]
    choose('scan-angle',scans())
    epochs=[]
    for p in sorted(CACHE.glob('epochs-*.json')):
        blob=read(p)
        epochs.extend((s,'AGIS-accepted, inverse-variance transit means; MJD TCB and mas.',{'transits':t},[blob['url']]) for s,t in blob['systems'].items())
    for family in ('period-search','transit-influence'):
        choose(family,sorted(epochs,key=lambda row:hashed(family+row[0])))
    return families

CONF='''schema_version = "1.4"
[metadata]
domain = "Gaia DR4 astrometry"
[agent]
user = "observer"
timeout_sec = 600
[verifier]
user = "root"
timeout_sec = 60
[environment]
cpus = 1
memory_mb = 1536
network_mode = "no-network"
[environment.healthcheck]
command = "test -S /run/gaia.sock"
'''
DOCKER='''FROM python:3.12-slim
RUN pip install --no-cache-dir numpy==2.5.5 scipy==1.18.1 astropy==8.0.3 && useradd -m -s /bin/bash observer && mkdir -p /work /opt/gaia /run/gaia-audit && chown observer:observer /work && chmod 700 /run/gaia-audit
COPY server.py tools_gaia.py science.py triage.py /opt/gaia/
COPY gaia /usr/local/bin/gaia
COPY packet.json /opt/gaia/packet.json
RUN chmod 600 /opt/gaia/packet.json && chmod 755 /usr/local/bin/gaia
ENV OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /work
ENTRYPOINT ["python","/opt/gaia/server.py","/opt/gaia/packet.json","/run/gaia.sock","/run/gaia-audit/events.jsonl"]
'''
def generate():
    families=prepare(); index=[]
    for family,items in families.items():
        for n,(sid,context,data,urls) in enumerate(items):
            name='gaia-'+hashed(sid)[:14]
            split='holdout' if n%10==9 else 'train'
            task=ROOT/'tasks'/name
            for d in ['environment','solution','tests']:(task/d).mkdir(parents=True,exist_ok=True)
            packet=dict(data,family=family,case=name,context=context)
            t=TOOLS[family]
            results={k:measure(packet,k) for k in t}
            values,decision=interpret(family,results)
            key=dict(values=values,decision=decision,tools=t[1:])
            write(task/'environment/packet.json',packet);write(task/'tests/key.json',key)
            for file in ['server.py','gaia','tools_gaia.py','science.py','triage.py']:link(SRC/file,task/'environment'/file)
            link(SRC/'reference.py',task/'solution/reference.py');link(SRC/'grade.py',task/'tests/grade.py')
            (task/'environment/Dockerfile').write_text(DOCKER)
            (task/'task.toml').write_text(CONF)
            (task/'instruction.md').write_text(f"""# Gaia observing case {name}

{PROMPTS[family]}

Use the local Gaia harness. Start with `gaia inspect_case` to see the available actions, then run `gaia OPERATION` for the evidence you need. Each reply contains a result and an episode-specific evidence_id. Write /work/answer.json as an object with results (the requested named numeric fields), decision (one of the choices above), and evidence (a list of IDs from the operations supplying the measurements). Report at least five significant figures. Use integer indices where requested.

Partial credit is awarded for correct quantities supported by cited operations. Full credit requires the correct decision, numerical results and both diagnostic operations. The thresholds in this task define the exercise's screening decision.
""")
            for filename,line in [('solution/solve.sh','exec python /solution/reference.py'),('tests/test.sh','exec python -I /tests/grade.py')]:
                target=task/filename;target.write_text('#!/bin/sh\nset -eu\n'+line+'\n');target.chmod(0o755)
            index.append(dict(task=name,source_id=sid,split=split,family=family,release='DR4',urls=urls))
        print(family,len(items),flush=True)
    (ROOT/'manifest.jsonl').write_text(''.join(json.dumps(i)+'\n' for i in index))
    for split in ('train','holdout'):
        write(ROOT/(split+'.json'),{'environment':{'type':'podman'},'datasets':[{'path':'tasks','task_names':[i['task'] for i in index if i['split']==split]}]})
if __name__=='__main__':generate()
