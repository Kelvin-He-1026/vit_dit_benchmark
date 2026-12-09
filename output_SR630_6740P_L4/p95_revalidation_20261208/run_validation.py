#!/usr/bin/env python3
"""Sustained p95 observations using the original, unchanged benchmark harness."""
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PYTHON = ROOT / 'ov_env/bin/python'
CASES = [
    dict(name='sdxl-turbo', model='stabilityai/sdxl-turbo', replicas=12,
         threads=8, rates=[299,306,332], warmup=600, requests=1500),
    dict(name='sprint-06b', model='Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers',
         replicas=8, threads=12, rates=[138,142,154], warmup=300, requests=700),
    dict(name='sprint-16b', model='Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers',
         replicas=4, threads=24, rates=[92,97,105], warmup=200, requests=500),
]
STATE = dict(status='starting', started_utc=datetime.now(timezone.utc).isoformat(),
             methodology='Original harness, explicit rates; model-based verdicts retained. '
             'FP16 weights, BF16 compute, batch 1, native resolution and steps. '
             'About 2 min unscored warmup and 5 min scored arrivals per level. '
             'Rates with rising backlog or failed stability checks are not sustainable capacity.',
             cases=CASES, runs=[], observations=[])


def write_state():
    tmp = OUT / 'status.tmp'
    tmp.write_text(json.dumps(STATE, indent=2, allow_nan=False))
    tmp.replace(OUT / 'status.json')
    fields = ['model','phase','seed','offered_rpm','p95_s','mean_s',
              'images_per_minute','estimated_capacity_rpm','verdict','reason',
              'resolved','ok','scored_arrival_span_s','first_half_p95_s',
              'second_half_p95_s','requests_csv']
    with (OUT / 'observations.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        writer.writeheader();writer.writerows(STATE['observations'])
    text=['Sustained OpenVINO p95 revalidation',
          'Status: '+STATE['status'], STATE['methodology'], '']
    for case in CASES:
        rows=[r for r in STATE['observations'] if r['model']==case['name']]
        text.append(case['name'])
        for r in rows:
            text.append(f"  {r['phase']} seed={r['seed']} offered={r['offered_rpm']:.3f}/min "
                        f"p95={r['p95_s']}s completed={r['images_per_minute']}/min "
                        f"{r['verdict']} {r['reason']}")
        passing=[r for r in rows if r['verdict']=='PASS']
        if passing:
            best=max(passing,key=lambda r:r['offered_rpm'])
            text.append(f"  Highest passing observation: {best['offered_rpm']:.3f}/min, "
                        f"p95={best['p95_s']}s (each observation has its own seed and finite window).")
        candidates=[r for r in rows if r['p95_s'] is not None and r['p95_s']<=30]
        if candidates:
            near=min(candidates,key=lambda r:abs(30-r['p95_s']))
            text.append(f"  Closest observed p95 below 30: {near['p95_s']}s at "
                        f"{near['offered_rpm']:.3f}/min; verdict={near['verdict']}. "
                        'A FAIL remains a FAIL even if observed p95 is below 30.')
        text.append('')
    (OUT / 'summary.txt').write_text('\n'.join(text)+'\n')


def pct(values):
    if not values:return None
    # Match the harness's infinity-tolerant, linearly interpolated p95.
    values=sorted(1e12 if math.isinf(x) else x for x in values if not math.isnan(x))
    if not values:return None
    rank=.95*(len(values)-1);lo=int(rank);hi=min(lo+1,len(values)-1)
    result=values[lo]+(rank-lo)*(values[hi]-values[lo])
    return None if result>=5e11 else round(result,4)


def number(token):
    try:value=float(token)
    except (ValueError,TypeError):return None
    return value if math.isfinite(value) else None


def run(case, phase, rates, seed=42):
    label=f"{case['name']}-{phase}-s{seed}"
    log=OUT/(label+'.log')
    if log.exists():
        raise RuntimeError(f'Refusing to overwrite {log}')
    env={**os.environ,'BENCH_OUTPUT_ROOT':str(OUT),'HF_HUB_OFFLINE':'1',
         'HF_DATASETS_OFFLINE':'1','PYTHONUNBUFFERED':'1'}
    cmd=[str(PYTHON),'-m','dit.server_dit_benchmark',
         '--backend','openvino','--ov-weights','fp16','--device','cpu',
         '--dtype','bfloat16','--model',case['model'],
         '--replicas',str(case['replicas']),'--threads',str(case['threads']),
         '--cpu-cores','0-95','--max-batch-size','1','--batch-timeout-ms','0',
         '--sla-s','30','--requests',str(case['requests']),
         '--warmup-requests',str(case['warmup']),'--calibrate','5',
         '--save-images','0','--seed',str(seed),
         '--sweep',','.join(f'{x:.4f}' for x in rates),
         '--run-code','ov-p95-revalidation']
    record=dict(model=case['name'],phase=phase,seed=seed,command=cmd,
                log=str(log),started_utc=datetime.now(timezone.utc).isoformat())
    STATE['runs'].append(record);STATE['current']=label
    STATE['status']='running';write_state()
    print(f'{record["started_utc"]} START {label} rates={rates}',flush=True)
    before=set((OUT/'server_dit_output').glob('*_requests.csv'))
    with log.open('w') as f:
        proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        record['pid']=proc.pid;write_state()
        code=proc.wait()
    record['returncode']=code
    record['finished_utc']=datetime.now(timezone.utc).isoformat()
    if code:
        write_state()
        raise RuntimeError(f'{label} exited {code}; see {log}')
    produced=set((OUT/'server_dit_output').glob('*_requests.csv'))-before
    if len(produced)!=1:raise RuntimeError(f'Expected one timings CSV, got {produced}')
    timings=produced.pop()
    groups={}
    for row in csv.DictReader(timings.open()):
        if row['measured']=='1':groups.setdefault(float(row['level_rpm']),[]).append(row)
    output=log.read_text()
    rows=[];rate=None
    for line in output.splitlines():
        m=re.match(r'->\s+([\d.]+) req/min',line)
        if m:rate=float(m[1])
        m=re.search(r'p50=\s*(\S+)\s+p95=\s*(\S+)\s+p99=\s*(\S+) s.*thr=(\S+) img/min\s+cap=(\S+)/min\s+(PASS|FAIL)\s+(.*)',line)
        if not m:continue
        raw=groups[min(groups,key=lambda x:abs(x-rate))]
        resolved=[r for r in raw if r['status'] in ('ok','dropped','error')]
        ok=[r for r in raw if r['status']=='ok']
        n=case['requests'];half=case['warmup']+n//2
        finite=number(m[2])
        row=dict(model=case['name'],phase=phase,seed=seed,offered_rpm=rate,
                 p95_s=pct([float(r['latency_s']) for r in resolved]) if resolved else finite,
                 mean_s=round(sum(float(r['latency_s']) for r in ok)/len(ok),4) if ok else None,
                 images_per_minute=number(m[4]),estimated_capacity_rpm=number(m[5]),
                 verdict=m[6],reason=m[7],resolved=len(resolved),ok=len(ok),
                 scored_arrival_span_s=round(max(float(r['scheduled_offset_s']) for r in raw if r['status']!='not_sent')-
                                             min(float(r['scheduled_offset_s']) for r in raw),4),
                 first_half_p95_s=pct([float(r['latency_s']) for r in resolved if int(r['index'])<half]),
                 second_half_p95_s=pct([float(r['latency_s']) for r in resolved if int(r['index'])>=half]),
                 requests_csv=str(timings))
        STATE['observations'].append(row);rows.append(row)
    write_state()
    print(f'{record["finished_utc"]} DONE {label}: '+str([(r['offered_rpm'],r['p95_s'],r['verdict']) for r in rows]),flush=True)
    if not rows:raise RuntimeError(f'No observations parsed from {log}')
    return rows


def main():
    # Same lock as all original DiT sweeps; never overlap another CPU sweep.
    with (ROOT/'.server_dit_sweep.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (OUT/'server_dit_output').mkdir(exist_ok=True)
        (OUT/'runner.pid').write_text(str(os.getpid())+'\n')
        write_state()
        try:
            for case in CASES:
                observations=run(case,'sustained',case['rates'])
                # Explicit-rate runs keep exploring even after a model-based FAIL.
                # At most two refinements seek an observed 25-30 s p95 bracket.
                for attempt in range(2):
                    below=[r for r in observations if r['p95_s'] is not None and r['p95_s']<30]
                    above=[r for r in observations if r['p95_s'] is None or r['p95_s']>=30]
                    if any(25<=r['p95_s']<30 for r in below):break
                    if below and above:
                        lo=max(below,key=lambda r:r['offered_rpm'])['offered_rpm']
                        hi=min((r['offered_rpm'] for r in above if r['offered_rpm']>lo),default=None)
                        if hi is None:break
                        rate=round(math.sqrt(lo*hi),3)
                    elif below:
                        rate=round(max(r['offered_rpm'] for r in below)*1.04,3)
                    elif above:
                        rate=round(min(r['offered_rpm'] for r in above)*.95,3)
                    else:break
                    observations.extend(run(case,f'refine{attempt+1}',[rate]))
                # A second seed tests the highest full-policy passing rate.
                # This confirms the reported sustainable point, not an overload target.
                passing=[r for r in observations if r['verdict']=='PASS']
                if passing:
                    best=max(passing,key=lambda r:r['offered_rpm'])
                    run(case,'repeat',[best['offered_rpm']],seed=43)
            STATE['status']='complete'
            STATE['finished_utc']=datetime.now(timezone.utc).isoformat()
            STATE.pop('current',None);write_state()
        except Exception as exc:
            STATE['status']='failed';STATE['error']=str(exc);write_state()
            raise

if __name__=='__main__':
    main()
