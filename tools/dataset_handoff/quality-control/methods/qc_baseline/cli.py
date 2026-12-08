"""Read-only corpus scanner; one bad unit never hides the remaining units."""
import argparse,hashlib,json,os,time,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from .baseline import inspect,merge,METRICS
from .reader import metadata,read_episodes

def atomic(p,value):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def discover(inp):
    roots=[]
    for folder,dirs,_ in os.walk(inp):
        dirs[:]=sorted(d for d in dirs if not d.startswith('.'))
        root=Path(folder)
        if 'meta' in dirs and 'data' in dirs and (root/'meta/info.json').is_file():
            roots.append(root);dirs[:]=[]
    return sorted(roots)
def scan(root,out,cfg,signature):
    import pyarrow as pa
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    unit=hashlib.sha256(str(root).encode()).hexdigest()[:16];folder=out/'datasets'/unit;folder.mkdir(parents=True,exist_ok=True)
    info,rows=metadata(root);result=dict(dataset=str(root),name=root.name,id=unit,episodes=len(rows),complete=False,rows=0,errors=[],candidate_episodes={m:0 for m in METRICS},candidate_intervals={m:0 for m in METRICS},no_eligible_groups=0,physical_time_episodes=0,signature=signature)
    tmp=folder/'episodes.jsonl.tmp'
    with tmp.open('w') as f:
        for row,columns in read_episodes(root,rows):
            ep=int(row['episode_index'])
            try:
                if columns is None:raise ValueError('Missing episode data')
                n=len(columns['episode_index']);assert n==int(row['length']),'Episode length mismatch'
                assert np.array_equal(columns['frame_index'],np.arange(n)),'Noncontiguous frame_index'
                assert np.isfinite(info['fps']) and info['fps']>0,'Invalid FPS'
                for key in ['state_unified','mask_state']:
                    if key in columns:assert np.asarray(columns[key]).shape==(n,55),f'Invalid {key} shape'
                b=inspect(columns,info,cfg)
                record=dict(dataset=str(root),episode_index=ep,frames=n,status='checked' if b['groups'] else 'not_checked',baseline=b)
                result['rows']+=n;result['no_eligible_groups']+=not b['groups'];result['physical_time_episodes']+=b['physical']
                for method in METRICS:
                    events=[e for g in b['groups'] for e in g['metrics'][method]['events']['1.0']]
                    result['candidate_episodes'][method]+=bool(events);result['candidate_intervals'][method]+=len(merge(events))
            except Exception as e:
                record=dict(dataset=str(root),episode_index=ep,status='error',error=str(e));result['errors'].append(record)
            f.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(folder/'episodes.jsonl');result['complete']=not result['errors'];atomic(folder/'summary.json',result);return result
def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    inp=a.input.resolve();out=a.output.resolve();assert not out.is_relative_to(inp) and not inp.is_relative_to(out),'Input and output must be disjoint'
    if out.exists() and any(out.iterdir()):raise SystemExit('Choose a new empty output directory; experiment results are immutable')
    cfg=json.loads(a.config.read_text());assert 1.0 in cfg['sensitivity_multipliers']
    roots=discover(inp)
    assert roots,'No converted datasets found'
    code={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')};signature=hashlib.sha256(json.dumps(dict(config=cfg,code=code),sort_keys=True).encode()).hexdigest()
    atomic(out/'run.json',dict(input=str(inp),configuration=cfg,code_hashes=code,signature=signature,workers=a.workers,started=time.time(),decision='review_candidates_only',ldlj_included=False))
    t=time.monotonic();results=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures={pool.submit(scan,r,out,cfg,signature):r for r in roots}
        for f in as_completed(futures):
            try:r=f.result()
            except Exception as e:r=dict(dataset=str(futures[f]),complete=False,error=str(e),traceback=traceback.format_exc())
            results.append(r);print(json.dumps({k:r[k] for k in ['dataset','complete']+(['error'] if 'error' in r else ['episodes'])}),flush=True)
            atomic(out/'progress.json',dict(planned=len(roots),finished=len(results),failed=sum(not r['complete'] for r in results),seconds=time.monotonic()-t))
    atomic(out/'summary.json',dict(datasets=len(roots),complete=sum(r['complete'] for r in results),failed=sum(not r['complete'] for r in results),episodes=sum(r.get('episodes',0) for r in results),seconds=time.monotonic()-t,results=results))
    if any(not r['complete'] for r in results):raise SystemExit(1)
if __name__=='__main__':main()
