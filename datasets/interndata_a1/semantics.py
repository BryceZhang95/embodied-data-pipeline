"""Measure publisher actions against current/next observations without crossing episodes."""
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
ROOT=Path('/mnt/sfs/public/datasets/interndata-a1')
def inspect(robot):
    candidates=[]
    for p in (ROOT/'unpacked').glob('*/'+robot+'/*/EXTRACTED.json'):
        for rel in json.loads(p.read_text())['roots']:
            src=p.parent/rel
            info=json.loads((src/'meta/info.json').read_bytes())
            candidates.append((info['total_frames'],src,info))
    n,src,info=min(candidates)
    stats={}
    for name in info['features']:
        if not name.startswith('actions.'):continue
        key=name.split('.',1)[1]
        if not key.endswith(('joint.position','gripper.position','armbase_pose')):continue
        stats[key]=dict(same_row=0,next_row=0,moving=0,next_on_moving=0,comparisons=0)
    cols=['episode_index','frame_index']+[p+k for k in stats for p in ('states.','actions.')]
    previous=None
    for f in sorted((src/'data').rglob('*.parquet')):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=32768,columns=cols):
            x={k:np.asarray(batch[k].to_pylist()) for k in cols}
            if previous is not None:x={k:np.concatenate((previous[k],v)) for k,v in x.items()}
            previous={k:v[-1:] for k,v in x.items()}
            same=(np.diff(x['episode_index'])==0)&(np.diff(x['frame_index'])==1)
            for k,out in stats.items():
                s=x['states.'+k].reshape(len(same)+1,-1)
                a=x['actions.'+k].reshape(s.shape)[:-1]
                moved=(s[1:]!=s[:-1]).any(axis=1)&same
                eq=(a==s[1:]).all(axis=1)
                out['comparisons']+=int(sum(same));out['same_row']+=int(sum((a==s[:-1]).all(axis=1)&same))
                out['next_row']+=int(sum(eq&same));out['moving']+=int(sum(moved));out['next_on_moving']+=int(sum(eq&moved))
    assert all(d['comparisons']==n-info['total_episodes'] for d in stats.values())
    return dict(unit=src.name,episodes=info['total_episodes'],frames=n,groups=stats)
if __name__=='__main__':
    out=ROOT/'control/source-semantics'
    out.mkdir(exist_ok=True)
    for r in ('franka','split_aloha','lift2','genie1'):
        res=inspect(r)
        (out/(r+'.json')).write_text(json.dumps(res))
