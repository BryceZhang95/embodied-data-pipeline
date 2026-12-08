"""Real video reads; optional official LeRobot 0.5 loader, never downloads."""
import argparse,json,os
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root');g=p.add_mutually_exclusive_group();g.add_argument('--official',action='store_true');g.add_argument('--official-raw',action='store_true');p.add_argument('--samples',type=int,default=8);a=p.parse_args()
os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_DATASETS_OFFLINE']='1'
if a.official or a.official_raw:
    # Keep official imports first to avoid mixed torch/Arrow loader ordering issues.
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    if a.official:
        from lerobot_compat import load_dataset
        ds=load_dataset(a.root)
    else:ds=LeRobotDataset('local/standard55',root=Path(a.root),download_videos=False,video_backend='pyav')
else:
    from read_frame import StandardDataset
    ds=StandardDataset(a.root)
import numpy as np
rows=[]
for i in sorted(set(np.linspace(0,len(ds)-1,min(len(ds),a.samples),dtype=int))) if len(ds) else []:
    x=ds[int(i)];rows.append({'index':int(i),'state_shape':list(x['state_unified'].shape),'action_shape':list(x['action_unified'].shape),'images':{k:list(v.shape) for k,v in x.items() if k.startswith('observation.images.') and not k.endswith('.pts')},'task':x.get('task')})
print(json.dumps({'passed':True,'official':a.official or a.official_raw,'missing_subtask_adapter':a.official,'samples':rows},ensure_ascii=False))
if hasattr(ds,'close'):ds.close()
