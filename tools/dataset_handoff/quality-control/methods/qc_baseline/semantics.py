"""Frozen clock and semantic helpers; no dependency on the old QC pipeline."""
import numpy as np

SLOTS = {'left_arm_joint': (0,7), 'right_arm_joint': (7,14),
         'left_eef': (14,21), 'right_eef': (21,28),
         'left_gripper': (28,29), 'right_gripper': (29,30),
         'left_hand': (30,36), 'right_hand': (36,42)}

def spans(valid, edge=None):
    """Half-open contiguous runs; never close a masked/time gap by concatenation."""
    start=None
    for i,ok in enumerate(valid):
        if start is not None and (not ok or (i and edge is not None and not edge[i-1])):
            yield start,i;start=None
        if ok and start is None:start=i
    if start is not None:yield start,len(valid)

def clock(columns, n, fps, config):
    # Only explicitly measured edges count as physical time. Published FPS is not that.
    if 'source_dt' in columns and 'mask_source_dt' in columns:
        dt=np.asarray(columns['source_dt'],float);mask=np.asarray(columns['mask_source_dt'])>0.5
        good=mask[:-1]&np.isfinite(dt[:-1])&(dt[:-1]>0)
        if good.any():
            safe=np.where(good,dt[:-1],1/fps)
            return np.r_[0,np.cumsum(safe)],good,'measured_source_dt'
    if config.get('time_basis')=='measured_timestamp':
        key=config.get('timestamp_column','source_timestamp')
        if key not in columns:raise ValueError('Explicit measured clock column missing: '+key)
        t=np.asarray(columns[key],float)
        good=np.isfinite(t[:-1])&np.isfinite(t[1:])&(np.diff(t)>0)
        return t,good,'explicit_measured_timestamp'
    t=np.asarray(columns.get('timestamp',np.arange(n)/fps),float)
    return t,np.isfinite(t[:-1])&np.isfinite(t[1:])&(np.diff(t)>0),'published_or_video_time'

def declared_groups(info, kind, config):
    custom=info.get('custom',{})
    fields=custom.get('state_fields',[]) if kind=='state' else custom.get('action',{}).get('fields',[])
    definitions={x.get('slot'):x for x in fields}
    oxe=custom.get('mapping_55d',{})
    groups=[]
    for name,(start,end) in SLOTS.items():
        f=definitions.get(name,{})
        override=config.get('groups',{}).get(kind+'.'+name,{})
        quantity=override.get('quantity',f.get('quantity','unknown'))
        if oxe and name.startswith('right_'):
            quantity='joint_position' if 'joint' in name else 'absolute_ee_pose' if name.endswith('eef') else quantity
        unit=override.get('unit',f.get('unit','unknown'))
        if oxe and quantity!='unknown':unit='rad' if 'joint' in name else 'm'
        positional=quantity in ('joint_position','absolute_ee_pose','next_original_step_ee_pose','next_ee_pose','absolute_pose','position')
        if name.endswith('gripper'):positional=False
        groups.append(dict(name=name,start=start,end=end,quantity=quantity,unit=unit,
                           positional=positional,override=override))
    return groups
