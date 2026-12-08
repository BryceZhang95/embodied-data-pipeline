"""Read-only QA of single-frame wrist rotation spikes on the native source grid."""
from pathlib import Path
from functools import lru_cache
import json
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
VERSION='source_rotation_spike_v1'
ANGLE_LIMIT=120.
QUIET_LIMIT=30.
def rotations(values,encoding):
    valid=np.isfinite(values).all(1)
    q=np.full((len(values),4),np.nan)
    if encoding=='xyzw':
        norms=np.linalg.norm(values,axis=1)
        valid &= np.isfinite(norms)&(norms>1e-8)
        q[valid]=values[valid]/norms[valid,None]
    elif valid.any():
        q[valid]=Rotation.from_euler('xyz',values[valid]).as_quat()
    return q

def distances(q1,q2):
    return np.degrees(2*np.arccos(np.clip(np.abs((q1*q2).sum(axis=-1)),0,1)))

def spikes(q,times,frames,fps):
    dt=np.diff(times)
    adjacent=(np.diff(frames)==1)&np.isfinite(dt)&(abs(dt*fps-1)<=.02)
    step=distances(q[:-1],q[1:]);outer=distances(q[:-2],q[2:])
    hits=np.flatnonzero(adjacent[:-1]&adjacent[1:]&(step[:-1]>ANGLE_LIMIT)&(step[1:]>ANGLE_LIMIT)&(outer<QUIET_LIMIT))
    return [(int(i+1),float(step[i]),float(step[i+1]),float(outer[i])) for i in hits]

def column_array(table,key):
    col=table[key].combine_chunks()
    if not len(col):return np.empty((0,0))
    if hasattr(col,'offsets'):
        lengths=np.diff(col.offsets.to_numpy())
        if col.null_count or np.any(lengths!=lengths[0]):
            rows=col.to_pylist();width=int(max(lengths))
            data=np.full((len(rows),width),np.nan)
            for i,row in enumerate(rows):
                if row is not None:data[i,:len(row)]=row
            return data
    elif col.null_count:
        width=col.type.list_size
        return np.array([row if row is not None else [np.nan]*width for row in col.to_pylist()],dtype=float)
    return col.flatten().to_numpy(zero_copy_only=False).reshape(len(col),-1)

def layout(ep,fields):
    specs=[]
    for role in ('state','action'):
        if role=='action' and ep['action_source']=='derived_next_state':continue
        for side in ('left','right'):
            pose=ep['eef_'+role].get(side,{})
            source=pose.get('source')
            if not source:continue
            names=fields.get(source,{}).get('names') or []
            named=[side+'_end_quat_'+k for k in 'xyzw']
            if pose.get('rotation')=='publisher_quaternion' and all(k in names for k in named):
                enc='xyzw'
            elif pose.get('rotation')=='extrinsic_xyz_rad_to_xyzw' and pose.get('euler'):
                enc='xyz';named=pose['euler']
            else:continue
            if not all(k in names for k in named):continue
            main='observation.state' if role=='state' else 'action'
            jointnames=fields.get(main,{}).get('names') or []
            joints=[i for i,k in enumerate(jointnames) if isinstance(k,str) and k.startswith(side+'_arm_joint_') and k.endswith('_rad')]
            alt='eef_sim_pose_'+role
            alt_names=fields.get(alt,{}).get('names') or []
            alt_idx=None
            if source!=alt:
                for prefix in ('ori_','rot_'):
                    keys=[side+'_eef_'+prefix+a for a in 'xyz']
                    if all(k in alt_names for k in keys):
                        alt_idx=[alt_names.index(k) for k in keys];break
            specs.append((role,side,source,enc,[names.index(k) for k in named],main,joints,alt,alt_idx))
    return specs

def analyze(table,ep,specs,fps,prefix=''):
    frames=table[prefix+'frame_index'].to_numpy();times=table[prefix+'timestamp'].to_numpy()
    @lru_cache(None)
    def values(k):return column_array(table,prefix+k)
    events=[];coverage={}
    for role,side,source,enc,ix,main,joints,alt,ai in specs:
        q=rotations(values(source)[:,ix],enc)
        coverage[role+'.'+side]=int(np.isfinite(q).all(1).sum())
        for i,a,b,c in spikes(q,times,frames,fps):
            jmax=None;alt_max=None
            if joints:
                j=values(main)[i-1:i+2,joints]
                if np.isfinite(j).all():jmax=float(np.degrees(abs(np.diff(j,axis=0)).sum(1)).max())
            if ai is not None:
                ang=values(alt)[i-1:i+2,ai]
                if np.isfinite(ang).all():
                    # Sum of absolute coordinate changes bounds rotation for fixed-axis
                    # Euler triples in any order and for rotation vectors in radians.
                    alt_max=float(np.degrees(abs(np.diff(ang,axis=0)).sum(1)).max())
            level='cross_source_agreement' if all(v is not None and v<QUIET_LIMIT for v in (jmax,alt_max)) else 'candidate'
            events.append(dict(role=role,side=side,source=source,source_frame=int(frames[i]),prev_deg=a,next_deg=b,neighbors_deg=c,joint_abs_sum_max_deg=jmax,alternate_source=alt if ai is not None else None,alternate_motion_bound_deg=alt_max,evidence=level))
    return dict(version=VERSION,valid_rotation_frames=coverage,events=events,scanned_channels=len(specs),candidate_events=len(events),corroborated_events=sum(e['evidence']=='cross_source_agreement' for e in events))
