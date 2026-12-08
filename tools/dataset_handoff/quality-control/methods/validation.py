"""Per-source adapter helpers. All frame intervals entering these functions are half open."""
import json
import subprocess
from fractions import Fraction
from functools import lru_cache
import numpy as np
from scipy.spatial.transform import Rotation

@lru_cache(maxsize=256)
def decoded_video(path):
    """Full decode count once per immutable video shard; an episode can reference a slice."""
    p=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-count_frames',
        '-show_entries','stream=width,height,avg_frame_rate,nb_read_frames','-of','json',str(path)],
        capture_output=True,text=True,check=True)
    if p.stderr.strip():raise ValueError(f'Decode error in {path}: {p.stderr[:200]}')
    v=json.loads(p.stdout)['streams'][0]
    return int(v['nb_read_frames']),float(Fraction(v['avg_frame_rate'])),int(v['width']),int(v['height'])

def check_view(path,offset,length,expected_fps):
    frames,fps,width,height=decoded_video(path)
    return dict(ok=bool(0<=offset and length>0 and offset+length<=frames and np.isclose(fps,expected_fps)),
                shard_frames=frames,start=offset,end_exclusive=offset+length,measured_fps=fps,width=width,height=height)

def quaternion(values,encoding,*,order=None,unit=None):
    """Caller must establish encoding, units, frame and orientation convention independently."""
    x=np.asarray(values,dtype=float)
    if x.ndim!=2 or len(x)==0 or not np.isfinite(x).all():raise ValueError('Invalid source rotation')
    if encoding=='quaternion':
        if order not in ('wxyz','xyzw') or x.shape[1]!=4:raise ValueError('Missing quaternion order or components')
        if np.any(np.linalg.norm(x,axis=1)<1e-8):raise ValueError('Near-zero quaternion')
        r=Rotation.from_quat(x[:,[1,2,3,0]] if order=='wxyz' else x)
    else:
        if unit not in ('rad','deg') or x.shape[1]!=3:raise ValueError('Require angular units and three components')
        if encoding=='rotvec':r=Rotation.from_rotvec(np.deg2rad(x) if unit=='deg' else x)
        elif encoding=='euler' and isinstance(order,str) and len(order)==3:r=Rotation.from_euler(order,x,degrees=unit=='deg')
        else:raise ValueError('Unresolved rotation convention')
    q=r.as_quat();flip=np.r_[1,np.cumprod(np.where(np.sum(q[1:]*q[:-1],axis=1)<0,-1,1))]
    return q*flip[:,None]

def annotation_coverage(intervals,lo,hi):
    """Input normalized intervals; keep native and external annotation sources separate."""
    if hi<=lo:raise ValueError('Invalid window')
    if intervals is None:return dict(status='missing',segments=None,covered_frames=None)
    pairs=[];overlap=covered=0;stop=lo
    for a,b in intervals:
        if b<=a:raise ValueError('Invalid annotation interval')
        if min(hi,b)>max(lo,a):pairs.append((max(lo,a),min(hi,b)))
    for a,b in sorted(pairs):
        overlap+=max(0,min(b,stop)-a);covered+=max(0,b-max(stop,a));stop=max(stop,b)
    return dict(status='checked',segments=len(pairs),covered_frames=covered,
                uncovered_frames=hi-lo-covered,overlapping_frame_assignments=overlap)

def check_target(state,action,ms,ma,lo,hi,next_slots):
    """Compare final 55D masks and every declared next-observation target to its successor."""
    s,a=np.asarray(state),np.asarray(action)
    sm,am=np.asarray(ms),np.asarray(ma)
    if not (s.shape==a.shape==sm.shape==am.shape and s.ndim==2 and s.shape[1]==55 and 0<=lo<hi-1<len(s)):
        raise ValueError('Expected aligned 55D arrays and at least one transition')
    if not (np.isin(sm,[0,1]).all() and np.isin(am,[0,1]).all()):raise ValueError('Nonbinary mask')
    cur=sm[lo:hi-1].astype(bool);target=am[lo:hi-1].astype(bool)
    slots=np.asarray(next_slots,dtype=bool)
    if slots.shape!=(55,):raise ValueError('Specify next-state slots by their documented semantic group')
    enabled=target & slots;future=sm[lo+1:hi].astype(bool)
    ok=np.isclose(a[lo:hi-1],s[lo+1:hi],rtol=1e-5,atol=1e-6)
    return dict(mask_differences=int((cur!=target).sum()),nonfinite_state=int((cur & ~np.isfinite(s[lo:hi-1])).sum()),
                nonfinite_action=int((target & ~np.isfinite(a[lo:hi-1])).sum()),
                invalid_next_targets=int((enabled & (~ok | ~future)).sum()),
                next_terminal_active_slots=int((am[hi-1].astype(bool)&slots).sum()),compared_next_values=int(enabled.sum()))
