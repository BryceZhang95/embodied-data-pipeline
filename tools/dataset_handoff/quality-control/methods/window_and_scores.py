"""Reference numerical methods extracted from the RoboCOIN release. Inputs use Standard55 slots."""

import numpy as np

from scipy.signal import savgol_filter

# Source: qc_v1/trim_preview.py
def edge(x,m,tol):
    active=m.any(0)
    if not active.any():return 0
    x=x[:,active];m=m[:,active];tol=tol[active]
    ok=m.all(1)&np.isfinite(x).all(1)&(np.abs(x-x[0])<=tol).all(1)
    bad=np.flatnonzero(~ok)
    return int(bad[0]) if bad.size else len(x)

# Source: qc_v1/trim_preview.py
def bound(x,m,fps):
    indices=list(range(14))+[28,29]+list(range(30,42))
    tol=np.full(len(indices),.005)
    for j in (14,15):
        valid=x[m[:,indices[j]],indices[j]]
        if valid.size:tol[j]=.01*np.ptp(valid)
    a=x[:,indices];v=m[:,indices]
    return edge(a,v,tol),edge(a[::-1],v[::-1],tol)

# Source: production_v21/convert_episode.py
def trim(s,ms,a,ma,derived,fps):
 n=len(s);pairs=[]
 for x,m,end in [(s,ms,0),(a,ma,int(derived))]:
  z=len(x)-end
  if z<2:return 0,n
  h,t=bound(x[:z],m[:z].astype(bool),fps);pairs.append((h,t+end))
 h=min(k[0] for k in pairs);t=min(k[1] for k in pairs);pad=int(np.ceil(.3*fps))
 if h+t>=n:return 0,n
 return max(0,h-pad) if h>=fps else 0,n-max(0,t-pad) if t>=fps else n

# Source: camera_qc_v2/build.py
def consistency(s, a, sm, am, mode, good):
    out = dict(sa_status='derived_next_state', sa_l2=None, sa_l2_next=None,
               sa_rms=None, sa_dims=0, sa_frames=0, sa_coverage=None)
    if mode != 'source_native':
        return out
    valid = sm[:, :14] & am[:, :14] & np.isfinite(s[:, :14]) & np.isfinite(a[:, :14])
    used = valid.any(0)
    rows = valid[:, used].all(1) & good
    out.update(sa_status='insufficient', sa_frames=int(rows.sum()), sa_coverage=float(rows.mean()))
    if rows.sum() < 2 or not used.any(): return out
    S, A = s[:, :14][:, used], a[:, :14][:, used]
    x, y = S[rows], A[rows]
    scale = np.ptp(np.concatenate([x,y]), axis=0)
    sx, sy = x.std(0), y.std(0)
    active = (scale >= .05) & ((sx >= .001) | (sy >= .001))
    out['sa_dims'] = int(active.sum())
    if (sx < .001).all() != (sy < .001).all():
        out['sa_status'] = 'one_side_static'
    elif active.any():
        def score(p, q):
            return float(np.linalg.norm((p[:,active]-q[:,active])/scale[active],axis=1).mean())
        val = score(x, y)
        paired = rows[:-1] & rows[1:]
        out.update(sa_status='scored', sa_l2=val, sa_rms=val / np.sqrt(active.sum()),
                   sa_l2_next=score(S[1:][paired], A[:-1][paired]) if paired.any() else None)
    else: out['sa_status'] = 'no_active_axes'
    return out

# Source: camera_qc_v2/build.py
def smooth(s, mask, good, times, fps, start, end):
    # One-second, non-overlapping intervals. Adjacent intervals share only the endpoint.
    step = round(fps)
    size = max(5, round(.25*fps) | 1)
    windows = []
    eligible = 0
    for side, col in [('left',14),('right',21)]:
        for lo in range(start,end-step,step):
            hi = lo+step+1
            t = times[lo:hi]
            xyz = s[lo:hi,col:col+3]
            if (not good[lo:hi].all() or not mask[lo:hi,col:col+3].all()
                    or not np.isfinite(xyz).all() or not np.allclose(np.diff(t),1/fps,atol=.001/fps)):
                continue
            eligible += 1
            velocity = savgol_filter(xyz,size,3,deriv=1,delta=1/fps,axis=0)
            speed = np.linalg.norm(velocity,axis=1)
            if np.trapezoid(speed,t) < .01: continue
            d2 = savgol_filter(speed,size,3,deriv=2,delta=1/fps)
            cost = (t[-1]-t[0])**3 * np.trapezoid(d2*d2,t) / speed.max()**2
            if cost <= 1e-12: continue
            windows.append(dict(side=side,start=lo,end=hi,score=float(-np.log(cost))))
    return windows, eligible
