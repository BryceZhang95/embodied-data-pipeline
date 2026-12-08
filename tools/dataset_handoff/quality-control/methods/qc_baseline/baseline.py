"""Independent, unsmoothed state-kinematic baselines. No training mutations.

Each derivative uses only consecutive valid source samples. Events retain the
complete finite-difference support, so localization is not falsely sub-frame.
Quaternion increments are world-frame SO(3) logs, never raw quaternion diffs.
"""
import numpy as np
from .semantics import declared_groups, clock, spans
METRICS=('displacement','velocity','acceleration','jerk')


def merge(events):
    """Union event supports for reviewing; never treat event fragments as episodes."""
    ordered=sorted(events,key=lambda e:(e['start_frame'],e['end_frame']))
    out=[]
    for e in ordered:
        a,b=int(e['start_frame']),int(e['end_frame'])
        if out and a<=out[-1][1]:out[-1][1]=max(out[-1][1],b)
        else:out.append([a,b])
    return out


def finite_series(x,t,mode):
    """Returns values plus source-frame supports on a single valid segment."""
    x=np.asarray(x,float);t=np.asarray(t,float)
    if mode=='rotation':
        q=x/np.linalg.norm(x,axis=1)[:,None]
        p=q[1:];r=q[:-1]
        vector=-p[:,3,None]*r[:,:3]+r[:,3,None]*p[:,:3]-np.cross(p[:,:3],r[:,:3])
        scalar=p[:,3]*r[:,3]+np.sum(p[:,:3]*r[:,:3],axis=1)
        flip=np.where(scalar<0,-1.,1.);vector*=flip[:,None];scalar*=flip
        norm=np.linalg.norm(vector,axis=1);angle=2*np.arctan2(norm,np.clip(scalar,0,1))
        delta=vector*np.divide(angle,norm,out=np.zeros_like(norm),where=norm>1e-12)[:,None]
    else:delta=np.diff(x,axis=0)
    magnitude=lambda a:np.max(np.abs(a),axis=1) if mode=='joint' else np.linalg.norm(a,axis=1)
    m=len(t);a=np.arange(m-1);b=a+2
    result={'displacement':dict(values=magnitude(delta),start=a,end=b)}
    if m<2:return result
    dt=np.diff(t);vector=delta/dt[:,None];times=(t[1:]+t[:-1])/2
    result['velocity']=dict(values=magnitude(vector),start=a,end=b)
    for k in ['acceleration','jerk']:
        vector=np.diff(vector,axis=0)/np.diff(times)[:,None]
        times=(times[1:]+times[:-1])/2;a=a[:-1];b=b[1:]
        result[k]=dict(values=magnitude(vector),start=a,end=b)
    return result


def inspect(columns,info,config,group_config=None,keep_traces=False):
    gc=group_config or {};n=len(columns['episode_index']);fps=float(info['fps'])
    t,edges,basis=clock(columns,n,fps,gc);physical=basis!='published_or_video_time'
    edges=np.asarray(edges,bool);dt=np.diff(t)
    positive=dt[edges];median=float(np.median(positive)) if len(positive) else 0
    edges &= np.isfinite(dt)&(dt>0)&(dt<=config['gap_factor']*median)
    fid=np.asarray(columns.get('frame_index',np.arange(n)));edges &= np.diff(fid)==1
    row_good=np.asarray(columns.get('qc_sample_valid',np.ones(n)))==1
    results=[];checks=[]
    if 'state_unified' not in columns or 'mask_state' not in columns:
        return dict(time_basis=basis,physical=physical,groups=[],checks=[dict(status='not_checked',reason='missing_state')])
    state=np.asarray(columns['state_unified'],float);mask=np.asarray(columns['mask_state'])
    for g in declared_groups(info,'state',gc):
        modes=[];a,b=g['start'],g['end']
        if g['name'].endswith('arm_joint') and g['positional'] and g['unit']=='rad':modes=[('joint',list(range(a,b)))]
        if g['name'].endswith('eef') and (g['positional'] or g['quantity']=='absolute_ee_position') and g['unit']=='m':modes=[('xyz',list(range(a,a+3))),('rotation',list(range(a+3,b)))]
        for mode,slots in modes:
            # Joints may have fewer than seven active slots; never inject zeros.
            if mode=='joint':slots=[i for i in slots if (mask[:,i]==1).any()]
            if not slots:continue
            x=state[:,slots];good=row_good&(mask[:,slots]==1).all(1)&np.isfinite(x).all(1)
            if mode=='rotation':good &= np.linalg.norm(x,axis=1)>1e-8
            segments=list(spans(good,edges));name='state.'+g['name']+('.rotation' if mode=='rotation' else '')
            if not any(b-a>=2 for a,b in segments):
                checks.append(dict(group=name,mode=mode,status='not_checked',reason='no_consecutive_valid_samples'));continue
            values={k:[] for k in METRICS};starts={k:[] for k in METRICS};ends={k:[] for k in METRICS}
            for a,b in segments:
                if b-a<2:continue
                series=finite_series(x[a:b],t[a:b],mode)
                for k,r in series.items():
                    values[k].extend(r['values'].tolist());starts[k].extend((r['start']+a).tolist());ends[k].extend((r['end']+a).tolist())
            field=next((f for f in info.get('custom',{}).get('state_fields',[]) if f.get('slot')==g['name']),{})
            rec=dict(name=name,mode=mode,slots=slots,time_basis=basis,physical=physical,provenance=field.get('provenance','unspecified'),coordinate_frame=field.get('frame','unspecified'),metrics={})
            for k in METRICS:
                v=np.asarray(values[k]);lo=np.asarray(starts[k],int);hi=np.asarray(ends[k],int);thr=config['thresholds'][mode][k]
                runs_by_scale={}
                for scale in config['sensitivity_multipliers']:
                    hit=np.flatnonzero(v>thr*scale);events=[]
                    for j in hit:
                        # Merge only adjacent derivative observations, not across invalid gaps.
                        if events and lo[j]<=events[-1]['end_frame'] and j==events[-1]['last_sample']+1 and lo[j]<=events[-1]['last_start']+1:
                            e=events[-1];e['end_frame']=max(e['end_frame'],int(hi[j]));e['last_sample']=int(j);e['last_start']=int(lo[j]);e['hit_samples']+=1
                            if v[j]>e['peak']:e.update(peak=float(v[j]),peak_support=[int(lo[j]),int(hi[j])])
                        else:events.append(dict(start_frame=int(lo[j]),end_frame=int(hi[j]),peak=float(v[j]),peak_support=[int(lo[j]),int(hi[j])],hit_samples=1,last_sample=int(j),last_start=int(lo[j])))
                    for e in events:e.pop('last_sample');e.pop('last_start')
                    runs_by_scale[str(scale)]=events
                rec['metrics'][k]=dict(threshold=thr,eligible_samples=len(v),peak=float(v.max()) if len(v) else None,events=runs_by_scale)
                if keep_traces:rec['metrics'][k]['trace']=dict(values=values[k],start=starts[k],end=ends[k])
            results.append(rec)
    return dict(time_basis=basis,physical=physical,groups=results,checks=checks)
