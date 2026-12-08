"""Independent oracle: source Parquet by physical episode rows; original vs published camera seeks."""
import json,hashlib,time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
import av
from read_frame import StandardDataset
from standard55_pipeline.quality import trim
def rows(p):return [json.loads(x) for x in p.open()]
def verify(src,dst):
    load=lambda p:json.loads(p.read_bytes())
    i=load(src/'meta/info.json')
    orig=[r for f in sorted((src/'meta/episodes').rglob('*.parquet')) for r in pq.read_table(f,columns=[k for k in pq.ParquetFile(f).schema_arrow.names if not k.startswith('stats/')]).to_pylist()]
    idx=rows(dst/'meta/unified_train_index.jsonl');qc=rows(dst/'episode-qc.jsonl')
    assert len(orig)==len(idx)==len(qc)==i['total_episodes']
    single='states.joint.position' in i['features']
    q0=load(dst/'meta/info.json')
    sides=['right'] if single else ['left','right']
    masks_checked=frames=eligible=0
    reader=StandardDataset(dst); oldfile=outpath=origtable=outtable=None
    probes={0,len(orig)//2,len(orig)-1};rgb=0; exact_next=eligible_steps=comparable_steps=0
    for r,o,rec in zip(orig,idx,qc,strict=True):
        eid=r['episode_index'];n=r['length']; assert eid==o['episode_index']==rec['episode_index']
        p=src/i['data_path'].format(chunk_index=r['data/chunk_index'],file_index=r['data/file_index'])
        if p!=oldfile:origtable=pq.ParquetFile(p).read();oldfile=p
        t=origtable.slice(r['dataset_from_index']-origtable['index'][0].as_py(),n)
        dest=dst/o['data_path']
        if outpath!=dest: pf=pq.ParquetFile(dest);outpath=dest
        f=pf.read_row_group(o['row_group']);m=len(f)
        assert all(t['episode_index'].to_numpy()==eid) and np.array_equal(t['frame_index'].to_numpy(),np.arange(n))
        def arr(tab,k):
            c=tab[k].combine_chunks()
            return np.asarray(c.flatten().to_numpy() if hasattr(c,'flatten') else c.to_numpy()).reshape(len(tab),-1)
        current,action,sm,am=[arr(f,k) for k in ('state_unified','action_unified','mask_state','mask_action')]
        assert np.array_equal(sm,am) and np.array_equal(sm, np.broadcast_to(sm[0],sm.shape))
        allowed=np.zeros(55,bool);derived=o['kind']=='next_state_after_copy'
        for side in sides:
            j=7 if side=='right' else 0;prefix='' if single else side+'_'
            gw=rec['qc_results']['effector']['result']['raw_open']
            assert gw in ({.08,1} if single else {'lift2':{.088},'split_aloha':{.1},'genie1':{5.74}}[src.parent.name])
            for typ,col in [('joint',prefix+'joint.position'),('pose',prefix+'ee_to_'+prefix+'armbase_pose'),('grip',prefix+'gripper.position')]:
                v=arr(t,'states.'+col); w=arr(t,'actions.'+col)
                if typ=='joint':
                    sl=slice(j,j+v.shape[1]);exact_next+=int((w[:-1]==v[1:]).all(axis=1).sum());comparable_steps+=n-1
                elif typ=='pose':sl=slice(14+j,21+j)
                else:sl=slice(28+int(j>0),29+int(j>0))
                allowed[sl]=True
                if not sm[0,sl].all():
                    assert not rec['is_trainable'] and not sm[:,sl].any();continue
                for value,expect in [(current[:,sl],v[:m]),(action[:,sl],v[1:] if derived else w[:m])]:
                    if typ=='pose':
                        np.testing.assert_array_equal(value[:,:3],expect[:,:3])
                        delta=Rotation.from_quat(value[:,3:]).inv()*Rotation.from_quat(expect[:,3:],scalar_first=True)
                        assert np.max(delta.magnitude())<1e-6
                    elif typ=='grip':np.testing.assert_allclose(value,np.clip(expect/gw,0,1),atol=1e-6,rtol=0)
                    else:np.testing.assert_array_equal(value,expect)
        assert not sm[:,~allowed].any()
        assert 0<=o['window'][0]<o['window'][1]<=m
        assert o['window']==list(map(int,trim(current,sm.astype(bool),action,am.astype(bool),derived,i['fps'])))
        assert not np.any(f['subtask_index'].to_numpy()!=-1)
        assert set(r['tasks'])==set(reader.side[eid]['tasks'])
        for view in o['views']:
            role=Path(view['path']).parts[1].removeprefix('observation.images.')
            cam=('images.rgb.head' if role=='head' else 'images.rgb.hand' if single else 'images.rgb.hand_'+role.split('_')[0])
            base='videos/'+cam+'/';origvideo=src/i['video_path'].format(video_key=cam,chunk_index=r[base+'chunk_index'],file_index=r[base+'file_index'])
            mapped=reader.side[eid]['videos'][role]
            assert Path(mapped['source']).samefile(origvideo)
            assert mapped['source_from_frame']==round(r[base+'from_timestamp']*i['fps'])
            if eid in probes:
                loc=m//2
                sample=reader[frames+loc]
                at=round(r[base+'from_timestamp']*i['fps'])+loc
                with av.open(str(origvideo)) as c:
                    st=c.streams.video[0];ts=at/i['fps'];c.seek(round(ts/float(st.time_base)),stream=st,backward=True)
                    frame=next(z for z in c.decode(st) if round(float(z.pts*z.time_base)*i['fps'])==at)
                    np.testing.assert_array_equal(frame.to_ndarray(format='rgb24'),sample['observation.images.'+role])
                rgb+=1
        masks_checked+=1;frames+=m;eligible+=rec['is_trainable'];eligible_steps+=o['anchors'] if rec['is_trainable'] else 0
    reader.close()
    return dict(episodes=len(orig),frames=frames,eligible=eligible,training_anchors=eligible_steps,mask_episodes=masks_checked,rgb_probes=rgb,
        source_next_equal=exact_next,source_next_comparisons=comparable_steps,media=load(dst/'SUCCESS.json').get('media_verification', {'mode':'legacy_full_decode'}))
