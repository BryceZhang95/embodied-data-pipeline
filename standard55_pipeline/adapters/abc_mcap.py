"""ABC MCAP adapter for standard55_pipeline. Each input unit lists same-layout episodes."""
import json
import hashlib
import os
import subprocess
import tempfile
from collections import defaultdict
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
from scipy.spatial.transform import Rotation
from standard55_pipeline import Episode, Task, View, check
from standard55_pipeline.tables import frame_table, standard_info

FPS = 30
NS = 1_000_000_000
ROLES = ('head', 'left_wrist', 'right_wrist')
NUMERIC = [f'/{side}-{part}-{kind}' for side in ('left','right')
           for kind in ('state','action') for part in ('arm','ee')]
VECTORS = ('state_unified','action_unified','mask_state','mask_action')
FIELDS = [dict(slot=f'{side}_{group}', quantity=quantity, unit=unit, **extra)
          for side in ('left','right') for group,quantity,unit,extra in (
              ('arm_joint','joint_position','rad',{}),
              ('eef','absolute_ee_pose','m',{'frame':'station_world','rotation_order':'xyzw'}),
              ('gripper','gripper_opening_fraction','1',{}))]

def reader(stream):
    try:
        from mcap.reader import make_reader
        from mcap_protobuf.decoder import DecoderFactory
    except ModuleNotFoundError as exc:
        raise ValueError("ABC needs mcap, mcap-protobuf-support and imageio-ffmpeg") from exc
    return make_reader(stream,decoder_factories=[DecoderFactory()])

def probe_frame(reader_, topic):
    ctx = None
    for i, (_, _, _, msg) in enumerate(reader_.iter_decoded_messages(topics=[topic])):
        if ctx is None:
            ctx = av.CodecContext.create({'h265': 'hevc'}.get(msg.format, msg.format), 'r')
            ctx.thread_count = 1
        frames = ctx.decode(av.Packet(msg.data))
        if frames and not frames[0].is_corrupt:
            return [frames[0].height, frames[0].width, 3]
        if i >= 63:
            break
    raise ValueError(f'{topic}: missing decodable first frame')


def profile(path, evidence=None, verify_dimensions=False):
    with path.open('rb') as f:
        r = reader(f)
        summary = r.get_summary()
        topics = {c.topic for c in summary.channels.values()
                  if summary.statistics.channel_message_counts.get(c.id, 0)}
        heads = [t for t in ('/top-camera','/top-left-camera','/top-right-camera') if t in topics]
        wrists = ['/left-wrist-camera', '/right-wrist-camera']
        if not heads or not set(wrists) <= topics:
            raise ValueError(f'{path}: missing required video stream')
        cameras = heads + wrists
        info = {t+'-info' for t in cameras if t+'-info' in topics}
        shapes = {}
        for _, ch, _, msg in r.iter_decoded_messages(topics=info):
            shapes[ch.topic[:-5]] = [msg.height, msg.width, 3]
            if len(shapes) == len(info):
                break
        for topic in cameras:
            missing = topic not in shapes
            if missing or (verify_dimensions and shapes[topic] != [480, 640, 3]):
                shapes[topic] = probe_frame(r, topic)
                if missing and evidence is not None:
                    evidence.setdefault('dimensions_from_video', []).append(topic)
        # Prefer native 480p top views, then follow the established top/left/right order.
        head = next((h for h in heads if shapes[h][0] == 480), heads[0])
        cams = dict(zip(ROLES, [head, *wrists]))
        return dict(cams=cams, shapes={role: shapes[t] for role,t in cams.items()})


def nearest(times,grid):
    right=np.minimum(np.searchsorted(times,grid),len(times)-1)
    left=np.maximum(right-1,0)
    return np.where(np.abs(grid-times[left])<=np.abs(grid-times[right]),left,right)

def poses(values,indices,dest,mask,start):
    # Missing 4x4 matrices leave all seven slots inactive, including xyz.
    valid=np.array([len(v)==16 for v in values])
    if any(len(v) not in (0,16) for v in values):raise ValueError('Unsupported pose width')
    if not valid.any():return
    mats=np.array([v for v in values if len(v)==16]).reshape(-1,4,4)
    rot=mats[:,:3,:3]
    ok=(np.isfinite(mats).all((1,2)) & (np.max(abs(mats[:,3]-[0,0,0,1]),axis=1)<1e-5)
        & (np.max(abs(rot.transpose(0,2,1)@rot-np.eye(3)),axis=(1,2))<1e-3)
        & (abs(np.linalg.det(rot)-1)<1e-3))
    source=np.zeros((len(values),7))
    rows=np.flatnonzero(valid)[ok]
    if len(rows):
        q=Rotation.from_matrix(rot[ok]).as_quat()
        sign=np.r_[1,np.cumprod(np.where((q[1:]*q[:-1]).sum(1)<0,-1,1))]
        source[rows]=np.column_stack([mats[ok,:3,3],q*sign[:,None]])
    valid[valid]=ok
    dest[:,start:start+7]=source[indices]
    mask[:,start:start+7]=valid[indices,None]

def output_shape(shape):
    height, width, channels = shape
    if min(height, width) <= 0 or channels != 3:
        raise ValueError(f'Invalid camera dimensions: {shape}')
    return [480, 2 * round(width * 240 / height), 3]

def pulse():
    marker = os.environ.get('ABC_PROGRESS_FILE')
    if marker:
        os.utime(marker)

def align_video(src,dest,index,count,shape):
    # For a contiguous source slice, only change the container and keep its offset.
    contiguous=np.all(np.diff(index)==1) and shape == output_shape(shape)
    offset=int(index[0]) if contiguous else 0
    mapping=hashlib.sha256(np.asarray(index,dtype='<i8').tobytes()).hexdigest()[:24]
    dest=dest.with_name(f'{dest.stem}-{mapping}.mp4')
    if dest.exists():
        with av.open(str(dest)) as cached:
            stream = cached.streams.video[0]
            if [stream.height, stream.width, 3] == output_shape(shape) and stream.frames == (count if contiguous else len(index)):
                return dest,offset
        # Keep old consumers isolated if an earlier inventory described the wrong size.
        dest = dest.with_name(dest.stem+'-repaired.mp4')
    part=dest.with_suffix('.tmp.mp4')
    if contiguous:
        import imageio_ffmpeg
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-r',str(FPS),
                        '-i',str(src),'-map','0:v:0','-c','copy',str(part)],check=True)
    else:
        with av.open(str(src)) as video,av.open(str(part),'w') as out:
            st=video.streams.video[0]
            st.codec_context.thread_count=2
            st.codec_context.thread_type='FRAME'
            enc=out.add_stream('libx264',rate=FPS)
            enc.height,enc.width,_=output_shape(shape)
            enc.pix_fmt='yuv420p'
            enc.codec_context.thread_count=2
            enc.options={'preset':'veryfast','crf':'18'}
            k=total=0
            for i,frame in enumerate(video.decode(st)):
                if (frame.height,frame.width) != tuple(shape[:2]):
                    raise ValueError(f'{src}: source frame {i} dimensions disagree with camera inventory')
                if i % 300 == 0:
                    pulse()
                if shape != output_shape(shape) and k < len(index) and index[k] == i:
                    frame = frame.reformat(width=enc.width,height=enc.height,format='yuv420p')
                total+=1
                while k<len(index) and index[k]==i:
                    frame.pts=k
                    frame.time_base=Fraction(1,FPS)
                    for pkt in enc.encode(frame):out.mux(pkt)
                    k+=1
            if total!=count or k!=len(index):raise ValueError(f'{src}: video message/frame count mismatch')
            for pkt in enc.encode():out.mux(pkt)
    with av.open(str(part)) as out:
        st=out.streams.video[0]
        if [st.height,st.width,3]!=output_shape(shape) or st.frames!=(count if contiguous else len(index)):
            raise ValueError(f'{src}: encoded dimensions or frame count disagree with source')
    part.replace(dest)
    return dest,offset

def annotations(path,grid):
    labels=[]
    if path.exists():
        with path.open('rb') as f:
            for _,_,_,msg in reader(f).iter_decoded_messages(topics=['/subtask-annotation']):
                labels.append((msg.timestamp.ToNanoseconds(),msg.data))
    cuts=[]
    for i,(ts,label) in enumerate(labels):
        stop=labels[i+1][0] if i+1<len(labels) else int(grid[-1])+1
        # The last annotation may start after the common camera/action window.
        # Only two actual publisher timestamps can establish a source inversion.
        if i+1<len(labels) and stop<ts:raise ValueError(f'{path}: subtask timestamps out of order')
        a,b=map(int,np.searchsorted(grid,[ts,stop]))
        if b>a:cuts.append(dict(start=a,end=b,text=label,source_timestamp_ns=ts))
    return check('checked' if labels else 'empty' if path.exists() else 'missing',
                 segments=cuts, interval='published frames [start,end)', source_count=len(labels))

def prepare(path,eid,layout,media,scratch):
    cams=layout['cams']
    times=defaultdict(list)
    vals=defaultdict(list)
    formats={}
    task=''
    with path.open('rb') as stream,ExitStack() as stack:
        writers={}
        for seq,(_,ch,_,msg) in enumerate(reader(stream).iter_decoded_messages(topics=[*cams.values(),*NUMERIC,'/instruction'])):
            if seq % 2000 == 0:
                pulse()
            t=ch.topic
            if t=='/instruction':
                task=msg.data
                continue
            times[t].append(msg.timestamp.ToNanoseconds())
            if t in cams.values():
                if t not in writers:
                    if msg.format not in ('h264','hevc','h265'):raise ValueError(f'{path}: unsupported codec {msg.format}')
                    formats[t]=msg.format
                    writers[t]=stack.enter_context((scratch/(t[1:]+'.'+msg.format)).open('wb'))
                if msg.format!=formats[t]:raise ValueError('Codec changed within camera stream')
                writers[t].write(msg.data)
            else:vals[t].append((tuple(msg.position),tuple(getattr(msg,'pose',()))))
    ts={k:np.array(v,dtype=np.int64) for k,v in times.items()}
    if any((np.diff(v)<0).any() for v in ts.values()):raise ValueError(f'{path}: nonmonotonic source clock')
    if not all(t in ts for t in [*cams.values(),'/left-arm-state','/right-arm-state']):raise ValueError(f'{path}: missing required streams')
    # No extrapolation at acquisition boundaries. Internal synchronization errors stay visible.
    first,last=ts[cams['head']][[0,-1]]
    n=int((last-first)*FPS//NS+1)
    grid=first+(np.arange(n,dtype=np.int64)*NS+FPS//2)//FPS
    begin=int(np.searchsorted(grid,max(v[0] for v in ts.values())))
    stop=int(np.searchsorted(grid,min(v[-1] for v in ts.values()),side='right'))
    if stop-begin<3:raise ValueError(f'{path}: fewer than three frames of common coverage')
    state=np.zeros((n,55),np.float32);action=np.zeros_like(state)
    sm=np.zeros_like(state,dtype=bool);am=sm.copy()
    timing={}; offsets={}; join={}
    # Each camera has a distinct source, destination and mapping. Run up to two
    # native codec jobs concurrently; consume results in the original role order.
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {}
        for role,t in cams.items():
            ix=nearest(ts[t],grid)
            delta=ts[t][ix]-grid
            timing[role]=dict(max_skew_ms=float(np.max(abs(delta))/1e6),
                              out_of_tolerance=int(np.sum(abs(delta[begin:stop])*FPS>NS)),source_frames=len(ts[t]),repeated=int((np.diff(ix)==0).sum()),
                              skipped=int(np.maximum(np.diff(ix)-1,0).sum()))
            join['source.'+role+'_frame']=ix
            join['source.'+role+'_timestamp_ns']=ts[t][ix]
            jobs[role]=pool.submit(align_video,scratch/(t[1:]+'.'+formats[t]),media/(role+'.mp4'),ix,len(ts[t]),layout['shapes'][role])
        offsets = {role: job.result() for role, job in jobs.items()}
    for side,name in enumerate(('left','right')):
        for kind,x,m in [('state',state,sm),('action',action,am)]:
            for part in ('arm','ee'):
                topic=f'/{name}-{part}-{kind}'
                key='source.'+topic[1:].replace('-','_')+'_timestamp_ns'
                join[key]=np.full(n,-1,dtype=np.int64)
                if topic not in ts:continue
                ix=nearest(ts[topic],grid);delta=ts[topic][ix]-grid
                join[key]=ts[topic][ix]
                pos=np.array([v[0] for v in vals[topic]],dtype=np.float32)[ix]
                width=6 if part=='arm' else 1
                col=7*side if part=='arm' else 28+side
                if pos.shape!=(n,width):raise ValueError(f'{path}: {topic} width {pos.shape}')
                x[:,col:col+width]=pos
                m[:,col:col+width]=np.isfinite(pos)
                late=abs(delta)*FPS>NS
                m[late,col:col+width]=False
                if part=='arm':
                    j=14+7*side
                    poses([v[1] for v in vals[topic]],ix,x,m,j)
                    m[late,j:j+7]=False
    join['source.timestamp_ns']=grid
    return state,action,sm,am,join,timing,offsets,task,begin,stop

def make_episode(path,eid,layout,media,cache,split):
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        s,a,sm,am,join,timing,offsets,label,begin,stop=prepare(path,eid,layout,media,Path(tmp))
    grid=join['source.timestamp_ns']
    clock=np.arange(len(grid))/FPS
    source=frame_table(eid,clock,s,a,sm,am)
    # Prefer published commands. Whole-episode fallback if either arm copies observation
    # during motion or lacks joint supervision. Fill wholly absent pose/gripper groups from successors.
    copy=[];absent=[]
    for base in (0,7):
        v=sm[:,base:base+6]&am[:,base:base+6]
        x=s[:,base:base+6];y=a[:,base:base+6]
        moving=any(np.ptp(x[v[:,j],j])>.05 for j in range(6) if v[:,j].any())
        copy.append(bool(moving and np.allclose(x[v],y[v],rtol=0,atol=1e-6)))
        absent.append(not am[:,base:base+6].any())
    full=any(copy) or any(absent)
    derived=np.full(55,full)
    if not full:
        for j,k in ((14,17),(17,21),(21,24),(24,28),(28,29),(29,30)):
            if sm[:,j:k].any() and not am[:,j:k].any():derived[j:k]=True
    end=stop-int(derived.any())
    current=slice(begin,end)
    future=slice(begin+1,end+1)
    n=end-begin
    y=a[current].copy(); ym=am[current].copy()
    if derived.any():
        y[:,derived]=s[future,derived];ym[:,derived]=sm[future,derived]
    paired=sm[current]&ym
    published=frame_table(eid,clock[:n],np.where(paired,s[current],0),np.where(paired,y,0),paired,paired)
    for key in VECTORS:published=published.append_column('source.'+key,source[key].slice(begin,n))
    for key,values in join.items():published=published.append_column(key,pa.array(values[current]))
    reasons=['camera_semantics_pending_review']
    if any(v['out_of_tolerance'] for v in timing.values()):reasons.append('camera_alignment_outside_one_frame')
    tasklabel=label or path.parent.parent.name
    ann=annotations(path.with_name('annotation.mcap'),grid[current])
    ep=Episode(metadata=dict(episode_index=eid,task_index=0,tasks=[tasklabel],task=tasklabel,
                              source_episode_uuid=path.parent.name,source_split=split,
                              source_path=str(path),source_first_timestamp_ns=int(grid[0]),source_start_frame=begin,source_stop_frame=end),
               source=source,published=published,source_start=begin,source_mask_window=(begin,stop),
               views=[View(role,offsets[role][0],eid//1000,eid%1000,offsets[role][1]/FPS,(offsets[role][1]+len(s))/FPS) for role in ROLES],
               action_kind='next_state' if full else 'native_with_next_state_groups' if derived.any() else 'publisher_native',
               next_slots=tuple(np.flatnonzero(derived).tolist()),effector_type='gripper',
               camera=check('pending_visual_review',topics=layout['cams'],clock_alignment=timing),
               effector=check('checked',slots=[28,29],unit='normalized_aperture',closed=0,open=1),
               action_status='source_mapped',action_evidence=dict(copied_arms=copy,missing_arm_commands=absent,
                    successor_slots=np.flatnonzero(derived).tolist(),control_clock='protobuf nanoseconds; nearest within one 30 Hz frame'),
               language_record={"action_config": [dict(start_frame=s["start"], end_frame=s["end"],
                     action_text=s["text"], source_timestamp_ns=s["source_timestamp_ns"])
                     for s in ann["result"]["segments"]]}, annotations=ann,reasons=tuple(reasons),
               split='validation' if split=='val' else 'train',require_dual_pose=True,review_wrist_spikes=True)
    return ep

def episode_inventory(path, head):
    """Read indexed MCAP boundaries; the writer checks them against the full decode."""
    with path.open('rb') as stream:
        r = reader(stream)
        def edge(topic, reverse=False):
            item = next(r.iter_decoded_messages(topics=[topic], reverse=reverse), None)
            return None if item is None else item[3]
        first, last = edge(head), edge(head, True)
        if first is None or last is None:
            raise ValueError(f'{path}: empty head camera stream')
        span = last.timestamp.ToNanoseconds() - first.timestamp.ToNanoseconds()
        instruction = edge('/instruction', True)
        label = instruction.data if instruction is not None else ''
        return span * FPS // NS + 1, label or path.parent.parent.name


def open_task(path, *, plan=None, transform=None, scratch=None):
    if plan is None:
        plan = json.loads(path.read_text())
    layout, split = plan['layout'], plan['split']
    if set(layout["cams"]) != set(ROLES) or set(layout["shapes"]) != set(ROLES):
        raise ValueError(f'{path}: ABC requires all three camera roles')
    source, media_root = Path(plan['source']), scratch or Path(plan['media'])
    scratch = Path(os.environ.get('ABC_TEMP_DIR', media_root))
    scratch.mkdir(parents=True, exist_ok=True)
    paths = [Path(rel) for rel in plan['episodes']]
    if not paths:
        raise ValueError(f'{path}: empty source inventory')
    inventory = [episode_inventory(source/rel, layout['cams']['head']) for rel in paths]
    lengths = {eid: count for eid, (count, _) in enumerate(inventory)}
    labels = list(dict.fromkeys(label for _, label in inventory))

    def prepare_one(eid):
        rel = paths[eid]
        media = media_root/rel.parent
        media.mkdir(parents=True, exist_ok=True)
        ep = make_episode(source/rel, eid, layout, media, scratch, split)
        count, label = inventory[eid]
        if len(ep.source) != count or ep.metadata['task'] != label:
            raise ValueError(f'{rel}: full source disagrees with indexed bounds or task')
        idx = labels.index(label)
        ep.metadata['task_index'] = idx
        ep.published = ep.published.set_column(ep.published.schema.get_field_index('task_index'),
                    'task_index', pa.array(np.full(len(ep.published), idx, dtype='int64')))
        return transform(ep) if transform is not None else ep

    first = prepare_one(0)
    columns = first.published.column_names

    def episodes(current):
        # Bound memory to the current episode plus one successor. Only this producer
        # touches the next MCAP while the writer independently deep-decodes all
        # current output views, writes the rows and checks their masks.
        with ThreadPoolExecutor(1) as producer:
            for eid in range(1, len(paths)):
                following = producer.submit(prepare_one, eid)
                yield current
                current = following.result()
            yield current
    features={role:dict(dtype='video',shape=output_shape(layout['shapes'][role]),names=['height','width','channels'],
                        info={'video.fps':FPS}) for role in ROLES}
    info=standard_info(FPS,lengths,features,FIELDS)
    info['custom'].update(action={'fields':FIELDS},source_split=split,publication_status='under_review',
                          required_video_size_by_role={role: output_shape(shape)[1::-1] for role,shape in layout['shapes'].items()})
    for key in VECTORS:info['features']['source.'+key]=info['features'][key].copy()
    for key in columns:
        if key not in info['features']:info['features'][key]=dict(dtype='int64',shape=[1],names=None)
    info['total_tasks']=len(labels)
    return Task(info,pa.table({'task_index':np.arange(len(labels)),'task':labels}),lengths,None,episodes(first))
