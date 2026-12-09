"""Process verified archives in independent units. Only SOURCE_PARITY.json admits a candidate."""
import concurrent.futures as cf
import fcntl
import os,sys,hashlib,json,shutil,subprocess,tempfile,time
from pathlib import Path
ROOT=Path("/mnt/sfs/public/datasets/interndata-a1")
CODE=Path("/mnt/sfs/public/code/embodied-data-pipeline-v0.1.3")
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(CODE))
import pipeline,adapter
from standard55_pipeline.engine import write_task
CONTROL=ROOT/'control'
OUT=ROOT
def put(p,data):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(data,ensure_ascii=False));t.replace(p)
def process(src,unit):
    from parity import verify
    from reviewed_motion import apply_review
    area=ROOT/'staging-v1';area.mkdir(exist_ok=True)
    stage=area/unit
    target=OUT/'standard_v3'/unit
    metrics=CONTROL/'timing'/(unit+'.json')
    history=json.loads(metrics.read_bytes()) if metrics.exists() else {}
    if not (stage/'PROCESS_COMPLETE.json').is_file():
        start=time.monotonic()
        with tempfile.TemporaryDirectory(dir=area,prefix='.stage-') as td:
            tmp=Path(td);plan=adapter.open_task(src)
            write_task(plan,unit,tmp,stage,3,video_cache=area/'.video-qc-cache')
            put(tmp/'profile.json',adapter.profile(src))
            tmp.rename(stage)
        history['stage_s']=time.monotonic()-start;put(metrics,history)
    apply_review(stage / 'episode-qc.jsonl', unit)
    if not (target/'SUCCESS.json').is_file():
        start=time.monotonic()
        pipeline.build(stage/'profile.json',OUT,unit,work=stage)
        history['publish_s']=time.monotonic()-start;put(metrics,history)
    start=time.monotonic()
    apply_review(target / 'episode-qc.jsonl', unit)
    report=verify(src,target)
    history['independent_s']=time.monotonic()-start;put(metrics,history)
    put(CONTROL/'passed'/(unit+'.json'),dict(**report,unit=unit,source=str(src),finished=time.time(),**history))
def dispatch():
    running={};seen=set(); announced=set()
    with cf.ThreadPoolExecutor(6) as pool:
        while True:
            for unit,job in list(running.items()):
                if job.done():
                    rc=job.result();print("unit",unit,rc,flush=True);del running[unit]
            mr=list((ROOT/'unpacked').glob('*/*/*/EXTRACTED.json'))
            queue=[]
            for marker in mr:
                obj=json.loads(marker.read_bytes())
                if not obj['roots'] and marker not in announced:
                    print("archive missing task metadata",marker,flush=True);announced.add(marker)
                for rel in obj['roots']:
                    src=(marker.parent/rel).resolve();unit='--'.join(src.parts[-3:])
                    if unit in seen or (CONTROL/'passed'/(unit+'.json')).is_file():continue
                    queue.append((src,unit,obj['archive']))
            # Small real units expose schema issues before long tasks fill the pool.
            queue.sort(key=lambda q: (0 if 'close_the_washingmachine' in q[1] else 1, (q[0]/'meta/info.json').stat().st_size, q[1]))
            if os.getenv('INTERN_QUEUE_ORDER') == 'reverse':
                queue.reverse()
            for src,unit,key in queue:
                if len(running)>=6:break
                seen.add(unit)
                running[unit]=pool.submit(subprocess.call,[sys.executable,str(Path(__file__).resolve()),str(src),unit])
            if (CONTROL/'DOWNLOAD_COMPLETE.json').exists() and len(mr)==len(json.loads((CONTROL/'inventory.json').read_bytes())['archives']) and not running and not queue:break
            time.sleep(3)
if __name__=='__main__':
    if len(sys.argv)==1:dispatch()
    else:
        try:
            unit = sys.argv[2]
            locks = CONTROL / "unit-locks"
            locks.mkdir(exist_ok=True)
            with (locks / unit).open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not (CONTROL / "passed" / (unit + ".json")).exists():
                    process(Path(sys.argv[1]), unit)
        except Exception as e:
            import traceback
            put(CONTROL/'issues'/(sys.argv[2]+'.json'),dict(unit=sys.argv[2],error=str(e)[:2500],trace=traceback.format_exc()[-4500:]))
            raise
