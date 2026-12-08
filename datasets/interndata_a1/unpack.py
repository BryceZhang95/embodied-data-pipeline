import json, os, shutil, tarfile, tempfile, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from download import ROOT,OPS,SOURCE,REV,atomic

def unpack(row):
    key=row['path']; dest=ROOT/'unpacked'/key.removesuffix('.tar.gz')
    marker=dest/'EXTRACTED.json'
    if marker.is_file(): return
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.extract-') as tmp:
        directory=Path(tmp)/'unit';directory.mkdir()
        with tarfile.open(SOURCE/key, 'r|gz') as tf:
            for m in tf:
                path=Path(m.name)
                if path.is_absolute() or '..' in path.parts or not (m.isfile() or m.isdir()):
                    raise ValueError(f"unsafe archive member {m.name}")
                if m.isdir():continue
                target=directory/path;target.parent.mkdir(parents=True,exist_ok=True)
                with tf.extractfile(m) as src,target.open('xb') as out:shutil.copyfileobj(src,out,1<<20)
        roots=sorted(str(p.parent.parent.relative_to(directory)) for p in directory.rglob('meta/info.json'))
        atomic(directory/'EXTRACTED.json',dict(archive=key,sha=row['sha'],roots=roots,finished=time.time()))
        directory.rename(dest)
    print("extracted",key,roots,flush=True)

if __name__=='__main__':
    done=set()
    while True:
        src=sorted((OPS/'downloaded').rglob('*.json'))
        with ThreadPoolExecutor(4) as ex:
            jobs={ex.submit(unpack,json.loads(p.read_bytes())):p for p in src if p not in done}
            for job in as_completed(jobs):
                job.result();done.add(jobs[job])
        if (OPS/'DOWNLOAD_COMPLETE.json').exists() and len(done)==len(json.loads((OPS/'inventory.json').read_bytes())['archives']):break
        time.sleep(3)
