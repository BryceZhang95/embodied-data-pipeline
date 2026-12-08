"""Download the pinned ModelScope LFS objects. A verified receipt makes each archive ready."""
import concurrent.futures as cf
import fcntl, hashlib, json, os, re, subprocess, sys, time
from collections import defaultdict
from pathlib import Path
import requests

ROOT = Path("/mnt/sfs/public/datasets/interndata-a1")
OPS = ROOT / "control"
INDEX = Path("/opt/interndata-a1/inventory")
REV = "cec6142756c4ce2087db7a11a890a683a9a371f3"
API = "https://modelscope.cn/api/v1/datasets/antonia0330/InternData-A1/repo"
SOURCE = ROOT / "source" / REV

def atomic(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False))
    tmp.replace(p)

def inventory():
    ls = subprocess.check_output(["git","-C",str(INDEX),"ls-tree","-r",REV],text=True)
    rows = []
    for line in ls.splitlines():
        obj, key = line.split("\t",1)
        if not key.endswith(".tar.gz"): continue
        p = subprocess.check_output(["git","-C",str(INDEX),"cat-file","-p",obj.split()[-1]],text=True)
        sha, size = re.search(r"oid sha256:(\w+)\nsize (\d+)",p).groups()
        rows.append(dict(path=key,sha=sha,size=int(size)))
    assert rows and len({r["path"] for r in rows})==len(rows)
    return rows

def fetch(row):
    key=row["path"]; target=SOURCE/key; ready=OPS/"downloaded"/(key+".json")
    if ready.is_file() and target.is_file() and target.stat().st_size==row["size"]: return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial=target.with_suffix(".partial")
    for attempt in range(8):
        try:
            off=partial.stat().st_size if partial.exists() else 0
            if off>row["size"]: raise ValueError("oversize partial")
            if off<row["size"]:
                with requests.get(API,params=dict(Revision=REV,FilePath=key),headers={"Range":f"bytes={off}-","Accept-Encoding":"identity"},stream=True,timeout=(15,90)) as response:
                    response.raise_for_status()
                    if response.status_code==206:
                        if response.headers.get("Content-Range","").split("/")[0] != f"bytes {off}-{row['size']-1}":
                            raise ValueError("unexpected partial response")
                    elif response.status_code==200: off=0
                    else: raise ValueError(f"unexpected HTTP {response.status_code}")
                    with partial.open("ab" if off else "wb") as out:
                        for block in response.iter_content(2<<20): out.write(block)
            if partial.stat().st_size!=row["size"]: raise ValueError("incomplete payload")
            with partial.open("rb") as fi: actual=hashlib.file_digest(fi,"sha256").hexdigest()
            if actual!=row["sha"]:
                partial.unlink()
                raise ValueError("payload failed SHA-256")
            partial.replace(target)
            atomic(ready,dict(**row,revision=REV,finished=time.time()))
            print("ready",key,flush=True)
            return
        except Exception as e:
            print("retry",key,attempt,type(e).__name__,str(e).split(" for url:")[0][:170],flush=True)
            time.sleep(min(30,2**attempt))
    raise RuntimeError(key)

if __name__=="__main__":
    OPS.mkdir(parents=True,exist_ok=True)
    lock=(OPS/"download.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=inventory()
    atomic(OPS/"inventory.json",dict(revision=REV,archives=rows,bytes=sum(x["size"] for x in rows)))
    groups=defaultdict(list)
    for row in sorted(rows,key=lambda x:x["size"]): groups[row["path"].split("/")[1]].append(row)
    first=[g.pop(0) for g in groups.values()]
    with cf.ThreadPoolExecutor(16) as executor:
        jobs=[executor.submit(fetch,row) for row in first+sorted((r for group in groups.values() for r in group),key=lambda x:x["size"])]
        for job in cf.as_completed(jobs): job.result()
    atomic(OPS/"DOWNLOAD_COMPLETE.json",dict(revision=REV,archives=len(rows),bytes=sum(r["size"] for r in rows)))
