"""Package per-episode JSONL from a dataset adapter into paired QC Parquet files."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import pyarrow as pa
import pyarrow.parquet as pq
from release_io import CHECKS,KEY,FIELDS,EP_SCHEMA,QC_SCHEMA,identity,validate

def pack(src,out):
    if out.exists(): raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        staged=Path(tmp)/'meta';staged.mkdir()
        with pq.ParquetWriter(staged/'episodes.parquet',EP_SCHEMA,compression='zstd') as ew, pq.ParquetWriter(staged/'checks.parquet',QC_SCHEMA,compression='zstd') as cw:
            seen=set();episodes=[];checks=[]
            def flush():
                ew.write_table(pa.Table.from_pylist(episodes,schema=EP_SCHEMA))
                cw.write_table(pa.Table.from_pylist(checks,schema=QC_SCHEMA))
                episodes.clear();checks.clear()
            for line in src.open():
                r=json.loads(line); key=identity(r)
                validate(key,r)
                if key in seen: raise ValueError(f"Duplicate {key}")
                seen.add(key);episodes.append({k:r[k] for k in (*KEY,*FIELDS)})
                for n in CHECKS:
                    v=r["qc_results"][n]
                    checks.append(dict(zip(KEY,key))|dict(check_name=n,status=v['status'],
                        result_json=json.dumps(v['result'],ensure_ascii=False,allow_nan=False)))
                if len(episodes)==256: flush()
            if episodes: flush()
            if not seen: raise ValueError("Empty input")
        staged.rename(out)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('jsonl',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();pack(a.jsonl,a.output)
