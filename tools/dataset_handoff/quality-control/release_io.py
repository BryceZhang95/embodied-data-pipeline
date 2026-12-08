"""Interchange for dataset QC adapters and the database publisher."""
import json
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

CHECKS = ("integrity", "camera", "window", "wrist_pose", "action_target", "motion", "effector", "annotations")
FIELDS = ("is_trainable", "split", "effector_type", "exclusion_reasons")
KEY = ("lerobot_path", "episode_index")
EP_SCHEMA = pa.schema([("lerobot_path",pa.string()),("episode_index",pa.int64()),
    ("is_trainable",pa.bool_()),("split",pa.string()),("effector_type",pa.string()),
    ("exclusion_reasons",pa.list_(pa.string()))])
QC_SCHEMA = pa.schema(list(EP_SCHEMA)[:2]+[pa.field(n,pa.string()) for n in ("check_name","status","result_json")])

def identity(row):
    return tuple(row[k] for k in KEY)

def validate(key, values):
    path,idx=key
    if not isinstance(path,str) or not path or type(idx) is not int or idx<0:
        raise ValueError(f"Invalid episode key: {key}")
    ok,split=values["is_trainable"],values["split"]
    reasons=values["exclusion_reasons"]
    if type(ok) is not bool or split not in ("train","validation",None) or (ok and split is None):
        raise ValueError(f"{key}: invalid eligibility/split")
    if not isinstance(reasons,list) or any(not isinstance(r,str) or not r for r in reasons) or len(set(reasons))!=len(reasons) or ok==bool(reasons):
        raise ValueError(f"{key}: exclusions must explain eligibility; first entry is first blocking gate")
    if not isinstance(values["effector_type"],str) or not values["effector_type"]:
        raise ValueError(f"{key}: missing effector label")
    checks=values["qc_results"]
    if set(checks)!=set(CHECKS):
        raise ValueError(f"{key}: expected eight distinct QC checks")
    for name,v in checks.items():
        if not isinstance(v.get("status"),str) or not v["status"] or not isinstance(v.get("result"),dict):
            raise ValueError(f"{key}: invalid {name} detail")

    mask_check = checks['integrity']['result'].get('episode_masks')
    if mask_check is not None:
        failed = not mask_check['ok']
        if failed != ('episode_mask_not_constant' in reasons) or (failed and (ok or split is not None)):
            raise ValueError(f'{key}: mask check contradicts eligibility, split or exclusion reasons')

def batches(meta):
    eps=pq.ParquetFile(Path(meta)/"episodes.parquet")
    qc=pq.ParquetFile(Path(meta)/"checks.parquet")
    if eps.num_row_groups!=qc.num_row_groups:
        raise ValueError("Paired row group count differs; use pack.py")
    seen=set()
    for group in range(eps.num_row_groups):
        evidence={}
        for row in qc.read_row_group(group).to_pylist():
            key=identity(row); checks=evidence.setdefault(key,{})
            name=row["check_name"]
            if name in checks: raise ValueError(f"Repeated {key} / {name}")
            checks[name]={"status":row["status"],"result":json.loads(row["result_json"])}
        batch=[]
        for row in eps.read_row_group(group,columns=[*KEY,*FIELDS]).to_pylist():
            key=identity(row)
            if key in seen: raise ValueError(f"Duplicate {key}")
            seen.add(key)
            values={k:row[k] for k in FIELDS}
            values["qc_results"]=evidence.pop(key)
            validate(key,values)
            batch.append((key,values))
        if evidence: raise ValueError("Unmatched QC rows")
        yield batch
    if not seen: raise ValueError("No episodes")
