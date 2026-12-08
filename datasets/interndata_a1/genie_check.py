"""Direct range test on untouched Genie1 source; compare episode IDs with the public QC."""
import json
import time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from status import ROOT, CONTROL, load
UNIT="basic_tasks--genie1--take_shelf_items_to_cart_left_arm_part1"
def scan(src):
    fields=[role+"."+side+"_gripper.position" for side in ("left","right") for role in ("states","actions")]
    flags={};minimum={}
    for f in sorted((src/'data').rglob('*.parquet')):
        t=pq.ParquetFile(f).read(columns=["episode_index",*fields])
        ids=t["episode_index"].to_numpy()
        for k in fields:
            v=np.asarray(t[k].to_pylist()).reshape(-1)
            bad=(v < -1e-6)|(v>5.74+1e-6)
            minimum[k]=float(min(minimum.get(k,np.inf),v.min()))
            for i in np.unique(ids[bad]):
                flags.setdefault(int(i),set()).add(k.split('.',1)[1]+'_out_of_range')
    return flags,minimum
if __name__=='__main__':
    src=ROOT/'unpacked'/Path(*UNIT.split('--'))
    marker=load(src/'EXTRACTED.json')
    src=src/marker['roots'][0]
    expected,minimum=scan(src)
    dest=ROOT/'candidates-v1/standard_v3'/UNIT
    while not (dest/'SUCCESS.json').exists():time.sleep(12)
    actual={}
    for line in (dest/'episode-qc.jsonl').open():
        record=json.loads(line)
        reasons={r for r in record["exclusion_reasons"] if r.endswith('_gripper.position_out_of_range')}
        if reasons:
            assert not record["is_trainable"]
            actual[record['episode_index']]=reasons
    assert actual==expected
    (CONTROL/'benchmark/genie-range-parity.json').write_text(json.dumps(dict(unit=UNIT,
        episodes=load(src/'meta/info.json')['total_episodes'],flagged=len(actual),exact_ids_and_sides=True,
        raw_minimum=minimum,flagged_episode_ids=sorted(actual))))
