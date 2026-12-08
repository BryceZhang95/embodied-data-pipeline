"""Reconcile every pinned archive and published source episode before reporting full coverage."""
import json
import time
from collections import Counter
from pathlib import Path
from status import ROOT, CONTROL, load

def reconcile():
    inventory=load(CONTROL/'inventory.json')["archives"]
    reasons=Counter()
    totals=Counter()
    per_robot={}
    missing=[]
    seen=set()
    for obj in inventory:
        key=obj['path']
        marker=ROOT/'unpacked'/key.removesuffix('.tar.gz')/'EXTRACTED.json'
        if not marker.is_file():
            missing.append(key)
            continue
        archive=load(marker)
        assert archive['sha']==obj['sha'] and archive['archive']==key and archive['roots']
        for rel in archive['roots']:
            src=(marker.parent/rel).resolve()
            unit='--'.join(src.parts[-3:])
            if unit in seen: raise ValueError(f'duplicate unit {unit}')
            seen.add(unit)
            qual=CONTROL/'qualified'/(unit+'.json')
            if not qual.is_file():
                missing.append(unit)
                continue
            data=load(CONTROL/'passed'/(unit+'.json'))
            assert Path(data['source']).samefile(src)
            candidate=ROOT/'candidates-v1'/'standard_v3'/unit
            assert load(qual)['manifest_sha256']==load(candidate/'SUCCESS.json')['manifest_sha256']
            info=load(src/'meta/info.json')
            c=Counter(units=1,source_frames=info['total_frames'],episodes=info['total_episodes'],published_frames=data['frames'])
            assert c['episodes']==data['episodes'] and info['fps']==30
            with (candidate/'episode-qc.jsonl').open() as f:
                for line in f:
                    ep=json.loads(line);lo,hi=ep['qc_results']['window']['result']['training_window']
                    if ep['is_trainable']:
                        c['trainable_episodes']+=1
                        c['trainable_window_frames']+=hi-lo
                    else:reasons.update(ep['exclusion_reasons'])
            assert c['trainable_episodes']==data['eligible']
            totals.update(c)
            per_robot.setdefault(src.parent.name,Counter()).update(c)
    return dict(complete=not missing and totals['source_frames']==271100392,missing=missing,
                source_frames_expected=271100392,totals=totals,per_robot=per_robot,exclusion_reason_counts=reasons,
                source_hours=totals['source_frames']/108000,trainable_window_hours=totals['trainable_window_frames']/108000)
if __name__=='__main__':
    while True:
        progress=load(CONTROL/'progress.json')
        if progress['extracted']==progress['total_archives'] and progress['passed']+len(progress['failed_units'])>=progress['extracted_units']:
            report=reconcile()
            temp=CONTROL/'closeout.tmp'
            temp.write_text(json.dumps(report,indent=2))
            temp.replace(CONTROL/'closeout.json')
            if report['complete']: break
            time.sleep(300)
        else:time.sleep(60)
