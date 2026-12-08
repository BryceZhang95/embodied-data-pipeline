"""Record cumulative bytes, verified receipts and independent training parity while workers run."""
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path("/mnt/sfs/public/datasets/interndata-a1")
CONTROL = ROOT / "control"

def load(p):
    return json.loads(p.read_bytes())

def progress():
    inventory = load(CONTROL / "inventory.json")
    verified = [load(p) for p in (CONTROL / "downloaded").glob("*/*/*.json")]
    sizes = [p.stat().st_size for p in (ROOT / "source" / inventory["revision"]).glob("*/*/*.partial") if p.exists()]
    good = [load(p) for p in (CONTROL / "passed").glob("*.json")]
    markers = [load(p) for p in (ROOT / "unpacked").glob("*/*/*/EXTRACTED.json")]
    required_units = sum((len(m["roots"]) for m in markers), 0)
    bad = {p.stem for p in (CONTROL / "issues").glob("*.json")} - {p["unit"] for p in good}
    total = len(inventory["archives"])
    verified_bytes = sum(d["size"] for d in verified)
    totals = {k:sum(p[k] for p in good) for k in ("episodes","eligible","frames","training_anchors","rgb_probes","source_next_equal","source_next_comparisons")}
    return dict(time=time.time(), download_bytes=min(inventory["bytes"],verified_bytes+sum(sizes)), verified_bytes=verified_bytes,
                total_bytes=inventory["bytes"], verified_archives=len(verified), total_archives=total,
                extracted=len(markers), extracted_units=required_units, passed=len(good), failed_units=sorted(bad),
                passed_by_robot=dict(Counter(p["unit"].split("--")[1] for p in good)), **totals,
                complete=(len(verified)==len(markers)==total and required_units==len(good) and all(m['roots'] for m in markers) and not bad))

def main():
    path = CONTROL / "progress.json"
    history=CONTROL / "progress.jsonl"
    while True:
        try:
            p=progress()
        except FileNotFoundError:
            time.sleep(2)
            continue
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(p))
        tmp.replace(path)
        with history.open("a") as f: print(json.dumps(p),file=f)
        if p["complete"] or "--once" in sys.argv:break
        time.sleep(60)
if __name__=="__main__":main()
