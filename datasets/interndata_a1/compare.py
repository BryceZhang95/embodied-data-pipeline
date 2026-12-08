"""Run the same real source through both releases and compare the training payload."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
ROOT = Path("/mnt/sfs/public/datasets/interndata-a1")
UNIT = "articulation_tasks--lift2--heat_the_food_in_the_microwave"
AREA = ROOT / "control/benchmark"
def run(version):
    sys.path.insert(0, "/mnt/sfs/public/code/embodied-data-pipeline-v" + version)
    import adapter, pipeline
    from parity import verify
    from standard55_pipeline.engine import write_task
    src = Path(json.loads((ROOT / "control/passed" / (UNIT + ".json")).read_text())["source"])
    base = AREA / version
    work = base / "stage" / UNIT
    old = base / "standard_v3" / UNIT
    if (old / "SUCCESS.json").exists():
        start = time.monotonic()
        parity = verify(src, old)
        profile_time = (work / "profile.json").stat().st_mtime
        end = (old / "SUCCESS.json").stat().st_mtime
        # Directories may be updated later. The benchmark base directory birth is recorded by statx.
        begin = float(subprocess.check_output(["stat","-c","%W",str(base)],text=True))
        if not begin:
            begin = (base / "stage").stat().st_mtime
        (base / "result.json").write_text(json.dumps(dict(stage=profile_time-begin,publish=end-profile_time,
            timing_method="filesystem boundaries for first run, one-second start precision",independent=time.monotonic()-start,**parity)))
        return
    work.mkdir(parents=True)
    t = time.monotonic()
    opts = {"video_cache": base / "empty-cache"} if version == "0.1.3" else {}
    write_task(adapter.open_task(src), UNIT, work, work, 3, **opts)
    profile = work / "profile.json"
    profile.write_text(json.dumps(adapter.profile(src)))
    a = time.monotonic()
    out = pipeline.build(profile, base, UNIT, work=work)
    b = time.monotonic()
    parity = verify(src, out)
    (base / "result.json").write_text(json.dumps(dict(stage=a-t,publish=b-a,independent=time.monotonic()-b,**parity)))
def compare():
    import pyarrow.parquet as pq
    def lines(p): return [json.loads(x) for x in p.read_text().splitlines()]
    a,b = [AREA / v / "standard_v3" / UNIT for v in ("0.1.2","0.1.3")]
    for key in ("meta/unified_train_index.jsonl", "meta/episodes.jsonl","episode-qc.jsonl"):
        x,y = lines(a/key),lines(b/key)
        for items, root in ((x,a),(y,b)):
            for row in items:
                if "lerobot_path" in row:
                    assert Path(row.pop("lerobot_path")).resolve() == root.resolve()
                for ref in row.get("source_data", []):
                    source=Path(ref["path"])
                    assert source.is_file()
                    ref["path"]=str(source.relative_to((root.parents[1]/"stage"/UNIT).resolve()))
        assert x==y, key
    af, bf = [sorted(p.relative_to(v) for p in (v/'data').rglob('*.parquet')) for v in (a,b)]
    assert af==bf
    for fn in af: assert pq.ParquetFile(a/fn).read().equals(pq.ParquetFile(b/fn).read()),fn
    (AREA/'comparison.json').write_text(json.dumps(dict(unit=UNIT,all_parquet_columns_equal=True,index_qc_language_equal=True,versions={v: json.loads((AREA/v/'result.json').read_text()) for v in ('0.1.2','0.1.3')})))
if __name__ == "__main__":
    if sys.argv[1:]: run(sys.argv[1])
    else:
        for ver in ("0.1.2","0.1.3"):
            if not (AREA/ver/'result.json').exists():
                subprocess.run([sys.executable,__file__,ver],check=True)
        compare()
