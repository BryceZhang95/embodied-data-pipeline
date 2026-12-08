"""Reproduce the dated metadata survey; use audit --deep for a full release check."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from release.audit import inspect_unit

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--sample-staged",type=int,metavar="N")
    args=parser.parse_args()
    paths=sorted(p for p in args.root.iterdir() if not p.name.startswith("."))
    if args.sample_staged:
        inputs=islice((p/"standard_v3" for p in paths if (p/"PROCESS_COMPLETE.json").is_file()),args.sample_staged)
    else:
        inputs=(p for p in paths if p.is_dir())
    with ThreadPoolExecutor(12) as pool:
        results=list(pool.map(inspect_unit,inputs))
    print(json.dumps(dict(units=len(results),episodes=sum(r.get("episodes",0) for r in results),
                          findings=Counter(k for r in results for k in r["issues"])),indent=2))
