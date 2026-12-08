"""Validate frozen episode admission against actual action windows. Never updates membership."""
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

QC = Path(__file__).resolve().parents[1]/"tools/dataset_handoff/quality-control"
sys.path.insert(0, str(QC))
from release_io import identity, validate
from methods.episode_masks import matrix


def audit_training(root, ledger):
    records = {}
    declared_roots = set()
    with ledger.open() as stream:
        for line in stream:
            row = json.loads(line)
            path, eid = identity(row)
            validate((path, eid), row)
            declared_roots.add(path)
            if eid in records:
                raise ValueError(f"duplicate ledger episode {eid}")
            records[eid] = row
    if len(declared_roots) != 1 or Path(next(iter(declared_roots))).name != root.name:
        raise ValueError("ledger must refer to this single published unit")
    lengths = {}
    for p in sorted((root/"meta/episodes").glob("chunk-*/file-*.parquet")):
        for row in pq.read_table(p, columns=["episode_index", "length"]).to_pylist():
            eid = row["episode_index"]
            if eid in lengths:
                raise ValueError(f"duplicate official episode {eid}")
            lengths[eid] = row["length"]
    if not lengths or lengths.keys() != records.keys():
        raise ValueError("QC ledger and official episode membership differ")
    index = {}
    with (root/"meta/unified_train_index.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            eid = row["episode_index"]
            if eid in index or eid not in records:
                raise ValueError(f"unknown or duplicate window: {eid}")
            index[eid] = row
    for eid, rec in records.items():
        if rec["is_trainable"] and (eid not in index or index[eid]["window"] != rec["qc_results"]["window"]["result"]["training_window"]):
            raise ValueError(f"episode {eid}: loader window differs from QC")
    seen = set()
    active = None
    at = 0
    issues = {}
    counts = {"train": 0, "validation": 0, "excluded": 0}
    for p in sorted((root/"data").glob("chunk-*/file-*.parquet")):
        with pq.ParquetFile(p) as shard:
            for batch in shard.iter_batches(batch_size=8192, columns=["episode_index","frame_index","mask_state","mask_action"]):
                ids, f = [batch.column(i).to_numpy() for i in (0,1)]
                ms, ma = [matrix(batch.column(i)) for i in (2,3)]
                cuts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1])+1, len(ids)]
                for i,j in zip(cuts, cuts[1:]):
                    if i == j:
                        continue
                    eid = int(ids[i])
                    if eid != active:
                        if active is not None and at != lengths[active]:
                            raise ValueError(f"episode {active}: wrong row count")
                        if eid in seen or eid not in lengths:
                            raise ValueError(f"unexpected or interleaved episode {eid}")
                        active, at, state_bits = eid, 0, None
                        seen.add(eid)
                        row = records[eid]
                        trainable = row["is_trainable"]
                        counts[row["split"] if trainable else "excluded"] += 1
                        if trainable:
                            lo, hi = row["qc_results"]["window"]["result"]["training_window"]
                            if not (type(lo) is int and type(hi) is int and 0 <= lo < hi-1 < lengths[eid]):
                                raise ValueError(f"episode {eid}: invalid training window {(lo,hi)}")
                    stop = at + j-i
                    if not np.array_equal(f[i:j], np.arange(at, stop)):
                        raise ValueError(f"episode {eid}: frame index discontinuity")
                    if trainable:
                        # The final observation of a window has no following action anchor.
                        a, b = max(at,lo), min(stop,hi)
                        if a < b:
                            states = ms[i+a-at:i+b-at]
                            if state_bits is None:
                                state_bits = states[0].copy()
                            targets = ma[i+a-at:i+min(b,hi-1)-at]
                            if not (np.isin(state_bits,[0,1]).all() and (states == state_bits).all()
                                    and (targets == state_bits).all()):
                                issues[str(eid)] = "nonbinary, changing or unpaired effective masks"
                    at = stop
    if seen != records.keys() or at != lengths[active]:
        raise ValueError("incomplete physical episode coverage")
    return {"counts": counts, "episodes": len(seen), "issues": issues, "passed": not issues}
