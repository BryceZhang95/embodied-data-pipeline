"""Stream one record per affected episode. Inputs are completed ABC/YAM checkpoint directories."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def scan(part):
    with (part / "PROCESS_COMPLETE.json").open() as stream:
        expected = json.load(stream)
    seen, failures = set(), {}
    frames = 0
    columns = [
        "episode_index",
        "frame_index",
        "state_unified",
        "action_unified",
        "mask_state",
        "mask_action",
    ]
    for shard in sorted((part / "standard_v3/data").glob("chunk-*/file-*.parquet")):
        with pq.ParquetFile(shard) as pf:
            for batch in pf.iter_batches(batch_size=8192, columns=columns):
                eid, local = (batch[k].to_numpy() for k in columns[:2])
                seen.update(np.unique(eid).tolist())
                frames += len(eid)
                for field in ("state", "action"):

                    def grips(key):
                        return batch[key].flatten().to_numpy().reshape(-1, 55)[:, 28:30]

                    values = grips(field + "_unified")
                    bad = (grips("mask_" + field) == 1) & (
                        ~np.isfinite(values) | (values < 0) | (values > 1)
                    )
                    for episode in np.unique(eid[bad.any(axis=1)]):
                        for slot, side in enumerate(("left", "right")):
                            mask = (eid == episode) & bad[:, slot]
                            if mask.any():
                                record = failures.setdefault(int(episode), {}).setdefault(
                                    field + "." + side,
                                    {"first_frame": int(local[mask][0]), "count": 0},
                                )
                                record["count"] += int(mask.sum())
    if frames != expected["frames"] or len(seen) != expected["episodes"]:
        raise ValueError(f"Physical coverage differs from receipt: {part}")
    return {
        "unit": part.name,
        "episodes": len(seen),
        "affected": len(failures),
        "by_episode": failures,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parts", type=Path, nargs="+")
    for part in p.parse_args().parts:
        print(json.dumps(scan(part)), flush=True)
