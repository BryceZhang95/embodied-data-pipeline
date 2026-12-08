"""Independent checks on release metadata and statistics, alongside the original v2 frame validator."""
import json
import numpy as np
import pyarrow.parquet as pq


def check_metadata(root):
    from common import Stats, values
    stats = Stats()
    for shard in sorted((root/"data").glob("chunk-*/file-*.parquet")):
        with pq.ParquetFile(shard) as pf:
            for batch in pf.iter_batches(batch_size=8192, columns=["state_unified","mask_state","action_unified","mask_action"]):
                for target in ("state", "action"):
                    col = target + "_unified"
                    stats.add(col, values(batch[col]), values(batch["mask_"+target]))
    recorded = json.loads((root/"meta/stats.json").read_bytes())
    for col, expected in stats.export().items():
        for key, data in expected.items():
            observed = np.asarray(recorded[col][key])
            if observed.shape != (55,) or not np.allclose(observed, data, rtol=1e-5, atol=1e-7):
                raise ValueError(f"meta/stats.json: {col}.{key} differs from masked rows")
    with (root/"meta/episodes.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            for key in ("source_episode_id","profile_id","split","split_group_uid","source_time","action_config"):
                if key not in row:
                    raise ValueError(f"episode {row.get('episode_index')}: missing {key}")
