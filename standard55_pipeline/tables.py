"""Arrow helpers for adapters that start from arrays rather than v3 Parquet."""

import numpy as np
import pyarrow as pa


def frame_table(eid, clock, state, action, state_mask, action_mask, task_index=0):
    n = len(clock)
    cols = dict(
        frame_index=np.arange(n, dtype="int64"),
        episode_index=np.full(n, eid, dtype="int64"),
        timestamp=np.asarray(clock, dtype="float64"),
        task_index=np.full(n, task_index, dtype="int64"),
        index=np.arange(n, dtype="int64"),
    )
    for name, values in [
        ("state_unified", state),
        ("action_unified", action),
        ("mask_state", state_mask),
        ("mask_action", action_mask),
    ]:
        x = np.asarray(values, dtype="float32")
        if x.shape != (n, 55):
            raise ValueError(f"{name}: expected ({n}, 55), got {x.shape}")
        cols[name] = pa.FixedSizeListArray.from_arrays(pa.array(x.ravel()), 55)
    return pa.table(cols)


def standard_info(fps, lengths, video_features, state_fields):
    features = {
        k: dict(dtype="int64", shape=[1], names=None)
        for k in ("frame_index", "episode_index", "task_index", "index")
    }
    features["timestamp"] = dict(dtype="float64", shape=[1], names=None)
    for k in ("state_unified", "action_unified", "mask_state", "mask_action"):
        features[k] = dict(dtype="float32", shape=[55], names=None)
    features.update({"observation.images." + role: feature for role, feature in video_features.items()})
    return dict(
        codebase_version="v3.0",
        fps=fps,
        chunks_size=1000,
        total_episodes=len(lengths),
        total_frames=sum(lengths.values()),
        features=features,
        data_files_size_in_mb=100,
        data_path="data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        video_path="videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        custom={"state_fields": state_fields},
    )
