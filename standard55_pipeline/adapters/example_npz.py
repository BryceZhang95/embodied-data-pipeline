"""Example source: NPZ episodes in Standard55 order with one shared head video."""

import json
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pyarrow as pa

from standard55_pipeline import Episode, Task, View
from standard55_pipeline.ingest import download_file
from standard55_pipeline.tables import frame_table, standard_info


def download_task(remote, task, destination):
    """Optional. Download the same directory structure used by local open_task."""
    base = remote.rstrip("/") + "/" + quote(task, safe="") + "/"
    download_file(base + "episodes.json", destination / "episodes.json")
    catalog = json.loads((destination / "episodes.json").read_bytes())
    for row in catalog["episodes"]:
        filename = f"{int(row['id'])}.npz"
        download_file(base + filename, destination / filename, sha256=row.get("sha256"))
    download_file(base + "head.mp4", destination / "head.mp4", sha256=catalog.get("video_sha256"))


def open_task(source):
    catalog = json.loads((source / "episodes.json").read_text())
    fps = catalog["fps"]
    rows = catalog["episodes"]
    lengths = {row["id"]: row["frames"] for row in rows}
    head = source / "head.mp4"
    feature = dict(
        dtype="video",
        shape=catalog["shape"],
        names=["height", "width", "channels"],
        info={"video.fps": fps},
    )
    fields = [dict(slot="left_arm_joint", quantity="joint_position", unit="rad")]
    info = standard_info(fps, lengths, {"head": feature}, fields)
    info["total_episodes"] = len(rows)

    def read():
        for row in rows:
            eid, n = row["id"], row["frames"]
            with np.load(source / f"{eid}.npz", allow_pickle=False) as data:
                t = frame_table(
                    eid,
                    data["timestamp"],
                    data["state"],
                    data["action"],
                    data["mask_state"],
                    data["mask_action"],
                )
            meta = dict(episode_index=eid, tasks=["example"], task_index=0, task="example")
            view = View("head", head, 0, 0, row["first_frame"] / fps, (row["first_frame"] + n) / fps)
            # This example preserves native absolute commands and holds publication for review.
            yield Episode(
                meta, t, t, [view], action_kind="publisher_absolute",
                language_record={"action_config": [dict(start_frame=2,end_frame=9,action_text="reach")] if eid==0 else []},
                reasons=("pending_manual_review",)
            )

    tasks = pa.table({"task_index": [0], "task": ["example"]})
    profile = Path(__file__).resolve().parents[2] / "examples/npz-profile.json"
    return Task(info, tasks, lengths, [head], read(), profile=json.loads(profile.read_bytes()))
