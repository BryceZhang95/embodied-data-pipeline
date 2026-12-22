"""Minimal raw data adapter. Six joints (degrees), jaw width (mm) and a close command."""

import json

import numpy as np
import pyarrow as pa

from standard55_pipeline import Task, View, check
from standard55_pipeline.adapters.example_npz import download_task as download_task
from standard55_pipeline.tables import standard_info
from standard55_pipeline.transform import map_episode, profile_for


def open_task(source):
    catalog = json.loads((source / "episodes.json").read_bytes())
    fps, rows = catalog["fps"], catalog["episodes"]
    lengths = {r["id"]: r["frames"] for r in rows}
    fields = [
        dict(
            slot="left_arm_joint",
            owner="demo",
            source="joint_deg",
            source_unit="deg",
            unit="rad",
            quantity="joint_position",
            provenance="measured",
            component_names=[f"j{i}" for i in range(6)],
        ),
        dict(
            slot="left_gripper",
            owner="demo",
            source="width_mm",
            unit="1",
            quantity="gripper_opening_fraction",
            provenance="measured",
            gripper=dict(mode="width", closed=0, open=80, unit="mm"),
        ),
    ]
    command = {
        **fields[1],
        "source": "command_closed",
        "provenance": "commanded",
        "gripper": {"mode": "closed_01"},
    }
    profile = profile_for(
        dataset="demo",
        robot="demo",
        revision="fixture-v1",
        fps=fps,
        split="train",
        state_fields=fields,
        commands=[command],
        next_state=["left_arm_joint"],
    )
    camera = dict(
        dtype="video",
        shape=catalog["shape"],
        names=["height", "width", "channels"],
        info={"video.fps": fps},
    )
    head = source / "head.mp4"
    info = standard_info(fps, lengths, {"head": camera}, fields)

    def episodes():
        for row in rows:
            eid, start, n = row["id"], row["first_frame"], row["frames"]
            with np.load(source / f"{eid}.npz", allow_pickle=False) as data:
                raw = pa.table(
                    {
                        "joint_deg": pa.FixedSizeListArray.from_arrays(
                            pa.array(data["joint_deg"].ravel()), 6
                        ),
                        "width_mm": data["width_mm"],
                        "command_closed": data["command_closed"],
                    }
                )
                yield map_episode(
                    raw,
                    profile,
                    episode_index=eid,
                    timestamp=data["timestamp"],
                    task="reach",
                    views=[View("head", head, 0, 0, start / fps, (start + n) / fps)],
                    segments=[],
                    effector_type="gripper",
                    split="train",
                    camera=check("fixture_head"),
                    effector=check("fixture_80mm"),
                    annotations=check("task_text_only"),
                    action_status="source_mapped",
                )

    tasks = pa.table({"task_index": [0], "task": ["reach"]})
    return Task(info, tasks, lengths, [head], episodes(), profile=profile)
