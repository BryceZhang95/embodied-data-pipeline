"""Adapter for the pinned OpenWAM InternData-A1 mirror. All poses remain in source arm-base frames."""

from pathlib import Path
import json
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from standard55_pipeline import Episode, Task, View, check
from standard55_pipeline.tables import frame_table, standard_info

REV = "cec6142756c4ce2087db7a11a890a683a9a371f3"
BOUNDS = {"genie1": 5.74, "lift2": 0.088, "split_aloha": 0.10}
QUAT = ("quaternion.w", "quaternion.x", "quaternion.y", "quaternion.z")
SINGLE = "left"


def read(p):
    return json.loads(p.read_bytes())


def layout(src):
    info = read(src / "meta/info.json")
    features = info["features"]
    robot = src.parent.name
    cams = {"head": "images.rgb.head"}
    fields = []
    meta = []
    cap = BOUNDS.get(robot)
    # The snapshot contains two distinct Franka encodings. Only accept known
    # full-scale values, never independently rescale each episode.
    if robot == "franka":
        stats = read(src / "meta/stats.json")
        maximum = float(np.max(stats["states.gripper.position"]["max"]))
        if np.isclose(maximum, 0.08, atol=1e-5):
            cap = 0.08
        elif np.isclose(maximum, 1, atol=0.001):
            cap = 1.0
        else:
            raise ValueError(f"unresolved Franka gripper variant: maximum {maximum}")
    if cap is None:
        raise ValueError(f"unknown robot {robot}")
    for side in [SINGLE] if robot == "franka" else ["left", "right"]:
        pre = "" if robot == "franka" else side + "_"
        j = 0 if side == "left" else 7
        cams[side + "_wrist"] = "images.rgb.hand" if not pre else "images.rgb.hand_" + side
        joint = pre + "joint.position"
        dim = features["states." + joint]["shape"][0]
        if not 1 <= dim <= 7:
            raise ValueError("unsupported joint dimension")
        pose = pre + "ee_to_" + pre + "armbase_pose"
        grip = pre + "gripper.position"
        for mode in ("states.", "actions."):
            if tuple(features[mode + pose]["names"]) != (
                "position.x",
                "position.y",
                "position.z",
                *QUAT,
            ):
                raise ValueError("unknown pose axes")
            if features[mode + joint]["names"] != features["states." + joint]["names"]:
                raise ValueError("joint order discrepancy")
        for slot, key, ix, unit, qty in [
            ("arm_joint", joint, list(range(j, j + dim)), "rad", "joint_position"),
            ("eef", pose, list(range(14 + j, 21 + j)), "m", "absolute_ee_pose"),
            ("gripper", grip, [28 + int(j > 0)], "1", "gripper_opening_fraction"),
        ]:
            field = dict(
                slot=side + "_" + slot,
                indices=ix,
                components=list(range(len(ix))),
                owner=info["robot_type"],
                unit=unit,
                quantity=qty,
            )
            if slot == "arm_joint":
                field["component_names"] = features["states." + joint]["names"]
            if slot == "eef":
                field.update(
                    frame=(pre + "armbase"), reference_point="source_ee", quaternion_order="xyzw"
                )
            if slot == "gripper":
                field["gripper"] = dict(mode="open_01")
            fields.append((slot, key, ix))
            meta.append(field)
    if set(cams.values()) != {k for k, v in features.items() if v["dtype"] == "video"}:
        raise ValueError("unmapped camera")
    return info, cams, fields, meta, cap


def profile(src, i, md):
    def entries(col, prov):
        return [dict(d, source=col, provenance=prov) for d in md]

    return dict(
        dataset_id="InternData-A1",
        robot_type=i["robot_type"],
        profile_id="intern-a1-" + src.parent.name,
        data_kind="robot",
        split="train",
        fps=i["fps"],
        media=dict(policy="native"),
        frames={
            d["frame"]: dict(kind="source_frame", origin=d["frame"], axes="Publisher arm-base axes")
            for d in md
            if "frame" in d
        },
        source=dict(
            id="antonia0330/InternData-A1",
            revision=REV,
            arm_layout="single_arm" if src.parent.name == "franka" else "bimanual",
            **({"single_arm_slot": SINGLE} if src.parent.name == "franka" else {}),
        ),
        time=dict(kind="published", column="timestamp", unit="s"),
        state_fields=entries("state_unified", "measured"),
        action=dict(
            mode="source",
            terminal="keep",
            fields=[
                dict(
                    d,
                    method="Publisher absolute target, or next observation for copied moving joints. Controller command provenance is unverified.",
                )
                for d in entries("action_unified", "unknown")
            ],
        ),
    )


def array(t, k):
    col = t[k].combine_chunks()
    if pa.types.is_list(col.type) or pa.types.is_fixed_size_list(col.type):
        arr = col.flatten().to_numpy(zero_copy_only=False).reshape(len(t), -1)
    else:
        arr = col.to_numpy(zero_copy_only=False).reshape(len(t), -1)
    return np.asarray(arr, dtype=np.float32)


def map_rows(t, eid, fields, cap):
    """Apply the dataset's wxyz convention, full-scale aperture and copy fallback."""
    n = len(t)
    s = np.zeros((n, 55), np.float32)
    a = np.zeros_like(s)
    mask = np.zeros_like(s)
    why = []
    copied = []
    for slot, k, ix in fields:
        x, y = (array(t, mode + "." + k) for mode in ("states", "actions"))
        if x.shape != (n, len(ix)) or x.shape != y.shape:
            raise ValueError(f"{k} source shape")
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            why.append(k + "_nonfinite")
            continue
        if slot == "eef":
            if any(np.max(abs(np.linalg.norm(z[:, 3:], axis=1) - 1)) > 1e-4 for z in (x, y)):
                why.append(k + "_quaternion_invalid")
                continue
            x = x[:, [0, 1, 2, 4, 5, 6, 3]]
            y = y[:, [0, 1, 2, 4, 5, 6, 3]]
        if slot == "gripper":
            if min(x.min(), y.min()) < -1e-6 or max(x.max(), y.max()) > cap + 1e-6:
                why.append(k + "_out_of_range")
                continue
            x = np.clip(x / cap, 0, 1)
            y = np.clip(y / cap, 0, 1)
        if slot == "arm_joint" and np.ptp(x, axis=0).max() > 0.05 and np.array_equal(x, y):
            copied.append(k)
        s[:, ix] = x
        a[:, ix] = y
        mask[:, ix] = 1
    clock = t["timestamp"].to_numpy().astype(float)
    native = frame_table(eid, clock, s, a, mask, mask)
    derived = bool(copied)
    count = n - int(derived)
    target = s[1:] if derived else a
    out = frame_table(eid, clock[:count], s[:count], target, mask[:count], mask[:count])
    return native, out, mask, why, copied


def open_task(src, subset=None):
    """Open a snapshot task. Only the QC path evaluates the 30 Hz motion policy."""
    from standard55_pipeline.adapters.intern_motion import motion_policy
    src = Path(src)
    i, cams, fields, md, cap = layout(src)
    if set(i["splits"]) != {"train"}:
        raise ValueError("source split needs explicit dispatch")
    rows = [
        r
        for p in sorted((src / "meta/episodes").rglob("*.parquet"))
        for r in pq.read_table(
            p,
            columns=[
                "episode_index",
                "length",
                "dataset_from_index",
                "dataset_to_index",
                "tasks",
                "data/chunk_index",
                "data/file_index",
                *[
                    f"videos/{k}/{suffix}"
                    for k in cams.values()
                    for suffix in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
                ],
            ],
        ).to_pylist()
    ]
    rows.sort(key=lambda r: r["episode_index"])
    lengths = {r["episode_index"]: r["length"] for r in rows}
    if (
        len(rows) != i["total_episodes"]
        or list(lengths) != list(range(len(rows)))
        or sum(lengths.values()) != i["total_frames"]
    ):
        raise ValueError("incomplete source inventory")
    if subset is not None:
        rows = [r for r in rows if r["episode_index"] in subset]
        lengths = {r["episode_index"]:r["length"] for r in rows}
    unit = "--".join(src.parts[-3:])
    tasks = pq.read_table(src / "meta/tasks.parquet")
    words = {r["task_index"]: r["task"] for r in tasks.to_pylist()}
    features = i["features"]
    info = standard_info(i["fps"], lengths, {r: features[k] for r, k in cams.items()}, md)
    info.update(robot_type=i["robot_type"], total_tasks=len(words))
    # Raw publisher columns remain available for independent rechecking.
    for k, v in features.items():
        if k not in cams.values() and k not in info["features"]:
            info["features"][k] = v
    if (
        any((src / "meta" / name).exists() for name in ("episodes.jsonl", "subtasks.parquet"))
        or "subtask_index" in features
    ):
        raise ValueError("subtask evidence present: explicit annotation mapping required")

    def episodes():
        path = table = None
        offset = 0
        for row in rows:
            eid = row["episode_index"]
            n = row["length"]
            p = src / i["data_path"].format(
                chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
            )
            if p != path:
                table = pq.ParquetFile(p).read()
                path = p
                offset = int(table["index"][0].as_py())
            t = table.slice(row["dataset_from_index"] - offset, n)
            if (
                len(t) != n
                or not np.array_equal(t["frame_index"].to_numpy(), np.arange(n))
                or not (t["episode_index"].to_numpy() == eid).all()
                or not np.array_equal(
                    t["index"].to_numpy(),
                    np.arange(row["dataset_from_index"], row["dataset_to_index"]),
                )
            ):
                raise ValueError(f"source offset mismatch {eid}")
            text = {words[int(x)] for x in np.unique(t["task_index"].to_numpy())}
            if text != set(row["tasks"]):
                raise ValueError("task text mismatch")
            native, out, mask, why, copied = map_rows(t, eid, fields, cap)
            derived = bool(copied)
            count = len(out)
            # Preserve task IDs and publisher columns, including non-action sensors.
            out = out.set_column(
                out.schema.get_field_index("task_index"),
                "task_index",
                t["task_index"].slice(0, count),
            )
            for k in t.column_names:
                if k not in out.column_names:
                    out = out.append_column(k, t[k].slice(0, count))
            views = []
            for role, key in cams.items():
                prefix = "videos/" + key + "/"
                c = row[prefix + "chunk_index"]
                f = row[prefix + "file_index"]
                v = src / i["video_path"].format(video_key=key, chunk_index=c, file_index=f)
                views.append(
                    View(
                        role, v, c, f, row[prefix + "from_timestamp"], row[prefix + "to_timestamp"]
                    )
                )
            yield Episode(
                dict(episode_index=eid, tasks=row["tasks"]),
                native,
                out,
                views,
                "next_state_after_copy" if derived else "publisher_absolute",
                next_slots=tuple(np.flatnonzero(mask[0]).tolist()) if derived else (),
                split="train",
                motion_check=motion_policy(t,unit,eid,cap,i["fps"]),
                camera=check("publisher_named_views", mapping=cams),
                effector_type="gripper",
                effector=check("publisher_range", raw_open=cap, raw_closed=0),
                annotations=check("task_text_only", subtasks="no_source_track"),
                action_evidence=dict(
                    copied_moving_joints=copied, raw_target="actions.*", quaternion_input="wxyz"
                ),
                action_status="derived_validated" if derived else "publisher_absolute",
                reasons=tuple(why),
                require_dual_pose=len(cams) == 3,
                review_wrist_spikes=True,
                language_record={
                    "action_config": [],
                    "source_episode_id": "/".join((*src.parts[-3:], str(eid))),
                },
            )

    return Task(info, tasks, lengths, None, episodes(), profile=profile(src, i, md))
