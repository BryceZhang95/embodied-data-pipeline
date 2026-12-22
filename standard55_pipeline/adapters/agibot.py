"""Map legacy AgiBot canonical_55d sources to the shared Standard55 contract."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from standard55_pipeline import Episode, Task, View, check
from standard55_pipeline.quality import matrices
from standard55_pipeline.adapters.profiles import dual_profile

CAMERAS = {"head": "head", "hand_left": "left_wrist", "hand_right": "right_wrist"}
FIELDS = [
    dict(slot=f"{side}_{group}", quantity=quantity, unit=unit)
    for side in ("left", "right")
    for group, quantity, unit in [
        ("arm_joint", "joint_position", "rad"),
        ("eef", "absolute_ee_pose", "m"),
        ("gripper", "gripper_openness", "fraction"),
    ]
]


def episodes(src, files=None):
    parts = []
    current = None
    for path in sorted(files or (src / "data").rglob("*.parquet")):
        with pq.ParquetFile(path) as pf:
            for batch in pf.iter_batches(batch_size=4096):
                table = pa.Table.from_batches([batch])
                ids = table["episode_index"].to_numpy()
                cuts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
                for lo, hi in zip(cuts[:-1], cuts[1:]):
                    key = int(ids[lo])
                    if parts and key != current:
                        yield current, pa.concat_tables(parts)
                        parts = []
                    current = key
                    parts.append(table.slice(int(lo), int(hi - lo)))
    if parts:
        yield current, pa.concat_tables(parts)


def put(table, key, arr):
    if arr.ndim == 2:
        values = pa.FixedSizeListArray.from_arrays(pa.array(arr.ravel()), arr.shape[1])
    else:
        values = pa.array(arr)
    return table.set_column(table.schema.get_field_index(key), key, values)


def cameras(src, row):
    selected = []
    for old, role in CAMERAS.items():
        prefix = f"videos/observation.images.{old}/"
        chunk, file = row[prefix + "chunk_index"], row[prefix + "file_index"]
        path = src / prefix / f"chunk-{chunk:03}/file-{file:03}.mp4"
        selected.append(
            View(role, path, chunk, file, row[prefix + "from_timestamp"], row[prefix + "to_timestamp"])
        )
    return selected


def opening(raw):
    """AgiBotWorld actuator endpoints adopted by Cosmos: 35 open, 120 closed."""
    return np.clip((120.0 - raw) / 85.0, 0.0, 1.0)


def mapped_episodes(src, metadata, views, inventory, limits, camera, pose_review):
    files = {src / "data" / f"chunk-{r['data/chunk_index']:03}/file-{r['data/file_index']:03}.parquet"
             for r in metadata.values()}
    for eid, table in episodes(src, files):
        if eid not in metadata:
            continue
        row = metadata[eid]
        if not np.array_equal(
            table["index"].to_numpy(), np.arange(row["dataset_from_index"], row["dataset_to_index"])
        ):
            raise ValueError(f"{eid}: inconsistent source indices")
        if len(table) < 3:
            raise ValueError(f"{eid}: fewer than three samples")
        s, a, rs, ra = matrices(table)
        sm, am = rs == 1, ra == 1
        n = len(table) - 1
        state = s[:n].copy()
        target = s[1:].copy()
        mask = sm[:n] & sm[1:]
        grip = slice(28, 30)
        observed, command = s[:n, grip], a[:n, grip]
        state[:, grip] = opening(observed)
        target[:, grip] = 1.0 - command
        mask[:, grip] = sm[:n, grip] & am[:n, grip]
        grip_ok = bool(mask[:, grip].all() and np.isfinite(command).all()
                       and ((command >= 0) & (command <= 1)).all()
                       and np.isfinite(observed).all()
                       and ((observed >= limits[0] - 1e-3) & (observed <= limits[1] + 1e-3)).all())
        reasons = []
        if not grip_ok:
            reasons.append("required_gripper_supervision_invalid")
        if camera["status"] != "task_sample_checked":
            reasons.append("camera_mapping_pending")
        decision = pose_review.get(str(eid))
        if not np.array_equal(s[:, 14:28], a[:, 14:28]) and decision is None:
            raise ValueError(f"{src.parent.name}/{eid}: missing wrist-source decision")
        use_native = bool(decision and decision["use_native"])
        following = np.ones(55, dtype=bool)
        following[grip] = False
        if use_native:
            # Sparse commands are used only inside a fully verified, contiguous training window.
            lo, hi = decision.get("native_window", (0, n))
            if not 0 <= lo < hi <= n:
                raise ValueError(f"{eid}: invalid verified native command window")
            target[lo:hi, 14:28] = a[lo:hi, 14:28]
            mask[lo:hi, 14:28] = sm[lo:hi, 14:28] & am[lo:hi, 14:28]
            following[14:28] = False
        sources = dict(arm_joints="next_measured", wrist_pose="publisher_command" if use_native else "next_measured",
                       grippers="publisher_command_current_frame", wrist_evidence=decision or {"reason": "same_frame_copy"})
        published = table.slice(0, n)
        if "subtask_index" in published.column_names:
            published = published.drop(["subtask_index"])
        segments = []
        for segment in row["_language"].get("action_config") or []:
            start, stop = segment["start_frame"], segment["end_frame"]
            if not 0 <= start < stop <= len(table):
                raise ValueError(f"{eid}: invalid native subtask interval")
            if start < n:
                segments.append(dict(segment, end_frame=min(n,stop)))
        for key in ("state_unified", "action_unified", "mask_state", "mask_action"):
            published = published.append_column("source." + key, published[key])
        for key, value in [
            ("state_unified", np.where(mask, state, 0)),
            ("action_unified", np.where(mask, target, 0)),
            ("mask_state", mask.astype("float32")),
            ("mask_action", mask.astype("float32")),
        ]:
            published = put(published, key, value)
        yield Episode(
            metadata={k: v for k, v in row.items() if not k.startswith("videos/") and k != "_language"},
            source=table,
            published=published,
            views=views[eid],
            action_kind="fieldwise_absolute",
            next_slots=tuple(np.flatnonzero(following).tolist()),
            split="validation" if eid in inventory["holdout"] else "train",
            effector_type=inventory["effector_type"],
            camera=camera,
            effector=check("checked", gripper_slots=[28, 29], supervised=grip_ok,
                           open_fraction=True, actuator_open=35, actuator_closed=120,
                           target_source="publisher_command_current_frame"),
            language_record={"action_config": segments},
            annotations=check("source_checked", source="meta/episodes.jsonl"),
            action_evidence=sources,
            action_status="fieldwise_checked",
            reasons=tuple(reasons),
            require_dual_pose=True,
            review_wrist_spikes=True,
        )


def open_task(path, subset=None):
    src = path / "canonical_55d" if (path/"canonical_55d").is_dir() else path
    rows = [
        r
        for f in sorted((src / "meta/episodes").rglob("*.parquet"))
        for r in pq.read_table(f).to_pylist()
    ]
    native = defaultdict(list)
    with (src / "meta/episodes.jsonl").open() as inp:
        for line in inp:
            entry = json.loads(line)
            native[entry["episode_index"]].append(entry)
    md = {r["episode_index"]: r for r in rows}
    if native.keys() != md.keys():
        raise ValueError("source episode and language membership differ")
    for eid, row in md.items():
        matches = [e for e in native[eid] if e["tasks"] == row["tasks"] and e["length"] == row["length"]]
        if len(matches) != 1 or any(e.get("action_config") for e in native[eid] if e is not matches[0]):
            raise ValueError(f"episode {eid}: ambiguous native annotations")
        row["_language"] = matches[0]
    if len(md) != len(rows):
        raise ValueError("Duplicate source episode metadata")
    info = json.loads((src / "meta/info.json").read_bytes())
    modalities = json.loads((src / "meta/modality.json").read_bytes())
    modality = modalities["state"]
    stat = json.loads((src / "meta/stats_gr00t.json").read_bytes())["observation.states.effector.position"]
    limits = np.array([stat["min"], stat["max"]])
    task_samples = json.loads(Path(__file__).with_name("agibot-camera-audit.json").read_bytes())
    roles = [modalities["video"].get(k, {}).get("original_key") for k in
             ("cam_high_rgb", "cam_left_wrist_rgb", "cam_right_wrist_rgb")]
    sample = task_samples.get(path.name)
    camera = check("pending_visual_review", source_roles=CAMERAS)
    if sample and roles == sample["roles"] and sample["episode"] in md:
        camera = check("task_sample_checked", source_roles=CAMERAS, sampled_episode=sample["episode"],
                       fractions=[0.3, 0.7], scope="task_mapping", evidence="camera-audit-dec7/" + path.name + ".jpg")
    folder = Path(__file__).parent
    inventory = json.loads((folder / "agibot-v0-inventory.json").read_bytes())[path.name]
    if inventory["split_issues"] or inventory["effector_type"] != "gripper" or len(md) != inventory["episodes"]:
        raise ValueError(f"{path.name}: inconsistent source inventory")
    if not all(side + "_gripper_range" in modality and side + "_gripper_mode" in modalities["action"]
               for side in ("left", "right")) or limits.shape != (2, 2):
        raise ValueError(f"{path.name}: different effector schema requires its own adapter")
    pose_review = json.loads((folder / "agibot-wrist-decisions.json").read_bytes()).get(path.name, {})
    info["custom"] = dict(
        state_fields=FIELDS, action=dict(fields=FIELDS, policy="fieldwise_absolute_v2",
        arm_joints="next_measured", grippers="1 - current native command", wrist_source="episode-qc.jsonl"),
        admission="episode-qc.jsonl", split_source=inventory["holdout_key"],
    )
    for old, new in CAMERAS.items():
        info["features"]["observation.images." + new] = info["features"].pop(
            "observation.images." + old
        )
    for key in ("state_unified", "action_unified", "mask_state", "mask_action"):
        info["features"]["source." + key] = info["features"][key].copy()
    info["features"].pop("subtask_index",None)
    if subset is not None:
        md = {eid:md[eid] for eid in sorted(subset)}
    views = {eid: cameras(src, row) for eid, row in md.items()}
    info["robot_type"] = info.get("robot_type") or "agibot_v0"
    profile = dual_profile("AgiBot", "processed-v0", info["robot_type"],info["fps"],7,
                           ["v0_left_reference","v0_right_reference"],["v0_left_ee","v0_right_ee"])
    return Task(
        info=info,
        tasks=src / "meta/tasks.parquet",
        lengths={eid: r["length"] for eid, r in md.items()},
        videos=(v.source for group in views.values() for v in group),
        episodes=mapped_episodes(src, md, views, inventory, limits, camera, pose_review),
        profile=profile,
    )
