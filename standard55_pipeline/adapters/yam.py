"""YAM v0 adapter. Source frame IDs, camera-local clocks and publisher targets are independent."""
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from standard55_pipeline import Episode, Task, View, check
from standard55_pipeline.quality import column_array, matrices, rotations, spikes
from standard55_pipeline.adapters.yam_fk import SIDES, errors, urdf

HERE = Path(os.environ.get("YAM_REFERENCE_DIR", Path(__file__).resolve().parent))
MODEL = HERE / "ai2_yam.urdf"
MODEL_SHA = "90e1bb509b7be077c42c660e4528d5b8dad6fceca6e3780bd051c5f14b09c548"
UPSTREAM = HERE / "hf_episodes.parquet"
UPSTREAM_SHA = "56a8adfb5bb41eae0c21e13c0ca69141a2ea51a7331e417167a2bdaf5916d772"
CAMERAS = {"top": "head", "left": "left_wrist", "right": "right_wrist"}
UNIFIED = ("state_unified", "action_unified", "mask_state", "mask_action")
GRIPS = [6, 13]


def put(table, key, value):
    if isinstance(value, np.ndarray) and value.ndim == 2:
        value = pa.FixedSizeListArray.from_arrays(pa.array(value.ravel()), value.shape[1])
    return table.set_column(table.schema.get_field_index(key), key, value)


def read_episodes(paths, ready):
    for path in paths:
        ready(path)
        parts = []
        eid = None
        with pq.ParquetFile(path) as pf:
            for batch in pf.iter_batches(batch_size=4096):
                table = pa.Table.from_batches([batch])
                ids = table["episode_index"].to_numpy()
                cuts = np.r_[0, np.flatnonzero(np.diff(ids)) + 1, len(ids)]
                for lo, hi in zip(cuts[:-1], cuts[1:]):
                    if parts and eid != int(ids[lo]):
                        yield eid, pa.concat_tables(parts)
                        parts.clear()
                    eid = int(ids[lo])
                    parts.append(table.slice(int(lo), int(hi - lo)))
        if parts:
            yield eid, pa.concat_tables(parts)


def checked_pose(joints, label):
    if not np.isfinite(joints).all() or not np.isfinite(label).all():
        return None
    if np.max(abs(np.linalg.norm(label[:, 3:], axis=1) - 1)) > 1e-5:
        return None
    p, r, link = urdf(joints.astype(float), MODEL)
    assert link == "link_6"
    delta, angle = errors(p, r, label)
    return dict(position_max_m=float(delta.max()), rotation_max_deg=float(angle.max()))


def agrees(result):
    return result and result["position_max_m"] < 1e-6 and result["rotation_max_deg"] < 1e-4


def convert(table, row, views, vocabulary, fps):
    eid = row["episode_index"]
    if not np.array_equal(table["index"].to_numpy(), np.arange(row["dataset_from_index"], row["dataset_to_index"])):
        raise ValueError(f"{eid}: missing or reordered source rows")
    if not np.all(table["task_index"].to_numpy() == row["task_index"]):
        raise ValueError(f"{eid}: source task index changes inside episode")
    raw_s, raw_a = (column_array(table, k) for k in ("observation.state", "action"))
    s, a, ms, ma = matrices(table)
    clock, frames = (table[k].to_numpy() for k in ("timestamp", "frame_index"))
    why = []
    if not np.allclose(clock, np.arange(len(table)) / fps, rtol=0, atol=0.25 / fps):
        why.append("source_frame_clock_mismatch")
    copies = [bool(np.isfinite(raw_s[:, j]).all() and np.ptp(raw_s[:, j], axis=0).max() > 0.05 and
                   np.array_equal(raw_s[:, j], raw_a[:, j])) for j, _ in SIDES.values()]
    derived = any(copies)
    n = len(table) - int(derived)
    state = s[:n]
    target = (s[1:] if derived else a).copy()
    used = (ms[:n] == 1) & ((ms[1:] if derived else ma) == 1)
    pose_checks = {}
    for side, (j, ee) in SIDES.items():
        aligned = (np.array_equal(raw_s[:, j], s[:, j]) and np.array_equal(raw_a[:, j], a[:, j]))
        if not aligned or not used[:, j].all():
            why.append("source_joint_mapping_invalid")
        trusted_state = checked_pose(raw_s[:, j], s[:, ee]) if aligned and (ms[:, ee] == 1).all() else None
        audit = pose_checks[side] = dict(state_fk=trusted_state, decision="unverified")
        if not agrees(trusted_state) or not used[:, j].all():
            continue
        if derived:
            audit["decision"] = "next_measured_pose"
        elif not np.isfinite(raw_a[:, j]).all():
            continue
        elif np.all(a[:, ee] == 0):
            p, r, _ = urdf(raw_a[:, j].astype(float), MODEL)
            quat = r.as_quat()
            quat *= np.where((quat * s[:, ee][:, 3:]).sum(1, keepdims=True) < 0, -1, 1)
            target[:, ee] = np.c_[p, quat]
            used[:, ee] = True
            audit["decision"] = "empty_pose_rebuilt_from_same_row_publisher_joints"
        else:
            audit["action_fk"] = checked_pose(raw_a[:, j], a[:, ee])
            if agrees(audit["action_fk"]) and used[:, ee].all():
                audit["decision"] = "verified_existing_pose"
        if audit["decision"] != "unverified":
            q = rotations(target[:, ee][:, 3:], "xyzw")
            audit["target_spikes"] = spikes(q, clock[:n], frames[:n], fps)
            if audit["target_spikes"]:
                why.append("wrist_spike_requires_verification")
    if any(v["decision"] == "unverified" for v in pose_checks.values()):
        used[:, 14:28] = False
        why.append("bilateral_pose_validation_failed")
    grip = (np.array_equal(raw_s[:, GRIPS], s[:, 28:30]) and np.array_equal(raw_a[:, GRIPS], a[:, 28:30])
            and used[:, 28:30].all() and all(np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1
            for x in (state[:, 28:30], target[:, 28:30])))
    if not grip:
        used[:, 28:30] = False
        why.append("required_gripper_supervision_invalid")
    known = np.zeros(55, dtype=bool)
    known[np.r_[0:6, 7:13, 14:30]] = True
    if used[:, ~known].any():
        why.append("undeclared_active_slot")
        used[:, ~known] = False
    text = row["tasks"][0]
    task_id = vocabulary[text]
    output = table.slice(0, n)
    for key in (*UNIFIED, "task_index"):
        output = output.append_column("source." + key, output[key])
    for key, value in zip(UNIFIED, [np.where(used, state, 0), np.where(used, target, 0),
                                   used.astype("float32"), used.astype("float32")]):
        output = put(output, key, value)
    output = put(output, "task_index", pa.array(np.full(n, task_id, dtype=np.int64)))
    md = {k: v for k, v in row.items() if not k.startswith("videos/")}
    md.update(task_index=task_id, task=text)
    md["source.task_index"] = row["task_index"]
    for view in views:
        md[f"source.{view.role}.from_timestamp"] = view.start
        md[f"source.{view.role}.to_timestamp"] = view.stop
    return Episode(md, table, output, views,
                   "next_state" if derived else "publisher_absolute_joint_target",
                   next_slots=tuple(range(55)) if derived else (),
                   effector_type="gripper", camera=check("task_sample_checked", mapping=CAMERAS,
                   sampled_episode=0, scope="dataset_mapping", independent_camera_clocks=True),
                   effector=check("validated" if grip else "invalid", open_fraction=True, open=1, closed=0),
                   language_record={"action_config": []},
                   annotations=check("task_text_verified", original_id=row["task_index"],
                                     corrected_id=task_id, upstream_episode_text=text),
                   action_evidence=dict(arm_exact_copy=copies, bilateral_fk=pose_checks, model_sha256=MODEL_SHA),
                   action_status="derived_validated" if derived else "publisher_validated" if not why else "review",
                   reasons=tuple(why), split="train", require_dual_pose=True, review_wrist_spikes=True)


def open_task(src, subset=None):
    # The shared scheduler accepts either the complete v0 source or one job
    # file per upstream data shard. IDs remain global until release packaging.
    shard = None
    if src.is_file():
        spec = json.loads(src.read_text())
        if spec.get("kind") != "yam_v0_data_shard":
            raise ValueError(f"{src}: expected a YAM v0 data-shard job")
        shard = (spec["data_chunk_index"], spec["data_file_index"])
        if any(type(value) is not int or value < 0 for value in shard):
            raise ValueError(f"{src}: invalid upstream shard indices")
        src = (src.parent / spec["source"]).resolve()
    if not MODEL.is_file() or not UPSTREAM.is_file():
        raise FileNotFoundError("Set YAM_REFERENCE_DIR to the folder containing ai2_yam.urdf and hf_episodes.parquet")
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != MODEL_SHA or hashlib.sha256(UPSTREAM.read_bytes()).hexdigest() != UPSTREAM_SHA:
        raise ValueError("YAM reference artifact digest mismatch")
    receipts = src.parent.parent / "receipts"
    sizes = json.loads((receipts / "objects.json").read_bytes())

    def ready(path):
        size = sizes[path.relative_to(src).as_posix()]
        while not path.is_file() or path.stat().st_size != size:
            if subset or (receipts / "DOWNLOAD_COMPLETE.json").exists():
                raise OSError(f"Verified source object missing: {path}")
            time.sleep(4)

    info = json.loads((src / "meta/info.json").read_bytes())
    info["robot_type"] = "bi_yam_follower"
    rows = [r for f in sorted((src / "meta/episodes").rglob("*.parquet")) for r in pq.read_table(f).to_pylist()]
    upstream = pq.read_table(UPSTREAM, columns=["episode_index","length","tasks","dataset_from_index","dataset_to_index"]).to_pylist()
    by_id = {r["episode_index"]: r for r in rows}
    assert len(rows) == len(by_id) == len(upstream) == info["total_episodes"]
    for original in upstream:
        r = by_id[original["episode_index"]]
        if any(r[k] != v for k, v in original.items()) or len(r["tasks"]) != 1:
            raise ValueError(f"Upstream episode differs: {original['episode_index']}")
    tasks = pq.read_table(src / "meta/tasks.parquet")
    vocab = {r["task"]:r["task_index"] for r in tasks.to_pylist()}
    assert len(vocab) == len(tasks) == len(set(vocab.values()))
    assert set(vocab) == {r["tasks"][0] for r in rows}
    # Missing physical tails in the verified v0 snapshot. These source IDs
    # were quarantined before dense release numbering, not a training split.
    quarantine = {7133,7163,7277,7315,7412,7415,7417,8016,8019,12061,25337,28216}
    if subset and set(subset) & quarantine:
        raise ValueError(f"Quarantined YAM source episodes: {sorted(set(subset)&quarantine)}")
    if shard is None and subset is None:
        rows = [r for r in rows if r["episode_index"] not in quarantine]
    if shard is not None:
        rows = [r for r in rows if (r["data/chunk_index"], r["data/file_index"]) == shard]
    rows = sorted((r for r in rows if subset is None or r["episode_index"] in subset), key=lambda r:r["dataset_from_index"])
    if not rows or (subset is not None and {r["episode_index"] for r in rows} != set(subset)):
        raise ValueError("requested YAM source shard or episode selection is incomplete")
    data = {}
    views = {}
    for row in rows:
        key = row["data/chunk_index"], row["data/file_index"]
        data[src / ("data/chunk-%03d/file-%03d.parquet" % key)] = None
        group = views[row["episode_index"]] = []
        for cam, role in CAMERAS.items():
            prefix = "videos/observation.images." + cam
            c, f, start, stop = (row[prefix + "/" + k] for k in ("chunk_index","file_index","from_timestamp","to_timestamp"))
            group.append(View(role, src / prefix / f"chunk-{c:03}/file-{f:03}.mp4", c, f, start, stop))
    for cam, role in CAMERAS.items():
        info["features"]["observation.images."+role] = info["features"].pop("observation.images."+cam)
    for key in (*UNIFIED, "task_index"):
        info["features"]["source."+key] = info["features"][key].copy()
    fields = [dict(slot=f"{side}_{slot}", quantity=qty, unit=unit, frame=f"{side}_base_link")
              for side in SIDES for slot,qty,unit in [("arm_joint","joint_position","rad"),
              ("eef","absolute_ee_pose","m"),("gripper","gripper_openness","fraction")]]
    info["custom"] = dict(state_fields=fields, action=dict(fields=fields), eef_link="link_6", quaternion="xyzw")
    lengths = {r["episode_index"]:r["length"] for r in rows}
    if subset is not None or shard is not None:
        info.update(total_episodes=len(lengths), total_frames=sum(lengths.values()))
    def episodes():
        for eid, table in read_episodes(data, ready):
            if eid in lengths:
                yield convert(table, by_id[eid], views[eid], vocab, info["fps"])
                if subset is not None and eid == rows[-1]["episode_index"]:
                    break
    profile = json.loads((Path(__file__).resolve().parents[2]/"examples/profiles/yam-train.json").read_bytes())
    plan = Task(info, tasks, lengths, [v.source for group in views.values() for v in group], episodes(), ready, profile)
    if subset is None and shard is None:
        from standard55_pipeline.selection import compact
        return compact(plan)
    return plan
