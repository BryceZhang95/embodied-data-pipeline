"""RoboCOIN v2.1. Apply the reviewed mapping only to its original revision."""

import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from format.tools.common import SLOTS
from standard55_pipeline import Episode, Task, View, check
from standard55_pipeline.adapters import robocoin_mapping as rc
from standard55_pipeline.quality import rotation_spikes, trim
from standard55_pipeline.tables import frame_table, standard_info

HERE = Path(__file__).parent


def load(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def mapped_fields(raw):
    """Describe what the adapter emits, retaining the publisher's component names in provenance."""
    fields = []
    for f in raw["state_fields"]:
        slot = f["slot"]
        j, k = SLOTS[slot]
        if not slot.endswith("_eef"):
            k = j + len(f["indices"])
        out = dict(
            f, source="state_unified", indices=list(range(j, k)), components=list(range(k - j))
        )
        if slot.endswith("_gripper"):
            out.update(quantity="gripper_opening_fraction", unit="1", gripper={"mode": "open_01"})
        if slot.endswith("_eef"):
            out.update(
                quantity="absolute_ee_pose",
                quaternion_order="xyzw",
                method="Native SDK xyzw or verified xyz Euler, see episode evidence.",
            )
        fields.append(out)
    return fields


def hardware(raw, card):
    widths = {
        sum(name.startswith(side + "_hand_joint_") for name in names)
        for side in rc.SIDES
        for names in raw["action"]["copy_detection_names"].values()
    }
    if len(widths) == 1:
        width = widths.pop()
        if width:
            return f"{width}dof_hand"
        if card in ("two_finger_gripper", "two_finger_end_effector"):
            return "gripper"
    return "unknown"


def resolve(t, info, raw, axes, rule, name, eid, peers):
    s, sm, a, am, decision, ps, ap, conflicts = rc.original_pose(t, info, raw, axes, name, eid)
    copied = decision["mode"] == "derived_next_state"
    lo, hi = map(int, trim(s, sm, a, am, copied, info["fps"]))
    source = dict(action_source=decision["mode"], eef_state=ps, eef_action=ap)
    wrist = rotation_spikes.analyze(
        t, source, rotation_spikes.layout(source, info["features"]), info["fps"]
    )
    # Do not assume state and commanded rotations share the same reliable source.
    hold = not sm[:, 17:21].all() or not sm[:, 24:28].all()
    if not copied:
        hold |= not am[:, 17:21].all() or not am[:, 24:28].all()
    restored = str(eid) in rule.get("episodes", {})
    if hold or wrist["corroborated_events"]:
        for sl in rc.WRISTS:
            sm[:, sl] = False
    if restored and not wrist["corroborated_events"]:
        if len(t) != rule["episodes"][str(eid)]:
            raise ValueError("Verified wrist source length changed")
        for sl, ind in zip(rc.WRISTS, rule["indices"], strict=True):
            angles = rc.nums(t, rule["source_field"])[:, ind]
            s[:, sl] = Rotation.from_euler("xyz", angles).as_quat()
            sm[:, sl] = True
            am[:, sl] = False
    sg = rc.gripper(t, s, sm, "state", info["features"])
    ag = rc.gripper(t, a, am, "action", info["features"]) if not copied else []
    rc.clean(s, sm)
    rc.clean(a, am)
    # Missing head/waist commands must not become artificial supervision.
    paired = sm[:, 42:48] & am[:, 42:48]
    if not copied:
        sm[:, 42:48] = paired
    s[~sm] = 0
    following = []
    for side in (slice(0, 7), slice(7, 14)):
        following.append(
            rc.tracking(
                s[lo:hi, side],
                a[lo:hi, side],
                sm[lo:hi, side],
                am[lo:hi, side],
                [p[:, side] for p in peers],
            )
        )
    votes = [v[0] for v in following]
    valid = am[lo:hi] & sm[lo:hi]
    same = np.array_equal(a[lo:hi][valid], s[lo:hi][valid])
    fallback = (
        copied
        or same
        or "supported" not in votes
        or any(v.startswith("unresolved") or v == "unavailable" for v in votes)
    )
    use_next = np.full(55, fallback)
    if not fallback:
        for start, end in [
            (14, 17),
            (17, 21),
            (21, 24),
            (24, 28),
            (28, 29),
            (29, 30),
            (30, 36),
            (36, 42),
        ]:
            missing = sm[:, start:end] & ~am[:, start:end]
            if missing.any():
                use_next[start:end] = True
    if use_next.any():
        a[:-1, use_next] = s[1:, use_next]
        for end in {lo - 1, hi - 1, len(t) - 1}:
            if end >= 0:
                a[end, use_next] = 0
    a[~sm] = 0
    report = dict(
        pairing=following,
        copy_test=decision,
        source_state=ps,
        source_action=ap,
        source_wrist=wrist,
        simulation_conflicts=conflicts,
        recovered_state=restored,
        successor_slots=np.flatnonzero(use_next).tolist(),
    )
    return (s, a, sm, sm.copy()), (lo, hi), report, dict(state=sg, action=ag)


def segments(t, vocab):
    if "subtask_annotation" not in t.column_names:
        return []
    if not vocab:
        raise ValueError("subtask_annotation requires annotations/subtask_annotations.jsonl")
    words = []
    for ids in t["subtask_annotation"].to_pylist():
        keys = ids if isinstance(ids, list) else [ids]
        words.append(" ".join(vocab[i] for i in keys if vocab[i] != "null"))
    rows = []
    lo = 0
    for hi in range(1, len(words) + 1):
        if hi == len(words) or words[hi] != words[lo]:
            if words[lo]:
                rows.append(dict(start_frame=lo, end_frame=hi, action_text=words[lo], skill=None))
            lo = hi
    return rows


def auxiliary_source():
    """Bind resume to the same immutable sidecar snapshot as the sampled episodes."""
    folder = os.environ.get("ROBOCOIN_ANNOTATIONS_DIR")
    if folder:
        return str(Path(folder).resolve(strict=True))
    return None


def secondary_track(catalog, name, revision, eid, length):
    """Only the annotation aligned to the current publisher revision is eligible."""
    if catalog is None:
        return "not_supplied", {}
    key = str(eid)
    if key in catalog["holds"]:
        return "held", {}
    item = catalog["current"].get(key)
    if item is None:
        return "no_current_match", {}
    if (
        item["source_repo"],
        item["source_revision"],
        item["source_episode_id"],
        item["num_frames"],
        item["frame_interval"],
    ) != ("RoboCOIN/" + name, revision, eid, length, "[start,end)"):
        raise ValueError(
            f"{name}/{eid}: RoboAtom source revision, frame count or interval mismatch"
        )
    stop = 0
    for segment in item["segments"]:
        lo, hi = segment["start_frame"], segment["end_frame"]
        if not (stop <= lo < hi <= length and isinstance(segment["action_text"], str)):
            raise ValueError(f"{name}/{eid}: overlapping or invalid RoboAtom interval")
        stop = hi
    return "verified", {"roboatom": dict(item, action_config=item["segments"])}


def open_task(path, subset=None):
    name = path.name
    meta = path / "meta"
    source = load(meta / "info.json")
    stamp = load(path / "sample_manifest.json")
    revision = stamp["revision"]
    camera = load(HERE / "robocoin_cameras.json").get(name)
    if (
        not camera
        or camera["revision"] != revision
        or stamp["canonical_repo"] != "RoboCOIN/" + name
    ):
        raise ValueError(f"{name}: no verified RoboCOIN mapping for this revision")
    axes = load(HERE / "robocoin_axes.json")[revision]
    validations = load(HERE / "robocoin_validation.json").get(name, [])
    rule = load(HERE / "robocoin_verified_states.json").get("RoboCOIN/" + name, {})
    if rule and rule["revision"] != revision:
        rule = {}
    raw = rc.raw_profile(path, source)
    fps = source["fps"]
    fields = mapped_fields(raw)
    profile = dict(
        dataset_id=name,
        profile_id="robocoin-" + name,
        robot_type=raw["robot_type"],
        fps=fps,
        data_kind="robot",
        split="train",
        source=dict(id="RoboCOIN/" + name, revision=revision),
        frames=raw["frames"],
        state_fields=fields,
        time=dict(kind="published", column="timestamp", unit="s"),
        media=dict(policy="native"),
        action=dict(
            mode="source",
            terminal="keep",
            fields=[
                dict(
                    f,
                    source="action_unified",
                    provenance="derived",
                    method="Verified native fields or next observation per QC record.",
                )
                for f in fields
            ],
        ),
    )
    cameras = {
        k: "observation.images." + camera[k]
        for k in ("head", "left_wrist", "right_wrist")
        if camera.get(k)
    }
    lengths = {
        r["episode_index"]: r["length"]
        for r in lines(meta / "episodes.jsonl")
        if subset is None or r["episode_index"] in subset
    }
    info = standard_info(
        fps, lengths, {k: source["features"][v] for k, v in cameras.items()}, fields
    )
    texts = {r["task_index"]: r["task"] for r in lines(meta / "tasks.jsonl")}
    info.update(robot_type=raw["robot_type"], total_tasks=len(texts))
    ann = path / "annotations/subtask_annotations.jsonl"
    vocab = {r["subtask_index"]: r["subtask"] for r in lines(ann)} if ann.exists() else {}
    folder = auxiliary_source()
    extra = Path(folder) / (name + ".json") if folder else ann.with_name("roboatom.json")
    catalog = load(extra) if folder or extra.exists() else None

    def file(eid, video=None):
        template = source["video_path" if video else "data_path"]
        return path / template.format(
            episode_index=eid, episode_chunk=eid // source["chunks_size"], video_key=video
        )

    if not lengths:
        raise ValueError(f"{name}: no requested source episodes")
    schema = pq.read_schema(file(min(lengths)))
    for k in schema.names:
        if k in source["features"]:
            info["features"]["source." + k] = source["features"][k]
    # Bounded, independent demonstrations of the same task. Sampling never opens an unselected ID.
    reference = {}
    for eid in sorted(lengths)[:5]:
        fields_joint = [f for f in raw["state_fields"] if f["slot"].endswith("_arm_joint")]
        joints, _ = rc.raw_map(
            pq.read_table(file(eid), columns=["observation.state"]), fields_joint
        )
        reference[eid] = joints[
            np.rint(np.linspace(0, len(joints) - 1, min(len(joints), 192))).astype(int), :14
        ]

    def episodes():
        for eid, n in lengths.items():
            table = pq.read_table(file(eid))
            ticks = table["timestamp"].to_numpy()
            if (
                len(table) != n
                or not np.all(table["episode_index"].to_numpy() == eid)
                or not np.array_equal(table["frame_index"].to_numpy(), np.arange(n))
                or not np.allclose(ticks - ticks[0], np.arange(n) / fps, atol=1e-4, rtol=0)
            ):
                raise ValueError(f"{name}/{eid}: invalid source frame grid")
            peers = [p for k, p in reference.items() if k != eid]
            mats, bounds, evidence, effector = resolve(
                table, source, raw, axes, rule, name, eid, peers
            )
            slots = tuple(evidence["successor_slots"])
            kind = "next_state" if len(slots) == 55 else "mixed" if slots else "publisher"
            tid = table["task_index"].to_numpy().astype(int)
            t = frame_table(eid, ticks, *mats, task_index=tid)
            for k in table.column_names:
                if "source." + k in info["features"]:
                    t = t.append_column("source." + k, table[k])
            reasons = []
            if camera["decision"] != "use":
                reasons.append("camera_pending")
            if evidence["source_wrist"]["corroborated_events"]:
                reasons.append("confirmed_source_rotation_spike")
            elif not mats[2][:, 14:28].all():
                reasons.append("unverified_representation")
            views = [
                View(role, file(eid, key), eid // 1000, eid % 1000, 0, n / fps)
                for role, key in cameras.items()
            ]
            seg = segments(table, vocab)
            status, tracks = secondary_track(catalog, name, revision, eid, n)
            metadata = dict(episode_index=eid, tasks=list(dict.fromkeys(texts[i] for i in tid)))
            if slots:
                metadata["successor_window"] = list(bounds)
                metadata["successor_slots"] = list(slots)
            yield Episode(
                metadata,
                t,
                t,
                views,
                kind,
                next_slots=slots,
                training_window=bounds,
                keep_source_split=True,
                split="validation" if eid in validations else "train",
                reasons=tuple(reasons),
                camera=check(camera["decision"], mapping=cameras),
                effector_type=hardware(raw, camera["effector"]),
                effector=check("checked", **effector),
                annotations=check("native" if seg else "empty", roboatom=status),
                language_record=dict(action_config=seg, auxiliary_annotations=tracks),
                action_status="fieldwise_checked",
                action_evidence=evidence,
                review_wrist_spikes=True,
            )

    return Task(
        info,
        pa.table({"task_index": list(texts), "task": list(texts.values())}),
        lengths,
        None,
        episodes(),
        profile=profile,
    )
