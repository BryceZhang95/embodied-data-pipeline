"""GM100 v2.1 observations and confirmed camera mappings. No production output is opened."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from standard55_pipeline import Episode, Task, View, check
from standard55_pipeline.adapters.profiles import dual_profile
from standard55_pipeline.quality import trim
from standard55_pipeline.tables import frame_table, standard_info

HERE = Path(__file__).parent


def load(p):
    return json.loads(p.read_bytes())


def lines(p):
    with p.open() as stream:
        return [json.loads(line) for line in stream]


cal = load(HERE / "gm100_grip_calibration.json")
CHAINS = load(HERE / "gm100_chains.json")
PREFIXES = load(HERE / "gm100_reviewed_prefixes.json")
REVISION = "ebc66aec4df4a633a400d4b4afffc38599408e4a"


def pose(q, model):
    steps = model["steps"]
    names = model["names"]
    tool = model["tool"]
    if [j for j, t, *_ in steps if t != "fixed"] != names:
        raise ValueError(f"{model}: ordered joint map does not match chain {tool}")
    q = np.asarray(q)
    n = len(q)
    if q.shape != (n, len(names)) or not np.isfinite(q).all():
        raise ValueError("invalid joint positions")
    rot = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    p = np.zeros((n, 3))
    for name, typ, xyz, R, axis in steps:
        p += rot @ xyz
        rot = rot @ R
        if typ in ("revolute", "continuous"):
            angle = q[:, names.index(name)]
            rot = rot @ Rotation.from_rotvec(angle[:, None] * np.asarray(axis)).as_matrix()
        elif typ == "prismatic":
            p += (rot @ axis) * q[:, names.index(name), None]
    quat = Rotation.from_matrix(rot).as_quat()
    # Continuous quaternion signs within an episode. q and -q represent the same rotation.
    if n > 1:
        quat[1:] *= np.cumprod(np.where(np.sum(quat[1:] * quat[:-1], axis=1) < 0, -1.0, 1.0))[
            :, None
        ]
    if "center" in model:
        p += Rotation.from_quat(quat).apply(model["center"])
    return np.column_stack((p, quat))


def channels(table, features, platform, role):
    x = np.zeros((len(table), 55))
    mask = np.zeros_like(x, dtype=bool)
    prefix = "action" if role == "action" else "observation.state"

    def get(key):
        return np.asarray(table[prefix + "." + key].to_pylist(), dtype=float)

    if platform in ("AgiBotG1", "AgileX"):
        arm = get("arm.position")
        grip = get("effector.position")
        d = arm.shape[1] // 2
        if (
            features[prefix + ".arm.position"]["names"]
            != [side + "_arm_" + str(i) for side in ["left", "right"] for i in range(d)]
            or features[prefix + ".effector.position"]["names"] != ["left_gripper", "right_gripper"]
            or d not in (6, 7)
        ):
            raise ValueError("arm/gripper labels")
        sides = [(arm[:, :d], grip[:, 0]), (arm[:, d:], grip[:, 1])]
    else:
        sides = []
        for side in ["left", "right"]:
            a = get(side + "_arm")
            g = get(side + "_gripper")
            names = features[prefix + "." + side + "_arm"]["names"]
            if a.shape[1] != 7 or not all(
                side in label and label.endswith(".position[" + str(i) + "]")
                for i, label in enumerate(names)
            ):
                raise ValueError("Galaxea arm order")
            if g.shape not in ((len(a),), (len(a), 1)):
                raise ValueError("gripper shape")
            sides.append((a, g.reshape(len(a))))
    for i, (a, g) in enumerate(sides):
        slots = slice(7 * i, 7 * i + a.shape[1])
        x[:, slots] = a
        mask[:, slots] = True
        x[:, 28 + i] = g
        mask[:, 28 + i] = True
    return x, mask


def stable_zero(s, a, fps):
    n = max(3, round(0.5 * fps))
    if len(a) < n:
        return None
    ids = (
        np.flatnonzero(
            np.max(np.lib.stride_tricks.sliding_window_view(np.abs(a), n), axis=1) < 0.015
        )
        + n
        - 1
    )
    if len(ids) < n:
        return None
    return float(np.median(s[ids]))


def mode(x):
    if x is not None and -0.5 <= x <= 2:
        return 0
    if x is not None and 33 <= x <= 37:
        return 35
    return None


def entry(src, info, i):
    return src / info["data_path"].format(episode_index=i, episode_chunk=i // info["chunks_size"])


def classify(src, info, episodes):
    # Classify using persistent open commands, never the episode's observed maximum.
    # Require a bilateral consensus over episodes before inheriting the task setting.
    anchors = {}
    for e in episodes:
        i = e["episode"]
        t = pq.read_table(
            entry(src, info, i),
            columns=["observation.state.effector.position", "action.effector.position"],
        )
        s, a = [np.asarray(t[col].to_pylist()) for col in t.column_names]
        anchors[i] = [stable_zero(s[:, k], a[:, k], info["fps"]) for k in range(2)]
    votes = [[mode(v[k]) for v in anchors.values()] for k in range(2)]
    consensus = []
    for side_votes in votes:
        finite = [x for x in side_votes if x is not None]
        consensus.append(finite[0] if len(finite) >= 3 and len(set(finite)) == 1 else None)
    return anchors, consensus


def gripper(vals, plat, role, profiles):
    if plat == "GalaxeaR1Pro":
        return np.clip(vals, 0, 100) / 100
    if plat == "AgileX":
        return np.clip(vals, 0, 0.1) / 0.1
    if role == "action":
        return np.clip(1 - vals, 0, 1)
    return np.column_stack(
        [
            np.interp(vals[:, k], cal[str(b)]["raw"], cal[str(b)]["opening"])
            for k, b in enumerate(profiles)
        ]
    )


def needs_fallback(q, arm):
    moving = arm["command_range"] > 0.08
    return (moving and arm["same_row_copy"]) or (
        arm["command_range"] < 1e-7 and np.ptp(q, axis=0).max() > 0.08
    )


def grip_transients(state, command, profiles, window):
    """G1 closes for 1–3 frames while the command and both neighbours stay open."""
    found = []
    start, stop = window
    for i, base in enumerate(profiles):
        x = state[:, i]
        runs = np.flatnonzero(np.diff(np.r_[False, x >= 119, False])).reshape(-1, 2)
        for lo, hi in runs:
            if lo < 2 or hi + 1 >= len(x) or hi - lo > 3 or hi <= start or lo >= stop:
                continue
            near = np.r_[x[lo - 2 : lo], x[hi : hi + 2]]
            if np.max(abs(near - base)) <= 5 and command[lo - 2 : hi + 2, i].max() <= 0.05:
                found.append(["left" if i == 0 else "right", int(lo), int(hi)])
    return found


def dropped_joint(s, a, lo, hi):
    """An isolated exact zero contradicted by both neighbours and the command."""
    x = s[lo:hi, :14]
    y = a[lo:hi, :14]
    fault = (
        (x[1:-1] == 0)
        & (abs(x[:-2]) > 0.5)
        & (abs(x[2:] - x[:-2]) < 0.025)
        & (abs(y[1:-1] - x[:-2]) < 0.08)
        & (abs(y[:-2] - y[2:]) < 0.04)
    )
    return bool(fault.any())


def convert(table, platform, profiles, source_info, stop, fps):
    raw = table.slice(0, stop)
    features = source_info["features"]
    state, sm = channels(raw, features, platform, "state")
    action, am = channels(raw, features, platform, "action")
    if not np.isfinite(state).all() or not np.isfinite(action).all() or not np.array_equal(sm, am):
        raise ValueError("Invalid GM100 joint data")
    derived = False
    for k in range(2):
        idx = slice(k * 7, k * 7 + len(CHAINS[platform]["left"]["names"]))
        cmd = action[:, idx]
        derived |= needs_fallback(
            state[:, idx],
            dict(
                command_range=np.ptp(cmd, axis=0).max(),
                same_row_copy=np.array_equal(cmd, state[:, idx]),
            ),
        )
    # The historical intake used raw actuator units to propose a conservative trim.
    raw_window = trim(state, sm, action, am, False, fps)
    for mat, mask, kind in [(state, sm, "state"), (action, am, "action")]:
        low, high = {"AgileX": (-0.012, 0.12), "GalaxeaR1Pro": (-3, 105), "AgiBotG1": (-1, 121)}[
            platform
        ]
        if platform == "AgiBotG1" and kind == "action":
            low, high = -0.01, 1.01
        g = mat[:, 28:30]
        if g.min() < low or g.max() > high:
            raise ValueError(f"{platform}: invalid {kind} gripper range")
        if (
            platform == "AgiBotG1"
            and kind == "state"
            and any(b == 35 and g[:, j].min() < 30 for j, b in enumerate(profiles))
        ):
            raise ValueError("35-profile gripper below calibration")
        mat[:, 28:30] = gripper(g, platform, kind, profiles)
        for k, side in enumerate(("left", "right")):
            spec = CHAINS[platform][side]
            a = 14 + 7 * k
            mat[:, a : a + 7] = pose(mat[:, 7 * k : 7 * k + len(spec["names"])], spec)
            mask[:, a : a + 7] = True
    if derived:
        action[:-1] = state[1:]
        action[-1] = 0
        am[-1] = False
    s, a = state.astype("float32"), action.astype("float32")
    lo, hi = trim(s, sm, a, am, derived, fps)
    bounds = max(raw_window[0], lo), min(raw_window[1], hi)
    mats = [np.pad(v, ((0, len(table) - len(raw)), (0, 0))) for v in (s, a, sm, am)]
    return mats, bounds, derived


def list_tasks(source):
    source = Path(source)
    for folder in sorted(source.glob("*/BM-*")):
        if folder.parent.name in CHAINS and (folder / "meta/info.json").is_file():
            yield folder.parent.name + "__" + folder.name


def open_task(path, subset=None):
    """Read <platform>/BM-xxx or the original .work/{source_v21,media_v3} layout."""
    unit = path.name
    if "__" in unit:
        platform, name = unit.split("__", 1)
        root = path.parent / platform / name
    else:
        platform, name = path.parent.name, unit
        root = path
    spec = CHAINS[platform]
    key = platform + "__" + name
    meta = root / "meta"
    src = load(meta / "info.json")
    fps = src["fps"]
    media = root.parents[2] / "media_v3" / platform / name
    verified = load(media / "verified.json") if (media / "verified.json").exists() else None
    if verified and verified["revision"] != REVISION:
        raise ValueError("Different GM100 media revision")
    mapping = dict(
        zip(
            ("head", "left_wrist", "right_wrist"),
            ("head_rgb", "left_wrist_rgb", "right_wrist_rgb")
            if platform == "GalaxeaR1Pro"
            else ("camera_top", "camera_wrist_left", "camera_wrist_right"),
        )
    )
    cameras = {role: "observation.images." + cam for role, cam in mapping.items()}
    rows = [
        r for r in lines(meta / "episodes.jsonl") if subset is None or r["episode_index"] in subset
    ]
    lengths = {r["episode_index"]: r["length"] for r in rows}
    tasks = lines(meta / "tasks.jsonl")
    words = {r["task_index"]: r["task"].replace("-", " ") for r in tasks}
    profile = dual_profile(
        "LingBot-GM-100",
        REVISION,
        src["robot_type"],
        fps,
        len(spec["left"]["names"]),
        [v["base"] for v in spec.values()],
        [v["tool"] for v in spec.values()],
        method="Same-side FK from calibrated joint chain; AgileX includes the jaw-centre offset.",
    )
    info = standard_info(
        fps, lengths, {k: src["features"][v] for k, v in cameras.items()}, profile["state_fields"]
    )
    info.update(robot_type=src["robot_type"], total_tasks=len(words))
    if not lengths:
        raise ValueError(f"{key}: no requested source episodes")
    raw_columns = [
        k
        for k in pq.read_schema(entry(root, src, min(lengths))).names
        if k not in {"frame_index", "episode_index", "timestamp", "task_index"}
    ]
    for k in raw_columns:
        info["features"]["source." + k] = src["features"].get(
            k, dict(dtype="int64", shape=[1], names=None)
        )
    validation = load(HERE / "gm100_validation.json").get(key, [])
    reviews = load(HERE / "gm100_reviews.json").get(key, {})
    prefixes = PREFIXES.get(platform + "/" + name, {})
    if platform == "AgiBotG1":
        anchors, consensus = classify(root, src, [dict(episode=i) for i in lengths])

    def episodes():
        for eid, n in lengths.items():
            file = entry(root, src, eid)
            table = pq.read_table(file)

            def vec(k):
                return np.asarray(table[k].to_pylist()).reshape(n)

            if not np.all(vec("episode_index") == eid) or not np.array_equal(
                vec("frame_index"), np.arange(n)
            ):
                raise ValueError("GM100 frame identity mismatch")
            review = prefixes.get(str(eid))
            if review and (
                n != review["source_frames"]
                or hashlib.sha256(file.read_bytes()).hexdigest() != review["sha256"]
            ):
                raise ValueError("Changed reviewed GM100 source")
            profiles = []
            if platform == "AgiBotG1":
                for k, x in enumerate(anchors[eid]):
                    endpoint = mode(x)
                    profiles.append(consensus[k] if endpoint is None else endpoint)
            why = []
            dropout = bool(review and review["decision"] == "exclude")
            unavailable = dropout or None in profiles
            if unavailable:
                why.append("confirmed_gripper_dropout" if dropout else "gripper_profile_unresolved")
                mats = [np.zeros((n, 55), dtype="float32") for _ in range(4)]
                bounds = (0, n)
                derived = False
            else:
                mats, bounds, derived = convert(
                    table, platform, profiles, src, review["stop"] if review else n, fps
                )
            if platform == "AgileX" and dropped_joint(*mats[:2], *bounds):
                why.append("confirmed_joint_feedback_zero")
            events = []
            vote = reviews.get(str(eid))
            if platform == "AgiBotG1" and not unavailable:
                events = grip_transients(
                    np.asarray(table["observation.state.effector.position"].to_pylist()),
                    np.asarray(table["action.effector.position"].to_pylist()),
                    profiles,
                    bounds,
                )
                if vote and vote not in events:
                    raise ValueError(
                        f"{key}/{eid}: the reviewed gripper event no longer matches the raw signal"
                    )
                if events:
                    why.append(
                        "reviewed_gripper_feedback_mismatch" if vote else "gripper_feedback_review"
                    )
            tid = vec("task_index").astype(int)
            t = frame_table(eid, vec("timestamp").astype("float32"), *mats, task_index=tid)
            for k in raw_columns:
                col = table[k].combine_chunks()
                if info["features"]["source." + k]["shape"] == [1] and hasattr(col, "flatten"):
                    col = col.flatten()
                t = t.append_column("source." + k, col)
            # A reviewed suffix is outside the output episode, including its masks.
            # Keep the source length for camera validation and the original trim evidence.
            stop = review["stop"] if review and review["decision"] == "retain_prefix" else n
            views = []
            for role, cam in cameras.items():
                if verified:
                    loc = verified["views"][cam]["locations"][str(eid)]
                    c, f = loc["chunk_index"], loc["file_index"]
                    video = media / f"videos/{cam}/chunk-{c:03}/file-{f:03}.mp4"
                    if round(loc["from_timestamp"] * fps) != loc["frame_offset"]:
                        raise ValueError("Camera position disagrees with source frame")
                    views.append(
                        View(role, video, c, f, loc["from_timestamp"], loc["to_timestamp"])
                    )
                else:
                    video = root / src["video_path"].format(
                        video_key=cam, episode_chunk=eid // src["chunks_size"], episode_index=eid
                    )
                    views.append(View(role, video, eid // 1000, eid % 1000, 0, n / fps))
            yield Episode(
                dict(episode_index=eid, tasks=list(dict.fromkeys(words[i] for i in tid))),
                t,
                t.slice(0, stop),
                views,
                "unavailable" if unavailable else "next_state" if derived else "native",
                source_mask_window=(0, stop) if stop < n else None,
                next_slots=tuple(range(55)) if derived else (),
                training_window=bounds,
                require_dual_pose=not unavailable,
                reasons=tuple(why),
                split="validation" if eid in validation else "train",
                camera=check("reviewed_mapping", mapping=cameras),
                effector_type="gripper",
                effector=check(
                    "unavailable" if unavailable else "calibrated",
                    open_profile=profiles,
                    events=events,
                    review=vote or review,
                ),
                annotations=check("empty_placeholder"),
                language_record={"action_config": []},
                action_status="fieldwise_checked",
                action_evidence=dict(platform=platform),
            )

    vocab = pa.table({"task_index": list(words), "task": list(words.values())})
    return Task(info, vocab, lengths, None, episodes(), profile=profile)
