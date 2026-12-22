"""ABC-130k production policy. Decode raw MCAPs using the common source reader."""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
from scipy.spatial.transform import Rotation

from standard55_pipeline.adapters import abc_mcap as raw
from standard55_pipeline.adapters.profiles import dual_profile
from standard55_pipeline.quality import matrices, spikes, trim

REVISION = "d4c79f5aecb902f3157e6139661cb1b0b2a36689"
MODEL = json.loads(Path(__file__).with_name("abc_chain.json").read_bytes())


def pose(side, q):
    """Six local z rotations, published fixed transforms and the grasp site. xyzw, w >= 0."""
    transform = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
    for i, step in enumerate(MODEL[side]):
        transform = transform @ step
        if i < 6:
            transform[:, :3, :3] = (
                transform[:, :3, :3] @ Rotation.from_euler("z", q[:, i : i + 1]).as_matrix()
            )
    quat = Rotation.from_matrix(transform[:, :3, :3]).as_quat(canonical=True)
    return np.column_stack((transform[:, :3, 3], quat)).astype("float32")


def transforms(v):
    t = np.broadcast_to(np.eye(4), (len(v), 4, 4)).copy()
    t[:, :3, :3] = Rotation.from_quat(v[:, 3:]).as_matrix()
    t[:, :3, 3] = v[:, :3]
    return t


def verify_mount(t, side, j, p):
    """Fit a single fixed installation offset. Use it only for verification, never in targets."""
    base = None
    meters = degrees = 0.0
    tested = 0
    for kind in ("state", "action"):
        x = np.asarray(t["source." + kind + "_unified"].to_pylist(), dtype="float32")
        m = np.asarray(t["source.mask_" + kind].to_pylist(), dtype=bool)
        ix = np.r_[j : j + 6, p : p + 7]
        ids = np.flatnonzero((m[:, ix] & np.isfinite(x[:, ix])).all(1))
        if not len(ids):
            continue
        ids = ids[np.linspace(0, len(ids) - 1, min(12, len(ids)), dtype=int)]
        native = transforms(x[ids, p : p + 7])
        local = transforms(pose(side, x[ids, j : j + 6]))
        if base is None:
            base = native[0] @ np.linalg.inv(local[0])
        expected = base @ local
        meters = max(
            meters, float(np.linalg.norm(native[:, :3, 3] - expected[:, :3, 3], axis=1).max())
        )
        rot = np.swapaxes(native[:, :3, :3], 1, 2) @ expected[:, :3, :3]
        degrees = max(degrees, float(np.rad2deg(Rotation.from_matrix(rot).magnitude()).max()))
        tested += len(ids)
    return dict(checked=tested, max_m=meters, max_deg=degrees)


def longest(valid, lo, hi):
    edges = np.flatnonzero(np.diff(np.r_[False, valid[lo:hi], False])).reshape(-1, 2) + lo
    if not len(edges):
        return lo, lo
    return tuple(map(int, edges[np.argmax(edges[:, 1] - edges[:, 0])]))


def recover(ep):
    t = ep.published
    s, a, sm, am = [x.copy() for x in matrices(t)]
    original = tuple(map(int, trim(s, sm == 1, a, am == 1, bool(ep.next_slots), 30)))
    clock = t["source.timestamp_ns"].to_numpy()
    camera = np.ones(len(s), bool)
    for role in raw.ROLES:
        camera &= abs(t["source." + role + "_timestamp_ns"].to_numpy() - clock) * 30 <= 10**9
    valid = camera.copy()
    for key in ("mask_state", "mask_action", "source.mask_state", "source.mask_action"):
        m = np.asarray(t[key].to_pylist())
        valid &= np.isin(m, [0, 1]).all(1) & (m[:, m.max(0) > 0] == 1).all(1)
    valid &= (sm == am).all(1) & (sm[:, np.r_[0:6, 7:13, 28, 29]] == 1).all(1)
    lo, hi = longest(valid, *original)
    ca, cb = longest(camera, *original)
    mount = {}
    following = set(ep.next_slots)
    spikes_found = {}
    for side, j, p in (("left", 0, 14), ("right", 7, 21)):
        fit = mount[side] = verify_mount(t, side, j, p)
        trusted = fit["max_m"] <= 0.001 and fit["max_deg"] <= 0.1
        good = trusted & (sm[:, j : j + 6] == 1).all(1) & (am[:, j : j + 6] == 1).all(1)
        for role, x, m in (("state", s, sm), ("action", a, am)):
            genuine = good & np.isfinite(x[:, j : j + 6]).all(1)
            out = pose(side, np.where(genuine[:, None], x[:, j : j + 6], 0))
            hits = spikes(
                np.where(genuine[:, None], out[:, 3:], np.nan),
                np.arange(len(t)) / 30,
                np.arange(len(t)),
                30,
            )
            if hits:
                spikes_found[side + "_" + role] = hits
            x[:, p : p + 7] = np.where(genuine[:, None], out, 0)
            m[:, p : p + 7] = genuine[:, None]
        following.difference_update(range(p, p + 7))
        if set(range(j, j + 6)) <= following:
            following.update(range(p, p + 7))
    reasons = []
    if hi - lo < 33:
        reasons.append(
            "camera_no_33_aligned_frames" if cb - ca < 33 else "no_common_33_camera_numeric_frames"
        )
    elif any(r["max_m"] > 0.001 or r["max_deg"] > 0.1 for r in mount.values()):
        reasons.append("native_geometry_disagreement")
    elif spikes_found:
        reasons.append("fk_wrist_spike")
    elif original != (lo, hi) and any(
        r["start_frame"] < lo or r["end_frame"] > hi for r in ep.language_record["action_config"]
    ):
        reasons.append("subtask_needs_review")
    # Keep the MCU readings in source.*. Do not silently hide a unit error.
    for role, x in (("state", s), ("action", a)):
        g = x[:, 28:30]
        excess = np.abs(g - np.clip(g, 0, 1))
        if not np.isfinite(g).all() or excess.max() > 0.001:
            raise ValueError(f"ABC {role} gripper outside normalized range by more than 0.001")
        ep.effector["result"][role + "_clipping"] = dict(
            values=int((excess > 0).sum()), max_abs=float(excess.max())
        )
        np.clip(g, 0, 1, out=g)
    for name, v in zip(raw.VECTORS, [s, a, sm, am]):
        col = pa.FixedSizeListArray.from_arrays(pa.array(v.astype("float32").ravel()), 55)
        t = t.set_column(t.schema.get_field_index(name), name, col)
    ep.published = t
    ep.training_window = (lo, hi) if hi - lo >= 2 else original
    ep.masks_in_window = True
    ep.keep_source_split = True
    ep.source_mask_window = None
    ep.reasons = tuple(reasons)
    ep.camera["status"] = "reviewed_snapshot_mapping"
    ep.camera["result"].update(aligned_window=[lo, hi], original_window=original)
    ep.next_slots = tuple(sorted(following))
    ep.action_evidence.update(
        successor_slots=list(ep.next_slots),
        arm_base_fit=mount,
        model=MODEL["mjcf_sha256"],
        fk_spikes=spikes_found,
    )
    return ep


def open_task(path, *, subset=None, scratch):
    # Never use a media destination embedded in an old job file.
    if path.is_file():
        plan = json.loads(path.read_bytes())
    else:
        files = sorted(path.glob("episode_*/episode.mcap"))
        if not files:
            raise ValueError("Expected <revision>/data/<split>/<task>/episode_*/episode.mcap")
        root = path.parents[2]
        plan = dict(
            source=str(root),
            split=path.parent.name,
            episodes=[str(p.relative_to(root)) for p in files],
        )
    root = Path(plan["source"])
    if root.name != REVISION or plan["split"] not in ("train", "val"):
        raise ValueError("ABC camera decisions are bound to the reviewed source revision and split")
    selected = range(len(plan["episodes"])) if subset is None else sorted(subset)
    if any(i < 0 or i >= len(plan["episodes"]) for i in selected):
        raise ValueError(
            f"ABC sample index out of bounds for {len(plan['episodes'])} source episodes"
        )
    paths = [Path(plan["episodes"][i]) for i in selected]
    if not paths or any(
        p.is_absolute()
        or ".." in p.parts
        or p.parts[:2] != ("data", plan["split"])
        or len(p.parts) != 5
        or p.name != "episode.mcap"
        for p in paths
    ):
        raise ValueError("Expected ABC source-relative episode paths from one split")
    if len({p.parts[2] for p in paths}) != 1 or len(set(paths)) != len(paths):
        raise ValueError("Expected a single ABC task with unique episodes")
    layout = raw.profile(root / paths[0], verify_dimensions=True)
    if any(raw.profile(root / p, verify_dimensions=True) != layout for p in paths[1:]):
        raise ValueError("Mixed camera layouts. Use one manifest per split and camera layout.")
    plan.update(layout=layout, episodes=list(map(str, paths)))
    task = raw.open_task(path, plan=plan, transform=recover, scratch=scratch)
    task.profile = dual_profile(
        "ABC-130k",
        REVISION,
        "xdof_abc_dual_arm",
        30,
        6,
        ["left_yam_base", "right_yam_base"],
        ["left_grasp_site", "right_grasp_site"],
        split=plan["split"],
        method="Per-arm grasp-site FK from YAM MJCF and same-row joint target.",
    )
    if subset is not None:
        # MCAP enumerates only the selected paths. Keep the permanent UUID in metadata.
        ids = sorted(subset)
        task.lengths = {ids[i]: v for i, v in task.lengths.items()}
        old = task.episodes

        def numbered():
            for key, ep in zip(ids, old, strict=True):
                ep.metadata["episode_index"] = key
                for attr in ("source", "published"):
                    t = getattr(ep, attr)
                    setattr(
                        ep,
                        attr,
                        t.set_column(
                            t.schema.get_field_index("episode_index"),
                            "episode_index",
                            pa.array(np.full(len(t), key)),
                        ),
                    )
                yield ep

        task.episodes = numbered()
    return task
