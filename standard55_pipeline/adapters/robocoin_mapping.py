"""RoboCOIN named channels, independent rotation evidence and absolute-command pairing."""

import re

import numpy as np
from scipy.spatial.transform import Rotation

from format.tools.common import SLOTS, map55

SIDES = ("left", "right")
WRISTS = (slice(17, 21), slice(24, 28))
EVIDENCE = "Publisher component names, simulation metadata and revision-specific rotation checks"


def raw_profile(source, info):
    robot = info.get("robot_type") or "publisher_robot_type_unspecified:" + source.name
    mapped = {}
    frames = {}
    notes = []
    for kind, col in [("state", "observation.state"), ("action", "action")]:
        fs = []
        feature = info["features"].get(col)
        names = feature.get("names") if feature else None
        if (
            not isinstance(names, list)
            or len(names) != feature["shape"][0]
            or len(set(names)) != len(names)
        ):
            raise ValueError("Missing/ambiguous component names: " + col)

        def add(slot, ix, quantity="joint_position", unit="rad", **kw):
            fs.append(
                dict(
                    source=col,
                    indices=ix,
                    slot=slot,
                    owner=robot,
                    quantity=quantity,
                    unit=unit,
                    component_names=[names[i] for i in ix],
                    provenance="measured" if kind == "state" else "derived",
                    **(
                        {
                            "method": "Publisher action: master/slave command or state-derived target; per-source distinction not published"
                        }
                        if kind == "action"
                        else {}
                    ),
                    **kw,
                )
            )

        for side in ["left", "right"]:
            for part, slot, maxn in [("arm", side + "_arm_joint", 7), ("hand", side + "_hand", 6)]:
                pairs = sorted(
                    (int(m.group(1)), i)
                    for i, n in enumerate(names)
                    if (m := re.fullmatch(side + "_" + part + r"_joint_(\d+)_rad", n))
                )
                if pairs:
                    if [x[0] for x in pairs] != list(range(1, len(pairs) + 1)):
                        raise ValueError("Noncontiguous joint names")
                    if len(pairs) <= maxn:
                        add(slot, [x[1] for x in pairs])
                    else:
                        notes.append(
                            f"{kind}:{side}_{part}: {len(pairs)} channels exceed slot width {maxn}; all retained in source, no truncation"
                        )
            hits = [
                i
                for i, n in enumerate(names)
                if n in (side + "_gripper_open", side + "_gripper_open_scale")
            ]
            if len(hits) > 1:
                raise ValueError("Ambiguous gripper")
            if hits:
                add(side + "_gripper", hits, "opening_directed_native_value", "source_native")
        # Only well-defined contiguous waist channels fit; do not truncate 5-axis torsos.
        ix = [i for i, n in enumerate(names) if re.fullmatch(r"torso_joint_[1-4]_rad", n)]
        alltorso = [n for n in names if n.startswith("torso_joint_")]
        if ix and len(ix) == len(alltorso):
            add("waist", sorted(ix, key=lambda i: names[i]))
        waist_named = [names.index(n) for n in ("waist_yaw_rad", "waist_pitch_rad") if n in names]
        if waist_named:
            if ix:
                raise ValueError("Ambiguous waist components")
            add("waist", waist_named)
        head_groups = [
            [names.index(n) for n in group if n in names]
            for group in [
                ("head_joint_1_rad", "head_joint_2_rad"),
                ("neck_joint_1_rad", "neck_joint_2_rad"),
                ("head_yaw_rad", "head_pitch_rad"),
            ]
        ]
        head_groups = [x for x in head_groups if x]
        if len(head_groups) > 1:
            raise ValueError("Ambiguous head/neck components")
        if head_groups:
            frame = "joint_local_" + robot
            frames[frame] = {
                "kind": "joint_local",
                "axes": "Per-joint rotation axes; geometric directions unspecified",
                "origin": "Per-robot head/neck joint zero; geometric axes not retargeted",
                "status": "publisher_named_joint",
                "evidence": EVIDENCE,
            }
            add("head", head_groups[0], frame=frame)
        for side in ["left", "right"]:
            arm = [f for f in fs if f["slot"] == side + "_arm_joint"]
            if len(arm) != 1 or len(arm[0]["indices"]) not in (6, 7):
                raise ValueError("Required arm joint representation missing/unsupported: " + side)
        # SDK Euler convention and SDK frames are not inferred. Keep original complete poses.
        sim = "eef_sim_pose_" + kind
        sf = info["features"].get(sim, {})
        sn = sf.get("names", [])
        for side in ["left", "right"]:
            sdk_names = [side + "_end_pos_" + a + "_m" for a in "xyz"] + [
                side + "_end_quat_" + a for a in "xyzw"
            ]
            if all(n in names for n in sdk_names):
                frame = "robocoin_sdk_" + robot
                frames[frame] = {
                    "kind": "publisher_sdk_frame",
                    "origin": "Native published SDK frame; exact origin not published; no cross-robot frame alignment claimed",
                    "axes": "Native SDK axes; no camera/world transform inferred",
                    "status": "native_frame_preserved",
                    "evidence": "Published meta/info.json component names: xyz meters and explicit quaternion xyzw",
                }
                fs.append(
                    dict(
                        source=col,
                        indices=[names.index(n) for n in sdk_names],
                        slot=side + "_eef",
                        owner=robot,
                        quantity="absolute_ee_pose",
                        unit="m",
                        frame=frame,
                        reference_point=side
                        + " original SDK end pose (exact physical link not published)",
                        quaternion_order="xyzw",
                        quaternion_recovery="normalize_and_reject_isolated_spike",
                        provenance="measured" if kind == "state" else "derived",
                        **(
                            {"method": "Published native SDK action pose; source row preserved"}
                            if kind == "action"
                            else {}
                        ),
                    )
                )
                continue
            wanted = [side + "_eef_pos_" + a for a in "xyz"]
            if all(x in sn for x in wanted):
                frame = "robocoin_sim_" + robot
                frames[frame] = {
                    "kind": "publisher_simulation_frame",
                    "origin": "Publisher specifies robot base or centre between feet; exact per-model URDF origin is not provided",
                    "axes": "x forward, y left, z up",
                    "status": "publisher_declared",
                    "evidence": EVIDENCE,
                }
                fs.append(
                    dict(
                        source=sim,
                        indices=[sn.index(x) for x in wanted],
                        components=[0, 1, 2],
                        slot=side + "_eef",
                        owner=robot,
                        quantity="absolute_ee_position",
                        unit="m",
                        frame=frame,
                        reference_point=side
                        + " publisher simulated end effector (exact link unspecified)",
                        provenance="derived",
                        method="Publisher simulation FK; original Euler values retained separately; quaternion convention not inferred",
                    )
                )
        used = {i for f in fs if f["source"] == col for i in f["indices"]}
        notes.append(
            {
                "kind": kind,
                "unmapped_source_components": [n for i, n in enumerate(names) if i not in used],
            }
        )
        mapped[kind] = fs
    return dict(
        state_fields=mapped["state"],
        action=dict(
            fields=mapped["action"],
            copy_detection_names={
                "state": info["features"]["observation.state"]["names"],
                "action": info["features"]["action"]["names"],
            },
        ),
        frames=frames,
        notes=notes,
        robot_type=robot,
    )


def raw_map(t, fields):
    values, mask = map55(t, [f for f in fields if not f["slot"].endswith("_gripper")])
    for f in fields:
        if f["slot"].endswith("_gripper"):
            j = SLOTS[f["slot"]][0]
            g = nums(t, f["source"])[:, f["indices"][0]]
            values[:, j] = np.where(np.isfinite(g), g, 0)
            mask[:, j] = np.isfinite(g)
    return values, mask.astype(bool)


def classify_episode(table, config, state, ms, action, ma):
    report = {
        "mode": "source_native",
        "reason": "not_confirmed_copy",
        "rows": len(table),
        "comparison": "exact original values over every mapped field and shared named raw component; entire episode",
        "command_provenance": "publisher supplied; command-vs-derived provenance not established by this label",
    }
    if len(table) < 3:
        return dict(report, reason="too_short")
    sf = {f["slot"]: f for f in config["state_fields"]}
    af = {f["slot"]: f for f in config["action"]["fields"]}
    if set(sf) != set(af):
        return dict(report, reason="different_mapped_fields")
    # Require every mapped value to be valid; invalid/unknown rotations cannot prove a copy.
    for slot, f in sf.items():
        g = af[slot]
        for key in (
            "components",
            "component_names",
            "unit",
            "source_unit",
            "frame",
            "quaternion_order",
        ):
            if f.get(key) != g.get(key):
                return dict(report, reason="different_field_semantics:" + slot)
        x = np.asarray(table[f["source"]].to_pylist(), dtype=np.float64)
        y = np.asarray(table[g["source"]].to_pylist(), dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        if y.ndim == 1:
            y = y[:, None]
        x = x[:, f["indices"]]
        y = y[:, g["indices"]]
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            return dict(report, reason="nonfinite:" + slot)
        if not np.array_equal(x, y):
            return dict(report, reason="source_values_differ:" + slot)
    names = config.get("action", {}).get("copy_detection_names", {})
    sn, an = names.get("state", []), names.get("action", [])
    shared = [n for n in sn if n in an]
    if shared:
        x = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)[
            :, [sn.index(n) for n in shared]
        ]
        y = np.asarray(table["action"].to_pylist(), dtype=np.float64)[
            :, [an.index(n) for n in shared]
        ]
        if not np.isfinite(x).all() or not np.array_equal(x, y):
            return dict(report, reason="shared_raw_components_differ")
    core = np.r_[0:14, 28:30]
    used = (ms[:, core] > 0).any(0)
    if not used.any() or not (ms[:, core][:, used] > 0).all() or not np.array_equal(ms, ma):
        return dict(report, reason="invalid_or_different_masks")
    if not np.any(np.abs(np.diff(state[:, core][:, used].astype(np.float64), axis=0)) > 1e-6):
        return dict(report, reason="static_ambiguous")
    return dict(
        report,
        mode="derived_next_state",
        reason="dynamic_full_episode_exact_copy",
        terminal="all action values and masks zero; no next frame",
        source_step=1,
    )


def require(test, msg):
    if not test:
        raise ValueError(msg)


def nums(t, k):
    return np.asarray(t[k].to_pylist())


def pose(t, info, prof, role, x, m, axes):
    feats = info["features"]
    main = "observation.state" if role == "state" else "action"
    sim = "eef_sim_pose_" + role
    names = lambda c: feats.get(c, {}).get("names") or []
    details = {}
    fields = prof["state_fields"] if role == "state" else prof["action"]["fields"]
    for side, j in [("left", 14), ("right", 21)]:
        slot = next((f for f in fields if f["slot"] == side + "_eef"), None)
        if slot and slot.get("quaternion_order"):
            details[side] = {
                "source": slot["source"],
                "rotation": "publisher_quaternion",
                "masked_frames": int((m[:, j + 3] == 0).sum()),
            }
            continue
        col = slot["source"] if slot else main
        nn = names(col)
        if slot:
            require(col == sim and slot["components"] == [0, 1, 2], "unrecognized EEF source")
            pos = [side + "_eef_pos_" + k for k in "xyz"]
            require([nn[i] for i in slot["indices"]] == pos, "EEF position order")
            groups = [[side + "_eef_" + prefix + k for k in "xyz"] for prefix in ("ori_", "rot_")]
        else:
            pos = [side + "_eef_pos_" + k + "_m" for k in "xyz"]
            groups = [[side + "_eef_rot_euler_" + k + "_rad" for k in "xyz"]]
        if not all(k in nn for k in pos):
            details[side] = {"source": None, "rotation": "mask_missing"}
            continue
        a = nums(t, col)
        v = a[:, [nn.index(k) for k in pos]]
        valid = np.isfinite(v)
        x[:, j : j + 3] = np.where(valid, v, 0)
        m[:, j : j + 3] = valid
        ang = next((gr for gr in groups if all(k in nn for k in gr)), None)
        details[side] = {
            "source": col,
            "xyz": pos,
            "rotation": "mask_no_convention" if ang else "mask_missing",
            "euler": ang,
        }
        if not ang or side not in axes.get(role, []):
            continue
        e = a[:, [nn.index(k) for k in ang]]
        good = np.isfinite(e).all(1) & valid.all(1)
        qu = np.zeros((len(t), 4))
        if good.any():
            q = Rotation.from_euler("xyz", e[good], degrees=False).as_quat()
            flip = np.r_[1, np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1, 1))]
            qu[good] = q * flip[:, None]
        x[:, j + 3 : j + 7] = qu
        m[:, j + 3 : j + 7] = good[:, None]
        details[side].update(rotation="extrinsic_xyz_rad_to_xyzw", masked_frames=int((~good).sum()))
    return details


def matrix(t, k):
    return t[k].combine_chunks().flatten().to_numpy(zero_copy_only=False).reshape(len(t), -1)


def gripper(t, values, mask, role, features):
    field = "gripper_open_scale_" + role
    column = field
    names = features.get(field, {}).get("names") or []
    audit = []
    for i, side in enumerate(SIDES):
        slot = 28 + i
        colname = side + "_gripper_open_scale"
        valid = mask[:, slot].copy()
        raw = values[:, slot].copy()
        mask[:, slot] = False
        values[:, slot] = 0
        why = "no_usable_gripper"
        if valid.any():
            why = "missing_declared_scale"
            if colname in names and column in t.column_names:
                scale = matrix(t, column)[:, names.index(colname)]
                x, y = raw[valid], scale[valid]
                why = "invalid_scale"
                if np.isfinite(y).all() and np.min(y) >= 0 and np.max(y) <= 1:
                    order = np.argsort(x, kind="stable")
                    x = x[order]
                    y = y[order]
                    starts = np.r_[0, np.flatnonzero(np.diff(x) > 0) + 1]
                    top = np.maximum.reduceat(y, starts)
                    low = np.minimum.reduceat(y, starts)
                    inversion = (
                        np.max(np.maximum.accumulate(top)[:-1] - low[1:]) if len(top) > 1 else 0
                    )
                    why = "raw_scale_disagreement"
                    if max(float(inversion), float((top - low).max())) <= 0.05:
                        values[valid, slot] = scale[valid]
                        mask[valid, slot] = True
                        why = "publisher_open_fraction"
        audit.append(why)
    return audit


def clean(values, mask):
    mask &= np.isfinite(values)
    mask[:, 48:] = False
    for cols in (slice(14, 17), slice(21, 24)):
        mask[:, cols] &= mask[:, cols].all(axis=1, keepdims=True)
    both = all(
        mask[:, sl].all() and np.allclose(np.linalg.norm(values[:, sl], axis=1), 1, atol=2e-5)
        for sl in WRISTS
    )
    for sl in WRISTS:
        if not both:
            mask[:, sl] = False
        else:
            q = values[:, sl]
            signs = np.r_[1, np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1, 1))]
            q *= signs[:, None]
    values[~mask] = 0


def tracking(s, a, sm, am, peers=()):
    """Compare published-row absolute joint targets with their own trajectory and time-shuffled controls.
    No time shift is ever applied to a label. Quiet channels do not vote."""
    dims = sm.all(0) & am.all(0)
    if not dims.any():
        return "unavailable", None
    s = s[:, dims].astype(float)
    a = a[:, dims].astype(float)
    n = len(s)
    if n < 12:
        return "unresolved", None
    ix = np.unique(np.linspace(0, n - 1, min(n, 192), dtype=int))
    # Repeated exact copies of a different recorded frame are a distinct timing diagnostic.
    # Test moving observations only. A documented next-state target (+1) is allowed.
    interior = ix[(ix >= 5) & (ix < n - 5)]
    changing = (
        interior[np.any(s[interior] != s[interior - 1], axis=1)] if len(interior) else interior
    )
    if len(changing) >= 8:
        offsets = [k for k in range(-4, 5) if np.array_equal(a[changing], s[changing + k])]
        if len(offsets) == 1 and offsets[0] not in (0, 1):
            return "unresolved_exact_offset_" + str(offsets[0]), None
    span = np.ptp(s[ix], axis=0)
    excited = (span > 1e-4) & (np.ptp(a[ix], axis=0) > 1e-4)
    if not excited.any():
        return "quiet", None
    # Normalise by the observed excursion to avoid a single high-amplitude joint dominating.
    a = a[:, excited]
    s = s[:, excited]
    span = span[excited]

    def loss(j):
        return np.mean(np.abs(a[ix] - s[j]) / span, axis=0)

    aligned = loss(ix)
    random_order = np.random.default_rng(1931).permutation(n)
    controls = np.stack(
        [
            loss((ix + n // 3) % n),
            loss((ix + 2 * n // 3) % n),
            loss(n - 1 - ix),
            loss(random_order[ix]),
        ]
    )
    baseline = np.min(controls, axis=0)
    valid = baseline > 1e-10
    if not valid.any():
        return "unresolved", None
    ratio = float(np.median(aligned[valid] / baseline[valid]))
    # Match short-window motion as well as absolute positions. Similar episodes can share the same gross trajectory.
    hop = max(2, min(24, n // 48))
    q = ix[ix + 2 * hop < n]
    if len(q) < 8:
        return "unresolved", round(ratio, 5)
    da = (a[q + hop] - a[q]) / span
    scores = []
    for lag in (0, hop // 2, hop):
        ds = (s[q + lag + hop] - s[q + lag]) / span
        denom = np.linalg.norm(da, axis=0) * np.linalg.norm(ds, axis=0)
        valid = denom > 1e-9
        if valid.any():
            scores.append(
                float(np.median(np.sum(da[:, valid] * ds[:, valid], axis=0) / denom[valid]))
            )
    # Compare the same target with other demonstrations of the same task at matched episode progress.
    alternatives = []
    for peer in peers:
        z = np.rint(ix / (n - 1) * (len(peer) - 1)).astype(int)
        v = peer[z][:, dims][:, excited]
        distance = np.mean(np.abs(a[ix] - v) / span, axis=0)
        informative = distance > 1e-9
        if informative.any():
            alternatives.append(float(np.median(aligned[informative] / distance[informative])))
    if alternatives and min(alternatives) >= 0.50 and ratio >= 0.05:
        return "unresolved_peer", round(ratio, 5)
    supported = ratio < (0.30 if alternatives else 0.20) and scores and max(scores) >= 0.65
    return ("supported" if supported else "unresolved"), round(ratio, 5)


def original_pose(t, info, prof, axes, source_name, source_id):
    """Compare simultaneous equal joints with the independent simulation channels."""
    n = len(t)
    s, ms = raw_map(t, prof["state_fields"])
    a, ma = raw_map(t, prof["action"]["fields"])
    decision = classify_episode(t, prof, s, ms, a, ma)
    if (
        decision["mode"] == "derived_next_state"
        and "eef_sim_pose_state" in t.column_names
        and "eef_sim_pose_action" in t.column_names
    ):
        if not np.array_equal(
            nums(t, "eef_sim_pose_state"), nums(t, "eef_sim_pose_action"), equal_nan=True
        ):
            decision.update(
                mode="source_native", reason="publisher_sim_pose_state_and_action_differ"
            )
    ps = pose(t, info, prof, "state", s, ms, axes)
    derived = decision["mode"] == "derived_next_state"
    pose_qc = {}
    if derived:
        a = np.zeros_like(s)
        ma = np.zeros_like(ms)
        a[:-1] = s[1:]
        ma[:-1] = ms[1:]
        ap = {"source": "next_state", "target_step": 1}
    else:
        ap = pose(t, info, prof, "action", a, ma, axes)
        for side, j, k in [("left", 14, 0), ("right", 21, 7)]:
            if (
                ap[side].get("source") != "eef_sim_pose_action"
                or ps[side].get("source") != "eef_sim_pose_state"
            ):
                continue
            avail = (ms[:, k : k + 7] > 0) & (ma[:, k : k + 7] > 0)
            used = avail.any(0)
            if not used.any():
                continue
            sj = s[:, k : k + 7][:, used]
            aj = a[:, k : k + 7][:, used]
            eq = (sj == aj).all(1) & avail[:, used].all(1)
            dynamic = np.r_[False, np.any(np.diff(sj, axis=0) != 0, axis=1)]
            pos = (
                eq
                & dynamic
                & ms[:, j : j + 3].all(1)
                & ma[:, j : j + 3].all(1)
                & (np.linalg.norm(s[:, j : j + 3] - a[:, j : j + 3], axis=1) > 0.02)
            )
            # Direct comparison of identical encoded Euler triples is insufficient across wraps.
            if ps[side].get("euler") and ap[side].get("euler"):
                rr = []
                for role, rec in [("state", ps[side]), ("action", ap[side])]:
                    col = rec["source"]
                    nn = info["features"][col]["names"]
                    rr.append(nums(t, col)[:, [nn.index(v) for v in rec["euler"]]])
                ok = np.isfinite(np.c_[rr[0], rr[1]]).all(1) & eq & dynamic
                ang = np.zeros(n)
                if ok.any():
                    ang[ok] = np.rad2deg(
                        (
                            Rotation.from_euler("xyz", rr[0][ok]).inv()
                            * Rotation.from_euler("xyz", rr[1][ok])
                        ).magnitude()
                    )

            known_rotation = (
                source_name == "Galaxea_R1_Lite_storage_object_yellow_basket" and source_id == 1
            )
            angular = (
                ok & (ang > 10)
                if ps[side].get("euler") and ap[side].get("euler")
                else np.zeros(n, bool)
            )
            if pos.any() or angular.any() or known_rotation:
                if pos.any():
                    ma[:, j : j + 3] = 0
                    a[:, j : j + 3] = 0
                if angular.any() or known_rotation:
                    ma[:, j + 3 : j + 7] = 0
                    a[:, j + 3 : j + 7] = 0
                pose_qc[side] = dict(
                    reason="equal_joint_inconsistent_sim_pose",
                    position_disagreement_frames=int(pos.sum()),
                    rotation_disagreement_frames=int(angular.sum()),
                    rotation_reference_hold=known_rotation,
                )
    return s, ms, a, ma, decision, ps, ap, pose_qc
