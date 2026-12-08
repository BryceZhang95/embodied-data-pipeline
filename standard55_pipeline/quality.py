"""Use the installed QC toolkit for every adapter, including the independent disk replay."""

import json
import sys
from pathlib import Path

import numpy as np

from . import check

qc_dir = Path(__file__).resolve().parents[1] / "tools/dataset_handoff/quality-control"
sys.path.insert(0, str(qc_dir))
from methods.episode_masks import apply_gate, check_episode_masks, scan_root
from methods.qc_baseline.baseline import inspect
from methods.rotation_spikes import column_array, rotations, spikes
from methods.validation import check_target
from methods.window_and_scores import consistency, smooth, trim
from release_io import identity, validate

CONFIG = json.loads((qc_dir / "methods/kinematics.json").read_bytes())


def matrices(table):
    return [
        column_array(table, key)
        for key in ("state_unified", "action_unified", "mask_state", "mask_action")
    ]


def source_mask_gate(ep, rs, ra, full):
    """Keep whole-source evidence and restrict the gate to a documented acquisition overlap."""
    start, stop = ep.source_mask_window
    required_stop = ep.source_start + len(ep.published) + int(bool(ep.next_slots))
    if not (0 <= start <= ep.source_start and required_stop <= stop <= len(rs)):
        raise ValueError("Source mask window excludes published rows or a required successor")
    effective = check_episode_masks(rs[start:stop], ra[start:stop])
    # Return all diagnostic frame numbers on the same source clock as the full scan.
    for name in ("mask_state", "mask_action"):
        detail = effective[name]
        if "change_frames" in detail:
            detail["change_frames"] = [start + i for i in detail["change_frames"]]
        if "first_nonbinary_frame" in detail:
            detail["first_nonbinary_frame"] += start
    if not effective["ok"]:
        status = "failed_in_window"
    elif not full["ok"]:
        status = "warning_outside_window"
    else:
        status = "passed"
    return dict(status=status, source_window=[start, stop], effective_masks=effective)


def assess(ep, info, views, final_root):
    eid = ep.metadata["episode_index"]
    fps = info["fps"]
    native_s, native_a, rs, ra = matrices(ep.source)
    x, y, ms, ma = matrices(ep.published)
    n = len(x)
    source_masks = check_episode_masks(rs, ra)
    sm, am = rs == 1, ra == 1
    # Preserve nonbinary published values for the independent disk gate. Numerical
    # diagnostics operate only on slots explicitly enabled by the adapter.
    xs, ys = ms == 1, ma == 1
    raw_clock = ep.source["timestamp"].to_numpy()
    raw_fid = ep.source["frame_index"].to_numpy()
    clock = ep.published["timestamp"].to_numpy()
    if any(j < 0 or j >= 55 for j in ep.next_slots):
        raise ValueError("next_slots outside Standard55")
    slots = np.zeros(55, dtype=bool)
    slots[list(ep.next_slots)] = True
    derived = bool(slots.any())
    lo, hi = map(int, trim(x, xs, y, ys, derived, fps))
    target = check_target(x, y, xs, ys, lo, hi, slots)
    following = consistency(native_s, native_a, sm, am, "source_native", np.ones(len(sm), bool))
    kin = inspect(
        dict(
            episode_index=ep.published["episode_index"].to_numpy(),
            frame_index=ep.published["frame_index"].to_numpy(),
            timestamp=clock,
            state_unified=x,
            mask_state=xs,
        ),
        info,
        CONFIG,
    )
    motion, eligible = smooth(x, xs, np.ones(n, bool), clock, fps, lo, hi)
    wrist = {}
    for role, values, enabled in [("state", native_s, sm), ("native_action", native_a, am)]:
        for side, j in [("left", 17), ("right", 24)]:
            q = rotations(np.where(enabled[:, j : j + 4], values[:, j : j + 4], np.nan), "xyzw")
            wrist[f"{role}.{side}"] = dict(
                valid=int(np.isfinite(q).all(1).sum()), spikes=spikes(q, raw_clock, raw_fid, fps)
            )
    reasons = list(ep.reasons)
    if not all(v["ok"] for v in views.values()):
        reasons.append("video_interval_or_clock_mismatch")
    bad = any(
        target[k]
        for k in ("invalid_next_targets", "nonfinite_state", "nonfinite_action", "mask_differences")
    )
    if bad:
        reasons.append("action_target_validation_failed")
    mask_evidence = {"source_episode_masks": source_masks}
    source_ok = source_masks["ok"]
    if ep.source_mask_window is not None:
        gate = source_mask_gate(ep, rs, ra, source_masks)
        mask_evidence["source_mask_gate"] = gate
        source_ok = gate["effective_masks"]["ok"]
    if not source_ok:
        reasons.append("source_episode_mask_invalid")
    if ep.require_dual_pose and not (xs[:, 14:28].all() and ys[:, 14:28].all()):
        reasons.append("incomplete_dual_pose")
    relevant_wrists = ["state.left", "state.right"]
    for side, start in [("left", 17), ("right", 24)]:
        if not slots[start : start + 4].all():
            relevant_wrists.append("native_action." + side)
    if ep.review_wrist_spikes and any(wrist[k]["spikes"] for k in relevant_wrists):
        reasons.append("wrist_spike_requires_verification")
    if not reasons and ep.split is None:
        reasons.append("pending_release")
    action_status = ep.action_status or ("derived_validated" if derived else "review")
    qc = dict(
        integrity=check(
            "checked", source_frames=len(sm), views=views, **mask_evidence
        ),
        camera=ep.camera,
        window=check(
            "checked", training_window=[lo, hi], original_frames=len(sm), published_frames=n, fps=fps
        ),
        wrist_pose=check("checked_candidates", source=wrist),
        action_target=check(
            "review" if bad else action_status,
            source=ep.action_kind,
            **ep.action_evidence,
            native_following=following,
            validation=target,
        ),
        motion=check(
            "scored",
            kinematics=kin,
            ldlj_windows=len(motion),
            eligible_windows=eligible,
            ldlj_median=float(np.median([w["score"] for w in motion])) if motion else None,
        ),
        effector=ep.effector,
        annotations=ep.annotations,
    )
    record = dict(
        lerobot_path=str(final_root),
        episode_index=eid,
        is_trainable=not reasons,
        split=None if reasons else ep.split,
        effector_type=ep.effector_type,
        exclusion_reasons=list(dict.fromkeys(reasons)),
        qc_results=qc,
    )
    index = dict(
        episode_index=eid,
        source_episode_id=eid,
        window=[lo, hi],
        views=list(views.values()),
        kind=ep.action_kind,
        anchors=hi - lo - 1,
    )
    return record, index


def replay_masks(work, out, count):
    """Read every output mask from Parquet before a task can receive a completion receipt."""
    evidence = scan_root(out)
    raw_failed = source_blocked = outside_only = final_failed = checked = 0
    windowed = False
    first = work / "qc-first-pass.jsonl"
    with first.open() as src, (work / "episode-qc.jsonl").open("w") as dest:
        for line in src:
            rec = json.loads(line)
            mask = evidence.pop(rec["episode_index"])
            integrity = rec["qc_results"]["integrity"]
            apply_gate(rec, integrity, mask)
            validate(identity(rec), rec)
            checked += 1
            raw_failed += not integrity["result"]["source_episode_masks"]["ok"]
            gate = integrity["result"].get("source_mask_gate")
            if gate is None:
                source_blocked += not integrity["result"]["source_episode_masks"]["ok"]
            else:
                windowed = True
                source_blocked += gate["status"] == "failed_in_window"
                outside_only += gate["status"] == "warning_outside_window"
            final_failed += not mask["ok"]
            dest.write(json.dumps(rec, allow_nan=False) + "\n")
    if evidence or checked != count:
        raise ValueError("Incomplete mask replay")
    first.unlink()
    counts = dict(episode_masks_checked=checked, published_mask_failed=final_failed,
                  source_mask_failed=source_blocked)
    if windowed:
        counts.update(source_mask_raw_failed=raw_failed, source_mask_outside_only=outside_only)
    return counts
