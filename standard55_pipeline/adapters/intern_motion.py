"""Frozen InternData-A1 simulation motion checks, 30 Hz, metres, xyzw or wxyz.

Initial jumps use all observations. Later events use the half-open training window.
Only explicit reviewer votes are stored. No prior QC outcomes are read at runtime.
"""

import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks


def rot_step(q):
    q = q.astype(float)
    q /= np.maximum(1e-10, np.linalg.norm(q, axis=1, keepdims=True))
    return np.degrees(2 * np.arccos(np.clip(np.abs((q[1:] * q[:-1]).sum(axis=1)), 0, 1)))


def joint_step(j):
    return np.degrees(np.abs((np.diff(j.astype(float), axis=0) + np.pi) % (2 * np.pi) - np.pi))


# Each pair is a conjunction, evaluated on the same arm and event.
CUTS = {
    "gripper": (10, 1.0),
    "wobble": (4, 0.15),
    "burst": (6.5, 3.0),
    "rotation": (11.5, 6.0),
    "joint": (15.0, 6.0),
    "jump": (0.8, 2.4),
    "jump_residual": (1.0, 2.0),
    "rotation_run": (10.5, 2.4),
    "grip_spread": (8, 0.70),
}


def strongest(key, first, second, frames):
    """A margin >= 1 means both thresholds passed. Keep one reproducible witness."""
    a, b = CUTS[key]
    margins = np.minimum(first / a, second / b)
    i = int(np.argmax(margins))
    return (float(margins[i]), int(frames[i]), float(first[i]), float(second[i]))


def measure(pose, grip, joints):
    out = {}
    n = len(grip)
    dx = np.diff(pose[:, :3].astype(float), axis=0) * 100
    step = np.linalg.norm(dx, axis=1)
    if n >= 31:

        def reversal(key, mask, amplitude):
            cnt = np.convolve(mask.astype(float), np.ones(29), "valid")
            total = np.convolve(np.minimum(10, amplitude) * mask, np.ones(29), "valid")
            return strongest(key, cnt, total / np.maximum(1, cnt), np.arange(len(cnt)) + 15)

        dg = np.diff(grip.astype(float)) * 100
        mag = np.minimum(np.abs(dg[:-1]), np.abs(dg[1:]))
        out["gripper"] = reversal("gripper", (dg[:-1] * dg[1:] < 0) & (mag >= 0.5), mag)
        # Count only turning points and measure the opening span between those
        # points. A single ordinary closing step cannot supply the span.
        turns = (dg[:-1] * dg[1:] < 0) & (mag >= 0.5)
        opening = grip[1:-1].astype(float) * 100
        windows = np.lib.stride_tricks.sliding_window_view
        hi = windows(np.where(turns, opening, -np.inf), 29).max(axis=1)
        lo = windows(np.where(turns, opening, np.inf), 29).min(axis=1)
        counts = np.convolve(turns.astype(float), np.ones(29), "valid")
        amplitudes = np.convolve(np.minimum(10, mag) * turns, np.ones(29), "valid") / np.maximum(
            1, counts
        )
        broad = (hi - lo) >= 3.0
        if broad.any():
            out["grip_spread"] = strongest(
                "grip_spread", counts[broad], amplitudes[broad], np.flatnonzero(broad) + 15
            )
        mag = np.minimum(step[:-1], step[1:])
        out["wobble"] = reversal(
            "wobble",
            ((dx[:-1] * dx[1:]).sum(axis=1) < -0.45 * step[:-1] * step[1:]) & (mag >= 0.12),
            mag,
        )
    if n >= 12:
        a = np.arange(4, n - 7)
        dis = np.linalg.norm(pose[a + 3, :3].astype(float) - pose[a, :3], axis=1) * 100
        total = step[a] + step[a + 1] + step[a + 2]
        peak = np.maximum.reduce([step[a + i] for i in range(3)])
        ref = np.median(np.stack([step[a + i] for i in (-4, -3, -2, -1, 3, 4, 5, 6)]), axis=0)
        good = (peak <= 0.7 * total) & (dis >= 0.8 * total)
        if good.any():
            out["burst"] = strongest(
                "burst", dis[good], ((dis / 3) / np.maximum(0.2, ref))[good], a[good] + 2
            )
    if n >= 18:
        for key, values in [
            ("rotation", rot_step(pose[:, 3:])),
            ("joint", joint_step(joints).max(axis=1)),
        ]:
            win = np.lib.stride_tricks.sliding_window_view(values, 17)
            mid = win[:, 8]
            ref = np.median(np.c_[win[:, :8], win[:, 9:]], axis=1)
            out[key] = strongest(key, mid, mid / np.maximum(1.0, ref), np.arange(len(mid)) + 9)
    if len(step) >= 5:
        # Compare each transition to up to four steps on either side; edges use
        # their available neighbours. One dominant step must break the local rhythm.
        padded = np.pad(step, (4, 4), constant_values=np.nan)
        win = np.lib.stride_tricks.sliding_window_view(padded, 9)
        ref = np.nanmedian(np.c_[win[:, :4], win[:, 5:]], axis=1)
        adjacent = np.fmax(win[:, 3], win[:, 5])
        peak = step >= 1.8 * np.maximum(0.12, adjacent)
        if peak.any():
            out["jump"] = strongest(
                "jump", step[peak], (step / np.maximum(0.25, ref))[peak], np.flatnonzero(peak) + 1
            )
        # Compare the full displacement vector to the mean of its two neighbours.
        # A second large neighbouring step can otherwise conceal a position discontinuity.
        err = np.linalg.norm(dx[1:-1] - (dx[:-2] + dx[2:]) * 0.5, axis=1)
        mid = step[1:-1]
        shoulder = (mid >= 2.0) & (mid >= 1.2 * adjacent[1:-1]) & (err >= 1.5)
        eligible = (mid >= 1.0) & (peak[1:-1] | shoulder)
        if eligible.any():
            ratio = mid / np.maximum(0.25, ref[1:-1])
            out["jump_residual"] = strongest(
                "jump_residual", err[eligible], ratio[eligible], np.flatnonzero(eligible) + 2
            )
    if n >= 12:
        angles = rot_step(pose[:, 3:])
        win = np.lib.stride_tricks.sliding_window_view(angles, 11)
        segment = win[:, 4:7]
        total = segment.sum(axis=1)
        ref = np.median(np.c_[win[:, :4], win[:, 7:]], axis=1)
        # Multiple fast angular steps, not a lone orientation outlier.
        good = (segment.max(axis=1) >= 6.0) & (np.partition(segment, 1, axis=1)[:, 1] >= 2.5)
        if good.any():
            frames = np.arange(len(win)) + 5 + segment.argmax(axis=1)
            out["rotation_run"] = strongest(
                "rotation_run",
                total[good],
                ((total / 3) / np.maximum(1.0, ref))[good],
                frames[good],
            )
    return out


def event(x, g):
    delta = np.linalg.norm(np.diff(x, axis=0), axis=1)
    f = int(np.argmax(delta)) + 1
    result = {"jump": (float(delta[f - 1]), f, 1)}
    rebound = (0.0, 0, 0)
    for lag in (1, 2, 3, 4, 5):
        if len(x) <= 2 * lag:
            break
        legs = np.minimum(
            np.linalg.norm(x[lag:-lag] - x[: -2 * lag], axis=1),
            np.linalg.norm(x[2 * lag :] - x[lag:-lag], axis=1),
        )
        legs[np.linalg.norm(x[2 * lag :] - x[: -2 * lag], axis=1) > 0.5 * legs] = 0
        at = int(np.argmax(legs))
        rebound = max(rebound, (float(legs[at]), at + lag, lag))
    result["rebound"] = rebound
    highs = find_peaks(g, prominence=0.05)[0]
    lows = find_peaks(-g, prominence=0.05)[0]
    idx = np.sort(np.r_[highs, lows])
    for k in (4, 6):
        score = (0.0, 0, 0)
        if len(idx) >= k:
            wins = np.lib.stride_tricks.sliding_window_view(idx, k)
            amp = np.diff(g[wins], axis=1)
            good = (np.diff(np.sign(amp), axis=1) != 0).all(axis=1) & (
                (wins[:, -1] - wins[:, 0]) <= 30
            )
            if good.any():
                vals = np.where(good, np.abs(amp).min(axis=1), 0)
                i = int(np.argmax(vals))
                a, b = wins[i, [0, -1]]
                score = (float(vals[i]), int((a + b) // 2), int(b - a))
        result["grip" + str(k)] = score
    return result


def extra_grip(g, k, amp):
    if np.ptp(g) < 0.12:
        return False
    peaks = np.sort(np.r_[find_peaks(g, prominence=0.05)[0], find_peaks(-g, prominence=0.05)[0]])
    if len(peaks) < k:
        return False
    win = np.lib.stride_tricks.sliding_window_view(peaks, k)
    d = np.diff(g[win[win[:, -1] - win[:, 0] <= 20]], axis=1)
    return bool(
        np.any((np.abs(d) >= amp).all(axis=1) & (np.diff(np.sign(d), axis=1) != 0).all(axis=1))
    )


def extra_jump(x):
    step = np.r_[0.0, np.linalg.norm(np.diff(x, axis=0), axis=1)] * 100
    for i in np.flatnonzero(step >= 4):
        ref = np.r_[step[max(1, i - 8) : i], step[i + 1 : i + 9]]
        if len(ref) >= 4 and step[i] >= 12 * max(0.2, np.median(ref)):
            return True
    return False


def turn(x):
    acc = np.r_[0.0, np.linalg.norm(np.diff(x, n=2, axis=0), axis=1) * 100, 0.0]
    for lag in range(1, 6):
        if len(x) <= 2 * lag:
            break
        center = x[lag:-lag]
        dist = np.minimum(
            np.linalg.norm(center - x[: -2 * lag], axis=1),
            np.linalg.norm(center - x[2 * lag :], axis=1),
        )
        centers = (
            np.flatnonzero(
                (dist >= 0.05)
                & (np.linalg.norm(x[2 * lag :] - x[: -2 * lag], axis=1) <= 0.5 * dist)
            )
            + lag
        )
        for i in centers:
            r = min(1, lag - 1)
            if acc[i - r : i + r + 1].max() >= 3:
                return True
    return False


REVIEWS = json.loads(Path(__file__).with_name("intern_reviews.json").read_bytes())
RULES = (
    "gripper",
    "wobble",
    "burst",
    "rotation",
    "jump",
    "rotation_run",
    "grip_spread",
    "jump_residual",
)


def initial(pose, grip):
    if len(pose) < 4:
        return []
    xyz = pose[:, :3]
    e = event(xyz, grip)
    flags = {
        "large_jump": e["jump"][0] >= 0.095,
        "local_jump": extra_jump(xyz),
        "rebound": e["rebound"][0] >= 0.05 and turn(xyz),
        "grip_cycles": e["grip6"][0] >= 0.14
        or extra_grip(grip, 4, 0.80)
        or extra_grip(grip, 6, 0.12),
    }
    # Unresolved rebounds were held outside the 394,139-episode cohort.
    if not any(flags.values()) and e["rebound"][0] >= 0.05:
        return ["rebound_review"]
    return [k for k, v in flags.items() if v]


def streak(grip):
    """Supplemental warning only. Fifteen turns in 29 with one run of twelve."""
    if len(grip) < 31:
        return False
    d = np.diff(grip.astype(float)) * 100
    m = (d[:-1] * d[1:] < 0) & (np.minimum(abs(d[:-1]), abs(d[1:])) >= 0.5)
    turns = np.convolve(m, np.ones(29), "valid")
    run = np.convolve(m, np.ones(12), "valid") == 12
    return bool(((turns >= 15) & (np.convolve(run, np.ones(18), "valid") > 0)).any())


def classify(arms, lo, hi, vote):
    peaks = {}
    first = {}
    continuous = False
    old_grip = False
    for side, (pose, grip, joints) in arms.items():
        early = initial(pose, grip)
        if early:
            first[side] = early
        part = grip[lo:hi]
        continuous |= streak(part)
        scores = measure(pose[lo:hi], part, joints[lo:hi])
        for key, (margin, frame, one, two) in scores.items():
            if key not in peaks or peaks[key]["margin"] < margin:
                peaks[key] = dict(margin=margin, frame=frame + lo, side=side, first=one, second=two)
        if len(part) >= 31:
            dg = np.diff(part.astype(float)) * 100
            mag = np.minimum(abs(dg[:-1]), abs(dg[1:]))
            turns = (dg[:-1] * dg[1:] < 0) & (mag >= 0.5)
            count = np.convolve(turns, np.ones(29), "valid")
            amp = np.convolve(turns * np.minimum(mag, 10), np.ones(29), "valid")
            old_grip |= bool(((count >= 15) & (amp >= count)).any())
    hits = [k for k in RULES if k in peaks and peaks[k]["margin"] >= 1]
    prior = vote.get("initial")
    review = vote.get("review")
    reason = None
    if prior == "prior_exclude":
        reason = "human_review_motion_excluded"
    elif prior in ("exclude", "pending") or (first and prior not in ("retain", "prior_retain")):
        reason = "pre_cohort_motion_exclusion"
    elif vote.get("last") and review == "exclude":
        reason = "motion_human_exclusion"
    elif review in ("exclude", "pending") or (review != "retain" and (hi - lo < 31 or hits)):
        reason = "motion_reviewed_policy_exclusion"
    return dict(
        version="interndata1",
        initial_flags=first,
        v7_hits=hits,
        events=peaks,
        joint_warning=peaks.get("joint", {}).get("margin", 0) >= 1,
        gripper_warning=continuous and not old_grip,
        review=vote,
    ), [reason] if reason else []


def motion_policy(table, unit, eid, cap, fps):
    def check_window(lo, hi):
        if fps != 30:
            raise ValueError("InternData-A1 thresholds require 30 Hz")

        def arr(name):
            a = table["states." + name].combine_chunks()
            return (a.flatten() if hasattr(a, "flatten") else a).to_numpy().reshape(len(table), -1)

        hands = {"left": ""} if "--franka--" in unit else {"left": "left_", "right": "right_"}
        arms = {
            s: (
                arr(p + "ee_to_" + p + "armbase_pose"),
                arr(p + "gripper.position").ravel() / cap,
                arr(p + "joint.position"),
            )
            for s, p in hands.items()
        }
        return classify(arms, lo, hi, REVIEWS.get(unit, {}).get(str(eid), {}))

    return check_window
