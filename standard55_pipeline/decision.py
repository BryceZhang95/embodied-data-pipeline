"""Training admission from adapter facts and measured evidence, without any file I/O."""


def decide(ep, *, views, target, source_ok, state_mask, action_mask, wrist, next_slots):
    """Return ordered reasons and target failure. Motion scores alone are not a veto."""
    reasons = list(ep.reasons)
    if not all(v["ok"] for v in views.values()):
        reasons.append("video_interval_or_clock_mismatch")
    bad = any(
        target[k]
        for k in ("invalid_next_targets", "nonfinite_state", "nonfinite_action", "mask_differences")
    )
    if bad:
        reasons.append("action_target_validation_failed")
    if not source_ok:
        reasons.append("source_episode_mask_invalid")
    if ep.require_dual_pose and not (state_mask[:, 14:28].all() and action_mask[:, 14:28].all()):
        reasons.append("incomplete_dual_pose")
    relevant_wrists = ["state.left", "state.right"]
    for side, start in [("left", 17), ("right", 24)]:
        if not next_slots[start : start + 4].all():
            relevant_wrists.append("native_action." + side)
    if ep.review_wrist_spikes and any(wrist[k]["spikes"] for k in relevant_wrists):
        reasons.append("wrist_spike_requires_verification")
    if not reasons and ep.split is None:
        reasons.append("pending_release")
    return list(dict.fromkeys(reasons)), bad
