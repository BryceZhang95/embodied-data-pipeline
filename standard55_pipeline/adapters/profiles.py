"""Metadata for already mapped dual-arm observations, never infer axes or units from value ranges."""


def dual_profile(
    dataset,
    revision,
    robot,
    fps,
    joints,
    frames,
    links,
    *,
    split="train",
    source_time=True,
    extra=(),
    method=None,
):
    evidence = (
        method or "Absolute target per group. See episode QC for the measured/commanded source."
    )
    fields = []
    axes = {}
    for k, side in enumerate(("left", "right")):
        frame = frames[k]
        axes[frame] = dict(kind="source_frame", origin=frame, axes="Source model axes in " + frame)
        for group, base, width, quantity, unit in [
            ("arm_joint", 7 * k, joints, "joint_position", "rad"),
            ("eef", 14 + 7 * k, 7, "absolute_ee_pose", "m"),
            ("gripper", 28 + k, 1, "gripper_opening_fraction", "1"),
        ]:
            field = dict(
                slot=f"{side}_{group}",
                indices=list(range(base, base + width)),
                components=list(range(width)),
                quantity=quantity,
                unit=unit,
                owner=robot,
                source="state_unified",
                provenance="measured",
            )
            if group == "arm_joint":
                field["component_names"] = [f"{side}_arm_joint_{i}" for i in range(width)]
            if group == "eef":
                field.update(frame=frame, reference_point=links[k], quaternion_order="xyzw")
                if method:
                    field.update(provenance="derived", method=method)
            if group == "gripper":
                field.update(gripper={"mode": "open_01"})
            fields.append(field)
    fields.extend(extra)
    return dict(
        dataset_id=dataset,
        profile_id=dataset + "-" + robot,
        data_kind="robot",
        robot_type=robot,
        fps=fps,
        split=split,
        media=dict(policy="native"),
        source=dict(id=dataset, revision=revision),
        time=dict(kind="published", column="timestamp", unit="s")
        if source_time
        else dict(kind="unknown"),
        frames=axes,
        state_fields=fields,
        action=dict(
            mode="source",
            terminal="keep",
            fields=[
                dict(f, source="action_unified", provenance="derived", method=evidence)
                for f in fields
            ],
        ),
    )
