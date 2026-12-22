"""Compile explicitly aligned raw columns into one Episode, using the official 55D mappings."""

import numpy as np

from format.tools.common import SLOTS, map55
from . import Episode
from .tables import frame_table


def profile_for(
    *, dataset, robot, revision, fps, split, state_fields, commands, next_state=(), frames=None
):
    """Declare native commands and whole slot groups derived from the measured successor.

    Both arm choices and the source revision are adapter decisions. This helper
    makes the exact same field declarations drive conversion and publication.
    """
    requested = set(next_state)
    sources = {f["slot"] for f in state_fields}
    if not requested <= sources or requested.intersection(f["slot"] for f in commands):
        raise ValueError("Next-state groups need measured states and no conflicting command")
    targets = list(commands)
    for field in state_fields:
        if field["slot"] in requested:
            if field["provenance"] not in ("measured", "derived"):
                raise ValueError("Next-state group has no trusted state mapping")
            targets.append({**field, "provenance": "derived", "method": "next_state"})
    if not targets:
        raise ValueError("Declare commands or explicit next-state groups")
    return dict(
        dataset_id=dataset,
        data_kind="robot",
        robot_type=robot,
        profile_id=f"{dataset}-{robot}",
        split=split,
        fps=fps,
        source=dict(id=dataset, revision=revision),
        media=dict(policy="native"),
        frames=frames or {},
        time=dict(kind="unknown"),
        state_fields=list(state_fields),
        action=dict(mode="source", terminal="keep", fields=targets),
    )


def map_episode(
    raw, profile, *, episode_index, timestamp, task, views, segments, task_index=0, **evidence
):
    """Map one aligned Arrow table. Timestamps and views refer to the original sequence.

    Segments must already be in the output frame range. If any target uses the
    successor, the last source observation is context only, never a padded target.
    """
    fields = profile["action"]["fields"]
    derived = {f["slot"] for f in fields if f.get("method") == "next_state"}
    native = [f for f in fields if f["slot"] not in derived]
    state, sm = map55(raw, profile["state_fields"])
    action, am = map55(raw, native)
    clock = np.asarray(timestamp, dtype=np.float64)
    if clock.shape != (len(raw),) or len(raw) - bool(derived) < 2:
        raise ValueError("Expected one timestamp per observation and at least two output rows")
    source = frame_table(episode_index, clock, state, action, sm, am, task_index)
    slots = tuple(i for name in sorted(derived) for i in range(*SLOTS[name]))
    published = source
    if slots:
        target, mask = action[:-1].copy(), am[:-1].copy()
        target[:, slots] = state[1:, slots]
        mask[:, slots] = sm[1:, slots]
        published = frame_table(
            episode_index, clock[:-1], state[:-1], target, sm[:-1], mask, task_index
        )
    kind = "mixed" if derived and native else "next_measured" if derived else "publisher_absolute"
    meta = dict(episode_index=episode_index, task_index=task_index, task=task, tasks=[task])
    return Episode(
        meta,
        source,
        published,
        views,
        action_kind=kind,
        next_slots=slots,
        language_record={"action_config": segments},
        **evidence,
    )
