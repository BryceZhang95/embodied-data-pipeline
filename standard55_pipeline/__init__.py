"""Adapter contract for parallel Standard55 conversion on the download machine."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import pyarrow as pa


@dataclass(frozen=True)
class View:
    """One source video interval. Times use the source shard's clock, in seconds."""

    role: str
    source: Path
    chunk: int
    file: int
    start: float
    stop: float


@dataclass
class Episode:
    """Source data mapped into 55 slots, and the proposed training rows in the same units."""

    metadata: dict
    source: pa.Table
    published: pa.Table
    views: list[View]
    action_kind: str
    next_slots: tuple[int, ...] = ()
    source_start: int = 0
    effector_type: str = "unknown"
    camera: dict = field(default_factory=lambda: check("pending_visual_review"))
    effector: dict = field(default_factory=lambda: check("pending_review"))
    annotations: dict = field(default_factory=lambda: check("not_evaluated"))
    action_evidence: dict = field(default_factory=dict)
    action_status: str | None = None
    reasons: tuple[str, ...] = ()
    split: str | None = None
    require_dual_pose: bool = False
    review_wrist_spikes: bool = False
    # Optional acquisition overlap on the full source clock, half-open. Includes any
    # successor observation used to construct the last published action.
    source_mask_window: tuple[int, int] | None = None
    # Native annotations normalized to the published frame clock by the adapter.
    language_record: dict | None = None
    # Optional dataset-specific limits and motion checks. A hook can add a veto,
    # never remove an integrity failure or activate an unverified target.
    training_window: tuple[int, int] | None = None
    # Only for explicit continuous-window recovery. Disk replay still inspects every row.
    masks_in_window: bool = False
    # For sources with an independent split, rejection does not reassign membership.
    keep_source_split: bool = False
    motion_check: Callable[[int, int], tuple[dict, list[str]]] | None = None


@dataclass
class Task:
    """Independent source inventory, target feature declarations and a lazy episode iterator."""

    info: dict
    tasks: Path | pa.Table
    lengths: dict[int, int]
    videos: Iterable[Path] | None  # None for views produced one episode at a time.
    episodes: Iterable[Episode]
    prepare_video: Callable[[Path], None] | None = None
    # Native media and absolute targets. A dataset can describe each robot here
    # instead of maintaining one external JSON profile per task.
    profile: dict | None = None


def check(status, **evidence):
    return {"status": status, "result": evidence}
