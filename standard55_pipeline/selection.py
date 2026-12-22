"""Bounded source selections. Preserve IDs through compaction, before writing a v3 shard."""

import inspect
from pathlib import Path

import numpy as np
import pyarrow as pa


def adapter_path(name):
    path = Path(name)
    if path.parent == Path(".") and not path.suffix:
        if not path.name.isidentifier():
            raise ValueError("Expected an adapter name or a Python file")
        path = Path(__file__).parent / "adapters" / (path.name + ".py")
    return path.resolve()


def episode_ids(arg):
    if arg is None:
        return None
    if isinstance(arg, str):
        try:
            arg = [int(x) for x in arg.split(",")]
        except ValueError as error:
            raise ValueError("Use comma-separated source IDs, e.g. --episodes 0,2,9") from error
    if not arg or any(type(x) is not int or x < 0 for x in arg) or len(set(arg)) != len(arg):
        raise ValueError("Expected unique, nonnegative source episode IDs, e.g. --episodes 0,2,9")
    return tuple(sorted(arg))


def open_selected(adapter, path, ids, scratch=None):
    """Require explicit source-side filtering so a sample cannot trigger a whole-dataset pass."""
    params = inspect.signature(adapter.open_task).parameters
    options = {"scratch": scratch} if "scratch" in params else {}
    if ids is None:
        return adapter.open_task(path, **options)
    if "subset" not in params:
        raise ValueError("Sampling needs open_task(path, subset=None); refusing a full run")
    plan = adapter.open_task(path, subset=set(ids), **options)
    if set(plan.lengths) != set(ids):
        raise ValueError(f"Requested IDs differ from adapter inventory: {ids}")
    return compact(plan)


def compact(plan):
    """Number output episodes densely while keeping the original identity in sidecars."""
    mapping = {key: i for i, key in enumerate(sorted(plan.lengths))}
    source = plan.episodes

    def rows():
        for expected, episode in enumerate(source):
            key = episode.metadata["episode_index"]
            if mapping[key] != expected:
                raise ValueError("Episodes must arrive in ascending source ID order")
            episode.metadata.setdefault("source_episode_id", key)
            episode.metadata["episode_index"] = expected
            for attr in ("source", "published"):
                table = getattr(episode, attr)
                if not np.all(table["episode_index"].to_numpy() == key):
                    raise ValueError(f"Incorrect source episode identity for {key}")
                column = table.schema.get_field_index("episode_index")
                values = pa.array(np.full(len(table), expected, dtype=np.int64))
                setattr(episode, attr, table.set_column(column, "episode_index", values))
            yield episode

    plan.lengths = {mapping[k]: v for k, v in plan.lengths.items()}
    plan.info.update(total_frames=sum(plan.lengths.values()), total_episodes=len(mapping))
    if "splits" in plan.info:
        split = (plan.profile or {}).get("split", "train")
        plan.info["splits"] = {split: f"0:{len(mapping)}"}
    plan.episodes = rows()
    return plan
