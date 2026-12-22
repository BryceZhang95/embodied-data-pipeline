"""Read-only semantic comparison of a small, compacted sample to a prior v3 release."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq


def lines(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def lookup(unit, path, keys):
    if path.suffix == ".parquet":
        return {
            r["episode_index"]: r
            for r in pq.read_table(
                path,
                filters=[("lerobot_path", "=", str(unit)), ("episode_index", "in", sorted(keys))],
            ).to_pylist()
        }
    rows = {}
    for row in lines(path):
        i = row["episode_index"]
        if i in keys and Path(row.get("lerobot_path", unit)).name == unit.name:
            rows[i] = row
            if rows.keys() == keys:
                break
    return rows


def data(unit, index):
    with pq.ParquetFile(unit / index["data_path"]) as pf:
        return pf.read_row_group(index["row_group"])


@lru_cache(None)
def words(unit):
    path = unit / "meta/subtasks.parquet"
    if not path.exists():
        return {}
    return {
        r["subtask_index"]: r.get("subtask", r.get("__index_level_0__"))
        for r in pq.read_table(path).to_pylist()
    }


def language(unit, t):
    if "subtask_index" not in t.column_names:
        return [""] * len(t)
    vocabulary = words(unit)
    return [vocabulary[i] if i >= 0 else "" for i in t["subtask_index"].to_pylist()]


def positions(views):
    result = {Path(v["path"]).parts[1]: v for v in views}
    if len(result) != len(views):
        raise ValueError("Duplicate camera")
    return result


@lru_cache(128)
def rgb(path, index):
    """Independent RGB read by physical frame number on these CFR releases."""
    with av.open(str(path)) as reader:
        st = reader.streams.video[0]
        rate = st.average_rate
        start = st.start_time or 0
        reader.seek(start + int(max(0, index - 2) / rate / st.time_base), stream=st)
        for frame in reader.decode(st):
            n = round((frame.pts - start) * st.time_base * rate)
            if n == index:
                return frame.to_ndarray(format="rgb24")
            if n > index:
                break
    raise ValueError(f"Missing frame {index} in {path}")


def compare(new, old, ledger=None):
    indexes = list(lines(new / "meta/unified_train_index.jsonl"))
    ref = old / "meta/unified_train_index.jsonl"
    if (old / "meta/qc_index.jsonl").exists():
        ref = old / "meta/qc_index.jsonl"
    ids = {r["source_episode_id"] for r in indexes}
    refs = {}
    for r in lines(ref):
        k = r.get("source_episode_id", r["episode_index"])
        if k in ids:
            if k in refs:
                raise ValueError(f"Duplicate historical ID: {k}")
            refs[k] = r
    if not indexes or len(ids) != len(indexes) or refs.keys() != ids:
        raise ValueError(f"Missing, duplicate or empty identities: {ids - refs.keys()}")
    current = {r["episode_index"] for r in indexes}
    source = {r["episode_index"] for r in refs.values()}
    before = lookup(old, old / "meta/episodes.jsonl", source)
    after = lookup(new, new / "meta/episodes.jsonl", current)
    previous = lookup(old, ledger or old / "episode-qc.jsonl", source)
    qc = lookup(new, new / "episode-qc.jsonl", current)

    def auxiliary(unit, keys):
        track = unit / "meta/annotations/roboatom.jsonl"
        return lookup(unit, track, keys) if track.exists() else {}

    old_extra, new_extra = auxiliary(old, source), auxiliary(new, current)
    rows = []
    for row in indexes:
        key = row["source_episode_id"]
        prior = refs[key]
        i, j = prior["episode_index"], row["episode_index"]
        a, b = data(old, prior), data(new, row)
        if len(a) != len(b):
            raise ValueError(f"{key}: {len(a)} vs {len(b)} rows")
        diff = {}

        def secondary(entry):
            if entry is None:
                return None
            return tuple(
                entry[k]
                for k in (
                    "source_annotation_id",
                    "source_revision",
                    "source_episode_id",
                    "num_frames",
                    "segments",
                )
            )

        if secondary(old_extra.get(i)) != secondary(new_extra.get(j)):
            diff["roboatom"] = True
        for k in ("frame_index", "state_unified", "action_unified", "mask_state", "mask_action"):
            x, y = (np.asarray(t[k].to_pylist()) for t in (a, b))
            if not np.array_equal(x, y):
                diff[k] = {"values": int((x != y).sum()), "max_abs": float(np.max(np.abs(x - y)))}
                if x.ndim == 2:
                    diff[k]["slots"] = np.flatnonzero((x != y).any(0)).tolist()
                    diff[k]["first_frame"] = int(np.flatnonzero((x != y).any(1))[0])
                    if k == "mask_action":
                        lo, hi = prior["window"] or (0, 0)
                        changed = np.flatnonzero((x != y).any(1))
                        diff[k]["frames"] = changed.tolist()[:12]
                        diff[k]["only_successor_boundaries"] = set(changed) <= {
                            lo - 1,
                            hi - 1,
                            len(a) - 1,
                        }
        if (
            "qc_sample_valid" in a.column_names
            and a["qc_sample_valid"].to_pylist() != b["qc_sample_valid"].to_pylist()
        ):
            diff["qc_sample_valid"] = True
        # Where the original release preserved per-camera clocks, check every
        # source frame and timestamp independently of the output codec.
        join = [
            k
            for k in a.column_names
            if k.startswith("source.") and k.endswith(("_frame", "_timestamp_ns"))
        ]
        for k in join:
            if k not in b.column_names or not a[k].equals(b[k]):
                diff.setdefault("camera_join", []).append(k)
        if language(old, a) != language(new, b):
            diff["frame_text"] = True

        def spans(meta):
            return [
                (s["start_frame"], s["end_frame"], s["action_text"])
                for s in (meta.get("action_config") or [])
            ]

        if spans(before[i]) != spans(after[j]):
            diff["subtask_intervals"] = True
        if before[i]["tasks"] != after[j]["tasks"]:
            diff["task_text"] = True
        if (
            "mask_language" in a.column_names
            and a["mask_language"].to_pylist() != b["mask_language"].to_pylist()
        ):
            diff["mask_language"] = True
        if prior["window"] != row["window"]:
            diff["window"] = [prior["window"], row["window"]]
        original = previous[i]
        for k in ("is_trainable", "split", "effector_type", "exclusion_reasons"):
            if original[k] != qc[j][k]:
                diff[k] = [original[k], qc[j][k]]
        old_views = positions(prior["views"])
        new_views = positions(row["views"])
        if old_views.keys() != new_views.keys():
            diff["roles"] = True
        reads = 0
        error = []
        for role in old_views.keys() & new_views.keys():
            p, q = old_views[role], new_views[role]
            for fid in sorted({0, len(a) // 2, len(a) - 1}):
                left = rgb(old / p["path"], p["frame_offset"] + fid)
                right = rgb(new / q["path"], q["frame_offset"] + fid)
                if left.shape != right.shape:
                    raise ValueError(f"{role}: frame dimensions differ")
                error.append(float(np.abs(left.astype(float) - right).mean()))
                if error[-1]:
                    diff.setdefault("camera_rgb", []).append([role, fid])
                reads += 1
        old_motion = (
            original.get("qc_results", {})
            .get("motion", {})
            .get("result", {})
            .get("training_admission", {})
        )
        motion = qc[j]["qc_results"]["motion"]["result"].get("training_admission", {})
        for field in ("v7_hits", "joint_warning", "gripper_warning"):
            if field in old_motion and old_motion[field] != motion.get(field):
                diff[field] = [old_motion[field], motion.get(field)]
        rows.append(
            dict(
                source_id=key,
                reference_id=i,
                frames=len(a),
                window=row["window"],
                rgb_pairs=reads,
                roboatom_segments=len(old_extra.get(i, {}).get("segments", [])),
                source_alignment_columns=join,
                max_rgb_mae=max(error, default=None),
                subtasks=len(spans(before[i])),
                trainable=original["is_trainable"],
                reasons=original["exclusion_reasons"],
                difference=diff,
            )
        )
    return dict(
        unit=old.name,
        episodes=len(rows),
        frames=sum(r["frames"] for r in rows),
        matched=sum(not r["difference"] for r in rows),
        samples=rows,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("new", type=Path)
    cli.add_argument("old", type=Path)
    cli.add_argument(
        "--ledger", type=Path, help="Historical QC parquet or JSONL if not stored in old/"
    )
    args = cli.parse_args()
    if args.new.resolve() == args.old.resolve():
        cli.error("Choose two different sample and reference roots")
    result = compare(args.new, args.old, args.ledger)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(int(result["matched"] != result["episodes"]))
