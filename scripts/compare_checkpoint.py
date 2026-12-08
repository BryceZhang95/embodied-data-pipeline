"""Compare one old ABC/YAM episode with one finalized episode, including decoded camera pixels."""

import argparse
import hashlib
import json
from pathlib import Path

import av
import pyarrow.parquet as pq


def row(path, eid):
    with path.open() as stream:
        return next(r for line in stream for r in [json.loads(line)] if r["episode_index"] == eid)


def video_digest(root, view, count):
    first = view["frame_offset"]
    pixels, timing = hashlib.sha256(), hashlib.sha256()
    with av.open(str(root / view["path"])) as c:
        stream = c.streams.video[0]
        rate, origin = stream.average_rate, stream.start_time or 0
        c.seek(origin + int(first / rate / stream.time_base), stream=stream, backward=True)
        local = 0
        for frame in c.decode(stream):
            ordinal = round((frame.pts - origin) * stream.time_base * rate)
            if ordinal < first:
                continue
            if frame.is_corrupt or ordinal != first + local:
                raise ValueError(
                    f"unreadable/irregular camera at {view['path']} frame {first + local}"
                )
            if local == 0:
                start = frame.pts
            pixels.update(frame.to_ndarray(format="rgb24").tobytes())
            timing.update(str((frame.pts - start) * frame.time_base).encode() + b"\0")
            local += 1
            if local == count:
                return [frame.width, frame.height, pixels.hexdigest(), timing.hexdigest()]
    raise ValueError(f"camera ended early: {view['path']}")


def compare(part, root, before, after):
    source = part / "standard_v3"
    index = "meta/unified_train_index.jsonl"
    a, b = row(source / index, before), row(root / index, after)
    qa, qb = row(part / "episode-qc.jsonl", before), row(root / "episode-qc.jsonl", after)
    physical = []
    for unit, ix in ((source, a), (root, b)):
        with pq.ParquetFile(unit / ix["data_path"]) as pf:
            physical.append(pf.read_row_group(ix["row_group"]))
    ta, tb = physical
    checks = {
        k: ta[k].equals(tb[k])
        for k in ("frame_index", "action_unified", "state_unified", "mask_action", "mask_state")
    }
    checks["training_window"] = (
        a["window"]
        == b["window"]
        == qa["qc_results"]["window"]["result"]["training_window"]
        == qb["qc_results"]["window"]["result"]["training_window"]
        and a["anchors"] == b["anchors"]
    )
    checks["train_decision"] = (
        all(qa[k] == qb[k] for k in ("split", "is_trainable", "exclusion_reasons"))
        and a["kind"] == b["kind"]
    )

    def task_text(unit, t):
        vocab = {
            r["task_index"]: r["task"]
            for r in pq.read_table(unit / "meta/tasks.parquet").to_pylist()
        }
        return [vocab[i] for i in t["task_index"].to_pylist()]

    tasks = task_text(source, ta)
    checks["task_text"] = tasks == task_text(root, tb) and tb["mask_language"].to_pylist() == [
        bool(t.strip()) for t in tasks
    ]
    ann = qa["qc_results"]["annotations"]
    if ann["status"] not in ("checked", "empty", "missing", "task_text_verified"):
        raise ValueError("unrecognized legacy language evidence")
    expected = [(s["start"], s["end"], s["text"]) for s in ann["result"].get("segments", [])]
    side = row(root / "meta/episodes.jsonl", after)
    vocab = {
        r["subtask_index"]: r["subtask"]
        for r in pq.read_table(root / "meta/subtasks.parquet").to_pylist()
    }
    active = [None] * len(ta)
    for lo, hi, text in expected:
        active[lo:hi] = [text] * (hi - lo)
    checks["subtasks"] = expected == [
        (s["start_frame"], s["end_frame"], s["action_text"]) for s in side["action_config"]
    ] and active == [None if i == -1 else vocab[i] for i in tb["subtask_index"].to_pylist()]

    def views(ix):
        return {Path(v["path"]).parts[1]: v for v in ix["views"]}

    old, new = views(a), views(b)
    checks["roles"] = (
        old.keys()
        == new.keys()
        == {"observation.images." + r for r in ("head", "left_wrist", "right_wrist")}
    )
    for role in old.keys() & new.keys():
        checks[role] = video_digest(source, old[role], len(ta)) == video_digest(
            root, new[role], len(tb)
        )
    return dict(passed=all(checks.values()), frames=len(ta), checks=checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("old_checkpoint", type=Path)
    p.add_argument("new_unit", type=Path)
    p.add_argument("--before-id", type=int, required=True)
    p.add_argument("--after-id", type=int, required=True)
    args = p.parse_args()
    result = compare(args.old_checkpoint, args.new_unit, args.before_id, args.after_id)
    print(json.dumps(result))
    raise SystemExit(int(not result["passed"]))
