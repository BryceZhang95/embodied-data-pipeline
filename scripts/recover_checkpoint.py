"""Repackage verified ABC or YAM checkpoints into a new finalize input. Never edit a checkpoint."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from format.tools.language import Vocabulary, encode_segments
from release.version import revision
from standard55_pipeline.engine import dump
from standard55_pipeline.quality import replay_masks


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    result = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["episode_index"] in result:
            raise ValueError(f"duplicate ID in {path}")
        result[row["episode_index"]] = row
    return result


def replace(table, name, array):
    index = table.schema.get_field_index(name)
    return table.append_column(name, array) if index < 0 else table.set_column(index, name, array)


def abc_labels(plan, relative, expected_labels, row, t, ann):
    from standard55_pipeline.adapters.abc_mcap import annotations

    old = row["episode_index"]
    raw = Path(plan["source"]) / relative
    if row["source_episode_uuid"] != raw.parent.name:
        raise ValueError(f"ABC identity mismatch {old}")
    label_file = raw.with_name("annotation.mcap")
    expected = expected_labels.get(str(Path(relative).with_name("annotation.mcap")))
    if expected is None and label_file.exists():
        raise ValueError(f"untracked annotation file at {label_file}")
    if expected is not None:
        data = label_file.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        payload = (
            data
            if expected["git_object"] == "blob"
            else (
                f"version https://git-lfs.github.com/spec/v1\noid sha256:{sha}\nsize {len(data)}\n".encode()
            )
        )
        oid = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
        if (
            len(data) != expected["bytes"]
            or oid != expected["hf_git_oid"]
            or expected.get("sha256", sha) not in (None, sha)
        ):
            raise ValueError(f"annotation file differs from the pinned snapshot: {label_file}")
    native = annotations(label_file, t["source.timestamp_ns"].to_numpy())
    if native != ann:
        raise ValueError(f"recover ABC annotations from pinned source first: {old}")
    raw_labels = [
        dict(
            start_frame=s["start"],
            end_frame=s["end"],
            action_text=s["text"],
            source_timestamp_ns=s["source_timestamp_ns"],
        )
        for s in native["result"]["segments"]
    ]
    return raw.parent.name, raw_labels


def map_views(src, out, info, row, rec, idx, paths, role_counts, plan):
    old = row["episode_index"]
    if plan is not None:
        from standard55_pipeline.adapters.abc_mcap import output_shape
    roles = [Path(v["path"]).parts[1] for v in idx["views"]]
    if sorted(roles) != [
        "observation.images.head",
        "observation.images.left_wrist",
        "observation.images.right_wrist",
    ]:
        raise ValueError(f"invalid camera slots: {old}")
    # Freeze role and ordinal before rebasing paths. Video bytes are reused by finalize.
    for view in idx["views"]:
        rel = Path(view["path"])
        role = rel.parts[1].removeprefix("observation.images.")
        key = "videos/" + rel.parts[1] + "/"
        source = (src / rel).resolve(strict=True)
        expected = info["video_path"].format(
            video_key=rel.parts[1],
            chunk_index=row[key + "chunk_index"],
            file_index=row[key + "file_index"],
        )
        if rel.as_posix() != expected or view["frame_offset"] != round(
            row[key + "from_timestamp"] * info["fps"]
        ):
            raise ValueError(f"camera index mismatch: {old}/{role}")
        if (
            plan is not None
            and output_shape(plan["layout"]["shapes"][role])
            != info["features"][rel.parts[1]]["shape"]
        ):
            raise ValueError("old video geometry requires targeted rebuild")
        if (role, source) not in paths:
            if plan is not None:
                import av

                with av.open(str(source)) as container:
                    st = container.streams.video[0]
                    if [st.height, st.width, 3] != output_shape(plan["layout"]["shapes"][role]):
                        raise ValueError(f"old {role} video needs a geometry rebuild: {source}")
            number = role_counts[role]
            role_counts[role] += 1
            c, f = divmod(number, 1000)
            new = Path(
                info["video_path"].format(video_key=rel.parts[1], chunk_index=c, file_index=f)
            )
            (out / new).parent.mkdir(parents=True, exist_ok=True)
            (out / new).symlink_to(source)
            paths[role, source] = c, f, new.as_posix()
        c, f, view["path"] = paths[role, source]
        row[key + "chunk_index"], row[key + "file_index"] = c, f
        rec["qc_results"]["integrity"]["result"]["views"][role]["path"] = view["path"]


ABC_INVENTORY_SHA = "97a615105a83bfc18f2143009d36e565630e32b0eee573b22ba0604604c581f1"


def abc_inventory(path):
    """One pinned inventory read for every unit in a dataset-wide postprocess."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != ABC_INVENTORY_SHA:
        raise ValueError("unexpected ABC source inventory")
    episodes, labels = set(), {}
    with gzip.open(path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            name = row["path"]
            if name.endswith("/episode.mcap"):
                if name in episodes:
                    raise ValueError(f"duplicate source episode {name}")
                episodes.add(name)
            elif name.endswith("/annotation.mcap"):
                labels[name] = row
    return episodes, labels


def recover(args, tmp, *, inventory=None):
    plan = None
    yam = args.yam_references is not None
    if yam:
        from standard55_pipeline.adapters.yam import UPSTREAM_SHA

        reference = args.yam_references / "hf_episodes.parquet"
        if hashlib.sha256(reference.read_bytes()).hexdigest() != UPSTREAM_SHA:
            raise ValueError("YAM upstream episode manifest differs")
        original = {
            r["episode_index"]: r
            for r in pq.read_table(
                reference, columns=["episode_index", "length", "tasks"]
            ).to_pylist()
        }
    else:
        plan = read(args.abc_manifest)
        if len(args.parts) != 1 or args.parts[0].name != args.abc_manifest.name:
            raise ValueError("one ABC unit and its matching pinned manifest required")
        original = dict(enumerate(plan["episodes"]))
        if args.abc_inventory is None:
            raise ValueError("--abc-inventory must point to the pinned ABC sources.jsonl.gz")
        expected, expected_labels = inventory if inventory is not None else abc_inventory(args.abc_inventory)
        if not set(original.values()).issubset(expected):
            raise ValueError("ABC unit contains episodes outside the pinned source inventory")
    selected = set(args.episodes) if args.episodes else original.keys()
    out = tmp / "standard_v3"
    meta = out / "meta"
    meta.mkdir(parents=True)
    words, subtasks = Vocabulary(), Vocabulary()
    all_rows, seen, paths = [], set(), {}
    role_counts = Counter()
    output_info = None
    offset = 0
    with (
        (tmp / "qc-first-pass.jsonl").open("w") as qc,
        (meta / "unified_train_index.jsonl").open("w") as ix,
        (meta / "episodes.jsonl").open("w") as labels,
    ):
        for part in args.parts:
            src = part / "standard_v3"
            info = read(src / "meta/info.json")
            receipt = read(part / "PROCESS_COMPLETE.json")
            ledger = lines(part / "episode-qc.jsonl")
            indices = lines(src / "meta/unified_train_index.jsonl")
            tasks = {
                r["task_index"]: r["task"]
                for r in pq.read_table(src / "meta/tasks.parquet").to_pylist()
            }
            rows = [
                r
                for f in sorted((src / "meta/episodes").glob("chunk-*/file-*.parquet"))
                for r in pq.read_table(f).to_pylist()
            ]
            membership = {r["episode_index"] for r in rows}
            if (
                len(rows) != len(membership)
                or len(rows) != receipt["episodes"]
                or len(rows) != receipt["episode_masks_checked"]
                or membership != ledger.keys()
                or membership != indices.keys()
                or info["total_frames"] != receipt["frames"]
                or info["total_frames"] != sum(r["length"] for r in rows)
            ):
                raise ValueError(f"incomplete checkpoint {part}")
            if output_info is None:
                output_info = info
            elif any(
                info[k] != output_info[k] for k in ("fps", "video_path", "data_path", "robot_type")
            ):
                raise ValueError("incompatible checkpoint metadata")
            for row in rows:
                old = row["episode_index"]
                if old not in original:
                    raise ValueError(f"unknown episode {old} in {part}")
                if old not in selected:
                    continue
                if old in seen:
                    raise ValueError(f"duplicate or unknown source episode {old}")
                seen.add(old)
                eid = len(all_rows)
                if not args.episodes and old != eid:
                    raise ValueError("full migration requires ordered complete input parts")
                rec, idx = ledger[old], indices[old]
                n = row["length"]
                if (
                    idx["window"] != rec["qc_results"]["window"]["result"]["training_window"]
                    or idx["source_episode_id"] != old
                ):
                    raise ValueError(f"checkpoint index/QC mismatch {old}")
                t = pq.ParquetFile(src / idx["data_path"]).read_row_group(idx["row_group"])
                if (
                    len(t) != n
                    or not np.all(t["episode_index"].to_numpy() == old)
                    or not np.array_equal(t["frame_index"].to_numpy(), np.arange(n))
                ):
                    raise ValueError(f"checkpoint row group mismatch {old}")
                (text,) = row["tasks"]
                if any(tasks[i] != text for i in np.unique(t["task_index"].to_numpy())):
                    raise ValueError(f"task/row mismatch {old}")
                ann = rec["qc_results"]["annotations"]
                if yam:
                    if (
                        original[old]["tasks"] != [text]
                        or original[old]["length"]
                        != rec["qc_results"]["window"]["result"]["original_frames"]
                        or ann["status"] != "task_text_verified"
                        or ann["result"]["upstream_episode_text"] != text
                    ):
                        raise ValueError(f"YAM source evidence mismatch {old}")
                    raw_labels = []
                    uid = old
                else:
                    uid, raw_labels = abc_labels(plan, original[old], expected_labels, row, t, ann)
                ids, segments = encode_segments(n, raw_labels, subtasks)
                task_id = words.id(text)
                for key, array in dict(
                    episode_index=np.full(n, eid, np.int64),
                    index=np.arange(offset, offset + n),
                    task_index=np.full(n, task_id, np.int64),
                    subtask_index=ids,
                    mask_language=np.full(n, bool(text.strip())),
                ).items():
                    t = replace(t, key, pa.array(array))
                map_views(src, out, info, row, rec, idx, paths, role_counts, plan)
                # Each temporary group is independent. Finalization packs groups into bounded shards.
                c, f = divmod(eid, 1000)
                rel = info["data_path"].format(chunk_index=c, file_index=f)
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(t, out / rel, compression="zstd", row_group_size=n)
                row.update(
                    episode_index=eid,
                    task_index=task_id,
                    source_episode_id=uid,
                    split_group_uid=(f"yam:source-episode:{uid}" if yam else f"XDOF/ABC-130k:{uid}"),
                    dataset_from_index=offset,
                    dataset_to_index=offset + n,
                )
                row.update(
                    {
                        "data/chunk_index": c,
                        "data/file_index": f,
                        "meta/episodes/chunk_index": 0,
                        "meta/episodes/file_index": 0,
                    }
                )
                offset += n
                all_rows.append(row)
                idx.update(episode_index=eid, source_episode_id=uid, data_path=rel, row_group=0)
                rec.update(
                    episode_index=eid,
                    lerobot_path=str(args.work.absolute() / "standard_v3"),
                )
                for stream, record in (
                    (qc, rec),
                    (ix, idx),
                    (labels, {**row, "action_config": segments}),
                ):
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    if seen != selected or not seen:
        raise ValueError("source manifest and completed episode set differ")
    dest = meta / "episodes/chunk-000/file-000.parquet"
    dest.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(all_rows), dest)
    words.write(meta / "tasks.parquet", "task")
    subtasks.write(meta / "subtasks.parquet", "subtask")
    output_info["features"].update(
        {
            k: dict(dtype=v, shape=[1], names=None)
            for k, v in [("mask_language", "bool"), ("subtask_index", "int64")]
        }
    )
    split = "train" if yam else plan["split"]
    output_info.update(
        total_tasks=len(words.words),
        total_episodes=len(seen),
        total_frames=offset,
        splits={split: f"0:{len(seen)}"},
    )
    dump(meta / "info.json", output_info)
    counts = replay_masks(tmp, out, len(seen))
    dump(
        tmp / "PROCESS_COMPLETE.json",
        dict(
            episodes=len(seen),
            frames=offset,
            pipeline=dict(revision=revision(), method="checkpoint_recovery", parts=[str(part) for part in args.parts]),
            episode_id_mode="selection" if args.episodes else "full",
            **counts,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--abc-manifest", type=Path)
    group.add_argument("--yam-references", type=Path)
    p.add_argument(
        "--abc-inventory",
        type=Path,
        help="pinned sources.jsonl.gz; establishes annotation presence",
    )
    p.add_argument(
        "--episodes",
        type=int,
        nargs="+",
        help="isolated pilot only; contiguous local IDs retain source identity",
    )
    p.add_argument("--work", type=Path, required=True)
    p.add_argument(
        "parts",
        type=Path,
        nargs="+",
        help="completed checkpoint directories in source order",
    )
    a = p.parse_args()
    if a.work.exists():
        p.error("use a fresh work path")
    a.work.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.work.parent, prefix=".recover-") as d:
        tmp = Path(d) / "unit"
        recover(a, tmp)
        tmp.rename(a.work)
