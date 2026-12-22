"""Write one v3 root into a private staging directory and publish only after disk replay."""

import fcntl
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from format.tools.language import Vocabulary, encode_segments
from format.tools.video_evidence import digest, save_axis, source_stamp
from .video_cache import measure
from .quality import assess, replay_masks
from .selection import open_selected


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False))


def load_adapter(path):
    if not path.is_file() or path.suffix != ".py":
        raise ValueError(f"Expected a Python adapter file: {path}")
    spec = importlib.util.spec_from_file_location("_standard55_user_adapter", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def decode(path, required_size=None, evidence_dir=None, *, media_digest=None):
    stamp = source_stamp(path)
    pts = []
    size = None
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 6
        fps = float(stream.average_rate)
        first = None
        progress_marker = os.getenv("ABC_PROGRESS_FILE")
        count = irregular = 0
        for frame in container.decode(stream):
            if progress_marker and count % 300 == 0:
                os.utime(progress_marker)
            if required_size is not None and (frame.width, frame.height) != required_size:
                raise ValueError(f"{path}: frame {count} is {frame.width}x{frame.height}, expected {required_size}")
            if frame.is_corrupt or frame.pts is None:
                raise ValueError(f"Invalid decoded frame in {path}")
            t = float(frame.pts * frame.time_base)
            current_size = frame.width, frame.height
            if size is not None and current_size != size:
                raise ValueError(f"Dynamic resolution in {path}")
            if not np.isfinite(t) or (pts and t <= pts[-1]):
                raise ValueError(f"Nonmonotonic PTS in {path}")
            size = current_size
            pts.append(t)
            if first is None:
                first = t
            irregular += abs((t - first) * fps - count) > 0.25
            count += 1
        if not count:
            raise ValueError(f"Empty video: {path}")
        stats = dict(frames=count, fps=fps, irregular_pts=irregular)
        proof = save_axis(evidence_dir, path, pts, size, media_digest) if evidence_dir is not None else None
        if source_stamp(path) != stamp:
            raise ValueError(f"Video changed during decode: {path}")
        return (stats, proof) if evidence_dir is not None else stats


def link_views(ep, out, row, fps, measured, declared, view_sources, role_sizes):
    views = {}
    for v in ep.views:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", v.role) or v.role in views or min(v.chunk, v.file) < 0:
            raise ValueError(f"Invalid or duplicate camera slot: {v.role}")
        key = "videos/observation.images." + v.role + "/"
        rel = Path(key) / f"chunk-{v.chunk:03}/file-{v.file:03}.mp4"
        source = v.source.resolve()
        if view_sources.setdefault(str(rel), str(source)) != str(source):
            raise ValueError(f"Video slot changed source: {rel}")
        stats, proof = measured[source].result()
        if role_sizes and tuple(role_sizes[v.role]) != (proof["width"], proof["height"]):
            raise ValueError(f"{v.role}: measured geometry differs from adapter declaration")
        if not source.is_file():
            raise FileNotFoundError(source)
        dest = out / rel
        if dest.is_symlink():
            if dest.resolve() != source:
                raise ValueError(f"Video destination collision: {rel}")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            # Compute relative links in one namespace, including aliased mounts.
            dest.symlink_to(os.path.relpath(source, dest.parent.resolve()))
        offset = round(v.start * fps)
        start = offset + ep.source_start
        ok = (
            offset >= 0
            and offset + len(ep.source) <= stats["frames"]
            and round(v.stop * fps) == offset + len(ep.source)
            and abs(stats["fps"] - fps) < 0.001
            and not stats["irregular_pts"]
        )
        views[v.role] = dict(path=str(rel), frame_offset=start, ok=bool(ok), **stats)
        row.update(
            {
                key + "chunk_index": v.chunk,
                key + "file_index": v.file,
                key + "from_timestamp": v.start if not ep.source_start else start / fps,
                key + "to_timestamp": (start + len(ep.published)) / fps,
            }
        )
    if set(views) != declared:
        raise ValueError(f"Expected camera slots {declared}, got {set(views)}")
    return views


def check_rows(ep, length, info):
    eid = ep.metadata["episode_index"]
    t = ep.published
    if ep.split not in (None, "train", "validation"):
        raise ValueError(f"{eid}: invalid requested split")
    required = {
        "episode_index",
        "frame_index",
        "timestamp",
        "state_unified",
        "action_unified",
        "mask_state",
        "mask_action",
    }
    if not required.issubset(ep.source.column_names) or not (
        required | {"index", "task_index"}
    ).issubset(t.column_names):
        raise ValueError(f"{eid}: incomplete Standard55 input or output columns")
    if (
        len(ep.source) != length
        or ep.source_start < 0
        or ep.source_start + len(t) > length
        or len(t) < 2
    ):
        raise ValueError(f"{eid}: inconsistent source coverage or fewer than two training rows")
    for table in (ep.source, t):
        if not np.array_equal(table["frame_index"].to_numpy(), np.arange(len(table))):
            raise ValueError(f"{eid}: incomplete or unordered frame indices")
        if not np.all(table["episode_index"].to_numpy() == eid):
            raise ValueError(f"{eid}: inconsistent episode ID")
        for key in ("state_unified", "action_unified", "mask_state", "mask_action"):
            field = table.schema.field(key).type
            if not (pa.types.is_fixed_size_list(field) and field.list_size == 55):
                raise ValueError(f"{eid}: {key} must be a fixed-size list of 55 values")
    columns = {k for k, v in info["features"].items() if v["dtype"] != "video"}
    if set(t.column_names) != columns:
        raise ValueError(f"{eid}: table columns and target features differ")


def write_task(plan, task, work, dest, video_workers, first_index=0, *, video_cache=None, qc=True):
    stream_views = plan.videos is None
    start = time.monotonic()
    video_wait = numeric_write = 0.0
    first_write = None
    out = work / "standard_v3"
    meta = out / "meta"
    meta.mkdir(parents=True)
    info = dict(plan.info)
    native_size = info.get("custom", {}).get("required_native_video_size")
    required_size = tuple(native_size) if native_size is not None else None
    by_role = info.get("custom", {}).get("required_video_size_by_role", {})
    lengths = plan.lengths
    if any(type(e) is not int or e < 0 or type(n) is not int or n < 2 for e, n in lengths.items()):
        raise ValueError(
            "Source inventory requires nonnegative integer IDs and at least two frames per episode"
        )
    if (
        not lengths
        or len(lengths) != info["total_episodes"]
        or sum(lengths.values()) != info["total_frames"]
    ):
        raise ValueError("Source episode inventory differs from source totals")
    if info["fps"] <= 0 or info["codebase_version"] != "v3.0":
        raise ValueError("Invalid v3 info or fps")
    if (
        info.get("data_path") != "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
        or info.get("video_path")
        != "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    ):
        raise ValueError(
            "Target feature metadata must describe the v3 writer paths (see standard_info)"
        )
    declared = {
        k.removeprefix("observation.images.")
        for k, v in info["features"].items()
        if v["dtype"] == "video"
    }
    if isinstance(plan.tasks, pa.Table):
        pq.write_table(plan.tasks, meta / "tasks.parquet")
    else:
        shutil.copyfile(plan.tasks, meta / "tasks.parquet")
    task_vocab = {r["task_index"]: r["task"] for r in pq.read_table(meta / "tasks.parquet").to_pylist()}
    view_sources = {}
    evidence_dir = work / "video-evidence"
    evidence_dir.mkdir()
    sub_vocab = Vocabulary()
    seen = set()
    rows = []
    mask_windows = {}
    writer = None
    shard = None
    offset = first_index
    file_number = 0
    try:
        with (
            ThreadPoolExecutor(max_workers=video_workers) as decoders,
            (meta / "episodes.jsonl").open("w") as sidecar,
            (work / "qc-first-pass.jsonl").open("w") if qc else nullcontext() as ledger,
            (meta / "unified_train_index.jsonl").open("w") as ix,
        ):
            paths = dict.fromkeys(Path(p).resolve(strict=plan.prepare_video is None) for p in (plan.videos or ()))
            def decode_ready(path, size):
                if plan.prepare_video:
                    plan.prepare_video(path)
                return measure(path, size, evidence_dir, video_cache, decode)

            lazy = stream_views or plan.prepare_video is not None or bool(by_role)
            measured = {} if lazy else {p: decoders.submit(decode_ready, p, required_size) for p in paths}
            for ep in plan.episodes:
                row = ep.metadata.copy()
                eid = row["episode_index"]
                if eid in seen:
                    raise ValueError(f"Duplicate episode: {eid}")
                seen.add(eid)
                check_rows(ep, lengths[eid], info)
                before_video = time.monotonic()
                if lazy:
                    for view in ep.views:
                        path = view.source.resolve(strict=plan.prepare_video is None)
                        if not stream_views and path not in paths:
                            raise ValueError(f"Undeclared video: {path}")
                        if path not in measured:
                            size = tuple(by_role[view.role]) if by_role else required_size
                            measured[path] = decoders.submit(decode_ready, path, size)
                views = link_views(ep, out, row, info["fps"], measured, declared, view_sources, by_role)
                before_write = time.monotonic()
                video_wait += before_write - before_video
                if qc:
                    record, index = assess(ep, info, views, dest / "standard_v3")
                    ledger.write(json.dumps(record, allow_nan=False) + "\n")
                else:
                    # Physical references are needed for parity, even without
                    # training windows. Never invent a pass or a full window.
                    index = dict(episode_index=eid, views=list(views.values()))
                t = ep.published
                if qc and ep.masks_in_window:
                    mask_windows[eid]=record['qc_results']['integrity']['result']['physical_window']
                    # Masks describe available dimensions. Eligibility describes
                    # the one contiguous interval accepted by the adapter.
                    lo,hi=index["window"]
                    valid=np.zeros(len(t),dtype=bool)
                    valid[lo:hi]=True
                    row["qc_active_window"]=[lo,hi]
                    t=t.append_column("qc_sample_valid",pa.array(valid))
                language = ep.language_record
                if language is None:
                    raise ValueError(f"episode {eid}: adapter must declare action_config, including [] when absent")
                sub, segments = encode_segments(len(t), language["action_config"], sub_vocab)
                valid_text = [bool(task_vocab[idx].strip()) for idx in t["task_index"].to_pylist()]
                for name, values in (("subtask_index", pa.array(sub)), ("mask_language", pa.array(valid_text))):
                    if name in t.column_names:
                        if not t[name].combine_chunks().equals(values):
                            raise ValueError(f"episode {eid}: existing {name} disagrees with annotations")
                    else:
                        t = t.append_column(name, values)
                sidecar.write(json.dumps({**row, **language, "episode_index": eid, "length": len(t),
                                          "action_config": segments}, ensure_ascii=False, allow_nan=False) + "\n")
                t = t.set_column(
                    t.schema.get_field_index("index"), "index", pa.array(offset + np.arange(len(t)))
                )
                if shard is None or shard.stat().st_size >= 100_000_000:
                    if writer:
                        writer.close()
                    chunk, file_id = divmod(file_number, 1000)
                    shard = out / f"data/chunk-{chunk:03}/file-{file_id:03}.parquet"
                    shard.parent.mkdir(parents=True, exist_ok=True)
                    writer = pq.ParquetWriter(shard, t.schema, compression="zstd")
                    file_number += 1
                    group = 0
                writer.write_table(t, row_group_size=len(t))
                row.update(length=len(t), dataset_from_index=offset, dataset_to_index=offset + len(t))
                row.update(
                    {
                        "data/chunk_index": chunk,
                        "data/file_index": file_id,
                        "meta/episodes/chunk_index": 0,
                        "meta/episodes/file_index": 0,
                    }
                )
                rows.append(row)
                index.update(data_path=str(shard.relative_to(out)), row_group=group)
                ix.write(json.dumps(index, allow_nan=False) + "\n")
                group += 1
                offset += len(t)
                numeric_write += time.monotonic() - before_write
                if first_write is None:
                    first_write = time.monotonic() - start
            if lazy and not stream_views and set(measured) != set(paths):
                raise ValueError("Manifest contains unreferenced video")
            proofs = [future.result()[1] for future in measured.values()]
            dump(evidence_dir / "files.json", dict(sources=proofs, views=view_sources))
    finally:
        if writer:
            writer.close()
    if seen != set(lengths):
        raise ValueError("Missing source episodes")
    path = meta / "episodes/chunk-000/file-000.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), path)
    sub_vocab.write(meta / "subtasks.parquet", "subtask")
    if mask_windows:
        if len(mask_windows)!=len(rows):
            raise ValueError("Inconsistent mask scope within one task")
        info["features"]={**info["features"],"qc_sample_valid":dict(dtype="bool",shape=[1],names=None)}
    info["features"] = {**info["features"], **{name: dict(dtype=dtype, shape=[1], names=None)
                        for name,dtype in (("subtask_index","int64"),("mask_language","bool"))}}
    info["total_frames"] = offset - first_index
    dump(meta / "info.json", info)
    replay_start = time.monotonic()
    checks = replay_masks(work, out, len(rows),windows=mask_windows) if qc else {}
    if plan.profile is not None:
        dump(work / "profile.json", plan.profile)
    dump(work / "PROCESS_COMPLETE.json", dict(task=task, episodes=len(rows), frames=offset - first_index,
         episode_qc="checked" if qc else "skipped",
         video_evidence_sha256=digest(evidence_dir / "files.json"), **checks))
    if stream_views:
        return dict(first_write_s=first_write, writer_total_s=time.monotonic()-start,
                    video_wait_s=video_wait, assess_and_write_s=numeric_write,
                    disk_replay_s=time.monotonic()-replay_start)


def process_task(adapter, source, output, task, video_workers, *, qc=True, subset=None):
    # File-backed inventories are immutable. Coordinate priority and regular
    # workers on this host before either can touch the unit's video cache.
    item = source / task
    if item.is_file():
        with item.open("rb") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            return _publish_task(adapter, source, output, task, video_workers, qc=qc, subset=subset)
    return _publish_task(adapter, source, output, task, video_workers, qc=qc, subset=subset)


def _publish_task(adapter, source, output, task, video_workers, *, qc=True, subset=None):
    dest = output / task
    if (dest / "PROCESS_COMPLETE.json").is_file():
        return
    if dest.exists():
        raise FileExistsError(f"Uncommitted destination: {dest}")
    if (output/".media").is_symlink() or (output/".media"/task).is_symlink():
        raise FileExistsError("Media cache cannot be a symlink")
    started = time.time()
    plan = open_selected(load_adapter(adapter), source / task, subset,output/".media"/task)
    work = Path(tempfile.mkdtemp(dir=output, prefix="." + task + "-"))
    try:
        timings = write_task(plan, task, work, dest, video_workers,
                             video_cache=output / ".video-qc-cache", qc=qc)
        run_info = output/".pipeline-run.json"
        if run_info.is_file():
            receipt = work/"PROCESS_COMPLETE.json"
            record = json.loads(receipt.read_bytes())
            record["pipeline"] = json.loads(run_info.read_bytes())
            dump(receipt,record)
        work.rename(dest)
        if timings is not None:
            print("TASK_STAGE " + json.dumps(dict(task=task, start=started, end=time.time(), **timings)), flush=True)
    finally:
        if work.exists():
            shutil.rmtree(work)
