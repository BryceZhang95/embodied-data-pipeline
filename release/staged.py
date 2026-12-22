"""Finalize one converted unit under a reviewed semantic profile, preserving its physical labels."""
import json
import re
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from from_lerobot import adapt


def records(path):
    result = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            eid = row["episode_index"]
            if eid in result:
                raise ValueError(f"{path}: duplicate episode {eid}")
            result[eid] = row
    return result


def manifest(work, profile, tmp):
    src = work/"standard_v3"
    receipt = json.loads((work/"PROCESS_COMPLETE.json").read_bytes())
    info = json.loads((src/"meta/info.json").read_bytes())
    if receipt["episodes"] != info["total_episodes"] or receipt["frames"] != info["total_frames"]:
        raise ValueError("stage receipt disagrees with physical metadata")
    for name in ("episodes.jsonl","subtasks.parquet","unified_train_index.jsonl"):
        if not (src/"meta"/name).is_file():
            raise ValueError(f"missing staged meta/{name}; recover native annotations before finalization")
    out = tmp/"stage-manifest.json"
    adapt(src,profile,out,staging=True)
    cfg = json.loads(out.read_bytes())
    if cfg["media"]["policy"] != "native" or cfg["action"]["mode"] != "source" or cfg["action"]["terminal"] != "keep":
        raise ValueError("stage already supplies absolute targets; require native media and source/keep")
    if info.get("robot_type") not in (None,cfg["robot_type"]):
        raise ValueError("semantic profile must describe the staged embodiment")
    if len(cfg["episodes"]) != receipt["episodes"]:
        raise ValueError("partial source split; finalize separate units explicitly")
    identities = set()
    for eid,ep in enumerate(cfg["episodes"]):
        if ep["source_episode_id"] != eid:
            raise ValueError("non-contiguous staged episode IDs require an explicit ID map")
        side = ep["source"]
        if "action_config" not in side:
            raise ValueError(f"episode {eid}: distinguish missing annotation recovery from an empty track")
        if "source_split" in side and side["source_split"] != cfg["split"]:
            raise ValueError(f"episode {eid}: original split differs from profile")
        identity = side.get("source_episode_uuid", side.get("source_episode_id", eid))
        if type(identity) not in (str, int) or identity == "" or identity in identities:
            raise ValueError(f"episode {eid}: invalid or duplicate source identity {identity!r}")
        identities.add(identity)
        ep["source_episode_id"] = identity
        if "split_group_uid" not in side and identity != eid:
            ep["split_group_uid"] = f"{cfg['source']['id']}:{identity}"
    from release.audit import SCALARS, VECTORS
    cfg["passthrough_columns"] = [k for k,v in info["features"].items()
                                  if v["dtype"]!="video" and k not in SCALARS+VECTORS]
    out.write_text(json.dumps(cfg))
    return out


def handoff(work, out, destination, *, qc=True):
    """Rebuild row-group and video references on the new shards; prove frame/target and label parity."""
    src = work/"standard_v3"
    indexes = records(src/"meta/unified_train_index.jsonl")
    ledger = records(work/"episode-qc.jsonl") if qc else {}
    published = records(out/"meta/episodes.jsonl")
    if qc and ledger.keys() != indexes.keys():
        raise ValueError("stage index/QC membership mismatch")
    def words(root):
        return {r["subtask_index"]:r["subtask"] for r in pq.read_table(root/"meta/subtasks.parquet").to_pylist()}
    before_words, after_words = words(src), words(out)
    info = json.loads((out/"meta/info.json").read_bytes())
    timing = {(r["episode_index"],r["camera"]):r for r in pq.read_table(out/"meta/video_timing/episodes.parquet").to_pylist()}
    rows = [r for p in sorted((out/"meta/episodes").rglob("*.parquet")) for r in pq.read_table(p).to_pylist()]
    mask_keys = ["state_unified","action_unified","mask_state","mask_action"]
    keys = ["episode_index","frame_index","subtask_index","mask_language",*mask_keys]
    cursors = {}
    with ExitStack() as files:
        tracks = {}
        if qc:
            q = files.enter_context((out/"episode-qc.jsonl").open("w"))
            ix = files.enter_context((out/"meta/unified_train_index.jsonl").open("w"))
        for row in rows:
            eid = row["episode_index"]
            old = indexes.pop(eid)
            # Keep additional annotations on the full observation clock.
            # Never overwrite the primary vocabulary or per-frame labels.
            for name, track in published[eid]["source"].get("auxiliary_annotations", {}).items():
                if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                    raise ValueError(f"Invalid secondary annotation name: {name}")
                if name not in tracks:
                    directory=out/"meta/annotations"
                    directory.mkdir(exist_ok=True)
                    tracks[name]=files.enter_context((directory/(name+".jsonl")).open("x"))
                print(json.dumps(dict(track,episode_index=eid),ensure_ascii=False,allow_nan=False),file=tracks[name])
            if qc:
                record = ledger.pop(eid)
                if Path(record["lerobot_path"]).resolve() != src.resolve():
                    raise ValueError("QC ledger refers to a different staged unit")
                if record["qc_results"]["window"]["result"]["training_window"] != old["window"]:
                    raise ValueError(f"episode {eid}: QC/index windows disagree")
            rel = info["data_path"].format(chunk_index=row["data/chunk_index"],file_index=row["data/file_index"])
            group = cursors.get(rel,0)
            cursors[rel] = group+1
            with pq.ParquetFile(src/old["data_path"]) as pf:
                a = pf.read_row_group(old["row_group"],columns=keys)
            with pq.ParquetFile(out/rel) as pf:
                b = pf.read_row_group(group,columns=keys)
            if not a.drop(["subtask_index"]).equals(b.drop(["subtask_index"])):
                raise ValueError(f"episode {eid}: changed rows, masks or targets")
            def labels(table, vocab):
                return [None if i == -1 else vocab[i] for i in table["subtask_index"].to_pylist()]
            if labels(a,before_words) != labels(b,after_words):
                raise ValueError(f"episode {eid}: changed frame labels")
            maps = published[eid]["videos"]
            roles = [Path(v["path"]).parts[1].removeprefix("observation.images.") for v in old["views"]]
            if len(roles) != len(set(roles)) or set(roles) != set(maps):
                raise ValueError(f"episode {eid}: camera roles differ from staged QC")
            for view in old["views"]:
                camera = Path(view["path"]).parts[1]
                role = camera.removeprefix("observation.images.")
                prefix = "videos/"+camera+"/"
                path = info["video_path"].format(video_key=camera,chunk_index=row[prefix+"chunk_index"],
                                                file_index=row[prefix+"file_index"])
                axis = timing[eid,role]
                mapping = maps[role]
                if (Path(mapping["source"]) != (src/view["path"]).resolve()
                        or mapping["source_from_frame"] != view["frame_offset"]
                        or mapping["pts_path"] != axis["pts_path"]
                        or mapping["file"] != path
                        or mapping["video_frame_offset"] != axis["video_frame_offset"]
                        or axis["length"] != row["length"]):
                    raise ValueError(f"episode {eid}: changed {role} video or frame interval")
                if not qc:
                    continue
                integrity = record["qc_results"]["integrity"]["result"]
                view.update(path=path,frame_offset=axis["video_frame_offset"],
                            frames=len(np.load(out/axis["pts_path"],mmap_mode="r",allow_pickle=False)))
                if role in integrity.get("views", {}):
                    integrity["views"][role] = {**integrity["views"][role], **view}
            if not qc:
                continue
            old.update(data_path=rel,row_group=group,source_episode_id=published[eid]["source_episode_id"])
            record["lerobot_path"] = str(destination)
            q.write(json.dumps(record,ensure_ascii=False)+"\n")
            ix.write(json.dumps(old,ensure_ascii=False)+"\n")
    if ledger or indexes:
        raise ValueError("orphan stage episodes")
