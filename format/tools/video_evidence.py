"""Receipts for a full source decode. Both media bytes and the exact PTS array are bound."""
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_stamp(path):
    stat = Path(path).stat()
    # Creating a delivery hard link updates ctime even on a frozen source.
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def save_axis(directory, source, pts, size, media_digest):
    name = hashlib.sha256(str(source).encode()).hexdigest() + ".npy"
    path = directory / name
    np.save(path, np.asarray(pts, dtype=np.float64), allow_pickle=False)
    return dict(source=str(source), media_sha256=media_digest or digest(source), pts_sha256=digest(path),
                axis=name, frames=len(pts), width=size[0], height=size[1])


def staged_evidence(work):
    receipt = json.loads((work / "PROCESS_COMPLETE.json").read_bytes())
    directory = work / "video-evidence"
    manifest = directory / "files.json"
    if "video_evidence_sha256" not in receipt:
        if directory.exists():
            raise ValueError("Unbound staged video evidence")
        return None
    if digest(manifest) != receipt["video_evidence_sha256"]:
        raise ValueError("Staged video evidence manifest changed")
    result = {}
    frozen = json.loads(manifest.read_bytes())
    for entry in frozen["sources"]:
        source = entry["source"]
        path = directory / entry["axis"]
        if path.parent != directory or source in result or digest(path) != entry["pts_sha256"]:
            raise ValueError(f"Invalid staged PTS evidence for {source}")
        result[source] = {**entry, "axis": path}
    for rel, source in frozen["views"].items():
        if str((work / "standard_v3" / rel).resolve(strict=True)) != source or source not in result:
            raise ValueError(f"Staged camera video target changed: {rel}")
    return result
