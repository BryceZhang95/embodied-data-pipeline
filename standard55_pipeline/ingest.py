"""Source acquisition. The adapter owns repository layout, credentials and file selection."""

import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

from format.tools.video_evidence import digest


def download_file(url, dest, *, sha256=None, timeout=90):
    """Stream one public HTTP(S) object. Use a dataset SDK for authenticated sources."""
    if not url.startswith(("http://", "https://")):
        raise ValueError("Expected an HTTP(S) URL")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        part = Path(tmp) / "payload"
        with urlopen(url, timeout=timeout) as response, part.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
            length = response.headers.get("Content-Length")
            if length is not None and out.tell() != int(length):
                raise ValueError(f"Incomplete download: {dest.name}")
        if sha256 and digest(part) != sha256:
            raise ValueError(f"Checksum mismatch: {dest.name}")
        part.replace(dest)


def acquire(adapter, remote, task, cache, run_id):
    """Only a completed download becomes visible to open_task. Retain it on conversion failure."""
    target = cache / task
    root = target / "source"
    stamp = {"task": task, "run_id": run_id}
    if target.exists() or target.is_symlink():
        receipt = target / "DOWNLOAD_COMPLETE.json"
        if (
            target.is_symlink()
            or not receipt.is_file()
            or json.loads(receipt.read_bytes()) != stamp
            or root.is_symlink()
            or not (root / task).is_dir()
        ):
            raise FileExistsError(f"Refusing to reuse an unknown download: {target}")
        return root
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache, prefix=".download-") as tmp:
        incoming = Path(tmp) / "source" / task
        incoming.mkdir(parents=True)
        adapter.download_task(remote, task, incoming)
        if incoming.is_symlink() or not any(incoming.iterdir()):
            raise ValueError(f"{task}: download_task produced no source files")
        (Path(tmp) / "DOWNLOAD_COMPLETE.json").write_text(json.dumps(stamp))
        Path(tmp).rename(target)
    return root
