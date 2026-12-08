"""Share completed full decodes across workers and retries of one pinned staging run."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from format.tools.video_evidence import digest, source_stamp


def measure(source, required_size, stage, cache, decode):
    if cache is None:
        return decode(source, required_size, stage)
    stamp = source_stamp(source)
    key = digest(source)
    directory = cache / "v1" / key[:2]
    directory.mkdir(parents=True, exist_ok=True)
    metadata = directory / (key + ".json")
    saved_axis = directory / (key + ".npy")
    with (directory / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record = None
        if metadata.is_file() and saved_axis.is_file():
            try:
                record = json.loads(metadata.read_bytes())
                proof = record["proof"]
                if (proof["media_sha256"] != key or record["stats"]["frames"] != proof["frames"]
                        or digest(saved_axis) != proof["pts_sha256"]):
                    record = None
            except (ValueError, KeyError, TypeError):
                record = None
        if record is None:
            with TemporaryDirectory(dir=directory) as tmp:
                stats, proof = decode(source, required_size, Path(tmp), media_digest=key)
                if source_stamp(source) != stamp:
                    raise ValueError(f"Video changed while measuring {source}")
                record = dict(stats=stats, proof=proof)
                pending = Path(tmp) / "receipt.json"
                pending.write_text(json.dumps(record))
                os.replace(Path(tmp) / proof["axis"], saved_axis)
                os.replace(pending, metadata)
        proof = record["proof"]
        if required_size is not None and tuple(required_size) != (proof["width"], proof["height"]):
            raise ValueError(f"Cached geometry differs from required size: {source}")
        if source_stamp(source) != stamp:
            raise ValueError(f"Video changed while selecting decode evidence: {source}")
        # Stage files are independent of cache retention and of subsequent repairs.
        name = hashlib.sha256(str(source).encode()).hexdigest() + ".npy"
        shutil.copyfile(saved_axis, stage / name)
        return record["stats"], {**proof, "axis": name, "source": str(source)}
