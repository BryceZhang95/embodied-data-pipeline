"""Identify a run from the actual checkout plus the adapter used for this release."""
import hashlib
import json
from pathlib import Path
import subprocess

REPO = Path(__file__).resolve().parents[1]


def revision():
    p = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True)
    if p.returncode:
        return "unversioned"
    dirty = subprocess.check_output(["git","-C",str(REPO),"status","--porcelain"],text=True)
    return p.stdout.strip() + ("+dirty" if dirty else "")


def run_identity(adapter, source, source_revision):
    from standard55_pipeline.quality import qc_dir
    h = hashlib.sha256()
    for label, directory in (("engine", REPO/"standard55_pipeline"), ("format", REPO/"format/tools"),
                             ("qc", qc_dir), ("release",REPO/"release")):
        for p in sorted(directory.rglob("*")):
            if p.suffix in {".py",".json"} and p.is_file():
                h.update(f"{label}/{p.relative_to(directory)}\0".encode())
                h.update(hashlib.sha256(p.read_bytes()).digest())
    return dict(revision=revision(), core_sha256=h.hexdigest(),
                adapter_sha256=hashlib.sha256(adapter.read_bytes()).hexdigest(),
                source=str(source),source_revision=source_revision)


def bind(output, identity):
    """Called under the scheduler lock, before checking completion receipts."""
    path = output/".pipeline-run.json"
    if path.exists():
        if json.loads(path.read_bytes()) != identity:
            raise ValueError("Pipeline, adapter or source changed. Use a new staging run directory.")
    else:
        if any(output.glob("*/PROCESS_COMPLETE.json")):
            raise ValueError("Existing unversioned staged units: audit or rebuild in a new run directory.")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(identity, sort_keys=True))
        tmp.replace(path)
