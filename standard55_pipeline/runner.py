"""Schedule independent tasks and keep success and failure receipts resumable."""

import argparse
import fcntl
import json
import os
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context
from pathlib import Path

from .engine import dump, process_task
from release.version import bind, run_identity


def run(
    adapter,
    source,
    output,
    tasks,
    *,
    ready_dir=None,
    error_dir=None,
    jobs=2,
    video_workers=3,
    retry_failed=False,
    source_revision=None,
):
    adapter, source, output = (Path(p).resolve() for p in (adapter, source, output))
    if not adapter.is_file() or not source.is_dir():
        raise ValueError("Missing adapter or source root")
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Source and output trees must be separate")
    expected = set(tasks)
    if not expected or any(
        not isinstance(t, str) or not t or t.startswith(".") or Path(t).name != t for t in expected
    ):
        raise ValueError("Expected a nonempty list of safe task names")
    if min(jobs, video_workers) < 1:
        raise ValueError("Worker counts must be positive")
    errors = Path(error_dir) if error_dir else output / ".errors"
    output.mkdir(parents=True, exist_ok=True)
    errors.mkdir(parents=True, exist_ok=True)
    with (output / ".scheduler.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Scheduler already active: {output}") from None
        bind(output, run_identity(adapter, source, source_revision))
        pending = {t for t in expected if not (output / t / "PROCESS_COMPLETE.json").is_file()}
        failed = (
            {t for t in pending if (errors / (t + ".json")).exists()} if not retry_failed else set()
        )
        pending -= failed
        active = {}
        with ProcessPoolExecutor(
            max_workers=jobs, mp_context=get_context("spawn"), max_tasks_per_child=1
        ) as pool:
            while pending or active:
                available = sorted(pending)
                if ready_dir is not None:
                    markers = (p for p in Path(ready_dir).glob("*.json") if p.stem in pending)
                    available = [p.stem for p in sorted(markers, key=lambda p: p.stat().st_mtime)]
                for task in available[: jobs - len(active)]:
                    pending.remove(task)
                    future = pool.submit(process_task, adapter, source, output, task, video_workers)
                    active[future] = task
                    print(task, "started", flush=True)
                if not active:
                    time.sleep(8)
                    continue
                completed, _ = wait(active, timeout=8, return_when=FIRST_COMPLETED)
                for future in completed:
                    task = active.pop(future)
                    ticket = errors / (task + ".json")
                    try:
                        future.result()
                    except BrokenProcessPool:
                        raise
                    except Exception:
                        failed.add(task)
                        tmp = ticket.with_suffix(".tmp")
                        dump(tmp, dict(task=task, error=traceback.format_exc()))
                        tmp.replace(ticket)
                        print(task, "failed:", ticket, flush=True)
                    else:
                        ticket.unlink(missing_ok=True)
                        print(task, "processed", flush=True)
        if failed:
            raise RuntimeError(f"{len(failed)} task(s) failed; see {errors}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("adapter", "source", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--task", action="append", help="Repeat to select several tasks")
    selection.add_argument("--manifest", type=Path, help="JSON array of task names")
    parser.add_argument("--source-revision", help="immutable raw snapshot identifier")
    parser.add_argument("--ready-dir", type=Path)
    parser.add_argument("--error-dir", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--video-workers", type=int, default=3)
    parser.add_argument("--retry-failed", action="store_true")
    args = vars(parser.parse_args())
    named = args.pop("task")
    manifest = args.pop("manifest")
    tasks = json.loads(manifest.read_bytes()) if manifest else named
    if not isinstance(tasks, list):
        parser.error("manifest must be a JSON array")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    run(tasks=tasks, **args)
