"""One task at a time: acquire -> map and optionally assess -> install -> optionally distribute."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import shutil

from format.tools.video_evidence import digest
from handoff.obs import publish as obs
from release.audit import inspect_unit
from release.build import build
from release.version import bind, run_identity
from .engine import load_adapter, process_task
from .ingest import acquire
from .selection import adapter_path, episode_ids
from .runner import schedule, scheduler_lock, validate_tasks


@dataclass(frozen=True)
class Workflow:
    adapter: Path
    source: Path
    remote: str | None
    dataset: Path
    profile: Path | None
    qc: bool
    publish: str | None
    video_workers: int
    run_id: str
    episodes: tuple | None

    def __call__(self, task):
        unit = self.dataset / "standard_v3" / task
        if unit.exists() or unit.is_symlink():
            self._check_existing(unit)
            if self.publish:
                obs.publish(unit, self.publish)
            return

        stage = self.dataset / ".pipeline" / "stage"
        source = self.source
        if self.remote:
            source = acquire(
                load_adapter(self.adapter), self.remote, task, self.source, self.run_id
            )
        if (stage / task).is_symlink():
            raise FileExistsError(f"Staging path cannot be a symlink: {stage / task}")
        process_task(
            self.adapter, source, stage, task, self.video_workers, qc=self.qc, subset=self.episodes
        )
        receipt = json.loads((stage / task / "PROCESS_COMPLETE.json").read_bytes())
        if receipt.get("task") != task or receipt.get("pipeline") != json.loads(
            (stage / ".pipeline-run.json").read_bytes()
        ):
            raise ValueError(f"Staged task belongs to a different run: {task}")
        profile = self.profile or stage / task / "profile.json"
        if not profile.is_file():
            raise ValueError("Provide Task.profile in open_task() or pass --profile FILE")
        build(profile, self.dataset, task, work=stage / task, run_id=self.run_id)

        # Only our private task directories are disposable. Source datasets are read-only.
        shutil.rmtree(stage / task)
        media = stage / ".media" / task
        if media.is_dir() and not media.is_symlink():
            shutil.rmtree(media)
        if self.remote:
            shutil.rmtree(self.source / task)
        if self.publish:
            obs.upload_verified(unit, self.publish)

    def _check_existing(self, unit):
        receipt = unit / "SUCCESS.json"
        if unit.is_symlink() or not receipt.is_file():
            raise FileExistsError(f"Existing output without a usable receipt: {unit}")
        info = json.loads(receipt.read_bytes())
        if (
            info.get("unit") != unit.name
            or info.get("run_id") != self.run_id
            or info.get("training_ledger_checked") != self.qc
        ):
            raise FileExistsError(f"Output belongs to a different run: {unit}")
        if not inspect_unit(unit)["passed"]:
            raise ValueError(f"Incomplete output: {unit}")
        if self.qc and not all(
            (unit / p).is_file() for p in ("episode-qc.jsonl", "meta/unified_train_index.jsonl")
        ):
            raise ValueError(f"Missing training files: {unit}")


def run(
    *,
    adapter,
    dataset,
    source=None,
    remote=None,
    tasks=None,
    episodes=None,
    manifest=None,
    source_revision=None,
    profile=None,
    qc=False,
    publish=None,
    jobs=2,
    video_workers=3,
):
    """Run a local directory or a remote source. No registration or upload by default."""
    if bool(source) == bool(remote):
        raise ValueError("Choose one local source or remote source")
    adapter, dataset = adapter_path(adapter), Path(dataset).absolute()
    episodes = episode_ids(episodes)
    if episodes and (remote or not tasks or len(tasks) != 1):
        raise ValueError("Sampling requires --source and exactly one --task")
    if episodes and publish:
        raise ValueError(
            "Samples cannot be published. Remove --publish or use a separate full run."
        )
    profile = Path(profile).resolve() if profile else None
    control = dataset / ".pipeline"
    for path in (
        control,
        control / "downloads",
        control / "stage",
        control / "stage" / ".media",
        control / "errors",
        dataset / "standard_v3",
    ):
        if path.is_symlink():
            raise ValueError(f"Pipeline output cannot be a symlink: {path}")
    source = Path(source).resolve() if source else control / "downloads"
    if not remote:
        if not source.is_dir():
            raise ValueError(f"Missing source: {source}")
        for out in (control, dataset / "standard_v3"):
            if out.resolve().is_relative_to(source) or source.is_relative_to(out.resolve()):
                raise ValueError("Source must be separate from work and standard_v3 directories")
    if not adapter.is_file():
        raise ValueError(f"Adapter not found: {adapter}. Use a built-in name or a .py file.")
    plugin = load_adapter(adapter)
    if not callable(getattr(plugin, "open_task", None)):
        raise ValueError("Adapter must define open_task(path)")
    if remote and not callable(getattr(plugin, "download_task", None)):
        raise ValueError("Remote adapter must define download_task(remote, task, destination)")
    if manifest:
        if tasks is not None:
            raise ValueError("Select tasks or a manifest, not both")
        tasks = json.loads(Path(manifest).read_bytes())
        if not isinstance(tasks, list):
            raise ValueError("Manifest must be a JSON array of task names")
    if tasks is None:
        if hasattr(plugin, "list_tasks"):
            tasks = list(plugin.list_tasks(remote or source))
        elif remote:
            raise ValueError("Pass --task/--manifest or implement list_tasks(remote)")
        else:
            tasks = [p.name for p in source.iterdir() if p.is_dir() and not p.name.startswith(".")]
    names = validate_tasks(tasks, jobs, video_workers)
    if publish:
        obs.validate_target(dataset / "standard_v3" / next(iter(names)), publish)

    stage = control / "stage"
    errors = control / "errors"
    errors.mkdir(parents=True, exist_ok=True)
    stage.mkdir(exist_ok=True)
    with scheduler_lock(control):
        identity = run_identity(adapter, source, source_revision)
        if hasattr(plugin, "auxiliary_source"):
            identity["auxiliary_source"] = plugin.auxiliary_source()
        identity.update(
            episode_qc=qc,
            episode_subset=list(episodes) if episodes else None,
            profile_sha256=digest(profile) if profile else None,
            remote_sha256=hashlib.sha256(remote.encode()).hexdigest() if remote else None,
        )
        bind(stage, identity)
        run_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        worker = Workflow(
            adapter, source, remote, dataset, profile, qc, publish, video_workers, run_id, episodes
        )
        schedule(names, worker, jobs, errors)


def add_command(commands):
    cli = commands.add_parser("run", help="convert local or remote tasks to standard_v3")
    cli.add_argument(
        "--adapter",
        required=True,
        type=Path,
        help="Built-in name (yam, agibot, gm100, robocoin, abc, interndata_a1) or a Python file",
    )
    cli.add_argument("--dataset", required=True, type=Path, help="output parent of standard_v3")
    origin = cli.add_mutually_exclusive_group(required=True)
    origin.add_argument("--source", type=Path, help="existing local task root")
    origin.add_argument("--remote", help="repository ID or URL handled by adapter.download_task")
    select = cli.add_mutually_exclusive_group()
    select.add_argument(
        "--task", dest="tasks", action="append", help="repeat to select multiple tasks"
    )
    select.add_argument("--manifest", type=Path, help="JSON array of task names")
    cli.add_argument("--profile", type=Path, help="explicit JSON profile instead of Task.profile")
    cli.add_argument("--episodes", help="Only these source IDs, e.g. 0,3,9 (one local task)")
    cli.add_argument("--source-revision", help="immutable input snapshot ID for safe resumption")
    cli.add_argument(
        "--qc", action="store_true", help="compute episode quality and training admission"
    )
    cli.add_argument(
        "--publish", metavar="obs:bucket/prefix", help="upload verified units and ready markers"
    )
    cli.add_argument("--jobs", type=int, default=2)
    cli.add_argument("--video-workers", type=int, default=3)
