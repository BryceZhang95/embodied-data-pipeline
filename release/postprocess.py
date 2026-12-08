"""One offline pass over the legacy publisher's completed, frozen dataset."""

import fcntl
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import pyarrow.parquet as pq

from release.audit import inspect_unit
from release.version import revision
from scripts.check_gripper_range import scan
from scripts.recover_checkpoint import abc_inventory, read, recover

REPO = Path(__file__).resolve().parents[1]
ABC_REV = "d4c79f5aecb902f3157e6139661cb1b0b2a36689"
ABC_INVENTORY = Path("/mnt/data/zhangqinchuan/dataset_pilot/inputs/sources.jsonl.gz")
YAM_REFERENCES = Path("/mnt/sfs_turbo/zhangqinchuan/code/yam_production")
ROOTS = {
    "abc": Path("/mnt/sfs/public/datasets/abc-130k"),
    "yam": Path("/localfolder/public/datasets/yam"),
}


@dataclass(frozen=True)
class Unit:
    part: Path
    split: str
    receipt: dict
    manifest: Path | None = None


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def check_counts(part, receipt):
    for rel in (
        "episode-qc.jsonl",
        "standard_v3/meta/unified_train_index.jsonl",
        "standard_v3/meta/tasks.parquet",
    ):
        if not (part / rel).is_file():
            raise FileNotFoundError(f"incomplete legacy unit: {part / rel}")
    info = read(part / "standard_v3/meta/info.json")
    if (
        receipt["episodes"] <= 0
        or receipt["frames"] <= 0
        or receipt["episode_masks_checked"] != receipt["episodes"]
        or (receipt["episodes"], receipt["frames"]) != (info["total_episodes"], info["total_frames"])
    ):
        raise ValueError(f"legacy receipt/count mismatch: {part}")


def plan(dataset, root):
    if not root.is_dir():
        raise FileNotFoundError(f"legacy dataset root does not exist: {root}")
    legacy = root / ("processing-v3" if dataset == "abc" else "processed/yam")
    marker = legacy / "PROCESS_COMPLETE.json"
    if not marker.is_file():
        return None
    receipt = read(marker)
    if dataset == "yam":
        from standard55_pipeline.adapters.yam import UPSTREAM_SHA

        ref = YAM_REFERENCES / "hf_episodes.parquet"
        if hashlib.sha256(ref.read_bytes()).hexdigest() != UPSTREAM_SHA:
            raise ValueError("unexpected YAM reference revision")
        lengths = pq.read_table(ref, columns=["length"])["length"].to_numpy()
        check_counts(legacy, receipt)
        if receipt["parts"] < 1 or (len(lengths), int(lengths.sum())) != (
            receipt["episodes"],
            receipt["source_frames"],
        ):
            raise ValueError("merged YAM receipt differs from upstream coverage")
        return receipt, [Unit(legacy, "train", receipt)], None

    if receipt["revision"] != ABC_REV or receipt["policy"] != "three_views_480p":
        raise ValueError("unexpected ABC source revision or legacy media policy")
    inventory = abc_inventory(ABC_INVENTORY)
    expected, _ = inventory
    owners, units = set(), []
    manifests = root / "standard55-work" / ABC_REV / "units"
    for marker in sorted(legacy.glob("*/PROCESS_COMPLETE.json")):
        part = marker.parent
        if part.name.startswith("."):
            continue
        manifest = manifests / part.name
        spec, counts = read(manifest), read(marker)
        paths = set(spec["episodes"])
        if (
            spec["split"] not in ("train", "val")
            or not all(p.startswith(f"data/{spec['split']}/") for p in paths)
            or len(paths) != len(spec["episodes"])
            or owners.intersection(paths)
            or counts["episodes"] != len(paths)
        ):
            raise ValueError(f"ambiguous source episode coverage: {part}")
        check_counts(part, counts)
        owners.update(paths)
        units.append(Unit(part, spec["split"], counts, manifest))
    if (
        not units
        or owners != expected
        or len(units) != receipt["units"]
        or receipt["episodes"] != receipt["episode_masks_checked"]
        or receipt["episodes"] != receipt["source_episodes"]
        or receipt["episodes"] != len(expected)
        or sum(u.receipt["frames"] for u in units) != receipt["frames"]
    ):
        raise ValueError("ABC dataset receipt, completed units and pinned source coverage disagree")
    return receipt, units, inventory


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def process_unit(dataset, unit, output, profile, inventory, run_id):
    from pipeline import build

    name = unit.part.name
    dest = output / "standard_v3" / name
    if dest.exists() or dest.is_symlink():
        receipt = read(dest / "SUCCESS.json")
        if (
            dest.is_symlink()
            or receipt.get("status") != "passed"
            or (receipt.get("stage_pipeline") or {}).get("postprocess_id") != run_id
            or not receipt.get("full_decode")
            or not receipt.get("training_ledger_checked")
            or (receipt.get("episodes"), receipt.get("frames"))
            != (unit.receipt["episodes"], unit.receipt["frames"])
        ):
            raise ValueError(f"existing output has no matching verified postprocess receipt: {dest}")
        if not inspect_unit(dest)["passed"] or not all(
            (dest / path).is_file() for path in ("episode-qc.jsonl", "meta/unified_train_index.jsonl")
        ):
            raise ValueError(f"previously published unit has missing or invalid release files: {dest}")
        return {"status": "reused"}

    if dataset == "abc":
        grips = scan(unit.part)
        if grips["affected"]:
            return {"status": "blocked", "reason": "gripper_range", "by_episode": grips["by_episode"]}
    with tempfile.TemporaryDirectory(dir=output, prefix=".postprocess-") as tmp:
        work = Path(tmp) / "stage"
        options = SimpleNamespace(
            work=work,
            episodes=None,
            parts=[unit.part],
            abc_manifest=unit.manifest,
            abc_inventory=ABC_INVENTORY,
            yam_references=YAM_REFERENCES if dataset == "yam" else None,
        )
        recover(options, work, inventory=inventory)
        rc = work / "PROCESS_COMPLETE.json"
        details = read(rc)
        details["pipeline"]["postprocess_id"] = run_id
        write_json(rc, details)
        profile_file = Path(tmp) / "profile.json"
        write_json(profile_file, {**profile, "split": unit.split})
        build(profile_file, output, name, work=work)
    return {"status": "passed"}


def run(dataset, root=None, output=None, check_only=False):
    root = (root or ROOTS[dataset]).resolve()
    prepared = plan(dataset, root)
    if prepared is None:
        return {"status": "waiting_for_legacy_completion", "dataset": dataset, "root": str(root)}
    receipt, units, inventory = prepared
    summary = dict(
        dataset=dataset, units=len(units), episodes=receipt["episodes"], frames=receipt["frames"]
    )
    if check_only:
        return {"status": "ready", **summary}

    output = (output or root / "postprocessed-v1").absolute()
    resolved = output.resolve()
    protected = [
        root / p
        for p in (
            "processing-v3",
            "processed",
            "source",
            "standard55-work",
            ".yam-parts",
            "receipts",
            "standard_v3",
        )
    ]
    if (
        resolved == root
        or resolved in root.parents
        or any(resolved == p.resolve() or p.resolve() in resolved.parents for p in protected)
    ):
        raise ValueError("choose a separate candidate output, outside legacy data and receipts")
    output.mkdir(parents=True, exist_ok=True)
    if not (output / "POSTPROCESS_RUN.json").exists() and any(
        p.name != ".postprocess.lock" for p in output.iterdir()
    ):
        raise ValueError("candidate must be empty or belong to this postprocess run")
    profile = read(REPO / "examples/profiles" / f"{dataset}-train.json")
    identity = dict(
        root=str(root),
        output=str(output),
        code=revision(),
        dataset=dataset,
        receipt=receipt,
        profile=profile,
        inventory=fingerprint(
            [
                (
                    u.part.name,
                    u.receipt,
                    hashlib.sha256(u.manifest.read_bytes()).hexdigest() if u.manifest else None,
                )
                for u in units
            ]
        ),
    )
    run_id = fingerprint(identity)
    with (output / ".postprocess.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        binding = output / "POSTPROCESS_RUN.json"
        if binding.exists():
            if read(binding) != identity:
                raise ValueError(
                    "candidate belongs to another input/version; choose a new output directory"
                )
        elif any(p.name != ".postprocess.lock" for p in output.iterdir()):
            raise ValueError("candidate must be empty or belong to this postprocess run")
        else:
            write_json(binding, identity)
        release = output / "standard_v3"
        expected_units = {u.part.name for u in units}
        if release.is_symlink() or (
            release.exists()
            and any(
                p.name not in expected_units for p in release.iterdir() if not p.name.startswith(".")
            )
        ):
            raise ValueError("unexpected units in candidate standard_v3")
        complete = output / "POSTPROCESS_COMPLETE.json"
        # Qualification is published only after all unit receipts have been verified.
        complete.unlink(missing_ok=True)
        results = {}
        for unit in units:
            try:
                result = process_unit(dataset, unit, output, profile, inventory, run_id)
            except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
                result = {"status": "failed", "reason": str(exc)}
            results[unit.part.name] = result
            print(f"{unit.part.name} {result['status']}", file=sys.stderr, flush=True)
        ok = all(r["status"] in ("passed", "reused") for r in results.values())
        report = dict(
            status="complete" if ok else "incomplete",
            **summary,
            postprocess_id=run_id,
            unit_status_counts=dict(Counter(r["status"] for r in results.values())),
            results=results,
        )
        write_json(output / "POSTPROCESS_REPORT.json", report)
        if ok:
            write_json(complete, dict(**summary, postprocess_id=run_id))
        return {k: v for k, v in report.items() if k != "results"} | {
            "report": str(output / "POSTPROCESS_REPORT.json")
        }
