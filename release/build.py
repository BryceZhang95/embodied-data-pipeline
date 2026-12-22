"""Install a self-contained standard_v3 unit only after format and optional training checks."""

import json
import shutil
import sys
import tempfile
from pathlib import Path

from .audit import inspect_unit
from .version import revision

# Legacy format tools also run as standalone commands with sibling imports.
TOOLS = str(Path(__file__).resolve().parents[1] / "format/tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)


def build(manifest, dataset, unit, ledger=None, work=None, *, run_id=None):
    from convert import convert

    if not unit or Path(unit).name != unit or unit.startswith("."):
        raise ValueError("unit must be one directory name")
    # Keep the registered mount spelling even when it aliases another NFS mount.
    parent = dataset.absolute() / "standard_v3"
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent / unit
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    stage = json.loads((work / "PROCESS_COMPLETE.json").read_bytes()) if work is not None else {}
    # Older staging receipts always required an independent QC ledger.
    checked = ledger is not None or (work is not None and stage.get("episode_qc") != "skipped")
    with tempfile.TemporaryDirectory(prefix=".build-", dir=parent) as tmp:
        out = Path(tmp) / unit
        if work is None:
            built = convert(manifest, out)
        else:
            from release import staged

            document = staged.manifest(work.resolve(), manifest, Path(tmp))
            from video_evidence import staged_evidence

            evidence = staged_evidence(work)
            built = convert(document, out, prepared=True, evidence=evidence)
            staged.handoff(work.resolve(), out, dest, qc=checked)
        result = inspect_unit(
            out, deep=True, layout=False, verified_native=built["verified_native"]
        )
        if not result["passed"]:
            raise ValueError(json.dumps(result["issues"], ensure_ascii=False))
        if checked:
            from release.training import audit_training

            copied = out / "episode-qc.jsonl"
            if ledger is not None:
                shutil.copyfile(ledger, copied)
            check = audit_training(out, copied)
            if not check["passed"]:
                raise ValueError(f"training mask mismatch: {list(check['issues'])[:5]}")
            with copied.open() as stream:
                for line in stream:
                    if Path(json.loads(line)["lerobot_path"]) != dest:
                        raise ValueError("QC lerobot_path must match the final registered path")
        receipt = out / "SUCCESS.json"
        record = json.loads(receipt.read_bytes())
        record["media_verification"] = result["readback"]["media_verification"]
        record.update(
            pipeline_revision=revision(),
            full_decode=True,
            training_ledger_checked=checked,
            episode_qc="checked" if checked else "skipped",
        )
        if run_id is not None:
            record.update(run_id=run_id, unit=unit)
        if work is not None:
            record["stage_pipeline"] = stage.get("pipeline")
        receipt.write_text(json.dumps(record, indent=2) + "\n")
        out.rename(dest)
    return dest
