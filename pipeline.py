"""Team entry point. Build from an adapter manifest, or audit existing LeRobot units read-only."""
import argparse
import json
import shutil
from pathlib import Path
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "format/tools"))
from release.audit import inspect_unit


from release.version import revision


def build(manifest, dataset, unit, ledger=None, work=None):
    from convert import convert
    if not unit or Path(unit).name != unit or unit.startswith("."):
        raise ValueError("unit must be one directory name")
    # Keep the registered mount spelling even when it aliases another NFS mount.
    parent = dataset.absolute() / "standard_v3"
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent / unit
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(prefix=".build-", dir=parent) as tmp:
        out = Path(tmp)/unit
        if work is None:
            built = convert(manifest, out)
        else:
            from release import staged
            document = staged.manifest(work.resolve(), manifest, Path(tmp))
            from video_evidence import staged_evidence
            evidence = staged_evidence(work)
            built = convert(document, out, prepared=True, evidence=evidence)
            staged.handoff(work.resolve(), out, dest)
        result = inspect_unit(out, deep=True, layout=False, verified_native=built["verified_native"])
        if not result["passed"]:
            raise ValueError(json.dumps(result["issues"], ensure_ascii=False))
        if ledger is not None or work is not None:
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
        receipt = out/"SUCCESS.json"
        record = json.loads(receipt.read_bytes())
        record["media_verification"] = result["readback"]["media_verification"]
        record.update(pipeline_revision=revision(), full_decode=True, training_ledger_checked=ledger is not None or work is not None)
        if work is not None:
            record["stage_pipeline"] = json.loads((work/"PROCESS_COMPLETE.json").read_bytes()).get("pipeline")
        receipt.write_text(json.dumps(record, indent=2) + "\n")
        out.rename(dest)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    b = cmds.add_parser("build", help="build and qualify one new standard_v3/<unit>")
    b.add_argument("manifest",type=Path)
    b.add_argument("dataset",type=Path)
    b.add_argument("unit")
    b.add_argument("--ledger", type=Path, help="frozen per-episode training QC for the destination unit")
    f = cmds.add_parser("finalize", help="publish staged adapter output, preserving actions, masks, splits and labels")
    f.add_argument("work", type=Path)
    f.add_argument("profile", type=Path)
    f.add_argument("dataset", type=Path)
    f.add_argument("unit")
    post = cmds.add_parser("postprocess", help="postprocess a completed ABC or YAM legacy dataset")
    post.add_argument("dataset", choices=("abc","yam"))
    post.add_argument("--root", type=Path, help="legacy dataset root; defaults to the production mount")
    post.add_argument("--output", type=Path, help="separate candidate directory (default: ROOT/postprocessed-v1)")
    post.add_argument("--check-only", action="store_true", help="validate the completion inventory without writing")
    a = cmds.add_parser("audit", help="read-only audit; stdout is JSON, exit 1 if gaps found")
    a.add_argument("path",type=Path)
    a.add_argument("--all", action="store_true", help="path is standard_v3; inspect all unit directories")
    a.add_argument("--deep", action="store_true", help="scan physical rows, labels, masks, PTS and decode all video")
    a.add_argument("--training", action="store_true", help="also read QC ledger and physical training masks")
    a.add_argument("--ledger", type=Path, help="external per-unit QC JSONL for --training; single unit only")
    a.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.command == "postprocess":
        from release.postprocess import run
        try:
            result = run(args.dataset, args.root, args.output, args.check_only)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            result = {"status":"error","reason":str(exc)}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if result["status"] == "waiting_for_legacy_completion":
            return 2
        return int(result["status"] not in ("ready","complete"))
    if args.command == "finalize":
        print(build(args.profile, args.dataset, args.unit, work=args.work))
        return 0
    if args.command == "build":
        print(build(args.manifest,args.dataset,args.unit,args.ledger))
        return 0
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.ledger and (not args.training or args.all):
        parser.error("--ledger requires --training and one unit")
    roots = sorted(p for p in args.path.iterdir() if p.is_dir() and not p.name.startswith(".")) if args.all else [args.path]
    if not roots:
        parser.error("no units found")
    def audit(path):
        row = inspect_unit(path, deep=args.deep)
        if args.training:
            from release.training import audit_training
            try:
                checks = audit_training(path,args.ledger or path/"episode-qc.jsonl")
                row["training"] = checks
                if not checks["passed"]:
                    row["issues"]["training"] = "see per-episode mask issues"
            except (ValueError, OSError, KeyError, TypeError) as err:
                row["issues"]["training"] = str(err)
            row["passed"] = not row["issues"]
        return row
    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(audit, roots))
    print(json.dumps(dict(pipeline_revision=revision(), units=len(rows), passed=sum(r["passed"] for r in rows),
                          results=rows), ensure_ascii=False, indent=2))
    return int(any(not r["passed"] for r in rows))

if __name__ == "__main__":
    raise SystemExit(main())
