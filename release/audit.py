"""Inspect a unit without modifying it. Quick inventory and complete format validation share the same rules."""
import json
from pathlib import Path

# Keys and paths are from Unified55 v2; see format/README.md sections 2, 3 and 6.
FILES = ("info.json", "episodes.jsonl", "tasks.parquet", "subtasks.parquet", "stats.json")
CUSTOM = ("standard_format_version", "data_kind", "profile_id", "source", "state_fields", "action", "frames", "time_axis")
VECTORS = ("state_unified", "action_unified", "mask_state", "mask_action", "reliability")
SCALARS = ("frame_index", "episode_index", "index", "task_index", "timestamp", "subtask_index",
           "mask_language", "qc_sample_valid", "source_timestamp", "mask_source_timestamp",
           "source_dt", "mask_source_dt", "action_dt", "mask_action_dt")


def inspect_unit(root, *, deep=False, layout=True, verified_native=None):
    root = Path(root)
    errors = {}
    result = {"path": str(root), "scope": "full" if deep else "metadata", "issues": errors}
    if layout and root.parent.name != "standard_v3":
        errors["layout"] = "expected standard_v3/<unit>"
    try:
        meta = root / "meta"
        for name in FILES:
            if not (meta / name).is_file():
                errors["meta/" + name] = "missing"
        if not any((meta / "episodes").glob("chunk-*/file-*.parquet")):
            errors["episode_index"] = "missing official episode Parquet"
        if not any((root / "data").glob("chunk-*/file-*.parquet")):
            errors["data"] = "missing data shards"
        if (meta / "info.json").is_file():
            info = json.loads((meta / "info.json").read_bytes())
            result["episodes"] = info["total_episodes"]
            if info.get("codebase_version") != "v3.0":
                errors["v3"] = "expected v3.0"
            if type(info["total_episodes"]) is not int or info["total_episodes"] <= 0 or info["total_frames"] <= 0:
                errors["counts"] = "invalid episode/frame count"
            features = info["features"]
            for name in SCALARS + VECTORS:
                if name not in features:
                    errors["features." + name] = "missing"
                elif name in VECTORS and (features[name].get("shape"), features[name].get("dtype")) != ([55], "float32"):
                    errors["features." + name] = "expected float32[55]"
            custom = info.get("custom", {})
            for key in CUSTOM:
                if key not in custom:
                    errors["custom." + key] = "missing"
            if "standard_format_version" in custom and custom["standard_format_version"] != "2.0":
                errors["custom.standard_format_version"] = "expected 2.0"
            if any(f.get("dtype") == "video" for f in features.values()) and not (meta / "video_timing/episodes.parquet").is_file():
                errors["meta/video_timing"] = "missing episode-camera PTS index"
            fields = list(custom.get("state_fields", [])) + list(custom.get("action", {}).get("fields", []))
            for field in fields:
                slot = field["slot"]
                required = ["source","owner","provenance","quantity","unit"]
                if slot.endswith("_arm_joint"):
                    required.append("component_names")
                if slot.endswith("_eef"):
                    required += ["frame","reference_point"]
                    # XYZ-only source mappings need no rotation representation.
                    if field.get("components") != [0,1,2]:
                        required.append("quaternion_order")
                missing = [k for k in required if not field.get(k)]
                if missing:
                    errors["mapping." + slot] = sorted(set(missing + errors.get("mapping." + slot, [])))
        if deep:
            from validate import validate
            verification = validate(root, decode=True, samples=8, verified_native=verified_native)
            result["readback"] = verification
            if verification["passed"]:
                from release.deep import check_metadata
                check_metadata(root)
            if not verification["passed"]:
                errors["readback"] = verification["errors"]
            # A release must remain readable after its staging/source directories go away.
            for directory in ("data","videos","meta"):
                for p in (root/directory).rglob("*"):
                    if p.is_symlink() and not p.resolve(strict=True).is_relative_to(root.resolve()):
                        errors["external_link"] = str(p.relative_to(root))
                        break
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        errors["unreadable"] = str(exc)
    result["passed"] = not errors
    return result
