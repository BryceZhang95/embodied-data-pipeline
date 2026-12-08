import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import pipeline
from release import postprocess as post
from standard55_pipeline import check
from standard55_pipeline.adapters import example_npz, yam
from standard55_pipeline.engine import write_task


class PostprocessTests(unittest.TestCase):
    def test_both_datasets_require_the_legacy_global_receipt(self):
        with tempfile.TemporaryDirectory() as base:
            root = Path(base).resolve()
            for which, part in (("abc", "processing-v3/train--done"), ("yam", ".yam-parts/000")):
                p = root / part
                p.mkdir(parents=True)
                (p / "PROCESS_COMPLETE.json").write_text("{}")
                self.assertEqual(post.run(which, root)["status"], "waiting_for_legacy_completion")
            self.assertFalse((root / "postprocessed-v1").exists())

    def test_abc_duplicate_source_membership_fails_before_output(self):
        with tempfile.TemporaryDirectory() as base:
            root = Path(base).resolve()
            old = root / "processing-v3"
            manifests = root / "standard55-work" / post.ABC_REV / "units"
            manifests.mkdir(parents=True)
            counts = dict(episodes=1, episode_masks_checked=1, frames=3)
            src = "data/train/t/ep/episode.mcap"
            for name in ("one", "two"):
                meta = old / name / "standard_v3/meta"
                meta.mkdir(parents=True)
                for path in (
                    old / name / "episode-qc.jsonl",
                    meta / "unified_train_index.jsonl",
                    meta / "tasks.parquet",
                ):
                    path.touch()
                post.write_json(meta / "info.json", dict(total_episodes=1, total_frames=3))
                post.write_json(old / name / "PROCESS_COMPLETE.json", counts)
                post.write_json(manifests / name, dict(split="train", episodes=[src]))
            post.write_json(
                old / "PROCESS_COMPLETE.json", dict(revision=post.ABC_REV, policy="three_views_480p")
            )
            with (
                patch.object(post, "abc_inventory", return_value=({src}, {})),
                self.assertRaisesRegex(ValueError, "ambiguous"),
            ):
                post.run("abc", root)
            self.assertFalse((root / "postprocessed-v1").exists())

    def test_merged_yam_end_to_end_and_resume(self):
        with tempfile.TemporaryDirectory() as base:
            root = Path(base).resolve()
            fixture = root / "fixture"
            subprocess.run(
                [
                    sys.executable,
                    str(post.REPO / "standard55_pipeline/examples/make_fixture.py"),
                    str(fixture),
                ],
                check=True,
            )
            # Toy robot provides six left-arm joints, matching the YAM profile.
            for p in fixture.glob("*.npz"):
                with np.load(p) as f:
                    data = dict(f)
                for key in ("state", "action", "mask_state", "mask_action"):
                    data[key][:, 6] = 0
                np.savez(p, **data)
            task = example_npz.open_task(fixture)
            old = root / "processed/yam"
            old.mkdir(parents=True)
            features = task.info["features"]
            for role in ("left_wrist", "right_wrist"):
                features["observation.images." + role] = features["observation.images.head"]
            episodes = list(task.episodes)
            for e in episodes:
                e.views = [
                    replace(e.views[0], role=role) for role in ("head", "left_wrist", "right_wrist")
                ]
                e.annotations = check("task_text_verified", upstream_episode_text="example")
                e.language_record = {"action_config": []}
            task.episodes = episodes
            write_task(task, "yam", old, old, 1)
            rc = post.read(old / "PROCESS_COMPLETE.json")
            post.write_json(old / "PROCESS_COMPLETE.json", {**rc, "parts": 2, "source_frames": 90})
            ref = root / "hf_episodes.parquet"
            pq.write_table(
                pa.Table.from_pylist(
                    [dict(episode_index=i, tasks=["example"], length=45) for i in range(2)]
                ),
                ref,
            )
            with (
                patch.object(post, "YAM_REFERENCES", root),
                patch.object(yam, "UPSTREAM_SHA", hashlib.sha256(ref.read_bytes()).hexdigest()),
            ):
                self.assertEqual(post.run("yam", root, check_only=True)["status"], "ready")
                out = root / "postprocessed-v1"
                self.assertFalse(out.exists())
                self.assertEqual(post.run("yam", root)["status"], "complete")
                self.assertTrue((out / "POSTPROCESS_COMPLETE.json").is_file())
                unit = out / "standard_v3/yam"
                side = [json.loads(s) for s in (unit / "meta/episodes.jsonl").read_text().splitlines()]
                self.assertEqual([s["source_episode_id"] for s in side], [0, 1])
                self.assertTrue(all(s["action_config"] == [] for s in side))
                with patch.object(pipeline, "build", side_effect=AssertionError("duplicate build")):
                    self.assertEqual(post.run("yam", root)["status"], "complete")
                self.assertEqual(
                    post.read(out / "POSTPROCESS_REPORT.json")["results"]["yam"]["status"], "reused"
                )
                (unit / "meta/episodes.jsonl").unlink()
                self.assertEqual(post.run("yam", root)["status"], "incomplete")
                self.assertFalse((out / "POSTPROCESS_COMPLETE.json").exists())

    def test_rejected_abc_unit_has_episode_evidence_and_no_completion(self):
        with tempfile.TemporaryDirectory() as base:
            root = Path(base).resolve()
            unit = post.Unit(root / "bad", "val", dict(episodes=2, frames=100))
            good = post.Unit(root / "good", "train", dict(episodes=1, frames=10))
            checked = []

            def one(dataset, u, *args):
                checked.append(u.part.name)
                if u.part.name == "bad":
                    with patch.object(
                        post, "scan", return_value={"affected": 1, "by_episode": {1: "state.right"}}
                    ):
                        return process(dataset, u, *args)
                return {"status": "passed"}

            process = post.process_unit
            with (
                patch.object(
                    post, "plan", return_value=(dict(episodes=3, frames=110), [unit, good], ({}, {}))
                ),
                patch.object(post, "process_unit", side_effect=one),
            ):
                result = post.run("abc", root)
            self.assertEqual(result["status"], "incomplete")
            self.assertEqual(checked, ["bad", "good"])
            self.assertEqual(
                post.read(Path(result["report"]))["results"]["bad"]["by_episode"], {"1": "state.right"}
            )
            self.assertFalse((root / "postprocessed-v1/POSTPROCESS_COMPLETE.json").exists())
