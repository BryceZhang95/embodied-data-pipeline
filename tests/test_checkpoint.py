import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.check_gripper_range import scan
from scripts.recover_checkpoint import map_views
from standard55_pipeline.tables import frame_table


class CheckpointTests(unittest.TestCase):
    def test_gripper_preflight_only_counts_active_slots(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shard = root / "standard_v3/data/chunk-000/file-000.parquet"
            shard.parent.mkdir(parents=True)
            state = np.zeros((2, 55), dtype="float32")
            state[:, 29] = 1.00018
            mask = np.zeros_like(state)
            mask[1, 29] = 1
            table = frame_table(5, np.arange(2), state, np.zeros_like(state), mask, mask)
            pq.write_table(table, shard)
            (root / "PROCESS_COMPLETE.json").write_text(json.dumps(dict(episodes=1, frames=2)))
            self.assertEqual(
                scan(root)["by_episode"], {5: {"state.right": {"first_frame": 1, "count": 1}}}
            )
            (root / "PROCESS_COMPLETE.json").write_text(json.dumps(dict(episodes=2, frames=2)))
            with self.assertRaisesRegex(ValueError, "coverage"):
                scan(root)

    def test_yam_job_keeps_global_ids_and_checks_membership(self):
        from standard55_pipeline.adapters import yam

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            src = base / "source/yam"
            meta = src / "meta"
            (meta / "episodes/chunk-000").mkdir(parents=True)
            (base / "receipts").mkdir()
            (base / "receipts/objects.json").write_text("{}")
            features = {
                k: {}
                for k in [
                    *yam.UNIFIED,
                    "task_index",
                    *["observation.images." + cam for cam in yam.CAMERAS],
                ]
            }
            (meta / "info.json").write_text(
                json.dumps(dict(total_episodes=2, total_frames=6, features=features))
            )
            pq.write_table(pa.table({"task": ["test"], "task_index": [0]}), meta / "tasks.parquet")
            rows = []
            for i in (0, 1):
                row = dict(
                    episode_index=i,
                    length=3,
                    tasks=["test"],
                    dataset_from_index=3 * i,
                    dataset_to_index=3 * i + 3,
                )
                row.update({"data/chunk_index": 0, "data/file_index": i})
                for cam in yam.CAMERAS:
                    prefix = "videos/observation.images." + cam + "/"
                    row.update(
                        {
                            prefix + k: v
                            for k, v in dict(
                                chunk_index=0, file_index=i, from_timestamp=0, to_timestamp=0.1
                            ).items()
                        }
                    )
                rows.append(row)
            ref = meta / "episodes/chunk-000/file-000.parquet"
            pq.write_table(pa.Table.from_pylist(rows), ref)
            digest = hashlib.sha256(ref.read_bytes()).hexdigest()
            job = base / "001"
            job.write_text(
                json.dumps(
                    dict(
                        kind="yam_v0_data_shard",
                        source="source/yam",
                        data_chunk_index=0,
                        data_file_index=1,
                    )
                )
            )
            with patch.multiple(
                yam, MODEL=ref, MODEL_SHA=digest, UPSTREAM=ref, UPSTREAM_SHA=digest
            ):
                plan = yam.open_task(job)
                self.assertEqual(plan.lengths, {1: 3})
                self.assertEqual(plan.info["total_frames"], 3)
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    yam.open_task(job, {0})

    def test_checkpoint_with_missing_camera_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "camera slots"):
            map_views(None, None, None, {"episode_index": 323}, None, {"views": []}, {}, {}, None)
