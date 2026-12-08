from concurrent.futures import ThreadPoolExecutor
import json
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pipeline import build
from standard55_pipeline import engine
from standard55_pipeline.adapters import example_npz
from format.tools.video_evidence import staged_evidence

REPO = Path(__file__).resolve().parents[1]


class VideoEvidenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.src = self.base / "source"
        subprocess.run([sys.executable, str(REPO/"standard55_pipeline/examples/make_fixture.py"),
                        str(self.src)], check=True)
        self.stage = self.base / "stage"

    def stage_unit(self, stage):
        engine.write_task(example_npz.open_task(self.src), "task", stage, stage, 1,
                          video_cache=self.base / "cache")

    def test_interrupted_stage_reuses_completed_decode(self):
        with patch.object(engine, "replay_masks", side_effect=RuntimeError("test interruption")):
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                self.stage_unit(self.stage)
        self.assertFalse((self.stage / "PROCESS_COMPLETE.json").exists())
        retry = self.base / "retry"
        with patch.object(engine, "decode", side_effect=AssertionError("decoded twice")):
            self.stage_unit(retry)
        evidence = staged_evidence(retry)
        self.assertEqual(len(evidence), 1)
        self.assertEqual(next(iter(evidence.values()))["frames"], 90)

    def test_workers_share_one_decode_for_identical_content(self):
        source = self.src / "head.mp4"
        duplicate = self.base / "second.mp4"
        shutil.copyfile(source, duplicate)
        for name in ("one", "two"):
            (self.base/name).mkdir()
        with (patch.object(engine, "decode", wraps=engine.decode) as counted,
              ThreadPoolExecutor(max_workers=2) as workers):
            futures = [workers.submit(engine.measure, path, None, self.base/name,
                                      self.base/"cache", counted)
                       for path, name in [(source, "one"), (duplicate, "two")]]
            first, second = (future.result()[1] for future in futures)
        self.assertEqual(counted.call_count, 1)
        self.assertEqual(first["pts_sha256"], second["pts_sha256"])
        self.assertNotEqual(first["source"], second["source"])

    def test_rejects_changed_stage_axis_and_changed_media(self):
        self.stage_unit(self.stage)
        entry = next(iter(staged_evidence(self.stage).values()))
        path = entry["axis"]
        original = path.read_bytes()
        axis = np.load(path)
        axis[12] += 0.001
        np.save(path, axis)
        with self.assertRaisesRegex(ValueError, "PTS evidence"):
            staged_evidence(self.stage)
        path.write_bytes(original)
        with (self.src / "head.mp4").open("ab") as stream:
            stream.write(b"modified after QC")
        with self.assertRaisesRegex(ValueError, "differs from decode evidence"):
            build(REPO/"examples/npz-profile.json", self.base/"release", "task", work=self.stage)
        self.assertFalse((self.base/"release/standard_v3/task").exists())

    def test_rejects_shifted_qc_interval(self):
        self.stage_unit(self.stage)
        index = self.stage / "standard_v3/meta/unified_train_index.jsonl"
        rows = [json.loads(line) for line in index.read_text().splitlines()]
        rows[1]["views"][0]["frame_offset"] -= 1
        index.write_text("".join(json.dumps(r)+"\n" for r in rows))
        with self.assertRaisesRegex(ValueError, "changed head video or frame interval"):
            build(REPO/"examples/npz-profile.json", self.base/"release", "task", work=self.stage)
