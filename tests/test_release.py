import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import pyarrow.parquet as pq

from release.audit import inspect_unit
from release.version import bind
from pipeline import build

REPO = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    def test_two_episode_pipeline_and_independent_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src = base/"source/u"
            subprocess.run([sys.executable,str(REPO/"standard55_pipeline/examples/make_fixture.py"),str(src)],check=True)
            stage = [sys.executable,"-m","standard55_pipeline","--adapter","standard55_pipeline/adapters/example_npz.py",
                     "--source",str(src.parent),"--output",str(base/"work"),"--task","u","--jobs","1"]
            subprocess.run(stage,cwd=REPO,check=True)
            subprocess.run(stage,cwd=REPO,check=True)
            # Subset releases use compact local IDs; references must retain the original IDs.
            side = base/"work/u/standard_v3/meta/episodes.jsonl"
            mapped = [dict(json.loads(x), source_episode_id=source)
                      for x,source in zip(side.read_text().splitlines(), (323,344), strict=True)]
            side.write_text("".join(json.dumps(r)+"\n" for r in mapped))
            import media
            # No full scan or packet index construction is allowed for the shared native file.
            with (patch.object(media, "decode_output_axis", side_effect=AssertionError("extra full decode")),
                  patch.object(media, "packet_axis", side_effect=AssertionError("extra packet scan"))):
                root = build(REPO/"examples/npz-profile.json",base/"release","u",work=base/"work/u")
            self.assertEqual(json.loads((root/"SUCCESS.json").read_text())["media_verification"],
                             {"reused_decode": 1, "decoded_here": 0})
            out = subprocess.check_output([sys.executable,"pipeline.py","audit","--deep","--training",str(root)],cwd=REPO)
            result = json.loads(out)["results"][0]
            self.assertTrue(result["passed"],result)
            self.assertEqual(result["readback"]["media_verification"],
                             {"reused_decode": 0, "decoded_here": 1})
            for name in ("episodes.jsonl","unified_train_index.jsonl"):
                actual = [json.loads(l)["source_episode_id"] for l in (root/"meta"/name).read_text().splitlines()]
                self.assertEqual(actual,[323,344])
            self.assertEqual(result["readback"]["frames"],90)
            self.assertEqual(result["training"]["episodes"],2)
            records = [json.loads(l) for l in (root/"episode-qc.jsonl").read_text().splitlines()]
            self.assertIn("episode_mask_not_constant",records[1]["exclusion_reasons"])
            self.assertEqual([r["lerobot_path"] for r in records],[str(root)]*2)
            self.assertFalse((root/"meta/unified55.json").exists())
            table = pq.read_table(next((root/"data").rglob("*.parquet")))
            self.assertEqual(table["subtask_index"].to_pylist()[:10],[-1,-1]+[0]*7+[-1])
            self.assertEqual(table["subtask_index"].to_pylist()[45:],[-1]*45)
            with self.assertRaises(FileExistsError):
                build(REPO/"examples/npz-profile.json",base/"release","u",work=base/"work/u")
            stats = root/"meta/stats.json"
            original = stats.read_bytes()
            contents = json.loads(original)
            contents["state_unified"]["mean"][0] += 1
            stats.write_text(json.dumps(contents))
            self.assertFalse(inspect_unit(root,deep=True)["passed"])
            stats.write_bytes(original)
            (root/"meta/episodes.jsonl").unlink()
            self.assertIn("meta/episodes.jsonl",inspect_unit(root)["issues"])

    def test_different_revision_cannot_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            bind(Path(tmp),{"revision":"a"})
            bind(Path(tmp),{"revision":"a"})
            with self.assertRaisesRegex(ValueError,"changed"):
                bind(Path(tmp),{"revision":"b"})
