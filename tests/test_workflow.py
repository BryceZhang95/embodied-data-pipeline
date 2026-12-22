"""The user-facing adapter route must work without the legacy two-command handoff."""

from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch

import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
ADAPTER = REPO / "standard55_pipeline/adapters/example_npz.py"


@contextmanager
def serve(root):
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=root)
    )
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def run_inline(tasks, worker, jobs, errors):
    """Use the same task implementation in-process while injecting local failures."""
    for task in tasks:
        worker(task)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.out = self.root / "out"
        self.unit = self.out / "standard_v3/u"
        subprocess.run(
            [
                sys.executable,
                str(REPO / "standard55_pipeline/examples/make_fixture.py"),
                str(self.source / "u"),
            ],
            check=True,
        )

    def cli(self, *flags, ok=True, adapter=ADAPTER):
        args = [sys.executable, "pipeline.py", "run", "--adapter", adapter, "--dataset", self.out]
        run = subprocess.run([*args, *flags], cwd=REPO, capture_output=True, text=True)
        self.assertEqual(run.returncode == 0, ok, run.stdout + run.stderr)
        return run

    def test_conversion_alone_is_readable_and_not_training_approval(self):
        self.cli("--source", self.source)
        receipt = json.loads((self.unit / "SUCCESS.json").read_bytes())
        self.assertEqual(receipt["episode_qc"], "skipped")
        self.assertFalse(receipt["training_ledger_checked"])
        self.assertFalse((self.unit / "episode-qc.jsonl").exists())
        self.assertFalse((self.unit / "meta/unified_train_index.jsonl").exists())
        self.assertEqual(receipt["media_verification"], {"reused_decode": 1, "decoded_here": 0})
        # Index -1 points to the final blank sentinel, not the last real subtask.
        words = pq.read_table(self.unit / "meta/subtasks.parquet")["subtask"].to_pylist()
        self.assertEqual(words, ["reach", ""])
        actions = pq.read_table(next((self.unit / "data").rglob("*.parquet")))
        self.assertEqual(len(actions), 90)
        self.assertEqual(actions["subtask_index"].to_pylist()[45:], [-1] * 45)
        before = (self.unit / "SUCCESS.json").stat().st_mtime_ns
        self.cli("--source", self.source)
        self.cli("--source", self.source, "--qc", ok=False)
        self.assertEqual(before, (self.unit / "SUCCESS.json").stat().st_mtime_ns)

    def test_remote_download_with_qc_and_one_decode(self):
        with serve(self.source) as remote:
            self.cli("--remote", remote, "--task", "u", "--qc")
        receipt = json.loads((self.unit / "SUCCESS.json").read_bytes())
        self.assertTrue(receipt["training_ledger_checked"])
        self.assertEqual(receipt["episode_qc"], "checked")
        self.assertEqual(receipt["media_verification"]["decoded_here"], 0)
        ledger = [json.loads(l) for l in (self.unit / "episode-qc.jsonl").read_text().splitlines()]
        self.assertEqual([e["episode_index"] for e in ledger], [0, 1])
        self.assertIn("episode_mask_not_constant", ledger[1]["exclusion_reasons"])
        self.assertEqual(
            len((self.unit / "meta/unified_train_index.jsonl").read_text().splitlines()), 2
        )
        self.assertFalse(any(p.is_symlink() for p in self.unit.rglob("*")))
        self.assertFalse(list(self.out.rglob("*.npz")))

    def test_failed_download_retries_without_a_false_receipt(self):
        src = self.source / "u/1.npz"
        data = src.read_bytes()
        src.unlink()
        with serve(self.source) as remote:
            self.cli("--remote", remote, "--task", "u", ok=False)
            self.assertFalse(self.unit.exists())
            src.write_bytes(data)
            self.cli("--remote", remote, "--task", "u")
        self.assertTrue((self.unit / "SUCCESS.json").is_file())

    def test_no_escape_or_silent_overwrite(self):
        self.cli("--source", self.source, "--task", "../source", ok=False)
        self.unit.mkdir(parents=True)
        self.cli("--source", self.source, "--task", "u", ok=False)
        self.assertFalse((self.unit / "SUCCESS.json").exists())

    def test_unowned_download_is_not_reused_or_deleted(self):
        old = self.out / ".pipeline/downloads/u"
        shutil.copytree(self.source / "u", old)
        with serve(self.source) as remote:
            self.cli("--remote", remote, "--task", "u", ok=False)
        self.assertTrue((old / "head.mp4").is_file())
        self.assertFalse(self.unit.exists())

    def test_parallel_tasks_recover_only_the_failed_one(self):
        second = self.source / "v"
        shutil.copytree(self.source / "u", second)
        (second / "1.npz").unlink()
        self.cli("--source", self.source, "--jobs", "2", ok=False)
        receipt = self.unit / "SUCCESS.json"
        modified = receipt.stat().st_mtime_ns
        error = self.out / ".pipeline/errors/v.json"
        self.assertTrue(error.is_file())
        shutil.copyfile(self.source / "u/1.npz", second / "1.npz")
        self.cli("--source", self.source)
        self.assertTrue((self.unit.parent / "v/SUCCESS.json").is_file())
        self.assertFalse(error.exists())
        self.assertEqual(receipt.stat().st_mtime_ns, modified)

    def test_upload_failure_keeps_local_unit_and_skips_reconversion(self):
        from standard55_pipeline import workflow

        # Execute the exact task in-process so both OBS calls are intercepted.

        args = dict(
            adapter=ADAPTER, dataset=self.out, source=self.source, publish="obs:test/fixture"
        )
        with patch.object(workflow, "schedule", run_inline):
            with (
                patch("standard55_pipeline.engine.assess", side_effect=AssertionError),
                patch("standard55_pipeline.engine.replay_masks", side_effect=AssertionError),
                patch.object(workflow.obs, "upload_verified", side_effect=OSError("offline")),
            ):
                with self.assertRaisesRegex(OSError, "offline"):
                    workflow.run(**args)
            self.assertTrue((self.unit / "SUCCESS.json").is_file())
            with (
                patch.object(workflow, "process_task", side_effect=AssertionError),
                patch.object(workflow.obs, "publish") as resume,
            ):
                workflow.run(**args)
                resume.assert_called_once_with(self.unit, args["publish"])

    def test_remote_mismatch_never_gets_a_ready_marker(self):
        from handoff.obs import publish

        calls = []

        def rclone(cmd, *args):
            calls.append(cmd)
            return ""

        with (
            patch.object(publish, "rclone", rclone),
            patch.object(publish, "inventory", side_effect=[{"video.mp4": 42}, {"video.mp4": 14}]),
        ):
            with self.assertRaisesRegex(ValueError, "paths/lengths differ"):
                publish.upload_verified(self.unit, "obs:test/fixture")
        self.assertIn("copy", calls)
        self.assertNotIn("copyto", calls)

    def test_failed_install_reuses_download_and_completed_stage_offline(self):
        from standard55_pipeline import workflow

        with patch.object(workflow, "schedule", run_inline):
            with serve(self.source) as remote:
                args = dict(adapter=ADAPTER, dataset=self.out, remote=remote, tasks=["u"], qc=True)
                with patch.object(workflow, "build", side_effect=OSError("write failed")):
                    with self.assertRaisesRegex(OSError, "write failed"):
                        workflow.run(**args)
            self.assertFalse(self.unit.exists())
            self.assertTrue((self.out / ".pipeline/stage/u/PROCESS_COMPLETE.json").exists())
            # Source server is gone. Even one extra decode or adapter pass must fail this test.
            with (
                patch("standard55_pipeline.engine.write_task", side_effect=AssertionError),
                patch("standard55_pipeline.engine.decode", side_effect=AssertionError),
            ):
                workflow.run(**args)
        self.assertTrue((self.unit / "SUCCESS.json").is_file())
        self.assertFalse((self.out / ".pipeline/downloads/u").exists())
        self.assertFalse((self.out / ".pipeline/stage/u").exists())

    def test_raw_joint_successor_and_native_gripper(self):
        import numpy as np

        self.cli("--source", self.source, "--qc", adapter=ADAPTER.with_name("example_raw.py"))
        table = pq.read_table(next((self.unit / "data").rglob("*.parquet")))
        self.assertEqual(len(table), 88)
        s, a, ms, ma = (
            np.asarray(table[k].to_pylist())
            for k in ("state_unified", "action_unified", "mask_state", "mask_action")
        )
        np.testing.assert_array_equal(ms, ma)
        self.assertEqual(np.flatnonzero(ms[0]).tolist(), [0, 1, 2, 3, 4, 5, 28])
        np.testing.assert_allclose(a[:43, 0], s[1:44, 0], atol=1e-6)
        np.testing.assert_allclose(a[:44, 0], np.sin(np.arange(1, 45) / 30), atol=1e-6)
        np.testing.assert_allclose(s[:44, 28], np.arange(44) / 44, atol=1e-6)
        np.testing.assert_allclose(a[:44, 28], s[:44, 28], atol=1e-6)
        rows = [json.loads(l) for l in (self.unit / "episode-qc.jsonl").read_text().splitlines()]
        self.assertTrue(
            all(r["is_trainable"] for r in rows), [r["exclusion_reasons"] for r in rows]
        )
