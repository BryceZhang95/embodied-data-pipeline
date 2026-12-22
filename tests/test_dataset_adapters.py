"""Small fixtures exercise policy boundaries without mounting any dataset."""

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa

from format.tools.common import Stats
from standard55_pipeline import Episode, Task
from standard55_pipeline.adapters import abc, gm100, intern_motion, robocoin
from standard55_pipeline.adapters import robocoin_mapping as rc
from standard55_pipeline.quality import assess
from standard55_pipeline.selection import episode_ids, open_selected
from standard55_pipeline.tables import frame_table
from standard55_pipeline.workflow import run


def table(key, n=40):
    x = np.zeros((n, 55))
    mask = np.zeros_like(x)
    mask[:, 0] = 1
    return frame_table(key, np.arange(n) / 30, x, x, mask, mask)


class SamplingTests(unittest.TestCase):
    def test_never_launder_a_full_run_as_a_sample(self):
        for s in ("", "1,1", "0,-1", "a", "0,"):
            with self.assertRaises(ValueError):
                episode_ids(s)
        self.assertEqual(episode_ids("4, 0"), (0, 4))
        with self.assertRaisesRegex(ValueError, "refusing a full run"):
            open_selected(SimpleNamespace(open_task=lambda path: self.fail()), Path("."), (0,))
        with self.assertRaisesRegex(ValueError, "cannot be published"):
            run(
                adapter="gm100",
                source=".",
                dataset="./invalid",
                tasks=["a"],
                episodes="0",
                publish="obs://invalid",
            )

    def test_preserve_sparse_source_identity(self):
        def selected(path, subset):
            self.assertEqual(subset, {3, 17})
            rows = (
                Episode({"episode_index": i}, table(i), table(i), [], "native")
                for i in sorted(subset)
            )
            return Task({}, pa.table({}), {3: 40, 17: 40}, None, rows)

        task = open_selected(SimpleNamespace(open_task=selected), Path("."), (3, 17))
        self.assertEqual(task.lengths, {0: 40, 1: 40})
        for k, e in enumerate(task.episodes):
            self.assertEqual(e.metadata["source_episode_id"], (3, 17)[k])
            self.assertEqual(e.published["episode_index"].to_pylist(), [k] * 40)

    def test_only_contiguous_window_can_recover_mask_variation(self):
        t = table(0)
        mask = np.asarray(t["mask_state"].to_pylist())
        mask[0, 1] = 1
        x = np.zeros_like(mask)
        raw = frame_table(0, np.arange(len(x)) / 30, x, x, mask, mask)
        ep = Episode(
            dict(episode_index=0), raw, raw, [], "native", training_window=(2, 35), split="train"
        )
        self.assertFalse(assess(ep, {"fps": 30}, {}, Path("."))[0]["is_trainable"])
        ep.masks_in_window = True
        rec, idx = assess(ep, {"fps": 30}, {}, Path("."))
        self.assertTrue(rec["is_trainable"])
        self.assertEqual(idx["window"], [2, 35])
        ep.reasons = ("subtask_needs_review",)
        rec, idx = assess(ep, {"fps": 30}, {}, Path("."))
        self.assertFalse(rec["is_trainable"])
        self.assertEqual(idx["window"], [0, 0])
        self.assertEqual(idx["anchors"], 0)


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.pose = np.zeros((60, 7))
        self.pose[:, 6] = 1
        self.grip = np.zeros(60)
        self.joint = np.zeros((60, 7))
        self.arms = {"left": (self.pose, self.grip, self.joint)}

    def test_warning_not_veto(self):
        self.joint[25:, 0] = np.pi / 2
        details, why = intern_motion.classify(self.arms, 0, 60, {})
        self.assertTrue(details["joint_warning"])
        self.assertEqual(why, [])
        self.grip[10:39:2] = 0.006
        details, why = intern_motion.classify(self.arms, 0, 60, {})
        self.assertTrue(details["gripper_warning"])
        self.assertEqual(why, [])

    def test_discontinuity_scope_and_review(self):
        self.pose[23:, 0] = 0.013
        details, reasons = intern_motion.classify(self.arms, 5, 60, {})
        self.assertIn("jump", details["v7_hits"])
        self.assertEqual(details["events"]["jump"]["frame"], 23)
        self.assertTrue(reasons)
        self.assertFalse(intern_motion.classify(self.arms, 5, 60, {"review": "retain"})[1])
        self.assertFalse(intern_motion.classify(self.arms, 24, 60, {})[1])
        self.pose[23:, 0] = 0.13
        self.assertTrue(intern_motion.classify(self.arms, 24, 60, {})[1])

    def test_severe_grip_and_reviewed_exclusion(self):
        self.grip[6:22:2] = 0.9
        details, reasons = intern_motion.classify(self.arms, 0, 60, {})
        self.assertIn("grip_cycles", details["initial_flags"]["left"])
        self.assertTrue(reasons)
        self.grip[:] = 0
        self.assertTrue(intern_motion.classify(self.arms, 0, 60, {"review": "exclude"})[1])


class MappingTests(unittest.TestCase):
    def test_secondary_track_requires_same_revision_and_excludes_holds(self):
        item = dict(
            source_repo="RoboCOIN/sample",
            source_revision="v1",
            source_episode_id=0,
            num_frames=40,
            frame_interval="[start,end)",
            segments=[dict(start_frame=2, end_frame=38, action_text="pick")],
        )
        catalog = {"current": {"0": item}, "holds": {}}
        with self.assertRaisesRegex(ValueError, "revision"):
            robocoin.secondary_track(catalog, "sample", "v2", 0, 40)
        status, tracks = robocoin.secondary_track(catalog, "sample", "v1", 0, 40)
        self.assertEqual(status, "verified")
        self.assertEqual(tracks["roboatom"]["action_config"], item["segments"])
        catalog["holds"]["0"] = True
        self.assertEqual(robocoin.secondary_track(catalog, "sample", "v1", 0, 40), ("held", {}))

    def test_constant_finger_statistics_are_independent_of_batches(self):
        x = np.full((5719, 2), np.float32(1.7453293))
        x[:, 1] = np.arange(len(x)) % 9
        mask = np.ones_like(x, bool)
        mask[0:1302, 1] = False
        for parts in (1, 2, 7):
            v = Stats()
            for chunk in np.array_split(np.arange(len(x)), parts):
                v.add("s", x[chunk], mask[chunk])
            report = v.export()["s"]
            self.assertEqual(report["std"][0], 0)
            self.assertEqual(report["count"], [len(x), len(x) - 1302])
            self.assertAlmostEqual(report["std"][1], np.std(x[1302:, 1].astype(float)))

    def test_abc_does_not_bridge_gaps_or_share_an_origin(self):
        self.assertEqual(abc.longest(np.array([True, True, False, True, True, True]), 0, 6), (3, 6))
        self.assertEqual(abc.longest(np.zeros(8, bool), 1, 4), (1, 1))
        q = np.array([[0.0] * 6, [0.1] * 6])
        for side in ("left", "right"):
            poses = abc.pose(side, q)
            np.testing.assert_allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=1e-6)
            self.assertTrue((poses[:, 6] >= 0).all())

    def test_quarantine_is_not_an_empty_success(self):
        t = table(0)
        ep = Episode({"episode_index": 0}, t, t, [], "unavailable", split="train")
        with self.assertRaisesRegex(ValueError, "empty action mask"):
            assess(ep, {"fps": 30}, {}, Path("."))

    def test_gm_feedback_needs_both_neighbors_and_command(self):
        s = np.ones((10, 55))
        a = s.copy()
        s[5, 0] = 0
        self.assertTrue(gm100.dropped_joint(s, a, 0, 10))
        a[5, 0] = 0
        self.assertFalse(gm100.dropped_joint(s, a, 0, 10))
        self.assertFalse(gm100.dropped_joint(s, a, 5, 10))

    def test_g1_dropout_requires_open_motion_on_both_sides_of_the_event(self):
        state = np.full((12, 2), 35.0)
        command = np.zeros_like(state)
        state[3:5, 1] = 120
        self.assertEqual(
            gm100.grip_transients(state, command, [35, 35], (0, 12)), [["right", 3, 5]]
        )
        self.assertFalse(gm100.grip_transients(state, command, [35, 35], (5, 12)))
        command[2, 1] = 0.6
        self.assertFalse(gm100.grip_transients(state, command, [35, 35], (0, 12)))

    def test_gm_actuators(self):
        for name, opened in [("AgileX", 0.1), ("GalaxeaR1Pro", 100)]:
            values = gm100.gripper(np.array([0.0, opened]), name, "state", [])
            np.testing.assert_array_equal(values, [0, 1])
        np.testing.assert_array_equal(
            gm100.gripper(np.array([0.0, 1.0]), "AgiBotG1", "action", []), [1, 0]
        )
        self.assertIsNone(gm100.mode(18))

    def test_robocoin_scale_evidence_and_language(self):
        t = pa.table(
            {
                "gripper_open_scale_state": [[1.0], [0.5], [0.0]],
                "subtask_annotation": [[0], [1, 2], [1, 2]],
            }
        )
        v = np.zeros((3, 55))
        v[:, 28] = [0, 0.5, 1]
        mask = np.ones_like(v, bool)
        proof = rc.gripper(
            t,
            v,
            mask,
            "state",
            {"gripper_open_scale_state": {"names": ["left_gripper_open_scale"]}},
        )
        self.assertEqual(proof[0], "raw_scale_disagreement")
        self.assertFalse(mask[:, 28].any())
        self.assertEqual(
            robocoin.segments(t, {0: "null", 1: "pick", 2: "cup"}),
            [dict(start_frame=1, end_frame=3, action_text="pick cup", skill=None)],
        )

    def test_unverified_euler_has_no_rotation(self):
        keys = ["left_eef_" + part + axis for part in ("pos_", "ori_") for axis in "xyz"]
        features = {"eef_sim_pose_state": {"names": keys}}
        spec = {
            "state_fields": [
                dict(
                    source="eef_sim_pose_state",
                    slot="left_eef",
                    indices=[0, 1, 2],
                    components=[0, 1, 2],
                )
            ]
        }
        t = pa.table({"eef_sim_pose_state": [[1.0, 2.0, 3.0, 0.0, 0.0, np.pi]]})
        x = np.zeros((1, 55))
        m = np.zeros_like(x, bool)
        rc.pose(t, {"features": features}, spec, "state", x, m, {"action": ["left"]})
        self.assertTrue(m[0, 14:17].all())
        self.assertFalse(m[0, 17:21].any())
        rc.pose(t, {"features": features}, spec, "state", x, m, {"state": ["left"]})
        np.testing.assert_allclose(x[0, 17:21], [0, 0, 1, 0], atol=1e-10)
