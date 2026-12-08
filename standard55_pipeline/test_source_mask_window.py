"""Regression tests for the acquisition-overlap source mask gate."""
from pathlib import Path
import unittest

import numpy as np
from standard55_pipeline import Episode
from standard55_pipeline.quality import apply_gate, assess, check_episode_masks
from standard55_pipeline.tables import frame_table, standard_info


class SourceMaskWindowTests(unittest.TestCase):
    def episode(self, source_change=(), published_change=(), window=(2, 8), reasons=(), derived=False):
        def table(n, changes):
            mask = np.zeros((n, 55), dtype=np.float32)
            mask[:, 0] = 1
            action_mask = mask.copy()
            for i, value in changes:
                action_mask[i, 0] = value
            x = np.zeros_like(mask)
            return frame_table(0, np.arange(n) / 30, x, x, mask, action_mask)
        raw = table(10, source_change)
        data = table(5 if derived else 6, published_change)
        ep = Episode({"episode_index": 0}, raw, data, [], "native", split="train",
                     source_start=2, source_mask_window=window, reasons=reasons,
                     next_slots=(0,) if derived else ())
        rec, _ = assess(ep, standard_info(30, {0: 10}, {}, []), {}, Path("/example"))
        integrity = rec["qc_results"]["integrity"]
        sm, am = (np.asarray(data[k].to_pylist()) for k in ("mask_state", "mask_action"))
        apply_gate(rec, integrity, check_episode_masks(sm, am))
        return rec, integrity["result"].get("source_mask_gate")

    def test_trimmed_head_tail_and_first_retained_frame(self):
        rec, gate = self.episode([(0, 0), (1, 0), (8, 0), (9, 0)])
        self.assertEqual(gate["status"], "warning_outside_window")
        self.assertTrue(rec["is_trainable"])
        self.assertEqual(rec["split"], "train")

    def test_interior_transition_uses_source_frame_numbers(self):
        rec, gate = self.episode([(0, 0), (5, 0)])
        self.assertEqual(gate["effective_masks"]["mask_action"]["change_frames"], [5, 6])
        self.assertEqual(rec["exclusion_reasons"], ["source_episode_mask_invalid"])
        self.assertIsNone(rec["split"])

    def test_nonbinary_and_required_successor(self):
        rec, gate = self.episode([(7, 0.5)], derived=True)
        self.assertEqual(gate["effective_masks"]["mask_action"]["first_nonbinary_frame"], 7)
        self.assertFalse(rec["is_trainable"])
        with self.assertRaises(ValueError):
            self.episode(window=(2, 7), derived=True)

    def test_independent_blocks(self):
        rec, _ = self.episode([(0, 0)], published_change=[(2, 0)])
        self.assertIn("episode_mask_not_constant", rec["exclusion_reasons"])
        rec, _ = self.episode([(0, 0)], reasons=("camera_semantics_pending_review",))
        self.assertEqual(rec["exclusion_reasons"], ["camera_semantics_pending_review"])
        rec, gate = self.episode([(0, 0)], window=None)
        self.assertIsNone(gate)
        self.assertIn("source_episode_mask_invalid", rec["exclusion_reasons"])


if __name__ == "__main__":
    unittest.main()
