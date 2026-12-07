"""Self-contained scorer and rejection-control checks."""
import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


score = load("vessel_score_test", "scripts/score_vessel.py")
mask = load("reject_mask_test", "engines/paper/core/optional_reject_mask.py")


class ScoringTests(unittest.TestCase):
    def test_duplicate_prediction_does_not_inflate_coverage(self):
        assignment = score.assign_frame(np.array([0.]), np.array([0.]),
                                       np.array([0., .1]), np.array([0., 0.]), 1.1)
        self.assertEqual(int((assignment >= 0).sum()), 1)

    def test_identity_change_counts_switch_and_missed_edge(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "gt").mkdir()
            (root / "pred").mkdir()
            name = "motion_seg01.csv"
            with (root / "gt" / name).open("w", newline="") as f:
                csv.writer(f).writerows([
                    [0, 1, 0, 0, 0, 0, 0, 0, 1],
                    [1, 1, 1, 0, 0, 0, 0, 0, 1],
                    [0, 0, 30, 30, 0, 0, 0, 0, 0],
                ])
            with (root / "pred" / name).open("w", newline="") as f:
                csv.writer(f).writerows([
                    ["frame", "trackID", "x", "z"],
                    [0, 10, 0, 0], [1, 11, 1, 0], [0, 12, 30, 30],
                ])
            result = score.score_pair(root / "gt", root / "pred", [name], 1.1)
            self.assertEqual(result["g_tot"], 2)
            self.assertEqual(result["tp_pt"], 2)
            self.assertEqual(result["fp_pt"], 1)
            self.assertEqual(result["fn_pt"], 0)
            self.assertEqual(result["idsw"], 1)
            self.assertEqual(result["fn"], 1)


class RejectionTests(unittest.TestCase):
    def test_candidate_available_masks_optional_rejection(self):
        original = torch.tensor([True, False, True])
        result = mask.limit_optional_reject(original, 1, True)
        self.assertEqual(result.tolist(), [True, False, False])
        self.assertTrue(original[-1].item())

    def test_no_candidate_retains_rejection(self):
        original = torch.tensor([False, False, True])
        result = mask.limit_optional_reject(original, 0, True)
        self.assertEqual(result.tolist(), original.tolist())


if __name__ == "__main__":
    unittest.main()
