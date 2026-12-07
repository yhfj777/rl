import io
import unittest
from contextlib import redirect_stderr
from types import SimpleNamespace

import torch

import evaluate
from config.config import PPOConfig
from core.ppo import TrajectoryTracker


class CandidateVModeTest(unittest.TestCase):
    @staticmethod
    def make_track():
        detection = SimpleNamespace(
            x=10.0,
            z=20.0,
            frame=1,
            is_occluded=False,
        )
        return SimpleNamespace(
            detections=[detection],
            missed_frames=0,
            is_active=True,
        )

    @staticmethod
    def make_candidate():
        return SimpleNamespace(x=11.0, z=21.0, v=7.5)

    def feature_v(self, mode, value=0.0):
        config = PPOConfig(
            candidate_v_mode=mode,
            candidate_v_value=value,
        )
        tracker = TrajectoryTracker(config, torch.device("cpu"))
        features = tracker.compute_features(
            self.make_track(),
            [self.make_candidate()],
        )
        return float(features["candidate_features"][0, 6])

    def test_local_displacement_uses_track_to_candidate_frame_gap(self):
        config = PPOConfig(candidate_v_mode="local_displacement")
        tracker = TrajectoryTracker(config, torch.device("cpu"))
        track = SimpleNamespace(
            detections=[
                SimpleNamespace(x=10.0, z=20.0, frame=5, is_occluded=False),
            ],
            missed_frames=0,
            is_active=True,
        )
        candidate = SimpleNamespace(x=16.0, z=28.0, frame=7, v=99.0)

        features = tracker.compute_features(track, [candidate])

        self.assertAlmostEqual(float(features["candidate_features"][0, 6]), 0.5)

    def test_raw_preserves_existing_scaling(self):
        self.assertAlmostEqual(self.feature_v("raw"), 0.75)

    def test_median_uses_configured_value(self):
        self.assertAlmostEqual(self.feature_v("median", 3.0), 0.3)

    def test_zero_uses_zero(self):
        self.assertEqual(self.feature_v("zero", 99.0), 0.0)

    def test_invalid_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "candidate_v_mode"):
            self.feature_v("invalid")


class EvaluateCliTest(unittest.TestCase):
    def test_ground_truth_defaults_to_none(self):
        args = evaluate.parse_args(["--checkpoint", "model.pt"])

        self.assertIsNone(args.ground_truth)
        self.assertEqual(args.candidate_v_mode, "raw")
        self.assertEqual(args.candidate_v_value, 0.0)
        self.assertIsNone(args.metrics_json)

    def test_candidate_v_cli_values_are_parsed(self):
        args = evaluate.parse_args([
            "--checkpoint", "model.pt",
            "--candidate-v-mode", "local_displacement",
            "--candidate-v-value", "3.25",
            "--metrics-json", "metrics.json",
        ])

        self.assertEqual(args.candidate_v_mode, "local_displacement")
        self.assertEqual(args.candidate_v_value, 3.25)
        self.assertEqual(args.metrics_json, "metrics.json")

    def test_invalid_candidate_v_cli_mode_is_rejected(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                evaluate.parse_args([
                    "--checkpoint", "model.pt",
                    "--candidate-v-mode", "invalid",
                ])

    def test_metrics_payload_marks_missing_ground_truth(self):
        predictions = {1: [object(), object()], 2: [object()]}

        payload = evaluate.build_metrics_payload(predictions, None)

        self.assertFalse(payload["metrics_available"])
        self.assertEqual(payload["metrics"], {})
        self.assertEqual(payload["prediction_count"], 3)
        self.assertEqual(payload["track_count"], 2)

    def test_metrics_payload_includes_computed_metrics(self):
        payload = evaluate.build_metrics_payload(
            {1: [object()]},
            {"jmap": 0.5, "id_switches": 4},
        )

        self.assertTrue(payload["metrics_available"])
        self.assertEqual(payload["metrics"]["jmap"], 0.5)
        self.assertEqual(payload["metrics"]["id_switches"], 4)


if __name__ == "__main__":
    unittest.main()
