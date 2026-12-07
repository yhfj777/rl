import os
import tempfile
import unittest

import torch

from config.config import PPOConfig, TrackingConfig
from core.environment import TrackingEnvironment


class LabelBlindObservationTest(unittest.TestCase):
    def _write_csv(self, rows):
        handle = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False)
        with handle:
            for row in rows:
                handle.write(",".join(str(value) for value in row) + "\n")
        self.addCleanup(lambda: os.path.exists(handle.name) and os.remove(handle.name))
        return handle.name

    def _make_env(self, rows, observation_mode="label_blind", eval_mode=False):
        tracking_config = TrackingConfig()
        tracking_config.observation_truth_mode = observation_mode
        tracking_config.include_noise_detections = True
        return TrackingEnvironment(
            data_path=self._write_csv(rows),
            ppo_config=PPOConfig(),
            tracking_config=tracking_config,
            device=torch.device("cpu"),
            eval_mode=eval_mode,
        )

    def test_label_blind_loader_hides_runtime_truth_and_preserves_supervision_truth(self):
        env = self._make_env([
            [1, 101, 1.0, 1.0, 0, 0, 0, 0, 1],
            [1, 202, 2.0, 2.0, 0, 0, 0, 0, 0],
        ])

        detections = env.frame_detections[1]

        self.assertEqual([det.track_id for det in detections], [-1, -1])
        self.assertEqual([det.label for det in detections], [1, 1])
        self.assertEqual([det.gt_track_id for det in detections], [101, 202])
        self.assertEqual([det.gt_label for det in detections], [1, 0])

    def test_label_blind_candidates_are_invariant_to_gt_id_and_label_changes(self):
        rows_a = [
            [1, 11, 0.0, 0.0, 0, 0, 0, 0, 1],
            [2, 11, 1.0, 0.0, 0, 0, 0, 0, 1],
            [2, 22, 1.4, 0.0, 0, 0, 0, 0, 0],
        ]
        rows_b = [
            [1, 99, 0.0, 0.0, 0, 0, 0, 0, 0],
            [2, 77, 1.0, 0.0, 0, 0, 0, 0, 0],
            [2, 66, 1.4, 0.0, 0, 0, 0, 0, 1],
        ]
        env_a = self._make_env(rows_a)
        env_b = self._make_env(rows_b)

        agent_a = env_a.agent_manager.create_agent(gt_track_id=env_a.frame_detections[1][0].gt_track_id)
        agent_a.add_detection(env_a.frame_detections[1][0])
        agent_b = env_b.agent_manager.create_agent(gt_track_id=env_b.frame_detections[1][0].gt_track_id)
        agent_b.add_detection(env_b.frame_detections[1][0])
        frame2_a = env_a.frame_detections[2]
        frame2_b = env_b.frame_detections[2]
        env_a._prepare_frame_caches(frame2_a)
        env_b._prepare_frame_caches(frame2_b)

        candidates_a = env_a._get_candidates_for_agent(agent_a, frame2_a, set())
        candidates_b = env_b._get_candidates_for_agent(agent_b, frame2_b, set())

        self.assertEqual(
            [(round(det.x, 4), round(det.z, 4)) for det in candidates_a],
            [(round(det.x, 4), round(det.z, 4)) for det in candidates_b],
        )

    def test_legacy_truth_aware_loader_keeps_existing_runtime_fields(self):
        env = self._make_env(
            [[1, 101, 1.0, 1.0, 0, 0, 0, 0, 0]],
            observation_mode="legacy_truth_aware",
        )

        detection = env.frame_detections[1][0]

        self.assertEqual(detection.track_id, 101)
        self.assertEqual(detection.label, 0)
        self.assertEqual(detection.gt_track_id, 101)
        self.assertEqual(detection.gt_label, 0)


if __name__ == "__main__":
    unittest.main()
