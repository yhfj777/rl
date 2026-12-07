import unittest
from types import SimpleNamespace

from core.trajectory_rewards import (
    compute_competition_penalties,
    compute_unlabeled_trajectory_reward,
)


class FakeDetection:
    def __init__(self, frame, x, z, is_occluded=False):
        self.frame = frame
        self.x = x
        self.z = z
        self.is_occluded = is_occluded


class FakeTrack:
    def __init__(self, detections):
        self.detections = detections

    def get_smoothness(self):
        return 0.9


class FakeAgent:
    def __init__(self, track_id, detections):
        self.track_id = track_id
        self.track = FakeTrack(detections)


class UnlabeledTrajectoryRewardTest(unittest.TestCase):
    def test_stable_smooth_track_gets_positive_reward(self):
        config = SimpleNamespace(
            reward_scale=0.1,
            physics_trajectory_reward_weight=1.0,
            physics_trajectory_min_len=4,
            physics_trajectory_length_bonus=1.2,
            physics_trajectory_smoothness_bonus=0.8,
            physics_trajectory_fragment_penalty=-1.0,
            physics_trajectory_jump_penalty=-1.5,
            physics_trajectory_short_penalty=-0.6,
            physics_velocity_cap=6.0,
        )
        track = FakeTrack([
            FakeDetection(1, 0.0, 0.0),
            FakeDetection(2, 1.0, 0.0),
            FakeDetection(3, 2.0, 0.0),
            FakeDetection(4, 3.0, 0.0),
        ])

        reward, info = compute_unlabeled_trajectory_reward(track, config)

        self.assertGreater(reward, 0.0)
        self.assertEqual(info["length"], 4)
        self.assertEqual(info["fragments"], 0)
        self.assertEqual(info["jumps"], 0)

    def test_fragmented_jumpy_short_track_is_penalized(self):
        config = SimpleNamespace(
            reward_scale=0.1,
            physics_trajectory_reward_weight=1.0,
            physics_trajectory_min_len=4,
            physics_trajectory_length_bonus=1.2,
            physics_trajectory_smoothness_bonus=0.0,
            physics_trajectory_fragment_penalty=-4.0,
            physics_trajectory_jump_penalty=-4.0,
            physics_trajectory_short_penalty=-2.0,
            physics_velocity_cap=3.0,
        )
        track = FakeTrack([
            FakeDetection(1, 0.0, 0.0),
            FakeDetection(4, 20.0, 0.0),
        ])

        reward, info = compute_unlabeled_trajectory_reward(track, config)

        self.assertLess(reward, 0.0)
        self.assertEqual(info["length"], 2)
        self.assertEqual(info["fragments"], 1)
        self.assertEqual(info["jumps"], 1)

    def test_nearby_tracks_receive_competition_penalty(self):
        config = SimpleNamespace(
            reward_scale=0.1,
            physics_competition_penalty_weight=1.0,
            physics_competition_radius=1.5,
            physics_competition_frame_gap=1,
            physics_competition_penalty=-2.0,
        )
        agents = {
            1: FakeAgent(1, [FakeDetection(10, 5.0, 5.0)]),
            2: FakeAgent(2, [FakeDetection(10, 5.5, 5.0)]),
            3: FakeAgent(3, [FakeDetection(10, 20.0, 20.0)]),
        }

        penalties, info = compute_competition_penalties(agents, config)

        self.assertLess(penalties[1], 0.0)
        self.assertLess(penalties[2], 0.0)
        self.assertEqual(penalties.get(3, 0.0), 0.0)
        self.assertEqual(info["competition_pairs"], 1)

    def test_tracks_in_different_time_windows_are_not_competitors(self):
        config = SimpleNamespace(
            reward_scale=0.1,
            physics_competition_penalty_weight=1.0,
            physics_competition_radius=1.5,
            physics_competition_frame_gap=1,
            physics_competition_penalty=-2.0,
        )
        agents = {
            1: FakeAgent(1, [FakeDetection(10, 5.0, 5.0)]),
            2: FakeAgent(2, [FakeDetection(14, 5.5, 5.0)]),
        }

        penalties, info = compute_competition_penalties(agents, config)

        self.assertEqual(penalties, {})
        self.assertEqual(info["competition_pairs"], 0)


if __name__ == "__main__":
    unittest.main()
