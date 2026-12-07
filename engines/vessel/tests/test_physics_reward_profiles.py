import unittest
from types import SimpleNamespace

from config.physics_reward_profiles import apply_physics_reward_profile


class PhysicsRewardProfileTest(unittest.TestCase):
    def make_config(self):
        return SimpleNamespace(
            physics_association_base_reward=1.2,
            physics_survival_reward=0.25,
            physics_none_penalty=-0.35,
            physics_none_with_candidate_multiplier=2.0,
            physics_velocity_cap=8.5,
            physics_accel_cap=3.0,
            physics_smoothness_weight=1.4,
            physics_distance_weight=0.8,
            physics_turn_weight=0.7,
            physics_jump_penalty=-2.0,
            physics_reconnect_bonus=0.5,
            physics_short_track_assoc_penalty=0.0,
            physics_stable_track_bonus=0.0,
            physics_stable_track_min_len=4,
            physics_cycle_consistency_weight=0.0,
            physics_cycle_error_cap=1.0,
            physics_cycle_penalty=-0.0,
            physics_trajectory_reward_weight=0.0,
            physics_trajectory_min_len=4,
            physics_trajectory_length_bonus=0.0,
            physics_trajectory_smoothness_bonus=0.0,
            physics_trajectory_short_penalty=0.0,
            physics_trajectory_fragment_penalty=0.0,
            physics_trajectory_jump_penalty=0.0,
            physics_competition_penalty_weight=0.0,
            physics_competition_radius=1.5,
            physics_competition_frame_gap=1,
            physics_competition_penalty=0.0,
        )

    def test_conservative_profile_reduces_over_association_pressure(self):
        config = self.make_config()

        apply_physics_reward_profile(config, "conservative")

        self.assertEqual(config.physics_association_base_reward, 0.65)
        self.assertEqual(config.physics_survival_reward, 0.08)
        self.assertEqual(config.physics_none_penalty, -0.12)
        self.assertEqual(config.physics_none_with_candidate_multiplier, 1.15)
        self.assertEqual(config.physics_velocity_cap, 7.5)
        self.assertEqual(config.physics_accel_cap, 2.2)
        self.assertEqual(config.physics_smoothness_weight, 2.0)
        self.assertEqual(config.physics_distance_weight, 0.9)
        self.assertEqual(config.physics_turn_weight, 1.2)
        self.assertEqual(config.physics_jump_penalty, -4.0)
        self.assertEqual(config.physics_reconnect_bonus, 0.25)

    def test_noise_aware_profile_is_more_selective_than_conservative(self):
        conservative = self.make_config()
        noise_aware = self.make_config()

        apply_physics_reward_profile(conservative, "conservative")
        apply_physics_reward_profile(noise_aware, "noise_aware")

        self.assertLess(noise_aware.physics_association_base_reward, conservative.physics_association_base_reward)
        self.assertLess(noise_aware.physics_survival_reward, conservative.physics_survival_reward)
        self.assertGreater(noise_aware.physics_none_penalty, conservative.physics_none_penalty)
        self.assertLess(noise_aware.physics_none_with_candidate_multiplier, conservative.physics_none_with_candidate_multiplier)
        self.assertLess(noise_aware.physics_velocity_cap, conservative.physics_velocity_cap)
        self.assertLess(noise_aware.physics_accel_cap, conservative.physics_accel_cap)
        self.assertGreater(noise_aware.physics_smoothness_weight, conservative.physics_smoothness_weight)
        self.assertGreater(noise_aware.physics_turn_weight, conservative.physics_turn_weight)
        self.assertLess(noise_aware.physics_jump_penalty, conservative.physics_jump_penalty)
        self.assertLess(noise_aware.physics_reconnect_bonus, conservative.physics_reconnect_bonus)

    def test_fragment_guarded_profile_discourages_short_fragments(self):
        config = self.make_config()

        apply_physics_reward_profile(config, "fragment_guarded")

        self.assertEqual(config.physics_association_base_reward, 0.40)
        self.assertEqual(config.physics_survival_reward, 0.02)
        self.assertEqual(config.physics_short_track_assoc_penalty, -0.20)
        self.assertEqual(config.physics_stable_track_bonus, 0.18)
        self.assertEqual(config.physics_stable_track_min_len, 4)
        self.assertEqual(config.physics_none_penalty, -0.03)
        self.assertEqual(config.physics_none_with_candidate_multiplier, 0.9)

    def test_cycle_guarded_profile_adds_temporal_consistency_terms(self):
        config = self.make_config()

        apply_physics_reward_profile(config, "cycle_guarded")

        self.assertEqual(config.physics_cycle_consistency_weight, 0.45)
        self.assertEqual(config.physics_cycle_error_cap, 2.0)
        self.assertEqual(config.physics_cycle_penalty, -0.65)
        self.assertEqual(config.physics_short_track_assoc_penalty, -0.18)
        self.assertEqual(config.physics_stable_track_bonus, 0.16)

    def test_trajectory_guarded_profile_adds_delayed_track_quality_terms(self):
        config = self.make_config()

        apply_physics_reward_profile(config, "trajectory_guarded")

        self.assertEqual(config.physics_cycle_consistency_weight, 0.45)
        self.assertEqual(config.physics_cycle_error_cap, 1.5)
        self.assertGreater(config.physics_trajectory_reward_weight, 0.0)
        self.assertEqual(config.physics_trajectory_min_len, 4)
        self.assertGreater(config.physics_trajectory_length_bonus, 0.0)
        self.assertGreater(config.physics_trajectory_smoothness_bonus, 0.0)
        self.assertLess(config.physics_trajectory_short_penalty, 0.0)
        self.assertLess(config.physics_trajectory_fragment_penalty, 0.0)
        self.assertLess(config.physics_trajectory_jump_penalty, 0.0)

    def test_competition_guarded_profile_adds_duplicate_track_penalty(self):
        config = self.make_config()

        apply_physics_reward_profile(config, "competition_guarded")

        self.assertEqual(config.physics_cycle_consistency_weight, 0.45)
        self.assertGreater(config.physics_trajectory_reward_weight, 0.0)
        self.assertGreater(config.physics_competition_penalty_weight, 0.0)
        self.assertGreater(config.physics_competition_radius, 0.0)
        self.assertEqual(config.physics_competition_frame_gap, 1)
        self.assertLess(config.physics_competition_penalty, 0.0)


if __name__ == "__main__":
    unittest.main()
