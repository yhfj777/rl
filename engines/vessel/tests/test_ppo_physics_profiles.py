import unittest
from types import SimpleNamespace

from config.ppo_physics_profiles import apply_ppo_physics_profile


class PPOPhysicsProfileTest(unittest.TestCase):
    def make_config(self):
        return SimpleNamespace(
            enable_physics_action_mask=False,
            physical_candidate_distance_cap=11.0,
            physical_candidate_distance_relax_per_miss=0.75,
            physical_candidate_distance_cap_max=14.5,
            post_merge_distance_base=11.0,
            aux_pseudo_target_max_distance=12.0,
            unconfirmed_candidate_gate_scale=1.15,
            unconfirmed_candidate_gate_extra=0.35,
            unconfirmed_length1_radius_multiplier=3.2,
            unconfirmed_length2_radius_multiplier=2.6,
            unconfirmed_length1_extra_candidates=6,
            unconfirmed_length2_extra_candidates=3,
        )

    def test_hard_noise_guarded_tightens_hard_candidate_pool(self):
        config = self.make_config()

        apply_ppo_physics_profile(config, "hard_noise_guarded")

        self.assertTrue(config.enable_physics_action_mask)
        self.assertEqual(config.physical_candidate_distance_cap, 7.2)
        self.assertEqual(config.physical_candidate_distance_relax_per_miss, 0.35)
        self.assertEqual(config.physical_candidate_distance_cap_max, 9.0)
        self.assertEqual(config.post_merge_distance_base, 7.2)
        self.assertEqual(config.aux_pseudo_target_max_distance, 8.0)
        self.assertEqual(config.unconfirmed_candidate_gate_scale, 1.0)
        self.assertEqual(config.unconfirmed_candidate_gate_extra, 0.0)
        self.assertEqual(config.unconfirmed_length1_radius_multiplier, 2.0)
        self.assertEqual(config.unconfirmed_length2_radius_multiplier, 1.7)
        self.assertEqual(config.unconfirmed_length1_extra_candidates, 0)
        self.assertEqual(config.unconfirmed_length2_extra_candidates, 0)


if __name__ == "__main__":
    unittest.main()
