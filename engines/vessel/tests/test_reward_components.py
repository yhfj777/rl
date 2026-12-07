import unittest

from core.reward_components import (
    REWARD_COMPONENT_KEYS,
    add_component,
    aggregate_reward_components,
    component_total,
    components_from_info,
    merge_components,
    new_reward_components,
    priority_constrained_total,
)


class RewardComponentsTest(unittest.TestCase):
    def test_new_components_contains_all_priority_buckets(self):
        components = new_reward_components()

        self.assertEqual(set(components), set(REWARD_COMPONENT_KEYS))
        self.assertTrue(all(value == 0.0 for value in components.values()))

    def test_add_and_merge_components_preserve_scalar_total(self):
        left = new_reward_components()
        add_component(left, "r_id", -0.8)
        add_component(left, "r_physics", 0.2)

        right = new_reward_components()
        add_component(right, "r_traj", 0.1)
        add_component(right, "r_compete", -0.3)

        merged = merge_components(left, right)

        self.assertAlmostEqual(merged["r_id"], -0.8)
        self.assertAlmostEqual(merged["r_physics"], 0.2)
        self.assertAlmostEqual(merged["r_traj"], 0.1)
        self.assertAlmostEqual(merged["r_compete"], -0.3)
        self.assertAlmostEqual(component_total(merged), -0.8)

    def test_components_from_info_fills_missing_keys(self):
        components = components_from_info({"reward_components": {"r_none": -0.2}})

        self.assertEqual(set(components), set(REWARD_COMPONENT_KEYS))
        self.assertAlmostEqual(components["r_none"], -0.2)
        self.assertAlmostEqual(components["r_id"], 0.0)

    def test_priority_total_prevents_low_priority_compensation(self):
        components = {
            "r_id": -0.8,
            "r_physics": 0.3,
            "r_traj": 0.6,
            "r_compete": 0.0,
            "r_none": 0.0,
        }

        self.assertAlmostEqual(component_total(components), 0.1)
        self.assertAlmostEqual(priority_constrained_total(components), -0.8)

    def test_weighted_mode_keeps_original_reward(self):
        components = {
            "r_id": -0.8,
            "r_physics": 0.3,
            "r_traj": 0.6,
            "r_compete": 0.0,
            "r_none": 0.0,
        }

        reward = aggregate_reward_components(components, original_reward=0.1, mode="weighted")

        self.assertAlmostEqual(reward, 0.1)

    def test_priority_mode_uses_priority_total(self):
        components = {
            "r_id": 0.5,
            "r_physics": -0.4,
            "r_traj": 0.9,
            "r_compete": 0.0,
            "r_none": 0.0,
        }

        reward = aggregate_reward_components(components, original_reward=1.0, mode="priority")

        self.assertAlmostEqual(reward, 0.1)

    def test_priority_mode_blocks_physics_compensation_for_identity_errors(self):
        components = {
            "r_id": -0.9,
            "r_physics": 0.4,
            "r_traj": 0.2,
            "r_compete": 0.0,
            "r_none": 0.0,
        }

        weighted_reward = aggregate_reward_components(components, original_reward=-0.3, mode="weighted")
        priority_reward = aggregate_reward_components(components, original_reward=-0.3, mode="priority")

        self.assertAlmostEqual(weighted_reward, -0.3)
        self.assertAlmostEqual(priority_reward, -0.9)

    def test_soft_priority_caps_low_priority_compensation_for_identity_errors(self):
        components = {
            "r_id": -1.0,
            "r_physics": 0.8,
            "r_traj": 0.5,
            "r_compete": 0.0,
            "r_none": 0.0,
        }

        reward = aggregate_reward_components(
            components,
            original_reward=0.3,
            mode="soft_priority",
            soft_alpha=0.15,
        )

        self.assertAlmostEqual(reward, -0.85)

    def test_soft_priority_keeps_negative_low_priority_terms(self):
        components = {
            "r_id": -1.0,
            "r_physics": -0.2,
            "r_traj": 0.5,
            "r_compete": 0.0,
            "r_none": -0.1,
        }

        reward = aggregate_reward_components(
            components,
            original_reward=-0.8,
            mode="soft_priority",
            soft_alpha=0.15,
        )

        self.assertAlmostEqual(reward, -1.15)


if __name__ == "__main__":
    unittest.main()
