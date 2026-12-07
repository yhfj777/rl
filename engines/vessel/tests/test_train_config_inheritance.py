import unittest
from types import SimpleNamespace

from config.config import PPOConfig
from train_config import build_training_ppo_config


def _base_args(**overrides):
    values = {
        "resume": None,
        "ppo_physics_profile": "learned",
        "training_stability_profile": "none",
        "physics_reward_profile": "none",
        "spur_reward_profile": "none",
        "physics_hybrid_weight": None,
        "physics_cycle_consistency_weight": None,
        "physics_cycle_error_cap": None,
        "physics_cycle_penalty": None,
        "physics_trajectory_reward_weight": None,
        "physics_trajectory_fragment_penalty": None,
        "physics_trajectory_jump_penalty": None,
        "physics_competition_penalty_weight": None,
        "physics_competition_radius": None,
        "physics_competition_penalty": None,
        "reward_mode": "supervised",
        "reward_priority_mode": "weighted",
        "reward_soft_priority_alpha": 0.15,
        "priority_candidate_filter_mode": "off",
        "priority_candidate_filter_radius": None,
        "priority_candidate_filter_margin": None,
        "priority_candidate_filter_penalty": None,
        "update_interval": 200,
        "eval_interval": 1,
        "eval_max_frames": None,
        "random_train_start": False,
        "best_metric": "jmap",
        "validation_output_mode": "confirmed",
        "lr_actor": None,
        "lr_critic": None,
        "update_epochs": None,
        "batch_size": None,
        "entropy_coef": None,
        "candidate_v_mode": "raw",
        "candidate_v_value": 0.0,
        "teacher_kl_coef": 0.0,
        "centralized_critic_mode": "none",
        "centralized_critic_hidden_dim": 128,
        "centralized_neighbor_count": 8,
        "freeze_actor_episodes": 0,
        "max_policy_loss_for_actor_update": 0.0,
        "advantage_clip": 0.0,
        "verbose_diagnostics": False,
        "batch_policy_inference": False,
        "no_batch_policy_inference": False,
        "profile_timing": False,
        "spawn_target_active_factor": None,
        "spawn_deficit_fill_factor": None,
        "dynamic_spawn_hard_cap": None,
        "confirmed_miss_frame_limit": None,
        "unconfirmed_multi_hit_miss_frame_limit": None,
        "unconfirmed_single_hit_miss_frame_limit": None,
    }
    values.update(overrides)
    explicit_overrides = set(overrides)
    namespace = SimpleNamespace(**values)
    namespace._explicit_overrides = explicit_overrides
    return namespace


class TrainConfigInheritanceTest(unittest.TestCase):
    def test_training_config_inherits_checkpoint_values_when_resuming(self):
        checkpoint_config = PPOConfig()
        checkpoint_config.candidate_v_mode = "local_displacement"
        checkpoint_config.batch_policy_inference = True
        checkpoint_config.spawn_target_active_factor = 1.03
        checkpoint_config.dynamic_spawn_hard_cap = 180

        cfg = build_training_ppo_config(_base_args(resume="best.pt"), checkpoint_config)

        self.assertEqual(cfg.candidate_v_mode, "local_displacement")
        self.assertTrue(cfg.batch_policy_inference)
        self.assertEqual(cfg.spawn_target_active_factor, 1.03)
        self.assertEqual(cfg.dynamic_spawn_hard_cap, 180)

    def test_training_config_allows_explicit_ctde_and_spur_overrides_on_resume(self):
        checkpoint_config = PPOConfig()
        checkpoint_config.candidate_v_mode = "local_displacement"
        checkpoint_config.lr_actor = 1e-6

        cfg = build_training_ppo_config(
            _base_args(
                resume="best.pt",
                centralized_critic_mode="neighborhood",
                centralized_neighbor_count=12,
                spur_reward_profile="strong",
                lr_actor=5e-8,
                max_policy_loss_for_actor_update=0.5,
                advantage_clip=2.0,
            ),
            checkpoint_config,
        )

        self.assertEqual(cfg.candidate_v_mode, "local_displacement")
        self.assertEqual(cfg.centralized_critic_mode, "neighborhood")
        self.assertEqual(cfg.centralized_neighbor_count, 12)
        self.assertLess(cfg.spur_short_assoc_penalty, 0)
        self.assertEqual(cfg.spur_reward_weight, 1.0)
        self.assertEqual(cfg.lr_actor, 5e-8)
        self.assertEqual(cfg.max_policy_loss_for_actor_update, 0.5)
        self.assertEqual(cfg.advantage_clip, 2.0)


if __name__ == "__main__":
    unittest.main()
