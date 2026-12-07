from types import SimpleNamespace

from config.config import PPOConfig
from evaluate import build_evaluation_ppo_config


def test_evaluation_config_inherits_checkpoint_values_without_cli_overrides():
    checkpoint_config = PPOConfig()
    checkpoint_config.candidate_v_mode = "local_displacement"
    checkpoint_config.batch_policy_inference = True
    checkpoint_config.spawn_target_active_factor = 0.6
    checkpoint_config.validation_output_mode = "confirmed"

    args = SimpleNamespace()
    cfg = build_evaluation_ppo_config(args, checkpoint_config)

    assert cfg.candidate_v_mode == "local_displacement"
    assert cfg.batch_policy_inference is True
    assert cfg.spawn_target_active_factor == 0.6
    assert cfg.validation_output_mode == "confirmed"


def test_evaluation_config_applies_explicit_cli_overrides_on_top_of_checkpoint_values():
    checkpoint_config = PPOConfig()
    checkpoint_config.candidate_v_mode = "local_displacement"
    checkpoint_config.spawn_target_active_factor = 0.6

    args = SimpleNamespace(
        candidate_v_mode="raw",
        spawn_target_active_factor=1.03,
        ppo_physics_profile="learned",
        spawn_profile="default",
        reward_mode="supervised",
    )
    cfg = build_evaluation_ppo_config(args, checkpoint_config)

    assert cfg.candidate_v_mode == "raw"
    assert cfg.spawn_target_active_factor == 1.03
