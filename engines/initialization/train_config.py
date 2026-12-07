"""Training configuration helpers.

The important behavior here is warm-start safety: when continuing from a
checkpoint, use the checkpoint's saved PPOConfig as the base and only apply CLI
options that the user explicitly provided.  This keeps training validation and
standalone evaluation on the same candidate/lifecycle/action-mask semantics.
"""

import copy

from config.config import PPOConfig
from config.physics_reward_profiles import apply_physics_reward_profile
from config.ppo_physics_profiles import apply_ppo_physics_profile
from config.spur_reward_profiles import apply_spur_reward_profile


def apply_training_stability_profile(ppo_config: PPOConfig, profile: str) -> None:
    """Apply conservative PPO settings for stress-data fine-tuning."""
    if profile == "none":
        return
    if profile in {"stress_stable", "stress_switch_guarded"}:
        ppo_config.lr_actor = 5e-5
        ppo_config.lr_critic = 1e-4
        ppo_config.update_epochs = 3
        ppo_config.clip_epsilon = 0.12
        ppo_config.entropy_coef = 0.008
        ppo_config.max_grad_norm = 0.35
        ppo_config.batch_policy_inference = True
        if profile == "stress_switch_guarded":
            ppo_config.reward_idswap_penalty = -12.0
            ppo_config.reward_wrong_association_penalty = -3.2
            ppo_config.reward_noise_association_penalty = -5.2
            ppo_config.reward_idswap_confirmed_multiplier = 1.85
            ppo_config.reward_idswap_unconfirmed_multiplier = 1.25
            ppo_config.reward_idswap_long_track_multiplier = 1.30
            ppo_config.reward_confirmed_bonus = 3.0
            ppo_config.reward_correct_association_base = 8.5
            ppo_config.reward_none_confirmed = -0.45
            ppo_config.reward_none_unconfirmed = -0.28
            ppo_config.reward_none_with_valid_confirmed_multiplier = 4.0
            ppo_config.reward_none_with_valid_unconfirmed_multiplier = 3.2
            ppo_config.train_block_confirmed_switch_update = True
        return
    raise ValueError(f"Unknown training stability profile: {profile}")


def _has_explicit_overrides(args) -> bool:
    return hasattr(args, "_explicit_overrides")


def _should_apply(args, name: str, force: bool = False) -> bool:
    if force:
        return True
    explicit_overrides = getattr(args, "_explicit_overrides", None)
    if explicit_overrides is None:
        return True
    return name in explicit_overrides


def _set_if_explicit(args, config: PPOConfig, arg_name: str, attr_name: str = None):
    attr_name = attr_name or arg_name
    if _should_apply(args, arg_name):
        setattr(config, attr_name, getattr(args, arg_name))


def _set_if_value(args, config: PPOConfig, arg_name: str, attr_name: str = None):
    attr_name = attr_name or arg_name
    value = getattr(args, arg_name)
    if value is not None and _should_apply(args, arg_name):
        setattr(config, attr_name, value)


def build_training_ppo_config(args, checkpoint_config: PPOConfig = None) -> PPOConfig:
    """Build PPOConfig for train.py from checkpoint config plus CLI overrides."""
    inherits_checkpoint = bool(getattr(args, "resume", None)) and checkpoint_config is not None
    ppo_config = copy.deepcopy(checkpoint_config) if inherits_checkpoint else PPOConfig()
    force_all = not inherits_checkpoint

    if _should_apply(args, "ppo_physics_profile", force=force_all):
        apply_ppo_physics_profile(ppo_config, args.ppo_physics_profile)
    if _should_apply(args, "training_stability_profile", force=force_all):
        apply_training_stability_profile(ppo_config, args.training_stability_profile)
    if _should_apply(args, "physics_reward_profile", force=force_all):
        apply_physics_reward_profile(ppo_config, args.physics_reward_profile)
    if _should_apply(args, "spur_reward_profile", force=force_all):
        apply_spur_reward_profile(ppo_config, args.spur_reward_profile)

    nullable_overrides = [
        "physics_hybrid_weight",
        "physics_cycle_consistency_weight",
        "physics_cycle_error_cap",
        "physics_cycle_penalty",
        "physics_trajectory_reward_weight",
        "physics_trajectory_fragment_penalty",
        "physics_trajectory_jump_penalty",
        "physics_competition_penalty_weight",
        "physics_competition_radius",
        "physics_competition_penalty",
        "lr_actor",
        "lr_critic",
        "update_epochs",
        "batch_size",
        "entropy_coef",
        "max_distance",
        "candidate_distance_cap",
        "candidate_distance_cap_max",
        "post_merge_distance_base",
        "aux_pseudo_target_max_distance",
        "spawn_target_active_factor",
        "spawn_deficit_fill_factor",
        "dynamic_spawn_hard_cap",
        "confirmed_miss_frame_limit",
        "unconfirmed_multi_hit_miss_frame_limit",
        "unconfirmed_single_hit_miss_frame_limit",
    ]
    alias_overrides = {
        "candidate_distance_cap": "physical_candidate_distance_cap",
        "candidate_distance_cap_max": "physical_candidate_distance_cap_max",
    }
    for name in nullable_overrides:
        if force_all or _should_apply(args, name):
            _set_if_value(args, ppo_config, name, alias_overrides.get(name))

    regular_overrides = [
        "reward_mode",
        "reward_priority_mode",
        "reward_soft_priority_alpha",
        "priority_candidate_filter_mode",
        "update_interval",
        "eval_interval",
        "eval_max_frames",
        "random_train_start",
        "best_metric",
        "validation_output_mode",
        "candidate_v_mode",
        "candidate_v_value",
        "teacher_kl_coef",
        "ppo_target_kl",
        "centralized_critic_mode",
        "centralized_critic_hidden_dim",
        "centralized_neighbor_count",
        "freeze_actor_episodes",
        "max_policy_loss_for_actor_update",
        "advantage_clip",
        "verbose_diagnostics",
    ]
    for name in regular_overrides:
        if force_all or _should_apply(args, name):
            _set_if_explicit(args, ppo_config, name)

    if force_all or _should_apply(args, "priority_candidate_filter_radius"):
        _set_if_value(args, ppo_config, "priority_candidate_filter_radius")
    if force_all or _should_apply(args, "priority_candidate_filter_margin"):
        _set_if_value(args, ppo_config, "priority_candidate_filter_margin")
    if force_all or _should_apply(args, "priority_candidate_filter_penalty"):
        _set_if_value(args, ppo_config, "priority_candidate_filter_penalty")

    if (force_all or _should_apply(args, "batch_policy_inference")) and getattr(args, "batch_policy_inference", False):
        ppo_config.batch_policy_inference = True
    if (force_all or _should_apply(args, "no_batch_policy_inference")) and getattr(args, "no_batch_policy_inference", False):
        ppo_config.batch_policy_inference = False

    if force_all or _should_apply(args, "profile_timing"):
        ppo_config.profile_timing = args.profile_timing
        ppo_config.profile_env = args.profile_timing

    return ppo_config
