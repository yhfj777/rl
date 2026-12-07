def apply_ppo_physics_profile(ppo_config, profile: str) -> None:
    """Apply physical candidate-gating profile without changing network size."""
    if profile == 'learned':
        return

    ppo_config.enable_physics_action_mask = True

    if profile == 'strict':
        ppo_config.physical_candidate_distance_cap = 8.8
        ppo_config.physical_candidate_distance_relax_per_miss = 0.55
        ppo_config.physical_candidate_distance_cap_max = 11.0
        ppo_config.post_merge_distance_base = 8.8
    elif profile == 'balanced':
        ppo_config.physical_candidate_distance_cap = 10.0
        ppo_config.physical_candidate_distance_relax_per_miss = 0.65
        ppo_config.physical_candidate_distance_cap_max = 13.0
        ppo_config.post_merge_distance_base = 10.0
    elif profile == 'very_strict':
        ppo_config.physical_candidate_distance_cap = 8.0
        ppo_config.physical_candidate_distance_relax_per_miss = 0.45
        ppo_config.physical_candidate_distance_cap_max = 10.0
        ppo_config.post_merge_distance_base = 8.0
    elif profile == 'recall_guarded':
        # Same network size, slightly wider local physical prior for recall.
        ppo_config.physical_candidate_distance_cap = 11.0
        ppo_config.physical_candidate_distance_relax_per_miss = 0.75
        ppo_config.physical_candidate_distance_cap_max = 14.5
        ppo_config.post_merge_distance_base = 11.0
        ppo_config.aux_pseudo_target_max_distance = 12.0
    elif profile == 'hard_noise_guarded':
        ppo_config.physical_candidate_distance_cap = 7.2
        ppo_config.physical_candidate_distance_relax_per_miss = 0.35
        ppo_config.physical_candidate_distance_cap_max = 9.0
        ppo_config.post_merge_distance_base = 7.2
        ppo_config.aux_pseudo_target_max_distance = 8.0
        ppo_config.unconfirmed_candidate_gate_scale = 1.0
        ppo_config.unconfirmed_candidate_gate_extra = 0.0
        ppo_config.unconfirmed_length1_radius_multiplier = 2.0
        ppo_config.unconfirmed_length2_radius_multiplier = 1.7
        ppo_config.unconfirmed_length1_extra_candidates = 0
        ppo_config.unconfirmed_length2_extra_candidates = 0
    else:
        raise ValueError(f"Unknown PPO physics profile: {profile}")
