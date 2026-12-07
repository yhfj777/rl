def apply_physics_reward_profile(config, profile: str) -> None:
    if profile == "none":
        return
    if profile == "conservative":
        config.physics_association_base_reward = 0.65
        config.physics_survival_reward = 0.08
        config.physics_none_penalty = -0.12
        config.physics_none_with_candidate_multiplier = 1.15
        config.physics_velocity_cap = 7.5
        config.physics_accel_cap = 2.2
        config.physics_smoothness_weight = 2.0
        config.physics_distance_weight = 0.9
        config.physics_turn_weight = 1.2
        config.physics_jump_penalty = -4.0
        config.physics_reconnect_bonus = 0.25
        return
    if profile == "noise_aware":
        config.physics_association_base_reward = 0.45
        config.physics_survival_reward = 0.03
        config.physics_none_penalty = -0.05
        config.physics_none_with_candidate_multiplier = 1.0
        config.physics_velocity_cap = 6.2
        config.physics_accel_cap = 1.7
        config.physics_smoothness_weight = 2.6
        config.physics_distance_weight = 1.1
        config.physics_turn_weight = 1.7
        config.physics_jump_penalty = -6.0
        config.physics_reconnect_bonus = 0.10
        return
    if profile == "fragment_guarded":
        config.physics_association_base_reward = 0.40
        config.physics_survival_reward = 0.02
        config.physics_none_penalty = -0.03
        config.physics_none_with_candidate_multiplier = 0.9
        config.physics_velocity_cap = 6.4
        config.physics_accel_cap = 1.8
        config.physics_smoothness_weight = 2.4
        config.physics_distance_weight = 1.0
        config.physics_turn_weight = 1.6
        config.physics_jump_penalty = -5.5
        config.physics_reconnect_bonus = 0.08
        config.physics_short_track_assoc_penalty = -0.20
        config.physics_stable_track_bonus = 0.18
        config.physics_stable_track_min_len = 4
        return
    if profile == "cycle_guarded":
        config.physics_association_base_reward = 0.40
        config.physics_survival_reward = 0.02
        config.physics_none_penalty = -0.03
        config.physics_none_with_candidate_multiplier = 0.9
        config.physics_velocity_cap = 6.4
        config.physics_accel_cap = 1.8
        config.physics_smoothness_weight = 2.2
        config.physics_distance_weight = 0.95
        config.physics_turn_weight = 1.5
        config.physics_jump_penalty = -5.5
        config.physics_reconnect_bonus = 0.08
        config.physics_short_track_assoc_penalty = -0.18
        config.physics_stable_track_bonus = 0.16
        config.physics_stable_track_min_len = 4
        config.physics_cycle_consistency_weight = 0.45
        config.physics_cycle_error_cap = 2.0
        config.physics_cycle_penalty = -0.65
        return
    if profile == "trajectory_guarded":
        config.physics_association_base_reward = 0.40
        config.physics_survival_reward = 0.02
        config.physics_none_penalty = -0.03
        config.physics_none_with_candidate_multiplier = 0.9
        config.physics_velocity_cap = 6.4
        config.physics_accel_cap = 1.8
        config.physics_smoothness_weight = 2.2
        config.physics_distance_weight = 0.95
        config.physics_turn_weight = 1.5
        config.physics_jump_penalty = -5.5
        config.physics_reconnect_bonus = 0.08
        config.physics_short_track_assoc_penalty = -0.18
        config.physics_stable_track_bonus = 0.16
        config.physics_stable_track_min_len = 4
        config.physics_cycle_consistency_weight = 0.45
        config.physics_cycle_error_cap = 1.5
        config.physics_cycle_penalty = -0.65
        config.physics_trajectory_reward_weight = 0.35
        config.physics_trajectory_min_len = 4
        config.physics_trajectory_length_bonus = 1.0
        config.physics_trajectory_smoothness_bonus = 0.8
        config.physics_trajectory_short_penalty = -0.8
        config.physics_trajectory_fragment_penalty = -0.9
        config.physics_trajectory_jump_penalty = -0.8
        return
    if profile == "competition_guarded":
        config.physics_association_base_reward = 0.40
        config.physics_survival_reward = 0.02
        config.physics_none_penalty = -0.03
        config.physics_none_with_candidate_multiplier = 0.9
        config.physics_velocity_cap = 6.4
        config.physics_accel_cap = 1.8
        config.physics_smoothness_weight = 2.2
        config.physics_distance_weight = 0.95
        config.physics_turn_weight = 1.5
        config.physics_jump_penalty = -5.5
        config.physics_reconnect_bonus = 0.08
        config.physics_short_track_assoc_penalty = -0.18
        config.physics_stable_track_bonus = 0.16
        config.physics_stable_track_min_len = 4
        config.physics_cycle_consistency_weight = 0.45
        config.physics_cycle_error_cap = 1.5
        config.physics_cycle_penalty = -0.65
        config.physics_trajectory_reward_weight = 0.25
        config.physics_trajectory_min_len = 4
        config.physics_trajectory_length_bonus = 0.8
        config.physics_trajectory_smoothness_bonus = 0.6
        config.physics_trajectory_short_penalty = -0.6
        config.physics_trajectory_fragment_penalty = -0.7
        config.physics_trajectory_jump_penalty = -0.6
        config.physics_competition_penalty_weight = 0.35
        config.physics_competition_radius = 1.6
        config.physics_competition_frame_gap = 1
        config.physics_competition_penalty = -1.5
        return
    raise ValueError(f"Unknown physics reward profile: {profile}")
