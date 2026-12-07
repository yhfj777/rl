def apply_spur_reward_profile(config, profile: str) -> None:
    if profile == "none":
        return
    if profile == "conservative":
        config.spur_reward_weight = 1.0
        config.spur_short_track_max_len = 3
        config.spur_weak_distance_fraction = 0.65
        config.spur_weak_motion_fraction = 0.75
        config.spur_short_assoc_penalty = -0.35
        config.spur_stable_track_min_len = 4
        config.spur_stable_assoc_bonus = 0.12
        config.spur_competition_radius = 2.0
        config.spur_competition_penalty = -0.45
        return
    if profile == "strong":
        config.spur_reward_weight = 1.0
        config.spur_short_track_max_len = 4
        config.spur_weak_distance_fraction = 0.55
        config.spur_weak_motion_fraction = 0.65
        config.spur_short_assoc_penalty = -0.55
        config.spur_stable_track_min_len = 5
        config.spur_stable_assoc_bonus = 0.16
        config.spur_competition_radius = 2.5
        config.spur_competition_penalty = -0.75
        return
    raise ValueError(f"Unknown spur reward profile: {profile}")
