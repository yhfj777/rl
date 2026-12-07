"""
Configuration for PPO tracking.
"""

from dataclasses import dataclass


@dataclass
class PPOConfig:
    """PPO algorithm configuration."""

    # Network
    hidden_dim: int = 512
    gru_hidden_dim: int = 512
    num_layers: int = 2
    dropout: float = 0.1

    # PPO hyper-parameters
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    clip_epsilon: float = 0.2
    gamma: float = 0.99
    lam: float = 0.95
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.02
    teacher_kl_coef: float = 0.0
    ppo_target_kl: float = 0.0
    max_grad_norm: float = 0.5
    update_epochs: int = 10
    batch_size: int = 512
    batch_policy_inference: bool = False
    freeze_actor_episodes: int = 0
    max_policy_loss_for_actor_update: float = 0.0
    advantage_clip: float = 0.0

    # MAPPO-style CTDE value estimation. The actor remains local in both modes.
    centralized_critic_mode: str = "none"
    centralized_critic_dim: int = 12
    centralized_critic_hidden_dim: int = 128
    centralized_neighbor_count: int = 8
    centralized_neighbor_feature_dim: int = 10

    # Training
    num_episodes: int = 1000
    max_frames_per_episode: int = 5000
    update_interval: int = 500
    eval_interval: int = 10

    # Tracking
    max_distance: float = 10.0
    max_velocity_diff: float = 3.5
    max_skip_frames: int = 3
    max_predict_horizon: int = 6
    num_candidates: int = 16
    candidate_v_mode: str = "raw"
    candidate_v_value: float = 0.0

    # Action-masking style physical gating for candidate generation
    enable_physics_action_mask: bool = True
    physical_candidate_distance_cap: float = 11.0
    physical_candidate_distance_relax_per_miss: float = 0.65
    physical_candidate_distance_cap_max: float = 14.5
    unconfirmed_candidate_gate_scale: float = 1.15
    unconfirmed_candidate_gate_extra: float = 0.35
    unconfirmed_length1_radius_multiplier: float = 3.2
    unconfirmed_length2_radius_multiplier: float = 2.6
    unconfirmed_length1_extra_candidates: int = 6
    unconfirmed_length2_extra_candidates: int = 3
    reassoc_confirmed_disp_base: float = 1.10
    reassoc_confirmed_disp_relax: float = 0.10
    candidate_score_pred_weight: float = 1.00
    candidate_score_last_weight: float = 0.35
    candidate_score_confirmed_scale: float = 0.90
    priority_candidate_filter_mode: str = "off"
    priority_candidate_filter_radius: float = 1.8
    priority_candidate_filter_margin: float = 0.5
    priority_candidate_filter_penalty: float = 2.5
    priority_candidate_filter_min_track_len: int = 4
    priority_candidate_filter_confirmed_only: bool = True
    post_merge_distance_base: float = 11.0

    # Evaluation-only physical prior. This does not change the network; it
    # rescues obvious local associations when the policy picks "none" or a
    # clearly worse candidate.
    enable_eval_physics_assist: bool = False
    eval_assist_confirmed_distance: float = 11.0
    eval_assist_unconfirmed_distance: float = 10.5
    eval_assist_distance_relax_per_miss: float = 0.65
    eval_assist_score_margin: float = 0.30

    # Auxiliary supervised motion task. This teaches the GRU a local motion
    # prior while PPO still decides the final association action.
    enable_aux_motion_loss: bool = True
    aux_next_delta_loss_coef: float = 0.05
    aux_position_scale: float = 100.0
    aux_allow_candidate_pseudo_target: bool = True
    aux_pseudo_target_max_distance: float = 12.0

    # Track spawning
    spawn_high_conf_amp_threshold: float = 0.18
    dynamic_spawn_high_conf_factor: float = 0.60
    dynamic_spawn_hard_cap: int = 180
    initial_spawn_factor: float = 1.0
    initial_spawn_hard_cap: int = 420
    spawn_target_active_factor: float = 1.03
    spawn_min_active_separation: float = 1.8
    spawn_min_confirmed_separation: float = 2.4
    spawn_deficit_fill_factor: float = 0.85
    eval_confirmed_assoc_guard: bool = False
    eval_confirmed_guard_distance: float = 9.5
    eval_confirmed_guard_missed_distance: float = 11.5
    eval_confirmed_guard_min_track_len: int = 4
    eval_switch_pollution_guard: bool = False
    eval_switch_guard_min_track_len: int = 4
    eval_switch_guard_prob_threshold: float = 0.46
    eval_switch_guard_pred_distance: float = 8.5
    eval_switch_guard_margin_distance: float = 1.25
    eval_confirmed_global_matching: bool = False
    eval_global_match_min_track_len: int = 4
    eval_global_match_rank_penalty: float = 0.08
    eval_global_match_prob_bonus: float = 0.35
    confirmed_miss_frame_limit: int = 1
    unconfirmed_multi_hit_miss_frame_limit: int = 8
    unconfirmed_single_hit_miss_frame_limit: int = 1

    # Reward
    reward_smooth: float = 0.5
    reward_jump_penalty: float = -2.0
    reward_continuation: float = 0.1
    reward_idswap_penalty: float = -8.5
    reward_fragment_penalty: float = -1.0
    reward_scale: float = 0.1
    reward_correct_association_base: float = 8.0
    reward_smoothness_weight: float = 1.0
    reward_distance_weight: float = 1.0
    reward_confirmed_bonus: float = 2.5
    reward_unconfirmed_scale: float = 0.95
    reward_gap_penalty: float = -0.04
    reward_reconnect_bonus: float = 1.2
    reward_reconnect_confirmed_multiplier: float = 1.0
    reward_none_confirmed: float = -0.60
    reward_none_unconfirmed: float = -0.35
    reward_none_with_valid_confirmed_multiplier: float = 5.0
    reward_none_with_valid_unconfirmed_multiplier: float = 4.0
    reward_none_missed_valid_confirmed_multiplier: float = 1.0
    reward_none_missed_valid_unconfirmed_multiplier: float = 1.0
    reward_noise_association_penalty: float = -4.6
    reward_wrong_association_penalty: float = -2.6
    reward_idswap_confirmed_multiplier: float = 1.50
    reward_idswap_unconfirmed_multiplier: float = 1.15
    reward_idswap_long_track_multiplier: float = 1.15
    train_block_confirmed_switch_update: bool = True
    spur_reward_weight: float = 0.0
    spur_short_track_max_len: int = 3
    spur_weak_distance_fraction: float = 0.65
    spur_weak_motion_fraction: float = 0.75
    spur_short_assoc_penalty: float = -0.35
    spur_stable_track_min_len: int = 4
    spur_stable_assoc_bonus: float = 0.12
    spur_competition_radius: float = 2.0
    spur_competition_penalty: float = -0.45

    # Reward mode:
    # - supervised: score associations against GT track_id/label.
    # - physics: score motion continuity without GT IDs.
    # - hybrid: supervised reward plus a physics-shaped term.
    reward_mode: str = "supervised"
    # Scalar reward aggregation:
    # - weighted: use the weighted scalar reward.
    # - priority: prevent lower-priority positive shaping from compensating
    #   identity/competition or physical-feasibility violations.
    # - soft_priority: cap lower-priority positive compensation instead of
    #   removing it entirely.
    reward_priority_mode: str = "weighted"
    reward_soft_priority_alpha: float = 0.15
    # Attach an association label and validity flag to training transitions.
    # The label is the GT-matching candidate index, or the canonical none index.
    emit_imitation_labels: bool = False
    # Policy objective used by the update step: "ppo" keeps the clipped
    # surrogate; "supervised" replaces it with cross-entropy on the recorded
    # association labels and drops the value loss term.
    policy_objective: str = "ppo"
    physics_hybrid_weight: float = 0.35
    physics_association_base_reward: float = 1.2
    physics_none_penalty: float = -0.35
    physics_none_with_candidate_multiplier: float = 2.0
    physics_velocity_cap: float = 8.5
    physics_accel_cap: float = 3.0
    physics_smoothness_weight: float = 1.4
    physics_distance_weight: float = 0.8
    physics_turn_weight: float = 0.7
    physics_reconnect_bonus: float = 0.5
    physics_survival_reward: float = 0.25
    physics_jump_penalty: float = -2.0
    physics_short_track_assoc_penalty: float = 0.0
    physics_stable_track_bonus: float = 0.0
    physics_stable_track_min_len: int = 4
    physics_cycle_consistency_weight: float = 0.0
    physics_cycle_error_cap: float = 1.0
    physics_cycle_penalty: float = 0.0
    physics_trajectory_reward_weight: float = 0.0
    physics_trajectory_min_len: int = 4
    physics_trajectory_length_bonus: float = 0.0
    physics_trajectory_smoothness_bonus: float = 0.0
    physics_trajectory_short_penalty: float = 0.0
    physics_trajectory_fragment_penalty: float = 0.0
    physics_trajectory_jump_penalty: float = 0.0
    physics_competition_penalty_weight: float = 0.0
    physics_competition_radius: float = 1.5
    physics_competition_frame_gap: int = 1
    physics_competition_penalty: float = -1.0

    # State dims
    position_dim: int = 2
    velocity_dim: int = 2
    candidate_features_dim: int = 5
    status_dim: int = 4
    max_history_frames: int = 20


@dataclass
class TrackingConfig:
    """Tracking environment configuration."""

    data_path: str = "data/frontend_sim/train_tracks.csv"
    frame_rate: float = 50.0
    v_max: float = 25.0

    # State dims
    position_dim: int = 2
    velocity_dim: int = 2
    candidate_features_dim: int = 5
    status_dim: int = 4

    # Whether to keep label=0 detections in candidates.
    include_noise_detections: bool = True
    unlabeled_training: bool = False
    # label_blind: runtime policy/lifecycle sees only observable detections.
    # legacy_truth_aware: preserve historical behavior where CSV track_id/label
    # are visible during tracking.
    observation_truth_mode: str = "label_blind"

    max_history_frames: int = 20
    max_agents_per_frame: int = 3000


@dataclass
class LoggingConfig:
    """Logging configuration."""

    log_dir: str = "logs"
    save_dir: str = "checkpoints"
    tensorboard: bool = True
    log_interval: int = 10
    save_interval: int = 100


ppo_config = PPOConfig()
tracking_config = TrackingConfig()
logging_config = LoggingConfig()
