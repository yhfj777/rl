"""Unlabeled trajectory-level reward helpers."""

from typing import Dict, Tuple

import math


def _valid_detections(track):
    return [det for det in getattr(track, "detections", []) if not getattr(det, "is_occluded", False)]


def _last_valid_detection(track):
    valid = _valid_detections(track)
    return valid[-1] if valid else None


def compute_unlabeled_trajectory_reward(track, config) -> Tuple[float, Dict[str, float]]:
    """Compute a delayed track-level reward without using GT identity labels."""
    reward_scale = float(getattr(config, "reward_scale", 0.1))
    weight = float(getattr(config, "physics_trajectory_reward_weight", 0.0))
    valid_dets = _valid_detections(track)
    length = len(valid_dets)
    if length == 0 or weight == 0.0:
        return 0.0, {
            "length": length,
            "fragments": 0,
            "jumps": 0,
            "smoothness": 0.0,
        }

    min_len = int(getattr(config, "physics_trajectory_min_len", 4))
    velocity_cap = max(1e-6, float(getattr(config, "physics_velocity_cap", 8.5)))
    reward = 0.0

    if length >= min_len:
        reward += float(getattr(config, "physics_trajectory_length_bonus", 0.0)) * min(length, 12) / 12.0
        smoothness = float(getattr(track, "get_smoothness", lambda: 0.0)())
        reward += float(getattr(config, "physics_trajectory_smoothness_bonus", 0.0)) * smoothness
    else:
        short_gap = (min_len - length) / max(1, min_len - 1)
        reward += float(getattr(config, "physics_trajectory_short_penalty", 0.0)) * short_gap
        smoothness = float(getattr(track, "get_smoothness", lambda: 0.0)())

    fragments = 0
    jumps = 0
    for left, right in zip(valid_dets, valid_dets[1:]):
        dt = max(1.0, float(right.frame - left.frame))
        if right.frame != left.frame + 1:
            fragments += 1
        dist = float(math.sqrt((right.x - left.x) ** 2 + (right.z - left.z) ** 2))
        if dist / dt > velocity_cap:
            jumps += 1

    reward += float(getattr(config, "physics_trajectory_fragment_penalty", 0.0)) * fragments
    reward += float(getattr(config, "physics_trajectory_jump_penalty", 0.0)) * jumps
    return reward * reward_scale * weight, {
        "length": length,
        "fragments": fragments,
        "jumps": jumps,
        "smoothness": smoothness,
    }


def compute_competition_penalties(active_agents, config) -> Tuple[Dict[int, float], Dict[str, float]]:
    """Penalize duplicate nearby track hypotheses without using GT identity."""
    reward_scale = float(getattr(config, "reward_scale", 0.1))
    weight = float(getattr(config, "physics_competition_penalty_weight", 0.0))
    if weight <= 0.0:
        return {}, {"competition_pairs": 0}

    radius = max(0.0, float(getattr(config, "physics_competition_radius", 1.5)))
    frame_gap = max(0, int(getattr(config, "physics_competition_frame_gap", 1)))
    penalty_value = float(getattr(config, "physics_competition_penalty", -1.0)) * reward_scale * weight

    items = []
    for agent_id, tracking_agent in active_agents.items():
        last = _last_valid_detection(getattr(tracking_agent, "track", None))
        if last is None:
            continue
        items.append((agent_id, last))

    penalties: Dict[int, float] = {}
    pair_count = 0
    for index, (left_id, left_det) in enumerate(items):
        for right_id, right_det in items[index + 1:]:
            if abs(int(right_det.frame) - int(left_det.frame)) > frame_gap:
                continue
            dist = math.sqrt((right_det.x - left_det.x) ** 2 + (right_det.z - left_det.z) ** 2)
            if dist > radius:
                continue
            penalties[left_id] = penalties.get(left_id, 0.0) + penalty_value
            penalties[right_id] = penalties.get(right_id, 0.0) + penalty_value
            pair_count += 1

    return penalties, {"competition_pairs": pair_count}
