"""Utilities for structured reward accounting.

PPO still consumes a scalar reward, but keeping these components lets training
logs and later priority-constrained aggregation separate identity, physics,
trajectory, competition, and none-action effects.
"""

from typing import Dict, Mapping


REWARD_COMPONENT_KEYS = (
    "r_id",
    "r_physics",
    "r_traj",
    "r_compete",
    "r_none",
)


def new_reward_components() -> Dict[str, float]:
    return {key: 0.0 for key in REWARD_COMPONENT_KEYS}


def add_component(components: Dict[str, float], key: str, value: float) -> Dict[str, float]:
    if key not in REWARD_COMPONENT_KEYS:
        raise KeyError(f"Unknown reward component: {key}")
    components[key] = float(components.get(key, 0.0)) + float(value)
    return components


def merge_components(
    left: Mapping[str, float],
    right: Mapping[str, float],
) -> Dict[str, float]:
    merged = new_reward_components()
    for key in REWARD_COMPONENT_KEYS:
        merged[key] = float(left.get(key, 0.0)) + float(right.get(key, 0.0))
    return merged


def component_total(components: Mapping[str, float]) -> float:
    return sum(float(components.get(key, 0.0)) for key in REWARD_COMPONENT_KEYS)


def components_from_info(info: Mapping) -> Dict[str, float]:
    components = info.get("reward_components", {}) if info else {}
    return {
        key: float(components.get(key, 0.0))
        for key in REWARD_COMPONENT_KEYS
    }


def priority_constrained_total(components: Mapping[str, float]) -> float:
    """Aggregate components with a fixed task-priority preorder.

    Priority levels:
    1. Identity/noise/wrong-association and competition violations.
    2. Physical feasibility violations.
    3. Continuity/none-action terms.
    4. Positive trajectory-quality shaping.

    Lower-priority positive shaping is not allowed to compensate higher-priority
    violations. Negative lower-priority terms are kept because they add
    constraints rather than compensate them.
    """
    values = components_from_info({"reward_components": components})
    identity_violation = values["r_id"] < 0.0 or values["r_compete"] < 0.0
    physics_violation = values["r_physics"] < 0.0

    if identity_violation:
        return (
            min(values["r_id"], 0.0)
            + min(values["r_compete"], 0.0)
            + min(values["r_physics"], 0.0)
            + min(values["r_none"], 0.0)
            + min(values["r_traj"], 0.0)
        )

    if physics_violation:
        return (
            values["r_id"]
            + values["r_physics"]
            + min(values["r_traj"], 0.0)
            + min(values["r_compete"], 0.0)
            + min(values["r_none"], 0.0)
        )

    return component_total(values)


def soft_priority_total(components: Mapping[str, float], soft_alpha: float = 0.15) -> float:
    """Soft version of priority aggregation.

    Positive lower-priority shaping can only compensate a bounded fraction of
    higher-priority violations. This keeps the priority idea while avoiding the
    overly conservative behavior of hard priority aggregation.
    """
    values = components_from_info({"reward_components": components})
    alpha = max(0.0, float(soft_alpha))

    high_negative = min(values["r_id"], 0.0) + min(values["r_compete"], 0.0)
    physics_negative = min(values["r_physics"], 0.0)
    lower_negative = min(values["r_traj"], 0.0) + min(values["r_none"], 0.0)

    if high_negative < 0.0:
        positive_lower = (
            max(values["r_physics"], 0.0)
            + max(values["r_traj"], 0.0)
            + max(values["r_none"], 0.0)
        )
        allowed_compensation = alpha * abs(high_negative)
        return high_negative + physics_negative + lower_negative + min(positive_lower, allowed_compensation)

    if physics_negative < 0.0:
        positive_lower = max(values["r_traj"], 0.0) + max(values["r_none"], 0.0)
        allowed_compensation = alpha * abs(physics_negative)
        return values["r_id"] + physics_negative + min(values["r_compete"], 0.0) + lower_negative + min(
            positive_lower,
            allowed_compensation,
        )

    return component_total(values)


def aggregate_reward_components(
    components: Mapping[str, float],
    original_reward: float,
    mode: str = "weighted",
    soft_alpha: float = 0.15,
) -> float:
    """Return the scalar PPO reward for the selected aggregation mode."""
    if mode == "weighted":
        return float(original_reward)
    if mode == "priority":
        return priority_constrained_total(components)
    if mode == "soft_priority":
        return soft_priority_total(components, soft_alpha=soft_alpha)
    raise ValueError(f"Unknown reward priority mode: {mode}")
