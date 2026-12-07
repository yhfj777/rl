"""Domain-scoped reward profiles for PPO fine-tuning."""

from __future__ import annotations

import posixpath
from typing import Dict, Mapping


REWARD_FIELDS = (
    "reward_idswap_penalty",
    "reward_wrong_association_penalty",
    "reward_noise_association_penalty",
    "reward_idswap_confirmed_multiplier",
    "reward_idswap_unconfirmed_multiplier",
    "reward_idswap_long_track_multiplier",
    "reward_confirmed_bonus",
    "reward_correct_association_base",
    "reward_none_confirmed",
    "reward_none_unconfirmed",
    "reward_none_with_valid_confirmed_multiplier",
    "reward_none_with_valid_unconfirmed_multiplier",
    "train_block_confirmed_switch_update",
)

STRESS_SWITCH_GUARDED = {
    "reward_idswap_penalty": -12.0,
    "reward_wrong_association_penalty": -3.2,
    "reward_noise_association_penalty": -5.2,
    "reward_idswap_confirmed_multiplier": 1.85,
    "reward_idswap_unconfirmed_multiplier": 1.25,
    "reward_idswap_long_track_multiplier": 1.30,
    "reward_confirmed_bonus": 3.0,
    "reward_correct_association_base": 8.5,
    "reward_none_confirmed": -0.45,
    "reward_none_unconfirmed": -0.28,
    "reward_none_with_valid_confirmed_multiplier": 4.0,
    "reward_none_with_valid_unconfirmed_multiplier": 3.2,
    "train_block_confirmed_switch_update": True,
}

PROFILE_NAMES = {"baseline", "stress_switch_guarded"}


def normalize_domain_path(path: str) -> str:
    value = str(path).strip().replace("\\", "/")
    if not value:
        raise ValueError("domain path must not be empty")
    return posixpath.normpath(value)


def parse_domain_reward_profile_map(spec: str | None) -> Dict[str, str]:
    result: Dict[str, str] = {}
    if not spec:
        return result
    for raw_entry in str(spec).split(","):
        entry = raw_entry.strip()
        if not entry:
            continue
        domain, separator, profile = entry.partition("=")
        if not separator or not domain.strip() or not profile.strip():
            raise ValueError(
                "domain reward profile entries must use TRAIN_DATA_PATH=PROFILE"
            )
        key = normalize_domain_path(domain)
        profile_name = profile.strip().lower()
        if profile_name not in PROFILE_NAMES:
            raise ValueError(
                f"unknown domain reward profile {profile_name!r}; "
                f"expected one of {sorted(PROFILE_NAMES)}"
            )
        if key in result:
            raise ValueError(f"duplicate domain reward profile mapping: {key}")
        result[key] = profile_name
    return result


def resolve_reward_profile(
    domain_path: str, mapping: Mapping[str, str], default: str = "baseline"
) -> str:
    default_name = str(default).strip().lower()
    if default_name not in PROFILE_NAMES:
        raise ValueError(f"unknown default reward profile: {default}")
    return mapping.get(normalize_domain_path(domain_path), default_name)


def capture_reward_fields(config) -> Dict[str, object]:
    """Capture only fields that a domain profile is allowed to change."""
    return {name: getattr(config, name) for name in REWARD_FIELDS if hasattr(config, name)}


def restore_reward_fields(config, baseline: Mapping[str, object]) -> None:
    for name, value in baseline.items():
        setattr(config, name, value)


def apply_reward_profile(config, profile: str) -> None:
    profile_name = str(profile).strip().lower()
    if profile_name == "baseline":
        return
    if profile_name == "stress_switch_guarded":
        missing = sorted(name for name in STRESS_SWITCH_GUARDED if not hasattr(config, name))
        if missing:
            raise ValueError(
                "stress_switch_guarded requires reward fields: " + ", ".join(missing)
            )
        for name, value in STRESS_SWITCH_GUARDED.items():
            setattr(config, name, value)
        return
    raise ValueError(f"Unknown domain reward profile: {profile}")
