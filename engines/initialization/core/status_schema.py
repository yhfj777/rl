"""Version actor status semantics independently of tensor shapes."""
from collections.abc import Mapping

LEGACY = "length_missed_duplicate_active_v1"
CONFIRMED = "length_missed_confirmed_active_v2"
VERSIONS = (LEGACY, CONFIRMED)


def status_version(config):
    value = (config.get("status_feature_version", LEGACY)
             if isinstance(config, Mapping)
             else getattr(config, "status_feature_version", LEGACY))
    if value not in VERSIONS:
        raise ValueError("unknown status_feature_version: %r" % value)
    return value


def track_status(track, valid_length, config):
    version = status_version(config)
    missed = min(getattr(track, "missed_frames", 0) / 10.0, 1.0)
    third = float(bool(track.confirmed)) if version == CONFIRMED else missed
    return [min(valid_length / 100.0, 1.0), missed, third,
            float(bool(track.is_active))]


def assert_status_payload(payload, config):
    expected = status_version(config)
    if not isinstance(payload, Mapping):
        raise ValueError("status checkpoint must be a payload mapping")
    embedded = payload.get("status_feature_version")
    config_version = status_version(payload.get("config"))
    if embedded is None:
        # Checkpoints without a schema version use the legacy status layout.
        if expected != LEGACY or config_version != LEGACY:
            raise ValueError("status version missing from checkpoint payload")
        return LEGACY
    if embedded not in VERSIONS or embedded != config_version or embedded != expected:
        raise ValueError("status version mismatch: payload=%r config=%r requested=%r"
                         % (embedded, config_version, expected))
    return embedded


def assert_status_checkpoint(path, config):
    import torch
    return assert_status_payload(
        torch.load(path, map_location="cpu", weights_only=False), config)
