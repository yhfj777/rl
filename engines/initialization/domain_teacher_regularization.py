"""Per-domain teacher regularization controls for PPO fine-tuning."""

from __future__ import annotations

import math
import posixpath
from typing import Dict, Mapping


def normalize_domain_path(path: str) -> str:
    value = str(path).strip().replace("\\", "/")
    if not value:
        raise ValueError("domain path must not be empty")
    return posixpath.normpath(value)


def parse_domain_coefficient_map(spec: str | None) -> Dict[str, float]:
    result: Dict[str, float] = {}
    if not spec:
        return result
    for raw_entry in str(spec).split(","):
        entry = raw_entry.strip()
        if not entry:
            continue
        domain, separator, raw_value = entry.partition("=")
        if not separator or not domain.strip() or not raw_value.strip():
            raise ValueError("domain coefficient entries must use TRAIN_DATA_PATH=VALUE")
        key = normalize_domain_path(domain)
        try:
            value = float(raw_value.strip())
        except ValueError as exc:
            raise ValueError(f"invalid coefficient for {key}: {raw_value!r}") from exc
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"coefficient for {key} must be finite and non-negative")
        if key in result:
            raise ValueError(f"duplicate domain coefficient mapping: {key}")
        result[key] = value
    return result


def resolve_domain_coefficient(
    domain_path: str, mapping: Mapping[str, float], default: float
) -> float:
    default_value = float(default)
    if not math.isfinite(default_value) or default_value < 0.0:
        raise ValueError("default coefficient must be finite and non-negative")
    return float(mapping.get(normalize_domain_path(domain_path), default_value))
