"""Parsing and path matching for domain-aware PPO teachers."""

from __future__ import annotations

import posixpath
from typing import Dict, Iterable, List, Sequence


def normalize_domain_path(path: str) -> str:
    value = str(path).strip().replace("\\", "/")
    if not value:
        raise ValueError("domain path must not be empty")
    return posixpath.normpath(value)


def parse_domain_teacher_map(spec: str | None) -> Dict[str, str]:
    result: Dict[str, str] = {}
    if not spec:
        return result
    for raw_entry in str(spec).split(","):
        entry = raw_entry.strip()
        if not entry:
            continue
        domain, separator, checkpoint = entry.partition("=")
        if not separator or not domain.strip() or not checkpoint.strip():
            raise ValueError(
                "domain teacher entries must use TRAIN_DATA_PATH=CHECKPOINT"
            )
        key = normalize_domain_path(domain)
        if key in result:
            raise ValueError(f"duplicate domain teacher mapping: {key}")
        result[key] = checkpoint.strip()
    return result


def parse_domain_schedule(spec: str | None) -> List[str]:
    if not spec:
        return []
    return [
        normalize_domain_path(item)
        for item in str(spec).split(",")
        if item.strip()
    ]


def resolve_domain_schedule(
    configured_domains: Iterable[str], schedule: Sequence[str]
) -> List[str]:
    configured = {normalize_domain_path(path) for path in configured_domains}
    result = [normalize_domain_path(path) for path in schedule]
    missing = sorted(set(result) - configured)
    if missing:
        raise ValueError(
            "scheduled domain is not present in --train-domain-mixture: "
            + ", ".join(missing)
        )
    return result
