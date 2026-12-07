"""Utilities for balanced multi-domain PPO training."""

from dataclasses import dataclass
import random
from typing import List, Optional, Sequence


@dataclass(frozen=True)
class TrainingDomain:
    path: str
    weight: float


def parse_training_mixture(spec: Optional[str], default_path: str) -> List[TrainingDomain]:
    if not spec:
        return [TrainingDomain(default_path, 1.0)]
    domains: List[TrainingDomain] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid training-domain entry {item!r}; expected PATH=WEIGHT")
        path, raw_weight = item.rsplit("=", 1)
        path = path.strip()
        try:
            weight = float(raw_weight)
        except ValueError as exc:
            raise ValueError(f"Invalid training-domain weight {raw_weight!r}") from exc
        if not path or weight <= 0:
            raise ValueError("Training-domain paths must be non-empty and weights must be > 0")
        domains.append(TrainingDomain(path, weight))
    if not domains:
        raise ValueError("Training-domain mixture is empty")
    return domains


def choose_training_domain(domains: Sequence[TrainingDomain], rng: Optional[random.Random] = None) -> TrainingDomain:
    if not domains:
        raise ValueError("At least one training domain is required")
    chooser = rng or random
    return chooser.choices(list(domains), weights=[d.weight for d in domains], k=1)[0]
