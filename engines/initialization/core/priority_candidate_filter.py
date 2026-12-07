"""Priority-guided candidate filtering helpers.

These helpers are label-free: they use only geometric relation to the current
track and other confirmed tracks, so they can run at train and evaluation time
without GT identity leakage.
"""

from dataclasses import dataclass
from typing import Iterable, List


@dataclass
class PriorityCandidateFilterResult:
    keep_mask: List[bool]
    score_penalties: List[float]
    risky_count: int


def compute_priority_candidate_filter(
    current_distances: Iterable[float],
    competitor_distances: Iterable[float],
    mode: str = "off",
    risk_radius: float = 1.5,
    margin: float = 0.5,
    penalty: float = 2.5,
) -> PriorityCandidateFilterResult:
    """Find candidates likely to steal another confirmed track.

    A candidate is considered risky when it is inside another confirmed track's
    local neighborhood and is clearly closer to that competitor than to the
    current track prediction.
    """
    current = [float(value) for value in current_distances]
    competitor = [float(value) for value in competitor_distances]
    if len(current) != len(competitor):
        raise ValueError("current_distances and competitor_distances must have the same length")
    if mode not in {"off", "soft", "hard"}:
        raise ValueError(f"Unknown priority candidate filter mode: {mode}")

    keep_mask = [True] * len(current)
    score_penalties = [0.0] * len(current)
    if mode == "off" or not current:
        return PriorityCandidateFilterResult(keep_mask, score_penalties, 0)

    risky = [
        other < risk_radius and other + margin < own
        for own, other in zip(current, competitor)
    ]
    risky_count = sum(1 for item in risky if item)

    if mode == "soft":
        for idx, is_risky in enumerate(risky):
            if is_risky:
                severity = max(0.0, (risk_radius - competitor[idx]) / max(1e-6, risk_radius))
                score_penalties[idx] = float(penalty) * (1.0 + severity)
    elif mode == "hard":
        proposed_keep = [not item for item in risky]
        if any(proposed_keep):
            keep_mask = proposed_keep

    return PriorityCandidateFilterResult(keep_mask, score_penalties, risky_count)
