"""Small helpers for collecting transitions for a joint domain PPO update."""

from __future__ import annotations

from typing import Dict, Iterable, List


def build_transition_context(domain_path: str, teacher_kl_coef: float, imitation_anchor_coef: float) -> Dict[str, object]:
    return {
        "domain_path": domain_path,
        "teacher_kl_coef": float(teacher_kl_coef),
        "imitation_anchor_coef": float(imitation_anchor_coef),
    }


def run_joint_update(*args, **kwargs):
    """Compatibility hook kept for checkpoints/scripts that import this helper."""
    return None
