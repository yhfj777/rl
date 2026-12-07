#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Reward variants applied once to each transition's final reward.

T0/T05/T2 scale r_traj by 0, 0.5 or 2 and adjust the total by the same amount.
N1 removes the valid-candidate rejection multiplier (5 for confirmed tracks,
4 otherwise), using the recorded pre-update state and branch metadata.
FULL leaves the reward unchanged.

Values must be finite, and the residual between the total and component sum
is preserved. Repeated application raises RewardAdapterError.
"""
from __future__ import annotations

import math

TRAJ = "r_traj"
NONE = "r_none"

ALPHAS = {"T0": 0.0, "T05": 0.5, "T2": 2.0}
CONFIRMED_REJECT_MULTIPLIER = 5.0
UNCONFIRMED_REJECT_MULTIPLIER = 4.0
RESIDUAL_ATOL = 1e-9
REJECT_BRANCH = "reject_with_valid_candidates"


class RewardAdapterError(RuntimeError):
    pass


def expected_multiplier(confirmed_before_update):
    return CONFIRMED_REJECT_MULTIPLIER if confirmed_before_update else \
        UNCONFIRMED_REJECT_MULTIPLIER


def _finite(value, name):
    try:
        f = float(value)
    except (TypeError, ValueError):
        raise RewardAdapterError("%s is not a number: %r" % (name, value))
    if not math.isfinite(f):
        raise RewardAdapterError("%s is not finite: %r" % (name, value))
    return f


def _check_components(components, name):
    if components is None:
        raise RewardAdapterError("%s is missing" % name)
    out = {}
    for k, v in components.items():
        out[k] = _finite(v, "%s[%r]" % (name, k))
    return out


def apply_reward_variant(r_full, components_full, variant, *,
                         confirmed_before_update=None,
                         num_valid_candidates=None,
                         valid_reject_multiplier_full=None,
                         reject_branch_source=None,
                         reward_adapter_applied=False):
    """Convert the final transition reward for one variant."""
    if reward_adapter_applied:
        raise RewardAdapterError(
            "reward adapter already applied to this transition; applying it again "
            "in a later minibatch would multiply alpha twice")
    if variant not in ("FULL", "T0", "T05", "T2", "N1"):
        raise RewardAdapterError("unknown variant %r" % (variant,))

    r_full_f = _finite(r_full, "r_full")
    comp_full = _check_components(components_full, "components_full")
    comp_used = dict(comp_full)
    detail = {}

    if variant == "FULL":
        r_used = r_full_f
    elif variant in ALPHAS:
        alpha = ALPHAS[variant]
        traj_full = comp_full.get(TRAJ, 0.0)
        comp_used[TRAJ] = alpha * traj_full
        r_used = r_full_f + (alpha - 1.0) * traj_full
        detail = {"alpha": alpha, "r_traj_full": traj_full}
    else:  # N1
        none_full = comp_full.get(NONE, 0.0)
        # N1 applies only to rejection with valid candidates.
        if reject_branch_source is None:
            raise RewardAdapterError(
                "N1 requires reject_branch_source; the adapter must not guess whether "
                "this r_none came from the reject-with-valid-candidates branch")
        if str(reject_branch_source) != REJECT_BRANCH:
            r_used = r_full_f
            detail = {"multiplier": None, "r_none_full": none_full,
                      "branch": str(reject_branch_source),
                      "applied": False,
                      "why": "r_none does not come from the reject branch, left unchanged"}
        else:
            if confirmed_before_update is None:
                raise RewardAdapterError(
                    "N1 requires the pre-update confirmed state; it must be read at "
                    "reward time and not inferred from updated track state")
            if num_valid_candidates is None:
                raise RewardAdapterError("N1 requires num_valid_candidates")
            num_valid = int(num_valid_candidates)
            if num_valid > 0:
                m = expected_multiplier(bool(confirmed_before_update))
                if valid_reject_multiplier_full is None:
                    raise RewardAdapterError(
                        "N1 requires the actually applied reject multiplier; the "
                        "adapter must not assume 5/4")
                applied = _finite(valid_reject_multiplier_full,
                                  "valid_reject_multiplier_full")
                if applied != m:
                    raise RewardAdapterError(
                        "archived reject multiplier %r does not match the specified %r"
                        % (applied, m))
                none_used = none_full / m
                comp_used[NONE] = none_used
                r_used = r_full_f + none_used - none_full
                detail = {"multiplier": m, "r_none_full": none_full,
                          "confirmed_before_update": bool(confirmed_before_update),
                          "branch": str(reject_branch_source), "applied": True}
            else:
                r_used = r_full_f
                detail = {"multiplier": None, "r_none_full": none_full,
                          "confirmed_before_update": bool(confirmed_before_update),
                          "branch": str(reject_branch_source), "applied": False,
                          "why": "no valid candidate on this transition"}

    r_used = _finite(r_used, "reward_used")
    comp_used = _check_components(comp_used, "components_used")
    residual_full = r_full_f - math.fsum(comp_full.values())
    residual_used = r_used - math.fsum(comp_used.values())
    residual_full = _finite(residual_full, "residual_full")
    residual_used = _finite(residual_used, "residual_used")
    if abs(residual_used - residual_full) > RESIDUAL_ATOL:
        raise RewardAdapterError(
            "residual changed: full=%r used=%r (the adapter must not redistribute it)"
            % (residual_full, residual_used))

    return {
        "variant": variant,
        "reward_used": r_used,
        "components_used": comp_used,
        "components_full": comp_full,
        "residual_full": residual_full,
        "residual_used": residual_used,
        "reward_adapter_applied": True,
        "variant_signature": "%s|alpha=%s|m=%s|branch=%s" % (
            variant, detail.get("alpha", "-"), detail.get("multiplier", "-"),
            detail.get("branch", "-")),
        "detail": detail,
    }
