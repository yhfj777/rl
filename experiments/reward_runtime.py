"""Apply reward variants after reward aggregation and before GAE.

The input includes continuation rewards and delayed trajectory terms.
Reward containers are copied; model inputs, actions and GT are passed through.
"""

from collections import Counter
from collections.abc import Mapping
import hashlib
import json
import math
from numbers import Integral

if __package__:
    from .reward_adapter import (
        ALPHAS, REJECT_BRANCH, RESIDUAL_ATOL, RewardAdapterError, apply_reward_variant,
    )
else:
    from reward_adapter import (
        ALPHAS, REJECT_BRANCH, RESIDUAL_ATOL, RewardAdapterError, apply_reward_variant,
    )


COMPONENT_KEYS = ("r_id", "r_physics", "r_traj", "r_compete", "r_none")
VARIANTS = ("FULL", "H0", "T0", "T05", "T2", "N1")
INFO_KEYS = ("reward_info", "info")


def _finite(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RewardAdapterError("%s must be finite numeric data" % name) from exc
    if not math.isfinite(number):
        raise RewardAdapterError("%s is not finite" % name)
    return number


def _sum(values, name):
    try:
        return _finite(math.fsum(values), name)
    except (OverflowError, ValueError) as exc:
        raise RewardAdapterError("%s overflowed" % name) from exc


def _components(value, name):
    if not isinstance(value, Mapping):
        raise RewardAdapterError("%s is missing or not a mapping" % name)
    if any(not isinstance(key, str) for key in value):
        raise RewardAdapterError("%s keys must be strings" % name)
    return {key: _finite(number, "%s[%s]" % (name, key)) for key, number in value.items()}


def _infos(row):
    infos = []
    for key in INFO_KEYS:
        info = row.get(key)
        if info is not None:
            if not isinstance(info, Mapping):
                raise RewardAdapterError("%s must be a mapping" % key)
            infos.append(info)
    return infos


def _metadata(infos):
    candidates = [info["ablation_reward_metadata"] for info in infos
                  if "ablation_reward_metadata" in info]
    if not candidates or any(not isinstance(value, Mapping) for value in candidates):
        raise RewardAdapterError("N1 requires reward-time ablation_reward_metadata")
    metadata = dict(candidates[0])
    if any(dict(other) != metadata for other in candidates[1:]):
        raise RewardAdapterError("conflicting reward-time ablation_reward_metadata")
    source = metadata.get("reject_branch_source")
    if not isinstance(source, str) or not source:
        raise RewardAdapterError("N1 requires a nonempty reject_branch_source")
    confirmed = metadata.get("confirmed_before_update")
    count = metadata.get("num_valid_candidates")
    multiplier = metadata.get("valid_reject_multiplier_full")
    if source == REJECT_BRANCH and (confirmed is None or count is None):
        raise RewardAdapterError("N1 requires confirmed_before_update and num_valid_candidates")
    if confirmed is not None and not isinstance(confirmed, bool):
        raise RewardAdapterError("confirmed_before_update must be a reward-time boolean")
    if count is not None and (
        isinstance(count, bool) or not isinstance(count, Integral) or count < 0
    ):
        raise RewardAdapterError("num_valid_candidates must be a nonnegative integer")
    if source == REJECT_BRANCH and count > 0 and multiplier is None:
        raise RewardAdapterError("N1 requires the actual valid_reject_multiplier_full")
    if multiplier is not None:
        multiplier = _finite(multiplier, "valid_reject_multiplier_full")
    return {
        "confirmed_before_update": confirmed,
        "num_valid_candidates": int(count) if count is not None else None,
        "valid_reject_multiplier_full": multiplier,
        "reject_branch_source": source,
    }


def _check_full_snapshot(row, reward, components):
    if "reward_full" in row and _finite(row["reward_full"], "reward_full") != reward:
        raise RewardAdapterError("reward_full differs from the final boundary reward")
    if "components_full" in row and _components(row["components_full"], "components_full") != components:
        raise RewardAdapterError("components_full differs from the final boundary components")
    residual = _finite(reward - _sum(components.values(), "component total"), "residual_full")
    if "residual_full" in row:
        stored = _finite(row["residual_full"], "stored residual_full")
        if abs(stored - residual) > RESIDUAL_ATOL:
            raise RewardAdapterError("stored full residual differs from the final boundary")


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _check_duplicate(row, seen_objects, seen_identities):
    if id(row) in seen_objects:
        raise RewardAdapterError("duplicate transition object in reward batch")
    seen_objects.add(id(row))
    for key in ("transition_identity", "f2_identity"):
        identity = row.get(key)
        if identity is not None:
            try:
                token = (key, _json(identity))
            except (TypeError, ValueError) as exc:
                raise RewardAdapterError("%s must be serializable" % key) from exc
            if token in seen_identities:
                raise RewardAdapterError("duplicate %s in reward batch" % key)
            seen_identities.add(token)


def adapt_transitions(rows, config):
    """Return transition copies and a JSON-serializable conversion record.

    FULL/H0 preserve all input fields. Other variants mark converted rows to
    detect repeated application. Reward snapshots use separate dictionaries.
    """
    variant = (config.get("ablation_variant", "FULL") if isinstance(config, Mapping)
               else getattr(config, "ablation_variant", "FULL"))
    if variant not in VARIANTS:
        raise RewardAdapterError("unknown ablation variant %r" % (variant,))
    reward_variant = "FULL" if variant == "H0" else variant
    originals = list(rows)
    results, conversions = [], []
    events, signatures = Counter(), Counter()
    full_digest, used_digest = hashlib.sha256(), hashlib.sha256()
    seen_objects, seen_identities = set(), set()

    for index, row in enumerate(originals):
        try:
            if not isinstance(row, Mapping):
                raise RewardAdapterError("transition must be a mapping")
            _check_duplicate(row, seen_objects, seen_identities)
            infos = _infos(row)
            if row.get("reward_adapter_applied", False) or any(
                info.get("reward_adapter_applied", False) for info in infos
            ):
                raise RewardAdapterError("reward adapter already applied to this transition")
            if "reward" not in row:
                raise RewardAdapterError("final transition reward is missing")
            reward = _finite(row["reward"], "reward")
            components = _components(row.get("reward_components"), "reward_components")
            _check_full_snapshot(row, reward, components)
            if reward_variant in ALPHAS and "r_traj" not in components:
                raise RewardAdapterError("final r_traj component is missing")
            metadata = _metadata(infos) if reward_variant == "N1" else {}
            if metadata.get("reject_branch_source") == REJECT_BRANCH and "r_none" not in components:
                raise RewardAdapterError("final reject r_none component is missing")
            conversion = apply_reward_variant(reward, components, reward_variant, **metadata)
            result = dict(row)
            if reward_variant != "FULL":
                result.update(
                    reward=conversion["reward_used"],
                    reward_full=reward,
                    reward_components=dict(conversion["components_used"]),
                    components_full=dict(conversion["components_full"]),
                    residual_full=conversion["residual_full"],
                    residual_used=conversion["residual_used"],
                    reward_adapter_applied=True,
                    variant_signature=conversion["variant_signature"],
                    ablation_reward_detail=dict(conversion["detail"]),
                )
                for key in INFO_KEYS:
                    if row.get(key) is not None:
                        info = dict(row[key])
                        info["reward_components"] = dict(conversion["components_used"])
                        info["reward_adapter_applied"] = True
                        if isinstance(info.get("ablation_reward_metadata"), Mapping):
                            info["ablation_reward_metadata"] = dict(info["ablation_reward_metadata"])
                        result[key] = info
            event = next((info["action"] for info in infos if "action" in info), "unknown")
            events[str(event)] += 1
            signatures[conversion["variant_signature"]] += 1
            full_digest.update((_json({"reward": reward, "components": components}) + "\n").encode("utf-8"))
            used_digest.update((_json({"reward": conversion["reward_used"],
                                      "components": conversion["components_used"]}) + "\n").encode("utf-8"))
            conversions.append(conversion)
            results.append(result)
        except (RewardAdapterError, OverflowError, ValueError, TypeError) as exc:
            raise RewardAdapterError("transition %d: %s" % (index, exc)) from exc

    keys = set(COMPONENT_KEYS)
    for conversion in conversions:
        keys.update(conversion["components_full"])
        keys.update(conversion["components_used"])
    totals = {}
    for kind in ("full", "used"):
        totals[kind] = {
            key: _sum((conversion["components_" + kind].get(key, 0.0)
                       for conversion in conversions), "%s %s total" % (kind, key))
            for key in sorted(keys)
        }
    errors = [conversion["residual_used"] - conversion["residual_full"] for conversion in conversions]
    audit = {
        "variant": variant,
        "reward_variant": reward_variant,
        "count": len(results),
        "adapted_count": len(results) if reward_variant != "FULL" else 0,
        "changed_count": sum(conversion["reward_used"] != float(row["reward"]) or
                             conversion["components_used"] != conversion["components_full"]
                             for row, conversion in zip(originals, conversions)),
        "reward_full_total": _sum((float(row["reward"]) for row in originals), "reward_full_total"),
        "reward_used_total": _sum((float(row["reward"]) for row in results), "reward_used_total"),
        "components_full_totals": totals["full"],
        "components_used_totals": totals["used"],
        "residual_full_total": _sum((value["residual_full"] for value in conversions), "residual_full_total"),
        "residual_used_total": _sum((value["residual_used"] for value in conversions), "residual_used_total"),
        "residual_error_max": max((abs(error) for error in errors), default=0.0),
        "residual_error_total": _sum(errors, "residual_error_total"),
        "counts_by_event": dict(sorted(events.items())),
        "signatures": dict(sorted(signatures.items())),
        "full_signature": full_digest.hexdigest(),
        "used_signature": used_digest.hexdigest(),
    }
    return results, audit
