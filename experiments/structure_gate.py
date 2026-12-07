#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Verify architecture metadata and optimizer parameter bindings.

FULL and A1 have identical tensor shapes, so strict tensor loading alone cannot
distinguish them. Checkpoint metadata is checked before loading. Optimizers are
bound to the constructed architecture and checked against trainable parameters.
Legacy checkpoints require a SHA-256 registry entry.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from itertools import chain

import torch

SIDECAR_SUFFIX = ".structure.json"
METADATA_KEYS = (
    "structure", "hidden_dim", "gru_hidden_dim", "num_heads", "history_module",
    "attention_module", "parameter_count", "ap_hidden", "hm_hidden",
)
PARAMETERS = {"FULL": 8231700, "A1": 8231700, "AP": 8231359, "HM": 8230969}


class StructureGateError(RuntimeError):
    pass


def structure_payload(net) -> dict:
    meta = getattr(net, "structure_metadata", None)
    if not meta:
        raise StructureGateError("network carries no structure_metadata")
    return dict(meta)


def sidecar_path(checkpoint_path: str) -> str:
    return checkpoint_path + SIDECAR_SUFFIX


def save_checkpoint_with_structure(agent, checkpoint_path: str) -> str:
    """Save architecture metadata in the checkpoint and a JSON sidecar."""
    meta = structure_payload(agent.network)
    from core.status_schema import status_version
    torch.save({
        "status_feature_version": status_version(agent.config),
        "network_state_dict": agent.network.state_dict(),
        "agent_state_dict": agent.network.state_dict(),
        "optimizer_state_dict": agent.optimizer.state_dict(),
        "config": agent.config,
        "structure_metadata": meta,
    }, checkpoint_path)
    with open(sidecar_path(checkpoint_path), "w") as h:
        json.dump(meta, h, indent=1, sort_keys=True)
    return checkpoint_path


def read_structure_metadata(checkpoint_path: str, registry_csv=None,
                            expected_structure="FULL") -> dict:
    side = sidecar_path(checkpoint_path)
    try:
        ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise StructureGateError("cannot read checkpoint: %s" % checkpoint_path) from exc
    embedded = ck.get("structure_metadata") if isinstance(ck, dict) else None
    if isinstance(embedded, dict):
        missing = [key for key in METADATA_KEYS if key not in embedded]
        if missing:
            raise StructureGateError("incomplete embedded metadata: %r" % missing)
        name = embedded["structure"]
        if name not in PARAMETERS:
            raise StructureGateError("unknown embedded structure: %r" % name)
        expected_heads = 1 if name == "A1" else None if name == "AP" else 4
        expected_history = "WindowHistoryEncoder" if name == "HM" else "TrajectoryEncoder"
        expected_attention = "APAttention" if name == "AP" else "AttentionModule"
        if (embedded["num_heads"] != expected_heads
                or embedded["history_module"] != expected_history
                or embedded["attention_module"] != expected_attention
                or embedded["parameter_count"] != PARAMETERS[name]
                or embedded["hidden_dim"] != 512 or embedded["gru_hidden_dim"] != 512
                or embedded["ap_hidden"] != (683 if name == "AP" else None)
                or embedded["hm_hidden"] != (293 if name == "HM" else None)):
            raise StructureGateError("embedded structure fields are inconsistent")
        if os.path.isfile(side):
            with open(side) as handle:
                side_metadata = json.load(handle)
            if any(side_metadata.get(key) != embedded[key] for key in METADATA_KEYS):
                raise StructureGateError("embedded metadata and sidecar disagree")
        return dict(embedded)
    if registry_csv:
        association = authenticate_legacy_checkpoint(
            checkpoint_path, registry_csv, expected_structure)
        return dict(association["structure_metadata"])
    raise StructureGateError(
        "checkpoint has no embedded structure metadata and no authenticated registry; "
        "an unbound sidecar cannot authenticate weights")


def assert_checkpoint_structure(checkpoint_path: str, expected: str, log=None,
                                registry_csv=None) -> dict:
    """Check architecture compatibility before loading weights or creating the optimizer."""
    meta = read_structure_metadata(checkpoint_path, registry_csv, expected)
    got = meta.get("structure")
    if log is not None:
        log.append(("gate", checkpoint_path, got, expected))
    if got != expected:
        raise StructureGateError(
            "structure mismatch for %s: checkpoint says %r, requested %r (rejected "
            "before any tensor load and before optimizer creation)"
            % (checkpoint_path, got, expected))
    return meta


validate_checkpoint_structure = assert_checkpoint_structure


def make_optimizer(network, config):
    """Rebuild the production optimizer grouping over a given network."""
    actor_params = list(chain(
        network.history_encoder.parameters(),
        network.trajectory_gru.parameters(),
        network.candidate_encoder.parameters(),
        network.status_encoder.parameters(),
        network.attention.parameters(),
        network.fusion_fc.parameters(),
        network.policy_head.parameters(),
        network.aux_next_delta_head.parameters(),
    ))
    critic_params = list(network.value_head.parameters())
    if getattr(network, "central_value_head", None) is not None:
        critic_params.extend(network.central_value_head.parameters())
    if getattr(network, "neighbor_encoder", None) is not None:
        critic_params.extend(network.neighbor_encoder.parameters())
    return torch.optim.AdamW([
        {"params": actor_params, "lr": config.lr_actor, "name": "actor"},
        {"params": critic_params, "lr": config.lr_critic, "name": "critic"},
    ])


def verify_optimizer_binding(agent, log=None) -> dict:
    """Every trainable network parameter must be owned by the optimizer."""
    bound = [p for group in agent.optimizer.param_groups for p in group["params"]]
    bound_ids = {id(p) for p in bound}
    trainable = [p for p in agent.network.parameters() if p.requires_grad]
    missing = [p for p in trainable if id(p) not in bound_ids]
    foreign = [p for p in bound if not any(p is q for q in agent.network.parameters())]
    info = {
        "n_optimizer_tensors": len(bound),
        "n_trainable_network_tensors": len(trainable),
        "n_missing_from_optimizer": len(missing),
        "n_foreign_in_optimizer": len(foreign),
        "coverage": (len(trainable) - len(missing)) / max(1, len(trainable)),
        "lr_groups": [{"name": g.get("name"), "lr": g["lr"], "n": len(g["params"])}
                      for g in agent.optimizer.param_groups],
    }
    if log is not None:
        log.append(("binding", info))
    if missing:
        raise StructureGateError(
            "%d trainable network tensors are not in the optimizer; the optimizer "
            "would not update them" % len(missing))
    if foreign:
        raise StructureGateError(
            "%d optimizer tensors do not belong to the network" % len(foreign))
    if len(bound_ids) != len(bound):
        raise StructureGateError("optimizer owns duplicate parameter tensors")
    return info


def build_agent_for_structure(structure: str, config, device, network_factory,
                              agent_class):
    """Construct the requested architecture and bind its optimizer."""
    from architecture_factory import assert_structure, build_network
    requested = getattr(config, "ablation_structure", structure)
    if requested != structure:
        raise StructureGateError("configuration and requested structure disagree")
    agent = agent_class(
        config, device,
        network_factory=lambda **kwargs: build_network(structure, network_factory))
    agent.structure_metadata = structure_payload(agent.network)
    assert_structure(agent.network, structure)
    verify_optimizer_binding(agent)
    return agent


def load_checkpoint_with_gate(agent, checkpoint_path: str, expected: str, log=None,
                              registry_csv=None) -> dict:
    from core.status_schema import assert_status_checkpoint
    assert_status_checkpoint(checkpoint_path, agent.config)
    live = structure_payload(agent.network)
    if live["structure"] != expected:
        if log is not None:
            log.append(("gate", checkpoint_path, live["structure"], expected))
        raise StructureGateError("live network and requested structure disagree")
    verify_optimizer_binding(agent)
    meta = assert_checkpoint_structure(
        checkpoint_path, expected, log=log, registry_csv=registry_csv)
    if meta.get("origin") != "legacy_registry_authenticated":
        if any(live.get(key) != meta.get(key) for key in METADATA_KEYS):
            raise StructureGateError("live network and checkpoint metadata disagree")
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ck.get("agent_state_dict") or ck.get("network_state_dict")
    if state is None:
        raise StructureGateError("checkpoint %s carries no state dict" % checkpoint_path)
    if log is not None:
        log.append(("load", checkpoint_path, expected))
    agent.network.load_state_dict(state, strict=True)
    verify_optimizer_binding(agent)
    return meta


def authenticate_legacy_checkpoint(checkpoint_path: str, registry_csv: str,
                                   expected_structure: str = "FULL"):
    """Verify a legacy checkpoint's SHA-256 and return its registry metadata."""
    import hashlib

    def sha(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for c in iter(lambda: f.read(1 << 22), b""):
                h.update(c)
        return h.hexdigest()

    if not os.path.isfile(registry_csv):
        raise StructureGateError("registry not found: %s" % registry_csv)
    want = str(Path(checkpoint_path).resolve())
    with open(registry_csv, newline="") as h:
        for row in csv.DictReader(h):
            if str(Path(row["path"]).resolve()) != want:
                continue
            actual = sha(checkpoint_path)
            if actual != row["sha256"]:
                raise StructureGateError(
                    "legacy checkpoint sha256 mismatch for %s" % checkpoint_path)
            if not row.get("recorded_source") or row.get("recorded_sha256") != actual:
                raise StructureGateError(
                    "legacy checkpoint disagrees with its recorded evaluation hash")
            if row.get("strict_load_ok", "").lower() != "true":
                raise StructureGateError("registry does not attest strict loading")
            if row.get("architecture") != expected_structure:
                raise StructureGateError(
                    "legacy checkpoint architecture %r != %r"
                    % (row["architecture"], expected_structure))
            return {
                "checkpoint": checkpoint_path, "sha256": actual,
                "authenticated_by": os.path.abspath(registry_csv),
                "registry_model_key": row.get("model_key"),
                "recorded_source": row.get("recorded_source"),
                "structure_metadata": {"structure": expected_structure,
                                       "origin": "legacy_registry_authenticated"},
                "note": "legacy checkpoint: structure comes from the verified registry "
                        "row, not from embedded metadata; the old archive is untouched",
            }
    raise StructureGateError("checkpoint %s is not present in the registry" % checkpoint_path)
