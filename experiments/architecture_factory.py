#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Construct FULL, single-head attention, pooling and history-MLP networks.

A1 changes the attention head count. AP replaces candidate attention with
mean pooling and an MLP while retaining the residual normalization stages.
HM replaces the recurrent history encoder with a fixed-window MLP.
Each architecture is initialized independently and carries metadata for strict
checkpoint compatibility checks.
"""
from __future__ import annotations

import torch
import torch.nn as nn

STRUCTURES = ("FULL", "A1", "AP", "HM")
AP_HIDDEN = 683  # Candidate pooling MLP: 1024 -> 683 -> 512.
HM_HIDDEN = 293  # History MLP: 10240 -> 293 -> 512.


class ArchitectureError(RuntimeError):
    pass


class APAttention(nn.Module):
    """Fixed candidate pooling + MLP, capacity-matched to the 4-head attention."""

    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = None                 # marks "not an attention module"
        self.pool_to_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, AP_HIDDEN),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(AP_HIDDEN, hidden_dim),
        )
        # the same feed-forward / normalisation stages as the original module
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, query: torch.Tensor, key_value: torch.Tensor) -> torch.Tensor:
        if query.dim() == 2:
            query = query.unsqueeze(1)
        q = query.squeeze(1)
        p = key_value.mean(dim=1)                      # fixed pooling over candidates
        a = self.pool_to_mlp(torch.cat([q, p], dim=-1))
        output = self.layer_norm(a + q)
        output = self.layer_norm(self.feed_forward(output) + output)
        return output


class WindowHistoryEncoder(nn.Module):
    """20-frame window MLP replacing the two-layer GRU; no cross-decision memory."""

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 2,
                 dropout: float = 0.1, window: int = 20):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.window = window
        self.window_mlp = nn.Sequential(
            nn.Linear(input_dim * window, HM_HIDDEN),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(HM_HIDDEN, hidden_dim),
        )
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, hidden=None):
        batch, seq_len, _ = x.shape
        if seq_len != self.window:
            raise ArchitectureError(
                "HM expects a %d-frame window, got %d" % (self.window, seq_len))
        flat = x.reshape(batch, seq_len * x.shape[-1])
        state = self.layer_norm(self.window_mlp(flat))          # (batch, hidden)
        zeros = torch.zeros(batch, seq_len, self.hidden_dim, device=x.device,
                            dtype=x.dtype)
        output = torch.cat([zeros[:, :-1, :], state.unsqueeze(1)], dim=1)
        dummy_hidden = self.init_hidden(batch, x.device)
        return output, dummy_hidden

    def init_hidden(self, batch_size: int, device) -> torch.Tensor:
        return torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)


def count_parameters(module) -> int:
    return sum(p.numel() for p in module.parameters())


def build_network(structure: str, network_factory):
    """Build a PPONetwork through the caller's factory, then apply the structure.

    `network_factory()` must return a freshly constructed PPONetwork so that no
    structure can start from FULL weights.
    """
    if structure not in STRUCTURES:
        raise ArchitectureError("unknown structure %r" % (structure,))
    net = network_factory()
    if structure == "FULL":
        pass
    elif structure == "A1":
        from core.network import AttentionModule
        net.attention = AttentionModule(net.hidden_dim, num_heads=1)
    elif structure == "AP":
        net.attention = APAttention(net.hidden_dim)
    elif structure == "HM":
        net.trajectory_gru = WindowHistoryEncoder(
            net.gru_hidden_dim, net.gru_hidden_dim, net.trajectory_gru.num_layers,
            window=net.max_history_frames)
    net.structure = structure
    net.structure_metadata = {
        "structure": structure,
        "hidden_dim": net.hidden_dim,
        "gru_hidden_dim": net.gru_hidden_dim,
        "num_heads": getattr(net.attention, "num_heads", None),
        "history_module": type(net.trajectory_gru).__name__,
        "attention_module": type(net.attention).__name__,
        "parameter_count": count_parameters(net),
        "ap_hidden": AP_HIDDEN if structure == "AP" else None,
        "hm_hidden": HM_HIDDEN if structure == "HM" else None,
    }
    return net


def assert_structure(net, expected: str):
    """Strict-load guard: a checkpoint's structure must match the factory's."""
    meta = getattr(net, "structure_metadata", None)
    if not meta:
        raise ArchitectureError("network carries no structure metadata")
    if meta["structure"] != expected:
        raise ArchitectureError(
            "structure mismatch: checkpoint says %r, factory built %r"
            % (meta["structure"], expected))
    if meta["hidden_dim"] != net.hidden_dim:
        raise ArchitectureError("hidden_dim mismatch")
    if expected == "A1" and meta["num_heads"] != 1:
        raise ArchitectureError("A1 must have num_heads=1")
    if expected == "AP" and "MultiheadAttention" in str(type(net.attention)):
        raise ArchitectureError("AP must not contain MultiheadAttention")
    if expected == "HM" and isinstance(net.trajectory_gru, nn.GRU):
        raise ArchitectureError("HM must not contain a GRU")
    return True


def structure_summary(net) -> dict:
    meta = dict(net.structure_metadata)
    meta["total_parameters"] = count_parameters(net)
    meta["attention_parameters"] = count_parameters(net.attention)
    meta["history_parameters"] = count_parameters(net.trajectory_gru)
    return meta
