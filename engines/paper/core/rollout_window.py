"""Rollout window validation, successor values and per-track GAE."""
import math
from collections import defaultdict


def grouped_rows(transitions):
    groups = defaultdict(list)
    for index, row in enumerate(transitions):
        identity = (row["episode_index"], row["agent_id"], row["decision_index"])
        if tuple(row["transition_identity"]) != identity:
            raise ValueError("F3 inconsistent decision identity: %r" % (identity,))
        groups[identity[:2]].append((index, row))
    for rows in groups.values():
        decisions = [row["decision_index"] for _, row in rows]
        if any(b != a + 1 for a, b in zip(decisions, decisions[1:])):
            raise ValueError("F3 duplicate, reordered or missing decision: %r" % decisions)
        if any(is_terminal(row) for _, row in rows[:-1]):
            raise ValueError("F3 terminal decision inside a live track group")
    return groups


def is_terminal(row):
    return bool(row.get("terminated", False) or row.get("done", False))


def seal_window(transitions, successors, policy_version):
    """Validate the complete window before attaching any boundary metadata."""
    groups = grouped_rows(transitions)
    assignments = []
    counts = {"terminal_tails": 0, "bootstrap_tails": 0, "unique_samples": len(transitions)}
    missing = []
    for key, rows in groups.items():
        if any(row.get("policy_version") != policy_version for _, row in rows):
            raise ValueError("F3 sample policy version mismatch: %r" % (key,))
        for position, (_, row) in enumerate(rows):
            terminal = is_terminal(row)
            tail = position == len(rows) - 1
            if terminal:
                next_value, bootstrap, trace = 0.0, 0.0, 0.0
                counts["terminal_tails"] += 1
            elif not tail:
                next_value = float(rows[position + 1][1]["value"].detach().item())
                bootstrap, trace = 1.0, 1.0
            else:
                successor = successors.get(key)
                if successor is None:
                    missing.append(tuple(row["transition_identity"]))
                    continue
                if successor.get("policy_version") != policy_version:
                    raise ValueError("F3 successor policy version mismatch: %r" % (key,))
                next_value = float(successor["value"])
                bootstrap, trace = 1.0, 0.0
                counts["bootstrap_tails"] += 1
            if not math.isfinite(next_value):
                raise ValueError("F3 nonfinite successor value: %r" % (key,))
            assignments.append((row, next_value, bootstrap, trace))
    if missing:
        raise ValueError("F3 missing successor for %d nonterminal tails: %r" %
                         (len(missing), missing[:30]))
    for row, next_value, bootstrap, trace in assignments:
        row.update(next_value=next_value, bootstrap_mask=bootstrap, trace_mask=trace,
                   boundary_policy_version=policy_version)
    return counts


def compute_window_gae(transitions, gamma, lam, device):
    import torch

    advantages = torch.empty(len(transitions), dtype=torch.float32, device=device)
    returns = torch.empty_like(advantages)
    for rows in grouped_rows(transitions).values():
        gae = 0.0
        for index, row in reversed(rows):
            required = ("next_value", "bootstrap_mask", "trace_mask", "boundary_policy_version")
            if any(key not in row for key in required):
                raise ValueError("F3 successor boundary was not sealed")
            if row["boundary_policy_version"] != row["policy_version"]:
                raise ValueError("F3 boundary policy version mismatch")
            value = float(row["value"].detach().item())
            delta = float(row["reward"]) + gamma * row["bootstrap_mask"] * row["next_value"] - value
            gae = delta + gamma * lam * row["trace_mask"] * gae
            if not math.isfinite(gae):
                raise ValueError("F3 nonfinite advantage")
            advantages[index] = gae
            returns[index] = gae + value
    return advantages, returns


def successor_values(agent, pending, episode, policy_version):
    """Evaluate successor values while preserving RNG and network training states."""
    import random
    import numpy as np
    import torch

    if not pending:
        return {}
    states = [item["state_dict"] for item in pending]
    network = agent.network
    modes = [(module, module.training) for module in network.modules()]
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    cuda_devices = [agent.device.index or 0] if agent.device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
            network.eval()
            keys = ("history_positions", "history_velocities",
                    "candidate_features", "status_features")
            batch = {key: torch.stack([state[key] for state in states]) for key in keys}
            hidden = torch.cat([
                state["hidden_state"] if state.get("hidden_state") is not None
                else agent.get_init_hidden(1) for state in states
            ], dim=1).contiguous()
            context = {}
            for key in ("global_summary", "central_neighbors", "central_neighbor_mask"):
                if key in states[0]:
                    context[key] = torch.stack([state[key] for state in states])
            output, _ = network(
                batch["history_positions"], batch["history_velocities"],
                batch["candidate_features"], batch["status_features"],
                hidden, **context)
            values = output.value.detach().cpu().reshape(-1).tolist()
            if len(values) != len(pending) or not all(math.isfinite(v) for v in values):
                raise ValueError("F3 invalid successor value batch")
            return {
                (int(episode), int(item["tracking_agent"].track_id)):
                    {"value": value, "policy_version": policy_version}
                for item, value in zip(pending, values)
            }
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        for module, training in modes:
            module.training = training
