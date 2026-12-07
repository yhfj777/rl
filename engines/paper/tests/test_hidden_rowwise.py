#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Test identity and hidden-state alignment across collected transition rows."""
from __future__ import annotations

import os
import sys
import types
import unittest
from types import SimpleNamespace

import torch

TREE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TREE not in sys.path:
    sys.path.insert(0, TREE)

from config.config import PPOConfig, TrackingConfig  # noqa: E402
from core.network import SharedPPOAgent  # noqa: E402
from core.ppo import PPOLearner  # noqa: E402
from train import PPOTrainer  # noqa: E402


def make_config(**overrides):
    config = PPOConfig()
    config.num_candidates = 16
    config.batch_policy_inference = True
    config.max_distance = 10.0
    config.max_velocity_diff = 3.5
    config.enable_physics_action_mask = True
    config.teacher_kl_coef = 0.0
    config.imitation_anchor_coef = 0.0
    config.f1_attention_dropout_fix = False
    config.f2_termination_record = False
    config.f3_hidden_rowwise = False
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def make_agent(config):
    agent = SharedPPOAgent(config, torch.device("cpu"))
    return agent


def make_state(seed, candidates=4):
    generator = torch.Generator().manual_seed(seed)
    return {
        "history_positions": torch.rand(6, 2, generator=generator),
        "history_velocities": torch.rand(6, 2, generator=generator),
        # candidate_total_dim is 8 in PPONetwork
        "candidate_features": torch.rand(candidates, 8, generator=generator),
        "status_features": torch.rand(4, generator=generator),
        "action_mask": torch.cat([torch.ones(candidates, dtype=torch.bool),
                                  torch.ones(16 - candidates, dtype=torch.bool),
                                  torch.ones(1, dtype=torch.bool)]),
    }


def make_hidden(seed, layers=2, dim=512):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(layers, 1, dim, generator=generator)


def make_transition(index, with_hidden, episode=0, agent_id=1, seed=None):
    state = make_state(seed if seed is not None else index)
    if with_hidden:
        state["hidden_state"] = make_hidden(index)
    return {
        "agent_id": agent_id,
        "episode_index": episode,
        "decision_index": index,
        "transition_identity": (episode, agent_id, index),
        "action": index % 17,
        "reward": 0.5,
        "value": torch.tensor([0.25]),
        "log_prob": torch.tensor([-0.5]),
        "done": False,
        "state": state,
    }


def fake_trainer(config, agent):
    """Bind the F3h methods onto a lightweight holder (no data/trainer construction)."""
    holder = SimpleNamespace(ppo_config=config, agent=agent)
    holder._f3h_normalise_hidden = types.MethodType(PPOTrainer._f3h_normalise_hidden, holder)
    holder._f3h_rowwise_hidden_states = types.MethodType(
        PPOTrainer._f3h_rowwise_hidden_states, holder)
    return holder


class HiddenRowwiseTests(unittest.TestCase):

    def setUp(self):
        self.config = make_config()
        self.agent = make_agent(self.config)

    def _call(self, transitions, states, config=None):
        holder = fake_trainer(config or self.config, self.agent)
        return holder._f3h_rowwise_hidden_states(transitions, states)

    def test_01_row_order_preserved_with_mixed_missing(self):
        config = make_config(f3_hidden_rowwise=True)
        flags = [True, False, True, False, True]
        transitions = [make_transition(i, flags[i]) for i in range(len(flags))]
        states = [t["state"] for t in transitions]
        tensor = self._call(transitions, states, config)

        layers = 2
        dim = 512
        self.assertEqual(list(tensor.shape), [len(flags), layers, dim],
                         "one row per transition, batch-first layout")
        init = self.agent.get_init_hidden(1).detach().cpu()
        for index, flag in enumerate(flags):
            row = tensor[index]
            if flag:
                self.assertTrue(torch.equal(row, states[index]["hidden_state"].squeeze(1)),
                                "row %d must carry that transition's own hidden" % index)
            else:
                self.assertTrue(torch.equal(row, torch.zeros_like(row)),
                                "row %d must be the init hidden (zeros)" % index)
            # no shifting: a row's content must not equal another row's hidden
            if flag:
                for other in range(len(flags)):
                    if other != index and flags[other]:
                        self.assertFalse(torch.equal(row, states[other]["hidden_state"]))

    def test_02_flag_off_original_rule(self):
        # With the flag off, hidden states are read only from top-level fields.
        transitions = [make_transition(i, True) for i in range(3)]
        for transition in transitions:
            transition.pop("hidden_state", None)
        states = [t["state"] for t in transitions]
        self.assertIsNone(self._call(transitions, states, make_config(f3_hidden_rowwise=False)),
                          "flag off must keep the original all-or-nothing rule")
        # With the flag on, nested state dictionaries supply the hidden states.
        tensor = self._call(transitions, states, make_config(f3_hidden_rowwise=True))
        self.assertEqual(list(tensor.shape), [3, 2, 512])
        for index, transition in enumerate(transitions):
            self.assertTrue(torch.equal(tensor[index],
                                        transition["state"]["hidden_state"].squeeze(1)))
        # The flag-off layout is [batch, layers, 1, hidden].
        # Rowwise collection uses [batch, layers, hidden].
        transitions = [make_transition(i, True) for i in range(3)]
        for transition in transitions:
            transition["hidden_state"] = transition["state"]["hidden_state"]
        original = self._call(transitions, [t["state"] for t in transitions],
                              make_config(f3_hidden_rowwise=False))
        self.assertEqual(list(original.shape), [3, 2, 1, 512])
        self.assertTrue(torch.equal(original[1], transitions[1]["hidden_state"]))

    def test_03_live_and_recovered_paths_are_consistent(self):
        config = make_config(f3_hidden_rowwise=True, f2_termination_record=True)
        live = make_transition(3, True, episode=0, agent_id=7)
        # what F2's snapshot produces for the same decision (same fields, cloned state)
        recovered = {
            "f2_identity": (0, 7, 3),
            "episode_index": 0,
            "agent_id": 7,
            "decision_index": 3,
            "action": live["action"],
            "reward": live["reward"],
            "value": live["value"],
            "log_prob": live["log_prob"],
            "done": False,
            "reward_info": {},
            "terminated": True,
            "termination_reason": "removed_with_pending_transition",
            "state": {k: (v.clone() if hasattr(v, "detach") else v)
                      for k, v in live["state"].items()},
        }
        for key in ("episode_index", "agent_id", "decision_index"):
            self.assertEqual(recovered[key], live[key],
                             "identity field %s must match on both paths" % key)
        self.assertEqual(set(recovered["state"].keys()), set(live["state"].keys()),
                         "state layout must match on both paths")
        tensor = self._call([live, recovered], [live["state"], recovered["state"]], config)
        self.assertTrue(torch.equal(tensor[0], tensor[1]),
                        "the same decision must produce the same hidden row on both paths")

    def test_04_layout_variants_are_normalised(self):
        config = make_config(f3_hidden_rowwise=True)
        base = make_state(9)
        variants = [
            ("2d", torch.rand(2, 512, generator=torch.Generator().manual_seed(1)), False),
            ("layer_first", torch.rand(2, 1, 512, generator=torch.Generator().manual_seed(2)), False),
            ("batch_first", torch.rand(1, 2, 512, generator=torch.Generator().manual_seed(3)), True),
        ]
        for name, hidden, batch_first in variants:
            state = dict(base)
            state["hidden_state"] = hidden
            transition = {"agent_id": 1, "episode_index": 0, "decision_index": 0,
                          "state": state, "action": 0, "reward": 0.0,
                          "value": torch.tensor([0.0]), "log_prob": torch.tensor([0.0]),
                          "done": False}
            tensor = self._call([transition], [state], config)
            self.assertEqual(list(tensor.shape), [1, 2, 512], "%s must normalise" % name)
            expected = hidden.transpose(0, 1).squeeze(1) if batch_first else hidden.squeeze(-2) \
                if hidden.dim() == 3 else hidden
            self.assertTrue(torch.equal(tensor[0], expected),
                            "%s must map to [layers, hidden] per row" % name)

    def test_05_multiple_agents_and_episode_reset(self):
        config = make_config(f3_hidden_rowwise=True)
        transitions = []
        for agent_id in (1, 2, 3):
            for decision in range(2):
                transitions.append(make_transition(decision, with_hidden=(agent_id != 2),
                                                   episode=1, agent_id=agent_id))
        states = [t["state"] for t in transitions]
        tensor = self._call(transitions, states, config)
        self.assertEqual(tensor.shape[0], 6)
        for index, transition in enumerate(transitions):
            if transition["agent_id"] == 2:
                self.assertTrue(torch.equal(tensor[index], torch.zeros_like(tensor[index])),
                                "rows without hidden after a reset must be zeros")
        # episode identity must not leak between rows of the same agent id
        identities = {t["transition_identity"] for t in transitions}
        self.assertEqual(len(identities), 6)

    def test_06_different_gru_dimensions_and_layers(self):
        for layers, dim in ((1, 32), (2, 64), (3, 128)):
            config = make_config(f3_hidden_rowwise=True)
            config.gru_hidden_dim = dim
            config.hidden_dim = dim
            config.num_layers = layers
            agent = make_agent(config)
            hidden = torch.rand(layers, 1, dim, generator=torch.Generator().manual_seed(4))
            state = make_state(11)
            state["hidden_state"] = hidden
            transition = {"agent_id": 1, "episode_index": 0, "decision_index": 0,
                          "state": state, "action": 0, "reward": 0.0,
                          "value": torch.tensor([0.0]), "log_prob": torch.tensor([0.0]),
                          "done": False}
            fake_self = fake_trainer(config, agent)
            no_hidden = {"agent_id": 1, "episode_index": 0, "decision_index": 1,
                         "state": make_state(12), "action": 0, "reward": 0.0,
                         "value": torch.tensor([0.0]), "log_prob": torch.tensor([0.0]),
                         "done": False}
            tensor = fake_self._f3h_rowwise_hidden_states(
                [transition, no_hidden], [state, no_hidden["state"]])
            self.assertEqual(list(tensor.shape), [2, layers, dim])
            self.assertTrue(torch.equal(tensor[0], hidden.squeeze(1)))
            self.assertTrue(torch.equal(tensor[1], torch.zeros_like(tensor[1])))

    def test_07_ppo_update_accepts_rowwise_hidden(self):
        config = make_config(f3_hidden_rowwise=True, teacher_kl_coef=0.02)
        agent = make_agent(config)
        learner = PPOLearner(agent, config, torch.device("cpu"))
        teacher = make_agent(config)
        learner.teacher_agent = teacher

        count = 12
        transitions = [make_transition(i, with_hidden=(i % 2 == 0)) for i in range(count)]
        states = [t["state"] for t in transitions]
        tensor = fake_trainer(config, agent)._f3h_rowwise_hidden_states(transitions, states)
        self.assertEqual(tensor.shape[0], count)

        actions = torch.tensor([t["action"] for t in transitions], dtype=torch.long)
        old_log_probs = torch.tensor([float(t["log_prob"]) for t in transitions])
        old_values = torch.tensor([float(t["value"]) for t in transitions])
        advantages = torch.zeros(count)
        returns = torch.zeros(count)

        calls = {"backward": 0, "step": 0}
        original_backward, original_step = torch.Tensor.backward, torch.optim.Optimizer.step
        torch.Tensor.backward = lambda *a, **kw: calls.__setitem__("backward",
                                                                   calls["backward"] + 1)
        torch.optim.Optimizer.step = lambda *a, **kw: calls.__setitem__("step", calls["step"] + 1)
        try:
            info = learner.ppo_update(
                states, actions, old_log_probs, advantages, returns,
                old_values=old_values, hidden_states=tensor,
                transition_domains=[None] * count,
                teacher_agents_by_domain={}, teacher_kl_coefficients=[0.02] * count,
                imitation_anchor_coefficients=[0.0] * count,
                supervised_labels=None, use_value_loss=True, episode=0)
        finally:
            torch.Tensor.backward, torch.optim.Optimizer.step = original_backward, original_step
        self.assertGreaterEqual(info["num_updates"], 3,
                                "the update must run at least one minibatch per epoch")
        self.assertGreaterEqual(calls["backward"], 1)
        self.assertTrue(all(v == v for v in (info["policy_loss"], info["value_loss"])))
        print("\n  [test_07] num_updates=%s num_kl_checks=%s policy_loss=%.4f value_loss=%.4f "
              "teacher_kl_loss=%.6f"
              % (info["num_updates"], info.get("num_kl_checks", -1), info["policy_loss"],
                 info["value_loss"], info.get("teacher_kl_loss", float("nan"))))


    def test_08_malformed_layouts_raise(self):
        config = make_config(f3_hidden_rowwise=True)
        base = make_state(21)
        cases = {
            "4d": torch.rand(2, 1, 1, 512, generator=torch.Generator().manual_seed(31)),
            "batch_extent_gt_1": torch.rand(3, 2, 512, generator=torch.Generator().manual_seed(32)),
            "empty_layer_dim": torch.rand(0, 1, 512, generator=torch.Generator().manual_seed(33)),
        }
        for name, hidden in cases.items():
            state = dict(base)
            state["hidden_state"] = hidden
            transition = {"agent_id": 1, "episode_index": 0, "decision_index": 0,
                          "state": state, "action": 0, "reward": 0.0,
                          "value": torch.tensor([0.0]), "log_prob": torch.tensor([0.0]),
                          "done": False}
            with self.assertRaises(ValueError, msg="%s must raise, not be silently cut" % name):
                self._call([transition], [state], config)

    def test_09_row_count_mismatch_raises(self):
        config = make_config(f3_hidden_rowwise=True)
        transitions = [make_transition(i, True) for i in range(3)]
        states = [t["state"] for t in transitions]
        with self.assertRaises(ValueError):
            self._call(transitions, states[:2], config)
        tensor = self._call(transitions, states, config)
        self.assertEqual(tensor.shape[0], 3)

    def test_10_conflicting_top_and_inner_hidden_raise(self):
        config = make_config(f3_hidden_rowwise=True)
        transition = make_transition(0, True)
        transition["hidden_state"] = torch.zeros_like(transition["state"]["hidden_state"])
        with self.assertRaises(ValueError):
            self._call([transition], [transition["state"]], config)

        transition["hidden_state"] = transition["state"]["hidden_state"].clone()
        fake_self = fake_trainer(config, self.agent)
        tensor = fake_self._f3h_rowwise_hidden_states([transition], [transition["state"]])
        self.assertTrue(torch.equal(tensor[0],
                                    transition["state"]["hidden_state"].squeeze(1)))
        self.assertEqual(fake_self._f3h_hidden_stats["duplicate_consistent"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
