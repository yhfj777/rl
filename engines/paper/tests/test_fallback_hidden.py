#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Test hidden-state alignment and policy records after fallback arbitration."""
from __future__ import annotations

import hashlib
import os
import random
import sys
import unittest
from types import SimpleNamespace

import numpy as np
import torch

TREE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TREE not in sys.path:
    sys.path.insert(0, TREE)

from config.config import PPOConfig, TrackingConfig  # noqa: E402
from core.agent import TrackingAgent  # noqa: E402
from core.network import SharedPPOAgent  # noqa: E402
from train import PPOTrainer  # noqa: E402

DATA = os.environ.get("TRACKING_TEST_DATA", "data/hard")
CKPT = os.environ.get("TRACKING_TEST_CHECKPOINT", "checkpoints/initialization.pt")


def make_config(flag_on):
    config = PPOConfig()
    config.num_candidates = 16
    config.batch_policy_inference = True
    config.max_distance = 10.0
    config.max_velocity_diff = 3.5
    config.enable_physics_action_mask = True
    config.teacher_kl_coef = 0.0
    config.imitation_anchor_coef = 0.0
    config.f1_attention_dropout_fix = True      # F1 retained as the common basis
    config.f2_termination_record = True
    config.f3_hidden_rowwise = bool(flag_on)
    return config


def make_state(seed, candidates=4, with_hidden=True):
    generator = torch.Generator().manual_seed(seed)
    state = {
        "history_positions": torch.rand(6, 2, generator=generator),
        "history_velocities": torch.rand(6, 2, generator=generator),
        "candidate_features": torch.rand(candidates, 8, generator=generator),
        "status_features": torch.rand(4, generator=generator),
        "action_mask": torch.cat([torch.ones(candidates, dtype=torch.bool),
                                  torch.zeros(16 - candidates, dtype=torch.bool),
                                  torch.ones(1, dtype=torch.bool)]),
    }
    if with_hidden:
        state["hidden_state"] = torch.rand(2, 1, 512, generator=generator) * 0.5
    return state


def hash_tensor(tensor):
    return hashlib.sha256(tensor.detach().cpu().numpy().tobytes()).hexdigest()[:16]


class FallbackHiddenTests(unittest.TestCase):

    def setUp(self):
        self.config = make_config(True)
        self.agent = SharedPPOAgent(self.config, torch.device("cpu"))
        # Disable dropout for deterministic forward comparisons.
        self.agent.eval_mode()

    def test_01_wrapper_forwards_hidden_by_keyword(self):
        state = make_state(1)
        action = torch.tensor([3], dtype=torch.long)
        lp_none, value_none, entropy_none = self.agent.evaluate_actions(state, action)
        lp_hidden, value_hidden, entropy_hidden = self.agent.evaluate_actions(
            state, action, hidden_state=state["hidden_state"])
        reference_none = self.agent.network.evaluate_actions(
            state, action, hidden_state=None, return_output=False)
        reference_hidden = self.agent.network.evaluate_actions(
            state, action, hidden_state=state["hidden_state"], return_output=False)
        self.assertAlmostEqual(float(lp_none), float(reference_none[0]), places=6)
        self.assertAlmostEqual(float(lp_hidden), float(reference_hidden[0]), places=6)
        self.assertFalse(torch.equal(lp_none, lp_hidden),
                         "a non-zero hidden must change the result (otherwise the test is blind)")
        self.assertGreater(abs(float(lp_hidden) - float(lp_none)), 1e-6)

    def test_02_positional_third_argument_is_not_a_hidden_state(self):
        """The third positional argument controls output shape, not hidden state."""
        state = make_state(2)
        action = torch.tensor([1], dtype=torch.long)
        # A positional hidden tensor binds to return_output.
        with self.assertRaises(RuntimeError,
                               msg="a positionally passed hidden must NOT be accepted"):
            self.agent.evaluate_actions(state, action, state["hidden_state"])
        # Keyword arguments pass the hidden state to the network.
        lp_hidden = float(self.agent.evaluate_actions(
            state, action, hidden_state=state["hidden_state"])[0])
        lp_none = float(self.agent.evaluate_actions(state, action)[0])
        self.assertGreater(abs(lp_hidden - lp_none), 1e-6,
                           "the keyword form must actually use the hidden state")

    def _rollout(self, flag_on, frames=6):
        from core.environment import TrackingEnvironment

        config = make_config(flag_on)
        agent = SharedPPOAgent(config, torch.device("cpu"))
        checkpoint = torch.load(CKPT, map_location="cpu", weights_only=False)
        agent.network.load_state_dict(checkpoint["agent_state_dict"], strict=False)

        calls = []
        actions_log = []
        lifecycle = []
        sampled = []
        recorded = []
        orig = SharedPPOAgent.evaluate_actions
        orig_sample = SharedPPOAgent.get_actions_batch
        orig_record = TrackingAgent.record_transition

        def sample_wrapper(self, *args, **kwargs):
            result = orig_sample(self, *args, **kwargs)
            actions, log_probs, values, _ = result
            sampled.extend(zip(actions.detach().reshape(-1).tolist(),
                               log_probs.detach().reshape(-1).tolist(),
                               values.detach().reshape(-1).tolist()))
            return result

        def scalar(value):
            return float(value.detach().reshape(-1)[0]) if torch.is_tensor(value) else float(value)

        def record_wrapper(self, action, reward, value, log_prob, done, state_dict=None,
                           reward_info=None, *args, **kwargs):
            recorded.append({
                "policy": (int(action), scalar(log_prob), scalar(value)),
                "outcome": dict(reward_info or {}),
            })
            return orig_record(self, action, reward, value, log_prob, done,
                               state_dict, reward_info, *args, **kwargs)

        def wrapper(self, state_dict, action, return_output=False, hidden_state=None):
            inner = state_dict.get("hidden_state") if isinstance(state_dict, dict) else None
            record = {
                "state_has_hidden": inner is not None,
                "hidden_is_none": hidden_state is None,
                "hidden_matches_state": (hidden_state is not None and inner is not None
                                         and torch.equal(hidden_state, inner)),
                "return_output": bool(return_output),
            }
            out = orig(self, state_dict, action, return_output=return_output,
                       hidden_state=hidden_state)
            record["arity"] = len(out)
            calls.append(record)
            return out

        SharedPPOAgent.evaluate_actions = wrapper
        SharedPPOAgent.get_actions_batch = sample_wrapper
        TrackingAgent.record_transition = record_wrapper
        handed_states = []
        try:
            env = TrackingEnvironment(data_path=f"{DATA}/train_tracks.csv", ppo_config=config,
                                      tracking_config=TrackingConfig(),
                                      device=torch.device("cpu"), eval_mode=False)
            env.reset(frame_idx=0)
            env.agent_manager.begin_episode(0, enabled=True)
            for _ in range(frames):
                agent.eval_mode()
                _, _, done, info = env.step(agent)
                actions_log.extend((int(a["agent_id"]), int(a["action"]), round(float(a["reward"]), 6))
                                   for a in info.get("actions", []))
                lifecycle.append((len(info.get("actions", [])),
                                  len(env.agent_manager.active_agents)))
                handed_states.extend(
                    ta.hidden_state.clone() if ta.hidden_state is not None else None
                    for ta in env.agent_manager.active_agents.values())
                if done:
                    break
        finally:
            SharedPPOAgent.evaluate_actions = orig
            SharedPPOAgent.get_actions_batch = orig_sample
            TrackingAgent.record_transition = orig_record
        return {"calls": calls, "actions": actions_log, "lifecycle": lifecycle,
                "sampled": sampled, "recorded": recorded}

    def assert_policy_records_survive_arbitration(self, run):
        self.assertEqual(run["calls"], [],
                         "arbitration must not replace policy probabilities with a new forward")
        self.assertGreater(len(run["sampled"]), 0)
        self.assertEqual([row["policy"] for row in run["recorded"]], run["sampled"],
                         "stored actions, log probabilities and values must equal sampled outputs")
        fallback_rows = [row for row in run["recorded"]
                         if row["outcome"].get("fallback_used")]
        self.assertGreater(len(fallback_rows), 0, "the rollout must exercise fallback arbitration")
        for row in fallback_rows:
            action, log_prob, value = row["policy"]
            outcome = row["outcome"]
            self.assertTrue(outcome["action_rewritten"])
            self.assertEqual(outcome["rewrite_reason"], "fallback_second_chance")
            self.assertEqual(outcome["policy_action"], action)
            self.assertEqual(outcome["policy_log_prob"], log_prob)
            self.assertEqual(outcome["policy_value"], value)
            self.assertIn("executed_action", outcome)

    def test_03_fallback_preserves_sampled_policy_with_hidden_flag_on(self):
        if not os.path.isfile(CKPT):
            self.skipTest("checkpoint unavailable")
        torch.manual_seed(1234)
        run = self._rollout(flag_on=True)
        self.assert_policy_records_survive_arbitration(run)

    def test_04_fallback_preserves_sampled_policy_with_hidden_flag_off(self):
        if not os.path.isfile(CKPT):
            self.skipTest("checkpoint unavailable")
        torch.manual_seed(1234)
        run = self._rollout(flag_on=False)
        self.assert_policy_records_survive_arbitration(run)

    def test_05_stored_probability_follows_the_hidden_convention(self):
        if not os.path.isfile(CKPT):
            self.skipTest("checkpoint unavailable")
        from core.environment import TrackingEnvironment

        config = make_config(True)
        agent = SharedPPOAgent(config, torch.device("cpu"))
        checkpoint = torch.load(CKPT, map_location="cpu", weights_only=False)
        agent.network.load_state_dict(checkpoint["agent_state_dict"], strict=False)

        stored = []
        from core.agent import TrackingAgent
        orig_record = TrackingAgent.record_transition

        def record_wrapper(self, action, reward, value, log_prob, done, state_dict=None,
                           reward_info=None, *a, **kw):
            stored.append({"action": int(action), "log_prob": float(log_prob),
                           "state": {k: (v.clone() if hasattr(v, "detach") else v)
                                     for k, v in (state_dict or {}).items()}})
            return orig_record(self, action, reward, value, log_prob, done, state_dict,
                               reward_info, *a, **kw)

        TrackingAgent.record_transition = record_wrapper
        try:
            env = TrackingEnvironment(data_path=f"{DATA}/train_tracks.csv", ppo_config=config,
                                      tracking_config=TrackingConfig(),
                                      device=torch.device("cpu"), eval_mode=False)
            env.reset(frame_idx=0)
            env.agent_manager.begin_episode(0, enabled=True)
            for _ in range(4):
                agent.eval_mode()
                _, _, done, _info = env.step(agent)
                if done:
                    break
        finally:
            TrackingAgent.record_transition = orig_record

        agent.network.eval()
        with torch.no_grad():
            rows = [r for r in stored if r["state"].get("hidden_state") is not None]
            self.assertGreater(len(rows), 0)
            with_hidden, without_hidden = [], []
            for row in rows[:80]:
                action = torch.tensor([row["action"]], dtype=torch.long)
                lp_hidden = float(agent.evaluate_actions(
                    row["state"], action, hidden_state=row["state"]["hidden_state"])[0])
                lp_none = float(agent.evaluate_actions(row["state"], action)[0])
                with_hidden.append(abs(lp_hidden - row["log_prob"]))
                without_hidden.append(abs(lp_none - row["log_prob"]))
            mean_with = sum(with_hidden) / len(with_hidden)
            mean_without = sum(without_hidden) / len(without_hidden)
        self.assertLess(mean_with, 1e-3,
                        "the stored probability must follow the with-hidden convention")
        self.assertLess(mean_with, mean_without,
                        "dropping the incoming hidden must deviate more than keeping it")

    def test_06_no_memory_advance_and_behaviour_identity(self):
        if not os.path.isfile(CKPT):
            self.skipTest("checkpoint unavailable")
        # (a) an evaluate_actions call must not touch the tracking agent's carried hidden
        tracker = TrackingAgent(track_id=1, gt_track_id=-1, max_history_frames=4,
                                device=torch.device("cpu"))
        tracker.set_hidden_state(torch.rand(2, 1, 32))
        before = hash_tensor(tracker.hidden_state)
        state = make_state(5)
        state["hidden_state"] = torch.rand(2, 1, 512)
        self.agent.evaluate_actions(state, torch.tensor([0], dtype=torch.long),
                                    hidden_state=state["hidden_state"])
        self.assertEqual(before, hash_tensor(tracker.hidden_state),
                         "the fallback recompute must not advance the agent memory")
        # (b) flag off vs on: same actions, same lifecycle
        torch.manual_seed(7); random.seed(7); np.random.seed(7)
        off = self._rollout(flag_on=False)
        torch.manual_seed(7); random.seed(7); np.random.seed(7)
        on = self._rollout(flag_on=True)
        self.assertEqual(off["actions"], on["actions"],
                         "the fallback hidden convention must not change actions or rewards")
        self.assertEqual(off["lifecycle"], on["lifecycle"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
