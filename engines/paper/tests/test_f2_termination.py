#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Termination recording, tail recovery and rollout accounting tests."""
from __future__ import annotations

import hashlib
import os
import random
import sys
import unittest

import numpy as np
import torch

TREE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TREE not in sys.path:
    sys.path.insert(0, TREE)

from core.agent import AgentManager  # noqa: E402

DATA = os.environ.get("TRACKING_TEST_DATA", "data/hard")
CKPT = os.environ.get("TRACKING_TEST_CHECKPOINT", "checkpoints/initialization.pt")


def make_manager():
    manager = AgentManager(max_history_frames=4, max_agents=16, device=torch.device("cpu"))
    return manager


def add_transitions(agent, count, offset=0.0):
    """Record `count` synthetic transitions on the agent, returning the recorded values."""
    recorded = []
    for i in range(count):
        action = (i + 1) % 17
        reward = float(i) + offset
        value = torch.tensor([0.5 + 0.1 * i])
        log_prob = torch.tensor([-0.25 - 0.01 * i])
        state = {"history_positions": torch.full((2, 2), float(i) + offset),
                 "action_mask": torch.ones(17, dtype=torch.bool)}
        info = {"immediate_reward": reward, "tag": f"t{i}"}
        agent.record_transition(action=action, reward=reward, value=value, log_prob=log_prob,
                                done=False, state_dict=state, reward_info=info)
        recorded.append({"action": action, "reward": reward, "log_prob": float(log_prob),
                         "value": float(value), "state": state, "info": info})
    return recorded


class F2TerminationTests(unittest.TestCase):

    def test_01_all_pending_recovered_on_removal(self):
        manager = make_manager()
        manager.begin_episode(0, enabled=True)
        a1 = manager.create_agent()
        add_transitions(a1, 3)
        a1.last_collected_idx = 1                      # one decision already collected
        a2 = manager.create_agent()
        add_transitions(a2, 2)                         # nothing collected yet

        manager.remove_agent(a1.track_id)
        manager.remove_agent(a2.track_id)
        recovered = manager.drain_terminated(0)

        self.assertEqual(len(recovered), 4, "all uncollected records must be recovered")
        self.assertEqual({r["agent_id"] for r in recovered}, {a1.track_id, a2.track_id})
        self.assertEqual(sorted(r["decision_index"] for r in recovered
                                if r["agent_id"] == a1.track_id), [1, 2])
        self.assertEqual(sorted(r["decision_index"] for r in recovered
                                if r["agent_id"] == a2.track_id), [0, 1])
        # exactly one terminal mark per removed track, and it is the last recorded one
        for agent_id, total in ((a1.track_id, 3), (a2.track_id, 2)):
            terminals = [r for r in recovered if r["agent_id"] == agent_id and r["terminated"]]
            self.assertEqual(len(terminals), 1, "exactly one terminal mark per track")
            self.assertEqual(terminals[0]["decision_index"], total - 1)
        # nothing may be collected twice through the active path
        self.assertEqual(a1.last_collected_idx, 3)
        self.assertEqual(a2.last_collected_idx, 2)

    def test_02_no_duplicates_and_second_drain_empty(self):
        manager = make_manager()
        manager.begin_episode(0, enabled=True)
        agent = manager.create_agent()
        add_transitions(agent, 2)
        manager.remove_agent(agent.track_id)

        first = manager.drain_terminated(0)
        second = manager.drain_terminated(0)
        self.assertEqual(len(first), 2)
        self.assertEqual(second, [], "a second drain must return nothing")

        identities = [r["f2_identity"] for r in first]
        self.assertEqual(len(identities), len(set(identities)), "identities must be unique")

        # Repeated collection of the same range returns no additional transitions.
        agent.last_collected_idx = 0
        manager.terminated_buffer = []
        again = manager._f2_snapshot_pending_tail(agent)
        self.assertEqual(again, [], "already-drained identities must not be re-snapshotted")
        self.assertGreaterEqual(manager.terminated_duplicate_total, 1)

        # an agent with nothing pending produces nothing
        empty_agent = manager.create_agent()
        add_transitions(empty_agent, 1)
        empty_agent.last_collected_idx = 1
        manager.remove_agent(empty_agent.track_id)
        self.assertEqual(manager.drain_terminated(0), [])

    def test_03_last_transition_marked_and_values_unchanged(self):
        manager = make_manager()
        manager.begin_episode(3, enabled=True)
        agent = manager.create_agent()
        recorded = add_transitions(agent, 3)
        # mutate the live buffers after recording: snapshots must not follow this
        for index in range(3):
            agent.rewards[index] = 999.0
            agent.actions[index] = 16
            agent.states[index]["history_positions"] = torch.full((2, 2), -7.0)

        manager.remove_agent(agent.track_id)
        recovered = manager.drain_terminated(3)
        self.assertEqual(len(recovered), 3)
        for index, snapshot in enumerate(recovered):
            self.assertFalse(snapshot["done"], "F2 does not change done semantics")
            self.assertEqual(snapshot["terminated"], index == 2)
            self.assertEqual(snapshot["episode_index"], 3)
            self.assertEqual(snapshot["decision_index"], index)
            # Snapshots contain values at removal time and own their state tensors.
            self.assertEqual(snapshot["action"], 16)
            self.assertEqual(snapshot["reward"], 999.0)
        before = recovered[0]["state"]["history_positions"].clone()
        agent.states[0]["history_positions"] = torch.full((2, 2), 12345.0)
        self.assertTrue(torch.equal(before, recovered[0]["state"]["history_positions"]),
                        "snapshot state must be a clone, not a live reference")

    def test_03b_snapshot_matches_original_when_not_mutated(self):
        manager = make_manager()
        manager.begin_episode(0, enabled=True)
        agent = manager.create_agent()
        recorded = add_transitions(agent, 2)
        manager.remove_agent(agent.track_id)
        recovered = manager.drain_terminated(0)
        for snapshot, original in zip(recovered, recorded):
            self.assertEqual(snapshot["action"], original["action"])
            self.assertEqual(snapshot["reward"], original["reward"])
            self.assertAlmostEqual(float(snapshot["log_prob"]), original["log_prob"], places=6)
            self.assertAlmostEqual(float(snapshot["value"]), original["value"], places=6)
            self.assertTrue(torch.equal(snapshot["state"]["history_positions"],
                                        original["state"]["history_positions"]))
            self.assertEqual(snapshot["reward_info"], original["info"])

    def test_04_boundary_cases(self):
        # (a) removal right at an update boundary with one pending decision
        manager = make_manager()
        manager.begin_episode(0, enabled=True)
        agent = manager.create_agent()
        add_transitions(agent, 5)
        agent.last_collected_idx = 4
        manager.remove_agent(agent.track_id)
        recovered = manager.drain_terminated(0)
        self.assertEqual(len(recovered), 1)
        self.assertTrue(recovered[0]["terminated"])
        self.assertEqual(recovered[0]["decision_index"], 4)

        # (b) removal at the very end of an episode (same code path; episode index differs)
        manager.begin_episode(1, enabled=True)
        agent = manager.create_agent()
        add_transitions(agent, 2)
        manager.remove_agent(agent.track_id)
        self.assertEqual(len(manager.drain_terminated(1)), 2)

        # (c) removal of an agent with no transitions at all
        manager.begin_episode(2, enabled=True)
        silent = manager.create_agent()
        manager.remove_agent(silent.track_id)
        self.assertEqual(manager.drain_terminated(2), [])

        # A fully collected track has no pending transitions.
        manager.begin_episode(3, enabled=True)
        agent = manager.create_agent()
        add_transitions(agent, 3)
        agent.last_collected_idx = 3
        manager.remove_agent(agent.track_id)
        self.assertEqual(manager.drain_terminated(3), [],
                         "F2 records nothing when the tail is empty (documented boundary)")

    def test_05_no_cross_episode_mixing(self):
        manager = make_manager()
        manager.begin_episode(0, enabled=True)
        first = manager.create_agent()
        add_transitions(first, 2)
        manager.remove_agent(first.track_id)
        first_id = first.track_id

        # Agent IDs restart at 1 each episode.
        manager.reset()
        manager.begin_episode(1, enabled=True)
        second = manager.create_agent()
        add_transitions(second, 3)
        manager.remove_agent(second.track_id)
        second_id = second.track_id
        self.assertEqual(first_id, second_id, "this code base reuses agent ids after reset()")

        episode_one = manager.drain_terminated(1)
        self.assertEqual(len(episode_one), 3)
        self.assertTrue(all(r["episode_index"] == 1 for r in episode_one))
        self.assertTrue(all(r["f2_identity"][0] == 1 for r in episode_one))
        # reset()/begin_episode cleared the previous episode's records.
        self.assertEqual(manager.drain_terminated(0), [])
        identities = {r["f2_identity"] for r in episode_one}
        self.assertEqual(len(identities), 3)

    # ---------------- integration: short real rollout ----------------
    def _short_rollout(self, f2_on, frames=6):
        from core.environment import TrackingEnvironment
        from core.network import SharedPPOAgent
        from core.agent import TrackingAgent

        config = _tiny_config()
        tracking_config = _tracking_config()
        agent = SharedPPOAgent(config, torch.device("cpu"))
        checkpoint = torch.load(CKPT, map_location="cpu", weights_only=False)
        agent.network.load_state_dict(checkpoint["agent_state_dict"], strict=False)

        logged = []
        orig_record = TrackingAgent.record_transition

        def record_wrapper(self, action, reward, value, log_prob, done, state_dict=None,
                           reward_info=None, *a, **kw):
            logged.append((int(getattr(self, "track_id", -1)), int(action), float(reward)))
            return orig_record(self, action, reward, value, log_prob, done, state_dict,
                               reward_info, *a, **kw)

        TrackingAgent.record_transition = record_wrapper
        try:
            env = TrackingEnvironment(data_path=f"{DATA}/train_tracks.csv", ppo_config=config,
                                      tracking_config=tracking_config,
                                      device=torch.device("cpu"), eval_mode=False)
            env.reset(frame_idx=0)
            env.agent_manager.begin_episode(0, enabled=f2_on)
            collected, recovered_all = [], []
            lifecycle = []
            for _ in range(frames):
                agent.eval_mode()
                _, _, done, info = env.step(agent)
                actions = [(int(a["agent_id"]), int(a["action"])) for a in info.get("actions", [])]
                lifecycle.append((len(actions), len(env.agent_manager.active_agents)))
                for agent_id, tracking_agent in env.agent_manager.active_agents.items():
                    num_rewards = len(tracking_agent.rewards)
                    if num_rewards <= 0:
                        continue
                    start_idx = getattr(tracking_agent, "last_collected_idx", 0)
                    for i in range(start_idx, num_rewards):
                        collected.append((agent_id, i))
                    tracking_agent.last_collected_idx = num_rewards
                if f2_on:
                    recovered_all.extend(env.agent_manager.drain_terminated(0))
                if done:
                    break
            recovered_all.extend(env.agent_manager.drain_terminated(0))
            rng = (hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()[:16],
                   hashlib.sha256(np.asarray(random.getstate()[1]).tobytes()).hexdigest()[:16],
                   hashlib.sha256(np.asarray(np.random.get_state()[1]).tobytes()).hexdigest()[:16])
        finally:
            TrackingAgent.record_transition = orig_record
        return {"logged": logged, "collected": collected, "recovered": recovered_all,
                "lifecycle": lifecycle, "rng": rng}

    def test_06_short_rollout_zero_behaviour_difference(self):
        if not os.path.isfile(f"{DATA}/train_tracks.csv") or not os.path.isfile(CKPT):
            self.skipTest("training data or checkpoint unavailable")
        torch.manual_seed(1234)
        random.seed(1234)
        np.random.seed(1234)
        off = self._short_rollout(f2_on=False)
        torch.manual_seed(1234)
        random.seed(1234)
        np.random.seed(1234)
        on = self._short_rollout(f2_on=True)

        self.assertEqual(off["logged"], on["logged"],
                         "F2 must not change actions, rewards or which decisions are recorded")
        self.assertEqual(off["lifecycle"], on["lifecycle"],
                         "F2 must not change the lifecycle / active-agent counts")
        self.assertEqual(off["rng"], on["rng"], "F2 must not consume extra RNG")

        recorded = len(off["logged"])
        collected_off = len(off["collected"])
        collected_on = len(on["collected"])
        recovered = len(on["recovered"])
        self.assertEqual(len(on["logged"]), recorded,
                         "F2 must not change which decisions are recorded")
        self.assertEqual(off["recovered"], [], "F2 off must recover nothing")
        self.assertEqual(collected_on, collected_off,
                         "the active-agent collection path is unchanged by F2")
        self.assertLess(collected_off, recorded,
                        "the original path loses recorded transitions (bug reproduced)")
        self.assertEqual(len(on["logged"]), collected_on + recovered,
                         "with F2 on: recorded = active-collected + recovered (accounting identity)")
        identities = [r["f2_identity"] for r in on["recovered"]]
        self.assertEqual(len(identities), len(set(identities)), "no duplicate recovery")
        terminals = [r for r in on["recovered"] if r["terminated"]]
        removed_agents = {r["agent_id"] for r in on["recovered"]}
        self.assertEqual(len(terminals), len(removed_agents),
                         "exactly one terminal mark per removed track with a pending tail")


def _tiny_config():
    from config.config import PPOConfig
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
    return config


def _tracking_config():
    from config.config import TrackingConfig
    tracking = TrackingConfig()
    tracking.observation_truth_mode = "label_blind"
    return tracking


if __name__ == "__main__":
    unittest.main(verbosity=2)
