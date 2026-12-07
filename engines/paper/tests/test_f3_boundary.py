"""Pre-action timing and value-only evaluation contracts on the real modules."""
import copy
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.config import PPOConfig, TrackingConfig
from core.environment import TrackingEnvironment
from core.network import SharedPPOAgent
from core.agent import Detection
from train import PPOTrainer


class BoundaryTests(unittest.TestCase):
    def test_step_forwards_boundary_without_sampling_itself(self):
        env = TrackingEnvironment.__new__(TrackingEnvironment)
        callback = object()
        with patch.object(env, "_step_parallel", return_value="prepared") as step:
            result = env.step(None, before_policy=callback, observation_only=True)
        self.assertEqual(result, "prepared")
        step.assert_called_once_with(None, before_policy=callback, observation_only=True)

    def make_env(self):
        # Reuse the real loader with synthetic train data, not val/test.
        import tempfile
        import csv
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "train.csv"
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            for frame in range(1, 6):
                for ident in range(1, 5):
                    writer.writerow([frame, ident, ident * 20 + frame * .2,
                                     ident * 20, .2, 0, 1, 1, 1])
        config = PPOConfig()
        config.num_candidates = 16
        config.batch_policy_inference = True
        config.f3_hidden_rowwise = True
        config.f3_successor_bootstrap = True
        config.f2_termination_record = True
        config.train_block_confirmed_switch_update = False
        env = TrackingEnvironment(str(path), config, TrackingConfig(), torch.device("cpu"))
        agent = SharedPPOAgent(config, torch.device("cpu"))
        agent.eval_mode()
        env.reset()
        env.agent_manager.begin_episode(0, True)
        return env, agent

    def test_observation_boundary_does_not_sample_or_advance_frame(self):
        env, agent = self.make_env()
        before = env.current_frame_idx
        callbacks = []
        with patch.object(agent, "get_actions_batch", side_effect=AssertionError("sampled")), \
             patch.object(agent, "get_action", side_effect=AssertionError("sampled")):
            result = env.step(
                agent, before_policy=lambda items: callbacks.append(len(items)),
                observation_only=True)
        self.assertIsNone(result)
        self.assertEqual(env.current_frame_idx, before)
        self.assertEqual(len(callbacks), 1)
        self.assertGreater(callbacks[0], 0)
        self.assertTrue(all(not a.rewards for a in env.agent_manager.all_agents.values()))

    def test_readonly_values_preserve_modes_rng_memory_and_weights(self):
        from core.rollout_window import successor_values
        env, agent = self.make_env()
        pending = []
        env.step(agent, before_policy=lambda items: pending.extend(items),
                 observation_only=True)
        agent.network.train()
        for item in pending:
            item["state_dict"]["hidden_state"] = agent.get_init_hidden(1) + .3
        rng = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
        weights = copy.deepcopy(agent.network.state_dict())
        states = copy.deepcopy([item["state_dict"] for item in pending])
        result = successor_values(agent, pending, episode=0, policy_version=3)
        self.assertEqual(set(result), {(0, p["tracking_agent"].track_id) for p in pending})
        self.assertTrue(all(v["policy_version"] == 3 for v in result.values()))
        self.assertEqual(random.getstate(), rng[0])
        self.assertTrue(np.array_equal(np.random.get_state()[1], rng[1][1]))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng[2]))
        self.assertTrue(agent.network.training)
        for key, value in agent.network.state_dict().items():
            self.assertTrue(torch.equal(value, weights[key]), key)
        for old, item in zip(states, pending):
            for key in old:
                self.assertTrue(torch.equal(old[key], item["state_dict"][key]), key)
        repeated = successor_values(agent, pending, episode=0, policy_version=3)
        self.assertEqual(result, repeated)

    def test_callback_precedes_actual_sampler_and_versions_are_new(self):
        env, agent = self.make_env()
        events = []
        original = agent.get_actions_batch
        def sample(*args, **kwargs):
            events.append("sample")
            self.assertEqual(env._f3_policy_version, 1)
            return original(*args, **kwargs)
        def boundary(items):
            events.append("close")
            env._f3_policy_version = 1
        with patch.object(agent, "get_actions_batch", side_effect=sample):
            env.step(agent, before_policy=boundary)
        self.assertEqual(events, ["close", "sample"])
        infos = [i for a in env.agent_manager.all_agents.values() for i in a.reward_infos]
        self.assertTrue(infos)
        self.assertTrue(all(i["policy_version"] == 1 for i in infos))

    def test_train_closes_final_window_and_reserves_last_observation(self):
        import tempfile
        from config.config import LoggingConfig
        env, _ = self.make_env()
        config = env.ppo_config
        config.f1_attention_dropout_fix = True
        config.update_interval = 2
        config.eval_interval = 100
        config.teacher_kl_coef = 0
        config.imitation_anchor_coef = 0
        config.random_train_start = False
        with tempfile.TemporaryDirectory() as folder, patch("train.attach_run_file_logger"):
            logging_config = LoggingConfig()
            logging_config.save_dir = folder
            logging_config.log_dir = folder
            trainer = PPOTrainer(env.data_path, config, env.tracking_config,
                                 logging_config, device=torch.device("cpu"))
            updates = []
            def update(transitions, episode=0):
                # Execute actual GAE, but no gradients in this unit test.
                _, returns = trainer.learner.compute_grouped_advantages(transitions)
                self.assertTrue(torch.isfinite(returns).all())
                updates.append(copy.deepcopy(transitions))
                return dict(policy_loss=0, value_loss=0, entropy=0, num_updates=0)
            with patch.object(trainer, "_update_policy", side_effect=update), \
                 patch.object(trainer, "_evaluate", side_effect=AssertionError("validation")), \
                 patch.object(trainer, "save_checkpoint"):
                trainer.train(num_episodes=1, max_frames=5)
            self.assertEqual(len(updates), 2)
            self.assertEqual(trainer.env.metrics["step_count"], 4)
            self.assertEqual(trainer.env.current_frame_idx, 4)
            self.assertEqual(trainer.f3_budget["reserved_observation_frames"], 1)
            self.assertEqual(trainer.f3_budget["pending_samples"], 0)
            self.assertEqual(
                trainer.f3_budget["collected_samples"],
                sum(len(batch) for batch in updates))
            self.assertEqual({t["policy_version"] for t in updates[0]}, {0})
            self.assertEqual({t["policy_version"] for t in updates[1]}, {1})


if __name__ == "__main__":
    unittest.main()
