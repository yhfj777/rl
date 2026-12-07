"""Opt-in F3 boundary contracts; no data files or optimizer steps."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.ppo import PPOLearner


def row(episode=0, agent=1, decision=0, reward=-0.35, value=0.2,
        terminated=False, version=0):
    return dict(
        episode_index=episode, agent_id=agent, decision_index=decision,
        transition_identity=(episode, agent, decision), policy_version=version,
        reward=reward, value=torch.tensor([value]), done=False,
        terminated=terminated,
    )


class WindowTests(unittest.TestCase):
    def learner(self, enabled=True):
        learner = PPOLearner.__new__(PPOLearner)
        learner.config = SimpleNamespace(f3_successor_bootstrap=enabled, advantage_clip=0)
        learner.gamma, learner.lam = 0.99, 0.95
        learner.device = torch.device("cpu")
        return learner

    def seal(self, rows, successors, version=0):
        from core.rollout_window import seal_window
        return seal_window(rows, successors, version)

    def test_nonterminal_tail_requires_successor(self):
        with self.assertRaisesRegex(ValueError, "successor"):
            self.learner().compute_grouped_advantages([row()])

    def test_f2_terminated_field_stops_bootstrap(self):
        rows = [row(terminated=True)]
        self.seal(rows, {}, 0)
        _, returns = self.learner().compute_grouped_advantages(rows)
        self.assertAlmostEqual(returns.item(), -0.35, places=6)
        self.assertEqual(rows[0]["bootstrap_mask"], 0)
        self.assertEqual(rows[0]["trace_mask"], 0)

    def test_truncated_tail_uses_next_value_not_current_value(self):
        rows = [row()]
        self.seal(rows, {(0, 1): {"value": 1.5, "policy_version": 0}}, 0)
        _, returns = self.learner().compute_grouped_advantages(rows)
        self.assertAlmostEqual(returns.item(), 1.135, places=6)
        self.assertEqual(rows[0]["bootstrap_mask"], 1)
        self.assertEqual(rows[0]["trace_mask"], 0)

    def test_episode_ids_do_not_mix(self):
        rows = [row(episode=0, reward=1, terminated=True),
                row(episode=1, reward=7, terminated=True)]
        self.seal(rows, {}, 0)
        _, returns = self.learner().compute_grouped_advantages(rows)
        self.assertEqual(returns.tolist(), [1, 7])

    def test_trace_within_track_has_hand_computed_return(self):
        rows = [row(reward=1), row(decision=1, reward=2, value=0.3)]
        self.seal(rows, {(0, 1): {"value": 1.5, "policy_version": 0}}, 0)
        _, returns = self.learner().compute_grouped_advantages(rows)
        self.assertAlmostEqual(returns[1].item(), 3.485, places=6)
        expected = 1 + .99 * .3 + .99 * .95 * (3.485 - .3)
        self.assertAlmostEqual(returns[0].item(), expected, places=6)

    def test_wrong_successor_version_rejected_before_mutation(self):
        rows = [row()]
        with self.assertRaisesRegex(ValueError, "version"):
            self.seal(rows, {(0, 1): {"value": 1.5, "policy_version": 1}}, 0)
        self.assertNotIn("bootstrap_mask", rows[0])

    def test_missing_successor_hard_fails(self):
        with self.assertRaisesRegex(ValueError, "successor"):
            self.seal([row()], {}, 0)

    def test_duplicate_or_gapped_decisions_rejected(self):
        for indices in ([0, 0], [0, 2], [1, 0]):
            with self.subTest(indices=indices):
                with self.assertRaisesRegex(ValueError, "decision"):
                    self.seal([row(decision=i) for i in indices],
                              {(0, 1): {"value": 1.5, "policy_version": 0}})

    def test_terminated_mid_group_rejected(self):
        with self.assertRaisesRegex(ValueError, "terminal"):
            self.seal([row(terminated=True), row(decision=1, terminated=True)], {})

    def test_flag_off_preserves_legacy_tail(self):
        _, returns = self.learner(False).compute_grouped_advantages([row()])
        self.assertAlmostEqual(returns.item(), -.35, places=6)


if __name__ == "__main__":
    unittest.main()
