from types import SimpleNamespace

import torch

from config.config import PPOConfig
from core.ppo import PPOLearner


def _learner():
    config = PPOConfig(gamma=1.0, lam=1.0)
    return PPOLearner(SimpleNamespace(), config, torch.device("cpu"))


def _transition(agent_id, reward, value=0.0, done=False):
    return {
        "agent_id": agent_id,
        "reward": reward,
        "value": torch.tensor([value], dtype=torch.float32),
        "done": done,
    }


def test_grouped_gae_never_bootstraps_across_agents():
    transitions = [
        _transition(1, 1.0),
        _transition(2, 10.0),
        _transition(1, 1.0),
        _transition(2, 10.0),
    ]

    advantages, returns = _learner().compute_grouped_advantages(transitions)

    assert advantages.shape == (4,)
    assert torch.allclose(returns, torch.tensor([2.0, 20.0, 1.0, 10.0]))
    assert advantages[0] < advantages[1]


def test_grouped_gae_preserves_input_order_and_done_boundaries():
    transitions = [
        _transition(4, 2.0, done=True),
        _transition(3, 1.0),
        _transition(3, 3.0, done=True),
    ]

    _, returns = _learner().compute_grouped_advantages(transitions)

    assert torch.allclose(returns, torch.tensor([2.0, 4.0, 3.0]))
