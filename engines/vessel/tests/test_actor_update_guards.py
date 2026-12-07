import torch

from config.config import PPOConfig
from core.network import SharedPPOAgent
from core.ppo import PPOLearner


def _config(**overrides):
    config = PPOConfig(
        hidden_dim=32,
        gru_hidden_dim=32,
        num_layers=1,
        dropout=0.0,
        num_candidates=3,
        max_history_frames=4,
        update_epochs=1,
        batch_size=16,
        entropy_coef=0.0,
        teacher_kl_coef=0.0,
        enable_aux_motion_loss=False,
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def _state():
    return {
        "history_positions": torch.randn(4, 2),
        "history_velocities": torch.randn(4, 2),
        "candidate_features": torch.randn(3, 8),
        "status_features": torch.randn(4),
        "action_mask": torch.ones(4, dtype=torch.bool),
    }


def _copy_params(parameters):
    return [parameter.detach().clone() for parameter in parameters]


def _any_changed(before, parameters):
    return any(
        not torch.allclose(old, parameter.detach())
        for old, parameter in zip(before, parameters)
    )


def _run_update(config, *, advantages=None, old_log_probs=None):
    torch.manual_seed(17)
    agent = SharedPPOAgent(config, torch.device("cpu"))
    learner = PPOLearner(agent, config, torch.device("cpu"))
    states = [_state(), _state()]
    actions = torch.tensor([0, 1])
    if old_log_probs is None:
        old_log_probs = torch.zeros(2)
    if advantages is None:
        advantages = torch.tensor([1.0, -1.0])

    actor_group = next(
        group for group in agent.optimizer.param_groups if group.get("name") == "actor"
    )
    critic_group = next(
        group for group in agent.optimizer.param_groups if group.get("name") == "critic"
    )
    actor_before = _copy_params(actor_group["params"])
    critic_before = _copy_params(critic_group["params"])

    result = learner.ppo_update(
        states,
        actions,
        old_log_probs,
        advantages,
        torch.tensor([1.0, -1.0]),
        old_values=torch.zeros(2),
        episode=0,
    )

    return result, _any_changed(actor_before, actor_group["params"]), _any_changed(
        critic_before, critic_group["params"]
    )


def test_advantage_clip_limits_normalized_advantages():
    config = _config(advantage_clip=0.5)
    learner = PPOLearner(SharedPPOAgent(config, torch.device("cpu")), config, torch.device("cpu"))

    advantages, _ = learner.compute_grouped_advantages(
        [
            {"agent_id": 1, "reward": 100.0, "value": torch.tensor(0.0), "done": False},
            {"agent_id": 1, "reward": -100.0, "value": torch.tensor(0.0), "done": True},
        ]
    )

    assert advantages.abs().max().item() <= 0.5


def test_freeze_actor_episodes_skips_actor_but_updates_critic():
    result, actor_changed, critic_changed = _run_update(
        _config(freeze_actor_episodes=1, lr_actor=1e-3, lr_critic=1e-3)
    )

    assert result["actor_updates"] == 0
    assert result["actor_updates_skipped"] > 0
    assert not actor_changed
    assert critic_changed


def test_policy_loss_guard_skips_actor_but_updates_critic():
    result, actor_changed, critic_changed = _run_update(
        _config(
            max_policy_loss_for_actor_update=0.01,
            lr_actor=1e-3,
            lr_critic=1e-3,
        ),
        advantages=torch.tensor([1000.0, 1000.0]),
    )

    assert result["actor_updates"] == 0
    assert result["actor_updates_skipped"] > 0
    assert not actor_changed
    assert critic_changed
