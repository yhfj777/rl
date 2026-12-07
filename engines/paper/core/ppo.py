"""PPO optimization and trajectory-aware return estimation."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

import logging
import numpy as np
import torch
import torch.nn.functional as F

from config.config import PPOConfig
from core.network import SharedPPOAgent
from core.reward_components import add_component, components_from_info, new_reward_components
from core.agent import get_supervision_label, get_supervision_track_id

logger = logging.getLogger(__name__)


def supervised_policy_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    action_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, int]:
    """Cross-entropy policy objective for the online supervised arm.

    ``labels`` holds the recorded association label per query; ``-1`` marks a
    query without a supervised identity (or without an executable action) and is
    ignored. Ignored queries contribute no CE gradient, while the shared
    entropy/auxiliary/teacher-KL terms still apply to the whole batch.

    A batch whose targets are all ignored would make the mean reduction 0/0, so
    it returns a differentiable zero instead and reports ``empty_batches=1`` for
    the caller to count.
    """
    if action_mask is not None:
        logits = logits.masked_fill(~action_mask.bool(), -1e9)
    if bool((labels >= 0).any()):
        return F.cross_entropy(logits, labels, ignore_index=-1), 0
    return logits.sum() * 0.0, 1


@dataclass
class PPOTransition:
    state: Dict[str, torch.Tensor]
    action: torch.Tensor
    reward: float
    value: torch.Tensor
    log_prob: torch.Tensor
    done: bool
    hidden_state: Optional[torch.Tensor] = None


@dataclass
class TrajectoryInfo:
    track_id: int
    gt_track_id: int
    length: int
    smoothness: float
    id_swaps: int
    fragments: int
    completeness: float
    start_time: int
    end_time: int


class PPOLearner:
    """PPO update logic."""

    def __init__(
        self,
        agent: SharedPPOAgent,
        config: PPOConfig,
        device: torch.device,
        teacher_agent: Optional[SharedPPOAgent] = None,
    ):
        self.agent = agent
        self.config = config
        self.device = device
        self.teacher_agent = teacher_agent
        self.gamma = config.gamma
        self.lam = config.lam
        self.value_loss_coef = config.value_loss_coef
        self.entropy_coef = config.entropy_coef
        self.clip_epsilon = config.clip_epsilon
        self.max_grad_norm = config.max_grad_norm

    def compute_advantages(
        self, rewards: List[float], values: List[torch.Tensor], dones: List[bool]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        advantages_t, returns_t = self._compute_advantages_raw(rewards, values, dones)

        if advantages_t.numel() > 1:
            advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)
        advantages_t = self._clip_advantages(advantages_t)

        return advantages_t, returns_t

    def _clip_advantages(self, advantages: torch.Tensor) -> torch.Tensor:
        advantage_clip = float(getattr(self.config, "advantage_clip", 0.0) or 0.0)
        if advantage_clip > 0:
            return advantages.clamp(-advantage_clip, advantage_clip)
        return advantages

    def _compute_advantages_raw(
        self, rewards: List[float], values: List[torch.Tensor], dones: List[bool]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        advantages = []
        returns = []

        gae = 0.0
        next_value = 0.0
        values_cpu = [v.detach().cpu() for v in values]

        for t in reversed(range(len(rewards))):
            mask = 1.0 - float(dones[t])
            value_t = values_cpu[t].item()
            delta = rewards[t] + self.gamma * next_value * mask - value_t
            gae = delta + self.gamma * self.lam * mask * gae
            advantages.insert(0, gae)
            returns.insert(0, gae + value_t)
            next_value = value_t

        advantages_t = torch.tensor(advantages, dtype=torch.float32, device=self.device)
        returns_t = torch.tensor(returns, dtype=torch.float32, device=self.device)

        return advantages_t, returns_t

    def compute_grouped_advantages(
        self, transitions: List[Dict]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute GAE independently for each track and restore rollout order."""
        if not transitions:
            empty = torch.empty(0, dtype=torch.float32, device=self.device)
            return empty, empty.clone()

        if bool(getattr(self.config, "f3_successor_bootstrap", False)):
            from core.rollout_window import compute_window_gae
            advantages, returns = compute_window_gae(
                transitions, self.gamma, self.lam, self.device)
            if advantages.numel() > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            return self._clip_advantages(advantages), returns

        grouped = defaultdict(list)
        for index, transition in enumerate(transitions):
            grouped[transition.get("agent_id")].append((index, transition))

        advantages = torch.empty(len(transitions), dtype=torch.float32, device=self.device)
        returns = torch.empty(len(transitions), dtype=torch.float32, device=self.device)
        for agent_transitions in grouped.values():
            indices = [index for index, _ in agent_transitions]
            rewards = [transition["reward"] for _, transition in agent_transitions]
            values = [transition["value"] for _, transition in agent_transitions]
            dones = [transition["done"] for _, transition in agent_transitions]
            agent_advantages, agent_returns = self._compute_advantages_raw(
                rewards, values, dones
            )
            index_tensor = torch.tensor(indices, dtype=torch.long, device=self.device)
            advantages[index_tensor] = agent_advantages
            returns[index_tensor] = agent_returns

        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        advantages = self._clip_advantages(advantages)
        return advantages, returns

    def _clear_actor_gradients(self) -> None:
        for group in self.agent.optimizer.param_groups:
            if group.get("name") != "actor":
                continue
            for parameter in group["params"]:
                parameter.grad = None

    def ppo_update(
        self,
        states: List[Dict[str, torch.Tensor]],
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        old_values: Optional[torch.Tensor] = None,
        transition_domains=None,
        teacher_agents_by_domain=None,
        teacher_kl_coefficients=None,
        imitation_anchor_coefficients=None,

        hidden_states: Optional[torch.Tensor] = None,
        episode: Optional[int] = None,
        # Supervised updates use cross-entropy labels (-1 = ignore).
        # use_value_loss=False excludes the critic loss.
        supervised_labels: Optional[torch.Tensor] = None,
        use_value_loss: bool = True,
    ) -> Dict[str, float]:

        self.agent.train_mode()
        # Keep GRU in training mode for cuDNN backward, but remove dropout
        # randomness so rollout and PPO probabilities remain consistent.
        for ppo_module in self.agent.network.modules():
            if isinstance(ppo_module, torch.nn.Dropout):
                ppo_module.p = 0.0
            elif isinstance(ppo_module, torch.nn.GRU):
                ppo_module.dropout = 0.0

        if not states or states[0] is None or len(states[0]) == 0:
            logger.warning("No valid states for PPO update, skipping")
            return {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "entropy_loss": 0.0,
                "aux_motion_loss": 0.0,
                "teacher_kl_loss": 0.0,
                "imitation_anchor_loss": 0.0,
                "approx_kl": 0.0,
                "max_approx_kl": 0.0,
                "kl_early_stop_count": 0,
                "num_kl_checks": 0,
                "num_updates": 0,
                "actor_updates": 0,
                "actor_updates_skipped": 0,
            }

        centralized_mode = getattr(self.config, "centralized_critic_mode", "none")
        if centralized_mode in {"global_summary", "neighborhood"}:
            expected_dim = int(getattr(self.config, "centralized_critic_dim", 12))
            for index, state in enumerate(states):
                summary = state.get("global_summary")
                if summary is None:
                    raise ValueError(
                        f"centralized critic state {index} is missing global_summary"
                    )
                if summary.shape[-1] != expected_dim:
                    raise ValueError(
                        f"global_summary must have width {expected_dim}, "
                        f"got {summary.shape[-1]} at state {index}"
                    )
                if centralized_mode == "neighborhood":
                    neighbors = state.get("central_neighbors")
                    neighbor_mask = state.get("central_neighbor_mask")
                    if neighbors is None:
                        raise ValueError(
                            f"centralized critic state {index} is missing central_neighbors"
                        )
                    if neighbor_mask is None:
                        raise ValueError(
                            f"centralized critic state {index} is missing central_neighbor_mask"
                        )
                    expected_neighbors = int(
                        getattr(self.config, "centralized_neighbor_count", 8)
                    )
                    expected_neighbor_dim = int(
                        getattr(self.config, "centralized_neighbor_feature_dim", 10)
                    )
                    if neighbors.shape[-2:] != (expected_neighbors, expected_neighbor_dim):
                        raise ValueError(
                            "central_neighbors must have shape "
                            f"({expected_neighbors}, {expected_neighbor_dim}), "
                            f"got {tuple(neighbors.shape)} at state {index}"
                        )
                    if neighbor_mask.shape[-1] != expected_neighbors:
                        raise ValueError(
                            "central_neighbor_mask must have width "
                            f"{expected_neighbors}, got {neighbor_mask.shape[-1]} at state {index}"
                        )

        state_keys = [k for k in states[0].keys() if k != "hidden_state"]
        batch_size = len(states)
        state_batch = {}

        for key in state_keys:
            fallback = states[0][key]
            tensors = [s.get(key, torch.zeros_like(fallback)).detach().cpu() for s in states]
            state_batch[key] = torch.stack(tensors)

        batch_size_per_update = max(16, min(self.config.batch_size, max(16, batch_size // 2)))

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_entropy_loss = 0.0
        total_aux_motion_loss = 0.0
        total_teacher_kl_loss = 0.0
        total_approx_kl = 0.0
        max_approx_kl = 0.0
        kl_early_stop_count = 0
        ppo_target_kl = float(getattr(self.config, "ppo_target_kl", 0.0))
        total_imitation_anchor_loss = 0.0
        num_updates = 0
        num_kl_checks = 0
        num_empty_label_batches = 0
        actor_updates = 0
        actor_updates_skipped = 0

        stop_early = False
        for _ in range(self.config.update_epochs):
            indices = torch.randperm(batch_size)
            for start in range(0, batch_size, batch_size_per_update):
                if stop_early:
                    break
                end = start + batch_size_per_update
                batch_indices = indices[start:end]

                batch_state = {k: v[batch_indices].to(self.device) for k, v in state_batch.items()}
                batch_actions = actions[batch_indices].to(self.device).view(-1)
                batch_old_log_probs = old_log_probs[batch_indices].to(self.device).view(-1)
                batch_advantages = advantages[batch_indices].to(self.device).view(-1)
                batch_returns = returns[batch_indices].to(self.device).view(-1)
                batch_old_values = None
                if old_values is not None:
                    batch_old_values = old_values[batch_indices].to(self.device)

                batch_hidden_state = None
                if hidden_states is not None:
                    batch_hidden_state = hidden_states[batch_indices].to(self.device)
                    if batch_hidden_state.dim() == 4 and batch_hidden_state.size(2) == 1:
                        batch_hidden_state = batch_hidden_state.squeeze(2).transpose(0, 1).contiguous()
                    elif batch_hidden_state.dim() == 4 and batch_hidden_state.size(1) == 1:
                        batch_hidden_state = batch_hidden_state.squeeze(1).transpose(0, 1).contiguous()
                    elif batch_hidden_state.dim() == 3 and batch_hidden_state.size(0) == batch_indices.numel():
                        batch_hidden_state = batch_hidden_state.transpose(0, 1).contiguous()
                new_log_prob, value, entropy, network_output = self.agent.network.evaluate_actions(
                    batch_state, batch_actions, batch_hidden_state, return_output=True
                )

                new_log_prob = new_log_prob.view(-1)
                approx_kl = torch.mean(
                    batch_old_log_probs - new_log_prob
                ).detach().item()
                total_approx_kl += approx_kl
                num_kl_checks += 1
                max_approx_kl = max(max_approx_kl, approx_kl)
                if ppo_target_kl > 0.0 and approx_kl > ppo_target_kl:
                    kl_early_stop_count += 1
                    stop_early = True
                    break
                value = value.view(-1)
                ratio = torch.exp(new_log_prob - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(
                    ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon
                ) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                if supervised_labels is not None:
                    batch_labels = supervised_labels[batch_indices].to(self.device).view(-1)
                    policy_loss, _empty_batch = supervised_policy_loss(
                        network_output.logits,
                        batch_labels,
                        batch_state.get("action_mask"),
                    )
                    num_empty_label_batches += _empty_batch

                value_loss_unclipped = (value - batch_returns) ** 2
                if batch_old_values is not None:
                    value_pred_clipped = batch_old_values + (value - batch_old_values).clamp(
                        -self.clip_epsilon, self.clip_epsilon
                    )
                    value_loss_clipped = (value_pred_clipped - batch_returns) ** 2
                else:
                    value_loss_clipped = value_loss_unclipped
                value_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).mean()

                entropy_loss = -entropy.mean()
                aux_motion_loss = torch.tensor(0.0, device=self.device)
                if (
                    getattr(self.config, "enable_aux_motion_loss", True)
                    and "aux_next_delta_target" in batch_state
                    and "aux_next_delta_mask" in batch_state
                ):
                    aux_mask = batch_state["aux_next_delta_mask"].float().view(-1)
                    if aux_mask.sum() > 0:
                        aux_target = batch_state["aux_next_delta_target"].float()
                        aux_error = (network_output.aux_next_delta - aux_target) ** 2
                        aux_motion_loss = (
                            aux_error.sum(dim=-1) * aux_mask
                        ).sum() / aux_mask.sum().clamp_min(1.0)

                teacher_kl_loss = torch.tensor(0.0, device=self.device)
                imitation_anchor_loss = torch.tensor(0.0, device=self.device)
                teacher_kl_coef = 1.0
                imitation_anchor_coef = 1.0

                if transition_domains is None:
                    domain_groups = {None: list(range(len(batch_indices)))}
                else:
                    domain_groups = {}
                    for local_index, global_index in enumerate(batch_indices.tolist()):
                        domain_name = transition_domains[int(global_index)]
                        domain_groups.setdefault(domain_name, []).append(local_index)

                batch_teacher_kl = [
                    float(teacher_kl_coefficients[int(index)])
                    if teacher_kl_coefficients is not None
                    else float(getattr(self.config, "teacher_kl_coef", 0.0))
                    for index in batch_indices.tolist()
                ]
                batch_imitation_anchor = [
                    float(imitation_anchor_coefficients[int(index)])
                    if imitation_anchor_coefficients is not None
                    else float(getattr(self.config, "imitation_anchor_coef", 0.0))
                    for index in batch_indices.tolist()
                ]

                for domain_name, local_indices in domain_groups.items():
                    teacher_agent = self.teacher_agent
                    if teacher_agents_by_domain is not None and domain_name is not None:
                        teacher_agent = teacher_agents_by_domain.get(domain_name, teacher_agent)
                    if teacher_agent is None:
                        continue
                    local_index_tensor = torch.tensor(
                        local_indices, dtype=torch.long, device=self.device
                    )
                    group_kl_coef = sum(
                        batch_teacher_kl[index] for index in local_indices
                    ) / max(1, len(local_indices))
                    group_anchor_coef = sum(
                        batch_imitation_anchor[index] for index in local_indices
                    ) / max(1, len(local_indices))
                    if group_kl_coef <= 0.0 and group_anchor_coef <= 0.0:
                        continue

                    group_state = {
                        key: value[local_index_tensor]
                        for key, value in batch_state.items()
                    }
                    # Hidden states have shape [layers, batch, hidden]; select batch rows.
                    group_hidden_state = (
                        batch_hidden_state[:, local_index_tensor]
                        if batch_hidden_state is not None
                        else None
                    )
                    current_logits = network_output.logits[local_index_tensor]
                    action_mask = group_state.get("action_mask")
                    if action_mask is not None:
                        current_logits = current_logits.masked_fill(
                            ~action_mask.bool().to(current_logits.device), -1e9
                        )
                    with torch.no_grad():
                        teacher_output, _ = teacher_agent.network(
                            group_state["history_positions"],
                            group_state["history_velocities"],
                            group_state["candidate_features"],
                            group_state["status_features"],
                            group_hidden_state,
                        )
                        teacher_logits = teacher_output.logits
                        if action_mask is not None:
                            teacher_logits = teacher_logits.masked_fill(
                                ~action_mask.bool().to(teacher_logits.device), -1e9
                            )

                    group_weight = len(local_indices) / max(1, len(batch_indices))
                    current_log_probs = F.log_softmax(current_logits, dim=-1)
                    teacher_log_probs = F.log_softmax(teacher_logits, dim=-1)
                    teacher_probs = teacher_log_probs.exp()
                    if group_kl_coef > 0.0:
                        group_kl = F.kl_div(
                            current_log_probs,
                            teacher_probs,
                            reduction="batchmean",
                        )
                        teacher_kl_loss = teacher_kl_loss + (
                            group_weight * group_kl_coef * group_kl
                        )
                    if group_anchor_coef > 0.0:
                        teacher_actions = teacher_logits.argmax(dim=-1)
                        group_anchor = F.cross_entropy(current_logits, teacher_actions)
                        imitation_anchor_loss = imitation_anchor_loss + (
                            group_weight * group_anchor_coef * group_anchor
                        )

                total_loss = (
                    policy_loss
                    + (self.value_loss_coef * value_loss if use_value_loss else 0.0)
                    + self.entropy_coef * entropy_loss
                    + getattr(self.config, "aux_next_delta_loss_coef", 0.05) * aux_motion_loss
                    + teacher_kl_coef * teacher_kl_loss
                    + imitation_anchor_coef * imitation_anchor_loss
                )
                freeze_actor_episodes = int(
                    getattr(self.config, "freeze_actor_episodes", 0) or 0
                )
                max_policy_loss = float(
                    getattr(self.config, "max_policy_loss_for_actor_update", 0.0) or 0.0
                )
                skip_actor_update = False
                if episode is not None and episode < freeze_actor_episodes:
                    skip_actor_update = True
                if max_policy_loss > 0 and abs(float(policy_loss.detach().cpu())) > max_policy_loss:
                    skip_actor_update = True

                self.agent.optimizer.zero_grad()
                total_loss.backward()
                if skip_actor_update:
                    self._clear_actor_gradients()
                torch.nn.utils.clip_grad_norm_(self.agent.network.parameters(), self.max_grad_norm)
                self.agent.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.mean().item()
                total_entropy_loss += entropy_loss.item()
                total_aux_motion_loss += aux_motion_loss.item()
                total_teacher_kl_loss += teacher_kl_loss.item()
                total_imitation_anchor_loss += imitation_anchor_loss.item()
                num_updates += 1
                if skip_actor_update:
                    actor_updates_skipped += 1
                else:
                    actor_updates += 1

        return {
            "policy_loss": total_policy_loss / max(1, num_updates),
            "value_loss": total_value_loss / max(1, num_updates),
            "entropy": total_entropy / max(1, num_updates),
            "entropy_loss": total_entropy_loss / max(1, num_updates),
            "aux_motion_loss": total_aux_motion_loss / max(1, num_updates),
            "teacher_kl_loss": total_teacher_kl_loss / max(1, num_updates),
            "approx_kl": total_approx_kl / max(1, num_kl_checks),
            "num_kl_checks": num_kl_checks,
            "max_approx_kl": max_approx_kl,
            "kl_early_stop_count": kl_early_stop_count,
            "imitation_anchor_loss": total_imitation_anchor_loss / max(1, num_updates),
            "supervised_empty_batches": num_empty_label_batches,
            "num_updates": num_updates,
            "actor_updates": actor_updates,
            "actor_updates_skipped": actor_updates_skipped,
        }


class TrajectoryTracker:
    """Per-track candidate feature extraction and reward shaping."""

    def __init__(self, config: PPOConfig, device: torch.device):
        self.config = config
        self.device = device
        self.max_distance = config.max_distance
        self.max_velocity_diff = config.max_velocity_diff
        self.max_predict_horizon = config.max_predict_horizon
        self.num_candidates = config.num_candidates

    def _candidate_v_for_network(self, raw_v: float, local_displacement_v: float = 0.0) -> float:
        mode = self.config.candidate_v_mode
        if mode == "raw":
            return float(raw_v)
        if mode == "median":
            return float(self.config.candidate_v_value)
        if mode == "zero":
            return 0.0
        if mode == "local_displacement":
            if np.isfinite(local_displacement_v):
                return float(local_displacement_v)
            return float(self.config.candidate_v_value)
        raise ValueError(f"Invalid candidate_v_mode: {mode}")

    def get_valid_detections(self, frame_detections: List, include_noise: bool = True) -> List:
        detections = [d for d in frame_detections if not d.is_occluded]
        if include_noise:
            return detections
        return [d for d in detections if d.label == 1]

    def compute_features(self, track, candidates: List, frame_rate: float = 50.0) -> Dict:
        valid_dets = [d for d in track.detections if not d.is_occluded]

        if len(valid_dets) < 2:
            last_pos = (valid_dets[-1].x, valid_dets[-1].z) if valid_dets else (0.0, 0.0)
            last_vel = (0.0, 0.0)
        else:
            d1, d2 = valid_dets[-2], valid_dets[-1]
            dt = d2.frame - d1.frame
            last_pos = (d2.x, d2.z)
            last_vel = ((d2.x - d1.x) / dt, (d2.z - d1.z) / dt) if dt > 0 else (0.0, 0.0)

        pos_scale = 100.0
        vel_scale = 10.0
        dist_scale = 50.0

        candidate_features = []
        for i in range(self.num_candidates):
            if i < len(candidates):
                cand = candidates[i]
                dx = cand.x - last_pos[0]
                dz = cand.z - last_pos[1]
                dist = np.sqrt(dx ** 2 + dz ** 2)
                last_frame = valid_dets[-1].frame if valid_dets else getattr(cand, "frame", 0)
                frame_gap = getattr(cand, "frame", last_frame + 1) - last_frame
                local_displacement_v = dist / frame_gap if frame_gap > 0 else dist

                dvx = (dx / 1.0) - last_vel[0] if frame_rate > 0 else 0.0
                dvz = (dz / 1.0) - last_vel[1] if frame_rate > 0 else 0.0
                dv = np.sqrt(dvx ** 2 + dvz ** 2)

                hist_dir = (
                    np.arctan2(last_vel[1], last_vel[0])
                    if (last_vel[0] != 0 or last_vel[1] != 0)
                    else 0.0
                )
                cand_dir = np.arctan2(dz, dx) if (dx != 0 or dz != 0) else 0.0
                angle_diff = np.sin(cand_dir - hist_dir)
                conf = 1.0 / (1.0 + dist)

                feat = [
                    dx / pos_scale,
                    dz / pos_scale,
                    dv / vel_scale,
                    dist / dist_scale,
                    conf,
                    angle_diff,
                    self._candidate_v_for_network(cand.v, local_displacement_v) / 10.0,
                    cand.x / 500.0,
                ]
            else:
                feat = [0.0] * 8
            candidate_features.append(feat)

        from .status_schema import track_status
        status = track_status(track, len(valid_dets), self.config)

        return {
            "candidate_features": np.array(candidate_features, dtype=np.float32),
            "status": np.array(status, dtype=np.float32),
            "last_position": last_pos,
            "last_velocity": last_vel,
        }

    def select_action(
        self, agent: SharedPPOAgent, state_dict: Dict, deterministic: bool = False
    ) -> Tuple[int, torch.Tensor, torch.Tensor, Dict]:
        action, log_prob, value, info = agent.get_action(state_dict, deterministic=deterministic)
        return action.item(), log_prob, value, info

    def _apply_hybrid_physics_component(
        self,
        reward: float,
        components: Dict[str, float],
        info: Dict,
        action: int,
        prev_track,
        selected_candidate,
        candidates: List,
        reward_mode: str,
    ) -> float:
        """Add low-priority physics shaping for hybrid rewards.

        This is intentionally applied even for identity-wrong associations so
        weighted rewards can be compared against priority aggregation, where
        positive physics shaping cannot compensate identity violations.
        """
        if reward_mode != "hybrid":
            return reward
        physics_reward, physics_info = self._compute_physics_reward(
            action, prev_track, selected_candidate, candidates
        )
        weighted_physics_reward = getattr(self.config, "physics_hybrid_weight", 0.35) * physics_reward
        reward += weighted_physics_reward
        add_component(components, "r_physics", weighted_physics_reward)
        info["physics_reward"] = physics_reward
        info["physics_action"] = physics_info.get("action", "unknown")
        info["physics_reward_components"] = components_from_info(physics_info)
        return reward

    def _compute_spur_shaping(
        self,
        *,
        confirmed_track: bool,
        track_length: int,
        dist: float,
        dv: float,
        reward_scale: float,
        min_confirmed_reference_distance: Optional[float] = None,
    ) -> Tuple[float, float, float]:
        weight = float(getattr(self.config, "spur_reward_weight", 0.0) or 0.0)
        if weight <= 0:
            return 0.0, 0.0, 0.0

        penalty = 0.0
        bonus = 0.0
        competition_penalty = 0.0
        if not confirmed_track and track_length <= int(
            getattr(self.config, "spur_short_track_max_len", 3)
        ):
            distance_fraction = dist / max(float(self.max_distance), 1e-6)
            motion_fraction = dv / max(float(self.max_velocity_diff), 1e-6)
            weak_distance = max(
                0.0,
                distance_fraction
                - float(getattr(self.config, "spur_weak_distance_fraction", 0.65)),
            )
            weak_motion = max(
                0.0,
                motion_fraction
                - float(getattr(self.config, "spur_weak_motion_fraction", 0.75)),
            )
            short_max = max(1, int(getattr(self.config, "spur_short_track_max_len", 3)))
            shortness = max(0.0, float(short_max + 1 - track_length) / float(short_max))
            base_penalty = abs(float(getattr(self.config, "spur_short_assoc_penalty", -0.35)))
            penalty = -weight * reward_scale * shortness * (
                base_penalty + weak_distance + weak_motion
            )
            competition_radius = float(getattr(self.config, "spur_competition_radius", 0.0) or 0.0)
            is_weak_association = weak_distance > 0.0 or weak_motion > 0.0
            if (
                is_weak_association
                and competition_radius > 0.0
                and min_confirmed_reference_distance is not None
                and min_confirmed_reference_distance < competition_radius
            ):
                proximity = 1.0 - max(0.0, min_confirmed_reference_distance) / competition_radius
                extra_penalty = abs(float(getattr(self.config, "spur_competition_penalty", -0.45)))
                competition_penalty = -weight * reward_scale * shortness * extra_penalty * proximity
                penalty += competition_penalty

        if confirmed_track and track_length >= int(
            getattr(self.config, "spur_stable_track_min_len", 4)
        ):
            distance_fraction = dist / max(float(self.max_distance), 1e-6)
            motion_fraction = dv / max(float(self.max_velocity_diff), 1e-6)
            stability = max(0.0, 1.0 - 0.5 * (distance_fraction + motion_fraction))
            bonus = (
                weight
                * reward_scale
                * float(getattr(self.config, "spur_stable_assoc_bonus", 0.12))
                * stability
            )
        return penalty, bonus, competition_penalty

    def compute_reward(
        self,
        action: int,
        prev_track,
        selected_candidate,
        candidates: List,
        all_candidates: List,
        confirmed_reference_positions: Optional[List[Tuple[float, float]]] = None,
    ) -> Tuple[float, Dict]:
        variant = getattr(self.config, "ablation_variant", "FULL")
        if variant not in ("FULL", "H0", "T0", "T05", "T2", "N1"):
            raise ValueError(f"Unknown ablation variant: {variant!r}")
        if variant != "N1" and not bool(getattr(self.config, "ablation_instrumentation", False)):
            return self._compute_reward_full(
                action, prev_track, selected_candidate, candidates, all_candidates,
                confirmed_reference_positions=confirmed_reference_positions,
            )

        # Snapshot before the original reward call, never from the updated track.
        confirmed = bool(getattr(prev_track, "confirmed", False))
        num_valid = sum(1 for candidate in candidates if get_supervision_label(candidate) == 1)
        reject_multiplier = (
            getattr(self.config, "reward_none_with_valid_confirmed_multiplier", 2.2)
            if confirmed
            else getattr(self.config, "reward_none_with_valid_unconfirmed_multiplier", 1.8)
        )
        reward, original_info = self._compute_reward_full(
            action, prev_track, selected_candidate, candidates, all_candidates,
            confirmed_reference_positions=confirmed_reference_positions,
        )
        info = dict(original_info)
        source = info.get("action", "unknown")
        applied_multiplier = None
        if source == "none":
            source = ("reject_with_valid_candidates" if num_valid > 0
                      else "reject_without_valid_candidates")
            applied_multiplier = float(reject_multiplier) if num_valid > 0 else 1.0
        info["ablation_reward_metadata"] = {
            "confirmed_before_update": confirmed,
            "num_valid_candidates": num_valid,
            "valid_reject_multiplier_full": applied_multiplier,
            "reject_branch_source": source,
        }
        return reward, info

    def _compute_reward_full(
        self,
        action: int,
        prev_track,
        selected_candidate,
        candidates: List,
        all_candidates: List,
        confirmed_reference_positions: Optional[List[Tuple[float, float]]] = None,
    ) -> Tuple[float, Dict]:
        del all_candidates

        reward_mode = getattr(self.config, "reward_mode", "supervised")
        if reward_mode == "physics":
            return self._compute_physics_reward(action, prev_track, selected_candidate, candidates)

        reward_scale = self.config.reward_scale
        info = {}
        components = new_reward_components()
        gt_track_id = getattr(prev_track, "gt_track_id", None)
        num_valid_candidates = sum(1 for cand in candidates if get_supervision_label(cand) == 1)

        is_correct_association = False
        is_track_switch = False
        is_new_track = False

        if selected_candidate is not None:
            if get_supervision_label(selected_candidate) == 0:
                noise_penalty = getattr(self.config, "reward_noise_association_penalty", -4.6)
                if confirmed_track := bool(getattr(prev_track, "confirmed", False)):
                    noise_penalty *= 1.25
                reward = noise_penalty * reward_scale
                add_component(components, "r_id", reward)
                info = {
                    "action": "noise_association",
                    "is_correct": False,
                    "reward_components": components,
                }
                reward = self._apply_hybrid_physics_component(
                    reward, components, info, action, prev_track, selected_candidate, candidates, reward_mode
                )
                info["reward_components"] = components
                return reward, info
            if gt_track_id is not None and gt_track_id > 0:
                if get_supervision_track_id(selected_candidate) == gt_track_id:
                    is_correct_association = True
                else:
                    is_track_switch = True
            elif gt_track_id is not None and gt_track_id <= 0:
                is_new_track = True

        reward_gap_penalty = getattr(self.config, "reward_gap_penalty", -0.10)
        reward_unconfirmed_scale = getattr(self.config, "reward_unconfirmed_scale", 0.95)
        reward_confirmed_bonus = getattr(self.config, "reward_confirmed_bonus", 1.4)
        missed_frames = max(0, int(getattr(prev_track, "missed_frames", 0)))
        track_length = len([d for d in prev_track.detections if not d.is_occluded])
        confirmed_track = bool(getattr(prev_track, "confirmed", False))

        if action == len(candidates) or selected_candidate is None:
            none_penalty = (
                getattr(self.config, "reward_none_confirmed", -0.16)
                if confirmed_track
                else getattr(self.config, "reward_none_unconfirmed", -0.08)
            )
            if num_valid_candidates > 0:
                none_penalty *= (
                    getattr(self.config, "reward_none_with_valid_confirmed_multiplier", 2.2)
                    if confirmed_track
                    else getattr(self.config, "reward_none_with_valid_unconfirmed_multiplier", 1.8)
                )
            if missed_frames > 0:
                none_penalty *= 0.9
            reward = none_penalty * reward_scale
            add_component(components, "r_none", reward)
            return reward, {"action": "none", "is_correct": False, "reward_components": components}

        if is_new_track:
            reward = 0.4 * reward_scale
            add_component(components, "r_id", reward)
            return reward, {
                "action": "new_track_association",
                "is_correct": True,
                "reward_components": components,
            }

        if is_track_switch:
            switch_penalty = self.config.reward_idswap_penalty
            if confirmed_track:
                switch_penalty *= getattr(self.config, "reward_idswap_confirmed_multiplier", 1.50)
            else:
                switch_penalty *= getattr(self.config, "reward_idswap_unconfirmed_multiplier", 1.15)
            if track_length >= 5:
                switch_penalty *= getattr(self.config, "reward_idswap_long_track_multiplier", 1.15)
            reward = switch_penalty * reward_scale
            add_component(components, "r_id", reward)
            info = {"action": "track_switch", "is_correct": False, "reward_components": components}
            reward = self._apply_hybrid_physics_component(
                reward, components, info, action, prev_track, selected_candidate, candidates, reward_mode
            )
            info["reward_components"] = components
            return reward, info

        if not is_correct_association:
            wrong_penalty = getattr(self.config, "reward_wrong_association_penalty", -2.6)
            reward = wrong_penalty * reward_scale
            add_component(components, "r_id", reward)
            info = {
                "action": "wrong_association",
                "is_correct": False,
                "reward_components": components,
            }
            reward = self._apply_hybrid_physics_component(
                reward, components, info, action, prev_track, selected_candidate, candidates, reward_mode
            )
            info["reward_components"] = components
            return reward, info

        base_reward = getattr(self.config, "reward_correct_association_base", 4.6) * reward_scale
        valid_dets = [d for d in prev_track.detections if not d.is_occluded]

        if len(valid_dets) >= 2:
            d1, d2 = valid_dets[-2], valid_dets[-1]
            dt_hist = d2.frame - d1.frame
            if dt_hist > 0:
                vx_hist = (d2.x - d1.x) / dt_hist
                vz_hist = (d2.z - d1.z) / dt_hist
            else:
                vx_hist, vz_hist = 0.0, 0.0
        else:
            d2 = valid_dets[-1] if valid_dets else None
            if d2:
                vx_hist, vz_hist = d2.v, 0.0
            else:
                vx_hist, vz_hist = 0.0, 0.0

        d2 = valid_dets[-1] if valid_dets else None
        if d2:
            dt = selected_candidate.frame - d2.frame
            vx_cand = (selected_candidate.x - d2.x) / dt if dt > 0 else 0.0
            vz_cand = (selected_candidate.z - d2.z) / dt if dt > 0 else 0.0
        else:
            vx_cand, vz_cand = selected_candidate.v, 0.0

        dv = np.sqrt((vx_cand - vx_hist) ** 2 + (vz_cand - vz_hist) ** 2)
        dist = (
            np.sqrt((selected_candidate.x - d2.x) ** 2 + (selected_candidate.z - d2.z) ** 2)
            if d2
            else 0.0
        )
        min_confirmed_reference_distance = None
        if confirmed_reference_positions:
            reference_array = np.asarray(confirmed_reference_positions, dtype=np.float32)
            if reference_array.size > 0:
                candidate_position = np.asarray(
                    [selected_candidate.x, selected_candidate.z], dtype=np.float32
                )
                min_confirmed_reference_distance = float(
                    np.linalg.norm(reference_array - candidate_position, axis=1).min()
                )

        if dv < self.max_velocity_diff:
            smoothness_weight = getattr(self.config, "reward_smoothness_weight", 1.0)
            smoothness_reward = smoothness_weight * (1.0 - dv / self.max_velocity_diff) * reward_scale
        else:
            smoothness_reward = 0.0

        if dist < self.max_distance:
            distance_weight = getattr(self.config, "reward_distance_weight", 1.0)
            distance_reward = distance_weight * (1.0 - dist / self.max_distance) * reward_scale
        else:
            distance_reward = 0.0

        confirmation_scale = 1.0 if confirmed_track else reward_unconfirmed_scale
        reward = (base_reward + smoothness_reward + distance_reward) * confirmation_scale
        add_component(components, "r_id", base_reward * confirmation_scale)
        add_component(components, "r_physics", (smoothness_reward + distance_reward) * confirmation_scale)

        if confirmed_track:
            confirmed_bonus = reward_confirmed_bonus * reward_scale
            reward += confirmed_bonus
            add_component(components, "r_id", confirmed_bonus)

        if missed_frames > 0:
            reconnect_bonus = getattr(self.config, "reward_reconnect_bonus", 0.0)
            if confirmed_track:
                reconnect_bonus *= getattr(self.config, "reward_reconnect_confirmed_multiplier", 1.0)
            reconnect_reward = reconnect_bonus * min(missed_frames, 2) * reward_scale
            reward += reconnect_reward
            gap_penalty = abs(reward_gap_penalty) * min(missed_frames, 2) * reward_scale
            reward -= gap_penalty
            add_component(components, "r_traj", reconnect_reward - gap_penalty)
        else:
            reconnect_bonus = 0.0
            gap_penalty = 0.0

        spur_penalty, spur_bonus, spur_competition_penalty = self._compute_spur_shaping(
            confirmed_track=confirmed_track,
            track_length=track_length,
            dist=float(dist),
            dv=float(dv),
            reward_scale=reward_scale,
            min_confirmed_reference_distance=min_confirmed_reference_distance,
        )
        if spur_penalty != 0.0 or spur_bonus != 0.0:
            reward += spur_penalty + spur_bonus
            add_component(components, "r_traj", spur_penalty + spur_bonus)

        info = {
            "action": "associate",
            "is_correct": True,
            "velocity_change": dv,
            "distance": dist,
            "base_reward": base_reward,
            "smoothness_reward": smoothness_reward,
            "distance_reward": distance_reward,
            "confirmation_scale": confirmation_scale,
            "reconnect_bonus": reconnect_bonus * min(missed_frames, 2) * reward_scale,
            "gap_penalty": gap_penalty,
            "spur_penalty": spur_penalty,
            "spur_bonus": spur_bonus,
            "spur_competition_penalty": spur_competition_penalty,
            "min_confirmed_reference_distance": min_confirmed_reference_distance,
            "reward_components": components,
        }
        if reward_mode == "hybrid":
            reward = self._apply_hybrid_physics_component(
                reward, components, info, action, prev_track, selected_candidate, candidates, reward_mode
            )
            info["reward_components"] = components
        return reward, info

    def _compute_physics_reward(
        self,
        action: int,
        prev_track,
        selected_candidate,
        candidates: List,
    ) -> Tuple[float, Dict]:
        """Reward continuity without using GT track IDs.

        This is intended for weak/unlabeled fine-tuning. It deliberately avoids
        selected_candidate.track_id correctness; only observed motion geometry
        and candidate availability shape the reward.
        """
        reward_scale = self.config.reward_scale
        track_dets = [det for det in prev_track.detections if not det.is_occluded]
        has_candidates = len(candidates) > 0
        missed_frames = max(0, int(getattr(prev_track, "missed_frames", 0)))

        if action == len(candidates) or selected_candidate is None:
            none_penalty = getattr(self.config, "physics_none_penalty", -0.35)
            if has_candidates:
                none_penalty *= getattr(self.config, "physics_none_with_candidate_multiplier", 2.0)
            if missed_frames > 0:
                none_penalty *= 0.75
            reward = none_penalty * reward_scale
            components = new_reward_components()
            add_component(components, "r_none", reward)
            return reward, {
                "action": "physics_none",
                "is_correct": False,
                "reward_components": components,
            }

        base_reward = getattr(self.config, "physics_association_base_reward", 1.2) * reward_scale
        survival_reward = getattr(self.config, "physics_survival_reward", 0.25) * reward_scale
        stable_min_len = int(getattr(self.config, "physics_stable_track_min_len", 4))
        track_len = len(track_dets)
        short_track_penalty = 0.0
        stable_track_bonus = 0.0
        if 0 < track_len < stable_min_len:
            short_track_penalty = (
                float(getattr(self.config, "physics_short_track_assoc_penalty", 0.0))
                * (stable_min_len - track_len)
                / max(1, stable_min_len - 1)
                * reward_scale
            )
        elif track_len >= stable_min_len:
            stable_track_bonus = float(getattr(self.config, "physics_stable_track_bonus", 0.0)) * reward_scale

        if not track_dets:
            components = new_reward_components()
            add_component(components, "r_physics", base_reward)
            return base_reward, {
                "action": "physics_associate",
                "is_correct": True,
                "distance": 0.0,
                "velocity": 0.0,
                "acceleration": 0.0,
                "turn_cosine": 1.0,
                "short_track_penalty": 0.0,
                "stable_track_bonus": 0.0,
                "base_reward": base_reward,
                "survival_reward": 0.0,
                "reward_components": components,
            }

        last = track_dets[-1]
        dt = max(1.0, float(selected_candidate.frame - last.frame))
        dx = float(selected_candidate.x - last.x)
        dz = float(selected_candidate.z - last.z)
        dist = float(np.sqrt(dx * dx + dz * dz))
        vx = dx / dt
        vz = dz / dt
        speed = float(np.sqrt(vx * vx + vz * vz))

        velocity_cap = max(1e-6, float(getattr(self.config, "physics_velocity_cap", 8.5)))
        distance_score = max(0.0, 1.0 - dist / (velocity_cap * dt))
        reward = base_reward
        components = new_reward_components()
        add_component(components, "r_physics", base_reward)
        distance_reward = getattr(self.config, "physics_distance_weight", 0.8) * distance_score * reward_scale
        reward += distance_reward
        add_component(components, "r_physics", distance_reward)

        accel = 0.0
        turn_cosine = 1.0
        cycle_error = 0.0
        cycle_reward = 0.0
        if len(track_dets) >= 2:
            prev = track_dets[-2]
            prev_dt = max(1.0, float(last.frame - prev.frame))
            prev_vx = float(last.x - prev.x) / prev_dt
            prev_vz = float(last.z - prev.z) / prev_dt
            dvx = vx - prev_vx
            dvz = vz - prev_vz
            accel = float(np.sqrt(dvx * dvx + dvz * dvz))
            accel_cap = max(1e-6, float(getattr(self.config, "physics_accel_cap", 3.0)))
            smooth_score = max(0.0, 1.0 - accel / accel_cap)
            smooth_reward = getattr(self.config, "physics_smoothness_weight", 1.4) * smooth_score * reward_scale
            reward += smooth_reward
            add_component(components, "r_physics", smooth_reward)

            prev_speed = float(np.sqrt(prev_vx * prev_vx + prev_vz * prev_vz))
            if prev_speed > 1e-6 and speed > 1e-6:
                turn_cosine = float((prev_vx * vx + prev_vz * vz) / (prev_speed * speed))
                turn_score = max(0.0, (turn_cosine + 1.0) * 0.5)
                turn_reward = getattr(self.config, "physics_turn_weight", 0.7) * turn_score * reward_scale
                reward += turn_reward
                add_component(components, "r_physics", turn_reward)

            predicted_x = float(last.x) + prev_vx * dt
            predicted_z = float(last.z) + prev_vz * dt
            cycle_error = float(np.sqrt((selected_candidate.x - predicted_x) ** 2 + (selected_candidate.z - predicted_z) ** 2))
            cycle_error_cap = max(1e-6, float(getattr(self.config, "physics_cycle_error_cap", 1.0)))
            cycle_score = max(0.0, 1.0 - cycle_error / cycle_error_cap)
            cycle_reward = (
                float(getattr(self.config, "physics_cycle_consistency_weight", 0.0))
                * cycle_score
                * reward_scale
            )
            if cycle_error > cycle_error_cap:
                cycle_reward += (
                    float(getattr(self.config, "physics_cycle_penalty", 0.0))
                    * min(cycle_error / cycle_error_cap - 1.0, 2.0)
                    * reward_scale
                )
            reward += cycle_reward
            add_component(components, "r_physics", cycle_reward)

        if speed > velocity_cap:
            jump_penalty = abs(float(getattr(self.config, "physics_jump_penalty", -2.0)))
            jump_reward = -jump_penalty * ((speed - velocity_cap) / velocity_cap) * reward_scale
            reward += jump_reward
            add_component(components, "r_physics", jump_reward)

        if missed_frames > 0:
            reconnect_reward = (
                getattr(self.config, "physics_reconnect_bonus", 0.5)
                * min(missed_frames, 3)
                * reward_scale
            )
            reward += reconnect_reward
            add_component(components, "r_traj", reconnect_reward)

        reward += short_track_penalty
        reward += stable_track_bonus
        reward += survival_reward
        add_component(components, "r_traj", short_track_penalty + stable_track_bonus + survival_reward)
        return reward, {
            "action": "physics_associate",
            "is_correct": True,
            "distance": dist,
            "velocity": speed,
            "acceleration": accel,
            "turn_cosine": turn_cosine,
            "cycle_error": cycle_error,
            "cycle_reward": cycle_reward,
            "short_track_penalty": short_track_penalty,
            "stable_track_bonus": stable_track_bonus,
            "base_reward": base_reward,
            "survival_reward": survival_reward,
            "reward_components": components,
        }
