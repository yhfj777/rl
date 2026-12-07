"""Train a trajectory-conditioned PPO association policy."""

import os
import sys
import time
import torch
import numpy as np
import logging
import random
from datetime import datetime
from typing import Dict, List, Tuple
from collections import defaultdict

from config.config import PPOConfig, TrackingConfig, LoggingConfig
from config.physics_reward_profiles import apply_physics_reward_profile
from config.ppo_physics_profiles import apply_ppo_physics_profile
from config.spur_reward_profiles import apply_spur_reward_profile
from train_config import build_training_ppo_config
from train_mixture import choose_training_domain, parse_training_mixture
from domain_teacher import (
    normalize_domain_path, parse_domain_schedule,
    parse_domain_teacher_map, resolve_domain_schedule,
)
from core.network import SharedPPOAgent
from core.ppo import PPOLearner
from domain_reward_profile import (
    apply_reward_profile, capture_reward_fields,
    parse_domain_reward_profile_map, resolve_reward_profile,
    restore_reward_fields,
)
from domain_teacher_regularization import (
    parse_domain_coefficient_map, resolve_domain_coefficient,
)
from joint_domain_update import build_transition_context, run_joint_update

from core.environment import TrackingEnvironment
from core.reward_components import (
    REWARD_COMPONENT_KEYS,
    add_component,
    aggregate_reward_components,
    components_from_info,
)
from core.trajectory_rewards import compute_competition_penalties, compute_unlabeled_trajectory_reward
from evaluate import compute_pairwise_tracking_metrics, evaluate_tracking

# Runtime output directories.
os.makedirs('logs', exist_ok=True)
os.makedirs('checkpoints', exist_ok=True)

# Training log handlers.
log_filename = f'logs/training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(log_filename)
    ]
)
logger = logging.getLogger(__name__)


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def attach_run_file_logger(log_dir: str) -> None:
    os.makedirs(log_dir, exist_ok=True)
    run_log_path = os.path.join(log_dir, "run.log")
    abs_run_log_path = os.path.abspath(run_log_path)
    for handler in logging.getLogger().handlers:
        if isinstance(handler, logging.FileHandler) and handler.baseFilename == abs_run_log_path:
            return
    file_handler = logging.FileHandler(run_log_path)
    file_handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    logging.getLogger().addHandler(file_handler)


def summarize_spur_terms(transitions: List[Dict]) -> Dict[str, float]:
    count = max(1, len(transitions))
    penalty_total = 0.0
    bonus_total = 0.0
    competition_penalty_total = 0.0
    active_count = 0
    for transition in transitions:
        info = transition.get('reward_info', {}) or {}
        penalty = float(info.get('spur_penalty', 0.0) or 0.0)
        bonus = float(info.get('spur_bonus', 0.0) or 0.0)
        competition_penalty = float(info.get('spur_competition_penalty', 0.0) or 0.0)
        penalty_total += penalty
        bonus_total += bonus
        competition_penalty_total += competition_penalty
        if penalty != 0.0 or bonus != 0.0:
            active_count += 1
    return {
        'penalty_mean': penalty_total / count,
        'bonus_mean': bonus_total / count,
        'competition_penalty_mean': competition_penalty_total / count,
        'net_mean': (penalty_total + bonus_total) / count,
        'active_rate': active_count / count,
    }


def apply_training_stability_profile(ppo_config: PPOConfig, profile: str) -> None:
    """Apply conservative PPO settings for stress-data fine-tuning."""
    if profile == 'none':
        return
    if profile in {'stress_stable', 'stress_switch_guarded'}:
        ppo_config.lr_actor = 5e-5
        ppo_config.lr_critic = 1e-4
        ppo_config.update_epochs = 3
        ppo_config.clip_epsilon = 0.12
        ppo_config.entropy_coef = 0.008
        ppo_config.max_grad_norm = 0.35
        ppo_config.batch_policy_inference = True
        if profile == 'stress_switch_guarded':
            # Use the conservative lifecycle settings for stress fine-tuning.
            ppo_config.reward_idswap_penalty = -12.0
            ppo_config.reward_wrong_association_penalty = -3.2
            ppo_config.reward_noise_association_penalty = -5.2
            ppo_config.reward_idswap_confirmed_multiplier = 1.85
            ppo_config.reward_idswap_unconfirmed_multiplier = 1.25
            ppo_config.reward_idswap_long_track_multiplier = 1.30
            ppo_config.reward_confirmed_bonus = 3.0
            ppo_config.reward_correct_association_base = 8.5
            ppo_config.reward_none_confirmed = -0.45
            ppo_config.reward_none_unconfirmed = -0.28
            ppo_config.reward_none_with_valid_confirmed_multiplier = 4.0
            ppo_config.reward_none_with_valid_unconfirmed_multiplier = 3.2
            ppo_config.train_block_confirmed_switch_update = True
        return
    raise ValueError(f"Unknown training stability profile: {profile}")


class PPOTrainer:
    """PPO trainer."""

    def __init__(
            self,
            data_path: str,
            ppo_config: PPOConfig,
            tracking_config: TrackingConfig,
            logging_config: LoggingConfig,
            device: torch.device = None,
            eval_data_path: str = None,
            teacher_kl_checkpoint: str = None,
            domain_teacher_checkpoints=None,
            train_domain_schedule=None,
            reward_profile_map=None,
            teacher_kl_map=None,
            imitation_anchor_map=None,
            train_domains=None,
    ):
        self.data_path = data_path
        self.eval_data_path = eval_data_path if eval_data_path else data_path
        self.train_domains = list(train_domains or parse_training_mixture(None, data_path))
        self.reward_profile_map = dict(reward_profile_map or {})
        self.baseline_reward_fields = capture_reward_fields(ppo_config)

        self.teacher_kl_map = dict(teacher_kl_map or {})
        self.imitation_anchor_map = dict(imitation_anchor_map or {})
        self.baseline_teacher_kl_coef = float(getattr(ppo_config, 'teacher_kl_coef', 0.0))
        self.baseline_imitation_anchor_coef = float(getattr(ppo_config, 'imitation_anchor_coef', 0.0))

        self.ppo_config = ppo_config
        self.tracking_config = tracking_config
        self.logging_config = logging_config


        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")


        os.makedirs(logging_config.log_dir, exist_ok=True)
        os.makedirs(logging_config.save_dir, exist_ok=True)
        attach_run_file_logger(logging_config.log_dir)


        self.domain_teacher_checkpoints = dict(domain_teacher_checkpoints or {})
        from core.status_schema import assert_status_checkpoint
        for checkpoint_path in dict.fromkeys(
                list(self.domain_teacher_checkpoints.values())
                + ([teacher_kl_checkpoint] if teacher_kl_checkpoint else [])):
            assert_status_checkpoint(checkpoint_path, ppo_config)
        if hasattr(ppo_config, 'ablation_structure'):
            from structure_gate import assert_checkpoint_structure
            teacher_paths = list(self.domain_teacher_checkpoints.values())
            if teacher_kl_checkpoint:
                teacher_paths.insert(0, teacher_kl_checkpoint)
            # Validate teacher checkpoints before constructing the student optimizer.
            for checkpoint_path in dict.fromkeys(teacher_paths):
                assert_checkpoint_structure(
                    checkpoint_path, ppo_config.ablation_structure,
                    registry_csv=getattr(ppo_config, 'ablation_registry_path', None))
        self.agent = SharedPPOAgent(ppo_config, self.device)
        self.teacher_agent = None
        self.default_teacher_checkpoint = teacher_kl_checkpoint
        self.teacher_agents_by_domain = {}
        self.teacher_checkpoint_by_domain = {}
        teacher_agent_cache = {}

        def load_frozen_teacher(checkpoint_path):
            checkpoint_key = str(checkpoint_path)
            if checkpoint_key in teacher_agent_cache:
                return teacher_agent_cache[checkpoint_key]
            formal = hasattr(ppo_config, 'ablation_structure')
            if formal:
                from structure_gate import assert_checkpoint_structure, load_checkpoint_with_gate
                assert_checkpoint_structure(
                    checkpoint_path, ppo_config.ablation_structure,
                    registry_csv=getattr(ppo_config, 'ablation_registry_path', None))
            teacher = SharedPPOAgent(ppo_config, self.device)
            if formal:
                load_checkpoint_with_gate(
                    teacher, checkpoint_path, ppo_config.ablation_structure,
                    registry_csv=getattr(ppo_config, 'ablation_registry_path', None))
            else:
                checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
                state_key = 'agent_state_dict' if 'agent_state_dict' in checkpoint else 'network_state_dict'
                teacher.network.load_state_dict(checkpoint[state_key], strict=True)
            teacher.eval_mode()
            for param in teacher.network.parameters():
                param.requires_grad_(False)
            teacher_agent_cache[checkpoint_key] = teacher
            logger.info("Loaded frozen teacher policy from %s", checkpoint_path)
            return teacher

        if teacher_kl_checkpoint:
            self.teacher_agent = load_frozen_teacher(teacher_kl_checkpoint)
        for domain_path, checkpoint_path in self.domain_teacher_checkpoints.items():
            domain_key = normalize_domain_path(domain_path)
            self.teacher_agents_by_domain[domain_key] = load_frozen_teacher(checkpoint_path)
            self.teacher_checkpoint_by_domain[domain_key] = checkpoint_path

        domains_by_key = {
            normalize_domain_path(domain.path): domain for domain in self.train_domains
        }
        schedule_keys = resolve_domain_schedule(
            domains_by_key.keys(), list(train_domain_schedule or [])
        )
        self.train_domain_schedule = [domains_by_key[key] for key in schedule_keys]
        self.learner = PPOLearner(self.agent, ppo_config, self.device, teacher_agent=self.teacher_agent)
        self.env = None  # Initialized when training starts.


        self.episode_rewards = []
        self.policy_losses = []
        self.value_losses = []
        self.entropies = []
        self.associations_per_episode = []
        self.best_eval_score = None
        self.best_eval_metrics = {}

    def _sample_train_start_frame(self, max_frames: int) -> int:
        """Sample the training episode start index.

        Evaluation stays fixed at frame 0; this only affects training rollouts.
        """
        if not getattr(self.ppo_config, 'random_train_start', False):
            return 0
        if self.env is None or not getattr(self.env, 'sorted_frames', None):
            return 0
        total_frames = len(self.env.sorted_frames)
        max_start = max(0, total_frames - max(1, max_frames))
        if max_start <= 0:
            return 0
        return random.randint(0, max_start)

    def train(self, num_episodes: int = None, max_frames: int = None):
        """Train for the requested number of episodes and frames per episode."""
        if num_episodes is None:
            num_episodes = self.ppo_config.num_episodes
        if max_frames is None:
            max_frames = self.ppo_config.max_frames_per_episode

        logger.info("=" * 60)
        logger.info("Starting PPO Training")
        logger.info("=" * 60)
        logger.info(f"Episodes: {num_episodes}")
        logger.info(f"Max frames per episode: {max_frames}")
        logger.info(f"Update interval: {self.ppo_config.update_interval}")
        logger.info("Training domains: %s", ", ".join(f"{d.path} (weight={d.weight:g})" for d in self.train_domains))
        logger.info(
            "PPO settings: lr_actor=%.2e lr_critic=%.2e update_epochs=%d batch_size=%d clip=%.3f entropy=%.4f teacher_kl=%.4f batch_policy=%s",
            self.ppo_config.lr_actor,
            self.ppo_config.lr_critic,
            self.ppo_config.update_epochs,
            self.ppo_config.batch_size,
            self.ppo_config.clip_epsilon,
            self.ppo_config.entropy_coef,
            getattr(self.ppo_config, 'teacher_kl_coef', 0.0),
            getattr(self.ppo_config, 'batch_policy_inference', False),
        )
        logger.info(
            "Reward settings: correct=%.2f confirmed_bonus=%.2f idsw=%.2f idsw_confirmed_x=%.2f none_confirmed=%.2f none_unconfirmed=%.2f",
            getattr(self.ppo_config, 'reward_correct_association_base', 0.0),
            getattr(self.ppo_config, 'reward_confirmed_bonus', 0.0),
            getattr(self.ppo_config, 'reward_idswap_penalty', 0.0),
            getattr(self.ppo_config, 'reward_idswap_confirmed_multiplier', 0.0),
            getattr(self.ppo_config, 'reward_none_confirmed', 0.0),
            getattr(self.ppo_config, 'reward_none_unconfirmed', 0.0),
        )
        logger.info("=" * 60)


        self.env = None
        active_train_path = None

        frame_count = 0
        update_count = 0

        joint_mode = bool(getattr(self.ppo_config, 'joint_domain_update', False))
        f3_enabled = bool(getattr(self.ppo_config, 'f3_successor_bootstrap', False))
        if f3_enabled:
            if joint_mode or any(not bool(getattr(self.ppo_config, key, False)) for key in
                                 ('f1_attention_dropout_fix', 'f2_termination_record',
                                  'f3_hidden_rowwise')):
                raise ValueError("F3 requires F1/F2/F3h and non-joint training")
            self.f3_policy_version = 0
            self.f3_budget = dict(collected_samples=0, consumed_samples=0,
                                  pending_samples=0, value_forward_calls=0,
                                  value_forward_rows=0, reserved_observation_frames=0,
                                  environment_frames=0, optimizer_steps=0)
        joint_update_episodes = max(1, int(getattr(self.ppo_config, 'joint_update_episodes', 6)))
        joint_pending_transitions = []

        for episode in range(num_episodes):
            logger.info(f"\n{'='*40}")
            logger.info(f"Episode {episode + 1}/{num_episodes}")
            logger.info(f"{'='*40}")

            selected_domain = (
                self.train_domain_schedule[episode % len(self.train_domain_schedule)]
                if self.train_domain_schedule
                else choose_training_domain(self.train_domains)
            )
            restore_reward_fields(self.ppo_config, self.baseline_reward_fields)
            reward_profile = resolve_reward_profile(
                selected_domain.path, self.reward_profile_map
            )
            apply_reward_profile(self.ppo_config, reward_profile)
            logger.info('Training episode reward profile: %s', reward_profile)

            self.ppo_config.teacher_kl_coef = resolve_domain_coefficient(
                selected_domain.path, self.teacher_kl_map, self.baseline_teacher_kl_coef
            )
            self.ppo_config.imitation_anchor_coef = resolve_domain_coefficient(
                selected_domain.path, self.imitation_anchor_map, self.baseline_imitation_anchor_coef
            )
            logger.info(
                'Training episode teacher KL=%.4f imitation anchor=%.4f',
                self.ppo_config.teacher_kl_coef, self.ppo_config.imitation_anchor_coef,
            )

            if selected_domain.path != active_train_path:
                self.env = TrackingEnvironment(
                    data_path=selected_domain.path,
                    ppo_config=self.ppo_config,
                    tracking_config=self.tracking_config,
                    device=self.device,
                    eval_mode=False,
                )
                active_train_path = selected_domain.path
            logger.info("Training episode domain: %s", selected_domain.path)
            selected_domain_key = normalize_domain_path(selected_domain.path)
            selected_teacher_agent = self.teacher_agents_by_domain.get(
                selected_domain_key, self.teacher_agent
            )
            selected_teacher_checkpoint = self.teacher_checkpoint_by_domain.get(
                selected_domain_key, self.default_teacher_checkpoint
            )
            if selected_teacher_agent is None and (
                getattr(self.ppo_config, 'teacher_kl_coef', 0.0) > 0
                or getattr(self.ppo_config, 'imitation_anchor_coef', 0.0) > 0
            ):
                raise RuntimeError(
                    "No teacher configured for training domain: " + selected_domain.path
                )
            self.learner.teacher_agent = selected_teacher_agent
            logger.info(
                "Training episode teacher: %s",
                selected_teacher_checkpoint if selected_teacher_checkpoint else "none",
            )


            start_frame_idx = self._sample_train_start_frame(max_frames)
            if start_frame_idx > 0:
                logger.info("  Training start frame index: %d", start_frame_idx)
            state = self.env.reset(frame_idx=start_frame_idx)
            # Agent IDs restart after reset; tag recovered transitions with the episode.
            self.env.agent_manager.begin_episode(
                episode,
                enabled=bool(getattr(self.ppo_config, 'f2_termination_record', False)),
            )
            total_reward = 0
            frame = 0
            done = False


            all_transitions = []
            timing_enabled = bool(getattr(self.ppo_config, 'profile_timing', False))
            env_step_time = 0.0
            collect_time = 0.0
            update_time = 0.0

            decision_frames = max_frames
            if f3_enabled:
                decision_frames = min(max_frames, len(self.env.sorted_frames) - start_frame_idx) - 1
                if decision_frames < 1:
                    raise ValueError("F3 needs at least one decision frame and one observation frame")
                self.env._f3_policy_version = self.f3_policy_version

            def close_f3_window(pending):
                nonlocal all_transitions, update_count, update_time
                from core.rollout_window import seal_window, successor_values
                if not all_transitions:
                    return
                successors = successor_values(
                    self.agent, pending, episode, self.f3_policy_version)
                self.f3_budget['value_forward_calls'] += int(bool(pending))
                self.f3_budget['value_forward_rows'] += len(pending)
                counts = seal_window(all_transitions, successors, self.f3_policy_version)
                logger.info("F3 window version=%d frame=%d counts=%s",
                            self.f3_policy_version, frame_count, counts)
                update_start = time.perf_counter()
                result = self._update_policy(all_transitions, episode=episode)
                update_time += time.perf_counter() - update_start
                self.f3_budget['consumed_samples'] += len(all_transitions)
                self.f3_budget['optimizer_steps'] += int(result.get('num_updates', 0))
                self.policy_losses.append(result.get('policy_loss', 0))
                self.value_losses.append(result.get('value_loss', 0))
                self.entropies.append(result.get('entropy', 0))
                update_count += 1
                self.f3_policy_version += 1
                self.env._f3_policy_version = self.f3_policy_version
                all_transitions = []
                self.agent.eval_mode()

            while not done and frame < decision_frames:

                step_start = time.perf_counter()
                self.agent.eval_mode()
                if (f3_enabled and all_transitions and
                        frame_count % self.ppo_config.update_interval == 0):
                    next_state, reward, done, info = self.env.step(
                        self.agent, before_policy=close_f3_window)
                else:
                    next_state, reward, done, info = self.env.step(self.agent)
                env_step_time += time.perf_counter() - step_start
                total_reward += reward
                frame += 1
                frame_count += 1

                # Collect new transitions from active tracks.
                collect_start = time.perf_counter()
                for agent_id, tracking_agent in self.env.agent_manager.active_agents.items():
                    num_rewards = len(tracking_agent.rewards)
                    if num_rewards > 0:
                        # Collect only transitions added since the previous update.
                        start_idx = getattr(tracking_agent, 'last_collected_idx', 0)
                        for i in range(start_idx, num_rewards):
                            transition = {
                                'agent_id': agent_id,
                                'reward': tracking_agent.rewards[i],
                                'log_prob': tracking_agent.log_probs[i],
                                'value': tracking_agent.values[i],
                                'done': tracking_agent.dones[i],
                                'domain_path': normalize_domain_path(selected_domain.path),
                                'teacher_kl_coef': float(getattr(self.ppo_config, 'teacher_kl_coef', 0.0)),
                                'imitation_anchor_coef': float(getattr(self.ppo_config, 'imitation_anchor_coef', 0.0)),

                                'action': tracking_agent.actions[i] if i < len(tracking_agent.actions) else 0,
                            }
                            if i < len(getattr(tracking_agent, 'reward_infos', [])):
                                reward_info = tracking_agent.reward_infos[i]
                                transition['reward_info'] = reward_info
                                transition['reward_components'] = components_from_info(reward_info)

                            if i < len(tracking_agent.states):
                                transition['state'] = tracking_agent.states[i]
                            # Use the same transition identity as terminated-track recovery.
                            transition['episode_index'] = int(episode)
                            transition['decision_index'] = int(i)
                            transition['transition_identity'] = (
                                int(episode), int(agent_id), int(i))
                            if f3_enabled:
                                transition['policy_version'] = transition['reward_info']['policy_version']
                                self.f3_budget['collected_samples'] += 1
                            all_transitions.append(transition)


                        tracking_agent.last_collected_idx = num_rewards
                # Collect pending transitions from tracks removed during the step.
                # Draining clears the recovered records.
                if bool(getattr(self.ppo_config, 'f2_termination_record', False)):
                    for recovered in self.env.agent_manager.drain_terminated(episode):
                        recovered.setdefault(
                            'domain_path', normalize_domain_path(selected_domain.path))
                        recovered.setdefault(
                            'teacher_kl_coef',
                            float(getattr(self.ppo_config, 'teacher_kl_coef', 0.0)))
                        recovered.setdefault(
                            'imitation_anchor_coef',
                            float(getattr(self.ppo_config, 'imitation_anchor_coef', 0.0)))
                        if f3_enabled:
                            recovered['policy_version'] = recovered['reward_info']['policy_version']
                            self.f3_budget['collected_samples'] += 1
                        all_transitions.append(recovered)
                collect_time += time.perf_counter() - collect_start


                if (not f3_enabled and not joint_mode and
                        frame_count % self.ppo_config.update_interval == 0 and all_transitions):
                    logger.info(f"  Update at frame {frame_count}"
                                f" buffer_transitions={len(all_transitions)}")
                    update_start = time.perf_counter()
                    update_info = self._update_policy(all_transitions, episode=episode)
                    update_time += time.perf_counter() - update_start
                    if self.device.type == 'cuda':
                        torch.cuda.empty_cache()
                    update_count += 1


                    self.policy_losses.append(update_info.get('policy_loss', 0))
                    self.value_losses.append(update_info.get('value_loss', 0))
                    self.entropies.append(update_info.get('entropy', 0))


                    all_transitions = []


                    if update_count % 10 == 0:
                        self.save_checkpoint(f"{self.logging_config.save_dir}/checkpoint_{update_count}.pt")


                if frame % 100 == 0:
                    avg_reward_per_frame = total_reward / max(1, frame)
                    avg_reward_per_assoc = total_reward / max(1, self.env.metrics['total_associations'])
                    logger.info(
                        f"  Frame {frame}, Reward: {total_reward:.2f}, "
                        f"Avg/frame: {avg_reward_per_frame:.4f}, "
                        f"Avg/assoc: {avg_reward_per_assoc:.4f}, "
                        f"Agents: {info['agent_count']}"
                    )
                    if timing_enabled:
                        logger.info(
                            "    Timing cumulative env/collect/update: %.2fs/%.2fs/%.2fs",
                            env_step_time,
                            collect_time,
                            update_time,
                        )

            if f3_enabled:
                if done:
                    raise ValueError("F3 reached EOF without its reserved successor frame")
                self.agent.eval_mode()
                self.env.step(self.agent, before_policy=close_f3_window, observation_only=True)
                self.f3_budget['reserved_observation_frames'] += 1
                self.f3_budget['environment_frames'] += frame
                self.f3_budget['pending_samples'] = len(all_transitions)
                if (self.f3_budget['collected_samples'] != self.f3_budget['consumed_samples']
                        or all_transitions or self.env.agent_manager.terminated_buffer):
                    raise ValueError("F3 window accounting did not close")
                logger.info("F3 actual budget: %s", self.f3_budget)


            for agent_id, tracking_agent in self.env.agent_manager.active_agents.items():
                track_info = tracking_agent.get_track_info()
                # Retain tracks containing at least one observation.
                if track_info['length'] > 0:
                    self.env.metrics['track_lengths'].append(track_info['length'])
                    self.env.metrics['smoothness_scores'].append(track_info['smoothness'])

            # Log collected transitions left unused at episode end.
            # Non-joint training discards these when the buffer resets.
            logger.info(
                "  Episode %d buffer_leftover_transitions=%d terminated_flushed_total=%d "
                "terminated_pending_drain=%d",
                episode + 1, len(all_transitions),
                int(getattr(self.env.agent_manager, 'terminated_flushed_total', 0)),
                len(getattr(self.env.agent_manager, 'terminated_buffer', [])),
            )
            if joint_mode:
                joint_pending_transitions.extend(all_transitions)

            self.episode_rewards.append(total_reward)
            self.associations_per_episode.append(self.env.metrics['total_associations'])

            logger.info(
                "  Episode %d finished: reward=%.2f associations=%d tracks_created=%d tracks_completed=%d",
                episode + 1,
                total_reward,
                self.env.metrics['total_associations'],
                self.env.metrics['total_tracks_created'],
                len(self.env.metrics['track_lengths']),
            )
            step_count = max(1, self.env.metrics.get('step_count', 0))
            avg_active_agents = self.env.metrics.get('step_agent_count_sum', 0) / step_count
            avg_unassociated_gt = self.env.metrics.get('step_unassociated_gt_sum', 0) / step_count
            if getattr(self.ppo_config, 'verbose_diagnostics', False):
                logger.info(f"    Avg active agents: {avg_active_agents:.2f}")
                logger.info(f"    Avg unassociated GT/frame: {avg_unassociated_gt:.2f}")
            action_total = max(1, self.env.metrics.get('action_total', 0))
            if getattr(self.ppo_config, 'verbose_diagnostics', False):
                logger.info(
                "    Action assoc/none/accepted/fallback/rejected: "
                f"{self.env.metrics.get('action_selected_assoc', 0)}/"
                f"{self.env.metrics.get('action_selected_none', 0)}/"
                f"{self.env.metrics.get('action_accepted_assoc', 0)}/"
                f"{self.env.metrics.get('action_fallback_assoc', 0)}/"
                f"{self.env.metrics.get('action_rejected_by_conflict', 0)}"
                )
                logger.info(
                "    Fallback blocked unconfirmed/confirmed_guard/weak: "
                f"{self.env.metrics.get('action_fallback_blocked_unconfirmed', 0)}/"
                f"{self.env.metrics.get('action_fallback_blocked_confirmed_guard', 0)}/"
                f"{self.env.metrics.get('action_fallback_blocked_weak_candidate', 0)}"
                )
                logger.info(
                "    Action rates assoc/none/accepted: "
                f"{self.env.metrics.get('action_selected_assoc', 0) / action_total:.3f}/"
                f"{self.env.metrics.get('action_selected_none', 0) / action_total:.3f}/"
                f"{self.env.metrics.get('action_accepted_assoc', 0) / action_total:.3f}"
                )
                logger.info(
                "    Reward actions correct/new/none/switch/wrong/noise: "
                f"{self.env.metrics.get('reward_action_associate', 0)}/"
                f"{self.env.metrics.get('reward_action_new_track_association', 0)}/"
                f"{self.env.metrics.get('reward_action_none', 0)}/"
                f"{self.env.metrics.get('reward_action_track_switch', 0)}/"
                f"{self.env.metrics.get('reward_action_wrong_association', 0)}/"
                f"{self.env.metrics.get('reward_action_noise_association', 0)}"
                )
                logger.info(
                "    Confirmed switch updates blocked: "
                f"{self.env.metrics.get('confirmed_switch_update_blocked', 0)}"
                )
                if getattr(self.ppo_config, 'physics_trajectory_reward_weight', 0.0) > 0:
                    logger.info(
                        "    Trajectory reward tracks/total/fragments/jumps: "
                        f"{self.env.metrics.get('trajectory_reward_tracks', 0)}/"
                        f"{self.env.metrics.get('trajectory_reward_total', 0.0):.3f}/"
                        f"{self.env.metrics.get('trajectory_reward_fragments', 0)}/"
                        f"{self.env.metrics.get('trajectory_reward_jumps', 0)}"
                    )
                if getattr(self.ppo_config, 'physics_competition_penalty_weight', 0.0) > 0:
                    logger.info(
                        "    Competition reward tracks/pairs/total: "
                        f"{self.env.metrics.get('competition_reward_tracks', 0)}/"
                        f"{self.env.metrics.get('competition_reward_pairs', 0)}/"
                        f"{self.env.metrics.get('competition_reward_total', 0.0):.3f}"
                    )
            mask_queries = max(1, self.env.metrics.get('mask_queries', 0))
            if getattr(self.ppo_config, 'verbose_diagnostics', False):
                logger.info(
                    "    Candidate mask avg pre/after/returned/empty: "
                    f"{self.env.metrics.get('mask_pre_physical_candidates', 0) / mask_queries:.2f}/"
                    f"{self.env.metrics.get('mask_after_physical_candidates', 0) / mask_queries:.2f}/"
                    f"{self.env.metrics.get('mask_returned_candidates', 0) / mask_queries:.2f}/"
                    f"{self.env.metrics.get('mask_empty_results', 0) / mask_queries:.3f}"
                )
                if getattr(self.ppo_config, 'priority_candidate_filter_mode', 'off') != 'off':
                    logger.info(
                        "    Priority candidate filter queries/risky/soft_penalty/hard_reject: "
                        f"{self.env.metrics.get('priority_filter_queries', 0)}/"
                        f"{self.env.metrics.get('priority_filter_risky_candidates', 0)}/"
                        f"{self.env.metrics.get('priority_filter_soft_penalties', 0)}/"
                        f"{self.env.metrics.get('priority_filter_hard_rejected', 0)}"
                    )


            if timing_enabled:
                logger.info(
                    "    Episode timing env/collect/update: %.2fs/%.2fs/%.2fs",
                    env_step_time,
                    collect_time,
                    update_time,
                )
                logger.info(
                    "    Env profile prepare/candidate/policy/conflict/reward/spawn/cleanup: "
                    "%.2fs/%.2fs/%.2fs/%.2fs/%.2fs/%.2fs/%.2fs",
                    self.env.metrics.get('profile_prepare_time', 0.0),
                    self.env.metrics.get('profile_candidate_time', 0.0),
                    self.env.metrics.get('profile_policy_time', 0.0),
                    self.env.metrics.get('profile_conflict_time', 0.0),
                    self.env.metrics.get('profile_reward_time', 0.0),
                    self.env.metrics.get('profile_spawn_time', 0.0),
                    self.env.metrics.get('profile_cleanup_time', 0.0),
                )
                logger.info(
                    "    Batch policy frames/agents: %d/%d",
                    self.env.metrics.get('profile_batch_policy_frames', 0),
                    self.env.metrics.get('profile_batch_policy_agents', 0),
                )

            if joint_mode and joint_pending_transitions and (episode + 1) % joint_update_episodes == 0:
                self._run_joint_domain_update(joint_pending_transitions, episode)
                joint_pending_transitions = []

            if (episode + 1) % self.ppo_config.eval_interval == 0:
                self._evaluate(episode + 1)


        if joint_pending_transitions:
            self._run_joint_domain_update(joint_pending_transitions, num_episodes - 1)

        self.save_checkpoint(f"{self.logging_config.save_dir}/final_model.pt")


        self._print_training_summary()

    def _run_joint_domain_update(self, transitions: List[Dict], episode: int) -> Dict:
        """Apply one joint PPO update using all scheduled-domain transitions."""
        logger.info("  Joint domain update: transitions=%d", len(transitions))
        update_info = self._update_policy(transitions, episode=episode)
        self.policy_losses.append(update_info.get('policy_loss', 0))
        self.value_losses.append(update_info.get('value_loss', 0))
        self.entropies.append(update_info.get('entropy', 0))
        return update_info

    def _f3h_normalise_hidden(self, hidden, index):
        """Explicit layout check for one row's incoming hidden.

        Returns [layers, 1, hidden]. Any other layout raises instead of silently
        dropping columns or rows.
        """
        hidden = hidden.detach().cpu()
        shape = list(hidden.shape)
        if hidden.dim() == 2:
            return hidden.unsqueeze(1)
        if hidden.dim() == 3:
            if hidden.size(1) == 1:
                if hidden.size(0) == 0:
                    raise ValueError("F3h: hidden row %d has an empty layer dimension %s"
                                     % (index, shape))
                return hidden
            if hidden.size(0) == 1:
                return hidden.transpose(0, 1).contiguous()
            raise ValueError(
                "F3h: hidden row %d has layout %s; expected [layers, 1, hidden] or "
                "[1, layers, hidden] (a single row must have a batch extent of 1)"
                % (index, shape))
        raise ValueError("F3h: hidden row %d has %d dimensions (shape %s); expected 2 or 3"
                         % (index, hidden.dim(), shape))

    def _f3h_rowwise_hidden_states(self, transitions, states):
        """F3h: build one hidden row per transition, in transition order.

        Default off -> the original rule (a tensor only when EVERY row has a top-level
        hidden, otherwise None). Default on -> never filter; pad missing rows with the
        network init hidden, so indices cannot shift. Identical rules apply to live
        records and to records recovered by F2.
        """
        if not bool(getattr(self.ppo_config, 'f3_hidden_rowwise', False)):
            hidden_list = [t.get('hidden_state') for t in transitions
                           if t.get('hidden_state') is not None]
            if hidden_list and len(hidden_list) == len(states):
                return torch.stack([h.detach().cpu() for h in hidden_list])
            return None

        if len(transitions) != len(states):
            raise ValueError(
                "F3h: %d transitions but %d state dicts; refusing to build a hidden tensor"
                % (len(transitions), len(states)))

        rows = []
        missing = 0
        from_state = 0
        conflicting = 0
        template = None
        for index, (transition, state) in enumerate(zip(transitions, states)):
            inner = state.get('hidden_state') if isinstance(state, dict) else None
            top = transition.get('hidden_state')
            if inner is not None and top is not None:
                if not torch.equal(inner.detach().cpu(), top.detach().cpu()):
                    raise ValueError(
                        "F3h: conflicting hidden states at row %d: "
                        "state['hidden_state'] and transition['hidden_state'] differ"
                        % index)
                conflicting += 1
            hidden = inner if inner is not None else top
            if inner is not None:
                from_state += 1
            if hidden is None:
                missing += 1
                if template is None:
                    template = self.agent.get_init_hidden(1).detach().cpu()
                hidden = template
            else:
                hidden = self._f3h_normalise_hidden(hidden, index)
            rows.append(hidden)
        if len(rows) != len(transitions):
            raise AssertionError(
                "F3h: built %d rows for %d transitions" % (len(rows), len(transitions)))
        stacked = torch.cat(rows, dim=1).contiguous().transpose(0, 1).contiguous()
        if stacked.shape[0] != len(transitions):
            raise AssertionError(
                "F3h: stacked hidden has %d rows, expected %d"
                % (stacked.shape[0], len(transitions)))
        self._f3h_hidden_stats = {
            'rows': len(rows), 'missing_rows': missing, 'from_state': from_state,
            'duplicate_consistent': conflicting, 'shape': list(stacked.shape),
        }
        return stacked

    def _f1_ppo_update(self, *args, **kwargs):
        """F1 switch: zero the attention dropout for the update forward only.

        core/ppo.py puts the network in train mode and neutralises nn.Dropout and
        nn.GRU, but nn.MultiheadAttention keeps dropout=0.1, which is applied in train
        mode and was not applied during eval-mode sampling. With the switch on, the
        original values are saved and restored on normal return, early return or
        exception. Default off -> identical to the original path.
        """
        saved = {}
        if bool(getattr(self.ppo_config, 'f1_attention_dropout_fix', False)):
            for module in self.agent.network.modules():
                if isinstance(module, torch.nn.MultiheadAttention):
                    saved[module] = module.dropout
                    module.dropout = 0.0
        try:
            return self.learner.ppo_update(*args, **kwargs)
        finally:
            for module, value in saved.items():
                module.dropout = value

    def _update_policy(self, transitions: List[Dict], episode: int = 0) -> Dict:
        """Update the policy from collected transitions and return loss statistics."""
        if not transitions:
            return {'policy_loss': 0, 'value_loss': 0, 'entropy': 0}

        self._apply_unlabeled_trajectory_rewards(transitions)
        component_totals = {
            key: sum(float(t.get('reward_components', {}).get(key, 0.0)) for t in transitions)
            for key in REWARD_COMPONENT_KEYS
        }
        component_means = {
            key: value / max(1, len(transitions))
            for key, value in component_totals.items()
        }
        spur_summary = summarize_spur_terms(transitions)
        priority_mode = getattr(self.ppo_config, 'reward_priority_mode', 'weighted')
        soft_priority_alpha = float(getattr(self.ppo_config, 'reward_soft_priority_alpha', 0.15))
        raw_reward_total = sum(float(t['reward']) for t in transitions)
        priority_adjustment_total = 0.0
        for transition in transitions:
            components = transition.setdefault(
                'reward_components',
                components_from_info(transition.get('reward_info', {})),
            )
            original_reward = float(transition['reward'])
            aggregated_reward = aggregate_reward_components(
                components,
                original_reward=original_reward,
                mode=priority_mode,
                soft_alpha=soft_priority_alpha,
            )
            transition['raw_reward'] = original_reward
            transition['reward'] = aggregated_reward
            priority_adjustment_total += aggregated_reward - original_reward


        # Compute temporal credit within each track. Flat GAE would bootstrap
        # across unrelated agents when their transitions share an update batch.
        if (hasattr(self.ppo_config, 'ablation_variant')
                or bool(getattr(self.ppo_config, 'ablation_instrumentation', False))):
            from reward_runtime import adapt_transitions
            transitions, reward_audit = adapt_transitions(transitions, self.ppo_config)
            if not hasattr(self, 'ablation_reward_audits'):
                self.ablation_reward_audits = []
            self.ablation_reward_audits.append(reward_audit)
            self.last_reward_audit = reward_audit
        advantages, returns = self.learner.compute_grouped_advantages(transitions)


        states = [t.get('state', {}) for t in transitions]
        actions = torch.tensor([t.get('action', 0) for t in transitions], dtype=torch.long)
        old_log_probs = torch.stack([
            t['log_prob'].detach().cpu() for t in transitions
        ]).view(-1)
        old_values = torch.stack([
            t['value'].detach().cpu() for t in transitions
        ]).view(-1)


        # Align incoming hidden states with transition rows.
        hidden_states = self._f3h_rowwise_hidden_states(transitions, states)
        if bool(getattr(self.ppo_config, 'f3_hidden_rowwise', False)):
            _hidden_stats = getattr(self, '_f3h_hidden_stats', {})
            logger.info(
                "    F3h hidden rows=%s from_state=%s missing_rows=%s shape=%s",
                _hidden_stats.get('rows'), _hidden_stats.get('from_state'),
                _hidden_stats.get('missing_rows'), _hidden_stats.get('shape'),
            )


        # Supervised updates replace the PPO objective with cross-entropy and
        # omit value loss; rollout data and auxiliary terms stay the same.
        policy_objective = getattr(self.ppo_config, 'policy_objective', 'ppo')
        supervised_labels = None
        use_value_loss = True
        label_stats = {}
        if policy_objective == 'supervised':
            label_values = [
                int(t.get('reward_info', {}).get('imitation_label', -1))
                for t in transitions
            ]
            supervised_labels = torch.tensor(label_values, dtype=torch.long)
            use_value_loss = False
            valid_labels = [v for v in label_values if v >= 0]
            none_index = int(getattr(self.ppo_config, 'num_candidates', 17 - 1))
            label_stats = {
                'supervised_label_valid': len(valid_labels),
                'supervised_label_ignored': len(label_values) - len(valid_labels),
                'supervised_label_none': sum(1 for v in valid_labels if v == none_index),
                'supervised_label_assoc': sum(1 for v in valid_labels if v != none_index),
                'supervised_label_total': len(label_values),
                'supervised_label_masked_fallback': sum(
                    1 for t in transitions
                    if int(t.get('reward_info', {}).get('imitation_label_masked_fallback', 0)) > 0
                ),
            }

        update_info = self._f1_ppo_update(
            states,
            actions,
            old_log_probs,
            advantages,
            returns,
            old_values=old_values,
            hidden_states=hidden_states,
            transition_domains=[t.get('domain_path') for t in transitions],
            teacher_agents_by_domain=self.teacher_agents_by_domain,
            teacher_kl_coefficients=[t.get('teacher_kl_coef', getattr(self.ppo_config, 'teacher_kl_coef', 0.0)) for t in transitions],
            imitation_anchor_coefficients=[t.get('imitation_anchor_coef', getattr(self.ppo_config, 'imitation_anchor_coef', 0.0)) for t in transitions],
            supervised_labels=supervised_labels,
            use_value_loss=use_value_loss,

            episode=episode,
        )
        if label_stats:
            update_info.update(label_stats)
        update_info['reward_component_totals'] = component_totals
        update_info['reward_component_means'] = component_means
        update_info['reward_priority_mode'] = priority_mode
        update_info['reward_soft_priority_alpha'] = soft_priority_alpha
        update_info['raw_reward_total'] = raw_reward_total
        update_info['priority_adjustment_total'] = priority_adjustment_total

        if policy_objective == 'supervised':
            logger.info(
                "    Supervised labels: total=%d valid=%d ignored=%d assoc=%d none=%d "
                "masked_fallback=%d empty_batches=%d",
                label_stats.get('supervised_label_total', 0),
                label_stats.get('supervised_label_valid', 0),
                label_stats.get('supervised_label_ignored', 0),
                label_stats.get('supervised_label_assoc', 0),
                label_stats.get('supervised_label_none', 0),
                label_stats.get('supervised_label_masked_fallback', 0),
                update_info.get('supervised_empty_batches', 0),
            )

        try:
            _gt_blocked = int(self.env.metrics.get('confirmed_switch_update_blocked', 0))
        except Exception:
            _gt_blocked = -1
        logger.info("    GT-guard: confirmed_switch_update_blocked=%d", _gt_blocked)

        logger.info(f"    Policy loss: {update_info['policy_loss']:.4f}")
        logger.info(f"    Value loss: {update_info['value_loss']:.4f}")
        logger.info(f"    Entropy: {update_info['entropy']:.4f}")  # Report positive entropy.
        logger.info(f"    Entropy loss: {update_info.get('entropy_loss', 0):.4f}")  # Entropy loss is the negative entropy.

        logger.info(f"    Aux motion loss: {update_info.get('aux_motion_loss', 0):.4f}")
        logger.info(
            "    Approx KL: mean=%.6f max=%.6f early_stops=%d updates=%d checks=%d",
            float(update_info.get('approx_kl', 0.0)),
            float(update_info.get('max_approx_kl', 0.0)),
            int(update_info.get('kl_early_stop_count', 0)),
            int(update_info.get('num_updates', 0)),
            int(update_info.get('num_kl_checks', 0)),
        )
        if update_info.get('actor_updates_skipped', 0) > 0 or getattr(self.ppo_config, 'freeze_actor_episodes', 0) > 0:
            logger.info(
                "    Actor updates: applied=%d skipped=%d",
                int(update_info.get('actor_updates', 0)),
                int(update_info.get('actor_updates_skipped', 0)),
            )
        logger.info(
            "    Reward components mean id/physics/traj/compete/none: "
            "%.4f/%.4f/%.4f/%.4f/%.4f",
            component_means.get('r_id', 0.0),
            component_means.get('r_physics', 0.0),
            component_means.get('r_traj', 0.0),
            component_means.get('r_compete', 0.0),
            component_means.get('r_none', 0.0),
        )
        if getattr(self.ppo_config, 'spur_reward_weight', 0.0) > 0:
            logger.info(
                "    Spur shaping mean penalty/bonus/competition/net active_rate: %.5f/%.5f/%.5f/%.5f %.4f",
                spur_summary['penalty_mean'],
                spur_summary['bonus_mean'],
                spur_summary['competition_penalty_mean'],
                spur_summary['net_mean'],
                spur_summary['active_rate'],
            )
        logger.info(
            "    Reward priority mode: %s alpha=%.3f raw_total=%.3f adjustment=%.3f",
            priority_mode,
            soft_priority_alpha,
            raw_reward_total,
            priority_adjustment_total,
        )
        if getattr(self.ppo_config, 'teacher_kl_coef', 0.0) > 0:
            logger.info(f"    Teacher KL loss: {update_info.get('teacher_kl_loss', 0):.4f}")

        return update_info

    def _apply_unlabeled_trajectory_rewards(self, transitions: List[Dict]) -> None:
        """Add delayed unlabeled track-quality reward to same-agent transitions."""
        trajectory_weight = float(getattr(self.ppo_config, 'physics_trajectory_reward_weight', 0.0))
        competition_weight = float(getattr(self.ppo_config, 'physics_competition_penalty_weight', 0.0))
        if (trajectory_weight <= 0.0 and competition_weight <= 0.0) or self.env is None:
            return

        by_agent = defaultdict(list)
        for transition in transitions:
            by_agent[transition.get('agent_id')].append(transition)

        applied_count = 0
        total_bonus = 0.0
        total_fragments = 0
        total_jumps = 0
        active_agents = getattr(self.env.agent_manager, 'active_agents', {})
        if trajectory_weight > 0.0:
            for agent_id, agent_transitions in by_agent.items():
                tracking_agent = active_agents.get(agent_id)
                if tracking_agent is None or not agent_transitions:
                    continue
                bonus, info = compute_unlabeled_trajectory_reward(
                    tracking_agent.track,
                    self.ppo_config,
                )
                if bonus == 0.0:
                    continue
                per_transition_bonus = bonus / len(agent_transitions)
                for transition in agent_transitions:
                    transition['reward'] += per_transition_bonus
                    components = transition.setdefault('reward_components', components_from_info(transition.get('reward_info', {})))
                    add_component(components, 'r_traj', per_transition_bonus)
                applied_count += 1
                total_bonus += bonus
                total_fragments += int(info.get('fragments', 0))
                total_jumps += int(info.get('jumps', 0))

        competition_penalties, competition_info = compute_competition_penalties(
            active_agents,
            self.ppo_config,
        )
        total_competition_penalty = 0.0
        for agent_id, penalty in competition_penalties.items():
            agent_transitions = by_agent.get(agent_id, [])
            if not agent_transitions:
                continue
            per_transition_penalty = penalty / len(agent_transitions)
            for transition in agent_transitions:
                transition['reward'] += per_transition_penalty
                components = transition.setdefault('reward_components', components_from_info(transition.get('reward_info', {})))
                add_component(components, 'r_compete', per_transition_penalty)
            total_competition_penalty += penalty

        if applied_count or competition_penalties:
            metrics = self.env.metrics
            metrics['trajectory_reward_tracks'] = metrics.get('trajectory_reward_tracks', 0) + applied_count
            metrics['trajectory_reward_total'] = metrics.get('trajectory_reward_total', 0.0) + total_bonus
            metrics['trajectory_reward_fragments'] = metrics.get('trajectory_reward_fragments', 0) + total_fragments
            metrics['trajectory_reward_jumps'] = metrics.get('trajectory_reward_jumps', 0) + total_jumps
            metrics['competition_reward_tracks'] = metrics.get('competition_reward_tracks', 0) + len(competition_penalties)
            metrics['competition_reward_pairs'] = metrics.get('competition_reward_pairs', 0) + int(competition_info.get('competition_pairs', 0))
            metrics['competition_reward_total'] = metrics.get('competition_reward_total', 0.0) + total_competition_penalty

    def _collect_validation_predictions(self, eval_env: TrackingEnvironment) -> Dict:
        raw_all_predictions = {}
        raw_confirmed_predictions = {}

        for tracking_agent in eval_env.agent_manager.get_all_created_agents():
            detections = [d for d in tracking_agent.track.detections if not d.is_occluded]
            if detections:
                raw_all_predictions[tracking_agent.track_id] = detections
            if tracking_agent.track.confirmed and len(detections) >= 2:
                raw_confirmed_predictions[tracking_agent.track_id] = detections

        try:
            from evaluate import PPOMultiObjectTracker
            helper = object.__new__(PPOMultiObjectTracker)
            helper.ppo_config = self.ppo_config
            merged_all = helper._merge_all_tracks(raw_all_predictions, aggressive=False)
            merged_confirmed = helper._merge_confirmed_tracks(raw_confirmed_predictions, aggressive=False)
        except Exception as exc:
            logger.warning("Validation post-merge failed, using raw predictions: %s", exc)
            merged_all = raw_all_predictions
            merged_confirmed = raw_confirmed_predictions

        return {
            'all': merged_all,
            'confirmed': merged_confirmed,
        }

    def _evaluate(self, episode: int):
        """Evaluate the current policy."""
        logger.info(f"\n{'='*40}")
        logger.info(f"Evaluation at Episode {episode}")
        logger.info(f"{'='*40}")


        self.agent.eval_mode()

        eval_env = TrackingEnvironment(
            data_path=self.eval_data_path,
            ppo_config=self.ppo_config,
            tracking_config=self.tracking_config,
            device=self.device,
            eval_mode=True
        )

        state = eval_env.reset(frame_idx=0)
        total_reward = 0
        frame = 0
        done = False
        eval_max_frames = getattr(self.ppo_config, 'eval_max_frames', None)
        if eval_max_frames is not None:
            logger.info("  Evaluation max frames: %d", eval_max_frames)

        while not done and (eval_max_frames is None or frame < eval_max_frames):
            next_state, reward, done, info = eval_env.step(self.agent)
            total_reward += reward
            frame += 1

        metrics = eval_env.get_evaluation_metrics()
        val_metrics = {}
        predictions = self._collect_validation_predictions(eval_env)
        validation_output_mode = getattr(self.ppo_config, 'validation_output_mode', 'confirmed')
        validation_predictions = predictions.get(validation_output_mode, predictions['confirmed'])
        all_val_metrics = {}
        confirmed_val_metrics = {}
        try:
            val_metrics.update(evaluate_tracking(self.eval_data_path, validation_predictions))
            val_metrics.update(compute_pairwise_tracking_metrics(self.eval_data_path, validation_predictions))
            all_val_metrics.update(evaluate_tracking(self.eval_data_path, predictions['all']))
            all_val_metrics.update(compute_pairwise_tracking_metrics(self.eval_data_path, predictions['all']))
            confirmed_val_metrics.update(evaluate_tracking(self.eval_data_path, predictions['confirmed']))
            confirmed_val_metrics.update(compute_pairwise_tracking_metrics(self.eval_data_path, predictions['confirmed']))
        except Exception as exc:
            logger.warning("Validation metric calculation failed: %s", exc)

        logger.info(f"  Evaluation results:")
        logger.info(
            "    reward=%.2f associations=%d tracks_created=%d tracks_completed=%d",
            total_reward,
            metrics['total_associations'],
            metrics['total_tracks_created'],
            metrics['total_tracks_completed'],
        )
        conversion_rate = (
            metrics['total_tracks_completed'] / max(1, metrics['total_tracks_created'])
        )
        if getattr(self.ppo_config, 'verbose_diagnostics', False):
            logger.info(f"    Track completion rate: {conversion_rate:.4f}")
            logger.info(f"    Avg track length: {metrics['avg_track_length']:.2f}")
            logger.info(f"    Avg smoothness: {metrics['avg_smoothness']:.4f}")
            logger.info(
            "    Reward actions correct/new/none/switch/wrong/noise: "
            f"{metrics.get('reward_action_associate', 0)}/"
            f"{metrics.get('reward_action_new_track_association', 0)}/"
            f"{metrics.get('reward_action_none', 0)}/"
            f"{metrics.get('reward_action_track_switch', 0)}/"
            f"{metrics.get('reward_action_wrong_association', 0)}/"
            f"{metrics.get('reward_action_noise_association', 0)}"
            )
        action_total = max(1, metrics.get('action_total', 0))
        if getattr(self.ppo_config, 'verbose_diagnostics', False):
            logger.info(
            "    Eval actions assoc/none/none_with_candidates/accepted/fallback/rejected: "
            f"{metrics.get('action_selected_assoc', 0)}/"
            f"{metrics.get('action_selected_none', 0)}/"
            f"{metrics.get('action_selected_none_with_candidates', 0)}/"
            f"{metrics.get('action_accepted_assoc', 0)}/"
            f"{metrics.get('action_fallback_assoc', 0)}/"
            f"{metrics.get('action_rejected_by_conflict', 0)}"
            )
            logger.info(
            "    Eval action rates assoc/none/accepted: %.3f/%.3f/%.3f",
            metrics.get('action_selected_assoc', 0) / action_total,
            metrics.get('action_selected_none', 0) / action_total,
            metrics.get('action_accepted_assoc', 0) / action_total,
            )
        mask_queries = max(1, metrics.get('mask_queries', 0))
        if getattr(self.ppo_config, 'verbose_diagnostics', False):
            logger.info(
                "    Eval candidate mask avg pre/after/returned/empty: %.2f/%.2f/%.2f/%.3f",
                metrics.get('mask_pre_physical_candidates', 0) / mask_queries,
                metrics.get('mask_after_physical_candidates', 0) / mask_queries,
                metrics.get('mask_returned_candidates', 0) / mask_queries,
                metrics.get('mask_empty_results', 0) / mask_queries,
            )
        if getattr(self.ppo_config, 'profile_timing', False):
            logger.info(
                "    Eval env profile prepare/candidate/policy/conflict/reward/spawn/cleanup: "
                "%.2fs/%.2fs/%.2fs/%.2fs/%.2fs/%.2fs/%.2fs",
                metrics.get('profile_prepare_time', 0.0),
                metrics.get('profile_candidate_time', 0.0),
                metrics.get('profile_policy_time', 0.0),
                metrics.get('profile_conflict_time', 0.0),
                metrics.get('profile_reward_time', 0.0),
                metrics.get('profile_spawn_time', 0.0),
                metrics.get('profile_cleanup_time', 0.0),
            )
            logger.info(
                "    Eval batch policy frames/agents: %d/%d",
                metrics.get('profile_batch_policy_frames', 0),
                metrics.get('profile_batch_policy_agents', 0),
            )
        if val_metrics:
            if (
                getattr(self.ppo_config, 'verbose_diagnostics', False)
                and validation_output_mode != 'all'
                and all_val_metrics
            ):
                logger.info(
                    "    Validation all-track check: MOTA=%.4f Precision=%.4f Recall=%.4f Jmap=%.4f IDSW=%d",
                    all_val_metrics['MOTA'],
                    all_val_metrics['pair_precision'],
                    all_val_metrics['pair_recall'],
                    all_val_metrics['jmap'],
                    all_val_metrics['id_switches'],
                )
            if (
                getattr(self.ppo_config, 'verbose_diagnostics', False)
                and validation_output_mode != 'confirmed'
                and confirmed_val_metrics
            ):
                logger.info(
                    "    Validation confirmed-track check: MOTA=%.4f Precision=%.4f Recall=%.4f Jmap=%.4f IDSW=%d",
                    confirmed_val_metrics['MOTA'],
                    confirmed_val_metrics['pair_precision'],
                    confirmed_val_metrics['pair_recall'],
                    confirmed_val_metrics['jmap'],
                    confirmed_val_metrics['id_switches'],
                )
            best_metric_name = getattr(self.ppo_config, 'best_metric', 'jmap')
            score = val_metrics.get(best_metric_name, val_metrics['jmap'])
            logger.info("    Validation MOT/Jmap metrics (%s tracks):", validation_output_mode)
            logger.info(f"      MOTA: {val_metrics['MOTA']:.4f}")
            logger.info(f"      Precision: {val_metrics['pair_precision']:.4f}")
            logger.info(f"      Recall: {val_metrics['pair_recall']:.4f}")
            logger.info(f"      Jmap: {val_metrics['jmap']:.4f}")
            logger.info(f"      Signed Jmap: {val_metrics['signed_jmap']:.4f}")
            logger.info(f"      ID Switches: {val_metrics['id_switches']}")

            if self.best_eval_score is None or score > self.best_eval_score:
                self.best_eval_score = score
                self.best_eval_metrics = val_metrics
                best_path = os.path.join(self.logging_config.save_dir, 'best_val_model.pt')
                self.save_checkpoint(best_path, extra={
                    'best_eval_score': self.best_eval_score,
                    'best_eval_metrics': self.best_eval_metrics,
                    'best_eval_episode': episode,
                })
                logger.info(
                    "    New best validation model: %s=%.4f at episode %d",
                    best_metric_name,
                    self.best_eval_score,
                    episode,
                )


        self.agent.train_mode()

    def _print_training_summary(self):
        """Print the training summary."""
        logger.info("\n" + "=" * 60)
        logger.info("Training Summary")
        logger.info("=" * 60)
        logger.info(f"Total episodes: {len(self.episode_rewards)}")
        logger.info(f"Average episode reward: {np.mean(self.episode_rewards):.2f} +/- {np.std(self.episode_rewards):.2f}")
        logger.info(f"Max episode reward: {np.max(self.episode_rewards):.2f}")
        logger.info(f"Min episode reward: {np.min(self.episode_rewards):.2f}")
        logger.info(f"Average associations: {np.mean(self.associations_per_episode):.2f}")
        logger.info(f"Average policy loss: {np.mean(self.policy_losses) if self.policy_losses else 0:.4f}")
        logger.info(f"Average value loss: {np.mean(self.value_losses) if self.value_losses else 0:.4f}")
        logger.info("=" * 60)

    def save_checkpoint(self, path: str, extra: Dict = None):
        """Save a checkpoint."""
        checkpoint = {
            'agent_state_dict': self.agent.network.state_dict(),
            'optimizer_state_dict': self.agent.optimizer.state_dict(),
            'episode_rewards': self.episode_rewards,
            'policy_losses': self.policy_losses,
            'value_losses': self.value_losses,
            'entropies': self.entropies,
            'config': self.ppo_config
        }
        if extra:
            checkpoint.update(extra)
        if (hasattr(self.ppo_config, 'ablation_structure')
                or hasattr(self.agent.network, 'structure_metadata')):
            from structure_gate import structure_payload
            checkpoint['structure_metadata'] = structure_payload(self.agent.network)
        from core.status_schema import status_version
        checkpoint['status_feature_version'] = status_version(self.ppo_config)
        torch.save(checkpoint, path)
        logger.info(f"Checkpoint saved to {path}")

    def load_checkpoint(
            self,
            path: str,
            load_optimizer: bool = True,
            reset_training_state: bool = False,
    ):
        """Load a checkpoint."""
        from core.status_schema import assert_status_checkpoint
        assert_status_checkpoint(path, self.ppo_config)
        formal = hasattr(self.ppo_config, 'ablation_structure')
        if formal:
            from structure_gate import load_checkpoint_with_gate
            load_checkpoint_with_gate(
                self.agent, path, self.ppo_config.ablation_structure,
                registry_csv=getattr(self.ppo_config, 'ablation_registry_path', None))
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        if not formal:
            self.agent.network.load_state_dict(checkpoint['agent_state_dict'], strict=True)
        if load_optimizer and 'optimizer_state_dict' in checkpoint:
            try:
                self.agent.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            except ValueError:
                if formal:
                    raise
                logger.warning("Optimizer state is incompatible with the current network; using a fresh optimizer state")
        for param_group in self.agent.optimizer.param_groups:
            if param_group.get('name') == 'critic':
                param_group['lr'] = self.ppo_config.lr_critic
            else:
                param_group['lr'] = self.ppo_config.lr_actor
        if reset_training_state:
            self.episode_rewards = []
            self.policy_losses = []
            self.value_losses = []
            self.entropies = []
            self.associations_per_episode = []
            self.best_eval_score = None
            self.best_eval_metrics = {}
        else:
            self.episode_rewards = checkpoint.get('episode_rewards', [])
            self.best_eval_score = checkpoint.get('best_eval_score', None)
            self.best_eval_metrics = checkpoint.get('best_eval_metrics', {})
        logger.info(
            "Checkpoint loaded from %s (load_optimizer=%s, reset_training_state=%s)",
            path,
            load_optimizer,
            reset_training_state,
        )


def main():
    """Run training from the command line."""
    import argparse

    parser = argparse.ArgumentParser(description='PPO Microbubble Tracking Training')
    parser.add_argument('--data', type=str, default='data/frontend_sim/train_tracks.csv',
                        help='Path to training data file')
    parser.add_argument('--train-domain-mixture', type=str, default=None,
                        help='Weighted training domains: PATH=WEIGHT,PATH=WEIGHT; selects one domain per episode')
    parser.add_argument('--eval-data', type=str, default='data/frontend_sim/val_tracks.csv',
                        help='Path to evaluation data file')
    parser.add_argument('--episodes', type=int, default=100,
                        help='Number of training episodes')
    parser.add_argument('--max-frames', type=int, default=2000,
                        help='Maximum frames per episode')
    parser.add_argument('--random-train-start', action='store_true',
                        help='Start each training episode from a random frame window instead of frame 0')
    parser.add_argument('--update-interval', type=int, default=200,
                        help='Update policy every N frames (reduce if OOM)')
    parser.add_argument('--eval-interval', type=int, default=1,
                        help='Run validation every N episodes and save best_val_model.pt')
    parser.add_argument('--eval-max-frames', type=int, default=None,
                        help='Maximum frames per validation run; default evaluates the full validation split')
    parser.add_argument('--best-metric', type=str, choices=['jmap', 'MOTA', 'pair_recall', 'pair_precision'],
                        default='jmap',
                        help='Validation metric used to select best_val_model.pt')
    parser.add_argument('--validation-output-mode', type=str, choices=['all', 'confirmed'],
                        default='confirmed',
                        help='Track set used for validation metrics and best_val_model.pt selection')
    parser.add_argument('--lr-actor', type=float, default=None,
                        help='Override PPO actor learning rate')
    parser.add_argument('--lr-critic', type=float, default=None,
                        help='Override PPO critic learning rate')
    parser.add_argument('--update-epochs', type=int, default=None,
                        help='Override PPO update epochs per batch')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Override PPO minibatch size for policy updates')
    parser.add_argument('--entropy-coef', type=float, default=None,
                        help='Override PPO entropy coefficient')
    parser.add_argument('--candidate-v-mode', type=str, choices=['raw', 'median', 'zero', 'local_displacement'],
                        default='raw',
                        help='Candidate v feature supplied to the policy network during training')
    parser.add_argument('--candidate-v-value', type=float, default=0.0,
                        help='Unscaled candidate v fallback value used by replacement candidate-v modes')
    parser.add_argument('--max-distance', type=float, default=None,
                        help='Override PPOConfig.max_distance for candidate search')
    parser.add_argument('--candidate-distance-cap', type=float, default=None,
                        help='Override PPOConfig.physical_candidate_distance_cap')
    parser.add_argument('--candidate-distance-cap-max', type=float, default=None,
                        help='Override PPOConfig.physical_candidate_distance_cap_max')
    parser.add_argument('--post-merge-distance-base', type=float, default=None,
                        help='Override PPOConfig.post_merge_distance_base')
    parser.add_argument('--aux-pseudo-target-max-distance', type=float, default=None,
                        help='Override PPOConfig.aux_pseudo_target_max_distance')
    parser.add_argument('--teacher-kl-checkpoint', type=str, default=None,
                        help='Frozen teacher checkpoint for KL regularization')
    parser.add_argument('--domain-teacher-map', type=str, default=None,
                        help='Per-domain frozen teachers: TRAIN_DATA=CHECKPOINT,...')
    parser.add_argument('--domain-reward-profile-map', type=str, default=None,
                        help='Per-domain reward profiles: TRAIN_DATA=PROFILE,...')

    parser.add_argument('--train-domain-schedule', type=str, default=None,
                        help='Deterministic comma-separated training data paths')
    parser.add_argument('--domain-teacher-kl-map', type=str, default=None,
                        help='Per-domain teacher KL coefficients: TRAIN_DATA=VALUE,...')
    parser.add_argument('--domain-imitation-anchor-map', type=str, default=None,
                        help='Per-domain imitation anchor coefficients: TRAIN_DATA=VALUE,...')

    parser.add_argument('--teacher-kl-coef', type=float, default=0.0,
                        help='Weight for KL regularization against the frozen teacher policy')
    parser.add_argument('--ppo-target-kl', type=float, default=0.0,
                        help='Stop remaining PPO minibatches when approximate KL exceeds this value; <=0 disables')
    parser.add_argument('--imitation-anchor-coef', type=float, default=0.0,
                        help='Small hard-anchor weight for the frozen teacher argmax action')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--output-dir', type=str, default='checkpoints',
                        help='Output directory for checkpoints')
    parser.add_argument('--log-dir', type=str, default='logs',
                        help='Directory for logs')
    parser.add_argument('--exclude-noise', action='store_true',
                        help='Ignore label=0 detections and reproduce the old association-only setup')
    parser.add_argument('--observation-truth-mode', type=str,
                        choices=['label_blind', 'legacy_truth_aware'],
                        default='label_blind',
                        help='Hide or expose CSV GT fields to the runtime policy')
    parser.add_argument('--unlabeled-training', action='store_true',
                        help='Hide GT track IDs and noise labels inside the training environment')
    parser.add_argument('--ppo-physics-profile', type=str, choices=['learned', 'strict', 'balanced', 'very_strict', 'recall_guarded', 'hard_noise_guarded'],
                        default='learned',
                        help='Physical candidate-gating profile for training')
    parser.add_argument('--training-stability-profile', type=str, choices=['none', 'stress_stable', 'stress_switch_guarded'],
                        default='none',
                        help='Conservative PPO hyper-parameter preset for stress-data fine-tuning')
    parser.add_argument('--reward-mode', type=str, choices=['supervised', 'physics', 'hybrid'],
                        default='supervised',
                        help='Reward source: GT labels, physics-only weak labels, or mixed shaping')
    parser.add_argument('--policy-objective', type=str, choices=['ppo', 'supervised'],
                        default='ppo',
                        help='Policy objective: PPO clipped surrogate, or online cross-entropy on recorded association labels')
    parser.add_argument('--emit-imitation-labels', action='store_true',
                        help='Attach supervised association labels to training transitions')
    parser.add_argument('--allow-confirmed-switch-update', action='store_true',
                        help='Disable the GT-driven block that discards confirmed-track switch updates during training')
    parser.add_argument('--f1-attention-dropout-fix', action='store_true',
                        help='F1 (2026-09-21): zero the attention dropout for the '
                             'update forward only (default off)')
    parser.add_argument('--f3-hidden-rowwise', action='store_true',
                        help='F3h (2026-09-21): pass the incoming hidden state to the '
                             'update row-by-row, padding missing rows with the init '
                             'hidden (default off)')
    parser.add_argument('--f3-successor-bootstrap', action='store_true',
                        help='F3 isolated audit: same-policy successor bootstrap and final-window update')
    parser.add_argument('--f2-termination-record', action='store_true',
                        help='F2 (2026-09-21): recover uncollected transitions when a '
                             'track is removed and mark its true last transition as '
                             'terminated (default off; recording only)')
    parser.add_argument('--reward-priority-mode', type=str, choices=['weighted', 'priority', 'soft_priority'],
                        default='weighted',
                        help='Scalar reward aggregation: historical weighted reward or priority-constrained components')
    parser.add_argument('--reward-soft-priority-alpha', type=float, default=0.15,
                        help='Max lower-priority positive compensation as a fraction of high-priority violations')
    parser.add_argument('--priority-candidate-filter-mode', type=str, choices=['off', 'soft', 'hard'],
                        default='off',
                        help='Label-free priority candidate filtering mode')
    parser.add_argument('--priority-candidate-filter-radius', type=float, default=None,
                        help='Competitor confirmed-track radius for priority candidate filtering')
    parser.add_argument('--priority-candidate-filter-margin', type=float, default=None,
                        help='Required margin for a candidate to be considered closer to a competitor')
    parser.add_argument('--priority-candidate-filter-penalty', type=float, default=None,
                        help='Soft score penalty for priority-risky candidates')
    parser.add_argument('--physics-reward-profile', type=str, choices=['none', 'conservative', 'noise_aware', 'fragment_guarded', 'cycle_guarded', 'trajectory_guarded', 'competition_guarded'],
                        default='none',
                        help='Physics reward shaping preset for physics-only or hybrid reward training')
    parser.add_argument('--spur-reward-profile', type=str, choices=['none', 'conservative', 'strong'],
                        default='none',
                        help='Supervised/hybrid reward shaping for suppressing short fragmented spur tracks')
    parser.add_argument('--physics-hybrid-weight', type=float, default=None,
                        help='Override PPOConfig.physics_hybrid_weight')
    parser.add_argument('--physics-cycle-consistency-weight', type=float, default=None,
                        help='Override PPOConfig.physics_cycle_consistency_weight')
    parser.add_argument('--physics-cycle-error-cap', type=float, default=None,
                        help='Override PPOConfig.physics_cycle_error_cap')
    parser.add_argument('--physics-cycle-penalty', type=float, default=None,
                        help='Override PPOConfig.physics_cycle_penalty')
    parser.add_argument('--physics-trajectory-reward-weight', type=float, default=None,
                        help='Override PPOConfig.physics_trajectory_reward_weight')
    parser.add_argument('--physics-trajectory-fragment-penalty', type=float, default=None,
                        help='Override PPOConfig.physics_trajectory_fragment_penalty')
    parser.add_argument('--physics-trajectory-jump-penalty', type=float, default=None,
                        help='Override PPOConfig.physics_trajectory_jump_penalty')
    parser.add_argument('--physics-competition-penalty-weight', type=float, default=None,
                        help='Override PPOConfig.physics_competition_penalty_weight')
    parser.add_argument('--physics-competition-radius', type=float, default=None,
                        help='Override PPOConfig.physics_competition_radius')
    parser.add_argument('--physics-competition-penalty', type=float, default=None,
                        help='Override PPOConfig.physics_competition_penalty')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to a checkpoint to resume from')
    parser.add_argument('--warm-start', action='store_true',
                        help='Load --resume model weights only; start fresh optimizer and validation history')
    parser.add_argument('--spawn-target-active-factor', type=float, default=None,
                        help='Override PPOConfig.spawn_target_active_factor')
    parser.add_argument('--spawn-deficit-fill-factor', type=float, default=None,
                        help='Override PPOConfig.spawn_deficit_fill_factor')
    parser.add_argument('--dynamic-spawn-hard-cap', type=int, default=None,
                        help='Override PPOConfig.dynamic_spawn_hard_cap')
    parser.add_argument('--confirmed-miss-frame-limit', type=int, default=None,
                        help='Override PPOConfig.confirmed_miss_frame_limit')
    parser.add_argument('--unconfirmed-multi-hit-miss-frame-limit', type=int, default=None,
                        help='Override PPOConfig.unconfirmed_multi_hit_miss_frame_limit')
    parser.add_argument('--unconfirmed-single-hit-miss-frame-limit', type=int, default=None,
                        help='Override PPOConfig.unconfirmed_single_hit_miss_frame_limit')
    parser.add_argument('--profile-timing', action='store_true',
                        help='Log cumulative rollout/transition/update timing for performance diagnosis')
    parser.add_argument('--verbose-diagnostics', action='store_true',
                        help='Print detailed action/reward/candidate diagnostics')
    parser.add_argument('--batch-policy-inference', action='store_true',
                        help='Evaluate all same-frame agent policies in one batched network call')
    parser.add_argument('--no-batch-policy-inference', action='store_true',
                        help='Disable batched policy inference even if a preset enables it')
    parser.add_argument('--centralized-critic-mode', type=str,
                        choices=['none', 'global_summary', 'neighborhood'], default='none',
                        help='Value function context; actor execution remains local')
    parser.add_argument('--centralized-critic-hidden-dim', type=int, default=128,
                        help='Hidden width of the optional global-summary value correction')
    parser.add_argument('--centralized-neighbor-count', type=int, default=8,
                        help='Number of nearby active tracks visible to the neighborhood centralized critic')
    parser.add_argument('--freeze-actor-episodes', type=int, default=0,
                        help='Skip actor parameter updates for the first N training episodes')
    parser.add_argument('--max-policy-loss-for-actor-update', type=float, default=0.0,
                        help='Skip actor update for a minibatch when abs(policy loss) exceeds this value; <=0 disables')
    parser.add_argument('--advantage-clip', type=float, default=0.0,
                        help='Clamp normalized advantages to +/- this value before PPO update; <=0 disables')
    parser.add_argument('--joint-domain-update', action='store_true',
                        help='Accumulate scheduled domains and update PPO jointly')
    parser.add_argument('--joint-update-episodes', type=int, default=6,
                        help='Number of episodes per joint PPO update')

    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for Python, NumPy, and PyTorch')

    args = parser.parse_args()
    try:
        train_domains = parse_training_mixture(args.train_domain_mixture, args.data)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        domain_reward_profile_map = parse_domain_reward_profile_map(args.domain_reward_profile_map)

        domain_teacher_kl_map = parse_domain_coefficient_map(args.domain_teacher_kl_map)
        domain_imitation_anchor_map = parse_domain_coefficient_map(args.domain_imitation_anchor_map)

        domain_teacher_checkpoints = parse_domain_teacher_map(args.domain_teacher_map)
        train_domain_schedule = parse_domain_schedule(args.train_domain_schedule)
        resolve_domain_schedule(
            [domain.path for domain in train_domains], train_domain_schedule
        )
    except ValueError as exc:
        parser.error(str(exc))
    argv_list = sys.argv[1:]
    explicit_overrides = set()
    for action in parser._actions:
        for option in action.option_strings:
            if any(token == option or token.startswith(option + "=") for token in argv_list):
                explicit_overrides.add(action.dest)
                break
    args._explicit_overrides = explicit_overrides
    if args.seed is not None:
        set_random_seed(args.seed)
        logger.info("Random seed set to %d", args.seed)
    teacher_loss_enabled = args.teacher_kl_coef > 0 or args.imitation_anchor_coef > 0
    if teacher_loss_enabled and not args.teacher_kl_checkpoint and not domain_teacher_checkpoints:
        if args.resume:
            args.teacher_kl_checkpoint = args.resume
        else:
            parser.error("A default or domain teacher is required when teacher loss is enabled")
    for checkpoint_path in set(domain_teacher_checkpoints.values()):
        if not os.path.isfile(checkpoint_path):
            parser.error("Domain teacher checkpoint does not exist: " + checkpoint_path)


    checkpoint_config = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
        checkpoint_config = checkpoint.get('config', None)
        if checkpoint_config is not None:
            logger.info("Training config inherited from checkpoint: %s", args.resume)
        else:
            logger.warning("Checkpoint has no saved config; using default training config")

    ppo_config = build_training_ppo_config(args, checkpoint_config)
    ppo_config.joint_domain_update = args.joint_domain_update
    ppo_config.joint_update_episodes = args.joint_update_episodes

    ppo_config.imitation_anchor_coef = args.imitation_anchor_coef
    tracking_config = TrackingConfig()
    logging_config = LoggingConfig()
    logging_config.save_dir = args.output_dir
    logging_config.log_dir = args.log_dir
    tracking_config.include_noise_detections = not args.exclude_noise
    tracking_config.unlabeled_training = args.unlabeled_training
    tracking_config.observation_truth_mode = args.observation_truth_mode
    ppo_config.policy_objective = args.policy_objective
    ppo_config.f1_attention_dropout_fix = bool(args.f1_attention_dropout_fix)
    ppo_config.f2_termination_record = bool(args.f2_termination_record)
    ppo_config.f3_hidden_rowwise = bool(args.f3_hidden_rowwise)
    ppo_config.f3_successor_bootstrap = bool(args.f3_successor_bootstrap)
    logger.info("F3 successor bootstrap: %s", ppo_config.f3_successor_bootstrap)
    ppo_config.emit_imitation_labels = bool(
        args.emit_imitation_labels or args.policy_objective == 'supervised'
    )
    # The GT-driven confirmed-switch block defaults to on; the controlled
    # comparison disables it explicitly so that neither arm inherits a
    # truth-informed intervention on the training rollout.
    ppo_config.train_block_confirmed_switch_update = not args.allow_confirmed_switch_update
    logger.info(
        "Control config: policy_objective=%s emit_imitation_labels=%s "
        "f1_attention_dropout_fix=%s "
        "f2_termination_record=%s "
        "f3_hidden_rowwise=%s "
        "block_confirmed_switch_update=%s ppo_target_kl=%.3f freeze_actor_episodes=%d "
        "max_policy_loss_for_actor_update=%.3f imitation_anchor_coef=%.4f "
        "teacher_kl_coef=%.4f entropy_coef=%.4f batch_size=%s seed=%s",
        ppo_config.policy_objective,
        ppo_config.emit_imitation_labels,
        bool(getattr(ppo_config, 'f1_attention_dropout_fix', False)),
        bool(getattr(ppo_config, 'f2_termination_record', False)),
        bool(getattr(ppo_config, 'f3_hidden_rowwise', False)),
        ppo_config.train_block_confirmed_switch_update,
        float(getattr(ppo_config, 'ppo_target_kl', 0.0)),
        int(getattr(ppo_config, 'freeze_actor_episodes', 0)),
        float(getattr(ppo_config, 'max_policy_loss_for_actor_update', 0.0)),
        float(getattr(ppo_config, 'imitation_anchor_coef', 0.0)),
        float(getattr(ppo_config, 'teacher_kl_coef', 0.0)),
        float(getattr(ppo_config, 'entropy_coef', 0.0)),
        getattr(ppo_config, 'batch_size', None),
        args.seed,
    )


    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


    trainer = PPOTrainer(
        data_path=args.data,
        ppo_config=ppo_config,
        tracking_config=tracking_config,
        logging_config=logging_config,
        device=device,
        eval_data_path=args.eval_data,
        teacher_kl_checkpoint=args.teacher_kl_checkpoint,
        domain_teacher_checkpoints=domain_teacher_checkpoints,
        train_domain_schedule=train_domain_schedule,
        reward_profile_map=domain_reward_profile_map,
        teacher_kl_map=domain_teacher_kl_map,
        imitation_anchor_map=domain_imitation_anchor_map,
        train_domains=train_domains,
    )
    if args.resume:
        trainer.load_checkpoint(
            args.resume,
            load_optimizer=not args.warm_start,
            reset_training_state=args.warm_start,
        )

    trainer.train(num_episodes=args.episodes, max_frames=args.max_frames)


if __name__ == "__main__":
    main()
