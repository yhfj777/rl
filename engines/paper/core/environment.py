"""Multi-track association environment with candidate arbitration."""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import torch
from collections import defaultdict
import logging
import json
import os
from core.agent import get_supervision_track_id
import time
import json
import os

from core.agent import (
    Detection,
    Track,
    TrackingAgent,
    AgentManager,
    get_supervision_label,
    get_supervision_track_id,
)
from core.network import SharedPPOAgent
from core.optional_reject_mask import limit_optional_reject
from core.ppo import PPOLearner, TrajectoryInfo
from core.priority_candidate_filter import compute_priority_candidate_filter
from core.reward_components import add_component, components_from_info
from core.centralized_state import build_global_summary, build_neighborhood_context
from config.config import PPOConfig, TrackingConfig

logger = logging.getLogger(__name__)


def _hide_detection_labels_for_unlabeled_training(track_id: int, label: int) -> Tuple[int, int]:
    return -1, 1


def compute_imitation_label(
    gt_track_id,
    candidates: List[Detection],
    action_mask=None,
    num_candidates: int = 16,
) -> Tuple[int, int, int]:
    """Supervised association label for the online supervised arm.

    Returns ``(label, valid, masked_fallback)``:

    * ``label`` is the index of the first candidate whose supervision track id
      equals the track's own ``gt_track_id`` (searching only the first
      ``num_candidates`` entries), else the canonical ``none`` index.
    * The labelled action must be executable: if the identity candidate is
      masked out by ``action_mask`` we fall back to ``none`` and report
      ``masked_fallback=1``; if ``none`` is masked out as well the query has no
      executable action and is invalid.
    * Tracks without a supervised identity (``gt_track_id`` missing or <= 0) are
      invalid: ``label = -1``, ``valid = 0``.

    The label describes the correct association at decision time; it is never
    used to advance the trajectory.
    """
    none_index = int(num_candidates)
    if gt_track_id is None or int(gt_track_id) <= 0:
        return -1, 0, 0

    label = none_index
    for candidate_index, candidate in enumerate(candidates[:none_index]):
        if (
            get_supervision_label(candidate) == 1
            and get_supervision_track_id(candidate) == gt_track_id
        ):
            label = int(candidate_index)
            break

    masked_fallback = 0
    if action_mask is not None:
        mask = action_mask
        if hasattr(mask, "bool"):
            mask = mask.bool().cpu()
        if len(mask) < none_index + 1:
            # Mask without a none slot: no executable action is guaranteed.
            return -1, 0, masked_fallback
        if not bool(mask[label]):
            label = none_index
            masked_fallback = 1
        if not bool(mask[none_index]):
            return -1, 0, masked_fallback

    return label, 1, masked_fallback


def _runtime_truth_fields(track_id: int, label: int, mode: str) -> Tuple[int, int]:
    if mode == "legacy_truth_aware":
        return track_id, label
    if mode == "label_blind":
        return -1, 1
    raise ValueError(f"Invalid observation_truth_mode: {mode}")


@dataclass
class EnvironmentState:
    """环境状态"""
    frame: int
    frame_detections: List[Detection]
    active_agents: Dict[int, TrackingAgent]
    candidate_to_agent: Dict[int, int]  # 检测点 -> 关联的智能体ID
    used_detections: set  # 已使用的检测点


def derive_executed_action(accepted, selected_candidate, action, num_candidates,
                           block_track_update, policy_action):
    """Action-record separation (2026-09-21): what the environment actually executed.

    Returns (executed_action, not_executed_reason, policy_action_executed).

    * an accepted proposal with a detection  -> that association index was executed;
    * the `none` action index                -> the environment executed `none`
      (either the policy chose it or a rule forced it);
    * anything else                          -> the policy proposed an association that
      was NOT executed; `executed_action` is None (a not-executed sentinel), which is
      deliberately different from the `none` action index.
    """
    none_index = int(num_candidates)
    if accepted and selected_candidate is not None:
        return int(action), None, int(action) == int(policy_action)
    if int(action) == none_index:
        return int(action), None, int(action) == int(policy_action)
    reason = 'switch_update_blocked' if block_track_update else 'conflict_rejected'
    return None, reason, False


class TrackingEnvironment:
    """
    微泡追踪环境

    状态空间：
    - 每条活跃轨迹的状态由GRU编码的历史特征表示
    - 候选点特征包含相对位移、速度变化、距离、置信度

    动作空间：
    - 离散动作：选择关联哪个候选点，或不关联
    - 动作维度 = N_candidates + 1（最后一位表示"不关联"）

    奖励设计：
    - 即时奖励：平滑度奖励 + 距离奖励 - 大跳变惩罚
    - 延迟奖励：轨迹长度、平滑度、完整度
    """

    def __init__(
            self,
            data_path: str,
            ppo_config: PPOConfig,
            tracking_config: TrackingConfig,
            device: torch.device,
            eval_mode: bool = False
    ):
        self.data_path = data_path
        self.ppo_config = ppo_config
        self.tracking_config = tracking_config
        self.device = device
        self.eval_mode = eval_mode
        self.frame_rate = float(getattr(tracking_config, "frame_rate", 50.0))
        self.sequence_manifest = None

        self.frame_detections = self._load_data()
        self.sorted_frames = sorted(self.frame_detections.keys())

        self.agent_manager = AgentManager(
            max_history_frames=tracking_config.max_history_frames,
            max_agents=tracking_config.max_agents_per_frame,
            device=device
        )

        self.trajectory_tracker = None  # 将在reset中初始化
        self.learner = None

        self.current_frame_idx = 0
        self.current_frame = None
        self._frame_detection_positions = None
        self._frame_detection_amplitudes = None
        self._frame_detection_index_map = {}
        self._active_predicted_position_map = {}
        self._active_predicted_positions_array = np.empty((0, 2), dtype=np.float32)
        self._confirmed_predicted_positions_array = np.empty((0, 2), dtype=np.float32)
        self.oracle_rollout = False
        self.oracle_bypass_candidates = False
        self.oracle_lifecycle = False
        self.oracle_dedup_spawn = False
        self.coverage_diagnostics = False
        self.switch_risk_diagnostics = False
        # Action tracing is enabled when a JSONL output path is set.
        self._action_trace_path = os.environ.get('PPO_ACTION_TRACE_PATH', '').strip()
        self._action_trace_handle = None

        self.metrics = {
            'total_associations': 0,
            'total_tracks_created': 0,
            'total_false_positives': 0,
            'total_false_negatives': 0,
            'id_switches': 0,
            'track_lengths': [],
            'smoothness_scores': [],
            'step_count': 0,
            'step_agent_count_sum': 0,
            'step_unassociated_gt_sum': 0,
            'profile_prepare_time': 0.0,
            'profile_candidate_time': 0.0,
            'profile_policy_time': 0.0,
            'profile_conflict_time': 0.0,
            'profile_reward_time': 0.0,
            'profile_spawn_time': 0.0,
            'profile_cleanup_time': 0.0,
            'profile_batch_policy_frames': 0,
            'profile_batch_policy_agents': 0,
            'conflict_total': 0,
            'conflict_multi': 0,
            'guard_applicable': 0,
            'guard_overrides': 0,
        }
        self._init_diagnostic_metrics()

        # 奖励配置 - 平衡创建和续命
        self.reward_config = {
            # Keep spawn rewards small; frontend_sim has many short-lived tracks,
            # so creation must not dominate true temporal association.
            'new_track_creation_base_reward': 0.2,
            'new_track_gt_match_reward': 0.8,
            'track_continuation_reward': 8.0,
            'track_survival_bonus': 0.25,
            'coverage_reward_per_gt': 0.6,
            'wrong_association_penalty': -5.0,
        }

    def _init_diagnostic_metrics(self):
        self.metrics.update({
            'mask_queries': 0,
            'mask_pre_physical_candidates': 0,
            'mask_after_physical_candidates': 0,
            'mask_returned_candidates': 0,
            'mask_empty_results': 0,
            'priority_filter_queries': 0,
            'priority_filter_risky_candidates': 0,
            'priority_filter_soft_penalties': 0,
            'priority_filter_hard_rejected': 0,
            'aux_transition_count': 0,
            'aux_target_count': 0,
            'aux_pseudo_target_count': 0,
            'action_total': 0,
            'action_selected_assoc': 0,
            'action_selected_none': 0,
            'action_selected_none_with_candidates': 0,
            'action_accepted_assoc': 0,
            'action_rejected_by_conflict': 0,
            'action_fallback_assoc': 0,
            'action_fallback_blocked_unconfirmed': 0,
            'action_fallback_blocked_confirmed_guard': 0,
            'action_fallback_blocked_weak_candidate': 0,
            'eval_confirmed_assoc_guard_blocked': 0,
            'eval_switch_pollution_guard_blocked': 0,
            'eval_global_match_edges': 0,
            'eval_global_match_assigned': 0,
            'eval_assist_total': 0,
            'eval_assist_from_none': 0,
            'eval_assist_to_better': 0,
            'guard_override_from_unconfirmed': 0,
            'guard_override_from_short': 0,
            'oracle_policy_actions': 0,
            'oracle_policy_hits': 0,
            'oracle_policy_none': 0,
            'oracle_bypass_hits': 0,
            'oracle_bypass_none': 0,
            'oracle_lifecycle_spawned': 0,
            'oracle_spawn_dedup_skipped': 0,
            'coverage_frames': 0,
            'coverage_gt_detections': 0,
            'coverage_gt_with_active_agent': 0,
            'coverage_gt_without_active_agent': 0,
            'coverage_agent_queries': 0,
            'coverage_agent_gt_in_candidates': 0,
            'coverage_agent_gt_missing_candidates': 0,
            'reward_action_associate': 0,
            'reward_action_new_track_association': 0,
            'reward_action_none': 0,
            'reward_action_track_switch': 0,
            'reward_action_wrong_association': 0,
            'reward_action_noise_association': 0,
            'confirmed_switch_update_blocked': 0,
            'switch_diag_correct': 0,
            'switch_diag_switch': 0,
            'switch_diag_correct_low_prob': 0,
            'switch_diag_switch_low_prob': 0,
            'switch_diag_correct_mid_prob': 0,
            'switch_diag_switch_mid_prob': 0,
            'switch_diag_correct_high_prob': 0,
            'switch_diag_switch_high_prob': 0,
            'switch_diag_correct_far_pred': 0,
            'switch_diag_switch_far_pred': 0,
            'switch_diag_correct_other_closer': 0,
            'switch_diag_switch_other_closer': 0,
            'switch_diag_correct_rank0': 0,
            'switch_diag_switch_rank0': 0,
            'switch_diag_correct_confirmed': 0,
            'switch_diag_switch_confirmed': 0,
            'oracle_candidate_queries': 0,
            'oracle_gt_in_search': 0,
            'oracle_gt_after_physical': 0,
            'oracle_gt_after_pred_gate': 0,
            'oracle_gt_after_reassoc_guard': 0,
            'oracle_gt_in_returned': 0,
        })

    def _open_action_trace(self):
        if not self._action_trace_path or self._action_trace_handle is not None:
            return
        trace_path = os.path.abspath(self._action_trace_path)
        os.makedirs(os.path.dirname(trace_path) or '.', exist_ok=True)
        self._action_trace_handle = open(trace_path, 'w', encoding='utf-8')

    @staticmethod
    def _action_trace_prob(probs, action):
        if probs is None or action is None:
            return None
        try:
            action = int(action)
        except (TypeError, ValueError):
            return None
        if action < 0 or action >= probs.shape[-1]:
            return None
        return float(probs.reshape(-1)[action].item())

    def _write_action_trace(self, record):
        if self._action_trace_handle is None:
            return
        self._action_trace_handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + '\n')
        self._action_trace_handle.flush()

    def _load_data(self) -> Dict[int, List[Detection]]:
        """加载轨迹数据"""
        import pandas as pd

        # 尝试多种路径格式
        possible_paths = [
            self.data_path,
            os.path.join(os.path.dirname(__file__), '..', self.data_path),
            os.path.join(os.path.dirname(__file__), '..', '..', self.data_path),
        ]

        data = None
        for path in possible_paths:
            if os.path.exists(path):
                logger.info(f"Loading data from {path}")
                if path.endswith('.csv'):
                    # 数据文件没有表头，使用列索引
                    df = pd.read_csv(path, header=None)
                    frame_dict = defaultdict(list)
                    for _, row in df.iterrows():
                        # Columns: frame, track_id, x, z, v, pha, w, a, label.
                        # track_id/label are supervision truth; label_blind mode
                        # hides them from runtime policy and lifecycle code.
                        source_track_id = int(row[1])
                        source_label = int(row[8])
                        runtime_track_id, runtime_label = _runtime_truth_fields(
                            source_track_id,
                            source_label,
                            getattr(self.tracking_config, "observation_truth_mode", "label_blind"),
                        )
                        detection = Detection(
                            frame=int(row[0]),
                            track_id=runtime_track_id,
                            x=float(row[2]),
                            z=float(row[3]),
                            v=float(row[4]),
                            pha=float(row[5]),
                            w=float(row[6]),
                            a=float(row[7]),
                            label=runtime_label,
                            is_occluded=False,
                            gt_track_id=source_track_id,
                            gt_label=source_label,
                        )
                        if getattr(self.tracking_config, "unlabeled_training", False) and not self.eval_mode:
                            detection.track_id, detection.label = _hide_detection_labels_for_unlabeled_training(
                                detection.track_id,
                                detection.label,
                            )
                        frame_dict[detection.frame].append(detection)
                    self._apply_sequence_manifest(path, frame_dict)
                    data = dict(frame_dict)
                    break

        if data is None:
            raise FileNotFoundError(f"Could not find data file: {self.data_path}")

        total_detections = sum(len(dets) for dets in data.values())
        logger.info(f"Loaded {total_detections} detections across {len(data)} frames")
        return data

    def _apply_sequence_manifest(self, data_path: str, frame_dict) -> None:
        """Load an optional sidecar manifest and materialize declared empty frames."""
        manifest_path = os.path.splitext(data_path)[0] + ".manifest.json"
        if not os.path.exists(manifest_path):
            return

        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if not isinstance(manifest, dict):
            raise ValueError(f"Sequence manifest must be a JSON object: {manifest_path}")

        try:
            frame_start = int(manifest["frame_start"])
            frame_end = int(manifest["frame_end"])
            frame_rate = float(manifest["frame_rate"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Manifest requires integer frame_start/frame_end and numeric frame_rate: {manifest_path}"
            ) from exc
        if frame_end < frame_start:
            raise ValueError(f"Manifest frame_end must be >= frame_start: {manifest_path}")
        if not np.isfinite(frame_rate) or frame_rate <= 0:
            raise ValueError(f"Manifest frame_rate must be finite and positive: {manifest_path}")

        for frame in range(frame_start, frame_end + 1):
            frame_dict.setdefault(frame, [])
        self.frame_rate = frame_rate
        self.sequence_manifest = manifest
        logger.info(
            "Loaded sequence manifest from %s (frames=%s..%s, frame_rate=%s)",
            manifest_path,
            frame_start,
            frame_end,
            frame_rate,
        )

    def _print_dataset_stats(self):
        """打印数据集统计信息"""
        # 计算每帧的检测点数量
        frame_counts = {f: len(dets) for f, dets in self.frame_detections.items()}

        # 有效检测点（label=1）
        valid_counts = {}
        track_ids = set()
        for frame, dets in self.frame_detections.items():
            valid = [d for d in dets if get_supervision_label(d) == 1]
            valid_counts[frame] = len(valid)
            for d in valid:
                track_ids.add(get_supervision_track_id(d))

        avg_per_frame = np.mean(list(frame_counts.values()))
        max_per_frame = max(frame_counts.values())
        min_per_frame = min(frame_counts.values())
        avg_valid = np.mean(list(valid_counts.values()))
        max_valid = max(valid_counts.values())

        logger.info("=" * 60)
        logger.info("Dataset Statistics:")
        logger.info(f"  Total frames: {len(self.frame_detections)}")
        logger.info(f"  Total unique tracks: {len(track_ids)}")
        logger.info(f"  Detections per frame: avg={avg_per_frame:.1f}, max={max_per_frame}, min={min_per_frame}")
        logger.info(f"  Valid detections (label=1) per frame: avg={avg_valid:.1f}, max={max_valid}")
        logger.info(f"  Include noise detections: {self.tracking_config.include_noise_detections}")
        logger.info(f"  Max agents allowed: {self.tracking_config.max_agents_per_frame}")
        logger.info("=" * 60)

        self._stats_printed = True

    def _prepare_frame_caches(self, valid_detections: List[Detection]):
        self._frame_detection_positions = np.array(
            [[det.x, det.z] for det in valid_detections], dtype=np.float32
        ) if valid_detections else np.empty((0, 2), dtype=np.float32)
        self._frame_detection_amplitudes = np.zeros(
            len(valid_detections), dtype=np.float32
        ) if valid_detections else np.empty((0,), dtype=np.float32)
        self._frame_detection_index_map = {
            id(det): idx for idx, det in enumerate(valid_detections)
        }

        active_position_map = {}
        active_positions = []
        confirmed_positions = []
        for active_agent in self.agent_manager.active_agents.values():
            predicted_pos = self._estimate_track_position(active_agent)
            active_position_map[active_agent.track_id] = predicted_pos
            if predicted_pos is None:
                continue
            active_positions.append(predicted_pos)
            if active_agent.track.confirmed:
                confirmed_positions.append(predicted_pos)

        self._active_predicted_position_map = active_position_map
        self._active_predicted_positions_array = (
            np.array(active_positions, dtype=np.float32)
            if active_positions else np.empty((0, 2), dtype=np.float32)
        )
        self._confirmed_predicted_positions_array = (
            np.array(confirmed_positions, dtype=np.float32)
            if confirmed_positions else np.empty((0, 2), dtype=np.float32)
        )

    def reset(self, frame_idx: int = 0) -> EnvironmentState:
        """
        重置环境

        Args:
            frame_idx: 起始帧索引

        Returns:
            环境状态
        """
        self.current_frame_idx = frame_idx
        self.current_frame = self.sorted_frames[frame_idx] if frame_idx < len(self.sorted_frames) else None
        self._open_action_trace()

        self.agent_manager.reset()

        self.metrics = {
            'total_associations': 0,
            'total_tracks_created': 0,
            'total_false_positives': 0,
            'total_false_negatives': 0,
            'id_switches': 0,
            'track_lengths': [],
            'smoothness_scores': [],
            'step_count': 0,
            'step_agent_count_sum': 0,
            'step_unassociated_gt_sum': 0,
            'profile_prepare_time': 0.0,
            'profile_candidate_time': 0.0,
            'profile_policy_time': 0.0,
            'profile_conflict_time': 0.0,
            'profile_reward_time': 0.0,
            'profile_spawn_time': 0.0,
            'profile_cleanup_time': 0.0,
            'profile_batch_policy_frames': 0,
            'profile_batch_policy_agents': 0,
            'conflict_total': 0,
            'conflict_multi': 0,
            'guard_applicable': 0,
            'guard_overrides': 0,
        }
        self._init_diagnostic_metrics()

        self.covered_gt_tracks = set()

        from core.ppo import TrajectoryTracker
        self.trajectory_tracker = TrajectoryTracker(self.ppo_config, self.device)

        frame_detections = self.frame_detections.get(self.current_frame, [])

        if not hasattr(self, '_stats_printed'):
            self._print_dataset_stats()

        state = EnvironmentState(
            frame=self.current_frame,
            frame_detections=frame_detections,
            active_agents=self.agent_manager.active_agents,
            candidate_to_agent={},
            used_detections=set()
        )

        return state

    def step(self, agent: SharedPPOAgent, *, before_policy=None,
             observation_only=False) -> Tuple[EnvironmentState, float, bool, Dict]:
        """
        执行一步环境交互

        Args:
            agent: PPO智能体

        Returns:
            next_state: 下一状态
            reward: 奖励
            done: 是否结束
            info: 额外信息
        """
        if before_policy is None and not observation_only:
            return self._step_parallel(agent)
        return self._step_parallel(
            agent, before_policy=before_policy, observation_only=observation_only)

    def _step_parallel(self, agent: SharedPPOAgent, *, before_policy=None,
                       observation_only=False) -> Tuple[EnvironmentState, float, bool, Dict]:
        current_frame = self.current_frame
        profile_enabled = bool(getattr(self.ppo_config, 'profile_env', False))
        profile_start = time.perf_counter() if profile_enabled else None
        detections = self.frame_detections.get(current_frame, [])
        valid_detections = self.trajectory_tracker.get_valid_detections(
            detections,
            include_noise=self.tracking_config.include_noise_detections
        )
        self._prepare_frame_caches(valid_detections)
        if profile_enabled:
            self.metrics['profile_prepare_time'] += time.perf_counter() - profile_start
        total_reward = 0.0
        info = {'frame': current_frame, 'actions': []}

        if len(self.agent_manager.active_agents) == 0 and len(valid_detections) > 0:
            initial_spawn_factor = float(getattr(self.ppo_config, 'initial_spawn_factor', 1.0))
            initial_spawn_hard_cap = int(getattr(self.ppo_config, 'initial_spawn_hard_cap', 420))
            max_first_frame = min(
                len(valid_detections),
                initial_spawn_hard_cap,
                max(120, int(len(valid_detections) * initial_spawn_factor)),
            )
            for det in valid_detections[:max_first_frame]:
                new_agent = self.agent_manager.create_agent(gt_track_id=get_supervision_track_id(det))
                new_agent.add_detection(det)
                self.metrics['total_tracks_created'] += 1
                total_reward += self._compute_new_track_creation_reward(new_agent)

        max_active_agents = int(len(valid_detections) * 1.10)
        max_active_agents = max(max_active_agents, 120)
        max_active_agents = min(max_active_agents, 1800)

        all_agents = list(self.agent_manager.active_agents.values())
        confirmed_agents = [tracked_agent for tracked_agent in all_agents if tracked_agent.track.confirmed]
        unconfirmed_agents = [tracked_agent for tracked_agent in all_agents if not tracked_agent.track.confirmed]
        unconfirmed_agents = sorted(unconfirmed_agents, key=lambda tracked_agent: tracked_agent.track_id)

        if self.eval_mode and len(confirmed_agents) < 80 and len(all_agents) < 260:
            max_unconfirmed_agents = max(120, min(720, int(len(valid_detections) * 1.10)))
        elif len(confirmed_agents) < 140 and len(all_agents) < 380:
            max_unconfirmed_agents = max(96, min(560, int(len(valid_detections) * 0.92)))
        else:
            max_unconfirmed_agents = max(64, min(360, int(len(valid_detections) * 0.62)))
        if len(unconfirmed_agents) > max_unconfirmed_agents:
            stale_unconfirmed = unconfirmed_agents[max_unconfirmed_agents:]
            for stale_agent in stale_unconfirmed:
                stale_agent.track.is_active = False
            unconfirmed_agents = unconfirmed_agents[:max_unconfirmed_agents]

        active_agents = confirmed_agents + unconfirmed_agents
        if len(active_agents) > max_active_agents:
            active_agents = active_agents[:max_active_agents]

        self.agent_manager.update_candidates(current_frame, valid_detections)

        candidate_to_agent = {}
        used_detections = set()
        if self.oracle_rollout and self.oracle_lifecycle:
            active_agents = self._apply_oracle_lifecycle(valid_detections, used_detections=used_detections)
            all_agents = list(self.agent_manager.active_agents.values())
        self._record_coverage_diagnostics(valid_detections, all_agents)

        proposals = []
        proposals_by_detection = defaultdict(list)

        candidate_policy_start = time.perf_counter() if profile_enabled else None
        pending_policy = []
        for tracking_agent in active_agents:
            if not tracking_agent.track.is_active:
                continue

            state_dict = tracking_agent.get_state_dict()
            candidates = self._get_candidates_for_agent(tracking_agent, valid_detections, set())
            self._record_candidate_coverage_diagnostics(tracking_agent, candidates)
            features = self.trajectory_tracker.compute_features(
                tracking_agent.track,
                candidates,
                self.frame_rate
            )

            state_dict['candidate_features'] = torch.tensor(
                features['candidate_features'], dtype=torch.float32, device=self.device
            )
            state_dict['status_features'] = torch.tensor(
                features['status'], dtype=torch.float32, device=self.device
            )
            action_candidate_limit = min(len(candidates), self.ppo_config.num_candidates)
            action_mask = torch.zeros(self.ppo_config.num_candidates + 1, dtype=torch.bool, device=self.device)
            if action_candidate_limit > 0:
                action_mask[:action_candidate_limit] = True
            action_mask[-1] = True
            state_dict['action_mask'] = limit_optional_reject(
                action_mask, action_candidate_limit,
                bool(getattr(self.ppo_config, "ablation_no_optional_reject", False)),
            )

            if tracking_agent.hidden_state is not None:
                state_dict['hidden_state'] = tracking_agent.hidden_state

            pending_policy.append({
                'tracking_agent': tracking_agent,
                'state_dict': state_dict,
                'candidates': candidates,
                'action_candidate_limit': action_candidate_limit,
            })

        global_summary = build_global_summary(
            active_agents=all_agents,
            detections=valid_detections,
            policy_items=pending_policy,
            num_candidates=self.ppo_config.num_candidates,
            max_agents=self.tracking_config.max_agents_per_frame,
            distance_scale=self.ppo_config.max_distance,
            device=self.device,
        )
        for item in pending_policy:
            item['state_dict']['global_summary'] = global_summary
            if getattr(self.ppo_config, 'centralized_critic_mode', 'none') == 'neighborhood':
                neighbors, neighbor_mask = build_neighborhood_context(
                    item,
                    pending_policy,
                    neighbor_count=getattr(self.ppo_config, 'centralized_neighbor_count', 8),
                    distance_scale=self.ppo_config.max_distance,
                    velocity_scale=max(self.ppo_config.max_velocity_diff, 1.0),
                    device=self.device,
                )
                item['state_dict']['central_neighbors'] = neighbors
                item['state_dict']['central_neighbor_mask'] = neighbor_mask

        # Candidates and lifecycle state are prepared before the value-only callback.
        if before_policy is not None:
            before_policy(pending_policy)
            agent.eval_mode()
        if observation_only:
            return None

        use_batched_policy = (
            getattr(self.ppo_config, 'batch_policy_inference', False)
            and not self.oracle_rollout
            and len(pending_policy) > 1
        )
        if use_batched_policy:
            policy_start = time.perf_counter() if profile_enabled else None
            self.metrics['profile_batch_policy_frames'] += 1
            self.metrics['profile_batch_policy_agents'] += len(pending_policy)
            hidden_states = []
            for item in pending_policy:
                hidden_state = item['state_dict'].get('hidden_state')
                if hidden_state is None:
                    hidden_state = agent.get_init_hidden(1)
                hidden_states.append(hidden_state.to(self.device).contiguous())

            batch_state = {
                'history_positions': torch.stack([item['state_dict']['history_positions'] for item in pending_policy]),
                'history_velocities': torch.stack([item['state_dict']['history_velocities'] for item in pending_policy]),
                'candidate_features': torch.stack([item['state_dict']['candidate_features'] for item in pending_policy]),
                'status_features': torch.stack([item['state_dict']['status_features'] for item in pending_policy]),
                'action_mask': torch.stack([item['state_dict']['action_mask'] for item in pending_policy]),
                'global_summary': torch.stack([item['state_dict']['global_summary'] for item in pending_policy]),
                'hidden_state': torch.cat(hidden_states, dim=1).contiguous(),
            }
            if getattr(self.ppo_config, 'centralized_critic_mode', 'none') == 'neighborhood':
                batch_state['central_neighbors'] = torch.stack([
                    item['state_dict']['central_neighbors'] for item in pending_policy
                ])
                batch_state['central_neighbor_mask'] = torch.stack([
                    item['state_dict']['central_neighbor_mask'] for item in pending_policy
                ])
            actions, log_probs, values, batch_info = agent.get_actions_batch(
                batch_state,
                deterministic=self.eval_mode,
            )
            if profile_enabled:
                self.metrics['profile_policy_time'] += time.perf_counter() - policy_start
            for idx, item in enumerate(pending_policy):
                probs = batch_info.get('probs')
                logits = batch_info.get('logits')
                entropy = batch_info.get('entropy')
                hidden_state = batch_info.get('hidden_state')
                item['action'] = int(actions[idx].item())
                item['log_prob'] = log_probs[idx:idx + 1]
                item['value'] = values[idx:idx + 1]
                item['action_info'] = {
                    'probs': probs[idx].detach() if probs is not None else None,
                    'logits': logits[idx].detach() if logits is not None else None,
                    'entropy': entropy[idx].detach() if entropy is not None else None,
                    'hidden_state': hidden_state[:, idx:idx + 1, :].detach().contiguous() if hidden_state is not None else None,
                }

        for item in pending_policy:
            tracking_agent = item['tracking_agent']
            state_dict = item['state_dict']
            candidates = item['candidates']
            action_candidate_limit = item['action_candidate_limit']

            if use_batched_policy:
                action = item['action']
                log_prob = item['log_prob']
                value = item['value']
                action_info = item['action_info']
            else:
                policy_start = time.perf_counter() if profile_enabled else None
                action, log_prob, value, action_info = self.trajectory_tracker.select_action(
                    agent, state_dict, deterministic=self.eval_mode
                )
                if profile_enabled:
                    self.metrics['profile_policy_time'] += time.perf_counter() - policy_start

            # Preserve the raw policy output before every downstream rule.
            policy_action = int(action)
            policy_selected_candidate = (
                candidates[policy_action] if policy_action < action_candidate_limit else None
            )
            policy_probs = action_info.get('probs')
            policy_selected_prob = self._action_trace_prob(policy_probs, policy_action)

            if self.oracle_rollout:
                action = self._select_oracle_action(tracking_agent, candidates, action_candidate_limit)
                if self.oracle_bypass_candidates:
                    bypass_candidate = self._select_oracle_bypass_candidate(
                        tracking_agent,
                        valid_detections,
                        used_detections,
                    )
                    if bypass_candidate is not None:
                        if not any(id(candidate) == id(bypass_candidate) for candidate in candidates):
                            candidates = [bypass_candidate] + candidates[:max(0, self.ppo_config.num_candidates - 1)]
                            action_candidate_limit = min(len(candidates), self.ppo_config.num_candidates)
                            features = self.trajectory_tracker.compute_features(
                                tracking_agent.track,
                                candidates,
                                self.frame_rate
                            )
                            state_dict['candidate_features'] = torch.tensor(
                                features['candidate_features'], dtype=torch.float32, device=self.device
                            )
                            action_mask = torch.zeros(
                                self.ppo_config.num_candidates + 1,
                                dtype=torch.bool,
                                device=self.device
                            )
                            if action_candidate_limit > 0:
                                action_mask[:action_candidate_limit] = True
                            action_mask[-1] = True
                            state_dict['action_mask'] = limit_optional_reject(
                                action_mask, action_candidate_limit,
                                bool(getattr(self.ppo_config, "ablation_no_optional_reject", False)),
                            )
                        action = 0
                        self.metrics['oracle_bypass_hits'] += 1
                    else:
                        action = self.ppo_config.num_candidates
                        self.metrics['oracle_bypass_none'] += 1

            action, assisted, assist_reason = self._apply_eval_physics_assist(
                tracking_agent,
                candidates,
                action
            )

            selected_candidate = candidates[action] if action < action_candidate_limit else None
            if selected_candidate is not None and self._should_guard_confirmed_association(
                tracking_agent,
                selected_candidate,
            ):
                selected_candidate = None
                action = self.ppo_config.num_candidates
                self.metrics['eval_confirmed_assoc_guard_blocked'] += 1
            self.metrics['action_total'] += 1
            if selected_candidate is None:
                self.metrics['action_selected_none'] += 1
                if candidates:
                    self.metrics['action_selected_none_with_candidates'] += 1
            else:
                self.metrics['action_selected_assoc'] += 1
            detection_idx = None
            candidate_score = float('-inf')
            if selected_candidate is not None:
                detection_idx = self._frame_detection_index_map.get(id(selected_candidate))
                candidate_score = self._score_candidate_for_agent(tracking_agent, selected_candidate)

            selected_prob = 0.0
            probs = action_info.get('probs')
            if probs is not None:
                safe_action = min(action, probs.shape[-1] - 1)
                if probs.dim() == 1:
                    selected_prob = float(probs[safe_action].item())
                else:
                    selected_prob = float(probs[0, safe_action].item())

            proposal = {
                'tracking_agent': tracking_agent,
                'state_dict': state_dict,
                'candidates': candidates,
                'action': action,
                'log_prob': log_prob,
                'value': value,
                'action_info': action_info,
                'selected_candidate': selected_candidate,
                'detection_idx': detection_idx,
                'selected_prob': selected_prob,
                'policy_action': policy_action,
                'policy_selected_candidate': policy_selected_candidate,
                'policy_selected_prob': policy_selected_prob,
                # Keep the sampled action separate from the executed outcome.
                'policy_log_prob': log_prob,
                'policy_value': value,
                'policy_action_executed': False,
                'executed_action': None,
                'action_rewritten': False,
                'rewrite_reason': None,
                'not_executed_reason': None,
                'policy_probs': policy_probs,
                'rule_action': int(action),
                'rule_selected_candidate': selected_candidate,
                'rule_selected_prob': selected_prob,
                'candidate_score': candidate_score,
                'accepted': False,
                'fallback_used': False,
                'assist_used': assisted,
                'assist_reason': assist_reason,
            }
            if self._should_guard_switch_pollution(proposal):
                proposal['selected_candidate'] = None
                proposal['detection_idx'] = None
                proposal['action'] = self.ppo_config.num_candidates
                proposal['candidate_score'] = float('-inf')
                self.metrics['eval_switch_pollution_guard_blocked'] += 1
            proposals.append(proposal)
            if proposal['detection_idx'] is not None:
                proposals_by_detection[proposal['detection_idx']].append(proposal)
        if profile_enabled:
            self.metrics['profile_candidate_time'] += time.perf_counter() - candidate_policy_start

        conflict_start = time.perf_counter() if profile_enabled else None
        if self._apply_confirmed_global_matching(proposals, used_detections, candidate_to_agent):
            proposals_by_detection = defaultdict(list)
            for proposal in proposals:
                detection_idx = proposal.get('detection_idx')
                if (
                    detection_idx is not None
                    and detection_idx not in used_detections
                    and not proposal.get('accepted', False)
                ):
                    proposals_by_detection[detection_idx].append(proposal)

        for detection_idx, detection_proposals in proposals_by_detection.items():
            winning_proposal = self._resolve_detection_conflict(detection_proposals)
            winning_proposal['accepted'] = True
            winning_proposal['won_primary_conflict'] = len(detection_proposals) > 1
            candidate_to_agent[detection_idx] = winning_proposal['tracking_agent'].track_id
            used_detections.add(detection_idx)

        # Retry conflicting proposals with their next-best free candidate.
        current_active_count = len(active_agents)
        for proposal in proposals:
            if proposal['accepted'] or proposal['selected_candidate'] is None:
                continue

            proposal_track = proposal['tracking_agent'].track
            proposal_track_length = proposal_track.get_track_length()
            if not proposal_track.confirmed and proposal_track_length < 3:
                self.metrics['action_fallback_blocked_unconfirmed'] += 1
                continue
            if (
                current_active_count >= 360
                and not proposal_track.confirmed
                and not (self.eval_mode and current_active_count < 300 and proposal_track_length >= 4)
            ):
                self.metrics['action_fallback_blocked_unconfirmed'] += 1
                continue
            if current_active_count >= 480 and not proposal_track.confirmed:
                self.metrics['action_fallback_blocked_unconfirmed'] += 1
                continue

            fallback_action = None
            fallback_candidate = None
            fallback_detection_idx = None

            for candidate_idx, candidate in enumerate(proposal['candidates'][:self.ppo_config.num_candidates]):
                detection_idx = self._frame_detection_index_map.get(id(candidate))
                if detection_idx is None or detection_idx in used_detections:
                    continue
                if not proposal_track.confirmed:
                    if candidate_idx > 3 or getattr(candidate, "label", 1) == 0:
                        self.metrics['action_fallback_blocked_weak_candidate'] += 1
                        continue
                    candidate_position = np.array([candidate.x, candidate.z], dtype=np.float32)
                    if self._confirmed_predicted_positions_array.size > 0:
                        confirmed_distances = np.linalg.norm(
                            self._confirmed_predicted_positions_array - candidate_position,
                            axis=1,
                        )
                        if float(confirmed_distances.min()) < self.ppo_config.max_distance * 0.80:
                            self.metrics['action_fallback_blocked_confirmed_guard'] += 1
                            continue
                    if self._score_candidate_for_agent(proposal['tracking_agent'], candidate) > self.ppo_config.max_distance * 0.95:
                        self.metrics['action_fallback_blocked_weak_candidate'] += 1
                        continue
                fallback_action = candidate_idx
                fallback_candidate = candidate
                fallback_detection_idx = detection_idx
                break

            if fallback_candidate is None:
                continue

            proposal['accepted'] = True
            proposal['action'] = fallback_action
            proposal['selected_candidate'] = fallback_candidate
            proposal['detection_idx'] = fallback_detection_idx
            proposal['fallback_used'] = True
            # Fallback changes the executed action, reward and next state.
            # PPO retains the sampled action, log probability and value.
            proposal['action_rewritten'] = True
            proposal['rewrite_reason'] = 'fallback_second_chance'
            proposal['executed_action'] = int(fallback_action)
            candidate_to_agent[fallback_detection_idx] = proposal['tracking_agent'].track_id
            used_detections.add(fallback_detection_idx)
        if profile_enabled:
            self.metrics['profile_conflict_time'] += time.perf_counter() - conflict_start

        rejected_selected_detections = []

        reward_start = time.perf_counter() if profile_enabled else None
        for proposal in proposals:
            tracking_agent = proposal['tracking_agent']
            action = proposal['action']
            candidates = proposal['candidates']
            action_info = proposal['action_info']
            selected_candidate = proposal['selected_candidate'] if proposal['accepted'] else None
            # Sampled policy proposal.
            policy_action = int(proposal.get('policy_action', action))
            policy_log_prob = proposal.get('policy_log_prob', proposal['log_prob'])
            policy_value = proposal.get('policy_value', proposal['value'])

            if proposal['selected_candidate'] is not None and not proposal['accepted']:
                self.metrics['action_rejected_by_conflict'] += 1
                rejected_selected_detections.append((
                    proposal['selected_candidate'],
                    float(proposal.get('selected_prob', 0.0))
                ))

            self._attach_aux_motion_target(proposal, valid_detections)

            confirmed_reference_positions = self._get_confirmed_reference_positions(tracking_agent)
            reward, reward_info = self.trajectory_tracker.compute_reward(
                action,
                tracking_agent.track,
                selected_candidate,
                candidates,
                valid_detections,
                confirmed_reference_positions=confirmed_reference_positions,
            )
            reward_action = reward_info.get('action', 'unknown')
            reward_metric = f'reward_action_{reward_action}'
            if reward_metric in self.metrics:
                self.metrics[reward_metric] += 1
            self._record_switch_risk_diagnostics(proposal, reward_action)
            block_track_update = (
                not self.eval_mode
                and reward_action == 'track_switch'
                and tracking_agent.track.confirmed
                and getattr(self.ppo_config, 'train_block_confirmed_switch_update', True)
            )
            if block_track_update:
                selected_candidate = None
                proposal['accepted'] = False
                proposal['selected_candidate'] = None
                self.metrics['confirmed_switch_update_blocked'] += 1
            # Executed outcome.
            executed_action, not_executed_reason, policy_action_executed = (
                derive_executed_action(
                    proposal['accepted'], selected_candidate, action,
                    self.ppo_config.num_candidates, block_track_update, policy_action))
            transition_reward = reward
            transition_reward_info = dict(reward_info)
            transition_components = components_from_info(reward_info)
            if selected_candidate is not None and reward_info.get('is_correct', False):
                next_track_length = tracking_agent.track.get_track_length() + 1
                if next_track_length > 1:
                    continuation_scale = 1.0 if tracking_agent.track.confirmed else 0.92
                    continuation_reward = (
                        self.reward_config['track_continuation_reward']
                        * continuation_scale
                        * self.ppo_config.reward_scale
                    )
                    transition_reward += continuation_reward
                    add_component(transition_components, 'r_traj', continuation_reward)
            transition_reward_info['reward_components'] = transition_components
            # Store the sampled proposal and executed outcome separately.
            _policy_log_prob = proposal.get('policy_log_prob', proposal['log_prob'])
            _policy_value = proposal.get('policy_value', proposal['value'])
            transition_reward_info['policy_action'] = policy_action
            transition_reward_info['executed_action'] = executed_action
            transition_reward_info['policy_action_executed'] = bool(policy_action_executed)
            transition_reward_info['policy_log_prob'] = (
                float(_policy_log_prob.reshape(-1)[0].item())
                if torch.is_tensor(_policy_log_prob) else (
                    float(_policy_log_prob) if _policy_log_prob is not None else None))
            transition_reward_info['policy_value'] = (
                float(_policy_value.reshape(-1)[0].item())
                if torch.is_tensor(_policy_value) else (
                    float(_policy_value) if _policy_value is not None else None))
            transition_reward_info['fallback_used'] = bool(proposal.get('fallback_used', False))
            transition_reward_info['action_rewritten'] = bool(
                proposal.get('action_rewritten', False))
            transition_reward_info['rewrite_reason'] = proposal.get('rewrite_reason')
            transition_reward_info['not_executed_reason'] = not_executed_reason

            policy_track_id = getattr(tracking_agent.track, 'gt_track_id', -1)
            raw_candidate = proposal.get('policy_selected_candidate')
            if policy_track_id is None or int(policy_track_id) <= 0:
                valid_trace_history = [
                    detection for detection in tracking_agent.track.detections
                    if not getattr(detection, 'is_occluded', False)
                    and getattr(detection, 'label', 1) == 1
                    and get_supervision_track_id(detection) > 0
                ]
                if valid_trace_history:
                    policy_track_id = get_supervision_track_id(valid_trace_history[0])
            policy_track_id_valid = (
                policy_track_id is not None and int(policy_track_id) > 0
            )
            gt_detection = next(
                (
                    detection for detection in valid_detections
                    if policy_track_id_valid
                    and get_supervision_track_id(detection) == policy_track_id
                ),
                None,
            )
            gt_detection_present = gt_detection is not None
            gt_candidate_index = next(
                (
                    idx for idx, candidate in enumerate(candidates)
                    if policy_track_id_valid
                    and get_supervision_track_id(candidate) == policy_track_id
                ),
                None,
            )
            gt_candidate_available = gt_candidate_index is not None
            policy_probs = proposal.get('policy_probs')
            policy_none_action = (
                int(policy_probs.shape[-1] - 1)
                if policy_probs is not None
                else int(self.ppo_config.num_candidates)
            )
            policy_gt_prob = (
                self._action_trace_prob(policy_probs, gt_candidate_index)
                if gt_candidate_available else None
            )
            policy_none_prob = self._action_trace_prob(policy_probs, policy_none_action)
            policy_wrong_probs = [
                self._action_trace_prob(policy_probs, candidate_idx)
                for candidate_idx in range(min(len(candidates), self.ppo_config.num_candidates))
                if candidate_idx != gt_candidate_index
            ]
            policy_wrong_probs = [prob for prob in policy_wrong_probs if prob is not None]
            policy_best_wrong_prob = max(policy_wrong_probs) if policy_wrong_probs else None
            policy_selected_prob = proposal.get('policy_selected_prob')
            policy_gt_minus_none = (
                policy_gt_prob - policy_none_prob
                if policy_gt_prob is not None and policy_none_prob is not None else None
            )
            policy_gt_minus_selected = (
                policy_gt_prob - policy_selected_prob
                if policy_gt_prob is not None and policy_selected_prob is not None else None
            )
            gt_distance_to_track_last = None
            if gt_detection is not None:
                trace_last_pos = tracking_agent.track.get_last_position()
                if trace_last_pos is not None:
                    gt_distance_to_track_last = float(np.linalg.norm(
                        np.array([gt_detection.x, gt_detection.z], dtype=np.float32)
                        - np.array(trace_last_pos, dtype=np.float32)
                    ))
            policy_wrong_reason = None
            if raw_candidate is None:
                policy_wrong_reason = 'none'
            elif not gt_candidate_available:
                policy_wrong_reason = (
                    'gt_absent' if not gt_detection_present else 'gt_not_in_candidates'
                )
            elif not (
                policy_track_id_valid
                and get_supervision_track_id(raw_candidate) == policy_track_id
            ):
                policy_wrong_reason = 'selected_other'
            rule_candidate = proposal.get('rule_selected_candidate')
            global_candidate = proposal.get('global_match_candidate')
            final_candidate = selected_candidate
            primary_conflict_rejected = bool(
                rule_candidate is not None
                and (proposal.get('fallback_used', False) or not proposal.get('accepted', False))
            )
            candidate_gt_available = gt_candidate_available
            self._write_action_trace({
                'trace_version': 5,
                'data_path': str(self.data_path),
                'policy_track_id': int(policy_track_id) if policy_track_id is not None else None,
                'frame': int(current_frame),
                'agent_id': int(tracking_agent.track_id),
                'track_length_before': int(tracking_agent.track.get_track_length()),
                'confirmed_before': bool(tracking_agent.track.confirmed),
                'candidate_count': int(len(candidates)),
                'candidate_gt_available': candidate_gt_available,
                'trace_gt_candidate_available': candidate_gt_available,
                'gt_detection_present': gt_detection_present,
                'gt_candidate_index': gt_candidate_index,
                'gt_candidate_rank': (gt_candidate_index + 1) if gt_candidate_index is not None else None,
                'gt_distance_to_track_last': gt_distance_to_track_last,
                'policy_none_action': policy_none_action,
                'policy_gt_prob': policy_gt_prob,
                'policy_none_prob': policy_none_prob,
                'policy_best_wrong_prob': policy_best_wrong_prob,
                'policy_gt_minus_none': policy_gt_minus_none,
                'policy_gt_minus_selected': policy_gt_minus_selected,
                'policy_wrong_reason': policy_wrong_reason,
                'policy_action': int(proposal.get('policy_action', action)),
                'policy_selected_none': raw_candidate is None,
                'policy_selected_gt_match': bool(
                    raw_candidate is not None
                    and policy_track_id_valid
                    and get_supervision_track_id(raw_candidate) == policy_track_id
                ),
                'policy_selected_prob': policy_selected_prob,
                'rule_action': int(proposal.get('rule_action', action)),
                'post_rule_action': int(proposal.get('rule_action', action)),
                'rule_changed_action': int(proposal.get('policy_action', action)) != int(proposal.get('rule_action', action)),
                'rule_selected_none': rule_candidate is None,
                'rule_selected_gt_match': bool(
                    rule_candidate is not None
                    and policy_track_id_valid
                    and get_supervision_track_id(rule_candidate) == policy_track_id
                ),
                'global_match_used': bool(proposal.get('global_match_used', False)),
                'global_match_selected_none': global_candidate is None,
                'global_match_gt_match': bool(
                    global_candidate is not None
                    and policy_track_id_valid
                    and get_supervision_track_id(global_candidate) == policy_track_id
                ),
                'selected_before_conflict': bool(proposal.get('global_match_used', False) or rule_candidate is not None),
                'selected_before_conflict_gt_match': bool(
                    (
                        global_candidate is not None
                        and policy_track_id_valid
                        and get_supervision_track_id(global_candidate) == policy_track_id
                    )
                    or (
                        not proposal.get('global_match_used', False)
                        and rule_candidate is not None
                        and policy_track_id_valid
                        and get_supervision_track_id(rule_candidate) == policy_track_id
                    )
                ),
                'accepted_after_conflict': bool(proposal.get('accepted', False)),
                'primary_conflict_rejected': primary_conflict_rejected,
                'conflict_rejected': primary_conflict_rejected,
                'executed_action': executed_action,
                'policy_action_executed': bool(policy_action_executed),
                'action_rewritten': bool(proposal.get('action_rewritten', False)),
                'rewrite_reason': proposal.get('rewrite_reason'),
                'not_executed_reason': not_executed_reason,
                'fallback_used': bool(proposal.get('fallback_used', False)),
                'physics_assist_used': bool(proposal.get('assist_used', False)),
                'physics_assist_reason': proposal.get('assist_reason'),
                'final_associated': final_candidate is not None,
                'final_candidate_gt_match': bool(
                    final_candidate is not None
                    and policy_track_id_valid
                    and get_supervision_track_id(final_candidate) == policy_track_id
                ),
                'reward_action': reward_action,
                'reward_is_correct': bool(reward_info.get('is_correct', False)),
                'reward': float(transition_reward),
                'action': int(action),
            })

            total_reward += transition_reward

            if getattr(self.ppo_config, 'emit_imitation_labels', False):
                _label_state = proposal.get('state_dict') if isinstance(proposal, dict) else None
                _label_mask = _label_state.get('action_mask') if isinstance(_label_state, dict) else None
                _label, _label_valid, _masked_fallback = compute_imitation_label(
                    getattr(tracking_agent.track, 'gt_track_id', None),
                    candidates,
                    _label_mask,
                    self.ppo_config.num_candidates,
                )
                if 'imitation_label_masked_fallback' not in self.metrics:
                    self.metrics['imitation_label_masked_fallback'] = 0
                self.metrics['imitation_label_masked_fallback'] += _masked_fallback
                transition_reward_info['imitation_label'] = _label
                transition_reward_info['imitation_label_valid'] = _label_valid
                transition_reward_info['imitation_label_masked_fallback'] = _masked_fallback

            if bool(getattr(self.ppo_config, 'f3_successor_bootstrap', False)):
                transition_reward_info = dict(transition_reward_info)
                transition_reward_info['policy_version'] = int(
                    getattr(self, '_f3_policy_version', 0))
            # Record the policy sample for PPO and the executed action in reward_info.
            tracking_agent.record_transition(
                action=policy_action,
                reward=transition_reward,
                value=policy_value,
                log_prob=policy_log_prob,
                done=False,
                state_dict=proposal['state_dict'],
                reward_info=transition_reward_info,
            )

            info['actions'].append({
                'agent_id': tracking_agent.track_id,
                'action': action,
                'reward': transition_reward,
                'candidate_count': len(candidates),
                'gt_track_id': tracking_agent.track.gt_track_id,
                'accepted': proposal['accepted'],
            })

            if selected_candidate is not None:
                tracking_agent.add_detection(selected_candidate)

                if 'hidden_state' in action_info:
                    tracking_agent.set_hidden_state(action_info['hidden_state'])

                self.metrics['total_associations'] += 1
                self.metrics['action_accepted_assoc'] += 1
                if proposal.get('fallback_used', False):
                    self.metrics['action_fallback_assoc'] += 1
        if profile_enabled:
            self.metrics['profile_reward_time'] += time.perf_counter() - reward_start

        unassociated_detections = [
            det for i, det in enumerate(valid_detections)
            if i not in used_detections
        ]
        unassociated_gt_detections = [
            det for det in unassociated_detections
            if getattr(det, 'label', 1) == 1
        ]
        self.metrics['step_count'] += 1
        self.metrics['step_agent_count_sum'] += self.agent_manager.get_agent_count()
        self.metrics['step_unassociated_gt_sum'] += len(unassociated_gt_detections)

        num_active = len(self.agent_manager.active_agents)
        spawn_start = time.perf_counter() if profile_enabled else None
        if num_active < len(valid_detections) and len(unassociated_detections) > 0:
            confirmed_active_count = sum(
                1 for existing_agent in self.agent_manager.active_agents.values()
                if existing_agent.track.confirmed
            )
            density_ratio = min(1.0, num_active / max(1.0, float(len(valid_detections))))
            relax_factor = max(0.0, min(1.0, (0.35 - density_ratio) / 0.35))
            preferred_spawn_distance = self.ppo_config.max_distance * (
                (1.25 if confirmed_active_count > 120 else 1.05) - 0.10 * relax_factor
            )
            relaxed_active_distance = self.ppo_config.max_distance * (0.75 - 0.10 * relax_factor)
            spawn_candidates = []
            if unassociated_detections:
                unassociated_indices = np.array(
                    [self._frame_detection_index_map[id(det)] for det in unassociated_detections],
                    dtype=np.int32
                )
                unassociated_positions = self._frame_detection_positions[unassociated_indices]
                unassociated_amplitudes = self._frame_detection_amplitudes[unassociated_indices]

                if self._active_predicted_positions_array.size > 0:
                    active_distances = np.linalg.norm(
                        unassociated_positions[:, None, :] - self._active_predicted_positions_array[None, :, :],
                        axis=2
                    )
                    min_dist_to_active_array = active_distances.min(axis=1)
                else:
                    min_dist_to_active_array = np.full(len(unassociated_detections), np.inf, dtype=np.float32)

                if self._confirmed_predicted_positions_array.size > 0:
                    confirmed_distances = np.linalg.norm(
                        unassociated_positions[:, None, :] - self._confirmed_predicted_positions_array[None, :, :],
                        axis=2
                    )
                    min_dist_to_confirmed_array = confirmed_distances.min(axis=1)
                else:
                    min_dist_to_confirmed_array = np.full(len(unassociated_detections), np.inf, dtype=np.float32)

                spawn_scores = (
                    0.5 * min_dist_to_confirmed_array
                    + 0.3 * min_dist_to_active_array
                    + 0.0 * np.clip(unassociated_amplitudes, 0.0, 1.0)
                )

                for idx, detection in enumerate(unassociated_detections):
                    if getattr(detection, 'label', 1) == 0:
                        spawn_scores[idx] -= 3.0
                    spawn_candidates.append((
                        detection,
                        float(spawn_scores[idx]),
                        float(min_dist_to_active_array[idx]),
                        float(min_dist_to_confirmed_array[idx]),
                    ))

            if rejected_selected_detections:
                existing_candidate_ids = {id(item[0]) for item in spawn_candidates}
                for detection, selected_prob in rejected_selected_detections:
                    detection_idx = self._frame_detection_index_map.get(id(detection))
                    if detection_idx is None or id(detection) in existing_candidate_ids:
                        continue

                    detection_position = self._frame_detection_positions[detection_idx]
                    amplitude = float(np.clip(self._frame_detection_amplitudes[detection_idx], 0.0, 1.0))

                    if self._active_predicted_positions_array.size > 0:
                        active_distances = np.linalg.norm(
                            self._active_predicted_positions_array - detection_position,
                            axis=1
                        )
                        min_dist_to_active = float(active_distances.min())
                    else:
                        min_dist_to_active = float('inf')

                    if self._confirmed_predicted_positions_array.size > 0:
                        confirmed_distances = np.linalg.norm(
                            self._confirmed_predicted_positions_array - detection_position,
                            axis=1
                        )
                        min_dist_to_confirmed = float(confirmed_distances.min())
                    else:
                        min_dist_to_confirmed = float('inf')

                    spawn_score = (
                        0.45 * min_dist_to_confirmed
                        + 0.25 * min_dist_to_active
                        + 0.0 * amplitude
                        + 0.8 * selected_prob
                    )
                    if getattr(detection, 'label', 1) == 0:
                        spawn_score -= 2.7
                    spawn_candidates.append((
                        detection,
                        float(spawn_score),
                        min_dist_to_active,
                        min_dist_to_confirmed,
                    ))
                    existing_candidate_ids.add(id(detection))

            spawn_candidates.sort(key=lambda item: item[1], reverse=True)
            high_conf_amp_thr = float(getattr(self.ppo_config, 'spawn_high_conf_amp_threshold', 0.18))
            high_conf_factor = float(getattr(self.ppo_config, 'dynamic_spawn_high_conf_factor', 0.70))
            hard_spawn_cap = int(getattr(self.ppo_config, 'dynamic_spawn_hard_cap', 260))
            high_conf_unassociated = sum(
                1 for det, _, _, _ in spawn_candidates
                if getattr(det, 'label', 1) == 1
            )
            dynamic_seed_cap = max(12, int(high_conf_unassociated * high_conf_factor))
            if self.eval_mode:
                dynamic_seed_cap = max(dynamic_seed_cap, int(high_conf_unassociated * 0.95))
            target_active = int(
                len(valid_detections)
                * float(getattr(self.ppo_config, 'spawn_target_active_factor', 0.96))
            )
            active_deficit = max(0, target_active - num_active)
            if active_deficit > 0:
                deficit_fill = int(
                    active_deficit
                    * float(getattr(self.ppo_config, 'spawn_deficit_fill_factor', 0.72))
                )
                dynamic_seed_cap = max(dynamic_seed_cap, deficit_fill)
            max_can_create = min(len(spawn_candidates), dynamic_seed_cap, hard_spawn_cap)
            quality_pool_floor = 24
            quality_pool_factor = 2
            if self.eval_mode and num_active < 70:
                quality_pool_floor = 52
                quality_pool_factor = 5

            quality_pool_size = min(
                len(spawn_candidates),
                max(
                    quality_pool_floor,
                    max_can_create * quality_pool_factor,
                    int(active_deficit * 1.25)
                )
            )
            quality_spawn_candidates = spawn_candidates[:quality_pool_size]
            eligible_candidates = [
                item for item in quality_spawn_candidates
                if (
                    item[3] >= preferred_spawn_distance
                ) or (
                    item[2] >= relaxed_active_distance
                ) or (
                    item[1] >= 1.0
                ) or (
                    active_deficit > 0
                    and item[2] >= float(getattr(self.ppo_config, 'spawn_min_active_separation', 1.8))
                    and item[3] >= float(getattr(self.ppo_config, 'spawn_min_confirmed_separation', 2.4))
                )
            ]
            primary_eligible = [
                item for item in eligible_candidates
                if (
                    getattr(item[0], 'label', 1) == 1
                    or item[1] >= 2.2
                )
            ]
            if primary_eligible:
                eligible_candidates = primary_eligible
            missing_capacity = max(0, len(valid_detections) - num_active)
            dynamic_spawn_cap = max(
                12,
                min(
                    hard_spawn_cap,
                    int(len(valid_detections) / 10)
                    + int(relax_factor * 16)
                    + int(missing_capacity / 8)
                    + int(active_deficit * 0.25)
                )
            )
            if self.eval_mode and self.oracle_rollout:
                dynamic_spawn_cap = max(
                    dynamic_spawn_cap,
                    min(hard_spawn_cap, int(high_conf_unassociated * high_conf_factor))
                )

            # Soft-limit spawn growth when the active track pool is already large.
            if num_active >= 520:
                active_spawn_cap = max(18, int(dynamic_spawn_cap * 0.35))
            elif num_active >= 420:
                active_spawn_cap = max(24, int(dynamic_spawn_cap * 0.45))
            elif num_active >= 340:
                active_spawn_cap = max(32, int(dynamic_spawn_cap * 0.58))
            elif num_active >= 260:
                active_spawn_cap = max(42, int(dynamic_spawn_cap * 0.72))
            elif num_active >= 200:
                active_spawn_cap = max(52, int(dynamic_spawn_cap * 0.85))
            elif num_active >= 140:
                active_spawn_cap = max(64, int(dynamic_spawn_cap * 0.95))
            else:
                active_spawn_cap = dynamic_spawn_cap

            if self.eval_mode:
                if self.oracle_rollout:
                    active_spawn_cap = dynamic_spawn_cap
                elif num_active < 140:
                    active_spawn_cap = max(active_spawn_cap, min(120, dynamic_spawn_cap))

            max_can_create = min(max_can_create, dynamic_spawn_cap, active_spawn_cap, hard_spawn_cap)
            if len(eligible_candidates) < max_can_create:
                fallback_count = max(2, int(max_can_create * (0.35 + 0.20 * relax_factor)))
                eligible_candidates = eligible_candidates + quality_spawn_candidates[:fallback_count]
                deduped_candidates = []
                seen_candidate_ids = set()
                for item in eligible_candidates:
                    candidate_id = id(item[0])
                    if candidate_id in seen_candidate_ids:
                        continue
                    seen_candidate_ids.add(candidate_id)
                    deduped_candidates.append(item)
                eligible_candidates = deduped_candidates
            created_count = 0
            active_gt_ids_for_spawn = (
                self._active_gt_ids(list(self.agent_manager.active_agents.values()))
                if self.oracle_rollout and self.oracle_dedup_spawn
                else set()
            )
            spawned_positions = []
            for detection, _, _, _ in eligible_candidates:
                if created_count >= max_can_create:
                    break
                detection_position = np.array([detection.x, detection.z], dtype=np.float32)
                if spawned_positions:
                    spawned_distances = np.linalg.norm(
                        np.stack(spawned_positions, axis=0) - detection_position,
                        axis=1
                    )
                    if float(spawned_distances.min()) < float(getattr(self.ppo_config, 'spawn_min_active_separation', 1.8)):
                        continue
                if self.oracle_rollout and self.oracle_dedup_spawn:
                    detection_gt_id = detection.track_id
                    if detection_gt_id in active_gt_ids_for_spawn:
                        self.metrics['oracle_spawn_dedup_skipped'] += 1
                        continue
                new_agent = self.agent_manager.create_agent(gt_track_id=get_supervision_track_id(detection))
                new_agent.add_detection(detection)
                spawned_positions.append(detection_position)
                active_gt_ids_for_spawn.add(get_supervision_track_id(detection))
                created_count += 1
                self.metrics['total_tracks_created'] += 1
                total_reward += self._compute_new_track_creation_reward(new_agent)
        if profile_enabled:
            self.metrics['profile_spawn_time'] += time.perf_counter() - spawn_start

        cleanup_start = time.perf_counter() if profile_enabled else None
        self.current_frame_idx += 1
        done = self.current_frame_idx >= len(self.sorted_frames)

        next_detections = []
        if not done:
            self.current_frame = self.sorted_frames[self.current_frame_idx]
            next_detections = self.frame_detections.get(self.current_frame, [])

            agents_to_remove = []
            for tracking_agent in self.agent_manager.active_agents.values():
                agent_id = tracking_agent.track_id
                has_association = any(aid == agent_id for aid in candidate_to_agent.values())
                if has_association:
                    tracking_agent.track.missed_frames = 0
                    tracking_agent.track.is_active = True
                else:
                    tracking_agent.add_occlusion(self.current_frame)
                    track_length = tracking_agent.track.get_track_length()
                    if tracking_agent.track.confirmed:
                        tracking_agent.track.is_active = (
                            tracking_agent.track.missed_frames
                            <= int(getattr(self.ppo_config, 'confirmed_miss_frame_limit', 6))
                        )
                    elif track_length >= 2:
                        miss_limit = int(getattr(self.ppo_config, 'unconfirmed_multi_hit_miss_frame_limit', 8))
                        if len(self.agent_manager.active_agents) >= 420:
                            miss_limit = max(4, miss_limit - 3)
                        elif len(self.agent_manager.active_agents) >= 320:
                            miss_limit = max(5, miss_limit - 2)
                        elif len(self.agent_manager.active_agents) >= 220:
                            miss_limit = max(6, miss_limit - 1)
                        tracking_agent.track.is_active = tracking_agent.track.missed_frames <= miss_limit
                    else:
                        tracking_agent.track.is_active = (
                            tracking_agent.track.missed_frames
                            <= int(getattr(self.ppo_config, 'unconfirmed_single_hit_miss_frame_limit', 3))
                        )
                    if not tracking_agent.track.is_active:
                        agents_to_remove.append(agent_id)

            for agent_id in agents_to_remove:
                self.agent_manager.remove_agent(agent_id)
        else:
            for tracking_agent in active_agents:
                track_info = tracking_agent.get_track_info()
                self.metrics['track_lengths'].append(track_info['length'])
                self.metrics['smoothness_scores'].append(track_info['smoothness'])
        if profile_enabled:
            self.metrics['profile_cleanup_time'] += time.perf_counter() - cleanup_start

        next_state = EnvironmentState(
            frame=self.current_frame,
            frame_detections=next_detections,
            active_agents=self.agent_manager.active_agents,
            candidate_to_agent=candidate_to_agent,
            used_detections=used_detections
        )

        coverage_reward = self._compute_coverage_reward(active_agents)
        total_reward += coverage_reward

        if unassociated_gt_detections:
            missed_gt_penalty = min(
                90.0,
                0.45 * len(unassociated_gt_detections)
            ) * self.ppo_config.reward_scale
            total_reward -= missed_gt_penalty
            info['missed_gt_penalty'] = missed_gt_penalty
            info['unassociated_gt_count'] = len(unassociated_gt_detections)

        confirmed_active = sum(
            1 for tracked_agent in self.agent_manager.active_agents.values()
            if tracked_agent.track.confirmed
        )
        unconfirmed_active = max(0, len(self.agent_manager.active_agents) - confirmed_active)
        effective_active = confirmed_active + 0.20 * unconfirmed_active
        if effective_active > 0:
            survival_bonus = effective_active * self.reward_config['track_survival_bonus'] * self.ppo_config.reward_scale
            total_reward += survival_bonus

        info.update({
            'agent_count': self.agent_manager.get_agent_count(),
            'total_associations': self.metrics['total_associations'],
            'coverage_reward': coverage_reward,
            'covered_gt_count': len(self.covered_gt_tracks)
        })

        return next_state, total_reward, done, info

        total_reward = 0
        info = {'frame': current_frame, 'actions': []}

        # Seed tracks when the active pool is empty.
        if len(self.agent_manager.active_agents) == 0 and len(valid_detections) > 0:
            max_first_frame = min(40, len(valid_detections))
            for det in valid_detections[:max_first_frame]:
                new_agent = self.agent_manager.create_agent(gt_track_id=det.track_id)
                new_agent.add_detection(det)
                self.metrics['total_tracks_created'] += 1

        # Scale the active-track cap with detection count.
        max_active_agents = int(len(valid_detections) * 0.95)
        max_active_agents = max(max_active_agents, 50)
        max_active_agents = min(max_active_agents, 500)

        # 如果活跃Agent太多，只让部分Agent行动
        all_agents = list(self.agent_manager.active_agents.values())
        confirmed_agents = [agent for agent in all_agents if agent.track.confirmed]
        unconfirmed_agents = [agent for agent in all_agents if not agent.track.confirmed]
        unconfirmed_agents = sorted(unconfirmed_agents, key=lambda x: x.track_id)

        max_unconfirmed_agents = max(20, min(120, len(valid_detections) // 4))
        if len(unconfirmed_agents) > max_unconfirmed_agents:
            stale_unconfirmed = unconfirmed_agents[max_unconfirmed_agents:]
            for stale_agent in stale_unconfirmed:
                stale_agent.track.is_active = False
            unconfirmed_agents = unconfirmed_agents[:max_unconfirmed_agents]
        active_agents = confirmed_agents + unconfirmed_agents
        if len(active_agents) > max_active_agents:
            # Confirmed tracks take precedence when the active pool exceeds the cap.
            active_agents = active_agents[:max_active_agents]
        else:
            active_agents = active_agents

        self.agent_manager.update_candidates(current_frame, valid_detections)

        active_agents = active_agents

        info = {'frame': current_frame, 'actions': []}

        candidate_to_agent = {}
        used_detections = set()

        for tracking_agent in active_agents:
            if not tracking_agent.track.is_active:
                continue

            state_dict = tracking_agent.get_state_dict()

            candidates = self._get_candidates_for_agent(tracking_agent, valid_detections, used_detections)

            features = self.trajectory_tracker.compute_features(
                tracking_agent.track,
                candidates,
                self.frame_rate
            )

            state_dict['candidate_features'] = torch.tensor(
                features['candidate_features'], dtype=torch.float32, device=self.device
            )
            state_dict['status_features'] = torch.tensor(
                features['status'], dtype=torch.float32, device=self.device
            )

            if tracking_agent.hidden_state is not None:
                state_dict['hidden_state'] = tracking_agent.hidden_state

            action, log_prob, value, action_info = self.trajectory_tracker.select_action(
                agent, state_dict, deterministic=self.eval_mode
            )

            selected_candidate = candidates[action] if action < len(candidates) else None
            confirmed_reference_positions = self._get_confirmed_reference_positions(tracking_agent)
            reward, reward_info = self.trajectory_tracker.compute_reward(
                action,
                tracking_agent.track,
                selected_candidate,
                candidates,
                valid_detections,
                confirmed_reference_positions=confirmed_reference_positions,
            )

            total_reward += reward

            if getattr(self.ppo_config, 'emit_imitation_labels', False):
                _label_mask = state_dict.get('action_mask') if isinstance(state_dict, dict) else None
                _label, _label_valid, _masked_fallback = compute_imitation_label(
                    getattr(tracking_agent.track, 'gt_track_id', None),
                    candidates,
                    _label_mask,
                    self.ppo_config.num_candidates,
                )
                if 'imitation_label_masked_fallback' not in self.metrics:
                    self.metrics['imitation_label_masked_fallback'] = 0
                self.metrics['imitation_label_masked_fallback'] += _masked_fallback
                reward_info['imitation_label'] = _label
                reward_info['imitation_label_valid'] = _label_valid
                reward_info['imitation_label_masked_fallback'] = _masked_fallback

            tracking_agent.record_transition(
                action=action,
                reward=reward,
                value=value,
                log_prob=log_prob,
                done=False,
                state_dict=state_dict,
                reward_info=reward_info,
            )

            info['actions'].append({
                'agent_id': tracking_agent.track_id,
                'action': action,
                'reward': reward,
                'candidate_count': len(candidates),
                'gt_track_id': tracking_agent.track.gt_track_id
            })

            if selected_candidate is not None:
                detection_idx = self._frame_detection_index_map.get(id(selected_candidate))
                if detection_idx is None:
                    continue
                candidate_to_agent[detection_idx] = tracking_agent.track_id
                used_detections.add(detection_idx)

                tracking_agent.add_detection(selected_candidate)

                # Reward extensions beyond the first observation.
                track_length = tracking_agent.track.get_track_length()
                if track_length > 1:  # 至少关联了2帧
                    continuation_scale = 1.0 if tracking_agent.track.confirmed else 0.8
                    continuation_reward = (
                        self.reward_config['track_continuation_reward']
                        * continuation_scale
                        * self.ppo_config.reward_scale
                    )
                    total_reward += continuation_reward

                if 'hidden_state' in action_info:
                    tracking_agent.set_hidden_state(action_info['hidden_state'])

                self.metrics['total_associations'] += 1

        unassociated_detections = [det for i, det in enumerate(valid_detections)
                                   if i not in used_detections and det.label == 1]

        num_active = len(self.agent_manager.active_agents)

        # Spawn from unmatched detections while the active count is below the detection count.

        if num_active < len(valid_detections) and len(unassociated_detections) > 0:
            confirmed_active_count = sum(
                1 for existing_agent in self.agent_manager.active_agents.values()
                if existing_agent.track.confirmed
            )
            preferred_spawn_distance = self.ppo_config.max_distance * (1.6 if confirmed_active_count > 120 else 1.35)
            spawn_candidates = []
            if unassociated_detections:
                unassociated_indices = np.array(
                    [self._frame_detection_index_map[id(det)] for det in unassociated_detections],
                    dtype=np.int32
                )
                unassociated_positions = self._frame_detection_positions[unassociated_indices]
                unassociated_amplitudes = self._frame_detection_amplitudes[unassociated_indices]

                if self._active_predicted_positions_array.size > 0:
                    active_distances = np.linalg.norm(
                        unassociated_positions[:, None, :] - self._active_predicted_positions_array[None, :, :],
                        axis=2
                    )
                    min_dist_to_active_array = active_distances.min(axis=1)
                else:
                    min_dist_to_active_array = np.full(len(unassociated_detections), np.inf, dtype=np.float32)

                if self._confirmed_predicted_positions_array.size > 0:
                    confirmed_distances = np.linalg.norm(
                        unassociated_positions[:, None, :] - self._confirmed_predicted_positions_array[None, :, :],
                        axis=2
                    )
                    min_dist_to_confirmed_array = confirmed_distances.min(axis=1)
                else:
                    min_dist_to_confirmed_array = np.full(len(unassociated_detections), np.inf, dtype=np.float32)

                spawn_scores = (
                    0.5 * min_dist_to_confirmed_array
                    + 0.3 * min_dist_to_active_array
                    + 0.0 * np.clip(unassociated_amplitudes, 0.0, 1.0)
                )

                for idx, detection in enumerate(unassociated_detections):
                    spawn_candidates.append((
                        detection,
                        float(spawn_scores[idx]),
                        float(min_dist_to_active_array[idx]),
                        float(min_dist_to_confirmed_array[idx]),
                    ))
            spawn_candidates.sort(key=lambda item: item[1], reverse=True)
            max_can_create = min(
                len(spawn_candidates),
                20
            )
            eligible_candidates = [
                item for item in spawn_candidates
                if (
                    item[3] >= preferred_spawn_distance
                ) or (
                    item[2] >= self.ppo_config.max_distance * 0.8
                ) or len(self.agent_manager.active_agents) < 80
            ]
            max_can_create = min(max_can_create, max(5, min(12, len(valid_detections) // 45)))
            if len(eligible_candidates) < max_can_create:
                fallback_count = max(2, max_can_create // 2)
                eligible_candidates = eligible_candidates + spawn_candidates[:fallback_count]
                deduped_candidates = []
                seen_candidate_ids = set()
                for item in eligible_candidates:
                    candidate_id = id(item[0])
                    if candidate_id in seen_candidate_ids:
                        continue
                    seen_candidate_ids.add(candidate_id)
                    deduped_candidates.append(item)
                eligible_candidates = deduped_candidates
            for detection, _, _, _ in eligible_candidates[:max_can_create]:
                new_agent = self.agent_manager.create_agent(gt_track_id=get_supervision_track_id(detection))
                new_agent.add_detection(detection)
                self.metrics['total_tracks_created'] += 1

        self.current_frame_idx += 1
        done = self.current_frame_idx >= len(self.sorted_frames)

        next_detections = []
        if not done:
            self.current_frame = self.sorted_frames[self.current_frame_idx]
            next_detections = self.frame_detections.get(self.current_frame, [])

            # Update missed-frame counters for all active tracks, including those that did not act.
            agents_to_remove = []
            for tracking_agent in self.agent_manager.active_agents.values():
                agent_id = tracking_agent.track_id
                has_association = any(
                    aid == agent_id for aid in candidate_to_agent.values()
                )

                if has_association:
                    tracking_agent.track.missed_frames = 0
                    tracking_agent.track.is_active = True
                else:
                    tracking_agent.add_occlusion(self.current_frame)
                    if tracking_agent.track.missed_frames <= 8:
                        tracking_agent.track.is_active = True

                    if not tracking_agent.track.is_active:
                        agents_to_remove.append(agent_id)

            for agent_id in agents_to_remove:
                self.agent_manager.remove_agent(agent_id)
        else:
            # 轨迹结束，收集轨迹信息
            for tracking_agent in active_agents:
                track_info = tracking_agent.get_track_info()
                self.metrics['track_lengths'].append(track_info['length'])
                self.metrics['smoothness_scores'].append(track_info['smoothness'])

        next_state = EnvironmentState(
            frame=self.current_frame,
            frame_detections=next_detections,
            active_agents=self.agent_manager.active_agents,
            candidate_to_agent=candidate_to_agent,
            used_detections=used_detections
        )

        coverage_reward = self._compute_coverage_reward(active_agents)
        total_reward += coverage_reward

        # Weight tentative tracks less than confirmed tracks in the survival bonus.
        confirmed_active = sum(
            1 for tracked_agent in self.agent_manager.active_agents.values()
            if tracked_agent.track.confirmed
        )
        unconfirmed_active = max(0, len(self.agent_manager.active_agents) - confirmed_active)
        effective_active = confirmed_active + 0.45 * unconfirmed_active
        if effective_active > 0:
            survival_bonus = effective_active * self.reward_config['track_survival_bonus'] * self.ppo_config.reward_scale
            total_reward += survival_bonus

        info.update({
            'agent_count': self.agent_manager.get_agent_count(),
            'total_associations': self.metrics['total_associations'],
            'coverage_reward': coverage_reward,
            'covered_gt_count': len(self.covered_gt_tracks)
        })

        return next_state, total_reward, done, info

    def _estimate_track_position(self, agent: TrackingAgent) -> Optional[Tuple[float, float]]:
        last_pos = agent.track.get_last_position()
        if last_pos is None:
            return None

        last_vel = agent.track.get_last_velocity()
        if last_vel is None:
            return last_pos

        missed = max(0, getattr(agent.track, 'missed_frames', 0))
        dt = max(1.0, float(missed + 1))
        return (
            last_pos[0] + last_vel[0] * dt,
            last_pos[1] + last_vel[1] * dt,
        )

    def _resolve_detection_conflict(self, proposals: List[Dict[str, Any]]) -> Dict[str, Any]:
        self.metrics['conflict_total'] += 1
        if len(proposals) > 1:
            self.metrics['conflict_multi'] += 1

        def candidate_quality_of(proposal: Dict[str, Any]) -> float:
            candidate_score = float(proposal.get('candidate_score', float('inf')))
            return -candidate_score

        def proposal_priority(proposal: Dict[str, Any]) -> Tuple[float, ...]:
            tracking_agent = proposal['tracking_agent']
            track = tracking_agent.track
            confirmed = 1.0 if track.confirmed else 0.0
            strong_confirmed = 1.0 if track.confirmed and track.get_track_length() >= 4 else 0.0
            track_length = float(min(track.get_track_length(), 20))
            confirmed_length_priority = track_length if track.confirmed else 0.15 * track_length
            # Lower geometric score means better candidate; convert to
            # "larger is better" so max(...) picks the best proposal.
            candidate_quality = candidate_quality_of(proposal)
            selected_prob = float(proposal.get('selected_prob', 0.0))
            missed_frames = float(getattr(track, 'missed_frames', 0))
            stable_recent = 1.0 if missed_frames == 0 else 0.0
            action_rank = float(proposal.get('action', self.ppo_config.num_candidates))
            return (
                strong_confirmed,
                0.60 * confirmed,
                candidate_quality,
                selected_prob,
                0.04 * confirmed_length_priority,
                -missed_frames,
                stable_recent,
                0.03 * track_length,
                -action_rank,
                -float(tracking_agent.track_id),
            )
        winner = max(proposals, key=proposal_priority)

        # Guard stable confirmed tracks from being stolen too easily.
        # This specifically targets ID switches while preserving recall:
        # challengers can still win if they are clearly better.
        confirmed_candidates = [
            p for p in proposals
            if p['tracking_agent'].track.confirmed
            and p['tracking_agent'].track.get_track_length() >= 4
            and getattr(p['tracking_agent'].track, 'missed_frames', 0) <= 1
        ]
        if confirmed_candidates:
            best_confirmed = max(confirmed_candidates, key=proposal_priority)
            if winner['tracking_agent'].track_id != best_confirmed['tracking_agent'].track_id:
                self.metrics['guard_applicable'] += 1
                winner_quality = candidate_quality_of(winner)
                confirmed_quality = candidate_quality_of(best_confirmed)
                winner_prob = float(winner.get('selected_prob', 0.0))
                confirmed_prob = float(best_confirmed.get('selected_prob', 0.0))

                quality_margin = winner_quality - confirmed_quality
                prob_margin = winner_prob - confirmed_prob

                # If challenger is unconfirmed, require a larger win margin;
                # if challenger is confirmed, still require a modest margin.
                if winner['tracking_agent'].track.confirmed:
                    allow_keep_winner = (quality_margin >= 0.12 and prob_margin >= -0.01) or (prob_margin >= 0.06)
                else:
                    winner_track_length = winner['tracking_agent'].track.get_track_length()
                    allow_keep_winner = (
                        quality_margin >= 0.22
                        or prob_margin >= 0.08
                        or (
                            winner_track_length >= 4
                            and quality_margin >= 0.12
                            and prob_margin >= 0.00
                        )
                    )

                if not allow_keep_winner:
                    winner_track = winner['tracking_agent'].track
                    if not winner_track.confirmed:
                        self.metrics['guard_override_from_unconfirmed'] += 1
                    if winner_track.get_track_length() <= 2:
                        self.metrics['guard_override_from_short'] += 1
                    best_confirmed['guard_override_winner'] = True
                    winner = best_confirmed
                    self.metrics['guard_overrides'] += 1

        return winner

    def _should_guard_confirmed_association(
            self,
            tracking_agent: TrackingAgent,
            candidate: Detection
    ) -> bool:
        if not self.eval_mode:
            return False
        if not getattr(self.ppo_config, 'eval_confirmed_assoc_guard', True):
            return False

        track = tracking_agent.track
        if not track.confirmed:
            return False
        if track.get_track_length() < int(getattr(self.ppo_config, 'eval_confirmed_guard_min_track_len', 4)):
            return False

        last_pos = track.get_last_position()
        if last_pos is None:
            return False

        candidate_pos = np.array([candidate.x, candidate.z], dtype=np.float32)
        last_pos_array = np.array(last_pos, dtype=np.float32)
        distance_to_last = float(np.linalg.norm(candidate_pos - last_pos_array))

        predicted_pos = self._active_predicted_position_map.get(tracking_agent.track_id)
        if predicted_pos is None:
            predicted_pos = self._estimate_track_position(tracking_agent)
        if predicted_pos is None:
            predicted_distance = distance_to_last
        else:
            predicted_distance = float(np.linalg.norm(candidate_pos - np.array(predicted_pos, dtype=np.float32)))

        missed_frames = max(0, getattr(track, 'missed_frames', 0))
        guard_distance = (
            float(getattr(self.ppo_config, 'eval_confirmed_guard_missed_distance', 11.5))
            if missed_frames > 0
            else float(getattr(self.ppo_config, 'eval_confirmed_guard_distance', 9.5))
        )

        return predicted_distance > guard_distance and distance_to_last > guard_distance

    def _apply_confirmed_global_matching(
            self,
            proposals: List[Dict[str, Any]],
            used_detections: set,
            candidate_to_agent: Dict[int, int]
    ) -> bool:
        if not (self.eval_mode and getattr(self.ppo_config, 'eval_confirmed_global_matching', True)):
            return False

        edges = []
        min_track_len = int(getattr(self.ppo_config, 'eval_global_match_min_track_len', 4))
        rank_penalty = float(getattr(self.ppo_config, 'eval_global_match_rank_penalty', 0.08))
        prob_bonus = float(getattr(self.ppo_config, 'eval_global_match_prob_bonus', 0.35))

        for proposal_idx, proposal in enumerate(proposals):
            tracking_agent = proposal['tracking_agent']
            track = tracking_agent.track
            if not track.confirmed or track.get_track_length() < min_track_len:
                continue

            candidates = proposal.get('candidates', [])
            action_info = proposal.get('action_info', {})
            probs = action_info.get('probs')
            max_candidates = min(len(candidates), self.ppo_config.num_candidates)
            for rank, candidate in enumerate(candidates[:max_candidates]):
                detection_idx = self._frame_detection_index_map.get(id(candidate))
                if detection_idx is None or detection_idx in used_detections:
                    continue
                candidate_score = self._score_candidate_for_agent(tracking_agent, candidate)
                prob = 0.0
                if probs is not None:
                    safe_rank = min(rank, probs.shape[-1] - 1)
                    if probs.dim() == 1:
                        prob = float(probs[safe_rank].item())
                    else:
                        prob = float(probs[0, safe_rank].item())
                cost = candidate_score + rank_penalty * rank - prob_bonus * prob
                edges.append((cost, proposal_idx, rank, detection_idx, candidate, prob, candidate_score))

        if not edges:
            return False

        self.metrics['eval_global_match_edges'] += len(edges)
        edges.sort(key=lambda item: item[0])
        assigned_proposals = set()
        assigned_detections = set()
        changed = False

        for _cost, proposal_idx, rank, detection_idx, candidate, prob, candidate_score in edges:
            if proposal_idx in assigned_proposals or detection_idx in assigned_detections:
                continue
            proposal = proposals[proposal_idx]
            proposal['accepted'] = True
            proposal['action'] = rank
            proposal['selected_candidate'] = candidate
            proposal['detection_idx'] = detection_idx
            proposal['selected_prob'] = prob
            proposal['candidate_score'] = candidate_score
            proposal['global_match_used'] = True
            proposal['global_match_candidate'] = candidate
            candidate_to_agent[detection_idx] = proposal['tracking_agent'].track_id
            used_detections.add(detection_idx)
            assigned_proposals.add(proposal_idx)
            assigned_detections.add(detection_idx)
            self.metrics['eval_global_match_assigned'] += 1
            changed = True

        return changed

    def _should_guard_switch_pollution(self, proposal: Dict[str, Any]) -> bool:
        if not self.eval_mode:
            return False
        if not getattr(self.ppo_config, 'eval_switch_pollution_guard', True):
            return False

        candidate = proposal.get('selected_candidate')
        if candidate is None:
            return False

        tracking_agent = proposal['tracking_agent']
        track = tracking_agent.track
        if not track.confirmed:
            return False
        if track.get_track_length() < int(getattr(self.ppo_config, 'eval_switch_guard_min_track_len', 4)):
            return False

        selected_prob = float(proposal.get('selected_prob', 0.0))
        if selected_prob >= float(getattr(self.ppo_config, 'eval_switch_guard_prob_threshold', 0.46)):
            return False

        candidate_pos = np.array([candidate.x, candidate.z], dtype=np.float32)
        predicted_pos = self._active_predicted_position_map.get(tracking_agent.track_id)
        if predicted_pos is None:
            predicted_pos = self._estimate_track_position(tracking_agent)
        if predicted_pos is None:
            return False

        pred_distance = float(np.linalg.norm(candidate_pos - np.array(predicted_pos, dtype=np.float32)))
        if pred_distance <= float(getattr(self.ppo_config, 'eval_switch_guard_pred_distance', 8.5)):
            return False

        other_distances = []
        for other_agent in self.agent_manager.active_agents.values():
            if other_agent.track_id == tracking_agent.track_id:
                continue
            if not other_agent.track.is_active:
                continue
            other_pred = self._active_predicted_position_map.get(other_agent.track_id)
            if other_pred is None:
                other_pred = self._estimate_track_position(other_agent)
            if other_pred is None:
                continue
            other_distances.append(float(np.linalg.norm(candidate_pos - np.array(other_pred, dtype=np.float32))))

        if not other_distances:
            return False

        best_other_distance = min(other_distances)
        margin = float(getattr(self.ppo_config, 'eval_switch_guard_margin_distance', 1.25))
        return best_other_distance + margin < pred_distance

    def _record_switch_risk_diagnostics(self, proposal: Dict[str, Any], reward_action: str) -> None:
        if not self.switch_risk_diagnostics:
            return
        if reward_action not in ('associate', 'track_switch'):
            return

        prefix = 'switch_diag_correct' if reward_action == 'associate' else 'switch_diag_switch'
        self.metrics[prefix] += 1

        selected_prob = float(proposal.get('selected_prob', 0.0))
        if selected_prob < 0.35:
            self.metrics[f'{prefix}_low_prob'] += 1
        elif selected_prob < 0.70:
            self.metrics[f'{prefix}_mid_prob'] += 1
        else:
            self.metrics[f'{prefix}_high_prob'] += 1

        action_rank = int(proposal.get('action', self.ppo_config.num_candidates))
        if action_rank == 0:
            self.metrics[f'{prefix}_rank0'] += 1

        tracking_agent = proposal['tracking_agent']
        track = tracking_agent.track
        if track.confirmed:
            self.metrics[f'{prefix}_confirmed'] += 1

        candidate = proposal.get('selected_candidate')
        if candidate is None:
            return

        candidate_pos = np.array([candidate.x, candidate.z], dtype=np.float32)
        predicted_pos = self._active_predicted_position_map.get(tracking_agent.track_id)
        if predicted_pos is None:
            predicted_pos = self._estimate_track_position(tracking_agent)
        if predicted_pos is not None:
            pred_distance = float(np.linalg.norm(candidate_pos - np.array(predicted_pos, dtype=np.float32)))
            if pred_distance > float(getattr(self.ppo_config, 'eval_switch_guard_pred_distance', 8.5)):
                self.metrics[f'{prefix}_far_pred'] += 1

            other_distances = []
            for other_agent in self.agent_manager.active_agents.values():
                if other_agent.track_id == tracking_agent.track_id:
                    continue
                if not other_agent.track.is_active:
                    continue
                other_pred = self._active_predicted_position_map.get(other_agent.track_id)
                if other_pred is None:
                    other_pred = self._estimate_track_position(other_agent)
                if other_pred is None:
                    continue
                other_distances.append(float(np.linalg.norm(candidate_pos - np.array(other_pred, dtype=np.float32))))

            if other_distances and min(other_distances) + 0.25 < pred_distance:
                self.metrics[f'{prefix}_other_closer'] += 1

    def _select_oracle_action(
            self,
            tracking_agent: TrackingAgent,
            candidates: List[Detection],
            action_candidate_limit: int
    ) -> int:
        self.metrics['oracle_policy_actions'] += 1
        gt_track_id = getattr(tracking_agent.track, 'gt_track_id', None)
        if gt_track_id is None or gt_track_id <= 0:
            valid_history = [
                detection for detection in tracking_agent.track.detections
                if not detection.is_occluded and get_supervision_label(detection) == 1
            ]
            if valid_history:
                gt_track_id = get_supervision_track_id(valid_history[-1])

        if gt_track_id is not None and gt_track_id > 0:
            for candidate_idx, candidate in enumerate(candidates[:action_candidate_limit]):
                if getattr(candidate, 'label', 1) != 1:
                    continue
                if getattr(candidate, 'track_id', None) == gt_track_id:
                    self.metrics['oracle_policy_hits'] += 1
                    return candidate_idx

        self.metrics['oracle_policy_none'] += 1
        return self.ppo_config.num_candidates

    def _apply_oracle_lifecycle(
            self,
            valid_detections: List[Detection],
            used_detections: set
    ) -> List[TrackingAgent]:
        active_by_gt = {}
        duplicate_agent_ids = []
        for tracking_agent in self.agent_manager.active_agents.values():
            if not tracking_agent.track.is_active:
                continue
            gt_track_id = getattr(tracking_agent.track, 'gt_track_id', None)
            if gt_track_id is None or gt_track_id <= 0:
                valid_history = [
                    detection for detection in tracking_agent.track.detections
                    if not detection.is_occluded and getattr(detection, 'label', 1) == 1
                ]
                if valid_history:
                    gt_track_id = getattr(valid_history[-1], 'track_id', None)
            if gt_track_id is None or gt_track_id <= 0:
                continue
            if gt_track_id not in active_by_gt:
                active_by_gt[gt_track_id] = tracking_agent
                continue

            kept_agent = active_by_gt[gt_track_id]
            kept_key = (
                1 if kept_agent.track.confirmed else 0,
                kept_agent.track.get_track_length(),
                -getattr(kept_agent.track, 'missed_frames', 0),
                -kept_agent.track_id,
            )
            candidate_key = (
                1 if tracking_agent.track.confirmed else 0,
                tracking_agent.track.get_track_length(),
                -getattr(tracking_agent.track, 'missed_frames', 0),
                -tracking_agent.track_id,
            )
            if candidate_key > kept_key:
                duplicate_agent_ids.append(kept_agent.track_id)
                active_by_gt[gt_track_id] = tracking_agent
            else:
                duplicate_agent_ids.append(tracking_agent.track_id)

        for agent_id in duplicate_agent_ids:
            if agent_id in self.agent_manager.active_agents:
                self.agent_manager.active_agents[agent_id].track.is_active = False
                self.agent_manager.remove_agent(agent_id)

        for detection in valid_detections:
            if detection.label != 1:
                continue
            detection_idx = self._frame_detection_index_map.get(id(detection))
            if detection_idx is None or detection_idx in used_detections:
                continue
            gt_track_id = detection.track_id
            if gt_track_id is None or gt_track_id <= 0 or gt_track_id in active_by_gt:
                continue

            new_agent = self.agent_manager.create_agent(gt_track_id=gt_track_id)
            new_agent.add_detection(detection)
            active_by_gt[gt_track_id] = new_agent
            used_detections.add(detection_idx)
            self.metrics['total_tracks_created'] += 1
            self.metrics['oracle_lifecycle_spawned'] += 1

        return list(self.agent_manager.active_agents.values())

    def _select_oracle_bypass_candidate(
            self,
            tracking_agent: TrackingAgent,
            valid_detections: List[Detection],
            used_detections: set
    ) -> Optional[Detection]:
        gt_track_id = getattr(tracking_agent.track, 'gt_track_id', None)
        if gt_track_id is None or gt_track_id <= 0:
            valid_history = [
                detection for detection in tracking_agent.track.detections
                if not detection.is_occluded and getattr(detection, 'label', 1) == 1
            ]
            if valid_history:
                gt_track_id = getattr(valid_history[-1], 'track_id', None)

        if gt_track_id is None or gt_track_id <= 0:
            return None

        best_candidate = None
        best_frame_gap = None
        valid_history = [
            detection for detection in tracking_agent.track.detections
            if not detection.is_occluded
        ]
        last_valid = valid_history[-1] if valid_history else None
        for candidate in valid_detections:
            detection_idx = self._frame_detection_index_map.get(id(candidate))
            if detection_idx is None or detection_idx in used_detections:
                continue
            if candidate.label != 1:
                continue
            if candidate.track_id != gt_track_id:
                continue
            frame_gap = (
                candidate.frame - last_valid.frame
                if last_valid is not None and not last_valid.is_occluded
                else 1
            )
            if frame_gap <= 0:
                continue
            if best_frame_gap is None or frame_gap < best_frame_gap:
                best_candidate = candidate
                best_frame_gap = frame_gap

        return best_candidate

    def _active_gt_ids(self, agents: List[TrackingAgent]) -> set:
        active_gt_ids = set()
        for tracking_agent in agents:
            if not tracking_agent.track.is_active:
                continue
            gt_track_id = getattr(tracking_agent.track, 'gt_track_id', None)
            if gt_track_id is None or gt_track_id <= 0:
                valid_history = [
                    detection for detection in tracking_agent.track.detections
                    if not detection.is_occluded and detection.label == 1
                ]
                if valid_history:
                    gt_track_id = valid_history[-1].track_id
            if gt_track_id is not None and gt_track_id > 0:
                active_gt_ids.add(gt_track_id)
        return active_gt_ids

    def _record_coverage_diagnostics(
            self,
            valid_detections: List[Detection],
            all_agents: List[TrackingAgent]
    ) -> None:
        if not self.coverage_diagnostics:
            return
        frame_gt_ids = {
            get_supervision_track_id(detection)
            for detection in valid_detections
            if get_supervision_label(detection) == 1 and get_supervision_track_id(detection) is not None
        }
        frame_gt_ids.discard(None)
        active_gt_ids = self._active_gt_ids(all_agents)
        covered = frame_gt_ids & active_gt_ids
        self.metrics['coverage_frames'] += 1
        self.metrics['coverage_gt_detections'] += len(frame_gt_ids)
        self.metrics['coverage_gt_with_active_agent'] += len(covered)
        self.metrics['coverage_gt_without_active_agent'] += len(frame_gt_ids) - len(covered)

    def _record_candidate_coverage_diagnostics(
            self,
            tracking_agent: TrackingAgent,
            candidates: List[Detection]
    ) -> None:
        if not self.coverage_diagnostics:
            return
        gt_track_id = getattr(tracking_agent.track, 'gt_track_id', None)
        if gt_track_id is None or gt_track_id <= 0:
            valid_history = [
                detection for detection in tracking_agent.track.detections
                if not detection.is_occluded and get_supervision_label(detection) == 1
            ]
            if valid_history:
                gt_track_id = get_supervision_track_id(valid_history[-1])
        if gt_track_id is None or gt_track_id <= 0:
            return
        self.metrics['coverage_agent_queries'] += 1
        has_gt_candidate = any(
            get_supervision_label(candidate) == 1
            and get_supervision_track_id(candidate) == gt_track_id
            for candidate in candidates[:self.ppo_config.num_candidates]
        )
        if has_gt_candidate:
            self.metrics['coverage_agent_gt_in_candidates'] += 1
        else:
            self.metrics['coverage_agent_gt_missing_candidates'] += 1

    def _attach_aux_motion_target(
            self,
            proposal: Dict[str, Any],
            frame_detections: List[Detection]
    ) -> None:
        """Attach a supervised next-step motion target for PPO auxiliary loss."""
        state_dict = proposal.get('state_dict', {})
        zero_target = torch.zeros(2, dtype=torch.float32, device=self.device)
        zero_mask = torch.tensor(0.0, dtype=torch.float32, device=self.device)

        state_dict['aux_next_delta_target'] = zero_target
        state_dict['aux_next_delta_mask'] = zero_mask
        self.metrics['aux_transition_count'] += 1

        if not getattr(self.ppo_config, 'enable_aux_motion_loss', True):
            return

        track = proposal['tracking_agent'].track
        gt_track_id = getattr(track, 'gt_track_id', None)
        last_pos = track.get_last_position()
        if last_pos is None:
            return
        if gt_track_id is None or gt_track_id <= 0:
            valid_history = [d for d in track.detections if not d.is_occluded and get_supervision_label(d) == 1]
            if valid_history:
                gt_track_id = get_supervision_track_id(valid_history[-1])

        next_detection = None
        if gt_track_id is not None and gt_track_id > 0:
            for detection in proposal.get('candidates', []):
                if detection.label != 1:
                    continue
                if detection.track_id == gt_track_id:
                    next_detection = detection
                    break

            if next_detection is None:
                for detection in frame_detections:
                    if detection.label != 1:
                        continue
                    if detection.track_id == gt_track_id:
                        next_detection = detection
                        break

        if next_detection is None:
            if not getattr(self.ppo_config, 'aux_allow_candidate_pseudo_target', True):
                return
            valid_candidates = [
                detection for detection in proposal.get('candidates', [])
                if detection.label == 1
            ]
            if not valid_candidates:
                return
            max_dist = float(getattr(self.ppo_config, 'aux_pseudo_target_max_distance', 2.5))
            nearest_detection = min(
                valid_candidates,
                key=lambda detection: (detection.x - last_pos[0]) ** 2 + (detection.z - last_pos[1]) ** 2
            )
            nearest_dist = np.sqrt(
                (nearest_detection.x - last_pos[0]) ** 2
                + (nearest_detection.z - last_pos[1]) ** 2
            )
            if nearest_dist > max_dist:
                return
            next_detection = nearest_detection
            self.metrics['aux_pseudo_target_count'] += 1

        self.metrics['aux_target_count'] += 1
        if self.eval_mode:
            return

        scale = float(getattr(self.ppo_config, 'aux_position_scale', 100.0))
        scale = max(scale, 1e-6)
        state_dict['aux_next_delta_target'] = torch.tensor(
            [
                (next_detection.x - last_pos[0]) / scale,
                (next_detection.z - last_pos[1]) / scale,
            ],
            dtype=torch.float32,
            device=self.device
        )
        state_dict['aux_next_delta_mask'] = torch.tensor(1.0, dtype=torch.float32, device=self.device)

    def _score_candidate_for_agent(self, agent: TrackingAgent, detection: Detection) -> float:
        predicted_pos = self._estimate_track_position(agent)
        last_pos = agent.track.get_last_position()

        if predicted_pos is None:
            predicted_dist = 0.0
        else:
            predicted_dist = np.sqrt(
                (detection.x - predicted_pos[0]) ** 2 + (detection.z - predicted_pos[1]) ** 2
            )

        if last_pos is None:
            last_dist = predicted_dist
        else:
            last_dist = np.sqrt(
                (detection.x - last_pos[0]) ** 2 + (detection.z - last_pos[1]) ** 2
            )

        amplitude_bonus = 0.0
        pred_weight = float(getattr(self.ppo_config, 'candidate_score_pred_weight', 1.0))
        last_weight = float(getattr(self.ppo_config, 'candidate_score_last_weight', 0.35))
        score = pred_weight * predicted_dist + last_weight * last_dist - 0.25 * amplitude_bonus
        if agent.track.confirmed:
            score *= float(getattr(self.ppo_config, 'candidate_score_confirmed_scale', 0.9))
        return score

    def _candidate_distances_for_agent(self, agent: TrackingAgent, detection: Detection) -> Tuple[float, float]:
        predicted_pos = self._estimate_track_position(agent)
        last_pos = agent.track.get_last_position()

        if last_pos is None:
            last_dist = float('inf')
        else:
            last_dist = float(np.hypot(detection.x - last_pos[0], detection.z - last_pos[1]))

        if predicted_pos is None:
            pred_dist = last_dist
        else:
            pred_dist = float(np.hypot(detection.x - predicted_pos[0], detection.z - predicted_pos[1]))

        return last_dist, pred_dist

    def _apply_eval_physics_assist(
            self,
            tracking_agent: TrackingAgent,
            candidates: List[Detection],
            action: int
    ) -> Tuple[int, bool, str]:
        if not (self.eval_mode and getattr(self.ppo_config, 'enable_eval_physics_assist', False)):
            return action, False, ''

        if not candidates:
            return action, False, ''

        max_action_candidates = min(len(candidates), self.ppo_config.num_candidates)
        if max_action_candidates <= 0:
            return action, False, ''

        track = tracking_agent.track
        track_length = track.get_track_length()
        if track_length < 1:
            return action, False, ''

        missed_frames = max(0, int(getattr(track, 'missed_frames', 0)))
        base_gate = (
            float(getattr(self.ppo_config, 'eval_assist_confirmed_distance', 0.65))
            if track.confirmed
            else float(getattr(self.ppo_config, 'eval_assist_unconfirmed_distance', 0.55))
        )
        gate = base_gate + missed_frames * float(
            getattr(self.ppo_config, 'eval_assist_distance_relax_per_miss', 0.08)
        )

        scored = []
        for idx, candidate in enumerate(candidates[:max_action_candidates]):
            last_dist, pred_dist = self._candidate_distances_for_agent(tracking_agent, candidate)
            if min(last_dist, pred_dist) > gate:
                continue
            scored.append((idx, self._score_candidate_for_agent(tracking_agent, candidate), last_dist, pred_dist))

        if not scored:
            return action, False, ''

        scored.sort(key=lambda item: item[1])
        best_idx, best_score, _, _ = scored[0]
        selected_idx = action if action < max_action_candidates else None

        if selected_idx is None:
            self.metrics['eval_assist_total'] += 1
            self.metrics['eval_assist_from_none'] += 1
            return best_idx, True, 'from_none'

        selected_candidate = candidates[selected_idx]
        selected_last_dist, selected_pred_dist = self._candidate_distances_for_agent(
            tracking_agent,
            selected_candidate
        )
        selected_too_far = min(selected_last_dist, selected_pred_dist) > gate
        selected_score = self._score_candidate_for_agent(tracking_agent, selected_candidate)
        score_margin = float(getattr(self.ppo_config, 'eval_assist_score_margin', 0.03))

        if selected_idx != best_idx and (selected_too_far or best_score + score_margin < selected_score):
            self.metrics['eval_assist_total'] += 1
            self.metrics['eval_assist_to_better'] += 1
            return best_idx, True, 'to_better'

        return action, False, ''

    def _get_confirmed_reference_positions(
            self,
            current_agent: TrackingAgent
    ) -> List[Tuple[float, float]]:
        reference_positions = []
        for other_agent in self.agent_manager.active_agents.values():
            if other_agent.track_id == current_agent.track_id:
                continue
            if not other_agent.track.confirmed:
                continue
            predicted_pos = self._estimate_track_position(other_agent)
            if predicted_pos is not None:
                reference_positions.append(predicted_pos)
        return reference_positions

    def _get_candidates_for_agent(
            self,
            agent: TrackingAgent,
            all_detections: List[Detection],
            used_indices: set
    ) -> List[Detection]:
        """为智能体获取候选检测点（带课程学习）"""
        if self._frame_detection_positions is None or len(all_detections) == 0:
            return []

        last_pos = agent.track.get_last_position()
        missed_frames = max(0, int(getattr(agent.track, 'missed_frames', 0)))
        if last_pos is None:
            # 遮挡后优先使用最近一次有效位置，避免直接放开到全量候选造成漂移
            valid_dets = [d for d in agent.track.detections if not d.is_occluded]
            if valid_dets:
                anchor = valid_dets[-1]
                last_pos = (anchor.x, anchor.z)
            else:
                return [d for i, d in enumerate(all_detections) if i not in used_indices]

        # Use a smaller candidate search during the first 100 frames.
        is_early_training = self.current_frame_idx < 100
        if is_early_training:
            # 早期：更小的搜索范围，更少的候选点
            search_radius = self.ppo_config.max_distance * 1.5
            max_candidates = max(3, self.ppo_config.num_candidates // 2)
        else:
            num_active = len(self.agent_manager.active_agents)
            num_detections = len(all_detections)

            # Set the candidate limit; the gate may return fewer detections.
            max_candidates = max(5, self.ppo_config.num_candidates)
            if not agent.track.confirmed:
                max_candidates = max(self.ppo_config.num_candidates + 8, int(self.ppo_config.num_candidates * 1.6))

            # Tentative tracks use a wider search radius.
            search_radius = self.ppo_config.max_distance * (2.0 if agent.track.confirmed else 3.2)

        # 遮挡重关联：仅对 confirmed 轨迹做温和扩圈，避免过度重连导致 ID 漂移
        if missed_frames > 0:
            if agent.track.confirmed:
                search_radius *= (1.0 + 0.10 * min(missed_frames, 4))
                max_candidates += min(6, missed_frames + 2)

        track_length = agent.track.get_track_length()
        if not agent.track.confirmed:
            if track_length <= 1:
                radius_multiplier = float(getattr(self.ppo_config, 'unconfirmed_length1_radius_multiplier', 3.2))
                extra_candidates = int(getattr(self.ppo_config, 'unconfirmed_length1_extra_candidates', 6))
                search_radius = max(search_radius, self.ppo_config.max_distance * radius_multiplier)
                max_candidates = max(max_candidates, self.ppo_config.num_candidates + extra_candidates)
            elif track_length == 2:
                radius_multiplier = float(getattr(self.ppo_config, 'unconfirmed_length2_radius_multiplier', 2.6))
                extra_candidates = int(getattr(self.ppo_config, 'unconfirmed_length2_extra_candidates', 3))
                search_radius = max(search_radius, self.ppo_config.max_distance * radius_multiplier)
                max_candidates = max(max_candidates, self.ppo_config.num_candidates + extra_candidates)

        max_candidates = min(max_candidates, max(10, self.ppo_config.num_candidates * 2))

        # 按距离排序选择候选点
        physical_cap = float(getattr(self.ppo_config, 'physical_candidate_distance_cap', 2.0))
        physical_relax = float(getattr(self.ppo_config, 'physical_candidate_distance_relax_per_miss', 0.20))
        physical_cap_max = float(getattr(self.ppo_config, 'physical_candidate_distance_cap_max', 4.0))
        physical_gate = min(physical_cap_max, physical_cap + missed_frames * physical_relax)
        if not getattr(self.ppo_config, 'enable_physics_action_mask', True):
            physical_gate = search_radius
            physical_cap_max = max(physical_cap_max, search_radius)
        if not agent.track.confirmed:
            gate_scale = float(getattr(self.ppo_config, 'unconfirmed_candidate_gate_scale', 1.15))
            gate_extra = float(getattr(self.ppo_config, 'unconfirmed_candidate_gate_extra', 0.35))
            physical_gate = min(physical_cap_max * 1.25, physical_gate * gate_scale + gate_extra)
        physical_gate = max(0.25, physical_gate)
        confirmed_guard_radius = self.ppo_config.max_distance * 0.75

        used_mask = np.zeros(len(all_detections), dtype=bool)
        if used_indices:
            used_mask[list(used_indices)] = True

        oracle_gt_id = getattr(agent.track, 'gt_track_id', None)
        if oracle_gt_id is None or oracle_gt_id <= 0:
            valid_history = [
                det for det in agent.track.detections
                if not det.is_occluded and get_supervision_label(det) == 1
            ]
            if valid_history:
                oracle_gt_id = get_supervision_track_id(valid_history[-1])
        oracle_gt_indices = set()
        if oracle_gt_id is not None and oracle_gt_id > 0:
            for idx, detection in enumerate(all_detections):
                if idx in used_indices:
                    continue
                if get_supervision_label(detection) != 1:
                    continue
                if get_supervision_track_id(detection) == oracle_gt_id:
                    oracle_gt_indices.add(idx)
            if oracle_gt_indices:
                self.metrics['oracle_candidate_queries'] += 1

        def _record_oracle_hit(stage_key: str, indices) -> None:
            if not oracle_gt_indices:
                return
            if isinstance(indices, np.ndarray):
                index_set = set(indices.tolist())
            else:
                index_set = set(indices)
            if oracle_gt_indices.intersection(index_set):
                self.metrics[stage_key] += 1

        distances_to_last = np.linalg.norm(
            self._frame_detection_positions - np.array(last_pos, dtype=np.float32),
            axis=1
        )
        pre_physical_mask = (~used_mask) & (distances_to_last < search_radius)
        candidate_mask = pre_physical_mask & (distances_to_last <= physical_gate)
        _record_oracle_hit('oracle_gt_in_search', np.flatnonzero(pre_physical_mask))
        _record_oracle_hit('oracle_gt_after_physical', np.flatnonzero(candidate_mask))
        self.metrics['mask_queries'] += 1
        self.metrics['mask_pre_physical_candidates'] += int(np.count_nonzero(pre_physical_mask))
        self.metrics['mask_after_physical_candidates'] += int(np.count_nonzero(candidate_mask))
        candidate_indices = np.flatnonzero(candidate_mask)
        if candidate_indices.size == 0 and missed_frames > 0 and agent.track.confirmed:
            relaxed_radius = search_radius * 1.20
            relaxed_physical_gate = min(physical_cap_max * 1.25, physical_gate * 1.20)
            candidate_mask = (
                (~used_mask)
                & (distances_to_last < relaxed_radius)
                & (distances_to_last <= relaxed_physical_gate)
            )
            candidate_indices = np.flatnonzero(candidate_mask)
            _record_oracle_hit('oracle_gt_after_physical', candidate_indices)
        if candidate_indices.size == 0:
            self.metrics['mask_empty_results'] += 1
            return []

        candidate_positions = self._frame_detection_positions[candidate_indices]
        predicted_pos = self._active_predicted_position_map.get(agent.track_id)
        if predicted_pos is None:
            predicted_distances = distances_to_last[candidate_indices]
        else:
            predicted_distances = np.linalg.norm(
                candidate_positions - np.array(predicted_pos, dtype=np.float32),
                axis=1
            )
            pred_gate = min(
                physical_cap_max * 1.35,
                physical_gate * (1.15 + 0.08 * min(missed_frames, 4))
            )
            pred_gate_mask = predicted_distances <= pred_gate
            if np.any(pred_gate_mask):
                candidate_indices = candidate_indices[pred_gate_mask]
                candidate_positions = candidate_positions[pred_gate_mask]
                predicted_distances = predicted_distances[pred_gate_mask]
            elif agent.track.confirmed and missed_frames > 0:
                keep_k = min(2, len(predicted_distances))
                if keep_k > 0:
                    nearest_idx = np.argsort(predicted_distances)[:keep_k]
                    candidate_indices = candidate_indices[nearest_idx]
                    candidate_positions = candidate_positions[nearest_idx]
                    predicted_distances = predicted_distances[nearest_idx]
                else:
                    self.metrics['mask_empty_results'] += 1
                    return []
            else:
                self.metrics['mask_empty_results'] += 1
                return []
        _record_oracle_hit('oracle_gt_after_pred_gate', candidate_indices)

        # Hard re-association guard for missed confirmed tracks:
        # 1) prefer valid detections (label=1) to avoid noise-induced identity drift
        # 2) reject candidates with excessive displacement from predicted position
        if agent.track.confirmed and missed_frames > 0:
            candidate_labels = np.array(
                [all_detections[idx].label for idx in candidate_indices],
                dtype=np.int32
            )
            valid_mask = (candidate_labels == 1)
            if np.any(valid_mask):
                candidate_indices = candidate_indices[valid_mask]
                candidate_positions = candidate_positions[valid_mask]
                predicted_distances = predicted_distances[valid_mask]
                distances_to_last_selected = distances_to_last[candidate_indices]
            else:
                distances_to_last_selected = distances_to_last[candidate_indices]

            reassoc_max_disp = self.ppo_config.max_distance * (
                float(getattr(self.ppo_config, 'reassoc_confirmed_disp_base', 1.30))
                + float(getattr(self.ppo_config, 'reassoc_confirmed_disp_relax', 0.16)) * min(missed_frames, 3)
            )
            disp_mask = predicted_distances <= reassoc_max_disp
            if np.any(disp_mask):
                candidate_indices = candidate_indices[disp_mask]
                candidate_positions = candidate_positions[disp_mask]
                predicted_distances = predicted_distances[disp_mask]
                distances_to_last_selected = distances_to_last_selected[disp_mask]
            else:
                # keep nearest few as fallback to avoid total collapse on difficult frames
                keep_k = min(3, len(predicted_distances))
                if keep_k > 0:
                    nearest_idx = np.argsort(predicted_distances)[:keep_k]
                    candidate_indices = candidate_indices[nearest_idx]
                    candidate_positions = candidate_positions[nearest_idx]
                    predicted_distances = predicted_distances[nearest_idx]
                    distances_to_last_selected = distances_to_last_selected[nearest_idx]

            if candidate_indices.size == 0:
                self.metrics['mask_empty_results'] += 1
                return []
        else:
            distances_to_last_selected = distances_to_last[candidate_indices]
        _record_oracle_hit('oracle_gt_after_reassoc_guard', candidate_indices)

        scores = (
            float(getattr(self.ppo_config, 'candidate_score_pred_weight', 1.0)) * predicted_distances
            + float(getattr(self.ppo_config, 'candidate_score_last_weight', 0.35)) * distances_to_last_selected
            - 0.0 * np.clip(self._frame_detection_amplitudes[candidate_indices], 0.0, 1.0)
        )
        if agent.track.confirmed:
            scores *= float(getattr(self.ppo_config, 'candidate_score_confirmed_scale', 0.9))
            if missed_frames > 0:
                # Re-association guardrail: avoid linking very far candidates.
                reassoc_gate = self.ppo_config.max_distance * (1.2 + 0.18 * min(missed_frames, 4))
                far_mask = predicted_distances > reassoc_gate
                if np.any(far_mask):
                    scores[far_mask] += 1.8 * (
                        predicted_distances[far_mask] / max(1e-6, reassoc_gate) - 1.0
                    )
        elif self._confirmed_predicted_positions_array.size > 0:
            confirmed_distances = np.linalg.norm(
                candidate_positions[:, None, :] - self._confirmed_predicted_positions_array[None, :, :],
                axis=2
            )
            min_confirmed_distances = confirmed_distances.min(axis=1)
            close_mask = min_confirmed_distances < confirmed_guard_radius
            if np.any(close_mask):
                scores[close_mask] += 2.5 * (
                    1.0 - min_confirmed_distances[close_mask] / max(1e-6, confirmed_guard_radius)
                )

        priority_filter_mode = getattr(self.ppo_config, 'priority_candidate_filter_mode', 'off')
        priority_filter_applies = (
            priority_filter_mode != 'off'
            and track_length >= int(getattr(self.ppo_config, 'priority_candidate_filter_min_track_len', 4))
            and (
                agent.track.confirmed
                or not bool(getattr(self.ppo_config, 'priority_candidate_filter_confirmed_only', True))
            )
        )
        if priority_filter_applies:
            reference_positions = self._get_confirmed_reference_positions(agent)
            if reference_positions:
                reference_array = np.array(reference_positions, dtype=np.float32)
                competitor_distances = np.linalg.norm(
                    candidate_positions[:, None, :] - reference_array[None, :, :],
                    axis=2,
                ).min(axis=1)
                current_distances = predicted_distances if predicted_pos is not None else distances_to_last_selected
                filter_result = compute_priority_candidate_filter(
                    current_distances.tolist(),
                    competitor_distances.tolist(),
                    mode=priority_filter_mode,
                    risk_radius=float(getattr(self.ppo_config, 'priority_candidate_filter_radius', 1.8)),
                    margin=float(getattr(self.ppo_config, 'priority_candidate_filter_margin', 0.5)),
                    penalty=float(getattr(self.ppo_config, 'priority_candidate_filter_penalty', 2.5)),
                )
                if filter_result.risky_count:
                    self.metrics['priority_filter_queries'] = self.metrics.get('priority_filter_queries', 0) + 1
                    self.metrics['priority_filter_risky_candidates'] = (
                        self.metrics.get('priority_filter_risky_candidates', 0)
                        + filter_result.risky_count
                    )
                if priority_filter_mode == 'soft':
                    scores = scores + np.array(filter_result.score_penalties, dtype=np.float32)
                    self.metrics['priority_filter_soft_penalties'] = (
                        self.metrics.get('priority_filter_soft_penalties', 0)
                        + sum(
                        1 for value in filter_result.score_penalties if value > 0.0
                        )
                    )
                elif priority_filter_mode == 'hard':
                    keep_mask = np.array(filter_result.keep_mask, dtype=bool)
                    rejected = int(len(keep_mask) - np.count_nonzero(keep_mask))
                    if rejected > 0 and np.any(keep_mask):
                        candidate_indices = candidate_indices[keep_mask]
                        candidate_positions = candidate_positions[keep_mask]
                        predicted_distances = predicted_distances[keep_mask]
                        distances_to_last_selected = distances_to_last_selected[keep_mask]
                        scores = scores[keep_mask]
                        self.metrics['priority_filter_hard_rejected'] = (
                            self.metrics.get('priority_filter_hard_rejected', 0)
                            + rejected
                        )

        label_array = np.array(
            [all_detections[idx].label for idx in candidate_indices],
            dtype=np.int32
        )
        label0_mask = (label_array == 0)
        if np.any(label0_mask):
            if agent.track.confirmed:
                # Keep coverage but make confirmed tracks less likely to drift into noise.
                scores[label0_mask] += (1.0 if missed_frames > 0 else 0.5)
            else:
                # Unconfirmed tracks are more fragile; tighten noise association harder.
                if track_length <= 1:
                    scores[label0_mask] += 1.4
                elif track_length == 2:
                    scores[label0_mask] += 1.0
                else:
                    scores[label0_mask] += 0.7

        if not agent.track.confirmed:
            if track_length <= 1:
                scores = scores - 0.45 * (label_array == 1)
            elif track_length == 2:
                scores = scores - 0.20 * (label_array == 1)

        candidates = [
            (all_detections[idx], float(score), int(idx))
            for idx, score in zip(candidate_indices.tolist(), scores.tolist())
        ]

        # Return the lowest-scoring candidates up to the candidate limit.
        candidates.sort(key=lambda item: item[1])
        result = [c[0] for c in candidates[:max_candidates]]
        _record_oracle_hit('oracle_gt_in_returned', [c[2] for c in candidates[:max_candidates]])
        self.metrics['mask_returned_candidates'] += len(result)

        return result

    def compute_trajectory_reward(self, tracking_agent: TrackingAgent) -> Tuple[float, TrajectoryInfo]:
        """计算轨迹级奖励（延迟奖励）"""
        track = tracking_agent.track

        length = track.get_track_length()
        smoothness = track.get_smoothness()
        reward_scale = self.ppo_config.reward_scale

        # 轨迹级奖励 (已缩放)
        reward = (
                length * self.ppo_config.reward_continuation * 0.1 * reward_scale  # 轨迹长度奖励
                + smoothness * self.ppo_config.reward_smooth * reward_scale  # 平滑度奖励
        )

        # 碎片化惩罚
        valid_dets = [d for d in track.detections if not d.is_occluded]
        fragments = 0
        if len(valid_dets) > 1:
            for i in range(1, len(valid_dets)):
                if valid_dets[i].frame - valid_dets[i-1].frame > 1:
                    fragments += 1

        if fragments > 0:
            reward += self.ppo_config.reward_fragment_penalty * fragments * reward_scale

        traj_info = TrajectoryInfo(
            track_id=tracking_agent.track_id,
            gt_track_id=tracking_agent.gt_track_id,
            length=length,
            smoothness=smoothness,
            id_swaps=0,  # 在评估时计算
            fragments=fragments,
            completeness=length / max(1, length),  # 简化计算
            start_time=valid_dets[0].frame if valid_dets else 0,
            end_time=valid_dets[-1].frame if valid_dets else 0
        )

        return reward, traj_info

    def get_frame_count(self) -> int:
        """获取总帧数"""
        return len(self.sorted_frames)

    def _compute_coverage_reward(self, active_agents) -> float:
        """
        计算覆盖率奖励：基于当前帧覆盖的GT目标数量
        这鼓励模型尽可能多地追踪不同的GT目标
        """
        current_covered = set()
        reward_scale = self.ppo_config.reward_scale

        for agent in active_agents:
            if agent.track.get_track_length() > 0:
                gt_id = getattr(agent, 'gt_track_id', None)
                if gt_id is not None:
                    current_covered.add(gt_id)

        # 新覆盖的GT目标
        newly_covered = current_covered - self.covered_gt_tracks

        self.covered_gt_tracks.update(newly_covered)

        # 覆盖率奖励 = 新覆盖GT数量 * 每GT奖励
        if len(newly_covered) > 0:
            coverage_reward = len(newly_covered) * self.reward_config['coverage_reward_per_gt'] * reward_scale
        else:
            coverage_reward = 0.0

        return coverage_reward

    def _compute_new_track_creation_reward(self, agent: TrackingAgent) -> float:
        """
        计算新轨迹创建奖励：
        1. 创建时就给基础奖励（鼓励创建新轨迹）
        2. 首次正确匹配GT时给额外奖励
        """
        reward_scale = self.ppo_config.reward_scale
        gt_id = getattr(agent, 'gt_track_id', None)
        first_detection = agent.track.detections[-1] if agent.track.detections else None

        if first_detection is not None and get_supervision_label(first_detection) == 0:
            return -2.5 * reward_scale

        # Base reward for starting a track.
        base_reward = self.reward_config['new_track_creation_base_reward'] * reward_scale

        # Add the first-match reward for a newly covered GT track.
        gt_bonus = 0.0
        if gt_id is not None and gt_id not in self.covered_gt_tracks:
            self.covered_gt_tracks.add(gt_id)
            gt_bonus = self.reward_config['new_track_gt_match_reward'] * reward_scale

        return base_reward + gt_bonus

    def get_evaluation_metrics(self) -> Dict:
        """获取评估指标"""
        track_lengths = self.metrics['track_lengths']
        smoothness_scores = self.metrics['smoothness_scores']

        return {
            'total_associations': self.metrics['total_associations'],
            'total_tracks_created': self.metrics['total_tracks_created'],
            'total_tracks_completed': len(track_lengths),  # 完成的轨迹数
            'avg_track_length': np.mean(track_lengths) if track_lengths else 0,
            'median_track_length': np.median(track_lengths) if track_lengths else 0,
            'avg_smoothness': np.mean(smoothness_scores) if smoothness_scores else 0,
            'total_false_positives': self.metrics['total_false_positives'],
            'total_false_negatives': self.metrics['total_false_negatives'],
            'id_switches': self.metrics['id_switches'],
            'conflict_total': self.metrics['conflict_total'],
            'conflict_multi': self.metrics['conflict_multi'],
            'guard_applicable': self.metrics['guard_applicable'],
            'guard_overrides': self.metrics['guard_overrides'],
            'mask_queries': self.metrics['mask_queries'],
            'mask_pre_physical_candidates': self.metrics['mask_pre_physical_candidates'],
            'mask_after_physical_candidates': self.metrics['mask_after_physical_candidates'],
            'mask_returned_candidates': self.metrics['mask_returned_candidates'],
            'mask_empty_results': self.metrics['mask_empty_results'],
            'profile_prepare_time': self.metrics['profile_prepare_time'],
            'profile_candidate_time': self.metrics['profile_candidate_time'],
            'profile_policy_time': self.metrics['profile_policy_time'],
            'profile_conflict_time': self.metrics['profile_conflict_time'],
            'profile_reward_time': self.metrics['profile_reward_time'],
            'profile_spawn_time': self.metrics['profile_spawn_time'],
            'profile_cleanup_time': self.metrics['profile_cleanup_time'],
            'profile_batch_policy_frames': self.metrics['profile_batch_policy_frames'],
            'profile_batch_policy_agents': self.metrics['profile_batch_policy_agents'],
            'aux_transition_count': self.metrics['aux_transition_count'],
            'aux_target_count': self.metrics['aux_target_count'],
            'aux_pseudo_target_count': self.metrics['aux_pseudo_target_count'],
            'action_total': self.metrics['action_total'],
            'action_selected_assoc': self.metrics['action_selected_assoc'],
            'action_selected_none': self.metrics['action_selected_none'],
            'action_selected_none_with_candidates': self.metrics['action_selected_none_with_candidates'],
            'action_accepted_assoc': self.metrics['action_accepted_assoc'],
            'action_rejected_by_conflict': self.metrics['action_rejected_by_conflict'],
            'action_fallback_assoc': self.metrics['action_fallback_assoc'],
            'action_fallback_blocked_unconfirmed': self.metrics['action_fallback_blocked_unconfirmed'],
            'action_fallback_blocked_confirmed_guard': self.metrics['action_fallback_blocked_confirmed_guard'],
            'action_fallback_blocked_weak_candidate': self.metrics['action_fallback_blocked_weak_candidate'],
            'eval_confirmed_assoc_guard_blocked': self.metrics['eval_confirmed_assoc_guard_blocked'],
            'eval_switch_pollution_guard_blocked': self.metrics['eval_switch_pollution_guard_blocked'],
            'eval_global_match_edges': self.metrics['eval_global_match_edges'],
            'eval_global_match_assigned': self.metrics['eval_global_match_assigned'],
            'eval_assist_total': self.metrics['eval_assist_total'],
            'eval_assist_from_none': self.metrics['eval_assist_from_none'],
            'eval_assist_to_better': self.metrics['eval_assist_to_better'],
            'guard_override_from_unconfirmed': self.metrics['guard_override_from_unconfirmed'],
            'guard_override_from_short': self.metrics['guard_override_from_short'],
            'oracle_policy_actions': self.metrics['oracle_policy_actions'],
            'oracle_policy_hits': self.metrics['oracle_policy_hits'],
            'oracle_policy_none': self.metrics['oracle_policy_none'],
            'oracle_bypass_hits': self.metrics['oracle_bypass_hits'],
            'oracle_bypass_none': self.metrics['oracle_bypass_none'],
            'oracle_lifecycle_spawned': self.metrics['oracle_lifecycle_spawned'],
            'oracle_spawn_dedup_skipped': self.metrics['oracle_spawn_dedup_skipped'],
            'coverage_frames': self.metrics['coverage_frames'],
            'coverage_gt_detections': self.metrics['coverage_gt_detections'],
            'coverage_gt_with_active_agent': self.metrics['coverage_gt_with_active_agent'],
            'coverage_gt_without_active_agent': self.metrics['coverage_gt_without_active_agent'],
            'coverage_agent_queries': self.metrics['coverage_agent_queries'],
            'coverage_agent_gt_in_candidates': self.metrics['coverage_agent_gt_in_candidates'],
            'coverage_agent_gt_missing_candidates': self.metrics['coverage_agent_gt_missing_candidates'],
            'reward_action_associate': self.metrics['reward_action_associate'],
            'reward_action_new_track_association': self.metrics['reward_action_new_track_association'],
            'reward_action_none': self.metrics['reward_action_none'],
            'reward_action_track_switch': self.metrics['reward_action_track_switch'],
            'reward_action_wrong_association': self.metrics['reward_action_wrong_association'],
            'reward_action_noise_association': self.metrics['reward_action_noise_association'],
            'confirmed_switch_update_blocked': self.metrics['confirmed_switch_update_blocked'],
            'switch_diag_correct': self.metrics['switch_diag_correct'],
            'switch_diag_switch': self.metrics['switch_diag_switch'],
            'switch_diag_correct_low_prob': self.metrics['switch_diag_correct_low_prob'],
            'switch_diag_switch_low_prob': self.metrics['switch_diag_switch_low_prob'],
            'switch_diag_correct_mid_prob': self.metrics['switch_diag_correct_mid_prob'],
            'switch_diag_switch_mid_prob': self.metrics['switch_diag_switch_mid_prob'],
            'switch_diag_correct_high_prob': self.metrics['switch_diag_correct_high_prob'],
            'switch_diag_switch_high_prob': self.metrics['switch_diag_switch_high_prob'],
            'switch_diag_correct_far_pred': self.metrics['switch_diag_correct_far_pred'],
            'switch_diag_switch_far_pred': self.metrics['switch_diag_switch_far_pred'],
            'switch_diag_correct_other_closer': self.metrics['switch_diag_correct_other_closer'],
            'switch_diag_switch_other_closer': self.metrics['switch_diag_switch_other_closer'],
            'switch_diag_correct_rank0': self.metrics['switch_diag_correct_rank0'],
            'switch_diag_switch_rank0': self.metrics['switch_diag_switch_rank0'],
            'switch_diag_correct_confirmed': self.metrics['switch_diag_correct_confirmed'],
            'switch_diag_switch_confirmed': self.metrics['switch_diag_switch_confirmed'],
        }
