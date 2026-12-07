"""Run PPO tracking and compute point and association metrics."""

import os
import sys
import json
import copy
import torch
import numpy as np
import pandas as pd
import logging
from datetime import datetime
from typing import Dict, List, Tuple
from collections import defaultdict
from scipy.spatial import cKDTree

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

from config.config import PPOConfig, TrackingConfig, LoggingConfig
from core.network import SharedPPOAgent
from core.environment import TrackingEnvironment
from core.agent import Detection

logger = logging.getLogger(__name__)


def resolve_output_mode(output_mode: str) -> Tuple[str, bool]:
    """Resolve evaluation output mode.

    Regular modes keep standalone evaluation post-processing.  The train_* modes
    intentionally match train.py validation: standard merge only, no bridge or
    gap-fill post-processing.
    """
    if output_mode in {'all', 'confirmed'}:
        return output_mode, False
    if output_mode == 'train_all':
        return 'all', True
    if output_mode == 'train_confirmed':
        return 'confirmed', True
    raise ValueError(f"Unknown output mode: {output_mode}")


def build_evaluation_ppo_config(args, checkpoint_config: PPOConfig = None) -> PPOConfig:
    """Build evaluation config from checkpoint config plus explicit CLI overrides."""
    ppo_config = copy.deepcopy(checkpoint_config) if checkpoint_config is not None else PPOConfig()
    explicit_overrides = getattr(args, '_explicit_overrides', None)

    def should_apply(name: str) -> bool:
        if explicit_overrides is not None:
            return name in explicit_overrides
        return hasattr(args, name)

    if should_apply('ppo_physics_profile'):
        apply_ppo_physics_profile(ppo_config, args.ppo_physics_profile)
    if should_apply('spawn_profile'):
        apply_spawn_profile(ppo_config, args.spawn_profile)
    if should_apply('reward_mode'):
        ppo_config.reward_mode = args.reward_mode
    if should_apply('candidate_v_mode'):
        ppo_config.candidate_v_mode = args.candidate_v_mode
    if should_apply('candidate_v_value'):
        ppo_config.candidate_v_value = args.candidate_v_value
    if should_apply('max_distance'):
        ppo_config.max_distance = args.max_distance
    if should_apply('candidate_distance_cap'):
        ppo_config.physical_candidate_distance_cap = args.candidate_distance_cap
    if should_apply('candidate_distance_cap_max'):
        ppo_config.physical_candidate_distance_cap_max = args.candidate_distance_cap_max
    if should_apply('post_merge_distance_base'):
        ppo_config.post_merge_distance_base = args.post_merge_distance_base
    if should_apply('aux_pseudo_target_max_distance'):
        ppo_config.aux_pseudo_target_max_distance = args.aux_pseudo_target_max_distance
    if should_apply('spawn_target_active_factor'):
        ppo_config.spawn_target_active_factor = args.spawn_target_active_factor
    if should_apply('spawn_deficit_fill_factor'):
        ppo_config.spawn_deficit_fill_factor = args.spawn_deficit_fill_factor
    if should_apply('spawn_min_confirmed_separation'):
        ppo_config.spawn_min_confirmed_separation = args.spawn_min_confirmed_separation
    if should_apply('unconfirmed_multi_hit_miss_frame_limit'):
        ppo_config.unconfirmed_multi_hit_miss_frame_limit = args.unconfirmed_multi_hit_miss_frame_limit
    if should_apply('unconfirmed_single_hit_miss_frame_limit'):
        ppo_config.unconfirmed_single_hit_miss_frame_limit = args.unconfirmed_single_hit_miss_frame_limit
    if should_apply('confirmed_miss_frame_limit'):
        ppo_config.confirmed_miss_frame_limit = args.confirmed_miss_frame_limit
    return ppo_config


def apply_ppo_physics_profile(ppo_config: PPOConfig, profile: str) -> None:
    """Apply evaluation-time physical priors without changing the network."""
    if profile == 'learned':
        return

    ppo_config.enable_physics_action_mask = True
    ppo_config.enable_eval_physics_assist = True

    if profile == 'strict':
        ppo_config.physical_candidate_distance_cap = 8.8
        ppo_config.physical_candidate_distance_relax_per_miss = 0.55
        ppo_config.physical_candidate_distance_cap_max = 11.0
        ppo_config.post_merge_distance_base = 8.8
        ppo_config.eval_assist_confirmed_distance = 8.8
        ppo_config.eval_assist_unconfirmed_distance = 8.2
        ppo_config.eval_assist_distance_relax_per_miss = 0.55
        ppo_config.eval_assist_score_margin = 0.25
    elif profile == 'balanced':
        ppo_config.physical_candidate_distance_cap = 10.0
        ppo_config.physical_candidate_distance_relax_per_miss = 0.65
        ppo_config.physical_candidate_distance_cap_max = 13.0
        ppo_config.post_merge_distance_base = 10.0
        ppo_config.eval_assist_confirmed_distance = 10.0
        ppo_config.eval_assist_unconfirmed_distance = 9.5
        ppo_config.eval_assist_distance_relax_per_miss = 0.65
        ppo_config.eval_assist_score_margin = 0.30
    elif profile == 'very_strict':
        ppo_config.physical_candidate_distance_cap = 8.0
        ppo_config.physical_candidate_distance_relax_per_miss = 0.45
        ppo_config.physical_candidate_distance_cap_max = 10.0
        ppo_config.post_merge_distance_base = 8.0
        ppo_config.eval_assist_confirmed_distance = 8.0
        ppo_config.eval_assist_unconfirmed_distance = 7.5
        ppo_config.eval_assist_distance_relax_per_miss = 0.45
        ppo_config.eval_assist_score_margin = 0.20
    elif profile == 'recall_guarded':
        # A recall-oriented profile that still keeps the search local.  It is
        # wider than very_strict but far below the original unrestricted gate.
        ppo_config.physical_candidate_distance_cap = 11.0
        ppo_config.physical_candidate_distance_relax_per_miss = 0.75
        ppo_config.physical_candidate_distance_cap_max = 14.5
        ppo_config.post_merge_distance_base = 11.0
        ppo_config.aux_pseudo_target_max_distance = 12.0
        ppo_config.eval_assist_confirmed_distance = 11.0
        ppo_config.eval_assist_unconfirmed_distance = 10.5
        ppo_config.eval_assist_distance_relax_per_miss = 0.75
        ppo_config.eval_assist_score_margin = 0.35
    else:
        raise ValueError(f"Unknown PPO physics profile: {profile}")


def apply_spawn_profile(ppo_config: PPOConfig, profile: str) -> None:
    if profile == 'default':
        return
    if profile == 'relaxed':
        ppo_config.dynamic_spawn_high_conf_factor = 0.60
        ppo_config.dynamic_spawn_hard_cap = 180
        ppo_config.initial_spawn_factor = 1.0
        ppo_config.initial_spawn_hard_cap = 420
    elif profile == 'aggressive':
        ppo_config.dynamic_spawn_high_conf_factor = 1.0
        ppo_config.dynamic_spawn_hard_cap = 320
        ppo_config.initial_spawn_factor = 1.0
        ppo_config.initial_spawn_hard_cap = 520
    else:
        raise ValueError(f"Unknown spawn profile: {profile}")


class PPOMultiObjectTracker:
    """基于PPO的多目标追踪器"""

    def __init__(
            self,
            checkpoint_path: str,
            data_path: str,
            ppo_config: PPOConfig,
            tracking_config: TrackingConfig,
            device: torch.device = None,
            oracle_rollout: bool = False,
            oracle_bypass_candidates: bool = False,
            oracle_lifecycle: bool = False,
            oracle_dedup_spawn: bool = False,
            coverage_diagnostics: bool = False,
            switch_risk_diagnostics: bool = False,
    ):
        self.data_path = data_path
        self.ppo_config = ppo_config
        from core.status_schema import assert_status_checkpoint
        assert_status_checkpoint(checkpoint_path, ppo_config)
        self.tracking_config = tracking_config
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.agent = SharedPPOAgent(ppo_config, self.device)
        self._load_checkpoint(checkpoint_path)
        self.agent.eval_mode()

        self.env = TrackingEnvironment(
            data_path=data_path,
            ppo_config=ppo_config,
            tracking_config=tracking_config,
            device=self.device,
            eval_mode=True
        )
        self.env.oracle_rollout = oracle_rollout
        self.env.oracle_bypass_candidates = oracle_bypass_candidates
        self.env.oracle_lifecycle = oracle_lifecycle
        self.env.oracle_dedup_spawn = oracle_dedup_spawn
        self.env.coverage_diagnostics = coverage_diagnostics
        self.env.switch_risk_diagnostics = switch_risk_diagnostics
        self.last_predictions = {
            'all': {},
            'confirmed': {}
        }

    def _estimate_velocity(self, detections: List[Detection]) -> Tuple[float, float]:
        valid = [d for d in detections if not d.is_occluded]
        if len(valid) < 2:
            return 0.0, 0.0
        d1, d2 = valid[-2], valid[-1]
        dt = max(1, d2.frame - d1.frame)
        return (d2.x - d1.x) / dt, (d2.z - d1.z) / dt

    def _estimate_start_velocity(self, detections: List[Detection]) -> Tuple[float, float]:
        valid = [d for d in detections if not d.is_occluded]
        if len(valid) < 2:
            return 0.0, 0.0
        d1, d2 = valid[0], valid[1]
        dt = max(1, d2.frame - d1.frame)
        return (d2.x - d1.x) / dt, (d2.z - d1.z) / dt

    def _merge_fragmented_tracks(
            self,
            predictions: Dict[int, List[Detection]],
            max_frame_gap: int = 3,
            distance_scale: float = 1.1,
            velocity_scale: float = 1.5
    ) -> Dict[int, List[Detection]]:
        if not predictions:
            return {}

        merge_base = float(getattr(
            self.ppo_config,
            'post_merge_distance_base',
            getattr(self.ppo_config, 'physical_candidate_distance_cap', self.ppo_config.max_distance)
        ))
        merge_distance = merge_base * distance_scale
        merge_velocity_diff = self.ppo_config.max_velocity_diff * velocity_scale

        track_items = []
        for track_id, detections in predictions.items():
            valid = sorted([d for d in detections if not d.is_occluded], key=lambda d: d.frame)
            if not valid:
                continue
            track_items.append({
                'track_id': track_id,
                'detections': valid,
                'start_frame': valid[0].frame,
                'end_frame': valid[-1].frame,
            })

        track_items.sort(key=lambda item: (item['start_frame'], item['track_id']))
        used = set()
        merged_predictions = {}

        for idx, item in enumerate(track_items):
            if idx in used:
                continue

            used.add(idx)
            merged_detections = list(item['detections'])
            merged_track_id = item['track_id']

            while True:
                tail_det = merged_detections[-1]
                vx_tail, vz_tail = self._estimate_velocity(merged_detections)
                best_j = None
                best_score = None

                for j in range(idx + 1, len(track_items)):
                    if j in used:
                        continue
                    candidate = track_items[j]
                    gap = candidate['start_frame'] - tail_det.frame
                    if gap <= 0 or gap > max_frame_gap:
                        continue

                    head_det = candidate['detections'][0]
                    dist = float(np.hypot(head_det.x - tail_det.x, head_det.z - tail_det.z))
                    if dist > merge_distance:
                        continue

                    link_vx = (head_det.x - tail_det.x) / gap
                    link_vz = (head_det.z - tail_det.z) / gap
                    velocity_diff = float(np.hypot(link_vx - vx_tail, link_vz - vz_tail))
                    if velocity_diff > merge_velocity_diff:
                        continue

                    score = dist + 0.5 * velocity_diff + 0.2 * gap
                    if best_score is None or score < best_score:
                        best_score = score
                        best_j = j

                if best_j is None:
                    break

                used.add(best_j)
                merged_detections.extend(track_items[best_j]['detections'])

            merged_predictions[merged_track_id] = merged_detections

        return merged_predictions

    def _merge_all_tracks(self, predictions: Dict[int, List[Detection]], aggressive: bool = False) -> Dict[int, List[Detection]]:
        """Merge for all tracks, optionally with stronger post-processing."""
        first_pass = self._merge_fragmented_tracks(
            predictions,
            max_frame_gap=3,
            distance_scale=1.1,
            velocity_scale=1.5
        )
        if not aggressive:
            return first_pass
        second_pass = self._merge_fragmented_tracks(
            first_pass,
            max_frame_gap=4,
            distance_scale=1.25,
            velocity_scale=1.8
        )
        return second_pass

    def _merge_confirmed_tracks(self, predictions: Dict[int, List[Detection]], aggressive: bool = False) -> Dict[int, List[Detection]]:
        """Apply a slightly stronger merge only to confirmed output tracks.

        This is intentionally evaluation-only post-processing to reduce ID
        fragmentation without perturbing training behaviour.
        """
        first_pass = self._merge_fragmented_tracks(
            predictions,
            max_frame_gap=3,
            distance_scale=1.1,
            velocity_scale=1.5
        )
        second_pass = self._merge_fragmented_tracks(
            first_pass,
            max_frame_gap=4,
            distance_scale=1.2,
            velocity_scale=1.7
        )
        if not aggressive:
            return second_pass
        third_pass = self._merge_fragmented_tracks(
            second_pass,
            max_frame_gap=5,
            distance_scale=1.3,
            velocity_scale=2.0
        )
        return third_pass

    def _bridge_high_confidence_tracklets(
            self,
            predictions: Dict[int, List[Detection]],
            profile: str = 'none'
    ) -> Tuple[Dict[int, List[Detection]], Dict[str, int]]:
        """Bridge only highly consistent track fragments.

        This is stricter than the generic merge step: it requires both fragments
        to be long enough, close in time, locally smooth, and clearly better than
        competing bridge candidates.  The goal is to recover association recall
        without turning the post-process into a Hungarian-style global linker.
        """
        metrics = {
            'bridge_attempts': 0,
            'bridge_merged': 0,
            'bridge_skipped_ambiguous': 0,
            'bridge_skipped_gate': 0,
        }
        if profile == 'none' or not predictions:
            return predictions, metrics
        if profile not in {'high_conf', 'moderate'}:
            raise ValueError(f"Unknown bridge profile: {profile}")

        merge_base = float(getattr(
            self.ppo_config,
            'post_merge_distance_base',
            getattr(self.ppo_config, 'physical_candidate_distance_cap', 0.55)
        ))
        if profile == 'high_conf':
            max_frame_gap = 5
            min_track_len = 5
            max_link_speed = merge_base * 1.15
            max_total_dist = merge_base * 3.2
            max_velocity_change = merge_base * 0.95
            min_direction_cos = 0.20
            ambiguity_margin = 0.08
        else:
            # Moderate bridge: still local and motion-consistent, but less
            # brittle than high_conf so it can recover more fragmented tracks.
            max_frame_gap = 6
            min_track_len = 4
            max_link_speed = merge_base * 1.45
            max_total_dist = merge_base * 4.2
            max_velocity_change = merge_base * 1.35
            min_direction_cos = 0.05
            ambiguity_margin = 0.05

        track_items = []
        for track_id, detections in predictions.items():
            valid = sorted([det for det in detections if not det.is_occluded], key=lambda det: det.frame)
            if len(valid) < min_track_len:
                continue
            track_items.append({
                'track_id': track_id,
                'detections': valid,
                'start_frame': valid[0].frame,
                'end_frame': valid[-1].frame,
            })

        if not track_items:
            return predictions, metrics

        track_items.sort(key=lambda item: (item['start_frame'], item['track_id']))
        used = set()
        bridged = {}

        for idx, item in enumerate(track_items):
            if idx in used:
                continue

            used.add(idx)
            merged_track_id = item['track_id']
            merged_detections = list(item['detections'])

            while True:
                tail_det = merged_detections[-1]
                tail_vx, tail_vz = self._estimate_velocity(merged_detections)
                tail_speed = float(np.hypot(tail_vx, tail_vz))
                viable = []

                for j, candidate in enumerate(track_items):
                    if j in used:
                        continue
                    gap = candidate['start_frame'] - tail_det.frame
                    if gap <= 0 or gap > max_frame_gap:
                        continue

                    metrics['bridge_attempts'] += 1
                    head_det = candidate['detections'][0]
                    dx = head_det.x - tail_det.x
                    dz = head_det.z - tail_det.z
                    dist = float(np.hypot(dx, dz))
                    allowed_dist = min(max_total_dist, max_link_speed * gap)
                    if dist > allowed_dist:
                        metrics['bridge_skipped_gate'] += 1
                        continue

                    link_vx = dx / gap
                    link_vz = dz / gap
                    link_speed = float(np.hypot(link_vx, link_vz))
                    if link_speed > max_link_speed:
                        metrics['bridge_skipped_gate'] += 1
                        continue

                    head_vx, head_vz = self._estimate_start_velocity(candidate['detections'])
                    head_speed = float(np.hypot(head_vx, head_vz))
                    tail_dv = float(np.hypot(link_vx - tail_vx, link_vz - tail_vz))
                    head_dv = float(np.hypot(link_vx - head_vx, link_vz - head_vz))
                    if tail_speed > 1e-6 and tail_dv > max_velocity_change:
                        metrics['bridge_skipped_gate'] += 1
                        continue
                    if head_speed > 1e-6 and head_dv > max_velocity_change:
                        metrics['bridge_skipped_gate'] += 1
                        continue

                    if tail_speed > 1e-6 and link_speed > 1e-6:
                        tail_cos = (tail_vx * link_vx + tail_vz * link_vz) / (tail_speed * link_speed)
                        if tail_cos < min_direction_cos:
                            metrics['bridge_skipped_gate'] += 1
                            continue
                    if head_speed > 1e-6 and link_speed > 1e-6:
                        head_cos = (head_vx * link_vx + head_vz * link_vz) / (head_speed * link_speed)
                        if head_cos < min_direction_cos:
                            metrics['bridge_skipped_gate'] += 1
                            continue

                    continuity_bonus = 0.02 * np.sqrt(min(len(merged_detections), len(candidate['detections'])))
                    score = dist + 0.45 * tail_dv + 0.45 * head_dv + 0.10 * gap - continuity_bonus
                    viable.append((score, j))

                if not viable:
                    break

                viable.sort(key=lambda item_score: item_score[0])
                if len(viable) > 1 and viable[1][0] - viable[0][0] < ambiguity_margin:
                    metrics['bridge_skipped_ambiguous'] += 1
                    break

                _, best_j = viable[0]
                used.add(best_j)
                merged_detections.extend(track_items[best_j]['detections'])
                merged_detections.sort(key=lambda det: det.frame)
                metrics['bridge_merged'] += 1

            bridged[merged_track_id] = merged_detections

        for track_id, detections in predictions.items():
            if track_id not in bridged:
                bridged[track_id] = sorted([det for det in detections if not det.is_occluded], key=lambda det: det.frame)

        return bridged, metrics

    def _load_checkpoint(self, path: str):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        from core.status_schema import assert_status_payload
        assert_status_payload(checkpoint, self.ppo_config)
        self.agent.network.load_state_dict(checkpoint['agent_state_dict'], strict=True)
        logger.info(f"Loaded checkpoint from {path}")

    def _recover_confirmed_track_gaps(
            self,
            predictions: Dict[int, List[Detection]],
            profile: str = 'none'
    ) -> Tuple[Dict[int, List[Detection]], Dict[str, int]]:
        """Conservative gap filling for PPO-selected tracks.

        This is intentionally local post-processing: it only fills short gaps
        inside already selected tracks, using physical consistency with the
        track endpoints. It does not run a global assignment baseline.
        """
        metrics = {
            'gap_fill_attempts': 0,
            'gap_fill_added': 0,
            'gap_fill_skipped_used': 0,
            'gap_fill_skipped_gate': 0,
        }
        if profile == 'none' or not predictions:
            return predictions, metrics
        if profile not in {'conservative', 'guarded'}:
            raise ValueError(f"Unknown gap fill profile: {profile}")

        if profile == 'conservative':
            max_gap = 2
            min_track_len = 5
            max_interp_dist = 0.65
            max_step_dist = 0.85
            max_velocity_change = 0.55
            min_other_track_margin = 0.10
        else:
            max_gap = 3
            min_track_len = 4
            max_interp_dist = 0.78
            max_step_dist = 0.92
            max_velocity_change = 0.70
            min_other_track_margin = 0.08

        recovered = {
            track_id: sorted([det for det in detections if not det.is_occluded], key=lambda det: det.frame)
            for track_id, detections in predictions.items()
        }

        used_detection_ids = set()
        for detections in recovered.values():
            for det in detections:
                used_detection_ids.add(id(det))

        for track_id, detections in list(recovered.items()):
            if len(detections) < min_track_len:
                continue

            additions = []
            existing_frames = {det.frame for det in detections}
            ordered = sorted(detections, key=lambda det: det.frame)

            for left, right in zip(ordered, ordered[1:]):
                frame_gap = right.frame - left.frame
                if frame_gap <= 1 or frame_gap > max_gap:
                    continue

                for missing_frame in range(left.frame + 1, right.frame):
                    if missing_frame in existing_frames:
                        continue
                    frame_candidates = self.env.frame_detections.get(missing_frame, [])
                    if not frame_candidates:
                        continue

                    metrics['gap_fill_attempts'] += 1
                    ratio = (missing_frame - left.frame) / frame_gap
                    expected_x = left.x + (right.x - left.x) * ratio
                    expected_z = left.z + (right.z - left.z) * ratio
                    expected_vx = (right.x - left.x) / frame_gap
                    expected_vz = (right.z - left.z) / frame_gap

                    best_det = None
                    best_score = None
                    best_was_used = False

                    for candidate in frame_candidates:
                        if candidate.is_occluded:
                            continue
                        if id(candidate) in used_detection_ids:
                            best_was_used = True
                            continue

                        interp_dist = float(np.hypot(candidate.x - expected_x, candidate.z - expected_z))
                        left_dt = max(1, missing_frame - left.frame)
                        right_dt = max(1, right.frame - missing_frame)
                        left_dist = float(np.hypot(candidate.x - left.x, candidate.z - left.z))
                        right_dist = float(np.hypot(candidate.x - right.x, candidate.z - right.z))

                        if interp_dist > max_interp_dist:
                            continue
                        if left_dist > max_step_dist * left_dt or right_dist > max_step_dist * right_dt:
                            continue

                        left_vx = (candidate.x - left.x) / left_dt
                        left_vz = (candidate.z - left.z) / left_dt
                        right_vx = (right.x - candidate.x) / right_dt
                        right_vz = (right.z - candidate.z) / right_dt
                        left_dv = float(np.hypot(left_vx - expected_vx, left_vz - expected_vz))
                        right_dv = float(np.hypot(right_vx - expected_vx, right_vz - expected_vz))
                        if max(left_dv, right_dv) > max_velocity_change:
                            continue

                        candidate_is_closer_to_other = False
                        for other_track_id, other_detections in recovered.items():
                            if other_track_id == track_id:
                                continue
                            for other_det in other_detections:
                                if other_det.frame != missing_frame:
                                    continue
                                other_dist = float(np.hypot(candidate.x - other_det.x, candidate.z - other_det.z))
                                if other_dist + min_other_track_margin < interp_dist:
                                    candidate_is_closer_to_other = True
                                    break
                            if candidate_is_closer_to_other:
                                break
                        if candidate_is_closer_to_other:
                            continue

                        amplitude = float(np.clip(getattr(candidate, 'a', 0.0), 0.0, 1.0))
                        score = (
                            interp_dist
                            + 0.15 * (left_dist / left_dt + right_dist / right_dt)
                            + 0.35 * (left_dv + right_dv)
                            - 0.03 * amplitude
                        )
                        if best_score is None or score < best_score:
                            best_score = score
                            best_det = candidate

                    if best_det is None:
                        if best_was_used:
                            metrics['gap_fill_skipped_used'] += 1
                        else:
                            metrics['gap_fill_skipped_gate'] += 1
                        continue

                    additions.append(best_det)
                    existing_frames.add(missing_frame)
                    used_detection_ids.add(id(best_det))
                    metrics['gap_fill_added'] += 1

            if additions:
                recovered[track_id] = sorted(detections + additions, key=lambda det: det.frame)

        return recovered, metrics

    def track(
            self,
            save_path: str = None,
            output_mode: str = 'all',
            merge_profile: str = 'standard',
            gap_fill_profile: str = 'none',
            bridge_profile: str = 'none'
    ) -> Dict[int, List[Detection]]:
        """
        执行追踪

        Args:
            save_path: 保存预测轨迹的路径

        Returns:
            预测轨迹字典 {track_id: [Detection列表]}
        """
        logger.info("Starting tracking...")
        state = self.env.reset(frame_idx=0)
        logger.info(f"Environment reset, frame={state.frame}, detections={len(state.frame_detections)}")

        frame = 0
        done = False

        while not done:
            next_state, reward, done, info = self.env.step(self.agent)
            frame += 1
            if frame % 100 == 0:
                logger.info(f"Processing frame {frame}")

        # 收集预测轨迹 - 获取所有创建过的agent，而不只是活跃的
        predictions = {}
        all_predictions = {}
        all_agents = self.env.agent_manager.get_all_created_agents()

        for tracking_agent in all_agents:
            detections = [d for d in tracking_agent.track.detections if not d.is_occluded]
            if detections:
                all_predictions[tracking_agent.track_id] = detections

            if not tracking_agent.track.confirmed:
                continue
            if len(detections) >= 2:
                predictions[tracking_agent.track_id] = detections

        base_output_mode, train_validation_mode = resolve_output_mode(output_mode)
        aggressive_merge = (merge_profile == 'aggressive') and not train_validation_mode
        merged_all_predictions = self._merge_all_tracks(all_predictions, aggressive=aggressive_merge)
        merged_predictions = self._merge_confirmed_tracks(predictions, aggressive=aggressive_merge)

        selected_predictions = merged_predictions if base_output_mode == 'confirmed' else merged_all_predictions
        if train_validation_mode:
            bridge_metrics = {
                'bridge_attempts': 0,
                'bridge_merged': 0,
                'bridge_skipped_ambiguous': 0,
                'bridge_skipped_gate': 0,
            }
            gap_fill_metrics = {
                'gap_fill_attempts': 0,
                'gap_fill_added': 0,
                'gap_fill_skipped_used': 0,
                'gap_fill_skipped_gate': 0,
            }
            logger.info(
                "Train-validation output mode enabled: using standard merged %s tracks with no bridge/gap-fill post-processing",
                base_output_mode,
            )
        else:
            selected_predictions, bridge_metrics = self._bridge_high_confidence_tracklets(
                selected_predictions,
                profile=bridge_profile
            )
            selected_predictions, gap_fill_metrics = self._recover_confirmed_track_gaps(
                selected_predictions,
                profile=gap_fill_profile
            )
        logger.info(f"Predicted tracks (all merged): {len(merged_all_predictions)}")
        logger.info(f"Predicted tracks (confirmed merged): {len(merged_predictions)}")
        logger.info(f"Predicted tracks (selected output): {len(selected_predictions)}")
        if bridge_profile != 'none':
            logger.info(
                "[BridgeDiag] profile=%s, attempts=%d, merged=%d, skipped_ambiguous=%d, skipped_gate=%d",
                bridge_profile,
                int(bridge_metrics.get('bridge_attempts', 0)),
                int(bridge_metrics.get('bridge_merged', 0)),
                int(bridge_metrics.get('bridge_skipped_ambiguous', 0)),
                int(bridge_metrics.get('bridge_skipped_gate', 0)),
            )
        if gap_fill_profile != 'none':
            logger.info(
                "[GapFillDiag] profile=%s, attempts=%d, added=%d, skipped_used=%d, skipped_gate=%d",
                gap_fill_profile,
                int(gap_fill_metrics.get('gap_fill_attempts', 0)),
                int(gap_fill_metrics.get('gap_fill_added', 0)),
                int(gap_fill_metrics.get('gap_fill_skipped_used', 0)),
                int(gap_fill_metrics.get('gap_fill_skipped_gate', 0)),
            )
        env_metrics = self.env.get_evaluation_metrics()
        conflict_total = int(env_metrics.get('conflict_total', 0))
        conflict_multi = int(env_metrics.get('conflict_multi', 0))
        guard_applicable = int(env_metrics.get('guard_applicable', 0))
        guard_overrides = int(env_metrics.get('guard_overrides', 0))
        if conflict_total > 0:
            logger.info(
                "[ConflictDiag] total=%d, multi=%d, guard_applicable=%d, guard_overrides=%d, override_rate=%.4f",
                conflict_total,
                conflict_multi,
                guard_applicable,
                guard_overrides,
                guard_overrides / max(1, guard_applicable),
            )
            logger.info(
                "[ConflictSourceDiag] override_from_unconfirmed=%d, override_from_short=%d",
                int(env_metrics.get('guard_override_from_unconfirmed', 0)),
                int(env_metrics.get('guard_override_from_short', 0)),
            )
        mask_queries = int(env_metrics.get('mask_queries', 0))
        if mask_queries > 0:
            pre_physical = int(env_metrics.get('mask_pre_physical_candidates', 0))
            after_physical = int(env_metrics.get('mask_after_physical_candidates', 0))
            returned = int(env_metrics.get('mask_returned_candidates', 0))
            empty_results = int(env_metrics.get('mask_empty_results', 0))
            logger.info(
                "[MaskDiag] queries=%d, avg_pre=%.2f, avg_after_physical=%.2f, avg_returned=%.2f, physical_filter_rate=%.4f, empty_rate=%.4f",
                mask_queries,
                pre_physical / max(1, mask_queries),
                after_physical / max(1, mask_queries),
                returned / max(1, mask_queries),
                1.0 - after_physical / max(1, pre_physical),
                empty_results / max(1, mask_queries),
            )
        oracle_queries = int(env_metrics.get('oracle_candidate_queries', 0))
        if oracle_queries > 0:
            logger.info(
                "[OracleDiag] queries=%d, search=%.4f, physical=%.4f, pred_gate=%.4f, reassoc_guard=%.4f, returned=%.4f",
                oracle_queries,
                int(env_metrics.get('oracle_gt_in_search', 0)) / max(1, oracle_queries),
                int(env_metrics.get('oracle_gt_after_physical', 0)) / max(1, oracle_queries),
                int(env_metrics.get('oracle_gt_after_pred_gate', 0)) / max(1, oracle_queries),
                int(env_metrics.get('oracle_gt_after_reassoc_guard', 0)) / max(1, oracle_queries),
                int(env_metrics.get('oracle_gt_in_returned', 0)) / max(1, oracle_queries),
            )
        action_total = int(env_metrics.get('action_total', 0))
        if action_total > 0:
            logger.info(
                "[ActionDiag] total=%d, selected_assoc=%d, selected_none=%d, none_with_candidates=%d, accepted_assoc=%d, rejected_by_conflict=%d, fallback_assoc=%d",
                action_total,
                int(env_metrics.get('action_selected_assoc', 0)),
                int(env_metrics.get('action_selected_none', 0)),
                int(env_metrics.get('action_selected_none_with_candidates', 0)),
                int(env_metrics.get('action_accepted_assoc', 0)),
                int(env_metrics.get('action_rejected_by_conflict', 0)),
                int(env_metrics.get('action_fallback_assoc', 0)),
            )
            logger.info(
                "[FallbackBlockDiag] unconfirmed=%d, confirmed_guard=%d, weak_candidate=%d, eval_confirmed_assoc_guard=%d, eval_switch_pollution_guard=%d",
                int(env_metrics.get('action_fallback_blocked_unconfirmed', 0)),
                int(env_metrics.get('action_fallback_blocked_confirmed_guard', 0)),
                int(env_metrics.get('action_fallback_blocked_weak_candidate', 0)),
                int(env_metrics.get('eval_confirmed_assoc_guard_blocked', 0)),
                int(env_metrics.get('eval_switch_pollution_guard_blocked', 0)),
            )
            logger.info(
                "[GlobalMatchDiag] edges=%d, assigned=%d",
                int(env_metrics.get('eval_global_match_edges', 0)),
                int(env_metrics.get('eval_global_match_assigned', 0)),
            )
            logger.info(
                "[RewardActionDiag] correct=%d, new=%d, none=%d, switch=%d, wrong=%d, noise=%d",
                int(env_metrics.get('reward_action_associate', 0)),
                int(env_metrics.get('reward_action_new_track_association', 0)),
                int(env_metrics.get('reward_action_none', 0)),
                int(env_metrics.get('reward_action_track_switch', 0)),
                int(env_metrics.get('reward_action_wrong_association', 0)),
                int(env_metrics.get('reward_action_noise_association', 0)),
            )
            oracle_policy_actions = int(env_metrics.get('oracle_policy_actions', 0))
            if oracle_policy_actions > 0:
                bypass_hits = int(env_metrics.get('oracle_bypass_hits', 0))
                bypass_none = int(env_metrics.get('oracle_bypass_none', 0))
                logger.info(
                    "[OraclePolicyDiag] actions=%d, hits=%d, none=%d, hit_rate=%.4f, bypass_hits=%d, bypass_none=%d, lifecycle_spawned=%d, dedup_spawn_skipped=%d",
                    oracle_policy_actions,
                    int(env_metrics.get('oracle_policy_hits', 0)),
                    int(env_metrics.get('oracle_policy_none', 0)),
                    int(env_metrics.get('oracle_policy_hits', 0)) / max(1, oracle_policy_actions),
                    bypass_hits,
                    bypass_none,
                    int(env_metrics.get('oracle_lifecycle_spawned', 0)),
                    int(env_metrics.get('oracle_spawn_dedup_skipped', 0)),
                )
            coverage_frames = int(env_metrics.get('coverage_frames', 0))
            if coverage_frames > 0:
                total_gt = int(env_metrics.get('coverage_gt_detections', 0))
                active_covered = int(env_metrics.get('coverage_gt_with_active_agent', 0))
                without_agent = int(env_metrics.get('coverage_gt_without_active_agent', 0))
                candidate_queries = int(env_metrics.get('coverage_agent_queries', 0))
                candidate_hits = int(env_metrics.get('coverage_agent_gt_in_candidates', 0))
                candidate_missing = int(env_metrics.get('coverage_agent_gt_missing_candidates', 0))
                logger.info(
                    "[CoverageDiag] frames=%d, gt=%d, gt_with_agent=%d, gt_without_agent=%d, agent_coverage=%.4f",
                    coverage_frames,
                    total_gt,
                    active_covered,
                    without_agent,
                    active_covered / max(1, total_gt),
                )
                logger.info(
                    "[CandidateCoverageDiag] agent_queries=%d, gt_in_candidates=%d, gt_missing_candidates=%d, candidate_hit_rate=%.4f",
                    candidate_queries,
                    candidate_hits,
                    candidate_missing,
                    candidate_hits / max(1, candidate_queries),
                )
            eval_assist_total = int(env_metrics.get('eval_assist_total', 0))
            if eval_assist_total > 0:
                logger.info(
                    "[EvalAssistDiag] total=%d, from_none=%d, to_better=%d",
                    eval_assist_total,
                    int(env_metrics.get('eval_assist_from_none', 0)),
                    int(env_metrics.get('eval_assist_to_better', 0)),
                )
        aux_transitions = int(env_metrics.get('aux_transition_count', 0))
        if aux_transitions > 0:
            logger.info(
                "[AuxDiag] transitions=%d, targets=%d, pseudo_targets=%d, target_rate=%.4f",
                aux_transitions,
                int(env_metrics.get('aux_target_count', 0)),
                int(env_metrics.get('aux_pseudo_target_count', 0)),
                int(env_metrics.get('aux_target_count', 0)) / max(1, aux_transitions),
            )
        correct_diag = int(env_metrics.get('switch_diag_correct', 0))
        switch_diag = int(env_metrics.get('switch_diag_switch', 0))
        if correct_diag or switch_diag:
            logger.info(
                "[SwitchRiskDiagCorrect] total=%d, low_prob=%d, mid_prob=%d, high_prob=%d, far_pred=%d, other_closer=%d, rank0=%d, confirmed=%d",
                correct_diag,
                int(env_metrics.get('switch_diag_correct_low_prob', 0)),
                int(env_metrics.get('switch_diag_correct_mid_prob', 0)),
                int(env_metrics.get('switch_diag_correct_high_prob', 0)),
                int(env_metrics.get('switch_diag_correct_far_pred', 0)),
                int(env_metrics.get('switch_diag_correct_other_closer', 0)),
                int(env_metrics.get('switch_diag_correct_rank0', 0)),
                int(env_metrics.get('switch_diag_correct_confirmed', 0)),
            )
            logger.info(
                "[SwitchRiskDiagSwitch] total=%d, low_prob=%d, mid_prob=%d, high_prob=%d, far_pred=%d, other_closer=%d, rank0=%d, confirmed=%d",
                switch_diag,
                int(env_metrics.get('switch_diag_switch_low_prob', 0)),
                int(env_metrics.get('switch_diag_switch_mid_prob', 0)),
                int(env_metrics.get('switch_diag_switch_high_prob', 0)),
                int(env_metrics.get('switch_diag_switch_far_pred', 0)),
                int(env_metrics.get('switch_diag_switch_other_closer', 0)),
                int(env_metrics.get('switch_diag_switch_rank0', 0)),
                int(env_metrics.get('switch_diag_switch_confirmed', 0)),
            )
        self.last_predictions = {
            'all': merged_all_predictions,
            'confirmed': merged_predictions
        }

        if save_path:
            self._save_predictions(selected_predictions, save_path)

        return selected_predictions

    def _save_predictions(self, predictions: Dict[int, List[Detection]], save_path: str):
        """保存预测轨迹"""
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        with open(save_path, 'w') as f:
            f.write('pred_id,frame,x,z,v,pha,w,a,label\n')
            for pred_id, detections in predictions.items():
                for det in detections:
                    f.write(f"{pred_id},{det.frame},{det.x},{det.z},{det.v},{det.pha},{det.w},{det.a},{det.label}\n")

        logger.info(f"Predictions saved to {save_path}")


def evaluate_tracking(
        ground_truth_path: str,
        predictions: Dict[int, List[Detection]],
        threshold: float = 2.0
) -> Dict:
    """
    评估追踪性能

    Args:
        ground_truth_path: 真实标签路径
        predictions: 预测轨迹
        threshold: 匹配阈值

    Returns:
        评估指标
    """
    # 加载真实标签 (列索引: 0=track_id, 1=frame, 2=x, 3=z, 8=label)
    gt_data = pd.read_csv(ground_truth_path, header=None)
    gt_by_frame = defaultdict(list)

    for _, row in gt_data.iterrows():
        if row[8] == 1:  # label = 1 表示有效检测
            frame_id = int(row[0])  # frame
            track_id = int(row[1])  # track_id
            x, z = float(row[2]), float(row[3])
            gt_by_frame[frame_id].append((track_id, x, z))

    # 构建预测索引。保留所有非遮挡预测点，这样由噪声点生成的轨迹会被计为 FP。
    pred_by_frame = defaultdict(list)
    for pred_id, detections in predictions.items():
        for det in detections:
            if not det.is_occluded:
                pred_by_frame[det.frame].append((pred_id, det.x, det.z))

    total_TP, total_FP, total_FN = 0, 0, 0
    id_switches = 0
    last_match_for_gt = {}
    total_distance = 0.0
    matched_count = 0

    frames_all = sorted(set(list(gt_by_frame.keys()) + list(pred_by_frame.keys())))

    for frame in frames_all:
        gt_list = gt_by_frame.get(frame, [])
        pred_list = pred_by_frame.get(frame, [])

        if not gt_list and not pred_list:
            continue

        if gt_list and pred_list:
            gt_positions = np.array([[gt[1], gt[2]] for gt in gt_list])
            pred_positions = np.array([[pd[1], pd[2]] for pd in pred_list])

            tree = cKDTree(pred_positions)
            used_cols = set()

            for i, gt_pos in enumerate(gt_positions):
                dist, j = tree.query(gt_pos, k=1)
                if dist <= threshold and j not in used_cols:
                    used_cols.add(j)
                    total_TP += 1
                    total_distance += dist
                    matched_count += 1

                    gt_id = gt_list[i][0]
                    pred_id = pred_list[j][0]

                    prev = last_match_for_gt.get(gt_id)
                    if prev is not None and prev != pred_id:
                        id_switches += 1
                    last_match_for_gt[gt_id] = pred_id
                else:
                    total_FN += 1

            total_FP += len(pred_list) - len(used_cols)
        else:
            total_FN += len(gt_list)
            total_FP += len(pred_list)

    precision = total_TP / (total_TP + total_FP) if (total_TP + total_FP) > 0 else 0
    recall = total_TP / (total_TP + total_FN) if (total_TP + total_FN) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    MOTP = total_distance / matched_count if matched_count > 0 else 0
    MOTA = 1.0 - (total_FN + total_FP + id_switches) / max(1, total_TP + total_FN)
    return {
        'MOTA': MOTA,
        'MOTP': MOTP,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'TP': total_TP,
        'FP': total_FP,
        'FN': total_FN,
        'id_switches': id_switches
    }


def compute_pairwise_tracking_metrics(
        ground_truth_path: str,
        predictions: Dict[int, List[Detection]],
        threshold: float = 2.0
) -> Dict:
    """Paper-style consecutive-frame pair metrics for tracking quality.

    Point-level precision/recall only checks whether predicted points fall near
    GT points. These pair metrics evaluate whether links between consecutive
    frames preserve the same GT identity, which directly penalizes ID switches.
    """
    gt_data = pd.read_csv(ground_truth_path, header=None)
    gt_by_frame = defaultdict(list)
    gt_tracks = defaultdict(list)

    for _, row in gt_data.iterrows():
        if int(row[8]) != 1:
            continue
        frame_id = int(row[0])
        track_id = int(row[1])
        gt_by_frame[frame_id].append({
            'track_id': track_id,
            'x': float(row[2]),
            'z': float(row[3]),
        })
        gt_tracks[track_id].append(frame_id)

    pred_by_frame = defaultdict(list)
    pred_tracks = defaultdict(list)
    obs_id = 0
    for pred_id, detections in predictions.items():
        for det in sorted(detections, key=lambda item: item.frame):
            if det.is_occluded:
                continue
            item = {
                'obs_id': obs_id,
                'pred_id': pred_id,
                'frame': det.frame,
                'x': det.x,
                'z': det.z,
            }
            pred_by_frame[det.frame].append(item)
            pred_tracks[pred_id].append(item)
            obs_id += 1

    pred_obs_to_gt = {}
    frames_all = sorted(set(gt_by_frame.keys()) | set(pred_by_frame.keys()))
    for frame in frames_all:
        gt_list = gt_by_frame.get(frame, [])
        pred_list = pred_by_frame.get(frame, [])
        if not gt_list or not pred_list:
            continue

        gt_positions = np.array([[gt['x'], gt['z']] for gt in gt_list])
        pred_positions = np.array([[pred['x'], pred['z']] for pred in pred_list])
        tree = cKDTree(pred_positions)
        used_pred = set()

        for i, gt_pos in enumerate(gt_positions):
            dist, pred_idx = tree.query(gt_pos, k=1)
            if dist <= threshold and pred_idx not in used_pred:
                used_pred.add(pred_idx)
                pred_obs_to_gt[pred_list[pred_idx]['obs_id']] = gt_list[i]['track_id']

    gt_pair_set = set()
    for gt_id, frames in gt_tracks.items():
        unique_frames = sorted(set(frames))
        for left_frame, right_frame in zip(unique_frames, unique_frames[1:]):
            if right_frame == left_frame + 1:
                gt_pair_set.add((gt_id, left_frame, right_frame))

    recovered_gt_pairs = set()
    pair_tp = 0
    pair_fp = 0
    pred_pair_count = 0

    for pred_id, obs_list in pred_tracks.items():
        obs_list = sorted(obs_list, key=lambda item: item['frame'])
        for left, right in zip(obs_list, obs_list[1:]):
            if right['frame'] != left['frame'] + 1:
                continue

            pred_pair_count += 1
            left_gt = pred_obs_to_gt.get(left['obs_id'])
            right_gt = pred_obs_to_gt.get(right['obs_id'])
            gt_pair = (left_gt, left['frame'], right['frame'])

            if (
                left_gt is not None
                and left_gt == right_gt
                and gt_pair in gt_pair_set
                and gt_pair not in recovered_gt_pairs
            ):
                pair_tp += 1
                recovered_gt_pairs.add(gt_pair)
            else:
                pair_fp += 1

    pair_fn = max(0, len(gt_pair_set) - len(recovered_gt_pairs))
    pair_precision = pair_tp / (pair_tp + pair_fp) if (pair_tp + pair_fp) else 0.0
    pair_recall = pair_tp / (pair_tp + pair_fn) if (pair_tp + pair_fn) else 0.0
    pair_f1 = (
        2 * pair_precision * pair_recall / (pair_precision + pair_recall)
        if (pair_precision + pair_recall) else 0.0
    )
    pair_jaccard = (
        pair_tp / (pair_tp + pair_fp + pair_fn)
        if (pair_tp + pair_fp + pair_fn) else 0.0
    )
    signed_pair_jmap = (
        (pair_tp - pair_fp - pair_fn) / (pair_tp + pair_fp + pair_fn)
        if (pair_tp + pair_fp + pair_fn) else 0.0
    )

    return {
        'pair_precision': pair_precision,
        'pair_recall': pair_recall,
        'pair_f1': pair_f1,
        'pair_jaccard': pair_jaccard,
        'jmap': pair_jaccard,
        'signed_jmap': signed_pair_jmap,
        'pair_TP': pair_tp,
        'pair_FP': pair_fp,
        'pair_FN': pair_fn,
        'pred_pairs': pred_pair_count,
        'gt_pairs': len(gt_pair_set),
    }


def parse_args(argv=None):
    """Parse evaluation command-line arguments."""
    import argparse

    parser = argparse.ArgumentParser(description='PPO Tracking Evaluation')
    suppress = argparse.SUPPRESS
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--data', type=str, default='data/frontend_sim/test_tracks.csv',
                        help='Path to test data')
    parser.add_argument('--ground-truth', type=str, default=None,
                        help='Path to ground truth labels (for evaluation)')
    parser.add_argument('--output', type=str, default='ppo_predictions.csv',
                        help='Output file for predictions')
    parser.add_argument('--device', type=str, default=None, help='Device to use')
    parser.add_argument('--exclude-noise', action='store_true',
                        help='Ignore label=0 detections and reproduce the old association-only setup')
    parser.add_argument('--observation-truth-mode', type=str,
                        choices=['label_blind', 'legacy_truth_aware'],
                        default='label_blind',
                        help='Hide or expose CSV GT fields to the runtime policy')
    parser.add_argument('--output-mode', type=str,
                        choices=['all', 'confirmed', 'train_all', 'train_confirmed'],
                        default='all',
                        help='Which merged track set to save/evaluate; train_* matches train.py validation and disables bridge/gap-fill post-processing')
    parser.add_argument('--merge-profile', type=str, choices=['standard', 'aggressive'], default='standard',
                        help='Post-merge strength for reducing fragmented IDs during evaluation')
    parser.add_argument('--ppo-physics-profile', type=str, choices=['learned', 'strict', 'balanced', 'very_strict', 'recall_guarded'],
                        default='learned',
                        help='Evaluation-time physical prior profile for PPO action masking/assist')
    parser.add_argument('--reward-mode', type=str, choices=['supervised', 'physics', 'hybrid'],
                        default='supervised',
                        help='Reward accounting mode for rollout diagnostics')
    parser.add_argument('--gap-fill-profile', type=str, choices=['none', 'conservative', 'guarded'], default='none',
                        help='Conservative local gap filling for PPO-selected tracks')
    parser.add_argument('--bridge-profile', type=str, choices=['none', 'high_conf', 'moderate'], default='none',
                        help='Strict high-confidence tracklet bridging for PPO-selected tracks')
    parser.add_argument('--spawn-profile', type=str, choices=['default', 'relaxed', 'aggressive'], default='default',
                        help='Track creation profile for coverage/oracle diagnostics')
    parser.add_argument('--oracle-rollout', action='store_true',
                        help='Use train/eval GT IDs to choose oracle actions for diagnosing the environment upper bound')
    parser.add_argument('--oracle-bypass-candidates', action='store_true',
                        help='Oracle rollout only: directly attach the same-GT detection from the current frame, bypassing candidate gates/topK')
    parser.add_argument('--oracle-lifecycle', action='store_true',
                        help='Oracle rollout only: create one active agent for every uncovered GT id in each frame')
    parser.add_argument('--oracle-dedup-spawn', action='store_true',
                        help='For oracle rollout only, do not spawn a duplicate track for a GT id that already has an active track')
    parser.add_argument('--coverage-diagnostics', action='store_true',
                        help='Print simple GT coverage diagnostics for oracle/environment bottleneck analysis')
    parser.add_argument('--switch-risk-diagnostics', action='store_true',
                        help='Print aggregate diagnostics comparing accepted correct associations and track switches')
    parser.add_argument('--spawn-target-active-factor', type=float, default=None,
                        help='Override PPOConfig.spawn_target_active_factor for lifecycle sweep')
    parser.add_argument('--spawn-deficit-fill-factor', type=float, default=None,
                        help='Override PPOConfig.spawn_deficit_fill_factor for lifecycle sweep')
    parser.add_argument('--spawn-min-confirmed-separation', type=float, default=None,
                        help='Override PPOConfig.spawn_min_confirmed_separation for lifecycle sweep')
    parser.add_argument('--unconfirmed-multi-hit-miss-frame-limit', type=int, default=None,
                        help='Override PPOConfig.unconfirmed_multi_hit_miss_frame_limit for lifecycle sweep')
    parser.add_argument('--unconfirmed-single-hit-miss-frame-limit', type=int, default=None,
                        help='Override PPOConfig.unconfirmed_single_hit_miss_frame_limit for lifecycle sweep')
    parser.add_argument('--confirmed-miss-frame-limit', type=int, default=None,
                        help='Override PPOConfig.confirmed_miss_frame_limit for lifecycle sweep')
    parser.add_argument('--candidate-v-mode', type=str, choices=['raw', 'median', 'zero', 'local_displacement'], default='raw',
                        help='Candidate v feature supplied to the policy network')
    parser.add_argument('--candidate-v-value', type=float, default=0.0,
                        help='Unscaled candidate v value used when --candidate-v-mode=median')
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
    parser.add_argument('--metrics-json', type=str, default=None,
                        help='Optional path for structured evaluation metrics')

    args = parser.parse_args(argv)
    argv_list = list(argv) if argv is not None else sys.argv[1:]
    override_flags = {
        '--ppo-physics-profile': 'ppo_physics_profile',
        '--reward-mode': 'reward_mode',
        '--spawn-profile': 'spawn_profile',
        '--candidate-v-mode': 'candidate_v_mode',
        '--candidate-v-value': 'candidate_v_value',
        '--max-distance': 'max_distance',
        '--candidate-distance-cap': 'candidate_distance_cap',
        '--candidate-distance-cap-max': 'candidate_distance_cap_max',
        '--post-merge-distance-base': 'post_merge_distance_base',
        '--aux-pseudo-target-max-distance': 'aux_pseudo_target_max_distance',
        '--spawn-target-active-factor': 'spawn_target_active_factor',
        '--spawn-deficit-fill-factor': 'spawn_deficit_fill_factor',
        '--spawn-min-confirmed-separation': 'spawn_min_confirmed_separation',
        '--unconfirmed-multi-hit-miss-frame-limit': 'unconfirmed_multi_hit_miss_frame_limit',
        '--unconfirmed-single-hit-miss-frame-limit': 'unconfirmed_single_hit_miss_frame_limit',
        '--confirmed-miss-frame-limit': 'confirmed_miss_frame_limit',
    }
    args._explicit_overrides = {
        attr
        for flag, attr in override_flags.items()
        if flag in argv_list
    }
    return args


def build_metrics_payload(predictions, metrics):
    """Build a JSON-safe summary for evaluated or unlabeled inference."""
    normalized_metrics = {}
    for key, value in (metrics or {}).items():
        normalized_metrics[key] = value.item() if isinstance(value, np.generic) else value
    return {
        'metrics_available': metrics is not None,
        'metrics': normalized_metrics,
        'prediction_count': sum(len(detections) for detections in predictions.values()),
        'track_count': len(predictions),
    }


def main():
    """主函数"""
    args = parse_args()

    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    checkpoint_config = checkpoint.get('config', None)
    ppo_config = build_evaluation_ppo_config(args, checkpoint_config)
    tracking_config = TrackingConfig()
    tracking_config.include_noise_detections = not args.exclude_noise
    tracking_config.observation_truth_mode = args.observation_truth_mode

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    tracker = PPOMultiObjectTracker(
        checkpoint_path=args.checkpoint,
        data_path=args.data,
        ppo_config=ppo_config,
        tracking_config=tracking_config,
        device=device,
        oracle_rollout=args.oracle_rollout,
        oracle_bypass_candidates=args.oracle_bypass_candidates,
        oracle_lifecycle=args.oracle_lifecycle,
        oracle_dedup_spawn=args.oracle_dedup_spawn,
        coverage_diagnostics=args.coverage_diagnostics,
        switch_risk_diagnostics=args.switch_risk_diagnostics,
    )

    predictions = tracker.track(
        save_path=args.output,
        output_mode=args.output_mode,
        merge_profile=args.merge_profile,
        gap_fill_profile=args.gap_fill_profile,
        bridge_profile=args.bridge_profile
    )

    metrics = None
    if args.ground_truth:
        metrics = evaluate_tracking(args.ground_truth, predictions)
        metrics.update(compute_pairwise_tracking_metrics(args.ground_truth, predictions))

        logger.info("=" * 50)
        logger.info("Evaluation Results:")
        logger.info("=" * 50)
        logger.info("MOT metrics:")
        logger.info(f"MOTA: {metrics['MOTA']:.4f}")
        logger.info(f"MOTP: {metrics['MOTP']:.4f}")
        logger.info(f"ID Switches: {metrics['id_switches']}")
        logger.info("Association-level tracking metrics:")
        logger.info(f"Precision: {metrics['pair_precision']:.4f}")
        logger.info(f"Recall: {metrics['pair_recall']:.4f}")
        logger.info(f"Jmap: {metrics['jmap']:.4f}")
        logger.info(f"Signed Jmap: {metrics['signed_jmap']:.4f}")
        logger.info(f"TP: {metrics['pair_TP']}, FP: {metrics['pair_FP']}, FN: {metrics['pair_FN']}")
        logger.info("=" * 50)
    else:
        logger.info("Ground truth not provided; skipping tracking metrics.")

    if args.metrics_json:
        metrics_dir = os.path.dirname(args.metrics_json)
        if metrics_dir:
            os.makedirs(metrics_dir, exist_ok=True)
        with open(args.metrics_json, 'w', encoding='utf-8') as handle:
            json.dump(
                build_metrics_payload(predictions, metrics),
                handle,
                indent=2,
                sort_keys=True,
            )
            handle.write('\n')
        logger.info("Metrics summary saved to %s", args.metrics_json)


if __name__ == "__main__":
    main()
