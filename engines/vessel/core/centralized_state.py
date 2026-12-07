"""Label-free fixed-size frame summaries for centralized value training."""

from __future__ import annotations  # Python 3.8 兼容：延迟求值类型注解

from collections import Counter
from math import hypot, log1p
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np
import torch


GLOBAL_SUMMARY_DIM = 12
NEIGHBOR_FEATURE_DIM = 10


def _as_sequence(values):
    if isinstance(values, Mapping):
        return list(values.values())
    return list(values or [])


def _unit_interval(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _normalized_count(count: int, maximum: int) -> float:
    maximum = max(1, int(maximum))
    return _unit_interval(log1p(max(0, count)) / log1p(maximum))


def build_global_summary(
    active_agents,
    detections,
    policy_items: Sequence[dict],
    *,
    num_candidates: int,
    max_agents: int,
    distance_scale: float,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Build the same label-free global context vector for every frame agent."""
    agents = _as_sequence(active_agents)
    frame_detections = list(detections or [])
    items = list(policy_items or [])

    if not agents and not frame_detections and not items:
        return torch.zeros(GLOBAL_SUMMARY_DIM, dtype=torch.float32, device=device)

    tracks = [getattr(agent, "track", None) for agent in agents]
    tracks = [track for track in tracks if track is not None]
    track_lengths = np.asarray(
        [max(0, int(track.get_track_length())) for track in tracks],
        dtype=np.float32,
    )
    missed_frames = np.asarray(
        [max(0, int(getattr(track, "missed_frames", 0))) for track in tracks],
        dtype=np.float32,
    )

    active_count = len(agents)
    detection_count = len(frame_detections)
    confirmed_ratio = (
        sum(bool(getattr(track, "confirmed", False)) for track in tracks) / len(tracks)
        if tracks
        else 0.0
    )
    active_detection_pressure = _unit_interval(
        active_count / max(1.0, 2.0 * detection_count)
    )

    candidate_slots = max(1, int(num_candidates))
    candidate_lists = [list(item.get("candidates", [])) for item in items]
    candidate_reference_count = sum(
        min(len(candidates), candidate_slots) for candidates in candidate_lists
    )
    slot_occupancy = (
        candidate_reference_count / (len(items) * candidate_slots) if items else 0.0
    )
    empty_candidate_ratio = (
        sum(not candidates for candidates in candidate_lists) / len(candidate_lists)
        if candidate_lists
        else 0.0
    )

    first_candidate_distances = []
    candidate_ids = []
    for item, candidates in zip(items, candidate_lists):
        limited_candidates = candidates[:candidate_slots]
        candidate_ids.extend(id(candidate) for candidate in limited_candidates)
        if not limited_candidates:
            continue
        tracking_agent = item.get("tracking_agent")
        track = getattr(tracking_agent, "track", None)
        last_position = track.get_last_position() if track is not None else None
        if last_position is None:
            continue
        candidate = limited_candidates[0]
        first_candidate_distances.append(
            hypot(float(candidate.x) - last_position[0], float(candidate.z) - last_position[1])
        )

    candidate_counts = Counter(candidate_ids)
    unique_candidate_ids = set(candidate_counts)
    competed_candidate_ratio = (
        sum(count > 1 for count in candidate_counts.values()) / len(candidate_counts)
        if candidate_counts
        else 0.0
    )
    detection_ids = {id(detection) for detection in frame_detections}
    covered_detection_ratio = (
        len(unique_candidate_ids & detection_ids) / detection_count
        if detection_count
        else 0.0
    )

    distance_scale = max(float(distance_scale), 1e-6)
    values = [
        _normalized_count(active_count, max_agents),
        _normalized_count(detection_count, max_agents),
        active_detection_pressure,
        _unit_interval(confirmed_ratio),
        _unit_interval(float(track_lengths.mean()) / 100.0) if track_lengths.size else 0.0,
        _unit_interval(float(track_lengths.std()) / 100.0) if track_lengths.size else 0.0,
        _unit_interval(float(missed_frames.mean()) / 10.0) if missed_frames.size else 0.0,
        _unit_interval(slot_occupancy),
        _unit_interval(empty_candidate_ratio),
        _unit_interval(float(np.mean(first_candidate_distances)) / distance_scale)
        if first_candidate_distances
        else 0.0,
        _unit_interval(competed_candidate_ratio),
        _unit_interval(covered_detection_ratio),
    ]
    return torch.tensor(values, dtype=torch.float32, device=device)


def _last_position(agent):
    track = getattr(agent, "track", None)
    if track is None:
        return None
    return track.get_last_position()


def _last_velocity(agent):
    track = getattr(agent, "track", None)
    if track is None:
        return (0.0, 0.0)
    velocity = track.get_last_velocity()
    return velocity if velocity is not None else (0.0, 0.0)


def _candidate_ids(item):
    if "_candidate_ids_for_test" in item:
        return set(item.get("_candidate_ids_for_test") or [])
    return {id(candidate) for candidate in item.get("candidates", [])}


def build_neighborhood_context(
    current_item: dict,
    policy_items: Sequence[dict],
    *,
    neighbor_count: int,
    distance_scale: float,
    velocity_scale: float,
    device: Optional[torch.device] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build per-agent label-free context for nearby competing tracks.

    Each neighbor row is:
    [dx, dz, dvx, dvz, distance, shared_candidate_ratio, length, missed,
     confirmed, active]
    """
    neighbor_count = max(0, int(neighbor_count))
    if neighbor_count == 0:
        return (
            torch.zeros((0, NEIGHBOR_FEATURE_DIM), dtype=torch.float32, device=device),
            torch.zeros((0,), dtype=torch.float32, device=device),
        )

    current_agent = current_item.get("tracking_agent")
    current_pos = _last_position(current_agent)
    if current_pos is None:
        return (
            torch.zeros((neighbor_count, NEIGHBOR_FEATURE_DIM), dtype=torch.float32, device=device),
            torch.zeros((neighbor_count,), dtype=torch.float32, device=device),
        )
    current_vel = _last_velocity(current_agent)
    current_candidates = _candidate_ids(current_item)
    distance_scale = max(float(distance_scale), 1e-6)
    velocity_scale = max(float(velocity_scale), 1e-6)

    rows = []
    current_track_id = getattr(current_agent, "track_id", None)
    for item in policy_items or []:
        other_agent = item.get("tracking_agent")
        if other_agent is None or getattr(other_agent, "track_id", None) == current_track_id:
            continue
        other_pos = _last_position(other_agent)
        if other_pos is None:
            continue
        other_vel = _last_velocity(other_agent)
        dx = float(other_pos[0]) - float(current_pos[0])
        dz = float(other_pos[1]) - float(current_pos[1])
        dvx = float(other_vel[0]) - float(current_vel[0])
        dvz = float(other_vel[1]) - float(current_vel[1])
        distance = hypot(dx, dz)
        other_candidates = _candidate_ids(item)
        shared = len(current_candidates & other_candidates)
        denom = max(1, min(len(current_candidates), len(other_candidates)))
        track = getattr(other_agent, "track", None)
        row = [
            float(np.clip(dx / distance_scale, -1.0, 1.0)),
            float(np.clip(dz / distance_scale, -1.0, 1.0)),
            float(np.clip(dvx / velocity_scale, -1.0, 1.0)),
            float(np.clip(dvz / velocity_scale, -1.0, 1.0)),
            _unit_interval(distance / distance_scale),
            _unit_interval(shared / denom),
            _unit_interval(float(track.get_track_length()) / 100.0) if track is not None else 0.0,
            _unit_interval(float(getattr(track, "missed_frames", 0)) / 10.0) if track is not None else 0.0,
            1.0 if bool(getattr(track, "confirmed", False)) else 0.0,
            1.0 if bool(getattr(track, "is_active", False)) else 0.0,
        ]
        rows.append((distance, row))

    rows.sort(key=lambda item: item[0])
    features = torch.zeros(
        (neighbor_count, NEIGHBOR_FEATURE_DIM), dtype=torch.float32, device=device
    )
    mask = torch.zeros((neighbor_count,), dtype=torch.float32, device=device)
    for index, (_, row) in enumerate(rows[:neighbor_count]):
        features[index] = torch.tensor(row, dtype=torch.float32, device=device)
        mask[index] = 1.0
    return features, mask
