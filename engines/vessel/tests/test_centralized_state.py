from types import SimpleNamespace

import torch

from core.centralized_state import GLOBAL_SUMMARY_DIM, build_global_summary


def _detection(x, z, *, label=1, track_id=1):
    return SimpleNamespace(x=float(x), z=float(z), label=label, track_id=track_id)


def _agent(length, missed, confirmed, last_position):
    track = SimpleNamespace(
        confirmed=confirmed,
        missed_frames=missed,
        get_track_length=lambda: length,
        get_last_position=lambda: last_position,
    )
    return SimpleNamespace(track=track)


def test_global_summary_is_fixed_finite_and_normalized():
    shared = _detection(2.0, 0.0)
    other = _detection(5.0, 0.0)
    agents = [
        _agent(20, 0, True, (0.0, 0.0)),
        _agent(5, 2, False, (1.0, 0.0)),
    ]
    items = [
        {"tracking_agent": agents[0], "candidates": [shared, other]},
        {"tracking_agent": agents[1], "candidates": [shared]},
    ]

    summary = build_global_summary(
        active_agents=agents,
        detections=[shared, other],
        policy_items=items,
        num_candidates=4,
        max_agents=100,
        distance_scale=10.0,
    )

    assert summary.shape == (GLOBAL_SUMMARY_DIM,)
    assert summary.dtype == torch.float32
    assert torch.isfinite(summary).all()
    assert torch.all((summary >= 0.0) & (summary <= 1.0))
    assert summary[10].item() == 0.5
    assert summary[11].item() == 1.0


def test_global_summary_handles_an_empty_frame():
    summary = build_global_summary(
        active_agents=[],
        detections=[],
        policy_items=[],
        num_candidates=4,
        max_agents=100,
        distance_scale=10.0,
    )

    assert summary.shape == (GLOBAL_SUMMARY_DIM,)
    assert torch.equal(summary, torch.zeros(GLOBAL_SUMMARY_DIM))


def test_global_summary_does_not_use_supervised_fields():
    first = _detection(2.0, 1.0, label=1, track_id=7)
    second = _detection(4.0, 3.0, label=0, track_id=9)
    agent = _agent(8, 1, True, (1.0, 1.0))
    items = [{"tracking_agent": agent, "candidates": [first, second]}]

    before = build_global_summary(
        [agent],
        [first, second],
        items,
        num_candidates=4,
        max_agents=100,
        distance_scale=10.0,
    )
    first.label, first.track_id = 0, 1007
    second.label, second.track_id = 1, 1009
    after = build_global_summary(
        [agent],
        [first, second],
        items,
        num_candidates=4,
        max_agents=100,
        distance_scale=10.0,
    )

    assert torch.equal(before, after)
