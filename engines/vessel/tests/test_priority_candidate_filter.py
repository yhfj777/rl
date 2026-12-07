import unittest

from core.priority_candidate_filter import compute_priority_candidate_filter


class PriorityCandidateFilterTest(unittest.TestCase):
    def test_soft_filter_penalizes_candidate_closer_to_competing_track(self):
        result = compute_priority_candidate_filter(
            current_distances=[2.0, 0.8],
            competitor_distances=[0.4, 3.0],
            mode="soft",
            risk_radius=1.0,
            margin=0.5,
            penalty=2.5,
        )

        self.assertEqual(result.keep_mask, [True, True])
        self.assertGreater(result.score_penalties[0], 0.0)
        self.assertEqual(result.score_penalties[1], 0.0)
        self.assertEqual(result.risky_count, 1)

    def test_hard_filter_rejects_only_when_safe_candidates_remain(self):
        result = compute_priority_candidate_filter(
            current_distances=[2.0, 0.8],
            competitor_distances=[0.4, 3.0],
            mode="hard",
            risk_radius=1.0,
            margin=0.5,
            penalty=2.5,
        )

        self.assertEqual(result.keep_mask, [False, True])
        self.assertEqual(result.risky_count, 1)

    def test_hard_filter_keeps_all_candidates_when_all_are_risky(self):
        result = compute_priority_candidate_filter(
            current_distances=[2.0, 2.4],
            competitor_distances=[0.4, 0.5],
            mode="hard",
            risk_radius=1.0,
            margin=0.5,
            penalty=2.5,
        )

        self.assertEqual(result.keep_mask, [True, True])
        self.assertEqual(result.risky_count, 2)


if __name__ == "__main__":
    unittest.main()
