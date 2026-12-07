import unittest
import numpy as np
from native_tracker import NativeTracker, refine
from adapter import paired_windows, make_pairs


class NativeTests(unittest.TestCase):
    def test_vectorized_training_preserves_reference_pairs(self):
        rows = np.array([[f, identity, f+offset, f*2, 0, 0, 0, 1, int(identity > 0)]
                         for f in range(1, 9) for identity, offset in [(7, 0), (8, 10), (-1, 5)]],
                        dtype=float)
        slow, _ = make_pairs([rows], np.zeros(2), 10)
        fast, _ = paired_windows([rows], np.zeros(2), 10)
        for label in (0, 1):
            for expected, actual in zip(slow[:3], fast[:3]):
                np.testing.assert_allclose(expected[slow[3] == label], actual[fast[3] == label])

    def test_equation5_boundaries(self):
        measured, predicted = np.array([2., 4.]), np.array([6., 8.])
        self.assertIsNone(refine(.499, measured, predicted))
        np.testing.assert_array_equal(refine(.5, measured, predicted), [4, 6])
        np.testing.assert_array_equal(refine(.7999, measured, predicted), [4, 6])
        np.testing.assert_array_equal(refine(.8, measured, predicted), measured)

    def test_short_tracks_use_nn_then_network_and_keep_detection_identity(self):
        calls = []
        def predict(history, candidates):
            calls.append(history.copy())
            return candidates + 2, np.full(len(candidates), .6)
        tracker = NativeTracker(predict, gate=10, max_disp=3)
        for f in range(1, 6):
            tracker.step(f, np.array([[float(f), 0.]]))
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(tracker.tracks), 1)
        self.assertEqual(tracker.tracks[0].observations[-1].row_index, 0)
        np.testing.assert_array_equal(tracker.tracks[0].observations[-1].raw, [5, 0])
        np.testing.assert_array_equal(tracker.tracks[0].observations[-1].position, [6, 1])

    def test_missing_frames_count_once_and_end(self):
        tracker = NativeTracker(lambda h, c: (c, np.ones(len(c))), gate=2, max_disp=3)
        tracker.step(1, np.array([[0., 0.]]))
        for f in (2, 3, 4):
            tracker.step(f, np.empty((0, 2)))
        self.assertEqual(tracker.tracks[0].missed, 3)
        self.assertEqual(tracker.tracks[0].state, "end")
        tracker.step(5, np.array([[0., 0.]]))
        self.assertEqual(len(tracker.tracks), 2)

    def test_one_detection_one_track_and_no_truth_columns(self):
        tracker = NativeTracker(lambda h, c: (c, np.ones(len(c))))
        tracker.step(1, np.array([[0., 0.], [2., 0.]]))
        tracker.step(2, np.array([[.9, 0.]]))
        self.assertEqual(sum(len(t.observations) for t in tracker.tracks), 3)
        with self.assertRaises(ValueError):
            tracker.step(3, np.ones((2, 9)))

    def test_rejection_does_not_append_infinite_coordinates(self):
        tracker = NativeTracker(lambda h, c: (c, np.zeros(len(c))))
        for f in range(1, 6):
            tracker.step(f, np.array([[float(f), 0.]]))
        self.assertEqual(len(tracker.tracks[0].observations), 4)
        self.assertEqual(tracker.tracks[0].state, "lost")
        self.assertEqual(len(tracker.tracks), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
