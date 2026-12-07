import argparse
import csv
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


@dataclass
class Detection:
    frame: int
    track_id: int
    x: float
    z: float
    v: float
    pha: float
    w: float
    a: float
    label: int
    is_occluded: bool = False

    @classmethod
    def from_row(cls, row: List[str]) -> "Detection":
        values = [float(item) for item in row[:9]]
        is_occluded = any(abs(values[i] - (-1.0)) < 1e-6 for i in range(2, 9))
        return cls(
            frame=int(values[0]),
            track_id=int(values[1]),
            x=values[2],
            z=values[3],
            v=values[4],
            pha=values[5],
            w=values[6],
            a=values[7],
            label=int(values[8]),
            is_occluded=is_occluded,
        )


class KalmanFilterCA:
    def __init__(self, x: float, z: float, dt: float = 1.0, process_var: float = 0.5, measure_var: float = 1.0):
        self.dt = dt
        self.x = np.array([x, z, 0.0, 0.0, 0.0, 0.0], dtype=float)
        self.P = np.diag([1.0, 1.0, 5.0, 5.0, 2.0, 2.0])
        self.Q = np.eye(6) * process_var
        self.H = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]], dtype=float)
        self.R = np.eye(2) * measure_var

    def predict_state(self, dt: float) -> Tuple[float, float]:
        px = self.x[0] + self.x[2] * dt + 0.5 * self.x[4] * dt * dt
        pz = self.x[1] + self.x[3] * dt + 0.5 * self.x[5] * dt * dt
        return float(px), float(pz)

    def predict(self, dt: float = 1.0) -> Tuple[float, float]:
        f = np.array(
            [
                [1, 0, dt, 0, 0.5 * dt * dt, 0],
                [0, 1, 0, dt, 0, 0.5 * dt * dt],
                [0, 0, 1, 0, dt, 0],
                [0, 0, 0, 1, 0, dt],
                [0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 1],
            ],
            dtype=float,
        )
        self.x = f @ self.x
        self.P = f @ self.P @ f.T + self.Q
        return float(self.x[0]), float(self.x[1])

    def update(self, meas: Tuple[float, float]) -> None:
        z = np.array([meas[0], meas[1]], dtype=float)
        s = self.H @ self.P @ self.H.T + self.R
        k = self.P @ self.H.T @ np.linalg.inv(s)
        y = z - self.H @ self.x
        self.x = self.x + k @ y
        self.P = (np.eye(6) - k @ self.H) @ self.P


@dataclass
class Track:
    track_id: int
    detections: List[Detection] = field(default_factory=list)
    confirmed: bool = False
    is_active: bool = True
    last_update_frame: int = -1
    missed_frames: int = 0
    confirm_frames: int = 3
    kf: Optional[KalmanFilterCA] = None

    def add_detection(self, detection: Detection) -> None:
        if self.kf is None:
            self.kf = KalmanFilterCA(detection.x, detection.z, dt=1.0)
        else:
            dt = max(1.0, float(detection.frame - self.last_update_frame))
            self.kf.predict(dt)
            self.kf.update((detection.x, detection.z))

        self.detections.append(detection)
        self.last_update_frame = detection.frame
        self.missed_frames = 0
        self.is_active = True

        valid_detections = sum(1 for det in self.detections if not det.is_occluded)
        if valid_detections >= self.confirm_frames:
            self.confirmed = True

    def predict_position(self, frame: int) -> Optional[Tuple[float, float]]:
        if self.kf is not None and self.last_update_frame >= 0:
            dt = max(1.0, float(frame - self.last_update_frame))
            return self.kf.predict_state(dt)
        if not self.detections:
            return None
        last_det = self.detections[-1]
        return float(last_det.x), float(last_det.z)


class HungarianAlignedTracker:
    def __init__(
        self,
        max_distance: float = 4.0,
        max_frames_skip: int = 3,
        death_delay: Optional[int] = None,
        confirmed_death_delay: int = 2,
        unconfirmed_death_delay: int = 2,
        confirm_frames: int = 2,
    ):
        self.max_distance = max_distance
        self.max_frames_skip = max_frames_skip
        if death_delay is not None:
            confirmed_death_delay = death_delay
            unconfirmed_death_delay = death_delay
        self.confirmed_death_delay = confirmed_death_delay
        self.unconfirmed_death_delay = unconfirmed_death_delay
        self.confirm_frames = confirm_frames
        self.frame_detections: Dict[int, List[Detection]] = {}
        self.tracks: Dict[int, Track] = {}
        self.next_track_id = 1

    def load_data(self, csv_path: Path) -> None:
        self.frame_detections.clear()
        with csv_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            first_row = next(reader, None)
            if first_row is None:
                return
            rows = []
            try:
                float(first_row[0])
                rows.append(first_row)
            except (TypeError, ValueError, IndexError):
                pass
            rows.extend(reader)
            for row in rows:
                if not row:
                    continue
                detection = Detection.from_row(row)
                self.frame_detections.setdefault(detection.frame, []).append(detection)

        logger.info("Loaded %d frames from %s", len(self.frame_detections), csv_path)

    def _active_tracks(self) -> List[Track]:
        return [track for track in self.tracks.values() if track.is_active]

    def _cost_matrix(self, active_tracks: List[Track], detections: List[Detection], frame: int) -> np.ndarray:
        costs = np.full((len(active_tracks), len(detections)), fill_value=np.inf, dtype=float)
        for i, track in enumerate(active_tracks):
            predicted = track.predict_position(frame)
            if predicted is None:
                continue
            pred_xy = np.array(predicted, dtype=float)
            for j, detection in enumerate(detections):
                dist = float(np.linalg.norm(pred_xy - np.array([detection.x, detection.z], dtype=float)))
                if dist <= self.max_distance:
                    costs[i, j] = dist
        return costs

    @staticmethod
    def _solve_feasible_assignment(cost_matrix: np.ndarray) -> Tuple[List[int], List[int]]:
        if cost_matrix.size == 0:
            return [], []

        finite_mask = np.isfinite(cost_matrix)
        valid_rows = np.where(finite_mask.any(axis=1))[0]
        valid_cols = np.where(finite_mask.any(axis=0))[0]

        if len(valid_rows) == 0 or len(valid_cols) == 0:
            return [], []

        reduced = cost_matrix[np.ix_(valid_rows, valid_cols)].copy()
        large_cost = float(np.nanmax(reduced[np.isfinite(reduced)]) + 1e6)
        reduced[~np.isfinite(reduced)] = large_cost

        row_idx, col_idx = linear_sum_assignment(reduced)

        matched_rows: List[int] = []
        matched_cols: List[int] = []
        for r, c in zip(row_idx, col_idx):
            orig_r = int(valid_rows[r])
            orig_c = int(valid_cols[c])
            if np.isfinite(cost_matrix[orig_r, orig_c]):
                matched_rows.append(orig_r)
                matched_cols.append(orig_c)
        return matched_rows, matched_cols

    def track(self, include_noise: bool = True, max_frames: Optional[int] = None) -> Dict[int, Track]:
        sorted_frames = sorted(self.frame_detections.keys())
        if max_frames is not None:
            sorted_frames = sorted_frames[:max_frames]

        for frame in sorted_frames:
            detections = self.frame_detections[frame]
            if not include_noise:
                detections = [det for det in detections if det.label == 1]

            active_tracks = self._active_tracks()
            unmatched_detection_indices = set(range(len(detections)))

            if active_tracks and detections:
                cost_matrix = self._cost_matrix(active_tracks, detections, frame)
                rows, cols = self._solve_feasible_assignment(cost_matrix)

                matched_tracks = set()
                for row_idx, col_idx in zip(rows, cols):
                    track = active_tracks[row_idx]
                    detection = detections[col_idx]
                    track.add_detection(detection)
                    matched_tracks.add(track.track_id)
                    unmatched_detection_indices.discard(col_idx)

                for track in active_tracks:
                    if track.track_id in matched_tracks:
                        continue
                    frames_since_update = frame - track.last_update_frame
                    if frames_since_update <= self.max_frames_skip:
                        track.missed_frames += 1
                        death_delay = self.confirmed_death_delay if track.confirmed else self.unconfirmed_death_delay
                        track.is_active = track.missed_frames < death_delay
                    else:
                        track.is_active = False
            else:
                for track in active_tracks:
                    frames_since_update = frame - track.last_update_frame
                    if frames_since_update <= self.max_frames_skip:
                        track.missed_frames += 1
                        death_delay = self.confirmed_death_delay if track.confirmed else self.unconfirmed_death_delay
                        track.is_active = track.missed_frames < death_delay
                    else:
                        track.is_active = False

            for det_idx in sorted(unmatched_detection_indices):
                detection = detections[det_idx]
                new_track = Track(track_id=self.next_track_id, confirm_frames=self.confirm_frames)
                new_track.add_detection(detection)
                self.tracks[self.next_track_id] = new_track
                self.next_track_id += 1

        return self.tracks

    def export_predictions(self, output_path: Path, confirmed_only: bool = True) -> int:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for track in self.tracks.values():
            if confirmed_only and not track.confirmed:
                continue
            for detection in track.detections:
                rows.append(
                    [
                        detection.frame,
                        track.track_id,
                        detection.x,
                        detection.z,
                        detection.v,
                        detection.pha,
                        detection.w,
                        detection.a,
                        detection.label,
                    ]
                )

        rows.sort(key=lambda item: (item[0], item[1]))
        with output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["frame", "trackID", "x", "z", "v", "pha", "w", "a", "label"])
            writer.writerows(rows)
        return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean Hungarian+Kalman aligned baseline.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/frontend_sim/test_tracks.csv"),
        help="Input CSV with detections.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/baselines/hungarian_aligned_predictions.csv"),
        help="Output CSV for predicted tracks.",
    )
    parser.add_argument("--confirm-frames", type=int, default=2, help="Track confirmation threshold.")
    parser.add_argument("--max-distance", type=float, default=4.0, help="Association gating distance.")
    parser.add_argument("--max-frames-skip", type=int, default=3, help="Max skipped frames before a track is dropped.")
    parser.add_argument("--death-delay", type=int, default=None, help="Legacy shared missed-detection delay.")
    parser.add_argument("--confirmed-death-delay", type=int, default=2, help="Confirmed-track missed-detection delay.")
    parser.add_argument("--unconfirmed-death-delay", type=int, default=2, help="Unconfirmed-track missed-detection delay.")
    parser.add_argument("--quick", action="store_true", help="Run on the first 1000 frames only.")
    parser.add_argument("--exclude-noise", action="store_true", help="Ignore label=0 detections.")
    args = parser.parse_args()

    tracker = HungarianAlignedTracker(
        max_distance=args.max_distance,
        max_frames_skip=args.max_frames_skip,
        death_delay=args.death_delay,
        confirmed_death_delay=args.confirmed_death_delay,
        unconfirmed_death_delay=args.unconfirmed_death_delay,
        confirm_frames=args.confirm_frames,
    )
    tracker.load_data(args.data)
    max_frames = 1000 if args.quick else None
    tracker.track(include_noise=not args.exclude_noise, max_frames=max_frames)
    num_rows = tracker.export_predictions(args.output, confirmed_only=True)

    confirmed_tracks = sum(1 for track in tracker.tracks.values() if track.confirmed)
    logger.info("Saved %d detections across %d confirmed tracks to %s", num_rows, confirmed_tracks, args.output)
    logger.info(
        "Aligned settings: confirm_frames=%d, max_distance=%.2f, max_frames_skip=%d, confirmed_death_delay=%d, unconfirmed_death_delay=%d",
        args.confirm_frames,
        args.max_distance,
        args.max_frames_skip,
        args.confirmed_death_delay if args.death_delay is None else args.death_delay,
        args.unconfirmed_death_delay if args.death_delay is None else args.death_delay,
    )


if __name__ == "__main__":
    main()
