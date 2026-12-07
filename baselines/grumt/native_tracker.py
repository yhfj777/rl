"""Online GRU-MT tracking based on Eq. (5) and Algorithm 1 of the source paper."""
from dataclasses import dataclass, field
from collections import Counter
import numpy as np
from scipy.spatial.distance import cdist


def refine(score, measured, predicted):
    if not np.isfinite(score) or not np.isfinite(predicted).all():
        raise ValueError("nonfinite network output")
    if score >= .8:
        return measured.copy()
    if score >= .5:
        return (measured + predicted) / 2
    return None


@dataclass
class Observation:
    frame: int
    row_index: int
    raw: np.ndarray
    position: np.ndarray


@dataclass
class Trajectory:
    identity: int
    observations: list = field(default_factory=list)
    missed: int = 0
    state: str = "alive"


class NativeTracker:
    def __init__(self, predict, gate=10., max_disp=3):
        self.predict = predict
        self.gate = gate
        self.max_disp = max_disp
        self.tracks = []
        self.counts = Counter()
        self.frame = None

    def step(self, frame, xy):
        xy = np.asarray(xy, dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
            raise ValueError("inference accepts finite coordinates only, never labels")
        if self.frame is not None and frame != self.frame + 1:
            raise ValueError("call step for every frame, including empty frames")
        self.frame = frame
        active = [t for t in self.tracks if t.state != "end"]
        used_tracks, used_points = set(), set()
        short, mature = [], []
        if active and len(xy):
            last = np.stack([t.observations[-1].position for t in active])
            distances = cdist(last, xy)
            gaps = np.array([frame - t.observations[-1].frame for t in active])
            distances[distances > self.gate * gaps[:, None]] = np.inf
            # Algorithm 1 chooses one predecessor per detection. Ties and
            # one-to-one conflicts are resolved by distance, then stable indices.
            nearest = distances.argmin(axis=0)
            proposals = sorted((distances[i, j], i, j) for j, i in enumerate(nearest)
                               if np.isfinite(distances[i, j]))
            reserved = set()
            for distance, i, j in proposals:
                track = active[i]
                if track.identity in reserved:
                    self.counts["conflict_unpaired"] += 1
                    continue
                reserved.add(track.identity)
                (short if len(track.observations) < 4 else mature).append((track, j))
        for track, j in short:
            self._append(track, frame, j, xy[j], xy[j])
            used_tracks.add(track.identity)
            used_points.add(j)
            self.counts["short_nn"] += 1
        if mature:
            history = np.stack([[o.position for o in t.observations[-4:]] for t, j in mature])
            candidate = np.stack([xy[j] for t, j in mature])
            predicted, scores = self.predict(history, candidate)
            if predicted.shape != candidate.shape or scores.shape != (len(mature),):
                raise ValueError("bad predictor shape")
            for (track, j), predicted_xy, score in zip(mature, predicted, scores):
                location = refine(float(score), xy[j], predicted_xy)
                self.counts["network_pairs"] += 1
                if location is None:
                    self.counts["rejected"] += 1
                else:
                    self._append(track, frame, j, xy[j], location)
                    used_tracks.add(track.identity)
                    used_points.add(j)
                    self.counts["strong" if score >= .8 else "weak_refined"] += 1
        for track in active:
            if track.identity not in used_tracks:
                track.missed += 1
                track.state = "end" if track.missed >= self.max_disp else "lost"
        for j in range(len(xy)):
            if j not in used_points:
                track = Trajectory(len(self.tracks))
                self._append(track, frame, j, xy[j], xy[j])
                self.tracks.append(track)
                self.counts["births"] += 1

    @staticmethod
    def _append(track, frame, row, raw, position):
        track.observations.append(Observation(frame, row, raw.copy(), position.copy()))
        track.missed = 0
        track.state = "alive"
