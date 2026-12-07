"""Coordinate features and network adapter for the reconstructed GRU-MT tracker."""
import importlib.util

import numpy as np
from scipy.spatial import cKDTree


def fit_transform(arrays):
    xy = np.concatenate([a[:, 2:4] for a in arrays])
    if not np.isfinite(xy).all():
        raise ValueError("nonfinite coordinates")
    return xy.min(axis=0), max(float(np.ptp(xy, axis=0).max()), 1.0)


def features(xy, origin, scale):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid coordinate scale")
    pos = (np.asarray(xy) - origin) / scale
    delta = np.diff(pos, axis=-2, prepend=pos[..., :1, :])
    return np.concatenate([pos, delta], axis=-1).astype(np.float32)


def make_pairs(arrays, origin, scale):
    """GT-only training histories; nearest incorrect same-frame candidate per positive."""
    histories, candidates, targets, labels = [], [], [], []
    skipped_gaps = 0
    for rows in arrays:
        if not np.isfinite(rows).all():
            raise ValueError("nonfinite input")
        truth = rows[(rows[:, 1] > 0) & (rows[:, 8] == 1)]
        identities = truth[:, :2]
        if len(np.unique(identities, axis=0)) != len(identities):
            raise ValueError("duplicate frame/identity")
        by_frame = {f: rows[rows[:, 0] == f] for f in np.unique(rows[:, 0])}
        for identity in np.unique(truth[:, 1]):
            trajectory = truth[truth[:, 1] == identity]
            trajectory = trajectory[np.argsort(trajectory[:, 0])]
            for end in range(4, len(trajectory)):
                window = trajectory[end - 4:end + 1]
                if not np.all(np.diff(window[:, 0]) == 1):
                    skipped_gaps += 1
                    continue
                alternatives = by_frame[window[-1, 0]]
                alternatives = alternatives[alternatives[:, 1] != identity]
                if not len(alternatives):
                    continue
                nearest = np.argmin(np.linalg.norm(
                    alternatives[:, 2:4] - window[-2, 2:4], axis=1))
                positive = features(window[:, 2:4], origin, scale)
                negative_xy = window[:, 2:4].copy()
                negative_xy[-1] = alternatives[nearest, 2:4]
                negative = features(negative_xy, origin, scale)
                for example, label in [(positive, 1), (negative, 0)]:
                    histories.append(example[:4])
                    candidates.append(example[-2:].reshape(8))
                    targets.append(positive[-1])
                    labels.append(label)
    if not labels:
        raise ValueError("no eligible paired windows")
    return (np.stack(histories), np.stack(candidates), np.stack(targets),
            np.asarray(labels, dtype=np.int64)), {
                "positive_windows": len(labels) // 2,
                "negative_windows": len(labels) // 2,
                "skipped_nonconsecutive_windows": skipped_gaps,
                "negative_selection": "nearest different identity including noise, same frame",
            }


def load_model(source):
    spec = importlib.util.spec_from_file_location("original_grumt_network", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.NetGRU()


def paired_windows(arrays, origin, scale):
    h_list, c_list, r_list, y_list = [], [], [], []
    gaps = 0
    for rows in arrays:
        truth = rows[(rows[:, 1] > 0) & (rows[:, 8] == 1)]
        if len(np.unique(truth[:, :2], axis=0)) != len(truth):
            raise ValueError("duplicate frame/identity in corrected data")
        windows = []
        for identity in np.unique(truth[:, 1]):
            track = truth[truth[:, 1] == identity]
            track = track[np.argsort(track[:, 0])]
            if len(track) < 5:
                continue
            w = track[np.arange(len(track) - 4)[:, None] + np.arange(5)]
            valid = (np.diff(w[:, :, 0], axis=1) == 1).all(axis=1)
            gaps += int((~valid).sum())
            windows.extend(w[valid])
        if not windows:
            continue
        w = np.stack(windows)
        neg = np.zeros((len(w), 2))
        keep = np.ones(len(w), dtype=bool)
        for frame in np.unique(w[:, -1, 0]):
            idx = np.flatnonzero(w[:, -1, 0] == frame)
            alternatives = rows[rows[:, 0] == frame]
            if len(alternatives) < 2:
                keep[idx] = False
                continue
            _, nearest = cKDTree(alternatives[:, 2:4]).query(w[idx, -2, 2:4], k=2)
            pick = (alternatives[nearest[:, 0], 1] == w[idx, -1, 1]).astype(int)
            selected = alternatives[nearest[np.arange(len(idx)), pick]]
            assert np.all(selected[:, 1] != w[idx, -1, 1])
            neg[idx] = selected[:, 2:4]
        w, neg = w[keep], neg[keep]
        positive = features(w[:, :, 2:4], origin, scale)
        negative_xy = w[:, :, 2:4].copy()
        negative_xy[:, -1] = neg
        negative = features(negative_xy, origin, scale)
        for values, label in ((positive, 1), (negative, 0)):
            h_list.append(values[:, :4])
            c_list.append(values[:, -2:].reshape(-1, 8))
            r_list.append(positive[:, -1])
            y_list.append(np.full(len(values), label, dtype=np.int64))
    if not h_list:
        raise ValueError("no windows")
    data = tuple(np.concatenate(v) for v in (h_list, c_list, r_list, y_list))
    return data, dict(positive_pairs=int((data[3] == 1).sum()),
                      negative_pairs=int((data[3] == 0).sum()),
                      excluded_gap_windows=gaps)


def model_predictor(model, origin, scale, device):
    import torch
    def predict(history, candidates):
        h = features(history, origin, scale)
        c = np.concatenate([h[:, -1], (candidates-origin)/scale,
                            (candidates-history[:, -1])/scale], axis=1).astype(np.float32)
        with torch.no_grad():
            regression, logits = model(torch.from_numpy(h).to(device),
                                       torch.from_numpy(c).to(device))
            position = regression[:, :2].cpu().numpy()*scale + origin
            score = logits.softmax(-1)[:, 1].cpu().numpy()
        return position, score
    return predict
