# -*- coding: utf-8 -*-
"""几何基线（Hungarian / 最近邻）在任意尺度 CSV 上运行，输出 predictions.csv。

用法:
  python scripts/geom_baseline_v10.py --data <csv> --output <csv> --gate 10 --method hungarian
"""
import argparse
import csv
import os

import numpy as np
from scipy.optimize import linear_sum_assignment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--gate", type=float, default=10.0)
    ap.add_argument("--method", choices=["hungarian", "nn"], default="hungarian")
    ap.add_argument("--min-points", type=int, default=2)
    ap.add_argument("--max-gap", type=int, default=3,
                    help="允许的丢失帧数；设 1 即禁止重连")
    args = ap.parse_args()

    rows = np.loadtxt(args.data, delimiter=",", ndmin=2)
    frames = np.unique(rows[:, 0])
    per_frame = {int(f): rows[rows[:, 0] == f, 2:4] for f in frames}

    tracks = []          # each: list of (frame, x, z)
    last_pos = []        # last position of each live track
    last_frame = []
    for frame in frames:
        f = int(frame)
        xy = per_frame[f]
        assign = {}
        if tracks and len(xy):
            alive = [i for i in range(len(tracks)) if f - last_frame[i] <= args.max_gap]
            if alive:
                prev = np.stack([last_pos[i] for i in alive])
                d = np.linalg.norm(prev[:, None, :] - xy[None, :, :], axis=2)
                gaps = np.array([f - last_frame[i] for i in alive])
                d[d > args.gate * gaps[:, None]] = 1e9
                if args.method == "hungarian":
                    ri, ci = linear_sum_assignment(d)
                    for a, b in zip(ri, ci):
                        if d[a, b] < 1e8:
                            assign[int(b)] = alive[int(a)]
                else:
                    order = np.argsort(d, axis=None)
                    used_t, used_p = set(), set()
                    for flat in order:
                        a, b = divmod(int(flat), d.shape[1])
                        if d[a, b] >= 1e8:
                            break
                        if a in used_t or b in used_p:
                            continue
                        used_t.add(a); used_p.add(b)
                        assign[b] = alive[a]
        for j in range(len(xy)):
            if j in assign:
                t = assign[j]
                tracks[t].append((f, xy[j, 0], xy[j, 1]))
                last_pos[t] = xy[j]
                last_frame[t] = f
            else:
                tracks.append([(f, xy[j, 0], xy[j, 1])])
                last_pos.append(xy[j])
                last_frame.append(f)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    n_out = n_track = 0
    with open(args.output, "w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["frame", "trackID", "x", "z", "v", "pha", "w", "a", "label"])
        for tid, tr in enumerate(tracks):
            if len(tr) < args.min_points:
                continue
            n_track += 1
            for (f, x, z) in tr:
                w.writerow([f, tid, x, z, 0, 0, 0, 0, 1])
                n_out += 1
    print(f"[{args.method}] gate={args.gate} tracks={n_track} points={n_out}")


if __name__ == "__main__":
    main()
