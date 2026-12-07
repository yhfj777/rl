# -*- coding: utf-8 -*-
"""Run the reconstructed GRU-MT tracker and export observed coordinates."""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from native_tracker import NativeTracker  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--gate", type=float, default=10.0)
    ap.add_argument("--max-disp", type=int, default=3)
    ap.add_argument("--min-points", type=int, default=2)
    ap.add_argument("--origin-x", type=float, default=-704.999465942383)
    ap.add_argument("--origin-z", type=float, default=175.011928081512)
    ap.add_argument("--scale", type=float, default=1389.994125366211)
    ap.add_argument("--net", required=True, help="Author-supplied Python module defining NetGRU.")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch
    from adapter import load_model, model_predictor

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(4)
    model = load_model(args.net).to(device)
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()

    predict = model_predictor(model, np.array([args.origin_x, args.origin_z]),
                              args.scale, device)

    rows = np.loadtxt(args.data, delimiter=",", ndmin=2)
    observations = {int(f): rows[rows[:, 0] == f, 2:4] for f in np.unique(rows[:, 0])}
    tracker = NativeTracker(predict, gate=args.gate, max_disp=args.max_disp)
    first, last = int(min(observations)), int(max(observations))
    for frame in range(first, last + 1):
        tracker.step(frame, observations.get(frame, np.empty((0, 2))))

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    n_out = n_track = 0
    with open(args.output, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "trackID", "x", "z", "v", "pha", "w", "a", "label"])
        for track in tracker.tracks:
            if len(track.observations) < args.min_points:
                continue
            n_track += 1
            for obs in track.observations:
                writer.writerow([obs.frame, track.identity, *obs.raw, 0, 0, 0, 0, 1])
                n_out += 1

    print(f"[grumt] gate={args.gate} tracks={n_track} points={n_out} "
          f"births={tracker.counts['births']} rejected={tracker.counts['rejected']} "
          f"network_pairs={tracker.counts['network_pairs']}")


if __name__ == "__main__":
    main()
