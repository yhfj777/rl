"""Generate stress_v2 datasets that target long-horizon tracking decisions.

The first stress generator mostly increased missing observations and random
noise.  This version deliberately creates cases where local nearest-neighbor
association is ambiguous: same-frame dense valid points, near-track false
positives, short gaps, and local crossing-like distractors.

It writes train/val/test CSVs plus an audit summary so data quality can be
checked before running expensive PPO training.
"""

import argparse
import csv
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

GRID_CELL = 16.0


@dataclass
class Row:
    frame: int
    track: int
    x: float
    z: float
    v: float
    pha: float
    w: float
    a: float
    label: int

    def to_csv_row(self) -> List[object]:
        return [
            self.frame,
            self.track,
            f"{self.x:.6f}",
            f"{self.z:.6f}",
            f"{self.v:.6f}",
            f"{self.pha:.6f}",
            f"{self.w:.6f}",
            f"{self.a:.6f}",
            self.label,
        ]


VARIANTS = [
    {
        "name": "mild_dense15_gap2",
        "noise_ratio": 0.15,
        "drop_span": 2,
        "drop_track_prob": 0.10,
        "jitter_sigma": 0.35,
        "kink_prob": 0.08,
        "kink_sigma": 0.9,
        "near_noise_fraction": 0.60,
        "near_noise_radius": 4.5,
        "distractor_fraction": 0.030,
        "distractor_radius": 5.5,
        "target_vv_close8": 0.15,
        "densify_max_fraction": 0.12,
    },
    {
        "name": "medium_dense25_gap4",
        "noise_ratio": 0.25,
        "drop_span": 4,
        "drop_track_prob": 0.18,
        "jitter_sigma": 0.70,
        "kink_prob": 0.15,
        "kink_sigma": 1.6,
        "near_noise_fraction": 0.70,
        "near_noise_radius": 5.0,
        "distractor_fraction": 0.060,
        "distractor_radius": 6.0,
        "target_vv_close8": 0.25,
        "densify_max_fraction": 0.18,
    },
    {
        "name": "hard_dense35_gap5",
        "noise_ratio": 0.35,
        "drop_span": 5,
        "drop_track_prob": 0.25,
        "jitter_sigma": 1.00,
        "kink_prob": 0.22,
        "kink_sigma": 2.2,
        "near_noise_fraction": 0.80,
        "near_noise_radius": 5.5,
        "distractor_fraction": 0.090,
        "distractor_radius": 6.5,
        "target_vv_close8": 0.35,
        "densify_max_fraction": 0.24,
    },
]


def load_raw_csv(path: Path) -> List[Row]:
    rows: List[Row] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        for raw in reader:
            if not raw:
                continue
            try:
                rows.append(Row(
                    frame=int(float(raw[0])),
                    track=int(float(raw[1])),
                    x=float(raw[2]),
                    z=float(raw[3]),
                    v=float(raw[4]),
                    pha=float(raw[5]),
                    w=float(raw[6]),
                    a=float(raw[7]),
                    label=int(float(raw[8])),
                ))
            except (IndexError, ValueError):
                continue
    return rows


def write_raw_csv(path: Path, rows: Iterable[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        for row in rows:
            writer.writerow(row.to_csv_row())


def target_noise_count(valid_count: int, target_ratio: float) -> int:
    return int(math.ceil(valid_count * target_ratio / max(1e-9, 1.0 - target_ratio)))


def sample_feature(rng: random.Random, rows: List[Row], attr: str, default: float) -> float:
    return getattr(rng.choice(rows), attr) if rows else default


def grouped_valid(rows: List[Row]) -> Dict[int, List[Row]]:
    grouped: Dict[int, List[Row]] = defaultdict(list)
    for row in rows:
        if row.label == 1:
            grouped[row.track].append(row)
    for track_rows in grouped.values():
        track_rows.sort(key=lambda item: item.frame)
    return dict(grouped)


def make_degraded_valid(rows: List[Row], cfg: dict, rng: random.Random) -> Tuple[List[Row], dict]:
    stats = {"drop_tracks": 0, "drop_points": 0, "kink_tracks": 0}
    kept: List[Row] = []
    for _track, track_rows in grouped_valid(rows).items():
        remove_mask = [False] * len(track_rows)
        if rng.random() < cfg["drop_track_prob"] and len(track_rows) > cfg["drop_span"] + 1:
            stats["drop_tracks"] += 1
            start = rng.randint(0, len(track_rows) - cfg["drop_span"] - 1)
            for idx in range(start, start + cfg["drop_span"]):
                remove_mask[idx] = True
                stats["drop_points"] += 1

        kink_start = None
        kink_shift = (0.0, 0.0)
        if rng.random() < cfg["kink_prob"] and len(track_rows) > 3:
            stats["kink_tracks"] += 1
            kink_start = rng.randint(1, len(track_rows) - 2)
            angle = rng.uniform(0.0, 2.0 * math.pi)
            magnitude = abs(rng.gauss(cfg["kink_sigma"], cfg["kink_sigma"] * 0.35))
            kink_shift = (math.cos(angle) * magnitude, math.sin(angle) * magnitude)

        for idx, row in enumerate(track_rows):
            if remove_mask[idx]:
                continue
            x = row.x + rng.gauss(0.0, cfg["jitter_sigma"])
            z = row.z + rng.gauss(0.0, cfg["jitter_sigma"])
            if kink_start is not None and idx >= kink_start:
                x += kink_shift[0]
                z += kink_shift[1]
            kept.append(Row(row.frame, row.track, x, z, row.v, row.pha, row.w, row.a, 1))
    return kept, stats


def add_same_frame_distractors(valid_rows: List[Row], cfg: dict, rng: random.Random) -> Tuple[List[Row], int]:
    """Add label=1 distractor tracks close to existing valid points.

    These are legitimate GT tracks, not noise. They increase local ambiguity for
    NN/Hungarian while keeping the evaluation label-consistent.
    """
    count = int(round(len(valid_rows) * cfg["distractor_fraction"]))
    if count <= 0:
        return [], 0
    next_track = max(row.track for row in valid_rows) + 1
    rows: List[Row] = []
    anchors = rng.sample(valid_rows, k=min(count, len(valid_rows)))
    for anchor in anchors:
        angle = rng.uniform(0.0, 2.0 * math.pi)
        radius = rng.uniform(1.5, cfg["distractor_radius"])
        rows.append(Row(
            frame=anchor.frame,
            track=next_track,
            x=anchor.x + math.cos(angle) * radius,
            z=anchor.z + math.sin(angle) * radius,
            v=anchor.v,
            pha=anchor.pha,
            w=anchor.w,
            a=anchor.a,
            label=1,
        ))
        next_track += 1
    return rows, len(rows)


def add_near_track_noise(
    valid_rows: List[Row],
    original_noise: List[Row],
    cfg: dict,
    rng: random.Random,
) -> Tuple[List[Row], int]:
    desired_noise = target_noise_count(len(valid_rows), cfg["noise_ratio"])
    new_noise_needed = max(0, desired_noise)
    near_total = int(round(new_noise_needed * cfg["near_noise_fraction"]))
    scatter_total = max(0, new_noise_needed - near_total)

    x_min = min(row.x for row in valid_rows)
    x_max = max(row.x for row in valid_rows)
    z_min = min(row.z for row in valid_rows)
    z_max = max(row.z for row in valid_rows)
    frames = sorted({row.frame for row in valid_rows})

    rows: List[Row] = []
    noise_track = -1
    for _ in range(near_total):
        anchor = rng.choice(valid_rows)
        angle = rng.uniform(0.0, 2.0 * math.pi)
        radius = abs(rng.gauss(cfg["near_noise_radius"] * 0.55, cfg["near_noise_radius"] * 0.25))
        rows.append(Row(
            frame=anchor.frame,
            track=noise_track,
            x=anchor.x + math.cos(angle) * radius,
            z=anchor.z + math.sin(angle) * radius,
            v=sample_feature(rng, original_noise, "v", anchor.v),
            pha=sample_feature(rng, original_noise, "pha", anchor.pha),
            w=sample_feature(rng, original_noise, "w", anchor.w),
            a=sample_feature(rng, original_noise, "a", anchor.a),
            label=0,
        ))
        noise_track -= 1

    for _ in range(scatter_total):
        rows.append(Row(
            frame=rng.choice(frames),
            track=noise_track,
            x=rng.uniform(x_min, x_max),
            z=rng.uniform(z_min, z_max),
            v=sample_feature(rng, original_noise, "v", sample_feature(rng, valid_rows, "v", 0.0)),
            pha=sample_feature(rng, original_noise, "pha", sample_feature(rng, valid_rows, "pha", 0.0)),
            w=sample_feature(rng, original_noise, "w", sample_feature(rng, valid_rows, "w", 0.0)),
            a=sample_feature(rng, original_noise, "a", sample_feature(rng, valid_rows, "a", 0.0)),
            label=0,
        ))
        noise_track -= 1
    return rows, len(rows)


def generate_variant(base_rows: List[Row], cfg: dict, rng: random.Random) -> Tuple[List[Row], dict]:
    original_noise = [row for row in base_rows if row.label == 0]
    valid_rows, stats = make_degraded_valid(base_rows, cfg, rng)
    distractors, distractor_count = add_same_frame_distractors(valid_rows, cfg, rng)
    valid_plus = valid_rows + distractors
    noise_rows, noise_count = add_near_track_noise(valid_plus, original_noise, cfg, rng)
    rows = valid_plus + noise_rows
    rows.sort(key=lambda row: (row.frame, row.track, row.label))
    stats.update({
        "distractor_valid_points": distractor_count,
        "new_noise_points": noise_count,
    })
    return rows, stats


def percentile(values: List[float], p: float) -> float:
    if not values:
        return float("nan")
    values = sorted(values)
    return values[min(len(values) - 1, int((len(values) - 1) * p / 100.0))]


def build_grid(points: List[Row]) -> Dict[Tuple[int, int], List[Tuple[int, Row]]]:
    grid: Dict[Tuple[int, int], List[Tuple[int, Row]]] = defaultdict(list)
    for idx, row in enumerate(points):
        grid[(math.floor(row.x / GRID_CELL), math.floor(row.z / GRID_CELL))].append((idx, row))
    return grid


def nearby_grid_rows(grid: Dict[Tuple[int, int], List[Tuple[int, Row]]], x: float, z: float):
    cell_x = math.floor(x / GRID_CELL)
    cell_z = math.floor(z / GRID_CELL)
    for dx in (-1, 0, 1):
        for dz in (-1, 0, 1):
            yield from grid.get((cell_x + dx, cell_z + dz), [])


def close_ratio(rows: List[Row], threshold: float, labels: Tuple[int, int]) -> float:
    by_frame: Dict[int, List[Row]] = defaultdict(list)
    for row in rows:
        if row.label in labels:
            by_frame[row.frame].append(row)
    total = 0
    close = 0
    for points in by_frame.values():
        left = [row for row in points if row.label == labels[0]]
        right = [row for row in points if row.label == labels[1]]
        right_grid = build_grid(right)
        if labels[0] == labels[1]:
            total += len(left)
            for i, row in enumerate(left):
                best = float("inf")
                for j, other in nearby_grid_rows(right_grid, row.x, row.z):
                    if i == j:
                        continue
                    dist = math.hypot(row.x - other.x, row.z - other.z)
                    if dist < best:
                        best = dist
                close += best <= threshold
        else:
            total += len(left)
            for row in left:
                best = float("inf")
                for _j, other in nearby_grid_rows(right_grid, row.x, row.z):
                    dist = math.hypot(row.x - other.x, row.z - other.z)
                    if dist < best:
                        best = dist
                close += best <= threshold
    return close / max(1, total)


def audit_rows(split: str, variant: str, rows: List[Row], generation_stats: dict) -> dict:
    valid = [row for row in rows if row.label == 1]
    noise = [row for row in rows if row.label == 0]
    grouped = grouped_valid(rows)
    displacements: List[float] = []
    gaps: List[int] = []
    accels: List[float] = []
    for track_rows in grouped.values():
        prev_vel = None
        for left, right in zip(track_rows, track_rows[1:]):
            dt = max(1, right.frame - left.frame)
            dx = right.x - left.x
            dz = right.z - left.z
            displacements.append(math.hypot(dx, dz))
            gaps.append(dt - 1)
            vel = (dx / dt, dz / dt)
            if prev_vel is not None:
                accels.append(math.hypot(vel[0] - prev_vel[0], vel[1] - prev_vel[1]))
            prev_vel = vel

    frames = {row.frame for row in rows}
    audit = {
        "split": split,
        "variant": variant,
        "rows": len(rows),
        "valid": len(valid),
        "noise": len(noise),
        "noise_ratio": len(noise) / max(1, len(rows)),
        "tracks": len(grouped),
        "frames": len(frames),
        "avg_valid_per_frame": len(valid) / max(1, len(frames)),
        "gap_rate": sum(gap > 0 for gap in gaps) / max(1, len(gaps)),
        "gap_gt1_rate": sum(gap > 1 for gap in gaps) / max(1, len(gaps)),
        "max_gap": max(gaps) if gaps else 0,
        "disp_p95": percentile(displacements, 95),
        "disp_p99": percentile(displacements, 99),
        "accel_p90": percentile(accels, 90),
        "vv_close8": close_ratio(rows, 8.0, (1, 1)),
        "noise_close8": close_ratio(rows, 8.0, (0, 1)),
    }
    audit.update(generation_stats)
    return audit


def write_audit(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "split", "variant", "rows", "valid", "noise", "noise_ratio", "tracks", "frames",
        "avg_valid_per_frame", "gap_rate", "gap_gt1_rate", "max_gap", "disp_p95",
        "disp_p99", "accel_p90", "vv_close8", "noise_close8", "drop_tracks",
        "drop_points", "kink_tracks", "distractor_valid_points", "new_noise_points",
        "path",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate stress_v2 train/val/test datasets and audit stats.")
    parser.add_argument("--train-data", default="data/frontend_sim/train_tracks.csv")
    parser.add_argument("--val-data", default="data/frontend_sim/val_tracks.csv")
    parser.add_argument("--test-data", default="data/frontend_sim/test_tracks.csv")
    parser.add_argument("--out-dir", default="data/frontend_sim/stress_v2")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    split_paths = {
        "train": Path(args.train_data),
        "val": Path(args.val_data),
        "test": Path(args.test_data),
    }
    out_dir = Path(args.out_dir)
    audit: List[dict] = []

    for split_idx, (split, path) in enumerate(split_paths.items()):
        base_rows = load_raw_csv(path)
        if not base_rows:
            raise ValueError(f"No rows loaded from {path}")
        for variant_idx, cfg in enumerate(VARIANTS):
            rng = random.Random(args.seed + split_idx * 1009 + variant_idx * 131)
            rows, stats = generate_variant(base_rows, cfg, rng)
            output_path = out_dir / cfg["name"] / f"{split}_tracks.csv"
            write_raw_csv(output_path, rows)
            audit_row = audit_rows(split, cfg["name"], rows, stats)
            audit_row["path"] = str(output_path)
            audit.append(audit_row)
            print(
                f"[done] {split}/{cfg['name']}: rows={len(rows)} "
                f"noise={audit_row['noise_ratio']:.3f} vv_close8={audit_row['vv_close8']:.3f} "
                f"noise_close8={audit_row['noise_close8']:.3f} max_gap={audit_row['max_gap']}"
            )

    audit_path = out_dir / "audit_summary.csv"
    write_audit(audit_path, audit)
    print(f"Audit saved to: {audit_path}")


if __name__ == "__main__":
    main()
