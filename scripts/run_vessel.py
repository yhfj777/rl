"""Run one method on vessel segments with the manuscript's inference settings."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("ppo", "grumt", "hungarian", "nn"), required=True)
    parser.add_argument("--level", choices=("clean", "mild", "medium", "hard"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--net", type=Path, help="External NetGRU source, required for GRU-MT.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--segments", type=int, default=8)
    args = parser.parse_args()
    if args.segments < 1:
        parser.error("--segments must be positive")
    if args.method in ("ppo", "grumt") and not args.checkpoint:
        parser.error("--checkpoint is required for learned methods")
    if args.method == "grumt" and not args.net:
        parser.error("--net is required for GRU-MT")
    cfg = json.loads((ROOT / "configs/vessel.json").read_text())
    level = cfg["levels"][args.level]
    inputs = [args.data / f"motion_seg{i:02d}.csv" for i in range(1, args.segments+1)]
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)
        if (args.output / path.name).exists():
            raise FileExistsError(args.output / path.name)
    args.output.mkdir(parents=True, exist_ok=True)
    for source in inputs:
        output = args.output / source.name
        if args.method == "ppo":
            command = [sys.executable, str(ROOT / "scripts/run.py"), "vessel", "evaluate",
                       "--checkpoint", str(args.checkpoint), "--data", str(source),
                       "--output", str(output), "--device", args.device,
                       "--output-mode", "confirmed", "--observation-truth-mode", "label_blind",
                       "--unconfirmed-single-hit-miss-frame-limit", "1",
                       "--unconfirmed-multi-hit-miss-frame-limit", "8",
                       "--confirmed-miss-frame-limit", str(level["confirmed_miss_limit"]),
                       "--spawn-target-active-factor", str(level["spawn_factor"])]
        elif args.method == "grumt":
            command = [sys.executable, str(ROOT / "baselines/grumt/run.py"),
                       "--checkpoint", str(args.checkpoint), "--net", str(args.net),
                       "--data", str(source), "--output", str(output), "--device", args.device]
            for key, value in cfg["grumt"].items():
                command.extend(["--" + key.replace("_", "-"), str(value)])
        else:
            command = [sys.executable, str(ROOT / "scripts/geom_baseline.py"),
                       "--method", args.method, "--data", str(source), "--output", str(output),
                       "--gate", str(cfg["geometric_gate"]), "--max-gap", str(cfg["geometric_max_gap"]),
                       "--min-points", str(cfg["geometric_min_points"])]
        subprocess.run(command, check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/score_vessel.py"),
                    "--gt", str(args.data), "--pred", str(args.output),
                    "--thr", str(level["match_radius"]), "--segs", f"1-{args.segments}",
                    "--name", f"{args.method}_{args.level}",
                    "--csv", str(args.output / "metrics.csv")], check=True)


if __name__ == "__main__":
    main()
