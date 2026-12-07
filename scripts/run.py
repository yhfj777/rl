"""Launch one runtime with an isolated import path."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = {
    "train": "train.py",
    "evaluate": "evaluate.py",
    "score": "evaluate_predictions_csv.py",
    "hungarian": "hungarian_baseline_aligned.py",
    "nearest-neighbor": "nearest_neighbor_baseline_aligned.py",
    "test": None,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", choices=("initialization", "paper", "vessel"))
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    extra = args.arguments
    if extra[:1] == ["--"]:
        extra = extra[1:]
    engine = ROOT / "engines" / args.runtime
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(engine), str(ROOT / "experiments")])
    env["PYTHONIOENCODING"] = "utf-8"
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "2")
    env["MKL_NUM_THREADS"] = env.get("MKL_NUM_THREADS", "2")
    if args.command == "test":
        command = [sys.executable, "-m", "pytest", "tests", *extra]
        cwd = engine
    else:
        command = [sys.executable, str(engine / COMMANDS[args.command]), *extra]
        cwd = Path.cwd()
    return subprocess.call(command, cwd=cwd, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
