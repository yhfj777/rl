"""Create a small deterministic tracking example for installation checks."""
import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/example"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "motion_seg01.csv"
    if path.exists():
        raise FileExistsError(path)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        for frame in range(24):
            for identity in range(1, 5):
                writer.writerow([frame, identity, 20*identity + .3*frame,
                                 20*identity + .1*frame, .32, 0, 1, 1, 1])
            if frame % 4 == 0:
                writer.writerow([frame, 0, 180+frame*5, -50, 0, 0, 0, 0, 0])
    print(path)


if __name__ == "__main__":
    main()
