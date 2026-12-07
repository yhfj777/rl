"""Verify the files required for a selected manuscript experiment."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/assets.json")
    parser.add_argument("--group", required=True,
                        help="Asset group listed in docs/assets.md.")
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        entries = [e for e in manifest["assets"] if args.group in e["groups"]]
        if not entries:
            parser.error("No assets found for group: " + args.group)
        checked = []
        for entry in entries:
            path = (root / entry["path"]).resolve()
            if root != path and root not in path.parents:
                parser.error("Asset path is outside root: " + entry["path"])
            expected = entry["sha256"]
            if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
                parser.error("Invalid SHA-256 for " + entry["path"])
            checked.append((entry, path))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    failures = 0
    for entry, path in checked:
        if not path.is_file():
            print("MISSING", entry["path"])
            failures += 1
            continue
        digest = hashlib.sha256()
        try:
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
        except OSError as error:
            print("UNREADABLE", entry["path"], str(error))
            failures += 1
            continue
        valid = digest.hexdigest() == entry["sha256"]
        print("OK" if valid else "MISMATCH", entry["path"])
        failures += int(not valid)
    print(f"{len(checked) - failures}/{len(checked)} files verified")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
