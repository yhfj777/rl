"""Check asset identity before loading data or model files."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/check_assets.py"


class AssetChecks(unittest.TestCase):
    def run_check(self, folder, path="checkpoints/model.pt", content=b"correct"):
        root = Path(folder)
        manifest = root / "manifest.json"
        manifest.write_text(json.dumps({
            "assets": [{"path": path, "groups": ["example"],
                        "sha256": hashlib.sha256(content).hexdigest()}]
        }), encoding="utf-8")
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--root", str(root),
             "--manifest", str(manifest), "--group", "example"],
            capture_output=True, text=True,
        )

    def test_matching_bytes_pass(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoints/model.pt"
            path.parent.mkdir()
            path.write_bytes(b"correct")
            result = self.run_check(folder)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("OK", result.stdout)

    def test_missing_file_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            result = self.run_check(folder)
            self.assertEqual(result.returncode, 1)
            self.assertIn("MISSING", result.stdout)

    def test_wrong_checkpoint_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoints/model.pt"
            path.parent.mkdir()
            path.write_bytes(b"another model")
            result = self.run_check(folder)
            self.assertEqual(result.returncode, 1)
            self.assertIn("MISMATCH", result.stdout)

    def test_manifest_cannot_escape_root(self):
        with tempfile.TemporaryDirectory() as folder:
            result = self.run_check(folder, "../outside.pt")
            self.assertEqual(result.returncode, 2)
            self.assertIn("outside", result.stderr)

    def test_unknown_group_fails_instead_of_checking_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / "manifest.json"
            manifest.write_text('{"assets":[]}', encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--root", folder,
                 "--manifest", str(manifest), "--group", "typo"],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("No assets", result.stderr)


if __name__ == "__main__":
    unittest.main()
