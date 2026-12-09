"""Tests for plugin manifest validation and skill front matter."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parent.parent


class TestManifests(unittest.TestCase):
    """Run tools/check_manifests.py and assert all manifests and skill metadata pass."""

    def test_check_manifests_cli_passes(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(PLUGIN_ROOT / "tools" / "check_manifests.py")],
            cwd=str(PLUGIN_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
        self.assertIn("MANIFESTS OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
