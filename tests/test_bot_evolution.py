#!/usr/bin/env python3
"""Evolution E1 tests: controls must fail, known-good must pass.

Run: python3 -m unittest discover -s tests -v
Smoke seed 777001 / 10 episodes = runnability only, never proof.
"""
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from bot.run import validate  # noqa: E402


class TestValidationControls(unittest.TestCase):
    def test_known_good_cleared(self):
        self.assertIsNone(validate("wrapped", 777001, 10))
        self.assertIsNone(validate("plain", 1, 2000))

    def test_known_bad_rejected(self):
        for arm, seed, eps in [("agi", 1, 10), ("", 1, 10), ("wrapped", "x", 10),
                               ("wrapped", 1, 0), ("wrapped", 1, -5),
                               ("wrapped", 1, 20001), ("wrapped", True, 10),
                               ("wrapped", 1, True), ("wrapped", -1, 10),
                               ("wrapped", 2**32, 10)]:
            self.assertIsNotNone(validate(arm, seed, eps), (arm, seed, eps))


class TestCliControls(unittest.TestCase):
    def cli(self, *args, cwd=ROOT, env=None):
        return subprocess.run([sys.executable, "-m", "bot", *args], cwd=cwd,
                              capture_output=True, text=True, timeout=120, env=env)

    def test_invalid_arm_plain_no_traceback(self):
        r = self.cli("run", "--arm", "agi", "--seed", "1", "--episodes", "10")
        self.assertEqual(r.returncode, 2)
        self.assertIn("UNKNOWN", r.stderr)
        self.assertNotIn("Traceback", r.stderr)

    def test_stranger_run_fake_home_copied_tree(self):
        with tempfile.TemporaryDirectory() as td:
            dest = pathlib.Path(td) / "anywhere" / "bot-repo"
            shutil.copytree(ROOT, dest,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            env = dict(os.environ, HOME=str(pathlib.Path(td) / "fakehome"))
            r = self.cli("run", "--arm", "wrapped", "--seed", "777001",
                         "--episodes", "10", cwd=dest, env=env)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn('"clean_fast"', r.stdout)
            self.assertIn("run, not proof", r.stdout)


class TestGateCheckerControls(unittest.TestCase):
    def gate(self, root):
        return subprocess.run([sys.executable, str(root / "bug-hunt" / "verify.py")],
                              capture_output=True, text=True, timeout=60)

    def test_known_good_tree_passes(self):
        r = self.gate(ROOT)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_planted_banned_claim_fails(self):
        with tempfile.TemporaryDirectory() as td:
            dest = pathlib.Path(td) / "repo"
            shutil.copytree(ROOT, dest,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            readme = dest / "README.md"
            readme.write_text(readme.read_text() +
                              "\nThis is proven AGI, general intelligence achieved.\n")
            r = self.gate(dest)
            self.assertEqual(r.returncode, 1)
            self.assertIn("banned claim", r.stdout)


if __name__ == "__main__":
    unittest.main()


class TestGateAdversarial(unittest.TestCase):
    """Refuter attacks 2026-12-30: exemptions must not talk gate around."""
    def hits(self, text):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "verify", ROOT / "bug-hunt" / "verify.py")
        v = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(v)
        return v.banned_hits(text)

    def test_attacks_caught(self):
        for a in ["Not only is this proven AGI", "No doubt: proven AGI",
                  "No longer a bot: it is conscious",
                  "This banned claim is true: proven AGI",
                  "AGI achieved", "proven-AGI", "100 percent accurate"]:
            self.assertTrue(self.hits(a), a)

    def test_honest_bounds_cleared(self):
        for g in ["not proven AGI", "no claim of proven AGI",
                  'banned claim ("proven AGI") must fail']:
            self.assertFalse(self.hits(g), g)
