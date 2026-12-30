#!/usr/bin/env python3
"""Evolution E2 tests: controls must fail, known-good must pass.

No scored material: synthetic records + structural check only.
Fresh E2 seeds are derived after card freeze by evolution_e2/run_e2.py.
"""
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from evolution_e2.analyze_e2 import analyze, run_controls, signflip_p, _synthetic  # noqa: E402
from evolution_e2.analyze_e2 import derive_seeds  # noqa: E402
from evolution_e2.run_e2 import structural_check, constitution_files  # noqa: E402


class TestE2Controls(unittest.TestCase):
    def test_analyzer_controls(self):
        self.assertEqual(run_controls(), 0)

    def test_signflip_exact(self):
        self.assertAlmostEqual(signflip_p(8, 0), 1 / 256)
        self.assertEqual(signflip_p(0, 0), 1.0)
        self.assertGreater(signflip_p(7, 1), 0.025)  # must not pass B3

    def test_weak_advantage_keeps_unknown(self):
        seeds = list(range(200000, 200024))
        v = analyze(_synthetic(seeds, set(seeds[:7]), set()), seeds)
        self.assertFalse(v["overall"])

    def test_structural_separation(self):
        structural_check()  # asserts inside; raises on leak

    def test_constitution_coverage(self):
        files = constitution_files()
        for rel in ("docs/EVOLUTION-CARD-E2.md", "evolution_e2/run_e2.py",
                    "evolution_e2/analyze_e2.py", "nn/wrapper.py",
                    "world.py", "proofs/amended-v2/seeds.json"):
            self.assertIn(rel, files)

    def test_seed_derivation_range_unique(self):
        seeds = derive_seeds("0" * 64)
        self.assertEqual(len(seeds), 24)
        self.assertEqual(len(set(seeds)), 24)
        self.assertTrue(all(200000 <= s <= 299999 for s in seeds))


if __name__ == "__main__":
    unittest.main()
