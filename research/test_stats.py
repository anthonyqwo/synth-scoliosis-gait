"""Unit tests for STAT-01 paired McNemar, bootstrap, and seed t-test utilities."""
import unittest

import numpy as np

from .stats_analysis import mcnemar_exact, paired_bootstrap


class StatsAnalysisTests(unittest.TestCase):
    def test_mcnemar_exact_symmetric_and_asymmetric(self):
        yt = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2, 2])
        # Identical predictions -> p = 1.0
        same = mcnemar_exact(yt, yt, yt)
        self.assertEqual(same["n_discordant"], 0)
        self.assertAlmostEqual(same["mcnemar_exact_p"], 1.0)
        # 10 A-only wins vs 0 B-only wins -> p = 2 * 0.5^10 = 1/512
        pa = yt.copy()
        pb = (yt + 1) % 3
        asym = mcnemar_exact(yt, pa, pb)
        self.assertEqual(asym["n_a_only_correct"], 10)
        self.assertEqual(asym["n_b_only_correct"], 0)
        self.assertAlmostEqual(asym["mcnemar_exact_p"], 2.0 / 1024.0, places=8)

    def test_paired_bootstrap_deterministic_and_directional(self):
        rng = np.random.default_rng(0)
        yt = np.repeat([0, 1, 2], 40)
        pa = yt.copy()
        pb = yt.copy()
        # Corrupt 20 samples in B only
        pb[::6] = (pb[::6] + 1) % 3
        r1 = paired_bootstrap(yt, pa, pb, n_boot=500, seed=7)
        r2 = paired_bootstrap(yt, pa, pb, n_boot=500, seed=7)
        self.assertEqual(r1, r2)
        self.assertGreater(r1["macro_f1_diff_pp"], 10.0)
        self.assertGreater(r1["macro_f1_ci95_lo"], 0.0)
        self.assertLess(r1["macro_f1_boot_p"], 0.01)


if __name__ == "__main__":
    unittest.main()
