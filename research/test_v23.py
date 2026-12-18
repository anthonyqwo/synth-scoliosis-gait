"""Unit tests for V2.3 modules: E13 thorax coupling, E14 calibration, E17 curves."""
import unittest
import numpy as np

from synthgait.body import make_toy_body
from synthgait.curves import sine_curve
from .e13_thorax import fit_transfer_clean, surface_biomarkers, transfer_thorax
from .e14_calibrate import render_e14_silhouettes
from .e17_curves import _curve_kind, curve_morphology, matched_random_curve


class V23Tests(unittest.TestCase):
    def _straight_params(self):
        p = np.zeros((17, 6), dtype=np.float64)
        p[:, 1] = np.linspace(1.0, 0.0, 17)
        return p

    def test_e13_identity_and_biomarkers(self):
        body = make_toy_body()
        betas = np.zeros(10)
        p0 = self._straight_params()
        rest = body.shaped(betas)
        v0, j0 = transfer_thorax(body, betas, p0, rotation_gain=1.0)
        np.testing.assert_allclose(v0, rest, atol=1e-10)

        # Apply C-shaped coronal bend + thoracic axial twist.
        p1 = p0.copy()
        t = np.linspace(1.0, 0.0, 17)
        p1[:, 0] = 0.08 * np.sin(np.pi * t)
        p1[:, 5] = 0.25 * np.cos(np.pi * t)
        p1[:, 4] = 0.30 * np.sin(np.pi * t)
        v1, j1, gain, flips, bio = fit_transfer_clean(body, betas, p1, mode="E13")
        self.assertEqual(flips[-1], 0)
        self.assertGreater(gain, 0.0)
        self.assertGreater(bio["shoulder_mm"], 1.0)
        self.assertGreater(bio["max_shift_mm"], 5.0)
        self.assertTrue(all(np.isfinite(val) for val in bio.values()))

    def test_e14_calibrated_render_invariants(self):
        body = make_toy_body()
        rest = body.shaped(None)
        verts = np.repeat(rest[None, ...], 4, axis=0)
        profile = dict(
            band_ratio=[1.0] * 8,
            pad_pairs=[[0, 0], [0, 1]],
            pad_probs=[0.8, 0.2],
            edge_quantiles=np.linspace(1.0, 254.0, 256).tolist(),
            real_gray_fraction=0.02,
        )
        rng = np.random.default_rng(7)
        seq = render_e14_silhouettes(verts, body.faces, distance=3.0, profile=profile, rng=rng)
        self.assertEqual(seq.shape, (8, 64, 64))
        self.assertEqual(seq.dtype, np.uint8)
        self.assertTrue(seq.any(axis=(1, 2)).all())
        # Verify edge pixel fraction is close to target real_gray_fraction.
        gfrac = ((seq[:, :, 10:-10] > 0) & (seq[:, :, 10:-10] < 255)).mean()
        self.assertLess(gfrac, 0.05)

    def test_e17_matched_curves(self):
        rng = np.random.default_rng(123)
        c_s = sine_curve("S").scaled_to_cobb(25.0)
        c_c = sine_curve("C").scaled_to_cobb(25.0)
        self.assertEqual(_curve_kind(c_s), "S")
        self.assertEqual(_curve_kind(c_c), "C")
        for kind in ("C", "S"):
            r = matched_random_curve(kind, 22.0, mirror=False, rng=rng)
            self.assertAlmostEqual(r.cobb(), 22.0, delta=0.15)
            m = curve_morphology(r)
            self.assertGreater(m["max_lat_pct"], 0.0)
            self.assertGreater(m["peak_to_rms_slope"], 1.0)


if __name__ == "__main__":
    unittest.main()
