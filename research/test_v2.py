import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from .bench_geometry import evaluate
from .drr_recovery import solve_drr_comparison, summarize_drr, verify_undeformed_projection
from .register import KEEP, fit, pose
from .warp import transform,alignment
from .source import frames
from synthgait.curves import sine_curve


class V2Tests(unittest.TestCase):
    def test_holdout_invariance(self):
        ctrl=np.zeros((9,6))
        ctrl[:,1]=np.linspace(1,0,9)
        template=np.tile([[[-.03,.02,0],[.03,.02,0],[.03,-.02,0],[-.03,-.02,0]]],(17,1,1))
        gt=pose(ctrl,template)[2]
        original=fit(gt,template,42)
        gt[~KEEP]=1000
        changed=fit(gt,template,42)
        np.testing.assert_allclose(original[0],changed[0])
        np.testing.assert_allclose(original[1][0][2],changed[1][0][2])

    def test_paired_warp(self):
        seq=np.zeros((3,64,64),np.uint8)
        seq[:,5:63,26:38]=255
        tracks=np.array([[32,32,16,36,v,12] for v in (-1,0,1)])
        zero,warp,_=transform(seq,tracks,sine_curve().scaled_to_cobb(40))
        np.testing.assert_array_equal(seq,zero)
        np.testing.assert_array_equal(seq[1],warp[1])
        np.testing.assert_array_equal(seq[:,48:],warp[:,48:])
        np.testing.assert_array_equal(np.sort(warp.ravel()),np.sort(seq.ravel()))
        self.assertFalse(np.array_equal(warp[0],warp[2]))

    def test_alignment_and_sampling(self):
        for n in [90,300]:
            self.assertEqual(frames(np.zeros((n,64,64))).shape,(30,64,44))
        with self.assertRaises(ValueError):
            alignment(np.zeros((300,64,64)),np.zeros((299,17,3)))

    def test_camera_yaw_zero_matches_baseline(self):
        base = list(evaluate(0, False, False))
        zero = list(evaluate(0, False, False, yaw_deg=0, camera_known=True))
        self.assertEqual(len(base), 2)
        self.assertEqual(len(zero), 2)
        for b_row, z_row in zip(base, zero):
            self.assertEqual(z_row['yaw_deg'], 0)
            self.assertEqual(z_row['camera_known'], 1)
            self.assertEqual(b_row['model'], z_row['model'])
            self.assertEqual(b_row['failed'], z_row['failed'])
            self.assertEqual(b_row['failed_starts'], z_row['failed_starts'])
            for key in ('cost', 'held_pct', 'center_mm', 'rotation_deg', 'axial_deg'):
                self.assertAlmostEqual(b_row[key], z_row[key], places=12)

    def test_camera_yaw_holdout_invariance(self):
        ctrl = np.zeros((9, 6))
        ctrl[:, 1] = np.linspace(1, 0, 9)
        template = np.tile([[[-.03, .02, 0], [.03, .02, 0], [.03, -.02, 0], [-.03, -.02, 0]]], (17, 1, 1))
        cam = Rotation.from_euler('y', 10, degrees=True).as_matrix()
        gt = pose(ctrl, template, camera=cam)[2]
        original = fit(gt, template, 42, camera=cam)
        gt[~KEEP] = 1000
        changed = fit(gt, template, 42, camera=cam)
        np.testing.assert_allclose(original[0], changed[0])
        np.testing.assert_allclose(original[1][0][2], changed[1][0][2])

    def test_drr_recovery_synthetic_comparison(self):
        rng = np.random.default_rng(7)
        pts0 = rng.uniform(-0.035, 0.035, size=(17, 64, 3)).astype(np.float32)
        mu0 = rng.uniform(0.8, 2.2, size=(17, 64)).astype(np.float32)
        pts1 = (pts0 * np.array([1.08, 0.94, 1.05], dtype=np.float32))
        mu1 = np.clip(mu0 * 0.95 + 0.05, 0.5, 2.5).astype(np.float32)
        chk = verify_undeformed_projection(pts0, mu0, device="cpu")
        self.assertGreater(chk["fg_frac"], 0.05)
        rows = solve_drr_comparison(pts0, mu0, 420.0, pts1, mu1, 450.0, device="cpu", quick=True)
        # 1 seed x 2 modes x 3 yaws x 2 losses = 12 rows
        self.assertEqual(len(rows), 12)
        self.assertEqual({r["loss_type"] for r in rows}, {"mask", "density"})
        self.assertEqual({r["template_mode"] for r in rows}, {"same", "cross"})
        self.assertEqual(sum(r["failed"] for r in rows), 0)
        summary = summarize_drr(rows)
        self.assertTrue(all("img_ncc_mean" in s and "elapsed_sec_mean" in s for s in summary))
