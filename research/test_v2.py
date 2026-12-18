import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from .bench_geometry import evaluate
from .bench_skel import classify_curve_shape, fit_two_segment, two_segment_centerline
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

    def test_skel_two_segment_kinematics(self):
        zero = two_segment_centerline(0.0, 0.0)
        np.testing.assert_allclose(zero, 0.0, atol=1e-12)
        c_curve = sine_curve("C").scaled_to_cobb(20.0)
        s_curve = sine_curve("S").scaled_to_cobb(20.0)
        self.assertEqual(classify_curve_shape(c_curve), "C-like")
        self.assertEqual(classify_curve_shape(s_curve), "S-like")
        fit_c = fit_two_segment(c_curve)
        fit_s = fit_two_segment(s_curve)
        self.assertEqual(fit_c["failed"], 0)
        self.assertEqual(fit_s["failed"], 0)
        # 2-segment constant curvature fits a single C-curve much tighter than a symmetric S-curve
        self.assertLess(fit_c["rmse_mm"], fit_s["rmse_mm"])
