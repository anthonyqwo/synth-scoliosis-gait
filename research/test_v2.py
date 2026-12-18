import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from .bench_geometry import evaluate
from .bench_verse import analyze_centerline_ras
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

    def test_verse_centerline_metrics(self):
        # Straight vertical 400 mm T1->L5 spine in RAS+ (z decreasing from 400 to 0)
        z = np.linspace(400.0, 0.0, 17)
        straight = np.column_stack([np.zeros(17), np.zeros(17), z])
        m0 = analyze_centerline_ras(straight)
        self.assertEqual(m0["si_monotonic"], 1)
        self.assertAlmostEqual(m0["chord_length_mm"], 400.0, places=6)
        self.assertAlmostEqual(m0["gap_mean_mm"], 25.0, places=6)
        self.assertLess(m0["coronal_cobb_deg"], 1e-6)
        # Bent spine in coronal plane (X) should produce positive coronal Cobb
        bent = straight.copy()
        bent[:, 0] = 25.0 * np.sin(np.pi * np.linspace(0.0, 1.0, 17))
        m1 = analyze_centerline_ras(bent)
        self.assertGreater(m1["coronal_cobb_deg"], 15.0)
        self.assertGreater(m1["arc_length_mm"], m1["chord_length_mm"])
