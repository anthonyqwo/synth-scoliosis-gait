"""Unit tests for rigid-link COCO-17 biomechanical pose projection & DRF representation."""
import unittest

import numpy as np

from .pose_biomech import (
    RIGID_BONES,
    compute_raw_pav,
    fit_pav_scaler,
    project_e13_pose,
    render_skeleton_map,
    transform_pav,
)


def _dummy_pose_and_track(T: int = 24):
    # Plausible upright human COCO-17 skeleton in pixel coords
    base = np.array([
        [100.0, 40.0, 0.95],   # 0 nose
        [96.0, 36.0, 0.95],    # 1 L eye
        [104.0, 36.0, 0.95],   # 2 R eye
        [92.0, 39.0, 0.92],    # 3 L ear
        [108.0, 39.0, 0.92],   # 4 R ear
        [82.0, 75.0, 0.98],    # 5 L shoulder
        [118.0, 75.0, 0.98],   # 6 R shoulder
        [74.0, 115.0, 0.95],   # 7 L elbow
        [126.0, 115.0, 0.95],  # 8 R elbow
        [72.0, 150.0, 0.93],   # 9 L wrist
        [128.0, 150.0, 0.93],  # 10 R wrist
        [88.0, 155.0, 0.98],   # 11 L hip
        [112.0, 155.0, 0.98],  # 12 R hip
        [87.0, 210.0, 0.97],   # 13 L knee
        [113.0, 210.0, 0.97],  # 14 R knee
        [86.0, 265.0, 0.96],   # 15 L ankle
        [114.0, 265.0, 0.96],  # 16 R ankle
    ], dtype=np.float64)
    pose = np.repeat(base[None, :, :], T, axis=0)
    # Slight smooth walking sway
    phase = np.linspace(0, 2 * np.pi, T)
    pose[:, 13, 0] += 3.0 * np.sin(phase)
    pose[:, 14, 0] -= 3.0 * np.sin(phase)
    track = np.zeros((T, 6), dtype=np.float64)
    track[:, 4] = np.cos(np.linspace(0, np.pi, T))  # smooth front -> side -> back view
    return pose, track


class PoseBiomechTests(unittest.TestCase):
    def test_zero_warp_identity(self):
        pose, track = _dummy_pose_and_track()
        straight = np.zeros((17, 6), dtype=np.float64)
        straight[:, 1] = np.linspace(1.0, 0.0, 17)
        out, diag = project_e13_pose(pose, track, straight)
        np.testing.assert_array_equal(out, pose)
        self.assertEqual(diag["max_shift_norm"], 0.0)

    def test_rigid_bone_length_invariance(self):
        pose, track = _dummy_pose_and_track()
        # Strong positive C-curve (~35 deg Cobb)
        t = np.linspace(1.0, 0.0, 17)
        params = np.zeros((17, 6), dtype=np.float64)
        params[:, 1] = t
        params[:, 0] = 0.14 * np.sin(np.pi * t)
        params[:, 5] = 0.30 * np.cos(np.pi * t)
        out, diag = project_e13_pose(pose, track, params, gain_shift=0.35, gain_roll=0.30)
        self.assertGreater(diag["max_shift_norm"], 0.01)
        self.assertGreater(diag["mean_sh_tilt_deg"], 0.5)
        for a, b in RIGID_BONES:
            d0 = np.linalg.norm(pose[:, a, :2] - pose[:, b, :2], axis=1)
            d1 = np.linalg.norm(out[:, a, :2] - out[:, b, :2], axis=1)
            rel_err = np.max(np.abs(d1 - d0) / np.maximum(d0, 1e-6))
            self.assertLess(rel_err, 5e-3, f"Bone {a}-{b} exceeded 0.5% error: {rel_err}")

    def test_pav_and_skeleton_map_pipeline(self):
        pose, _ = _dummy_pose_and_track(T=12)
        pav1 = compute_raw_pav(pose)
        self.assertEqual(pav1.shape, (8, 3))
        self.assertTrue(np.isfinite(pav1).all())
        pav2 = pav1 + 0.5
        lo, span = fit_pav_scaler([pav1, pav2])
        s1 = transform_pav(pav1, lo, span)
        s2 = transform_pav(pav2, lo, span)
        self.assertEqual(s1.shape, (8, 3))
        self.assertTrue((s1 >= 0.0).all() and (s2 <= 1.0).all())
        smap = render_skeleton_map(pose[:6], out_size=64, sigma=2.0)
        self.assertEqual(smap.shape, (6, 2, 64, 64))
        self.assertEqual(smap.dtype, np.uint8)
        self.assertGreater(int(smap[:, 0].max()), 150)
        self.assertGreater(int(smap[:, 1].max()), 150)


if __name__ == "__main__":
    unittest.main()
