import inspect
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from .bench_geometry import evaluate
from .bench_skel import classify_curve_shape, fit_two_segment, two_segment_centerline
from .bench_verse import analyze_centerline_ras
from .ct_recovery import OCTANTS, solve_leave_one_out, solve_recovery, summarize_rows, verify_octant_correspondence
from .drr_recovery import (
    DET_H,
    DET_W,
    estimate_initial_controls,
    solve_drr_comparison,
    solve_drr_leave_one_out,
    summarize_drr,
    verify_undeformed_projection,
)
from .e17_ct_drr import curve_to_ctrl, select_paired_curves, solve_e17_ct_drr, summarize_e17_ct
from .register import KEEP, fit, pose
from .warp import transform,alignment
from .source import frames
from synthgait.curves import SpineCurve, sine_curve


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
        self.assertLess(fit_c["rmse_mm"], fit_s["rmse_mm"])

    def test_verse_centerline_metrics(self):
        z = np.linspace(400.0, 0.0, 17)
        straight = np.column_stack([np.zeros(17), np.zeros(17), z])
        m0 = analyze_centerline_ras(straight)
        self.assertEqual(m0["si_monotonic"], 1)
        self.assertAlmostEqual(m0["chord_length_mm"], 400.0, places=6)
        self.assertAlmostEqual(m0["gap_mean_mm"], 25.0, places=6)
        self.assertLess(m0["coronal_cobb_deg"], 1e-6)
        bent = straight.copy()
        bent[:, 0] = 25.0 * np.sin(np.pi * np.linspace(0.0, 1.0, 17))
        m1 = analyze_centerline_ras(bent)
        self.assertGreater(m1["coronal_cobb_deg"], 15.0)
        self.assertGreater(m1["arc_length_mm"], m1["chord_length_mm"])

    def test_ct_recovery_synthetic_templates(self):
        rng = np.random.default_rng(0)
        base = rng.uniform(-0.04, 0.04, size=(17, 8, 3))
        cross = base * np.array([1.1, 0.9, 1.05])
        rows = solve_recovery(base, cross, ref_length_mm=420.0, device="cpu", quick=True)
        self.assertEqual(len(rows), 6)
        self.assertEqual(sum(r["failed"] for r in rows), 0)
        self.assertEqual({r["template_mode"] for r in rows}, {"same", "cross"})
        self.assertEqual({r["yaw_deg"] for r in rows}, {-10, 0, 10})

    def test_ct_recovery_leave_one_out(self):
        t0 = np.tile(OCTANTS * np.array([0.04, 0.03, 0.05]), (17, 1, 1))
        t1 = t0 * np.array([1.08, 0.94, 1.03])
        t2 = t0 * np.array([0.93, 1.06, 0.97])
        for tpl in (t0, t1, t2):
            self.assertAlmostEqual(verify_octant_correspondence(tpl), 1.0)
        rows = solve_leave_one_out([t0, t1, t2], [410.0, 440.0, 470.0], device="cpu", quick=True)
        self.assertEqual(len(rows), 27)
        self.assertEqual(sum(r["template_mode"] == "same" for r in rows), 9)
        self.assertEqual(sum(r["template_mode"] == "cross" for r in rows), 18)
        self.assertEqual(sum(r["failed"] for r in rows), 0)
        summary = summarize_rows(rows)
        self.assertTrue(all("axial_deg_sd" in s and "axial_deg_iqr" in s and "fail_rate" in s for s in summary))

    def test_drr_recovery_synthetic_comparison(self):
        rng = np.random.default_rng(7)
        pts0 = rng.uniform(-0.035, 0.035, size=(17, 64, 3)).astype(np.float32)
        mu0 = rng.uniform(0.8, 2.2, size=(17, 64)).astype(np.float32)
        pts1 = (pts0 * np.array([1.08, 0.94, 1.05], dtype=np.float32))
        mu1 = np.clip(mu0 * 0.95 + 0.05, 0.5, 2.5).astype(np.float32)
        chk = verify_undeformed_projection(pts0, mu0, device="cpu")
        self.assertGreater(chk["fg_frac"], 0.05)
        rows = solve_drr_comparison(pts0, mu0, 420.0, pts1, mu1, 450.0, device="cpu", quick=True)
        self.assertEqual(len(rows), 12)
        self.assertEqual({r["loss_type"] for r in rows}, {"mask", "density"})
        self.assertEqual({r["template_mode"] for r in rows}, {"same", "cross"})
        self.assertEqual(sum(r["failed"] for r in rows), 0)
        summary = summarize_drr(rows)
        self.assertTrue(all("img_ncc_mean" in s and "elapsed_sec_mean" in s for s in summary))

    def test_drr_recovery_leave_one_out_and_no_gt_leakage(self):
        sig_params = list(inspect.signature(estimate_initial_controls).parameters)
        self.assertEqual(sig_params, ["target_img", "yaw_deg", "starts", "rng_seed"])

        img_center = np.zeros((DET_H, DET_W), dtype=np.float32)
        img_center[10:86, 28:36] = 1.0
        img_right = np.zeros((DET_H, DET_W), dtype=np.float32)
        img_right[10:86, 36:44] = 1.0
        init_a = estimate_initial_controls(img_center, yaw_deg=0.0, starts=3, rng_seed=11)
        init_b = estimate_initial_controls(img_center.copy(), yaw_deg=0.0, starts=3, rng_seed=11)
        init_r = estimate_initial_controls(img_right, yaw_deg=0.0, starts=3, rng_seed=11)
        np.testing.assert_array_equal(init_a, init_b)
        self.assertGreater(float(init_r[0, :, 0].mean()), float(init_a[0, :, 0].mean()) + 0.05)

        rng = np.random.default_rng(13)
        base_pts = rng.uniform(-0.035, 0.035, size=(17, 64, 3)).astype(np.float32)
        base_mu = rng.uniform(0.8, 2.2, size=(17, 64)).astype(np.float32)
        templates = [
            (base_pts, base_mu, 420.0),
            (base_pts * np.array([1.06, 0.95, 1.04], dtype=np.float32), np.clip(base_mu * 0.95 + 0.05, 0.5, 2.5).astype(np.float32), 445.0),
            (base_pts * np.array([0.94, 1.05, 0.96], dtype=np.float32), np.clip(base_mu * 1.05 - 0.05, 0.5, 2.5).astype(np.float32), 410.0),
        ]
        rows = solve_drr_leave_one_out(templates, device="cpu", quick=True)
        self.assertEqual(len(rows), 54)
        self.assertEqual(sum(1 for r in rows if r["template_mode"] == "same"), 18)
        self.assertEqual(sum(1 for r in rows if r["template_mode"] == "cross"), 36)
        self.assertEqual(sum(r["failed"] for r in rows), 0)
        summary = summarize_drr(rows)
        self.assertEqual(len(summary), 16)
        self.assertTrue(all("center_mm_mean" in s and "axial_deg_mean" in s and "fail_rate" in s for s in summary))

    def test_e17_ct_drr_paired_control(self):
        t = np.linspace(0.0, 1.0, 101)
        # Synthetic asymmetric C- and S-type curves mimicking clinical curves
        d_c = np.sin(np.pi * t) + 0.1 * np.sin(2.0 * np.pi * t)
        d_s = np.sin(2.0 * np.pi * t) * (1.0 + 0.4 * (t - 0.5))
        c_curve = SpineCurve("syn_c", d_c, source_cobb=24.0).scaled_to_cobb(24.0)
        s_curve = SpineCurve("syn_s", d_s, source_cobb=26.0).scaled_to_cobb(26.0)
        pairs = select_paired_curves([c_curve, s_curve], target_cobbs=(25.0,))
        self.assertEqual(len(pairs), 2)
        for _, kind, target, c_real, c_sine in pairs:
            self.assertAlmostEqual(c_real.cobb(), target, delta=0.25)
            self.assertAlmostEqual(c_sine.cobb(), target, delta=0.25)
            self.assertGreater(float(np.dot(c_real.d, c_sine.d)), 0.0)
            ctrl = curve_to_ctrl(c_real)
            self.assertEqual(ctrl.shape, (9, 6))
            self.assertTrue(np.isfinite(ctrl).all())

        rng = np.random.default_rng(17)
        pts0 = rng.uniform(-0.035, 0.035, size=(17, 64, 3)).astype(np.float32)
        mu0 = rng.uniform(0.8, 2.2, size=(17, 64)).astype(np.float32)
        pts1 = pts0 * np.array([1.06, 0.95, 1.04], dtype=np.float32)
        mu1 = np.clip(mu0 * 0.95 + 0.05, 0.5, 2.5).astype(np.float32)
        rows = solve_e17_ct_drr([(pts0, mu0, 420.0), (pts1, mu1, 445.0)], pairs, device="cpu", quick=True)
        # 2x2=4 template pairs x 2 curve pairs x 1 yaw x 2 families = 16 rows
        self.assertEqual(len(rows), 16)
        self.assertEqual({r["curve_family"] for r in rows}, {"real_aasce", "matched_sine"})
        self.assertEqual({r["curve_kind"] for r in rows}, {"C", "S"})
        self.assertEqual(sum(r["failed"] for r in rows), 0)
        summary = summarize_e17_ct(rows)
        self.assertEqual(len(summary), 12)
        self.assertTrue(all("axial_deg_mean" in s and "rotation_deg_mean" in s for s in summary))
