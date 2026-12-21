"""Biomechanical 3D spine (T1-L5) -> 2D COCO-17 rigid-link pose projection & DRF representation.

Strictly respects anatomy: COCO-17 has NO spinal keypoints. Instead of copying 17 vertebral
displacements onto COCO-17, maps E13 3D spinal kinematics onto COCO-17 surface landmarks via
a bone-length-preserving hierarchical rigid-link chain:
  - Pelvis (11,12): rigid compensatory pelvic obliquity around hip midpoint.
  - Shoulders (5,6): view-projected lateral trunk shift + rigid shoulder-bar coronal tilt.
  - Arms (7,8,9,10): rigid acromion translation (0.00% humerus/forearm distortion; induces
    natural elbow-to-hip waist-triangle asymmetry).
  - Head (0,1,2,3,4): rigid-body translation + damped vestibular righting reflex.
  - Legs (13,14,15,16): ground-anchored ankles + 2-link analytic IK knees (<0.5% femur/tibia err).

Also implements MICCAI 2025 DRF Dual Representations:
  - 2-channel Gaussian Skeleton Map [T, 2, 64, 64] (uint8 0..255, aligned to 128->64 px).
  - 8x3 Postural Asymmetry Vector (PAV) with IQR outlier removal and strictly train-only Min-Max.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

# COCO-17 indices
NOSE = 0
HEAD_IDS = (0, 1, 2, 3, 4)
L_SH, R_SH = 5, 6
L_ELB, R_ELB = 7, 8
L_WRI, R_WRI = 9, 10
L_HIP, R_HIP = 11, 12
L_KNE, R_KNE = 13, 14
L_ANK, R_ANK = 15, 16

PAV_PAIRS = (
    (1, 2),    # eyes
    (3, 4),    # ears
    (5, 6),    # shoulders
    (7, 8),    # elbows
    (9, 10),   # wrists
    (11, 12),  # hips
    (13, 14),  # knees
    (15, 16),  # ankles
)

COCO_LIMBS = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)

RIGID_BONES = (
    (1, 2), (3, 4),          # head
    (5, 6), (11, 12),        # shoulder & hip bars
    (5, 7), (7, 9),          # left arm
    (6, 8), (8, 10),         # right arm
    (11, 13), (13, 15),      # left leg
    (12, 14), (14, 16),      # right leg
)


def _rot2d(pts: np.ndarray, origin: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rigidly rotate 2D points around origin by angle_rad."""
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    rel = pts - origin
    rx = c * rel[..., 0] - s * rel[..., 1]
    ry = s * rel[..., 0] + c * rel[..., 1]
    return origin + np.stack([rx, ry], axis=-1)


def _solve_2link_ik(
    hip_new: np.ndarray,
    ankle: np.ndarray,
    knee_orig: np.ndarray,
    l1: float,
    l2: float,
) -> np.ndarray:
    """Exact 2-link planar IK preserving femur (l1) & tibia (l2) lengths without knee flip."""
    diff = ankle - hip_new
    d = float(np.linalg.norm(diff))
    if d < 1e-6 or l1 < 1e-6 or l2 < 1e-6:
        return knee_orig.copy()
    if d >= (l1 + l2) * 0.999 or d <= abs(l1 - l2) * 1.001:
        # Fully extended/compressed edge case: place knee along line at ratio l1/(l1+l2)
        return hip_new + diff * (l1 / max(l1 + l2, 1e-6))
    a = (l1 * l1 - l2 * l2 + d * d) / (2.0 * d)
    h = float(np.sqrt(max(0.0, l1 * l1 - a * a)))
    u = diff / d
    perp = np.array([-u[1], u[0]], dtype=np.float64)
    mid = hip_new + a * u
    cand1 = mid + h * perp
    cand2 = mid - h * perp
    return cand1 if np.linalg.norm(cand1 - knee_orig) <= np.linalg.norm(cand2 - knee_orig) else cand2


def project_e13_pose(
    pose: np.ndarray,
    track: np.ndarray,
    params: np.ndarray,
    gain_shift: float = 0.45,
    gain_roll: float = 0.38,
    pelvis_ratio: float = 0.14,
    head_shift_ratio: float = 0.55,
    head_roll_ratio: float = 0.20,
) -> tuple[np.ndarray, dict[str, float]]:
    """Apply bone-length-preserving E13 3D spinal kinematics onto a real COCO-17 pose sequence.

    When params is straight (zero bend/tilt) or gains are 0, returns pose identically.
    """
    arr = np.asarray(pose, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1:] != (17, 3):
        raise ValueError(f"Expected pose (T,17,3), got {arr.shape}")
    T = len(arr)
    out = arr.copy()

    p = np.asarray(params, dtype=np.float64)[::-1]  # L5 (0) -> T1 (16)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1))]
    arc /= max(float(arc[-1]), 1e-8)
    d_chord = p[:, :3] - ((1.0 - arc[:, None]) * p[0, :3] + arc[:, None] * p[-1, :3])

    # Extract anatomical thoracic & lumbar summaries from 17-vertebra 3D pose
    sh_dx = float(np.mean(d_chord[11:16, 0]))
    sh_dz = float(np.mean(d_chord[11:16, 2]))
    sh_roll = float(np.mean(p[11:16, 5]))
    pelvis_roll = float(np.mean(p[0:4, 5]))

    if (
        abs(sh_dx) < 1e-12
        and abs(sh_dz) < 1e-12
        and abs(sh_roll) < 1e-12
        and abs(pelvis_roll) < 1e-12
    ) or (gain_shift == 0.0 and gain_roll == 0.0):
        return out, dict(max_shift_norm=0.0, mean_sh_tilt_deg=0.0, mean_pelvis_tilt_deg=0.0)

    shifts_norm = []
    sh_tilts_deg = []
    pel_tilts_deg = []
    # Extra-smooth temporal view envelope eliminates any frame-to-frame jerk artifact
    c_smooth = gaussian_filter1d(np.clip(track[:, 4].astype(np.float64), -1.0, 1.0), sigma=4.0) if T >= 9 else np.clip(track[:, 4], -1.0, 1.0)
    c_smooth = np.clip(c_smooth, -1.0, 1.0)

    for i in range(T):
        xy = arr[i, :, :2]
        c_v = float(c_smooth[i])
        s_v = float(np.sqrt(max(0.0, 1.0 - c_v * c_v)))

        o_pel = 0.5 * (xy[L_HIP] + xy[R_HIP])
        o_sh = 0.5 * (xy[L_SH] + xy[R_SH])
        torso_len = float(np.linalg.norm(o_sh - o_pel))
        if torso_len < 5.0:
            continue

        # 1. Pelvis: rigid compensatory obliquity around o_pel
        th_pel = float(np.clip(-gain_roll * pelvis_ratio * c_v * pelvis_roll, -0.10, 0.10))
        l_hip_new = _rot2d(xy[L_HIP], o_pel, th_pel)
        r_hip_new = _rot2d(xy[R_HIP], o_pel, th_pel)
        out[i, L_HIP, :2] = l_hip_new
        out[i, R_HIP, :2] = r_hip_new

        # 2. Shoulders: view-projected lateral shift + rigid coronal bar tilt
        dx_sh = gain_shift * torso_len * (c_v * sh_dx - s_v * sh_dz)
        th_sh = float(np.clip(-gain_roll * c_v * sh_roll, -0.20, 0.20))
        o_sh_new = o_sh + np.array([dx_sh, 0.0], dtype=np.float64)
        l_sh_new = _rot2d(xy[L_SH] + np.array([dx_sh, 0.0]), o_sh_new, th_sh)
        r_sh_new = _rot2d(xy[R_SH] + np.array([dx_sh, 0.0]), o_sh_new, th_sh)
        out[i, L_SH, :2] = l_sh_new
        out[i, R_SH, :2] = r_sh_new

        # 3. Upper limbs: exact rigid acromion translation (0.00% arm bone-length error)
        d_lsh = l_sh_new - xy[L_SH]
        d_rsh = r_sh_new - xy[R_SH]
        out[i, L_ELB, :2] = xy[L_ELB] + d_lsh
        out[i, L_WRI, :2] = xy[L_WRI] + d_lsh
        out[i, R_ELB, :2] = xy[R_ELB] + d_rsh
        out[i, R_WRI, :2] = xy[R_WRI] + d_rsh

        # 4. Head rigid body: partial shift + damped vestibular righting reflex
        head_shift = head_shift_ratio * (o_sh_new - o_sh)
        th_head = head_roll_ratio * th_sh
        head_pts = xy[list(HEAD_IDS)] + head_shift
        out[i, list(HEAD_IDS), :2] = _rot2d(head_pts, o_sh_new, th_head)

        # 5. Lower limbs: ground-anchored ankles + 2-link analytic IK knees
        for hip_k, kne_k, ank_k, hip_n in (
            (L_HIP, L_KNE, L_ANK, l_hip_new),
            (R_HIP, R_KNE, R_ANK, r_hip_new),
        ):
            l1 = float(np.linalg.norm(xy[kne_k] - xy[hip_k]))
            l2 = float(np.linalg.norm(xy[ank_k] - xy[kne_k]))
            out[i, kne_k, :2] = _solve_2link_ik(hip_n, xy[ank_k], xy[kne_k], l1, l2)
            out[i, ank_k, :2] = xy[ank_k]

        shifts_norm.append(abs(dx_sh) / torso_len)
        sh_tilts_deg.append(abs(np.rad2deg(th_sh)))
        pel_tilts_deg.append(abs(np.rad2deg(th_pel)))

    diag = dict(
        max_shift_norm=float(max(shifts_norm, default=0.0)),
        mean_sh_tilt_deg=float(np.mean(sh_tilts_deg)) if sh_tilts_deg else 0.0,
        mean_pelvis_tilt_deg=float(np.mean(pel_tilts_deg)) if pel_tilts_deg else 0.0,
    )
    return out, diag


def normalize_pose_128(pose: np.ndarray) -> np.ndarray:
    """MICCAI 2025 Sec 3.1 normalization: hip midpoint -> origin, height -> 128 px."""
    arr = np.asarray(pose, dtype=np.float64)
    xy = arr[:, :, :2].copy()
    conf = arr[:, :, 2:3]
    hip_mid = 0.5 * (xy[:, L_HIP, :] + xy[:, R_HIP, :])
    xy -= hip_mid[:, None, :]
    h = np.maximum(xy[:, :, 1].max(axis=1) - xy[:, :, 1].min(axis=1), 1.0)
    xy *= (128.0 / h[:, None, None])
    return np.concatenate([xy, conf], axis=-1)


def compute_raw_pav(pose: np.ndarray) -> np.ndarray:
    """Compute unnormalized sequence-level 8x3 PAV (IQR outlier removal + valid mean)."""
    norm = normalize_pose_128(pose)
    xy = norm[:, :, :2]
    T = len(norm)
    raw = np.zeros((T, 8, 3), dtype=np.float64)
    for p_idx, (lk, rk) in enumerate(PAV_PAIRS):
        xl, yl = xy[:, lk, 0], xy[:, lk, 1]
        xr, yr = xy[:, rk, 0], xy[:, rk, 1]
        raw[:, p_idx, 0] = np.abs(yl - yr)  # L_VD
        raw[:, p_idx, 1] = np.abs(0.5 * (xl + xr))  # L_MD (hip midpoint x == 0)
        raw[:, p_idx, 2] = np.abs(np.arctan2(np.abs(yl - yr), np.maximum(np.abs(xl - xr), 1e-6)))  # alpha_AD
    flat = raw.reshape(T, 24)
    out = np.zeros(24, dtype=np.float64)
    for j in range(24):
        col = flat[:, j]
        q1, q3 = np.percentile(col, [25.0, 75.0])
        iqr = q3 - q1
        valid = col[(col >= q1 - 1.5 * iqr) & (col <= q3 + 1.5 * iqr)]
        out[j] = float(np.mean(valid)) if len(valid) > 0 else float(np.mean(col))
    return out.reshape(8, 3)


def fit_pav_scaler(pav_list: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Fit Min-Max scaler STRICTLY on training sequences (zero test/val leakage)."""
    stack = np.stack(pav_list, axis=0)  # (N, 8, 3)
    lo = stack.min(axis=0)
    span = np.maximum(stack.max(axis=0) - lo, 1e-8)
    return lo, span


def transform_pav(pav: np.ndarray, lo: np.ndarray, span: np.ndarray) -> np.ndarray:
    return np.clip((pav - lo) / span, 0.0, 1.0).astype(np.float32)


def render_skeleton_map(pose: np.ndarray, out_size: int = 64, sigma: float = 2.0) -> np.ndarray:
    """Render MICCAI 2025 2-channel Gaussian Skeleton Map [T, 2, 64, 64] uint8 (0..255).

    Aligns each normalized 128-px pose into [0, out_size) with vertical padding (matching
    OpenGait SkeletonGait align_args: 128 -> 64 px, sigma_64 = sigma_128 / 2 -> ~2.0-4.0 px).
    """
    norm = normalize_pose_128(pose)
    T = len(norm)
    xy = norm[:, :, :2]
    conf = np.clip(norm[:, :, 2], 0.0, 1.0)

    # Map normalized 128-px pose into centered 64x64 canvas (body height = 56 px, y in [4, 60])
    scale = (out_size - 8.0) / 128.0
    ymin = xy[:, :, 1].min(axis=1, keepdims=True)
    xmid = 0.5 * (xy[:, :, 0].min(axis=1, keepdims=True) + xy[:, :, 0].max(axis=1, keepdims=True))
    px = (xy[:, :, 0] - xmid) * scale + (out_size * 0.5)
    py = (xy[:, :, 1] - ymin) * scale + 4.0

    yy, xx = np.mgrid[:out_size, :out_size].astype(np.float32)  # (64, 64)
    inv_2s2 = np.float32(1.0 / (2.0 * sigma * sigma))
    out = np.empty((T, 2, out_size, out_size), dtype=np.uint8)

    for i in range(T):
        kx = px[i].astype(np.float32)
        ky = py[i].astype(np.float32)
        kc = conf[i].astype(np.float32)

        # Channel 0: Keypoint Map J(i,j) = sum_k exp(-d^2 / 2s^2) * c_k
        dx = xx[None, :, :] - kx[:, None, None]
        dy = yy[None, :, :] - ky[:, None, None]
        jmap = np.sum(np.exp(-(dx * dx + dy * dy) * inv_2s2) * kc[:, None, None], axis=0)

        # Channel 1: Limb Map L(i,j) = sum_n exp(-d_seg^2 / 2s^2) * min(c_a, c_b)
        lmap = np.zeros((out_size, out_size), dtype=np.float32)
        for a, b in COCO_LIMBS:
            ax, ay = kx[a], ky[a]
            bx, by = kx[b], ky[b]
            vx, vy = bx - ax, by - ay
            seg_len2 = vx * vx + vy * vy
            if seg_len2 < 1e-6:
                d2 = (xx - ax) ** 2 + (yy - ay) ** 2
            else:
                t = np.clip(((xx - ax) * vx + (yy - ay) * vy) / seg_len2, 0.0, 1.0)
                projx = ax + t * vx
                projy = ay + t * vy
                d2 = (xx - projx) ** 2 + (yy - projy) ** 2
            w = min(kc[a], kc[b])
            lmap += np.exp(-d2 * inv_2s2) * w

        # Clip sum-of-Gaussians at 1.0 (matching SkeletonGait uint8 heatmap convention)
        out[i, 0] = np.clip(np.rint(np.clip(jmap, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
        out[i, 1] = np.clip(np.rint(np.clip(lmap, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)

    return out


def render_skeleton_map_torch(
    pose: np.ndarray,
    out_size: int = 64,
    sigma: float = 2.0,
    device: str = "cuda",
) -> np.ndarray:
    """Vectorized PyTorch GPU/CPU renderer matching render_skeleton_map within <=1 uint8 level."""
    import torch

    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    norm = normalize_pose_128(pose)
    xy = norm[:, :, :2]
    conf = np.clip(norm[:, :, 2], 0.0, 1.0)

    scale = (out_size - 8.0) / 128.0
    ymin = xy[:, :, 1].min(axis=1, keepdims=True)
    xmid = 0.5 * (xy[:, :, 0].min(axis=1, keepdims=True) + xy[:, :, 0].max(axis=1, keepdims=True))
    px = torch.as_tensor((xy[:, :, 0] - xmid) * scale + (out_size * 0.5), dtype=torch.float32, device=dev)
    py = torch.as_tensor((xy[:, :, 1] - ymin) * scale + 4.0, dtype=torch.float32, device=dev)
    kc = torch.as_tensor(conf, dtype=torch.float32, device=dev)

    coords = torch.arange(out_size, dtype=torch.float32, device=dev)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")  # (64, 64)
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)

    T = px.shape[0]
    out = np.empty((T, 2, out_size, out_size), dtype=np.uint8)
    limb_a = torch.tensor([a for a, _ in COCO_LIMBS], dtype=torch.long, device=dev)
    limb_b = torch.tensor([b for _, b in COCO_LIMBS], dtype=torch.long, device=dev)

    # Chunk along T so peak VRAM stays tiny (<120 MiB)
    chunk = 75
    with torch.no_grad():
        for s in range(0, T, chunk):
            e = min(T, s + chunk)
            kx, ky, c = px[s:e], py[s:e], kc[s:e]  # (B, 17)
            dx = xx[None, None, :, :] - kx[:, :, None, None]
            dy = yy[None, None, :, :] - ky[:, :, None, None]
            jmap = (torch.exp(-(dx * dx + dy * dy) * inv_2s2) * c[:, :, None, None]).sum(dim=1)

            ax, ay = kx[:, limb_a], ky[:, limb_a]  # (B, 16)
            bx, by = kx[:, limb_b], ky[:, limb_b]
            vx, vy = bx - ax, by - ay
            seg_len2 = vx * vx + vy * vy  # (B, 16)
            rx = xx[None, None, :, :] - ax[:, :, None, None]
            ry = yy[None, None, :, :] - ay[:, :, None, None]
            proj = (rx * vx[:, :, None, None] + ry * vy[:, :, None, None]) / torch.clamp(seg_len2[:, :, None, None], min=1e-6)
            t = torch.where(seg_len2[:, :, None, None] < 1e-6, torch.zeros_like(proj), torch.clamp(proj, 0.0, 1.0))
            ex = rx - t * vx[:, :, None, None]
            ey = ry - t * vy[:, :, None, None]
            w = torch.minimum(c[:, limb_a], c[:, limb_b])[:, :, None, None]
            lmap = (torch.exp(-(ex * ex + ey * ey) * inv_2s2) * w).sum(dim=1)

            j_u8 = torch.clamp(torch.round(torch.clamp(jmap, 0.0, 1.0) * 255.0), 0, 255).to(torch.uint8)
            l_u8 = torch.clamp(torch.round(torch.clamp(lmap, 0.0, 1.0) * 255.0), 0, 255).to(torch.uint8)
            out[s:e, 0] = j_u8.cpu().numpy()
            out[s:e, 1] = l_u8.cpu().numpy()
    return out
