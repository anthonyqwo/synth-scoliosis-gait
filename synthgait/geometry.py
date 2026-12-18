"""CPU geometry for paired front/back silhouettes. Angles are in degrees."""
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .body import ARM_JOINTS, HEAD_JOINTS, LEG_JOINTS, NECK, PELVIS
from .curves import SpineCurve


def deform(body, betas, curve: SpineCurve, twist=False):
    """Approximate L5 and T1 by pelvis and neck. Translate horizontal sections.

    Keep limbs attached by transferring the shoulder displacement to the
    whole arm. Skinning weights blend the displacements across boundaries.
    """
    v = body.shaped(betas)
    j = body.joints(v)
    low = j[PELVIS, 1]
    length = j[NECK, 1] - low
    if length <= 0:
        raise ValueError("Expected a Y-up rest pose")

    def offset(y):
        return length * np.interp((y - low) / length, curve.t, curve.d, left=0, right=0)

    shift = offset(j[:, 1])
    shift[HEAD_JOINTS + LEG_JOINTS] = 0
    for side in (0, 1):
        ids = [13 + side, 16 + side, 18 + side, 20 + side]
        ids.extend(range(25 + 15 * side, 40 + 15 * side))
        shift[ids] = offset(j[16 + side, 1])
    torso = 1 - body.part_weight(ARM_JOINTS + HEAD_JOINTS + LEG_JOINTS)
    # Tilt local cross-sections, with bounded rotation to reduce folding.
    def tilt(y):
        slope = np.interp((y - low) / length, curve.t, curve.slope, left=0, right=0)
        return np.clip(slope, -0.45, 0.45) * 0.45

    roll = tilt(j[:, 1])
    roll[HEAD_JOINTS + LEG_JOINTS] = 0
    roll[ARM_JOINTS] = tilt(j[16, 1])
    dy = -roll * (j[:, 0] - j[PELVIS, 0])
    dy[ARM_JOINTS] = -roll[ARM_JOINTS] * np.clip(j[ARM_JOINTS, 0], -0.17, 0.17)
    x = v[:, 0] - j[PELVIS, 0]
    dx = offset(v[:, 1])
    if twist:
        theta = dx / max(np.abs(curve.d).max() * length, 1e-8) * np.deg2rad(curve.cobb()/3)
        z = v[:, 2] - j[PELVIS, 2]
        dx += (np.cos(theta)-1)*x + np.sin(theta)*z
        v[:, 2] += torso * ((np.cos(theta)-1)*z - np.sin(theta)*x)
    v[:, 0] += torso * dx + body.weights[:, ARM_JOINTS] @ shift[ARM_JOINTS]
    v[:, 1] += -torso * tilt(v[:, 1]) * x + body.weights[:, ARM_JOINTS] @ dy[ARM_JOINTS]
    j[:, 1] += dy
    j[:, 0] += shift
    return v, j


def toy_walk(n):
    phase = np.arange(n) * 2 * np.pi / 30
    poses = np.zeros((n, 22, 3))
    for side, sign in enumerate((1, -1)):
        poses[:, 1 + side, 0] = sign * 0.38 * np.sin(phase)
        poses[:, 4 + side, 0] = 0.55 * np.maximum(0, sign * np.cos(phase))
        poses[:, 16 + side, 2] = -sign * 1.38
        poses[:, 18 + side, 1] = sign * 0.3 * np.sin(phase)
    return poses, np.zeros((n, 3)), 0


def read_walk(path: Path, n, rng, fps=30):
    """Sample a continuous AMASS Z-up clip. Use the shared 22 body joints."""
    with np.load(path, allow_pickle=False) as data:
        rate = next((float(data[k].item()) for k in ('mocap_framerate', 'mocap_frame_rate') if k in data), None)
        if not rate or rate <= 0 or not np.isfinite(rate):
            raise ValueError(f"Missing or invalid frame rate in {path}")
        poses = data['poses']
        trans = data['trans']
    if poses.ndim != 2 or poses.shape[1] < 66 or trans.shape != (len(poses), 3):
        raise ValueError(f"Invalid AMASS poses/trans in {path}")
    idx = np.rint(np.arange(n) * rate / fps).astype(int)
    if idx[-1] >= len(poses):
        raise ValueError(f"Clip too short for {n} frames at {fps} fps: {path}")
    if idx[-1] == 0:
        raise ValueError(f"Insufficient motion sampling rate: {path}")
    # Exclude stationary lead-in, return turns and stopping windows.
    xy = trans[:, :2].astype(float)
    travel = np.linalg.norm(xy[idx[-1]:] - xy[:-idx[-1]], axis=1)
    cumulative = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    path_lengths = cumulative[idx[-1]:] - cumulative[:-idx[-1]]
    valid = np.flatnonzero((travel >= 0.1) & (travel >= 0.8 * path_lengths))
    if not len(valid):
        raise ValueError(f"No straight walking window in {path}")
    start = int(rng.choice(valid))
    p = poses[start + idx, :66].astype(float).reshape(n, 22, 3)
    t = trans[start + idx].astype(float)
    if not np.isfinite(p).all() or not np.isfinite(t).all():
        raise ValueError(f"Non-finite motion in {path}")
    up = Rotation.from_euler('x', -90, degrees=True)
    delta = up.apply(t[-1] - t[0])
    if np.hypot(delta[0], delta[2]) < 0.1:
        raise ValueError(f"Use straight walking clips with horizontal displacement: {path}")
    align = Rotation.from_euler('y', -np.arctan2(delta[0], delta[2])) * up
    p[:, 0] = (align * Rotation.from_rotvec(p[:, 0])).as_rotvec()
    return p, align.apply(t - t[0]), start


def silhouettes(vertices, faces, shape=(64, 64), views=(0, 180), distance=3.0):
    """Perspective triangle union, height normalization and median centering."""
    h, w = shape
    frames = []
    for angle in views:
        a = np.deg2rad(angle)
        for frame in vertices:
            local = frame - (frame.min(0) + frame.max(0)) / 2
            depth = distance - local[:, 0] * np.sin(a) - local[:, 2] * np.cos(a)
            xy = np.column_stack((local[:, 0] * np.cos(a) - local[:, 2] * np.sin(a), -local[:, 1]))
            xy /= depth[:, None]
            span = np.ptp(xy[:, 1])
            if span <= 0 or not np.isfinite(xy).all():
                raise ValueError("Invalid projected mesh")
            xy -= (xy[:, 0].mean(), xy[:, 1].min())
            xy *= (2 * h - 1) / span
            xy[:, 0] += 2 * w
            mask = np.zeros((2 * h, 4 * w), np.uint8)
            points = np.rint(xy).astype(np.int32)
            triangles = points[faces]
            # Subpixel triangles spanning at most a 2x2 pixel block cover
            # only their rounded vertices. Draw those vertices in one pass.
            inside = (points[:, 0] >= 0) & (points[:, 0] < mask.shape[1])
            mask[points[inside, 1], points[inside, 0]] = 255
            large = (np.ptp(triangles, axis=1) > 1).any(axis=1)
            for tri in triangles[large]:
                cv2.fillConvexPoly(mask, tri, 255)
            center = int(np.searchsorted(mask.sum(0).cumsum(), mask.sum() / 2))
            left = np.clip(center - w, 0, 2 * w)
            small = cv2.resize(mask[:, left:left + 2*w], (w, h), interpolation=cv2.INTER_AREA)
            frames.append((small >= 128).astype(np.uint8) * 255)
    return np.stack(frames)
