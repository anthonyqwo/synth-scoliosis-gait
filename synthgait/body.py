"""Body model: SMPL-X loaded straight from its .npz, with linear blend skinning in numpy.

We do the skinning ourselves (instead of using the smplx package) because the
spine deformation has to be applied to the rest-pose mesh *and* its joints
before posing. A small box-built "toy" body with the same interface is included
so the whole pipeline can be tested without the licensed SMPL-X files.

Conventions (rest pose): y up, +x is the subject's left, +z is forward, metres.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

NUM_JOINTS = 55
# First 22 SMPL-X joints.
PELVIS, L_HIP, R_HIP, SPINE1, L_KNEE, R_KNEE, SPINE2, L_ANKLE, R_ANKLE, SPINE3 = range(10)
L_FOOT, R_FOOT, NECK, L_COLLAR, R_COLLAR, HEAD, L_SHOULDER, R_SHOULDER = range(10, 18)
L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = range(18, 22)

BODY_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]

TORSO_JOINTS = [PELVIS, SPINE1, SPINE2, SPINE3]
HEAD_JOINTS = [NECK, HEAD, 22, 23, 24]
LEG_JOINTS = [L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE, L_FOOT, R_FOOT]
ARM_JOINTS = [L_COLLAR, R_COLLAR, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST] + list(range(25, 55))


def rodrigues(aa: np.ndarray) -> np.ndarray:
    """Axis-angle [..., 3] -> rotation matrices [..., 3, 3]."""
    aa = np.asarray(aa, dtype=np.float64)
    angle = np.linalg.norm(aa, axis=-1, keepdims=True)
    axis = aa / np.maximum(angle, 1e-12)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zero = np.zeros_like(x)
    K = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=-1).reshape(aa.shape[:-1] + (3, 3))
    s = np.sin(angle)[..., None]
    c = np.cos(angle)[..., None]
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


@dataclass
class BodyModel:
    v_template: np.ndarray  # [V, 3]
    faces: np.ndarray  # [F, 3] int
    weights: np.ndarray  # [V, J]
    parents: np.ndarray  # [J] int, -1 for the root
    J_regressor: np.ndarray | None  # [J, V]; None when j_template is given
    shapedirs: np.ndarray | None = None  # [V, 3, B]
    posedirs: np.ndarray | None = None  # [(J-1)*9, V*3]
    j_template: np.ndarray | None = None  # [J, 3] fixed rest joints (toy body)
    name: str = "body"

    @property
    def num_betas(self) -> int:
        return 0 if self.shapedirs is None else self.shapedirs.shape[-1]

    def shaped(self, betas: np.ndarray | None = None) -> np.ndarray:
        v = self.v_template.astype(np.float64).copy()
        if betas is not None and self.shapedirs is not None:
            b = np.zeros(self.num_betas)
            n = min(len(betas), self.num_betas)
            b[:n] = np.asarray(betas, dtype=np.float64)[:n]
            v += self.shapedirs @ b
        return v

    def joints(self, v: np.ndarray) -> np.ndarray:
        if self.J_regressor is None:
            return self.j_template.copy()
        return self.J_regressor @ v

    def part_weight(self, joint_ids) -> np.ndarray:
        """Total skinning weight of each vertex on a set of joints, [V]."""
        ids = [j for j in joint_ids if j < self.weights.shape[1]]
        return self.weights[:, ids].sum(axis=1)

    def pose(self, v_rest: np.ndarray, j_rest: np.ndarray, poses: np.ndarray,
             trans: np.ndarray | None = None, pose_correctives: bool = True,
             chunk: int = 32) -> np.ndarray:
        """Skin a rest mesh. poses: [T, J, 3] axis-angle. Returns vertices [T, V, 3]."""
        poses = np.asarray(poses, dtype=np.float64)
        T, J = poses.shape[0], len(self.parents)
        if poses.shape[1] < J:
            poses = np.concatenate([poses, np.zeros((T, J - poses.shape[1], 3))], axis=1)
        out = np.empty((T, v_rest.shape[0], 3), dtype=np.float32)
        for s in range(0, T, chunk):
            R = rodrigues(poses[s:s + chunk, :J])  # [t, J, 3, 3]
            t = R.shape[0]
            v = np.broadcast_to(v_rest, (t,) + v_rest.shape)
            if pose_correctives and self.posedirs is not None:
                feat = (R[:, 1:] - np.eye(3)).reshape(t, -1)
                v = v + (feat @ self.posedirs).reshape(t, -1, 3)
            # Forward kinematics.
            G = np.zeros((t, J, 4, 4))
            G[:, :, 3, 3] = 1.0
            for j in range(J):
                p = self.parents[j]
                local = np.zeros((t, 4, 4))
                local[:, :3, :3] = R[:, j]
                local[:, :3, 3] = j_rest[j] - (j_rest[p] if p >= 0 else 0.0)
                local[:, 3, 3] = 1.0
                G[:, j] = local if p < 0 else G[:, p] @ local
            # Remove the rest-pose joint location so G maps rest vertices to posed ones.
            G[:, :, :3, 3] -= np.einsum("tjab,jb->tja", G[:, :, :3, :3], j_rest)
            A = np.einsum("vj,tjab->tvab", self.weights, G[:, :, :3, :])  # [t, V, 3, 4]
            posed = np.einsum("tvab,tvb->tva", A[..., :3], v) + A[..., 3]
            if trans is not None:
                posed = posed + np.asarray(trans, dtype=np.float64)[s:s + chunk, None, :]
            out[s:s + chunk] = posed
        return out


def load_smplx(path: Path, num_betas: int = 10) -> BodyModel:
    """Load SMPLX_{NEUTRAL,MALE,FEMALE}.npz as downloaded from smpl-x.is.tue.mpg.de."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"SMPL-X model not found: {path}. Download the SMPL-X npz models and put them under data/smplx/.")
    data = np.load(path, allow_pickle=True, encoding="latin1")
    v_template = np.asarray(data["v_template"], dtype=np.float64)
    V = v_template.shape[0]
    parents = np.asarray(data["kintree_table"])[0].astype(np.int64).copy()
    parents[0] = -1
    posedirs = np.asarray(data["posedirs"], dtype=np.float32)  # [V, 3, P]
    regressor = data["J_regressor"]
    if regressor.dtype == object:
        regressor = regressor.item()
    if hasattr(regressor, "toarray"):
        regressor = regressor.toarray()
    if len(parents) != NUM_JOINTS or posedirs.size != V * 3 * 9 * (NUM_JOINTS - 1):
        raise ValueError(f"Expected a 55-joint SMPL-X model: {path}")
    model = BodyModel(
        v_template=v_template,
        faces=np.asarray(data["f"]).astype(np.int32),
        weights=np.asarray(data["weights"], dtype=np.float64),
        parents=parents,
        J_regressor=np.asarray(regressor, dtype=np.float64),
        shapedirs=np.asarray(data["shapedirs"][:, :, :num_betas], dtype=np.float64).copy(),
        posedirs=posedirs.reshape(V * 3, -1).T.copy(),
        name=path.stem,
    )
    data.close()
    return model


def _box(center, size, n=(4, 4, 4)):
    """Closed box surface as a vertex grid + triangles."""
    cx, cy, cz = center
    sx, sy, sz = size
    verts, faces = [], []

    def add_face(origin, u, v, nu, nv):
        base = len(verts)
        for i in range(nu + 1):
            for j in range(nv + 1):
                verts.append(origin + u * i / nu + v * j / nv)
        for i in range(nu):
            for j in range(nv):
                a = base + i * (nv + 1) + j
                b, c, d = a + 1, a + nv + 1, a + nv + 2
                faces.extend([[a, c, b], [b, c, d]])

    lo = np.array([cx - sx / 2, cy - sy / 2, cz - sz / 2])
    X, Y, Z = np.array([sx, 0, 0.0]), np.array([0, sy, 0.0]), np.array([0, 0, sz])
    add_face(lo, X, Y, n[0], n[1])
    add_face(lo + Z, X, Y, n[0], n[1])
    add_face(lo, X, Z, n[0], n[2])
    add_face(lo + Y, X, Z, n[0], n[2])
    add_face(lo, Y, Z, n[1], n[2])
    add_face(lo + X, Y, Z, n[1], n[2])
    return np.array(verts), np.array(faces, dtype=np.int32)


def make_toy_body(scale: float = 1.0) -> BodyModel:
    """A crude T-pose humanoid (about 1.6 m) built from boxes, rigidly skinned.

    Only for tests and for running the pipeline before SMPL-X is available.
    """
    J = np.zeros((NUM_JOINTS, 3))
    J[PELVIS] = [0, 0.90, 0]
    J[L_HIP], J[R_HIP] = [0.09, 0.85, 0], [-0.09, 0.85, 0]
    J[L_KNEE], J[R_KNEE] = [0.09, 0.47, 0], [-0.09, 0.47, 0]
    J[L_ANKLE], J[R_ANKLE] = [0.09, 0.08, 0], [-0.09, 0.08, 0]
    J[L_FOOT], J[R_FOOT] = [0.09, 0.02, 0.10], [-0.09, 0.02, 0.10]
    J[SPINE1], J[SPINE2], J[SPINE3] = [0, 1.00, 0], [0, 1.12, 0], [0, 1.24, 0]
    J[NECK], J[HEAD] = [0, 1.36, 0], [0, 1.45, 0]
    J[L_COLLAR], J[R_COLLAR] = [0.05, 1.32, 0], [-0.05, 1.32, 0]
    J[L_SHOULDER], J[R_SHOULDER] = [0.17, 1.32, 0], [-0.17, 1.32, 0]
    J[L_ELBOW], J[R_ELBOW] = [0.43, 1.32, 0], [-0.43, 1.32, 0]
    J[L_WRIST], J[R_WRIST] = [0.67, 1.32, 0], [-0.67, 1.32, 0]
    J[22:25] = J[HEAD]
    J[25:40] = J[L_WRIST]
    J[40:55] = J[R_WRIST]
    parents = np.array(BODY_PARENTS + [15, 15, 15] + [20] * 15 + [21] * 15)

    parts = [  # (joint, centre, size, grid)
        (PELVIS, (0, 0.90, 0), (0.30, 0.14, 0.18), (6, 3, 3)),
        (SPINE1, (0, 1.03, 0), (0.28, 0.12, 0.17), (6, 3, 3)),
        (SPINE2, (0, 1.15, 0), (0.29, 0.12, 0.18), (6, 3, 3)),
        (SPINE3, (0, 1.275, 0), (0.33, 0.13, 0.18), (6, 3, 3)),
        (NECK, (0, 1.385, 0), (0.09, 0.09, 0.09), (2, 2, 2)),
        (HEAD, (0, 1.53, 0), (0.16, 0.20, 0.18), (3, 4, 3)),
        (L_HIP, (0.09, 0.65, 0), (0.13, 0.38, 0.14), (2, 6, 2)),
        (R_HIP, (-0.09, 0.65, 0), (0.13, 0.38, 0.14), (2, 6, 2)),
        (L_KNEE, (0.09, 0.275, 0), (0.10, 0.39, 0.11), (2, 6, 2)),
        (R_KNEE, (-0.09, 0.275, 0), (0.10, 0.39, 0.11), (2, 6, 2)),
        (L_ANKLE, (0.09, 0.04, 0.05), (0.09, 0.08, 0.22), (2, 2, 3)),
        (R_ANKLE, (-0.09, 0.04, 0.05), (0.09, 0.08, 0.22), (2, 2, 3)),
        (L_SHOULDER, (0.30, 1.32, 0), (0.26, 0.08, 0.08), (5, 2, 2)),
        (R_SHOULDER, (-0.30, 1.32, 0), (0.26, 0.08, 0.08), (5, 2, 2)),
        (L_ELBOW, (0.55, 1.32, 0), (0.24, 0.07, 0.07), (5, 2, 2)),
        (R_ELBOW, (-0.55, 1.32, 0), (0.24, 0.07, 0.07), (5, 2, 2)),
        (L_WRIST, (0.72, 1.32, 0), (0.10, 0.03, 0.07), (2, 1, 2)),
        (R_WRIST, (-0.72, 1.32, 0), (0.10, 0.03, 0.07), (2, 1, 2)),
    ]
    verts, faces, owner = [], [], []
    for joint, centre, size, grid in parts:
        v, f = _box(centre, size, grid)
        faces.append(f + sum(len(x) for x in verts))
        verts.append(v)
        owner.extend([joint] * len(v))
    v = np.concatenate(verts) * scale
    weights = np.zeros((len(v), NUM_JOINTS))
    weights[np.arange(len(v)), owner] = 1.0
    return BodyModel(v_template=v, faces=np.concatenate(faces), weights=weights, parents=parents,
                     J_regressor=None, j_template=J * scale, name="toy")
