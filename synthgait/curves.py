"""Spine curves from the AASCE (SpineWeb Dataset 16) landmark annotations.

Each X-ray has 17 vertebrae (T1-T12, L1-L5) with 4 corners each. We reduce that
to a normalised coronal centreline d(t): t runs from 0 at L5 to 1 at T1 along
the straight L5-T1 line, and d is the lateral deviation from that line in units
of the L5-T1 distance. The curve keeps its real shape (C, S, ...) and can be
rescaled so that its Cobb angle hits a target value.
"""
from __future__ import annotations

import csv
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import UnivariateSpline

VERTEBRAE = [f"T{i}" for i in range(1, 13)] + [f"L{i}" for i in range(1, 6)]
GRID = 101  # samples of the normalised curve
# Cobb is measured on the centreline tangent, ignoring the very ends where the
# spline is least reliable.
_COBB_MARGIN = 3

# Target Cobb ranges per class, in degrees. Gaps between ranges avoid ambiguous labels.
CLASS_COBB_RANGE = {"negative": (0.0, 5.0), "neutral": (8.0, 12.0), "positive": (15.0, 45.0)}


@dataclass
class SpineCurve:
    name: str
    d: np.ndarray  # [GRID] lateral deviation / spine length, d[0] = d[-1] = 0
    source_cobb: float = float("nan")  # Cobb angle of the original annotation

    @property
    def t(self) -> np.ndarray:
        return np.linspace(0.0, 1.0, len(self.d))

    @property
    def slope(self) -> np.ndarray:
        """dd/dt, i.e. tan of the centreline tilt from the L5-T1 line."""
        return np.gradient(self.d, self.t)

    def tilt_deg(self) -> np.ndarray:
        return np.degrees(np.arctan(self.slope))

    def cobb(self) -> float:
        """Largest difference in centreline tilt between any two levels.

        This is the centreline analogue of the AASCE definition (largest
        difference in vertebra tilt between any two vertebrae).
        """
        tilt = self.tilt_deg()[_COBB_MARGIN:-_COBB_MARGIN]
        return float(tilt.max() - tilt.min())

    def scaled(self, k: float) -> "SpineCurve":
        return SpineCurve(self.name, self.d * k, self.source_cobb)

    def mirrored(self) -> "SpineCurve":
        return SpineCurve(self.name, -self.d, self.source_cobb)

    def scaled_to_cobb(self, target_deg: float) -> "SpineCurve":
        """Keep the shape, change the amplitude so that cobb() == target_deg."""
        if target_deg <= 0:
            return self.scaled(0.0)
        base = self.cobb()
        if base < 1e-6:
            raise ValueError(f"curve {self.name} is straight and cannot be scaled")
        lo, hi = 0.0, max(1.0, 2.0 * target_deg / base)
        while self.scaled(hi).cobb() < target_deg:
            hi *= 2.0
            if hi > 1e4:
                raise ValueError(f"cannot reach {target_deg} deg with curve {self.name}")
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if self.scaled(mid).cobb() < target_deg:
                lo = mid
            else:
                hi = mid
        return self.scaled(0.5 * (lo + hi))


def parse_annotation(xml_path: Path) -> np.ndarray:
    """Return corners [17, 4, 2] (x, y in image pixels, y down), ordered T1..L5,
    each vertebra as top-left, top-right, bottom-right, bottom-left."""
    root = ET.parse(xml_path).getroot()
    found = {}
    for ann in root.iter("annotation"):
        vals = np.array(ann.findtext("pos", "").split(), dtype=np.float64)
        if vals.size == 8:
            found[ann.get("id")] = vals.reshape(4, 2)
    missing = [v for v in VERTEBRAE if v not in found]
    if missing:
        raise ValueError(f"{xml_path.name}: missing vertebrae {missing}")
    return np.stack([found[v] for v in VERTEBRAE])


def cobb_from_corners(corners: np.ndarray) -> float:
    """Cobb angle the AASCE way: tilt of each vertebra from its left/right edge
    midpoints, then the largest difference between any two vertebrae."""
    left = 0.5 * (corners[:, 0] + corners[:, 3])
    right = 0.5 * (corners[:, 1] + corners[:, 2])
    v = right - left
    tilt = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    return float(tilt.max() - tilt.min())


def curve_from_corners(corners: np.ndarray, name: str = "", smooth_mm_frac: float = 0.004) -> SpineCurve:
    centres = corners.mean(axis=1)  # [17, 2], T1 first
    pts = centres[::-1].copy()  # L5 first
    pts[:, 1] *= -1.0  # image y is down; make up positive
    origin = pts[0]
    axis = pts[-1] - origin
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        raise ValueError(f"{name}: degenerate spine")
    up = axis / length
    right = np.array([up[1], -up[0]])  # +x after rotating the L5-T1 line to vertical
    rel = pts - origin
    t = rel @ up / length
    d = rel @ right / length
    if np.any(np.diff(t) <= 0):
        order = np.argsort(t)
        t, d = t[order], d[order]
        keep = np.concatenate([[True], np.diff(t) > 1e-6])
        t, d = t[keep], d[keep]
    # Landmark noise is a few mm; smooth by that much, then pin both ends to zero.
    spline = UnivariateSpline(t, d, k=3, s=len(t) * smooth_mm_frac ** 2)
    grid = np.linspace(0.0, 1.0, GRID)
    dg = spline(grid)
    dg -= np.linspace(dg[0], dg[-1], GRID)
    return SpineCurve(name, dg, cobb_from_corners(corners))


def load_aasce(root: Path, only_suitable: bool = True) -> list[SpineCurve]:
    """Load every annotation under <root>/annotations_train and annotations_test.

    The Zenodo release ships correction_*.csv; images flagged there as not
    suitable for training are skipped when only_suitable is set.
    """
    root = Path(root)
    unsuitable = set()
    if only_suitable:
        for csv_path in root.glob("correction_*.csv"):
            with open(csv_path, encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f, delimiter=";"):
                    if (row.get("Not suitable for training") or "").strip() == "1":
                        unsuitable.add(Path((row.get("File name") or "").strip()).stem.lower())
    curves = []
    for xml_path in sorted(root.glob("annotations_*/**/*.xml")):
        if xml_path.stem.lower() in unsuitable:
            continue
        try:
            corners = parse_annotation(xml_path)
            curves.append(curve_from_corners(corners, xml_path.stem))
        except ValueError:
            continue
    if not curves:
        raise FileNotFoundError(f"no AASCE annotations found under {root}")
    return curves


def sine_curve(kind: str = "C") -> SpineCurve:
    """Idealised curve, used only for the 'real curve vs. generic bend' ablation."""
    t = np.linspace(0.0, 1.0, GRID)
    d = np.sin(np.pi * t) if kind == "C" else np.sin(2 * np.pi * t)
    return SpineCurve(f"sine-{kind}", 0.05 * d, float("nan"))


def measure_cobb(t: np.ndarray, d: np.ndarray, smooth: float = 0.004) -> float:
    """Cobb angle of an arbitrary sampled centreline (same definition as SpineCurve.cobb)."""
    t = np.asarray(t, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    order = np.argsort(t)
    t, d = t[order], d[order]
    spline = UnivariateSpline(t, d, k=3, s=len(t) * smooth ** 2)
    grid = np.linspace(t[0], t[-1], GRID)
    tilt = np.degrees(np.arctan(spline.derivative()(grid)))[_COBB_MARGIN:-_COBB_MARGIN]
    return float(tilt.max() - tilt.min())
