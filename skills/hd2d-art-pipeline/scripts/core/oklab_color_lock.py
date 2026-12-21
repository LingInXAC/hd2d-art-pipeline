"""Shared OKLab palette color lock with 4-zone protection (zero spatial filtering or alpha edits).

Protected zones left untouched:
1. Head/face region (explicit face_box + automatic upper 46% & warm skin/brow heuristics)
2. Cool steel / silver weapon highlights
3. High-saturation small ornaments / accents
4. Outer 2-pixel chroma-despill boundary ring
"""

from __future__ import annotations

import numpy as np


def _lab(rgb: np.ndarray) -> np.ndarray:
    s = rgb.astype(float) / 255.0
    linear = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    lms = linear @ np.array([
        [0.41222147, 0.53633254, 0.05144599],
        [0.21190350, 0.68069955, 0.10739696],
        [0.08830246, 0.28171884, 0.62997870],
    ]).T
    return np.cbrt(lms) @ np.array([
        [0.21045426, 0.79361779, -0.00407205],
        [1.97799850, -2.42859220, 0.45059371],
        [0.02590404, 0.78277177, -0.80867577],
    ]).T


def protection(frame: np.ndarray, face_box=None) -> tuple[np.ndarray, np.ndarray]:
    """Return (face_mask, full_protected_mask) for an HxWx4 uint8 RGBA frame."""
    r, g, b, a = frame.astype(int).transpose(2, 0, 1)
    fg = a > 0
    y, x = np.where(fg)
    face = np.zeros_like(fg)
    if face_box is not None:
        x0, y0, x1, y1 = face_box
        if not (0 <= x0 < x1 <= fg.shape[1] and 0 <= y0 < y1 <= len(fg)):
            raise ValueError("invalid face-box")
        face[y0:y1, x0:x1] = True
    if y.size:
        # Include brows/eyes and the entire upper head, including back views.
        face[: int(y.min() + 0.46 * np.ptp(y)) + 1] = True
        face |= fg & (r > g + 6) & (g > b + 4) & (r > 108)
    steel = (b >= r - 8) & (b > 128) & (np.ptp(frame[..., :3], axis=2) < 44)
    accent = np.ptp(frame[..., :3], axis=2) > 0.42 * frame[..., :3].max(2)
    inside = fg.copy()
    for _ in range(2):
        p = np.pad(inside, 1)
        inside &= p[1:-1, :-2] & p[1:-1, 2:] & p[:-2, 1:-1] & p[2:, 1:-1]
    return face, face | steel | accent | ~inside


def lock_frames(frames, *, face_box=None, master=None, strength: float = 0.6):
    """Snap non-protected pixels across frames toward a shared <=96-color OKLab palette."""
    source = frames[0] if master is None else master
    colors, counts = np.unique(source[source[..., 3] > 0, :3], axis=0, return_counts=True)
    palette = colors[np.argsort(-counts)[:96]]
    lab = _lab(palette)
    result, stats = [], []
    for src in frames:
        face, protected = protection(src, face_box)
        out = src.copy()
        if len(palette):
            rgb = src[~protected, :3]
            for i in range(0, len(rgb), 1024):
                part = rgb[i : i + 1024]
                d = ((_lab(part)[:, None] - lab) ** 2).sum(2)
                best = d.argmin(1)
                close = d.min(1) <= 0.075**2
                part[close] = np.rint(part[close] * (1.0 - strength) + palette[best[close]] * strength)
            out[~protected, :3] = rgb
        diff = (src != out).any(2)
        stats.append(
            dict(
                face_changed_px=int(diff[face].sum()),
                changed_px=int(diff.sum()),
                face_px=int((face & (src[..., 3] > 0)).sum()),
            )
        )
        if diff[face].any() or not np.array_equal(src[..., 3], out[..., 3]):
            raise AssertionError("face or alpha changed")
        result.append(out)
    return result, stats
