"""Measurement checks for defect modes that change shape, size, count or position (shape geometric or structural).

Such modes (a bent lead, a squeezed capsule, a missing core, a broken edge) cannot be painted into a photo, but they
change the part masks that regions.py already finds. Each part of a good unit is measured, a normal range is learned
from good photos only (median and robust spread), and a new photo is flagged when a measurement falls outside it.
Each knowledge-base entry's `dimension` names which measurements check it (DIMENSION below).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

N_SLICES = 20
DIMENSION = {"length": ["length"], "width": ["width", "profile"], "area": ["area"], "angle": ["angle"],
             "count": ["components"], "period": ["period"], "position": ["centroid_x", "centroid_y"],
             "outline": ["solidity", "profile", "elongation"]}


def _axes(mask):
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(np.float64); c = pts.mean(0)
    _, sv, vt = np.linalg.svd(pts - c, full_matrices=False)
    return pts, c, vt, sv


def _solidity(mask) -> float:
    from scipy.spatial import ConvexHull, QhullError
    ys, xs = np.nonzero(mask)
    try:
        hull = ConvexHull(np.stack([xs, ys], 1))
    except (QhullError, ValueError):
        return 1.0
    return float(mask.sum() / max(hull.volume, 1.0))     # in 2D, volume is the hull's area


def measure(mask: np.ndarray) -> dict:
    """Measurements of one part mask. Lengths are fractions of the image's larger side, so sizes can be compared."""
    mask = np.asarray(mask, bool)
    H, W = mask.shape; scale = float(max(H, W))
    if mask.sum() < 5:
        return {"area": float(mask.mean()), "length": 0.0, "width": 0.0, "angle": 0.0, "elongation": 1.0,
                "components": 0.0, "period": 0.0, "centroid_x": 0.5, "centroid_y": 0.5, "solidity": 1.0,
                "profile": np.zeros(N_SLICES)}
    pts, c, vt, sv = _axes(mask)
    t = (pts - c) @ vt.T                                   # coordinates along (u) and across (v) the main axis
    u, v = t[:, 0], t[:, 1]
    lo, hi = np.percentile(u, [0.5, 99.5])
    bins = np.clip(((u - lo) / max(hi - lo, 1e-6) * N_SLICES).astype(int), 0, N_SLICES - 1)
    prof = np.array([np.ptp(v[bins == b]) if (bins == b).any() else 0.0 for b in range(N_SLICES)]) / scale
    if prof[: N_SLICES // 2].sum() < prof[N_SLICES // 2:].sum():   # orient: wider end first, as in layouts
        prof = prof[::-1]
    lab, n = ndimage.label(mask)
    sizes = ndimage.sum(mask, lab, range(1, n + 1)) if n else np.zeros(0)
    comps = int((sizes > 0.01 * mask.sum()).sum())
    occ = np.bincount(np.clip(((u - u.min()) / max(np.ptp(u), 1e-6) * 127).astype(int), 0, 127), minlength=128)
    spec = np.abs(np.fft.rfft(occ - occ.mean()))[2:40]
    period = 0.0
    if spec.size and spec.max() > 3 * np.median(spec) + 1e-9:
        period = float(np.ptp(u) / (np.argmax(spec) + 2) / scale)
    ang = float(np.degrees(np.arctan2(vt[0, 1], vt[0, 0])) % 180.0)
    return {"area": float(mask.mean()), "length": float((hi - lo) / scale),
            "width": float(np.percentile(np.abs(v), 99) * 2 / scale), "angle": ang,
            "elongation": float(sv[0] / max(sv[1], 1e-6)), "components": float(comps), "period": period,
            "centroid_x": float(c[0] / W), "centroid_y": float(c[1] / H), "solidity": _solidity(mask),
            "profile": prof}


def fit_ranges(samples: list[dict]) -> dict:
    """Median and robust spread (1.4826 x MAD) of each measurement over good photos; the profile is fitted per slice."""
    out = {}
    for name in samples[0]:
        x = np.array([s[name] for s in samples], dtype=np.float64)
        med = np.median(x, axis=0)
        mad = 1.4826 * np.median(np.abs(x - med), axis=0)
        floor = 0.02 * np.abs(med) + (1e-3 if name != "angle" else 2.0)
        out[name] = (med, np.maximum(mad, floor))
    return out


def score(meas: dict, ranges: dict, k: float = 4.0, names=None) -> dict:
    """Robust z of each measurement against the good range; `names` limits it to the measurements a dimension uses."""
    z = {}
    for name, (med, mad) in ranges.items():
        if names is not None and name not in names:
            continue
        if name == "angle":
            d = np.abs(meas[name] - med) % 180.0; d = min(d, 180.0 - d); z[name] = float(d / mad)
        elif name == "profile":
            z[name] = float(np.max(np.abs(np.asarray(meas[name]) - med) / mad))
        else:
            z[name] = float(abs(meas[name] - med) / mad)
    return {"z": z, "flagged": sorted(n for n, v in z.items() if v > k), "max_z": max(z.values()) if z else 0.0}


def names_for(dimension: str | None) -> list[str] | None:
    return DIMENSION.get(dimension) if dimension else None


def auroc(good: list[float], bad: list[float]) -> float:
    """Area under the ROC curve by ranks (ties count half); 0.5 is chance."""
    g, b = np.asarray(good, float), np.asarray(bad, float)
    if not len(g) or not len(b):
        return float("nan")
    gt = (b[:, None] > g[None, :]).sum() + 0.5 * (b[:, None] == g[None, :]).sum()
    return float(gt / (len(g) * len(b)))


def image_score(parts: dict, ranges_by_part: dict, names=None) -> float:
    """Largest robust z over the parts of one photo (parts: part name -> mask)."""
    return max((score(measure(m), ranges_by_part[p], names=names)["max_z"]
                for p, m in parts.items() if p in ranges_by_part), default=0.0)


def evaluate_measured(stats: dict, names_by_label: dict | None = None) -> dict:
    """AUROC per label from measure_stats.json (measurements already taken: part -> measurement dict)."""
    tg = stats["train_good"]
    parts = set().union(*[set(d) for d in tg]) if tg else set()
    ranges = {p: fit_ranges([d[p] for d in tg if p in d]) for p in parts}

    def img(d, names):
        return max((score(m, ranges[p], names=names)["max_z"] for p, m in d.items() if p in ranges), default=0.0)
    out = {}
    for label, photos in stats["test_bad"].items():
        names = (names_by_label or {}).get(label)
        g = [img(d, names) for d in stats["test_good"]]
        out[label] = {"auroc": auroc(g, [img(d, names) for d in photos]), "n_good": len(g), "n_bad": len(photos)}
    return out


def evaluate(train_good: list[dict], test_good: list[dict], test_bad: dict, names_by_label: dict | None = None) -> dict:
    """AUROC per label. train_good / test_good: lists of {part: mask}; test_bad: label -> list of {part: mask}.
    Ranges come from train_good only; names_by_label optionally limits each label to its dimension's measurements."""
    parts = set().union(*[set(d) for d in train_good])
    ranges = {p: fit_ranges([measure(d[p]) for d in train_good if p in d]) for p in parts}
    out = {}
    for label, photos in test_bad.items():
        names = (names_by_label or {}).get(label)
        g = [image_score(d, ranges, names) for d in test_good]
        b = [image_score(d, ranges, names) for d in photos]
        out[label] = {"auroc": auroc(g, b), "n_good": len(g), "n_bad": len(b)}
    return out
