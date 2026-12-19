"""Synthetic defect photos for the downstream detector (plan section 8): the usefulness test of the renders.

Four arms, all made from the test product's *good* training photos, never from its defect photos:
  perlin     DRAEM-style: a Perlin-noise blob on the object, filled with texture from a photo of the other dataset.
             No knowledge of the product (CPU).
  text_only  our hypotheses (blind knowledge-base list, part, region shape), plain SDXL inpainting.
  ours       the same hypotheses, regions and seeds, SDXL with the defect LoRA trained on the other dataset.
  mirage     MIRAGE's defect list for the product, same generator (with the LoRA), region of a random shape anywhere on
             the object: MIRAGE names defects but not the part or the shape, so this isolates our knowledge.
text_only against ours isolates the LoRA; mirage against ours isolates the listing, part and shape.

The label of a rendered sample is the part of the region that actually changed (render.visible change, smoothed), not
the whole region: a try that changed nothing is dropped and counted, so a weak generator yields fewer samples.
Layout: <out>/<product>/<arm>/<i>.jpg and <i>_mask.png, plus meta.jsonl per arm.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ARMS = ("perlin", "text_only", "ours", "mirage", "ours_random")
RENDER_ARMS = ("text_only", "ours", "mirage", "ours_random")
SAVE_SIDE = 1024


# --------------------------------------------------------------------------------------------- Perlin (DRAEM style)
def _perlin(shape, res, rng):
    """2D Perlin noise of `shape` with `res` periods per axis (shape divisible by res)."""
    def f(t):
        return 6 * t ** 5 - 15 * t ** 4 + 10 * t ** 3
    d = (shape[0] // res[0], shape[1] // res[1])
    grid = np.mgrid[0:res[0]:res[0] / shape[0], 0:res[1]:res[1] / shape[1]].transpose(1, 2, 0) % 1
    ang = 2 * np.pi * rng.random((res[0] + 1, res[1] + 1))
    g = np.dstack((np.cos(ang), np.sin(ang)))
    tile = lambda a, b, c, e: np.repeat(np.repeat(g[a:b, c:e], d[0], 0), d[1], 1)
    dot = lambda gr, sx, sy: (np.dstack((grid[..., 0] + sx, grid[..., 1] + sy)) * gr[:shape[0], :shape[1]]).sum(2)
    n00 = dot(tile(0, -1, 0, -1), 0, 0); n10 = dot(tile(1, None, 0, -1), -1, 0)
    n01 = dot(tile(0, -1, 1, None), 0, -1); n11 = dot(tile(1, None, 1, None), -1, -1)
    t = f(grid)
    n0 = n00 * (1 - t[..., 0]) + t[..., 0] * n10; n1 = n01 * (1 - t[..., 0]) + t[..., 0] * n11
    return np.sqrt(2) * ((1 - t[..., 1]) * n0 + t[..., 1] * n1)


def perlin_anomaly(img: np.ndarray, obj: np.ndarray, texture: np.ndarray, rng, side: int = 256):
    """Paste texture through a thresholded Perlin blob that lies on the object. Returns (image, mask) or None."""
    H, W = obj.shape
    for _ in range(10):
        s = 2 ** rng.integers(1, 5)
        noise = _perlin((side, side), (s, s), rng)
        blob = np.asarray(Image.fromarray(((noise > 0.5) * 255).astype(np.uint8)).resize((W, H), Image.NEAREST)) > 0
        m = blob & obj
        if 0.002 < m.mean() < 0.15:
            break
    else:
        return None
    tex = np.asarray(Image.fromarray(texture).resize((W, H)), np.float32)
    beta = rng.uniform(0.1, 0.8)                     # DRAEM: partly transparent, so the defect is not always obvious
    out = img.astype(np.float32).copy()
    out[m] = beta * out[m] + (1 - beta) * tex[m]
    return out.round().astype(np.uint8), m


def object_mask(img: np.ndarray) -> np.ndarray:
    """Rough foreground for Perlin placement when no part finder is used: pixels far from the border colour."""
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]).astype(np.float32)
    d = np.linalg.norm(img.astype(np.float32) - np.median(border, 0), axis=2)
    m = ndimage.binary_opening(d > max(25.0, np.percentile(d, 60)), iterations=2)
    lab, n = ndimage.label(m)
    if n == 0:
        return np.ones(img.shape[:2], bool)
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    keep = 1 + np.flatnonzero(sizes >= 0.2 * sizes.max())     # several pieces in one photo (candles, macaroni)
    return ndimage.binary_fill_holes(np.isin(lab, keep))


# --------------------------------------------------------------------------------------------- rendered arms
def change_mask(before: Image.Image, after: Image.Image, region: np.ndarray, thr: float = 0.05,
                min_px: int = 30) -> np.ndarray | None:
    """Where the render actually differs from the good photo, inside the region (None if almost nothing changed)."""
    a = np.asarray(before, np.float32) / 255; b = np.asarray(after, np.float32) / 255
    d = ndimage.gaussian_filter(np.abs(a - b).mean(2), 1.5)
    m = ndimage.binary_closing((d > thr) & region, iterations=2)
    m = ndimage.binary_fill_holes(m) & ndimage.binary_dilation(region, iterations=2)
    return m if m.sum() >= min_px else None


def mirage_prompt(text: str, card) -> str:
    name, _, desc = text.partition(":")
    body = f"{desc.strip()}, {name.strip()}" if desc.strip() else name.strip()
    return f"close-up photo of {body}, on {card.material}, {card.surface_finish}, industrial inspection macro photo, sharp focus"


def _save(img: Image.Image, mask: np.ndarray, d: Path, i: int):
    s = SAVE_SIDE / max(img.size)
    size = (round(img.size[0] * s), round(img.size[1] * s)) if s < 1 else img.size
    img.resize(size, Image.LANCZOS).save(d / f"{i:03d}.jpg", quality=93)
    Image.fromarray((mask * 255).astype(np.uint8)).resize(size, Image.NEAREST).save(d / f"{i:03d}_mask.png")


def render_sets(key: str, card, bases: list[Path], entries: list, mirage: list[str], out: Path, finder, inpainter,
                lora: str, n: int = 24, steps: int = 30, marks=None, object_name: str | None = None, ont=None,
                arms=("text_only", "ours", "mirage"), prompts: list[str] | None = None):
    """Rendered sets for one product. `entries`: our ranked camera-visible entries (render lane); `lora`: the name of
    the inpainter's LoRA trained on the other dataset. ours_random is ours with one change: the region (same shape,
    scale and seed) is placed anywhere on the object instead of on the part the defect was paired with, to measure
    what the part placement adds. `prompts`: one per entry (the named forms of the naming step, the entry repeated
    for each of its forms); default entry_prompt of the entry."""
    from . import knowledge as K
    from .render import shaped_region, variants
    from .render import entry_prompt
    out = Path(out); stats = {}
    dirs = {a: out / a for a in arms}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    parts_needed = sorted({p for e in entries for p in K.pair(e, card, ont)})
    found = {}
    def parts_of(b):
        if b not in found:
            img = Image.open(b).convert("RGB")
            f = finder.find(img, object_name or key.replace("_", " "), parts_needed, layout=card.part_layout,
                            layout_kind=card.layout_kind, marks=marks)
            found[b] = (img, f["masks"])
        return found[b]
    meta = {a: [] for a in dirs}
    shapes = ["spot", "line", "area", "edge"]
    for i in range(n):
        b = bases[i % len(bases)]
        img, masks = parts_of(b)
        v = variants(1, seed=1000 + i)[0]
        g = 7.5 + 5 * (v["severity"] - 1.2)
        jobs = []
        if entries:
            e = entries[i % len(entries)]
            part_name = next((p for p in K.pair(e, card, ont) if p in masks and masks[p].any()), "object")
            region = shaped_region(masks.get(part_name, masks["object"]), e.shape, seed=v["seed"], scale=v["scale"])
            prompt = prompts[i % len(entries)] if prompts else entry_prompt(e, card)
            jobs += [("text_only", None, region, prompt, {"entry": e.id, "part": part_name, "shape": e.shape}),
                     ("ours", lora, region, prompt, {"entry": e.id, "part": part_name, "shape": e.shape})]
            if "ours_random" in arms:
                rnd = shaped_region(masks["object"], e.shape, seed=v["seed"], scale=v["scale"])
                jobs.append(("ours_random", lora, rnd, prompt, {"entry": e.id, "part": "object (random)",
                                                                "paired_part": part_name, "shape": e.shape}))
        if mirage and "mirage" in arms:
            t = mirage[i % len(mirage)]
            shp = shapes[np.random.default_rng(v["seed"]).integers(len(shapes))]
            region = shaped_region(masks["object"], shp, seed=v["seed"], scale=v["scale"])
            jobs.append(("mirage", lora, region, mirage_prompt(t, card), {"mirage": t, "shape": shp}))
        for arm, lr, region, prompt, info in jobs:
            if arm not in arms:
                continue
            stats.setdefault(arm, {"tried": 0, "kept": 0}); stats[arm]["tried"] += 1
            if not region.any():
                continue
            inpainter.use_lora(lr)
            r = inpainter(img, region, prompt, seed=v["seed"], steps=steps, guidance=g)
            m = change_mask(img, r, region)
            if m is None:
                continue
            j = stats[arm]["kept"]; stats[arm]["kept"] += 1
            _save(r, m, dirs[arm], j)
            meta[arm].append({"i": j, "base": Path(b).name, "prompt": prompt, "seed": v["seed"], **info})
    inpainter.use_lora(None)
    for a, rows in meta.items():
        (dirs[a] / "meta.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return stats


def perlin_set(bases: list[Path], textures: list[Path], out: Path, n: int = 24, seed: int = 0):
    d = Path(out) / "perlin"; d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed); kept = 0; rows = []
    for i in range(n * 3):
        if kept == n:
            break
        b = bases[i % len(bases)]
        img = np.asarray(Image.open(b).convert("RGB"))
        tex = np.asarray(Image.open(textures[rng.integers(len(textures))]).convert("RGB"))
        r = perlin_anomaly(img, object_mask(img), tex, rng)
        if r is None:
            continue
        _save(Image.fromarray(r[0]), r[1], d, kept)
        rows.append({"i": kept, "base": Path(b).name}); kept += 1
    (d / "meta.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return {"tried": n, "kept": kept}


def load_set(d: Path):
    """(image paths, mask paths) of one arm's saved samples."""
    d = Path(d)
    imgs = sorted(p for p in d.glob("*.jpg"))
    return imgs, [d / f"{p.stem}_mask.png" for p in imgs]
