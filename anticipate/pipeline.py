"""End-to-end run for one product: retrieve, find parts, rank, emit, render, and (on a benchmark) spatial stats."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import knowledge as K
from .render import visible_change
from .rank import build, rank, top_k_modes

OBJECT_NAME = {"metal_nut": "metal nut", "transistor": "transistor", "toothbrush": "toothbrush head",
               "candle": "candle", "capsules": "capsule", "cashew": "cashew nut", "chewinggum": "chewing gum",
               "fryum": "snack", "pipe_fryum": "snack", "macaroni1": "macaroni", "macaroni2": "macaroni",
               "pcb1": "circuit board", "pcb2": "circuit board", "pcb3": "circuit board", "pcb4": "circuit board"}


COLS = np.array([[29, 65, 73], [201, 135, 60], [44, 94, 101], [180, 74, 60], [120, 150, 80], [90, 90, 160]])


def overlay(img: Image.Image, masks: dict, path: Path, gt: np.ndarray | None = None, title: str = ""):
    """Save the photo with each part tinted and labelled, and the real defect (if given) outlined in red."""
    from PIL import ImageDraw
    from scipy import ndimage
    a = np.asarray(img.convert("RGB")).astype(float)
    shown = [(k, v) for k, v in masks.items() if k not in ("object", "whole part")]
    for i, (name, m) in enumerate(shown):
        a[m] = 0.55 * a[m] + 0.45 * COLS[i % len(COLS)]
    if gt is not None and gt.any():
        edge = gt ^ ndimage.binary_erosion(gt, iterations=max(2, img.size[0] // 200))
        a[edge] = [220, 30, 30]
    im = Image.fromarray(a.astype(np.uint8)); d = ImageDraw.Draw(im)
    y = 6
    for i, (name, _) in enumerate(shown):
        d.rectangle([6, y, 20, y + 12], fill=tuple(int(c) for c in COLS[i % len(COLS)])); d.rectangle([24, y - 1, 30 + 7 * len(name), y + 13], fill=(0, 0, 0)); d.text((26, y), name, fill=(255, 255, 255))
        y += 18
    if title:
        d.rectangle([4, im.size[1] - 20, 10 + 7 * len(title), im.size[1] - 4], fill=(0, 0, 0))
        d.text((6, im.size[1] - 18), title, fill=(255, 255, 255))
    im.save(path)


def render_panel(img: Image.Image, region: np.ndarray, rendered: Image.Image, label: str, path: Path):
    """Good photo | region to paint (tinted) | rendered result, with the defect name underneath."""
    from PIL import ImageDraw
    W, H = img.size
    tint = np.asarray(img.convert("RGB")).astype(float); tint[region] = 0.4 * tint[region] + 0.6 * np.array([201, 135, 60])
    panel = Image.new("RGB", (3 * W + 20, H + 28), "white")
    for i, im in enumerate([img, Image.fromarray(tint.astype(np.uint8)), rendered]):
        panel.paste(im.convert("RGB"), (i * (W + 10), 0))
    d = ImageDraw.Draw(panel)
    for i, t in enumerate(["good part", "predicted region", "rendered: " + label]):
        d.text((i * (W + 10) + 4, H + 8), t, fill=(20, 38, 42))
    panel.save(path)


def run_product(key: str, images: list[Path], out: Path, k: int = 10, arms=("prior", "card_only", "full"),
                ranker=None, lam: float = 0.7):
    """Phase 1: retrieve and rank under each arm, and write result.json."""
    kb, cards, sources = K.load_kb(), K.load_cards(), K.load_sources()
    card = cards[key]
    out.mkdir(parents=True, exist_ok=True)
    pics = [Image.open(p).convert("RGB").resize((448, 448)) for p in images[:2]]
    entries = K.retrieve(card, kb)
    result = {"product": key, "frozen": K.check_frozen(), "retrieved": [e.id for e in entries], "arms": {}}

    for arm in arms:
        hyps = build(card, entries, K.pair, sources)
        if arm != "prior" and ranker is not None:
            ranker.use_images = arm == "full"
            for h in hyps:
                h.vlm = ranker.rate(card, h, pics)
        ranked = rank(hyps, lam=lam if arm != "prior" else 0.0)
        top = top_k_modes(ranked, k)
        result["arms"][arm] = {"ranked": [h.__dict__ for h in ranked], "top_k": [h.__dict__ for h in top]}

    from .route import plan, write
    final = arms[-1]
    insp = plan(card, entries, [type("H", (), {"entry_id": d["entry_id"]}) for d in result["arms"][final]["ranked"]])
    write(insp, out)
    result["inspection_plan"] = insp["counts"]
    (out / "result.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    return result


def _marks(key: str, good_dir: Path | None):
    """The product's part marks, with the marked good photo attached for registration."""
    m = K.load_marks(key)

    def attach(v):
        f = Path(good_dir) / v.get("ref", "good_0.png") if good_dir is not None else None
        return dict(v, _ref=np.asarray(Image.open(f).convert("RGB"))) if f is not None and f.exists() else v
    if not m:
        return m
    if m.get("views"):
        return dict(m, views=[attach(v) for v in m["views"]])
    return attach(m)


def regions_and_render(key: str, images: list[Path], out: Path, finder, inpainter=None, n_render: int = 3,
                       n_variants: int = 3, n_tries: int = 3, verifier=None, heat=None, placer=None):
    """Phase 2 (after the ranking model is unloaded): find the parts used by the final ranking on a good photo,
    save an overlay, and render the top camera-visible, drawable hypotheses inside their parts.

    Each hypothesis gets `n_variants` regions (placement, size and severity vary; the region's shape follows the
    entry's `shape`), each rendered with `n_tries` seeds. All tries are saved under tries/. If a verifier is given
    they are checked at once; otherwise verify_renders() checks them later, after the inpainter is unloaded.
    `heat` optionally maps (entry id, part) to a placement heatmap; `placer` = (model, Features) computes one from
    each entry's description (pairing.py)."""
    from .render import entry_prompt, shaped_region, variants
    from .route import lane
    res = json.loads((out / "result.json").read_text(encoding="utf-8"))
    arm = "full" if "full" in res["arms"] and res["arms"]["full"]["ranked"][0].get("vlm") is not None else "prior"
    final = res["arms"][arm]["top_k"]
    parts = sorted({h["part"] for h in final})
    img = Image.open(images[0]).convert("RGB")
    card = K.load_cards()[key]
    kb = {e.id: e for e in K.load_kb()}
    found = finder.find(img, OBJECT_NAME.get(key, key.replace("_", " ")), parts, layout=card.part_layout,
                        layout_kind=card.layout_kind, marks=_marks(key, Path(images[0]).parent))
    overlay(img, found["masks"], out / "parts_overlay.png")
    for p, m in found["masks"].items():
        Image.fromarray((m * 255).astype(np.uint8)).save(out / f"part_{p.replace(' ', '_')}.png")
    res["regions"] = found["report"]; res["final_arm"] = arm
    if inpainter is not None:
        (out / "tries").mkdir(exist_ok=True)
        n = 0
        for i, h in enumerate(final):
            e = kb.get(h["entry_id"])
            if e is None or lane(e, card) != "render":
                continue
            part = found["masks"].get(h["part"], found["masks"]["object"])
            name = f"render_{n + 1}_{h['entry_id'].replace('.', '_')}"
            prompt = entry_prompt(e, card)
            hm = (heat or {}).get((h["entry_id"], h["part"]))
            if hm is None and placer is not None:          # learned placement from the description (pairing.py)
                from .evaluate import embed
                from .pairing import heat_for
                net, feats = placer
                hm = heat_for(net, feats, images[0], embed([e.visual_descriptors])[0], img.size)
                meta_heat = {"mass_in_part": round(float((hm * part).sum() / max(hm.sum(), 1e-9)), 3)}
            else:
                meta_heat = None
            meta = {"prompt": prompt, "shape": e.shape, "status": "pending", "variants": [],
                    "placement": "learned" if hm is not None else "uniform in part"}
            if meta_heat:
                meta["heat"] = meta_heat
                np.save(out / "tries" / f"{name}_heat.npy", hm.astype(np.float16))
            for j, v in enumerate(variants(n_variants, seed=i + 1)):
                region = shaped_region(part, e.shape, seed=v["seed"], heat=hm, scale=v["scale"])
                if not region.any():
                    continue
                Image.fromarray((region * 255).astype(np.uint8)).save(out / "tries" / f"{name}_v{j}_region.png")
                tries = []
                for t in range(n_tries):
                    sd = v["seed"] * 10 + t
                    r = inpainter(img, region, prompt, seed=sd, guidance=7.5 + 5 * (v["severity"] - 1.2))
                    f = f"{name}_v{j}_t{t}.png"; r.save(out / "tries" / f)
                    tries.append({"seed": sd, "file": f, "change": round(visible_change(img, r, region), 4)})
                meta["variants"].append({**v, "region": f"{name}_v{j}_region.png", "tries": tries})
            h["render_meta"] = meta; h["render_name"] = name; n += 1
            if n == n_render:
                break
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    if inpainter is not None:
        if verifier is not None:
            verify_renders(key, images, out, verifier)
        else:
            choose_renders(key, images, out, score=None)
    return json.loads((out / "result.json").read_text(encoding="utf-8"))


def verify_renders(key: str, images: list[Path], out: Path, verifier, threshold: float = 0.5):
    """Phase 3: the vision-language model checks every try on the zoomed area; the best try of each variant is
    kept if it passes, and a hypothesis with no passing variant is reported as not drawn."""
    from .render import crop_window
    card = K.load_cards()[key]
    kb = {e.id: e for e in K.load_kb()}
    img = Image.open(images[0]).convert("RGB")

    def score(h, v, t, region):
        x0, y0, side = crop_window(region)
        r = Image.open(out / "tries" / t["file"]).convert("RGB")
        box = (x0, y0, x0 + side, y0 + side)
        return verifier(img.crop(box), r.crop(box), kb[h["entry_id"]].visual_descriptors, h["part"], card.product)
    return choose_renders(key, images, out, score=score, threshold=threshold)


def choose_renders(key: str, images: list[Path], out: Path, score=None, threshold: float = 0.5):
    """Keep the best try of each variant (by the verifier's score, or by visible change when there is none) and
    write the main render (best variant), the variants and their panels."""
    res = json.loads((out / "result.json").read_text(encoding="utf-8"))
    img = Image.open(images[0]).convert("RGB")
    for h in res["arms"][res["final_arm"]]["top_k"]:
        meta = h.get("render_meta")
        if not meta or not meta.get("variants"):
            continue
        kept = []
        for j, v in enumerate(meta["variants"]):
            region = np.asarray(Image.open(out / "tries" / v["region"]).convert("L")) > 0
            for t in v["tries"]:
                t["verify"] = None if score is None else round(float(score(h, v, t, region)), 4)
            key_ = (lambda t: t["verify"]) if score is not None else (lambda t: t["change"])
            best = max(v["tries"], key=key_)
            v["chosen"] = best["file"]
            ok = score is None or best["verify"] >= threshold
            v["status"] = "drawn" if ok else "not drawn"
            if ok:
                kept.append((key_(best), j, best, region))
        name = h["render_name"]
        meta["status"] = "drawn" if kept else "not drawn"
        meta["verified"] = score is not None
        for _, j, best, region in kept:
            r = Image.open(out / "tries" / best["file"]).convert("RGB")
            r.save(out / f"{name}_v{j}.png")
        if kept:
            top = max(kept, key=lambda k: k[0])
            r = Image.open(out / "tries" / top[2]["file"]).convert("RGB")
            r.save(out / f"{name}.png")
            Image.fromarray((top[3] * 255).astype(np.uint8)).save(out / f"{name}_region.png")
            render_panel(img, top[3], r, f"{h['mode']} on the {h['part']}", out / f"{name}_panel.png")
            h["render"] = f"{name}.png"; meta["chosen_variant"] = top[1]
        else:
            h.pop("render", None)
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


def _jsonable(meas: dict) -> dict:
    return {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in meas.items()}


def spatial_stats(key: str, test_root: Path, parts: list[str], finder, out: Path, limit: int = 8,
                  good_dir: Path | None = None, dataset: str = "mvtec_ad", n_good: int = 20):
    """On the benchmark's photos: how much of each real defect falls inside each predicted part (spatial stats), and
    the measurements of every part on good training photos, good test photos and defect photos (measure.py).
    Writes spatial_stats.json and measure_stats.json."""
    from . import datasets as D
    from .measure import measure
    stats, card = {}, K.load_cards()[key]
    marks = _marks(key, good_dir)
    meas = {"train_good": [], "test_good": [], "test_bad": {}}
    name = OBJECT_NAME.get(key, key.replace("_", " "))

    def parts_of(path):
        img = Image.open(path).convert("RGB")
        return img, finder.find(img, name, parts, layout=card.part_layout, layout_kind=card.layout_kind, marks=marks)

    for p in D.train_good(dataset, test_root, key)[:n_good]:
        _, found = parts_of(p)
        meas["train_good"].append({q: _jsonable(measure(m)) for q, m in found["masks"].items()})
    groups = D.by_label(D.test_items(dataset, test_root, key), limit)
    for lab, items in groups.items():
        for j, it in enumerate(items):
            img, found = parts_of(it["image"])
            pm = {q: _jsonable(measure(m)) for q, m in found["masks"].items()}
            if lab == "good":
                meas["test_good"].append(pm); continue
            meas["test_bad"].setdefault(lab, []).append(pm)
            gt = np.asarray(Image.open(it["mask"]).convert("L").resize(img.size)) > 0
            if j < 2:     # keep two examples per labelled type for the report
                overlay(img, found["masks"], out / f"spatial_{lab.replace(' ', '_')}_{j}.png", gt=gt,
                        title=f"real defect: {lab}")
            for q, m in found["masks"].items():
                stats.setdefault(lab, {}).setdefault(q, []).append(
                    {"inside": int((m & gt).sum()), "defect": int(gt.sum()), "part": int(m.sum()), "image": int(m.size),
                     "fallback": found["report"].get(q, {}).get("fallback", False)})
    (out / "spatial_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    (out / "measure_stats.json").write_text(json.dumps(meas), encoding="utf-8")
    return stats
