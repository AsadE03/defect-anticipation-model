"""Drawing: paint a visible defect form into its part.

SDXL inpainting with a defect LoRA trained on the other dataset's real defects (SD 1.5 inpainting as a fallback), driven
by the form's own text prompt and a region shaped by the defect (line, spot, edge band, area) inside the predicted part.
The model inpaints a crop around the region at its full resolution and the result is pasted back: on the whole photo
the region is only a few dozen pixels and the model just smooths it over.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def sample_region(part_mask: np.ndarray, frac: float = 0.08, seed: int = 0) -> np.ndarray:
    """A smooth blob covering about `frac` of the part, placed inside the part."""
    rng = np.random.default_rng(seed)
    ys, xs = np.nonzero(part_mask)
    if len(ys) == 0:
        return part_mask
    i = rng.integers(len(ys)); cy, cx = ys[i], xs[i]
    H, W = part_mask.shape
    r = max(6, int(np.sqrt(frac * part_mask.sum() / np.pi)))
    yy, xx = np.ogrid[:H, :W]
    noise = ndimage.gaussian_filter(rng.standard_normal((H, W)), r / 2)
    blob = ((yy - cy) ** 2 + (xx - cx) ** 2) < (r * (1 + 0.6 * noise / (np.abs(noise).max() + 1e-6))) ** 2
    return blob & part_mask


def _pick(part_mask: np.ndarray, rng, heat: np.ndarray | None = None):
    """A point inside the part, drawn from the placement heatmap when one is given, else uniformly."""
    ys, xs = np.nonzero(part_mask)
    if heat is not None:
        w = np.asarray(heat, np.float64)[ys, xs]
        if w.sum() > 0:
            i = rng.choice(len(ys), p=w / w.sum())
            return ys[i], xs[i]
    i = rng.integers(len(ys))
    return ys[i], xs[i]


def shaped_region(part_mask: np.ndarray, shape: str, seed: int = 0, heat: np.ndarray | None = None,
                  scale: float = 1.0) -> np.ndarray:
    """A region inside the part whose shape follows how the defect looks (the entry's `shape`):
    line: a thin, slightly wandering strip (crack, scratch, seam); spot: a small disc (speck, pit, hole);
    edge: a band along the part's boundary (chip, burr, fray); area and marking: a blob. `scale` varies the size
    for augmentation; `heat` (same size as the photo) places it where defects are expected."""
    part_mask = np.asarray(part_mask, bool)
    if not part_mask.any():
        return part_mask
    rng = np.random.default_rng(seed)
    H, W = part_mask.shape
    ys, xs = np.nonzero(part_mask)
    extent = max(np.ptp(ys), np.ptp(xs)) + 1
    yy, xx = np.ogrid[:H, :W]
    if shape == "line":
        cy, cx = _pick(part_mask, rng, heat)
        length = scale * rng.uniform(0.2, 0.4) * extent
        width = max(2.0, scale * 0.012 * max(H, W))
        ang = rng.uniform(0, np.pi)
        t = np.linspace(-0.5, 0.5, 60) * length
        wander = np.cumsum(rng.normal(0, 0.06, 60)); wander -= wander.mean()
        py = cy + t * np.sin(ang) + wander * length * 0.15 * np.cos(ang)
        px = cx + t * np.cos(ang) - wander * length * 0.15 * np.sin(ang)
        line = np.zeros((H, W), bool)
        iy, ix = np.clip(py.round().astype(int), 0, H - 1), np.clip(px.round().astype(int), 0, W - 1)
        line[iy, ix] = True
        line = ndimage.distance_transform_edt(~line) <= width / 2
        return line & part_mask
    if shape == "spot":
        cy, cx = _pick(part_mask, rng, heat)
        r = max(3.0, scale * rng.uniform(0.015, 0.03) * max(H, W))
        return (((yy - cy) ** 2 + (xx - cx) ** 2) <= r ** 2) & part_mask
    if shape == "edge":
        rim = part_mask & ~ndimage.binary_erosion(part_mask, iterations=2)
        cy, cx = _pick(rim if rim.any() else part_mask, rng, heat)
        r = scale * rng.uniform(0.05, 0.09) * extent
        depth = max(3, int(scale * 0.04 * extent))
        band = part_mask & ~ndimage.binary_erosion(part_mask, iterations=depth)
        return band & (((yy - cy) ** 2 + (xx - cx) ** 2) <= r ** 2)
    frac = 0.15 if shape == "area" else 0.3
    return sample_region(part_mask, frac=frac * scale ** 2, seed=seed)


def variants(n: int, seed: int = 0) -> list[dict]:
    """Augmentation settings for n renders of one hypothesis: placement seed, size and severity."""
    rng = np.random.default_rng(seed)
    return [{"seed": int(seed * 1000 + i), "scale": float(rng.uniform(0.7, 1.3)),
             "severity": float(rng.choice([1.2, 1.4, 1.6]))} for i in range(n)]


def crop_window(mask: np.ndarray, context: float = 3.5):
    """Square window around the region, `context` times its size, so the model sees the defect area up close."""
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    side = int(min(min(W, H), max(96, context * max(np.ptp(ys) + 1, np.ptp(xs) + 1))))
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    return int(np.clip(cx - side // 2, 0, W - side)), int(np.clip(cy - side // 2, 0, H - side)), side


def defect_text(hyp_prompt: str) -> str:
    """The visual description alone (the hypothesis prompt adds 'on the <part> of a <product>, ...')."""
    return hyp_prompt.split(", on the ")[0]


def render_prompt(hyp_prompt: str, material: str) -> str:
    """Short prompt about the defect itself: in the close-up crop the product is already visible."""
    return f"close-up photo of {defect_text(hyp_prompt)}, {material}, industrial macro photo, sharp focus"


def entry_prompt(entry, card) -> str:
    """Prompt built from the whole knowledge-base entry and the card: what the defect looks like, its name and
    synonyms, and the material and finish it sits on. The part is not named: the close-up crop already shows it."""
    syn = f" ({entry.synonyms[0]})" if entry.synonyms else ""
    return (f"close-up photo of {entry.visual_descriptors}, {entry.mode}{syn}, on {card.material}, "
            f"{card.surface_finish}, industrial inspection macro photo, sharp focus")


def named_prompt(name: str, look: str, card) -> str:
    """Prompt for one named form (naming step), in the caption form the defect LoRA was trained on: what it looks like
    first, then its name, then the material. Leading with the short name ("solder ball", "nicked lead") made SDXL draw
    the noun as an object (balls, wires, rods) in the first whole-pipeline run: 54% wrong by eye against 33%."""
    return (f"close-up photo of {look.rstrip('.')}, {name}, on {card.material}, {card.surface_finish}, "
            f"industrial inspection macro photo, sharp focus")


def clean_prompt(material: str) -> str:
    return f"close-up photo of a clean, undamaged {material} surface"


class Scorer:
    """CLIP check of a render: how much more the crop looks like the defect text than like a clean surface."""

    # this checkpoint ships safetensors; the base CLIP checkpoints ship only .bin files, which transformers refuses to
    # load with torch < 2.6 (run 4 failed on that)
    def __init__(self, model: str = "openai/clip-vit-large-patch14", device: str | None = None):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model, use_safetensors=True).to(self.dev).eval()
        self.proc = CLIPProcessor.from_pretrained(model)

    def __call__(self, crop: Image.Image, defect: str, clean: str) -> float:
        inp = self.proc(text=[defect, clean], images=crop, return_tensors="pt", padding=True).to(self.dev)
        with self.torch.no_grad():
            logits = self.model(**inp).logits_per_image[0]
        return float(logits[0] - logits[1]) / 100.0


def visible_change(good: Image.Image, rendered: Image.Image, region: np.ndarray) -> float:
    """Mean absolute pixel change inside the region, 0..1."""
    a = np.asarray(good, dtype=np.float32); b = np.asarray(rendered, dtype=np.float32)
    return float(np.abs(a - b)[region].mean() / 255.0) if region.any() else 0.0


def best_of(inpainter, image: Image.Image, region: np.ndarray, hyp_prompt: str, material: str, seeds,
            scorer=None, min_change: float = 0.02):
    """Render with several seeds and keep the try that changes the region visibly and looks most like the defect.

    Text-only inpainting often leaves a small region almost unchanged; the change floor drops those tries, and
    CLIP (defect text against a clean-surface text, on the crop) picks among the rest. The floor is low because a
    real fine crack changed the region less (0.03) than most artefacts did (run 4), so change alone cannot choose.
    """
    prompt = render_prompt(hyp_prompt, material)
    mask = ndimage.binary_dilation(region, iterations=4)
    x0, y0, side = crop_window(mask) if mask.any() else (0, 0, min(image.size))
    tries = []
    for sd in seeds:
        out = inpainter(image, region, prompt, seed=sd)
        ch = visible_change(image, out, region)
        cl = None
        if scorer is not None:
            try:
                cl = scorer(out.crop((x0, y0, x0 + side, y0 + side)), defect_text(hyp_prompt), clean_prompt(material))
            except Exception:          # noqa: BLE001 - a scorer failure must not stop rendering
                cl = None
        tries.append({"seed": int(sd), "change": round(ch, 4), "clip": None if cl is None else round(cl, 4),
                      "image": out})
    ok = [t for t in tries if t["change"] >= min_change] or tries
    best = max(ok, key=lambda t: (t["clip"] if t["clip"] is not None else 0.0, t["change"]))
    meta = {"prompt": prompt, "chosen_seed": best["seed"],
            "tries": [{k: v for k, v in t.items() if k != "image"} for t in tries]}
    return best["image"], meta


CANDIDATES = ["diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
              "stable-diffusion-v1-5/stable-diffusion-inpainting"]
NEGATIVE = ("clean, flawless, smooth, intact, undamaged, blurry, cartoon, illustration, text, watermark, "
            "different object")


class Inpainter:
    """Text-driven inpainting; tries each public checkpoint in turn (model repositories do get withdrawn)."""

    def __init__(self, model: str | None = None, device: str | None = None, lora: str | None = None,
                 lora_scale: float = 1.0):
        import torch
        from diffusers import AutoPipelineForInpainting
        self.torch = torch
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        errors = []
        for name in ([model] if model else CANDIDATES):
            try:
                self.pipe = AutoPipelineForInpainting.from_pretrained(
                    name, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev)
                self.name = name
                break
            except Exception as e:          # noqa: BLE001 - report every failed checkpoint, then give up
                errors.append(f"{name}: {type(e).__name__}")
        else:
            raise RuntimeError("no inpainting checkpoint could be loaded: " + "; ".join(errors))
        self.pipe.set_progress_bar_config(disable=True)
        self.size = 1024 if "xl" in self.name else 512
        self.base_name, self.loras, self.lora = self.name, {}, None
        if lora:                                    # defect LoRA from anticipate.train_lora (trained on the other dataset)
            self.add_lora(lora); self.use_lora(Path(lora).name, lora_scale)

    def add_lora(self, path, name: str | None = None):
        """Load a defect LoRA as a named adapter (kept unfused, so it can be switched on and off)."""
        name = name or Path(path).name
        self.pipe.load_lora_weights(str(path), adapter_name=name); self.loras[name] = str(path)
        self.pipe.disable_lora()
        return name

    def use_lora(self, name: str | None, scale: float = 1.0):
        """Switch to one loaded LoRA, or to plain SDXL with None."""
        if name is None:
            self.pipe.disable_lora(); self.lora = None; self.name = self.base_name
        else:
            self.pipe.enable_lora(); self.pipe.set_adapters([name], adapter_weights=[scale])
            self.lora = name; self.name = f"{self.base_name} + LoRA {name}"

    def __call__(self, image: Image.Image, region: np.ndarray, prompt: str, seed: int = 0, steps: int = 40,
                 context: float = 3.5, guidance: float = 9.0):
        W, H = image.size
        mask = ndimage.binary_dilation(region, iterations=4)
        if not mask.any():
            return image
        x0, y0, side = crop_window(mask, context)
        crop = image.crop((x0, y0, x0 + side, y0 + side))
        m = mask[y0:y0 + side, x0:x0 + side]
        g = self.torch.Generator(device=self.pipe.device).manual_seed(seed)
        out = self.pipe(prompt=prompt, negative_prompt=NEGATIVE,
                        image=crop.resize((self.size, self.size)),
                        mask_image=Image.fromarray((m * 255).astype(np.uint8)).resize((self.size, self.size)),
                        num_inference_steps=steps, strength=0.99, guidance_scale=guidance,
                        generator=g).images[0].resize((side, side))
        # feathered paste: everything outside the region stays exactly as in the good photo
        a = np.clip(ndimage.gaussian_filter(m.astype(np.float32), 1.5), 0, 1)[..., None] * m[..., None]
        res = np.asarray(image).astype(np.float32).copy()
        win = res[y0:y0 + side, x0:x0 + side]
        res[y0:y0 + side, x0:x0 + side] = a * np.asarray(out, dtype=np.float32) + (1 - a) * win
        return Image.fromarray(res.round().astype(np.uint8))


def qwen_prompt(name: str, look: str, object_name: str) -> str:
    """Instruction for Qwen-Image-Edit: the named form, in the middle of the close-up of our region."""
    return (f"Add a realistic {name} in the middle of this close-up of a {object_name}: {look.rstrip('.')}. "
            f"Keep everything else exactly unchanged. Industrial inspection macro photo.")


class QwenEditor:
    """Qwen-Image-Edit as the drawer, with the Inpainter interface, so the same regions are drawn by either: crop the
    window around the region, edit it, match the edit's colour to the crop outside the region, and paste it back only
    inside the (slightly grown, feathered) region. 80 GB GPU; smaller cards use CPU offload, about 3 times slower."""

    def __init__(self, model: str = "Qwen/Qwen-Image-Edit"):
        import torch
        from diffusers import QwenImageEditPipeline
        self.torch = torch
        self.pipe = QwenImageEditPipeline.from_pretrained(model, torch_dtype=torch.bfloat16)
        if torch.cuda.get_device_properties(0).total_memory < 70e9:
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to("cuda")
        self.pipe.set_progress_bar_config(disable=True)
        self.name, self.lora, self.loras = model, None, {}

    def add_lora(self, path, name: str | None = None):     # no defect LoRA for this drawer
        return name or Path(path).name

    def use_lora(self, name, scale: float = 1.0):
        pass

    def __call__(self, image: Image.Image, region: np.ndarray, prompt: str, seed: int = 0, steps: int = 30,
                 context: float = 3.5, guidance: float = 4.0):
        if not region.any():
            return image
        x0, y0, side = crop_window(region, context)
        crop = image.crop((x0, y0, x0 + side, y0 + side)).resize((1024, 1024), Image.LANCZOS)
        g = self.torch.Generator("cuda").manual_seed(seed)
        out = self.pipe(image=crop, prompt=prompt, negative_prompt=" ", true_cfg_scale=4.0,
                        num_inference_steps=steps, generator=g).images[0].resize((1024, 1024), Image.LANCZOS)
        rc = np.asarray(Image.fromarray(region[y0:y0 + side, x0:x0 + side].astype(np.uint8) * 255)
                        .resize((1024, 1024), Image.NEAREST)) > 0
        paste = ndimage.binary_dilation(rc, iterations=max(3, int(0.15 * np.sqrt(rc.sum()))))
        c, o = np.asarray(crop, np.float32), np.asarray(out, np.float32)
        bg = ~ndimage.binary_dilation(paste, iterations=8)
        if bg.sum() > 1000:                          # undo the editor's global colour shift, measured off the defect
            o = (o - o[bg].mean(0)) / (o[bg].std(0) + 1e-6) * c[bg].std(0) + c[bg].mean(0)
        w = ndimage.gaussian_filter(paste.astype(np.float32), 2.5)[..., None]
        comp = Image.fromarray(np.clip(c * (1 - w) + o * w, 0, 255).astype(np.uint8)).resize((side, side), Image.LANCZOS)
        res = image.copy(); res.paste(comp, (x0, y0))
        return res
