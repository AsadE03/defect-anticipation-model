"""Defect LoRA for SDXL inpainting, trained on the *other* dataset's real defects (plan section 6).

Two steps:
1. `prepare` (CPU, local): for up to `per_label` single-label defect photos of every labelled type of the training
   dataset, cut the same square window that rendering inpaints (render.crop_window around the dilated mask, context
   3.5), save image and mask, and write the caption in the form entry_prompt uses at test time:
   "close-up photo of <gloss>, on <material>, <surface finish>, industrial inspection macro photo, sharp focus".
2. `train` (GPU): LoRA on the UNet attention layers. Latents and text embeddings are computed once (fp32 VAE, then the
   VAE and text encoders are freed), then plain denoising loss with the defect region weighted higher, 10% caption
   dropout, horizontal flips. Saves diffusers LoRA weights that render.Inpainter(lora=...) loads.

At test time no photo, mask or label of the test dataset is used: the LoRA for MVTec AD is trained on VisA and the
reverse.

    python -m anticipate.train_lora prepare --dataset visa --root <VisA root> --out lora_data/visa
    python -m anticipate.train_lora train --data lora_data/visa --out lora/visa [--steps 1500]
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

CAPTION = "close-up photo of {gloss}, on {material}, {finish}, industrial inspection macro photo, sharp focus"


def crop_pair(image_path, mask_path, size: int = 768, context: float = 3.5):
    """The inpainting window around one real defect: (image crop, mask crop), both size x size."""
    from .render import crop_window
    img = Image.open(image_path).convert("RGB")
    m = np.asarray(Image.open(mask_path).convert("L").resize(img.size, Image.NEAREST)) > 0
    if not m.any():
        return None
    m = ndimage.binary_dilation(m, iterations=4)          # as Inpainter does before cutting the window
    x0, y0, side = crop_window(m, context)
    crop = img.crop((x0, y0, x0 + side, y0 + side)).resize((size, size), Image.LANCZOS)
    mc = Image.fromarray((m[y0:y0 + side, x0:x0 + side] * 255).astype(np.uint8)).resize((size, size), Image.NEAREST)
    return crop, mc


def prepare(dataset: str, root, out, per_label: int = 20, size: int = 768) -> int:
    from . import datasets as D
    from .knowledge import load_cards
    from .learn import load_glosses
    out = Path(out); (out / "img").mkdir(parents=True, exist_ok=True); (out / "mask").mkdir(exist_ok=True)
    gl = load_glosses(dataset); rows = []
    for key, card in load_cards(dataset=dataset).items():
        for lab, items in D.by_label(D.test_items(dataset, root, key), per_label).items():
            g = (gl.get(key, {}).get(lab) or {}).get("gloss")
            if lab == "good" or not g:
                continue
            for it in items:
                if len(it["labels"]) != 1:
                    continue
                pair = crop_pair(it["image"], it["mask"], size)
                if pair is None:
                    continue
                name = f"{key}__{lab.replace(' ', '_')}__{len(rows):04d}"
                pair[0].save(out / "img" / f"{name}.jpg", quality=95); pair[1].save(out / "mask" / f"{name}.png")
                rows.append({"name": name, "product": key, "label": lab,
                             "caption": CAPTION.format(gloss=g, material=card.material, finish=card.surface_finish)})
    (out / "metadata.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return len(rows)


def load_rows(data) -> list[dict]:
    return [json.loads(l) for l in Path(data, "metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def train(data, out, model: str | None = None, steps: int = 1500, rank: int = 16, lr: float = 1e-4, size: int = 1024,
          accum: int = 4, mask_weight: float = 3.0, drop: float = 0.1, seed: int = 0, log_every: int = 50):
    import torch
    import torch.nn.functional as Fn
    from diffusers import AutoPipelineForInpainting, DDPMScheduler
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict
    from .render import CANDIDATES

    torch.manual_seed(seed); random.seed(seed)
    dev = "cuda"
    rows = load_rows(data)
    pipe = AutoPipelineForInpainting.from_pretrained(model or CANDIDATES[0], torch_dtype=torch.float16)
    pipe.text_encoder.to(dev); pipe.text_encoder_2.to(dev)
    vae = pipe.vae.to(dev, torch.float32)               # the SDXL VAE overflows in fp16
    sf = vae.config.scaling_factor

    # 1. cache latents (and their flips) and text embeddings
    def enc(x):
        with torch.no_grad():
            return vae.encode(x.to(dev, torch.float32)).latent_dist.sample() * sf

    def text(prompts):
        with torch.no_grad():
            e, _, p, _ = pipe.encode_prompt(prompts, device=dev, num_images_per_prompt=1,
                                            do_classifier_free_guidance=False)
        return e.half().cpu(), p.half().cpu()

    cache = []
    for i, r in enumerate(rows):
        img = Image.open(Path(data, "img", r["name"] + ".jpg")).convert("RGB").resize((size, size), Image.LANCZOS)
        msk = Image.open(Path(data, "mask", r["name"] + ".png")).convert("L").resize((size, size), Image.NEAREST)
        x = torch.from_numpy(np.asarray(img, np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
        m = torch.from_numpy((np.asarray(msk) > 127).astype(np.float32))[None, None]
        e, p = text([r["caption"]])
        for flip in (False, True):
            xf, mf = (x.flip(-1), m.flip(-1)) if flip else (x, m)
            lat = enc(xf); mlat = enc(xf * (mf < 0.5))       # masked photo, as the pipeline builds it
            ml = Fn.interpolate(mf, size=lat.shape[-2:])
            cache.append({"lat": lat.half().cpu(), "mlat": mlat.half().cpu(), "m": ml.half().cpu(), "e": e, "p": p})
        if i % 100 == 0:
            print(f"cached {i}/{len(rows)}", flush=True)
    e0, p0 = text([""])
    del vae; pipe.vae = None; pipe.text_encoder.to("cpu"); pipe.text_encoder_2.to("cpu"); torch.cuda.empty_cache()

    # 2. LoRA on the UNet attention projections
    unet = pipe.unet.to(dev)
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian",
                                target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    params = [p for p in unet.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    unet.enable_gradient_checkpointing(); unet.train()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100))
    scaler = torch.amp.GradScaler("cuda")
    noise_s = DDPMScheduler.from_config(pipe.scheduler.config)
    time_ids = torch.tensor([[size, size, 0, 0, size, size]], device=dev, dtype=torch.float16)
    print(f"training {sum(p.numel() for p in params) / 1e6:.1f}M LoRA parameters on {len(cache)} crops", flush=True)

    run, hist = 0.0, []
    for step in range(steps):
        for _ in range(accum):
            c = random.choice(cache)
            lat, mlat, m = c["lat"].to(dev), c["mlat"].to(dev), c["m"].to(dev)
            e, p = (e0, p0) if random.random() < drop else (c["e"], c["p"])
            noise = torch.randn_like(lat)
            t = torch.randint(0, noise_s.config.num_train_timesteps, (1,), device=dev)
            noisy = noise_s.add_noise(lat, noise, t)
            target = noise if noise_s.config.prediction_type == "epsilon" else noise_s.get_velocity(lat, noise, t)
            with torch.autocast("cuda", dtype=torch.float16):
                pred = unet(torch.cat([noisy, m, mlat], 1), t, encoder_hidden_states=e.to(dev),
                            added_cond_kwargs={"text_embeds": p.to(dev), "time_ids": time_ids}).sample
            w = 1 + mask_weight * m
            loss = ((pred.float() - target.float()) ** 2 * w).mean() / w.mean()
            scaler.scale(loss / accum).backward(); run += loss.item() / accum
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        if (step + 1) % log_every == 0:
            hist.append({"step": step + 1, "loss": round(run / log_every, 5)})
            print(f"step {step + 1}/{steps} loss {run / log_every:.4f}", flush=True); run = 0.0

    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    unet.eval()
    lora = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    type(pipe).save_lora_weights(save_directory=str(out), unet_lora_layers=lora)
    (out / "train_meta.json").write_text(json.dumps({
        "data": str(data), "crops": len(rows), "steps": steps, "rank": rank, "lr": lr, "size": size, "accum": accum,
        "mask_weight": mask_weight, "caption_dropout": drop, "model": model or CANDIDATES[0], "loss": hist},
        indent=1), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser(prog="python -m anticipate.train_lora")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--dataset", required=True); p.add_argument("--root", required=True)
    p.add_argument("--out", required=True); p.add_argument("--per-label", type=int, default=20)
    t = sub.add_parser("train"); t.add_argument("--data", required=True); t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=1500); t.add_argument("--rank", type=int, default=16)
    t.add_argument("--lr", type=float, default=1e-4); t.add_argument("--size", type=int, default=1024)
    t.add_argument("--accum", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "prepare":
        print("crops", prepare(a.dataset, a.root, a.out, a.per_label))
    else:
        print("saved", train(a.data, a.out, steps=a.steps, rank=a.rank, lr=a.lr, size=a.size, accum=a.accum))


if __name__ == "__main__":
    main()
