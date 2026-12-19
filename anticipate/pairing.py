"""Learned placement: where on a product photo a defect described in words is likely to appear.

A small cross-attention model reads the defect's text (sentence embedding of its description) and the photo's DINOv2
patch features, and outputs a heatmap over the patches. It is trained on the real defect masks of one benchmark and
used on the other, so placement on a test product never uses that product's defect photos. The heatmap places render
regions inside the predicted part (render.shaped_region's `heat`) and scores how much of each part a defect favours.

Evaluation on the held-out dataset, per labelled defect photo: share of the heatmap's mass inside the true defect
(and its lift over the defect's share of the photo, 1 = chance) and the pointing game (is the hottest patch on the
defect). Two controls: uniform placement, and the same model trained with the text blanked, which shows whether the
description adds anything beyond "where defects usually are on this kind of photo".
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SIZE = 336            # input side for DINOv2 ViT-B/14: a 24 x 24 patch grid
GRID = SIZE // 14
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


class Features:
    """DINOv2 patch features (GRID x GRID x 768), extracted once per photo."""

    def __init__(self, model: str = "facebook/dinov2-base", device: str | None = None, size: int = SIZE):
        import torch
        self.size, self.grid = size, size // 14
        from transformers import AutoModel
        self.torch = torch
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(model).to(self.dev).eval()

    def __call__(self, images) -> np.ndarray:
        from PIL import Image
        def prep(p):
            im = p if isinstance(p, Image.Image) else Image.open(p)
            return (np.asarray(im.convert("RGB").resize((self.size, self.size), Image.BICUBIC), np.float32) / 255 - MEAN) / STD
        x = np.stack([prep(p) for p in images]).astype(np.float32)
        t = self.torch.from_numpy(x).permute(0, 3, 1, 2).to(self.dev)
        with self.torch.no_grad():
            h = self.model(pixel_values=t).last_hidden_state[:, 1:]          # drop the class token
        return h.reshape(len(images), self.grid, self.grid, -1).float().cpu().numpy().astype(np.float16)


def mask_grid(mask_path) -> np.ndarray:
    """Defect mask as the share of each patch covered by the defect (GRID x GRID)."""
    from PIL import Image
    m = np.asarray(Image.open(mask_path).convert("L").resize((SIZE, SIZE))) > 0
    return m.reshape(GRID, 14, GRID, 14).mean(axis=(1, 3)).astype(np.float32)


def build_cache(dataset: str, root, out: Path, feats: Features, embed, per_label: int = 20, batch: int = 8):
    """Features, defect grids and description embeddings for up to `per_label` photos of every labelled type."""
    from . import datasets as D
    from .learn import load_glosses
    gl = load_glosses(dataset)
    from .knowledge import load_cards
    rows = []
    for key in load_cards(dataset=dataset):
        for lab, items in D.by_label(D.test_items(dataset, root, key), per_label).items():
            g = (gl.get(key, {}).get(lab) or {}).get("gloss")
            if lab == "good" or not g:
                continue
            for it in items:
                if len(it["labels"]) == 1:          # the mask must be this label's defect alone
                    rows.append({"product": key, "label": lab, "text": g, "image": str(it["image"]),
                                 "mask": str(it["mask"])})
    F = np.concatenate([feats([r["image"] for r in rows[i:i + batch]]) for i in range(0, len(rows), batch)])
    M = np.stack([mask_grid(r["mask"]) for r in rows])
    T = embed([r["text"] for r in rows]).astype(np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, F=F, M=M, T=T)
    out.with_suffix(".json").write_text(json.dumps(rows), encoding="utf-8")
    return out


def build_good_cache(dataset: str, root, out: Path, feats: Features, n_good: int = 20, batch: int = 8):
    """Features of up to `n_good` good training photos per product: the input the placer sees when rendering."""
    from . import datasets as D
    from .knowledge import load_cards
    rows = [{"product": key, "image": str(p)} for key in load_cards(dataset=dataset)
            for p in D.train_good(dataset, root, key)[:n_good]]
    F = np.concatenate([feats([r["image"] for r in rows[i:i + batch]]) for i in range(0, len(rows), batch)])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, F=F)
    out.with_suffix(".json").write_text(json.dumps(rows), encoding="utf-8")
    return out


def good_inputs(F_bad, rows_bad, F_good, rows_good):
    """For each defect photo, the good photo of the same product closest in pose (cosine of mean patch features).
    Only the pose is borrowed from the defect photo: the model never sees the defect itself."""
    def unit(x):
        m = x.reshape(len(x), -1, x.shape[-1]).mean(1); return m / np.linalg.norm(m, axis=1, keepdims=True)
    gb, gg = unit(F_bad), unit(F_good)
    out = np.empty_like(F_bad)
    for prod in {r["product"] for r in rows_bad}:
        ib = [i for i, r in enumerate(rows_bad) if r["product"] == prod]
        ig = np.array([i for i, r in enumerate(rows_good) if r["product"] == prod])
        out[ib] = F_good[ig[(gb[ib] @ gg[ig].T).argmax(1)]]
    return out


def load_cache(path: Path):
    z = np.load(path)
    return z["F"].astype(np.float32), z["M"], z["T"], json.loads(Path(path).with_suffix(".json").read_text())


def _model(d_feat: int = 768, d_text: int = 384, d: int = 128):
    import torch
    from torch import nn

    class Placer(nn.Module):
        """Text query attends over patch features twice: once to read the photo, once to point."""

        def __init__(self):
            super().__init__()
            self.k = nn.Linear(d_feat, d); self.v = nn.Linear(d_feat, d); self.q = nn.Linear(d_text, d)
            self.pos = nn.Parameter(torch.zeros(GRID * GRID, d))
            self.mix = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
            self.k2 = nn.Linear(d_feat, d)

        def forward(self, F, T):                     # F: B x N x d_feat, T: B x d_text -> logits B x N
            k = self.k(F) + self.pos; v = self.v(F); q = self.q(T)
            a = torch.softmax((k @ q[:, :, None]).squeeze(-1) / d ** 0.5, -1)
            ctx = (a[:, :, None] * v).sum(1)
            q2 = self.mix(torch.cat([q, ctx], -1))
            k2 = self.k2(F) + self.pos
            return (k2 @ q2[:, :, None]).squeeze(-1) / d ** 0.5
    return Placer()


def train(F, M, T, epochs: int = 60, lr: float = 1e-3, blank_text: bool = False, seed: int = 0):
    """KL divergence between the defect's share per patch (normalised) and the predicted heatmap."""
    import torch
    torch.manual_seed(seed)
    net = _model(F.shape[-1], T.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    Ft = torch.from_numpy(F.reshape(len(F), -1, F.shape[-1])); Mt = torch.from_numpy(M.reshape(len(M), -1))
    Tt = torch.zeros_like(torch.from_numpy(T)) if blank_text else torch.from_numpy(T)
    target = Mt / Mt.sum(1, keepdim=True).clamp_min(1e-6)
    keep = Mt.sum(1) > 0
    Ft, Tt, target = Ft[keep], Tt[keep], target[keep]
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(Ft), generator=g).split(32):
            logp = torch.log_softmax(net(Ft[idx], Tt[idx]), -1)
            loss = -(target[idx] * logp).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    return net


def predict(net, F, T, blank_text: bool = False) -> np.ndarray:
    import torch
    with torch.no_grad():
        Ft = torch.from_numpy(F.reshape(len(F), -1, F.shape[-1]).astype(np.float32))
        Tt = torch.from_numpy(T.astype(np.float32))
        if blank_text:
            Tt = torch.zeros_like(Tt)
        return torch.softmax(net(Ft, Tt), -1).numpy().reshape(len(F), GRID, GRID)


def scores(H: np.ndarray, M: np.ndarray) -> dict:
    """Mass of the heatmap on the defect, its lift over the defect's area share, and the pointing game."""
    mass = (H * (M > 0)).sum((1, 2))
    area = (M > 0).mean((1, 2))
    hot = H.reshape(len(H), -1).argmax(1)
    point = (M.reshape(len(M), -1)[np.arange(len(M)), hot] > 0)
    ok = area > 0
    return {"mass": float(mass[ok].mean()), "lift": float(np.median(mass[ok] / area[ok])),
            "pointing": float(point[ok].mean()), "n": int(ok.sum())}


def heat_for(net, feats: Features, image, text_emb: np.ndarray, size) -> np.ndarray:
    """Heatmap for one photo and one description, upsampled to the photo's size (W, H) for render placement."""
    from PIL import Image
    H = predict(net, feats([image]).astype(np.float32), text_emb[None])[0]
    return np.asarray(Image.fromarray(H.astype(np.float32)).resize(size, Image.BILINEAR))


def save(net, path: Path, meta: dict):
    import torch
    torch.save(net.state_dict(), path)
    Path(path).with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def load(path: Path):
    import torch
    net = _model(); net.load_state_dict(torch.load(path, map_location="cpu")); net.eval()
    return net
