"""Downstream detector (plan section 8): does training on our synthetic defects find real ones?

Per product, one detector per synthetic arm (synth.ARMS), all identical except for their synthetic training data:
frozen DINOv2 patch features (448 px, 32 x 32 patches) and a small trained head (patch MLP plus a 3 x 3 context
convolution) that outputs a defect probability per patch. Trained on the product's good training photos (all patches
negative) plus that arm's synthetic photos (patch target = share of the patch inside the defect). Tested on the
product's real test photos (good and defective). PatchCore (nearest good patch distance, no training, no synthetic
data) is the unsupervised reference; PatchCore plus each arm's head (both standardised on held-out good photos)
shows whether the synthetic training adds anything to it.

Metrics per product: image AUROC (score = max of the smoothed patch map), pixel AUROC (map upsampled to 256 x 256
against the real masks) and image AUROC per defect label (that label's photos against the good ones). Each arm is
trained with 3 seeds and averaged.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

SIZE = 448
EVAL = 256


def auroc(neg, pos) -> float:
    """Rank-based AUROC (ties count half)."""
    from scipy.stats import rankdata
    neg, pos = np.asarray(neg, float).ravel(), np.asarray(pos, float).ravel()
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    r = rankdata(np.concatenate([neg, pos]))
    return float((r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos)))


def grid_targets(masks: list, grid: int) -> np.ndarray:
    """Share of each patch inside the defect, from mask files or arrays (N x grid x grid)."""
    out = []
    for m in masks:
        a = np.asarray(Image.open(m).convert("L") if not isinstance(m, np.ndarray) else Image.fromarray(
            (np.asarray(m) > 0).astype(np.uint8) * 255))
        a = np.asarray(Image.fromarray(a).resize((grid * 8, grid * 8), Image.NEAREST)) > 0
        out.append(a.reshape(grid, 8, grid, 8).mean(axis=(1, 3)))
    return np.stack(out).astype(np.float32) if out else np.zeros((0, grid, grid), np.float32)


def eval_masks(masks: list) -> np.ndarray:
    return np.stack([np.zeros((EVAL, EVAL), bool) if m is None else
                     np.asarray(Image.open(m).convert("L").resize((EVAL, EVAL), Image.NEAREST)) > 0 for m in masks])


def _head(d_in: int):
    import torch
    from torch import nn

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Sequential(nn.Conv2d(d_in, 256, 1), nn.GELU(), nn.Dropout(0.1), nn.Conv2d(256, 64, 1), nn.GELU())
            self.ctx = nn.Conv2d(64, 64, 3, padding=1)
            self.out = nn.Conv2d(64, 1, 1)

        def forward(self, x):                       # x: B x G x G x D -> logits B x G x G
            h = self.mlp(x.permute(0, 3, 1, 2))
            return self.out(h + torch.relu(self.ctx(h)))[:, 0]
    return Head()


def train_head(F_good: np.ndarray, F_syn: np.ndarray, T_syn: np.ndarray, epochs: int = 40, lr: float = 1e-3,
               seed: int = 0, device: str = "cpu"):
    import torch
    torch.manual_seed(seed)
    F = torch.from_numpy(np.concatenate([F_good, F_syn]).astype(np.float32))
    T = torch.from_numpy(np.concatenate([np.zeros(F_good.shape[:3], np.float32), T_syn]))
    pos = float((T > 0).float().mean().clamp_min(1e-4))
    net = _head(F.shape[-1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    g = torch.Generator().manual_seed(seed)
    w_pos = min(50.0, (1 - pos) / pos)
    for _ in range(epochs):
        for idx in torch.randperm(len(F), generator=g).split(16):
            x, t = F[idx].to(device), T[idx].to(device)
            logit = net(x)
            w = 1 + (w_pos - 1) * (t > 0).float()
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(logit, t, reduction="none") * w).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    return net


def head_maps(net, F: np.ndarray, device: str = "cpu") -> np.ndarray:
    import torch
    with torch.no_grad():
        return torch.cat([torch.sigmoid(net(torch.from_numpy(F[i:i + 32].astype(np.float32)).to(device))).cpu()
                          for i in range(0, len(F), 32)]).numpy()


def patchcore_maps(F_good: np.ndarray, F: np.ndarray, bank_size: int = 20000, seed: int = 0,
                   device: str = "cpu") -> np.ndarray:
    """Distance of each test patch to its nearest good training patch (random subsample of the bank)."""
    import torch
    bank = F_good.reshape(-1, F_good.shape[-1]).astype(np.float32)
    if len(bank) > bank_size:
        bank = bank[np.random.default_rng(seed).choice(len(bank), bank_size, replace=False)]
    B = torch.from_numpy(bank).to(device)
    out = []
    for f in F:
        q = torch.from_numpy(f.reshape(-1, f.shape[-1]).astype(np.float32)).to(device)
        out.append(torch.cdist(q, B).min(1).values.reshape(f.shape[:2]).cpu().numpy())
    return np.stack(out)


def scores(maps: np.ndarray, labels: list[list[str]], gt: np.ndarray) -> dict:
    """Image AUROC, pixel AUROC and per-label image AUROC for one detector on one product's test set."""
    up = np.stack([np.asarray(Image.fromarray(m.astype(np.float32)).resize((EVAL, EVAL), Image.BILINEAR)) for m in maps])
    up = np.stack([ndimage.gaussian_filter(m, 2) for m in up])
    img = up.reshape(len(up), -1).max(1)
    good = np.array([l == ["good"] for l in labels])
    res = {"image_auroc": auroc(img[good], img[~good]),
           "pixel_auroc": auroc(up[~gt], up[gt]) if gt.any() else float("nan"), "per_label": {}}
    for lab in sorted({x for l in labels for x in l} - {"good"}):
        idx = np.array([lab in l for l in labels])
        res["per_label"][lab] = auroc(img[good], img[idx])
    return res


def _z(maps: np.ndarray, cal: np.ndarray) -> np.ndarray:
    """Standardise a detector's patch maps by its patch scores on held-out good photos."""
    return (maps - cal.mean()) / (cal.std() + 1e-8)


def evaluate_product(F_train_good, test_F, test_labels, test_gt, arms: dict, seeds=(0, 1, 2), device="cpu",
                     epochs: int = 40, n_cal: int = 10) -> dict:
    """arms: name -> (F_syn, T_syn). Returns metrics per arm (mean over seeds), for PatchCore, and for PatchCore plus
    each arm's head (sum of the two maps, each standardised on `n_cal` held-out good photos that neither the
    PatchCore bank nor the heads saw)."""
    F_fit, F_cal = (F_train_good[:-n_cal], F_train_good[-n_cal:]) if len(F_train_good) > 2 * n_cal else (F_train_good, None)
    pc = patchcore_maps(F_fit, test_F, device=device)
    out = {"patchcore": scores(pc, test_labels, test_gt)}
    pc_z = _z(pc, patchcore_maps(F_fit, F_cal, device=device)) if F_cal is not None else None
    for name, (Fs, Ts) in arms.items():
        if len(Fs) == 0:
            out[name] = {"skipped": "no synthetic samples"}; continue
        runs, comb = [], []
        for s in seeds:
            net = train_head(F_fit, Fs, Ts, seed=s, device=device, epochs=epochs)
            hm = head_maps(net, test_F, device)
            runs.append(scores(hm, test_labels, test_gt))
            if pc_z is not None:
                comb.append(scores(pc_z + _z(hm, head_maps(net, F_cal, device)), test_labels, test_gt))
        for key, rs in ((name, runs), (f"patchcore+{name}", comb)):
            if not rs:
                continue
            out[key] = {"image_auroc": float(np.mean([r["image_auroc"] for r in rs])),
                        "image_auroc_sd": float(np.std([r["image_auroc"] for r in rs])),
                        "pixel_auroc": float(np.nanmean([r["pixel_auroc"] for r in rs])),
                        "per_label": {k: float(np.mean([r["per_label"][k] for r in rs])) for k in rs[0]["per_label"]},
                        "n_synthetic": int(len(Fs))}
    return out


def summarise(results: dict) -> dict:
    """Mean over products of image and pixel AUROC per detector, per dataset."""
    out = {}
    for ds, prods in results.items():
        names = sorted({n for r in prods.values() for n in r if isinstance(r[n], dict) and "image_auroc" in r[n]})
        out[ds] = {n: {m: round(float(np.nanmean([r[n][m] for r in prods.values() if "image_auroc" in r.get(n, {})])), 4)
                       for m in ("image_auroc", "pixel_auroc")} for n in names}
    return out
