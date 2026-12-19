"""Synthetic sets and the downstream detector on toy data (CPU, stub models)."""
import numpy as np
import pytest
from PIL import Image

from anticipate import detect as X, synth as S


def disc_img(size=128, spot=None):
    yy, xx = np.mgrid[:size, :size]
    img = np.full((size, size, 3), 20, np.uint8)
    img[(yy - 64) ** 2 + (xx - 64) ** 2 < 45 ** 2] = (180, 160, 120)
    if spot:
        y, x = spot; img[(yy - y) ** 2 + (xx - x) ** 2 < 36] = (40, 40, 40)
    return img


def test_object_mask_finds_the_disc():
    m = S.object_mask(disc_img())
    assert 0.3 < m.mean() < 0.5 and m[64, 64] and not m[2, 2]


def test_perlin_anomaly_stays_on_object():
    rng = np.random.default_rng(0)
    img = disc_img(); obj = S.object_mask(img)
    tex = (np.random.default_rng(1).random((64, 64, 3)) * 255).astype(np.uint8)
    out, m = S.perlin_anomaly(img, obj, tex, rng)
    assert m.any() and not (m & ~obj).any() and (out[m] != img[m]).any() and (out[~m] == img[~m]).all()


def test_change_mask_keeps_only_changed_part_of_region():
    a = Image.fromarray(disc_img()); b = Image.fromarray(disc_img(spot=(64, 64)))
    region = np.zeros((128, 128), bool); region[50:80, 50:80] = True
    m = S.change_mask(a, b, region)
    assert m is not None and m[64, 64] and m.sum() < region.sum()
    assert S.change_mask(a, a, region) is None


class StubFinder:
    def find(self, img, name, parts, **kw):
        obj = S.object_mask(np.asarray(img))
        return {"masks": {"object": obj, **{p: obj for p in parts}}, "report": {}}


class StubInpainter:
    def __init__(self):
        self.lora = None

    def use_lora(self, name, scale=1.0):
        self.lora = name

    def __call__(self, image, region, prompt, seed=0, steps=30, guidance=7.5):
        a = np.asarray(image).copy(); a[region] = (0, 0, 0) if self.lora else (90, 80, 60)
        return Image.fromarray(a)


def test_render_sets_writes_all_arms(tmp_path):
    from anticipate import knowledge as K, learn as L
    card = K.load_cards(dataset="mvtec_ad")["bottle"]
    kb, _ = L.kb_for_test("mvtec_ad")
    entries = [e for e in kb if e.id.startswith("b.glass")][:3]
    for i in range(2):
        Image.fromarray(disc_img()).save(tmp_path / f"g{i}.png")
    st = S.render_sets("bottle", card, [tmp_path / "g0.png", tmp_path / "g1.png"], entries, ["Crack: a fine line"],
                       tmp_path / "out", StubFinder(), StubInpainter(), lora="visa", n=4, ont=K.load_ontology())
    for arm in ("text_only", "ours", "mirage"):
        imgs, masks = S.load_set(tmp_path / "out" / arm)
        assert st[arm]["kept"] == len(imgs) > 0 and all(m.exists() for m in masks)


def test_detector_beats_chance_on_toy_features():
    pytest.importorskip("torch")
    rng = np.random.default_rng(0); G, Dd = 8, 16
    def feats(n, defect):
        F = rng.normal(size=(n, G, G, Dd)).astype(np.float32); M = np.zeros((n, G, G), np.float32)
        if defect:
            for i in range(n):
                y, x = rng.integers(1, G - 2, 2); F[i, y:y + 2, x:x + 2, 0] += 4; M[i, y:y + 2, x:x + 2] = 1
        return F, M
    Fg, _ = feats(30, False); Fs, Ts = feats(30, True)
    Fgt, _ = feats(10, False); Fbt, Mbt = feats(10, True)
    test_F = np.concatenate([Fgt, Fbt])
    gt = np.concatenate([np.zeros((10, X.EVAL, X.EVAL), bool),
                         np.stack([np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((X.EVAL, X.EVAL), Image.NEAREST)) > 0 for m in Mbt])])
    labels = [["good"]] * 10 + [["spot"]] * 10
    r = X.evaluate_product(Fg, test_F, labels, gt, {"toy": (Fs, Ts), "none": (Fs[:0], Ts[:0])}, seeds=(0,), epochs=30)
    assert r["toy"]["image_auroc"] > 0.9 and r["toy"]["pixel_auroc"] > 0.9
    assert r["none"] == {"skipped": "no synthetic samples"} and "image_auroc" in r["patchcore"]


def test_auroc():
    assert X.auroc([0, 1], [2, 3]) == 1.0 and X.auroc([1], [1]) == 0.5
