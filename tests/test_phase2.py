"""Phase 2 (parts, render, spatial, summary) end to end on CPU, with the detector and inpainter replaced by stubs."""
import json

import numpy as np
from PIL import Image

from anticipate import knowledge as K
from anticipate.pipeline import regions_and_render, spatial_stats
from anticipate.regions import PartFinder
from anticipate.render import Inpainter, sample_region
from anticipate.visualize import summary_sheet


class _Finder(PartFinder):
    def __init__(self):            # no models: the detector finds nothing, so card layouts are used
        pass

    def _detect(self, img, text):
        return None, 0.0


class _Pipe:
    device = "cpu"

    def __call__(self, image, mask_image, **kw):
        class R:
            images = [Image.new("RGB", image.size, (255, 0, 0))]
        return R()


def _inpainter():
    import torch
    ip = Inpainter.__new__(Inpainter)
    ip.torch, ip.pipe, ip.size, ip.name = torch, _Pipe(), 64, "stub"
    return ip


def test_render_changes_only_the_region():
    img = Image.new("RGB", (300, 300), (100, 100, 100))
    part = np.zeros((300, 300), bool); part[100:200, 100:200] = True
    region = sample_region(part, seed=1)
    out = np.asarray(_inpainter()(img, region, "x"))
    changed = out[..., 0] != 100
    assert changed.any() and not (changed & ~np.asarray(__import__("scipy").ndimage.binary_dilation(region, iterations=4))).any()


def test_phase2_runs(tmp_path):
    key = "screw"
    card = K.load_cards()[key]
    hyps = [{"entry_id": "fast.slivers", "mode": "slivers", "part": "thread", "render_class": "local_surface",
             "detectability": "visible_as_configured", "source": "x", "prior": 1.0, "vlm": 0.5, "score": 1.0,
             "prompt": "flake", "extra": {}}]
    out = tmp_path / key; out.mkdir()
    (out / "result.json").write_text(json.dumps({"product": key, "arms": {"full": {"ranked": hyps, "top_k": hyps}}}))
    img = Image.new("RGB", (128, 128), (200, 200, 200)); p = tmp_path / "good_0.png"; img.save(p)
    regions_and_render(key, [p], out, _Finder(), _inpainter(), n_render=1, n_variants=2, n_tries=2,
                       verifier=lambda before, after, d, part, prod: 0.9)
    assert list(out.glob("render_1_*_panel.png")) and list(out.glob("render_1_*_v1.png"))
    meta = json.loads((out / "result.json").read_text())["arms"]["full"]["top_k"][0]["render_meta"]
    assert meta["status"] == "drawn" and meta["shape"] == "spot" and len(meta["variants"]) == 2
    assert all(len(v["tries"]) == 2 and v["tries"][0]["verify"] == 0.9 for v in meta["variants"])
    assert meta["prompt"].startswith("close-up photo of thin metal flake")
    # a fake benchmark folder with one labelled image
    t = tmp_path / "bench" / key
    (t / "test" / "thread_side").mkdir(parents=True); (t / "ground_truth" / "thread_side").mkdir(parents=True)
    img.save(t / "test" / "thread_side" / "000.png")
    m = np.zeros((128, 128), np.uint8); m[60:70, 60:70] = 255
    Image.fromarray(m).save(t / "ground_truth" / "thread_side" / "000_mask.png")
    spatial_stats(key, tmp_path / "bench", ["thread"], _Finder(), out, limit=1)
    assert (out / "spatial_stats.json").exists()
    summary_sheet(out)
    assert (out / "summary.png").exists()
    assert card.part_layout


def test_verifier_can_refuse(tmp_path):
    key = "screw"
    hyps = [{"entry_id": "fast.slivers", "mode": "slivers", "part": "thread", "render_class": "local_surface",
             "detectability": "visible_as_configured", "source": "x", "prior": 1.0, "vlm": 0.5, "score": 1.0,
             "prompt": "flake", "extra": {}}]
    out = tmp_path / key; out.mkdir()
    (out / "result.json").write_text(json.dumps({"product": key, "arms": {"full": {"ranked": hyps, "top_k": hyps}}}))
    p = tmp_path / "good_0.png"; Image.new("RGB", (128, 128), (200, 200, 200)).save(p)
    res = regions_and_render(key, [p], out, _Finder(), _inpainter(), n_render=1, n_variants=1, n_tries=2,
                             verifier=lambda *a: 0.1)
    h = res["arms"]["full"]["top_k"][0]
    assert h["render_meta"]["status"] == "not drawn" and "render" not in h
    assert not list(out.glob("render_1_*_panel.png"))


def test_html_report(tmp_path):
    test_phase2_runs(tmp_path)
    from anticipate.html_report import build
    (tmp_path / "v.yaml").write_text("renders:\n  screw/render_1_fast_slivers: {verdict: good, note: ok}\n")
    out = build(tmp_path, tmp_path / "r.html", verdicts=tmp_path / "v.yaml")
    s = out.read_text(encoding="utf-8")
    assert "Renders, graded by eye" in s and "1 of 1" in s


def test_render_with_learned_placement(tmp_path):
    import pytest
    pytest.importorskip("torch")
    from anticipate import pairing as P
    key = "screw"
    hyps = [{"entry_id": "fast.slivers", "mode": "slivers", "part": "thread", "render_class": "local_surface",
             "detectability": "visible_as_configured", "source": "x", "prior": 1.0, "vlm": 0.5, "score": 1.0,
             "prompt": "flake", "extra": {}}]
    out = tmp_path / key; out.mkdir()
    (out / "result.json").write_text(json.dumps({"product": key, "arms": {"full": {"ranked": hyps, "top_k": hyps}}}))
    p = tmp_path / "good_0.png"; Image.new("RGB", (128, 128), (200, 200, 200)).save(p)
    feats = lambda images: np.random.default_rng(0).normal(size=(len(images), P.GRID, P.GRID, 768)).astype(np.float16)
    res = regions_and_render(key, [p], out, _Finder(), _inpainter(), n_render=1, n_variants=1, n_tries=1,
                             verifier=lambda *a: 0.9, placer=(P._model(), feats))
    meta = res["arms"]["full"]["top_k"][0]["render_meta"]
    assert meta["placement"] == "learned" and 0 <= meta["heat"]["mass_in_part"] <= 1
    assert list((out / "tries").glob("*_heat.npy"))
