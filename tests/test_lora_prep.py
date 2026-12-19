"""Crop preparation for the defect LoRA (CPU, no models)."""
import numpy as np
from PIL import Image

from anticipate import train_lora as T


def test_crop_pair_centres_the_defect(tmp_path):
    img = Image.fromarray(np.full((400, 400, 3), 120, np.uint8)); img.save(tmp_path / "a.png")
    m = np.zeros((400, 400), np.uint8); m[300:320, 60:90] = 255; Image.fromarray(m).save(tmp_path / "a_mask.png")
    crop, mc = T.crop_pair(tmp_path / "a.png", tmp_path / "a_mask.png", size=256)
    assert crop.size == mc.size == (256, 256)
    mm = np.asarray(mc) > 0
    ys, xs = np.nonzero(mm)
    assert 0.05 < mm.mean() < 0.5                      # defect fills part of the window, not all of it
    assert abs(xs.mean() - 128) < 60 and abs(ys.mean() - 128) < 60


def test_empty_mask_is_skipped(tmp_path):
    Image.fromarray(np.zeros((64, 64, 3), np.uint8)).save(tmp_path / "b.png")
    Image.fromarray(np.zeros((64, 64), np.uint8)).save(tmp_path / "b_mask.png")
    assert T.crop_pair(tmp_path / "b.png", tmp_path / "b_mask.png") is None


def test_caption_matches_render_prompt_form():
    c = T.CAPTION.format(gloss="a crack", material="glass", finish="glossy")
    assert c.startswith("close-up photo of a crack, on glass, glossy") and c.endswith("sharp focus")
