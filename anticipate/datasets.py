"""Read the two benchmarks the same way: good training photos, and test photos with their label and defect mask.

MVTec AD: <root>/<product>/train/good/*.png; <root>/<product>/test/<label>/*.png with masks in
          <root>/<product>/ground_truth/<label>/<stem>_mask.png; test/good has no mask.
VisA:     <root>/split_csv/1cls.csv (object, split, label normal/anomaly, image, mask) for the split, and
          <root>/<product>/image_anno.csv for the defect types of each anomalous photo (comma-separated when there
          are several; the photo counts under each, 'other' is skipped).
Every test item is {"label", "labels", "image", "mask"}; good test photos have label "good" and mask None.
"""
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path


def train_good(dataset: str, root: Path, key: str) -> list[Path]:
    root = Path(root)
    if dataset == "mvtec_ad":
        return sorted((root / key / "train" / "good").glob("*.png"))
    return [root / r["image"] for r in _visa_split(root) if r["object"] == key and r["split"] == "train"]


def test_items(dataset: str, root: Path, key: str) -> list[dict]:
    root = Path(root)
    out = []
    if dataset == "mvtec_ad":
        for d in sorted((root / key / "test").iterdir()):
            for p in sorted(d.glob("*.png")):
                m = None if d.name == "good" else root / key / "ground_truth" / d.name / f"{p.stem}_mask.png"
                out.append({"label": d.name, "labels": [d.name], "image": p, "mask": m})
        return out
    types = _visa_types(root, key)
    for r in _visa_split(root):
        if r["object"] != key or r["split"] != "test":
            continue
        if r["label"] == "normal":
            out.append({"label": "good", "labels": ["good"], "image": root / r["image"], "mask": None})
        else:
            labs = [x for x in types.get(r["image"], ["other"]) if x != "other"]
            if labs:
                out.append({"label": labs[0], "labels": labs, "image": root / r["image"], "mask": root / r["mask"]})
    return sorted(out, key=lambda x: (x["label"], str(x["image"])))


def by_label(items: list[dict], limit: int | None = None) -> dict[str, list[dict]]:
    """Items grouped by label (a photo with several defect types counts under each). Photos that carry only that
    label come first, so a limited sample, an example photo or a mask is specific to the label."""
    out: dict[str, list[dict]] = {}
    for it in sorted(items, key=lambda x: len(x.get("labels", [x["label"]])) > 1):
        for lab in it.get("labels", [it["label"]]):
            lst = out.setdefault(lab, [])
            if limit is None or len(lst) < limit:
                lst.append(it)
    return out


@lru_cache(maxsize=4)
def _visa_split(root: Path) -> tuple:
    with open(Path(root) / "split_csv" / "1cls.csv", encoding="utf-8") as f:
        return tuple(csv.DictReader(f))


@lru_cache(maxsize=32)
def _visa_types(root: Path, key: str) -> dict:
    with open(Path(root) / key / "image_anno.csv", encoding="utf-8") as f:
        return {r["image"]: [x.strip() for x in r["label"].split(",")] for r in csv.DictReader(f)
                if r["label"] != "normal"}
