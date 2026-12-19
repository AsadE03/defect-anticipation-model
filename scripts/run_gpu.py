"""GPU stages of a run (after `python scripts/run.py plan`); one GPU with about 24 GB (an NVIDIA A10 is enough):

    python scripts/run_gpu.py parts   --run <run>
    python scripts/run_gpu.py draw    --run <run> [--n 12] [--lora mvtec_ad|visa]
    python scripts/run_gpu.py detect  --run <run>                     (only when <run>/input/defects exists)

parts   07_parts/: the parts the drawn forms pair with, found on the first good photo (marks, card layout, else
        Grounding DINO + SAM): overlay.png, one mask per part, parts.json (how each part was found).
draw    08_drawings/named/: the named forms of the camera-visible lane, drawn by SDXL inpainting with the defect LoRA
        (weights/lora/) in a region shaped by the defect inside its part.
detect  09_detector.json: the detector trained on the good photos plus the drawings, tested on the given defect
        photos and good test photos (input/test_good, else the last 5 good photos held out), against PatchCore.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import run as DM                                                     # noqa: E402
import family_eval as FE                                              # noqa: E402
from anticipate import knowledge as K, synth as S                     # noqa: E402


def drawn(run: Path):
    fs = [f for f in json.loads((run / "05_forms.json").read_text(encoding="utf-8")) if f["lane"] == "render"]
    return fs, [K.Entry(**f["entry_data"]) for f in fs]


def marks_of(run: Path):
    f = run / "input" / "marks.yaml"
    if not f.exists():
        return None
    m = yaml.safe_load(f.read_text(encoding="utf-8"))
    def attach(v):
        ref = run / "input" / "good" / v.get("ref", "")
        return dict(v, _ref=np.asarray(Image.open(ref).convert("RGB"))) if ref.is_file() else v
    return dict(m, views=[attach(v) for v in m["views"]]) if m.get("views") else attach(m)


def cmd_parts(a):
    from anticipate.pipeline import overlay
    from anticipate.regions import PartFinder
    run = Path(a.run); card, obj = DM.load_card(run)
    fs, entries = drawn(run)
    parts = sorted({p for e in entries for p in K.pair(e, card, FE.ONT)}) or list(card.features)
    img = Image.open(DM.photos(run / "input" / "good")[0]).convert("RGB")
    f = PartFinder().find(img, obj, parts, layout=card.part_layout, layout_kind=card.layout_kind, marks=marks_of(run))
    out = run / "07_parts"; out.mkdir(exist_ok=True)
    overlay(img, f["masks"], out / "overlay.png", title=f"{card.key}: parts")
    for p, m in f["masks"].items():
        Image.fromarray(m.astype(np.uint8) * 255).save(out / f"{p.replace(' ', '_')}.png")
    how = "; ".join(f"{p}: {r.get('source')}" for p, r in f["report"].items())
    (out / "parts.json").write_text(json.dumps({"parts": parts, "report": f["report"], "how": how}, indent=1, default=str), encoding="utf-8")
    print("parts:", how)


def cmd_draw(a):
    from anticipate.regions import PartFinder
    from anticipate.render import Inpainter, named_prompt
    run = Path(a.run); card, obj = DM.load_card(run)
    fs, entries = drawn(run)
    prompts = [named_prompt(f["name"], f["look"], card) for f in fs]
    tr = DM.cfg(run).get("train_on") or ["mvtec_ad"]
    lora = a.lora or (tr[0] if len(tr) == 1 else "mvtec_ad")          # the LoRA of the dataset the product is not in
    inp = Inpainter(); inp.add_lora(Path(a.lora_dir) / lora, lora)
    out = run / "08_drawings"
    st = S.render_sets(card.key, card, DM.photos(run / "input" / "good")[:10], entries, [], out, PartFinder(), inp,
                       lora=lora, n=a.n, steps=a.steps, marks=marks_of(run), object_name=obj, ont=FE.ONT,
                       arms=("ours",), prompts=prompts)
    shutil.rmtree(out / "named", ignore_errors=True); (out / "ours").rename(out / "named")
    (out / "draw_log.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
    print("drawings:", st)


def cmd_detect(a):
    import torch
    from anticipate import detect as X
    from anticipate.pairing import Features
    run = Path(a.run); inp = run / "input"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    feats = Features(size=X.SIZE, device=dev); grid = X.SIZE // 14
    F = lambda ps: np.concatenate([feats(ps[i:i + 16]) for i in range(0, len(ps), 16)])
    good = DM.photos(inp / "good")
    test_good = DM.photos(inp / "test_good") if (inp / "test_good").is_dir() else good[-5:]
    train_good = good if (inp / "test_good").is_dir() else good[:-5]
    items = [{"image": p, "labels": ["good"], "mask": None} for p in test_good]
    for p in DM.photos(inp / "defects") + [x for d in sorted((inp / "defects").glob("*")) if d.is_dir() for x in DM.photos(d)]:
        m = p.with_name(p.stem + "_mask.png")
        items.append({"image": p, "labels": [p.parent.name if p.parent != inp / "defects" else "defect"],
                      "mask": m if m.exists() else None})
    imgs, masks = S.load_set(run / "08_drawings" / "named")
    r = X.evaluate_product(F(train_good), F([x["image"] for x in items]), [x["labels"] for x in items],
                           X.eval_masks([x["mask"] for x in items]), {"named": (F(imgs), X.grid_targets(masks, grid))},
                           device=dev, epochs=a.epochs, n_cal=min(10, max(2, len(train_good) // 4)))
    n_def = sum(x["labels"] != ["good"] for x in items)
    (run / "09_detector.json").write_text(json.dumps({"results": r, "n_good_test": len(items) - n_def, "n_defect_test": n_def,
                                                      "n_drawings": len(imgs)}, indent=1), encoding="utf-8")
    print({k: round(v["image_auroc"], 3) for k, v in r.items() if isinstance(v, dict) and "image_auroc" in v})


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("parts", "draw", "detect"):
        p = sub.add_parser(n); p.add_argument("--run", required=True)
    d = sub.choices["draw"]; d.add_argument("--n", type=int, default=12); d.add_argument("--steps", type=int, default=30)
    d.add_argument("--lora", choices=("mvtec_ad", "visa"), help="defect LoRA; default the training dataset in demo.json"); d.add_argument("--lora-dir", default=str(Path(__file__).resolve().parent.parent / "weights" / "lora"))
    sub.choices["detect"].add_argument("--epochs", type=int, default=40)
    a = ap.parse_args()
    {"parts": cmd_parts, "draw": cmd_draw, "detect": cmd_detect}[a.cmd](a)


if __name__ == "__main__":
    main()
