"""One summary sheet per product: the ranked list, the predicted parts, renders, and where real defects fell."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

DEEP, MUTE, AMBER, RED, INK = "#1D4149", "#5C7276", "#C9873C", "#B44A3C", "#14262A"
LANE = {"visible_as_configured": "camera", "other_imaging": "other imaging", "not_visual": "other test"}


def summary_sheet(out: Path) -> Path:
    res = json.loads((out / "result.json").read_text(encoding="utf-8"))
    arm = res.get("final_arm", "prior")
    top = res["arms"][arm]["top_k"]
    renders = sorted(out.glob("render_*_panel.png"))
    spatial = sorted(out.glob("spatial_*_0.png"))[:6]
    n_rows = 1 + (1 if renders else 0) + (1 if spatial else 0)
    fig = plt.figure(figsize=(11, 3.6 * n_rows), dpi=130)
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig.suptitle(f"{res['product'].replace('_', ' ')}: anticipated defects ({arm} ranking)", fontsize=13,
                 color=DEEP, x=0.02, ha="left", weight="bold")
    # ranked list
    ax = fig.add_axes([0.02, 1 - 1.0 / n_rows, 0.55, 0.85 / n_rows]); ax.axis("off")
    for i, h in enumerate(top):
        col = INK if h["detectability"] == "visible_as_configured" else MUTE
        ax.text(0, 1 - i * 0.095, f"{i + 1:>2}. {h['mode']}", fontsize=10, color=col, va="top")
        ax.text(0.58, 1 - i * 0.095, f"{h['part']}", fontsize=9, color=MUTE, va="top")
        ax.text(0.83, 1 - i * 0.095, LANE[h["detectability"]], fontsize=9, color=AMBER if col == MUTE else MUTE,
                va="top")
    # predicted parts on a good photo
    if (out / "parts_overlay.png").exists():
        ax = fig.add_axes([0.6, 1 - 1.0 / n_rows, 0.38, 0.85 / n_rows]); ax.axis("off")
        ax.imshow(Image.open(out / "parts_overlay.png")); ax.set_title("predicted parts on a good photo", fontsize=9)
    # renders
    for i, p in enumerate(renders[:3]):
        ax = fig.add_axes([0.02, 1 - 2.0 / n_rows + 0.02 + (2 - i) * 0.3 / n_rows, 0.96, 0.28 / n_rows]); ax.axis("off")
        ax.set_title("rendered" if i == 0 else "", fontsize=9, loc="left")
        ax.imshow(Image.open(p))
    # where real defects fell
    for i, p in enumerate(spatial):
        ax = fig.add_axes([0.02 + i * 0.163, 0.02, 0.155, 0.85 / n_rows]); ax.axis("off")
        ax.imshow(Image.open(p)); ax.set_title(p.stem.replace("spatial_", "").rsplit("_", 1)[0], fontsize=8)
    path = out / "summary.png"
    fig.savefig(path, facecolor="white"); plt.close(fig)
    return path
