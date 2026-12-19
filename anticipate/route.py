"""Detectability routing: send each anticipated defect mode to the check that can find it.

Every mode lands in one lane of the product's inspection plan:
- render:  visible to the station's camera and drawable (shape line, spot, edge, area or marking); rendered and
           used to train the inspection model;
- measure: visible but a change of shape, size, count or position (shape geometric or structural); checked by
           measuring the parts on the photo against the range learned from good units (measure.py);
- other imaging: needs a different camera set-up (side light, backlight, X-ray, rotation under light);
- other test: not visual at all (hardness, sensory, electrical); the entry's check_with names the test.

The entry's own detectability assumes the card's camera; the card's imaging tags can move a mode between lanes:
a mode whose check names a modality the station already has (for example backlight) becomes visible.
"""
from __future__ import annotations

import json
from pathlib import Path

DRAWABLE = {"line", "spot", "edge", "area", "marking"}
MEASURABLE = {"geometric", "structural"}
# words in a check's method that name an imaging set-up, and the imaging tag that provides it
MODALITY = {"backlight": "backlight", "side light": "side view", "low-angle": "side view", "side view": "side view"}


def lane(entry, card) -> str:
    det = entry.detectability
    if det == "other_imaging" and entry.check_with:
        method = entry.check_with.get("method", "").lower()
        if any(word in method and tag in card.imaging_tags for word, tag in MODALITY.items()):
            det = "visible_as_configured"
    if det == "visible_as_configured":
        return "measure" if entry.shape in MEASURABLE else "render" if entry.shape in DRAWABLE else "other imaging"
    return "other imaging" if det == "other_imaging" else "other test"


def plan(card, entries, ranked=None) -> dict:
    """The inspection plan for one product: each mode once, in ranked order when a ranking is given."""
    order = {}
    for i, h in enumerate(ranked or []):
        order.setdefault(h.entry_id, i)
    entries = sorted(entries, key=lambda e: order.get(e.id, len(order)))
    out = {"product": card.key, "imaging": card.imaging, "imaging_tags": card.imaging_tags,
           "lanes": {"render": [], "measure": [], "other imaging": [], "other test": []}}
    for e in entries:
        ln = lane(e, card)
        row = {"id": e.id, "mode": e.mode, "parts": e.feature_type, "shape": e.shape, "source": e.source["key"]}
        if ln == "measure":
            row["dimension"] = e.dimension
        if ln in ("other imaging", "other test"):
            cw = e.check_with or {}
            row.update(method=cw.get("method", "not specified"), measures=cw.get("measures", ""),
                       check_source=(cw.get("source") or {}).get("key"))
        out["lanes"][ln].append(row)
    out["counts"] = {k: len(v) for k, v in out["lanes"].items()}
    return out


def write(plan_: dict, out_dir: Path) -> Path:
    p = Path(out_dir) / "inspection_plan.json"
    p.write_text(json.dumps(plan_, indent=1), encoding="utf-8")
    return p
