"""Score pipeline runs (and optionally MIRAGE's released proposals) against the MVTec AD labels."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
import yaml

from .evaluate import match_matrix, score, spatial
from .knowledge import DATA


def mirage_lists(path: str) -> dict[str, list[str]]:
    """MIRAGE's proposals per product as 'name: description', matching our 'mode; synonyms' in richness."""
    out: dict[str, list[str]] = {}
    names: dict[str, set] = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        text = re.sub(r"^\s*Please generate[^.]*\.\s*", "", r["defect_synonym"])
        m = re.match(r"([^:]{2,60}):\s*(.*)", text)
        if m and m.group(1).strip() not in names.setdefault(r["object"], set()):
            names[r["object"]].add(m.group(1).strip())
            out.setdefault(r["object"], []).append(m.group(1).strip() + ": " + m.group(2).split(".")[0])
    return out


def evaluate_runs(runs: Path, k: int = 10, mirage: str | None = None, text: str = "full") -> dict:
    """text='full': each proposal's name with its description (ours: synonyms, visual descriptors and part;
    MIRAGE: its released description). text='name': names only, for both."""
    glosses = yaml.safe_load((DATA / "glosses" / "mvtec_ad.yaml").read_text(encoding="utf-8"))
    from .knowledge import load_kb
    kb = {e.id: e for e in load_kb()}
    mir = mirage_lists(mirage) if mirage else {}
    if text == "name":
        mir = {k: [p.split(":")[0] for p in v] for k, v in mir.items()}
    per, summary = {}, {}
    if not runs.is_dir():
        raise SystemExit(f"no runs folder at {runs}; run `anticipate run` first")
    for d in sorted(p for p in runs.iterdir() if (p / "result.json").exists()):
        res = json.loads((d / "result.json").read_text(encoding="utf-8"))
        key = res["product"]; labels = glosses[key]
        per[key] = {}
        for arm, a in res["arms"].items():
            if text == "name":
                props = [h["mode"] for h in a["top_k"]]
            else:
                props = [f"{h['mode']}: {kb[h['entry_id']].visual_descriptors}, on the {h['part']}; "
                         + "; ".join(kb[h["entry_id"]].synonyms) for h in a["top_k"]]
            s = score(props, labels, k)
            # spatial plausibility for each covered label, using the part of the hypothesis that matched it
            sp_file = d / "spatial_stats.json"
            if sp_file.exists():
                stats = json.loads(sp_file.read_text(encoding="utf-8"))
                parts_by_mode = {p: h["part"] for p, h in zip(props, a["top_k"])}
                sp = {}
                for prop, lab in s["pairs"]:
                    part = parts_by_mode[prop]
                    if lab in stats and part in stats[lab]:
                        sp[lab] = {"part": part, **spatial(stats[lab][part]), "object": spatial(stats[lab]["object"])}
                s["spatial"] = sp
            per[key][arm] = s
        if key in mir:
            per[key]["mirage"] = score(mir[key], labels, k)
    methods = sorted({m for v in per.values() for m in v})
    for m in methods:
        vals = [v[m] for v in per.values() if m in v]
        summary[m] = {x: round(float(np.mean([v[x] for v in vals])), 3) for x in ("coverage", "spec_coverage", "precision")}
        lifts = [s["lift"] for v in vals for s in v.get("spatial", {}).values() if s.get("lift")]
        if lifts:
            summary[m]["median_lift"] = round(float(np.median(lifts)), 2)
        summary[m]["products"] = len(vals)
    return {"k": k, "summary": summary, "per_product": per}
