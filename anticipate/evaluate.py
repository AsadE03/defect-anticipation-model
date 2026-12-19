"""Stage E: score an anticipated defect list against a product's labelled defect types.

Coverage@k      share of labelled types named by at least one of the first k proposals
SpecCov@k       the same, but a proposal that names only a generic class (deformation, damage...) counts 0.5
Precision@k     share of the first k proposals that name a labelled type
SP, Lift        for a matched proposal: share of the real defect inside the predicted part, divided by the share
                of the image the part covers (predicting the whole object earns a lift of about one)

The automatic matcher compares sentence embeddings of the proposal and the label's written gloss. It is a
screening tool: R3 found it unreliable on bare labels, so human adjudication is the reported measure and
export_adjudication() writes the sheet for it.
"""
from __future__ import annotations

import re

import numpy as np

GENERIC = {"damage", "damaged", "defect", "deformation", "deformed", "contamination", "stain", "wear", "blemish",
           "misalignment", "crack", "scratch", "dent", "hole", "burn", "missing part", "chip"}
_model = None


def embed(texts):
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    return _model.encode(list(texts), normalize_embeddings=True)


def specificity(text: str) -> float:
    """1 for a specific defect name, 0.5 for a bare generic class word."""
    t = re.sub(r"[^a-z ]", " ", re.split(r"[;:]", text)[0].lower()).strip()
    return 0.5 if t in GENERIC or len(t.split()) == 1 and t.rstrip("s") in GENERIC else 1.0


def match_matrix(proposals: list[str], glosses: list[str], tau: float = 0.5) -> np.ndarray:
    if not proposals or not glosses:
        return np.zeros((len(proposals), len(glosses)), bool)
    return (embed(proposals) @ embed(glosses).T) >= tau


def score(proposals: list[str], labels: dict, k: int, tau: float = 0.5, match=None) -> dict:
    """proposals: ranked proposal texts; labels: {label: {gloss, part}}; match: optional human matrix."""
    P = proposals[:k]; L = list(labels)
    M = match[:k] if match is not None else match_matrix(P, [labels[l]["gloss"] for l in L], tau)
    spec = np.array([specificity(p) for p in P]) if P else np.zeros(0)
    covered = M.any(axis=0) if len(P) else np.zeros(len(L), bool)
    spec_cov = [(spec[M[:, j]].max() if M[:, j].any() else 0.0) for j in range(len(L))] if len(P) else [0.0] * len(L)
    return {"k": k, "coverage": float(covered.mean()), "spec_coverage": float(np.mean(spec_cov)),
            "precision": float(M.any(axis=1).mean()) if len(P) else 0.0,
            "covered": [L[j] for j in range(len(L)) if covered[j]],
            "missed": [L[j] for j in range(len(L)) if not covered[j]],
            "pairs": [(P[i], L[j]) for i in range(len(P)) for j in range(len(L)) if M[i, j]]}


def spatial(stats: list[dict]) -> dict:
    """stats: per test image, {inside, defect, part, image} pixel counts for one (label, predicted part)."""
    if not stats:
        return {"sp": None, "lift": None, "n": 0}
    sp = np.mean([s["inside"] / max(s["defect"], 1) for s in stats])
    frac = np.mean([s["part"] / max(s["image"], 1) for s in stats])
    return {"sp": round(float(sp), 3), "lift": round(float(sp / frac), 2) if frac > 0 else None, "n": len(stats)}


def export_adjudication(rows: list[dict], path: str):
    """One row per (product, labelled type) with each method's proposals, for blind human rating."""
    from openpyxl import Workbook
    wb = Workbook(); ws = wb.active; ws.title = "Adjudicate"
    keys = list(rows[0].keys()) if rows else []
    ws.append(keys)
    for r in rows:
        ws.append([r[k] for k in keys])
    wb.save(path)
