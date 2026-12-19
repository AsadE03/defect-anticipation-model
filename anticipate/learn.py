"""Learned relevance: which knowledge-base modes really occur on a product, learned on one dataset, used on another.

For every (card, entry) pair from soft retrieval, the features say how well the entry fits the card through the
ontology (same process, same process family, same material group, same part type), how close their texts are
(sentence embeddings of the card's description and the entry's mechanism and appearance), the source's quality and
whether the camera can see the mode. The label is whether the entry matches one of the product's labelled defect
types (the same automatic matcher as the coverage score). A logistic regression trained on the products of one
dataset then ranks the candidates of products from the other dataset, which it has never seen.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import knowledge as K

QUALITY = {"standard": 1.0, "regulation": 1.0, "manufacturer": 0.85, "peer_reviewed": 0.85, "textbook": 0.85,
           "secondary": 0.6}
NAMES = ["exact", "family", "family_any", "material", "part_type", "part_name", "text", "visible", "quality",
         "drawable", "bias"]


def entry_text(e) -> str:
    return f"{e.mode}: {e.visual_descriptors}; {e.mechanism}"


def proposal_text(e, part: str) -> str:
    """The text scored against the labels, as in report.evaluate_runs."""
    return f"{e.mode}: {e.visual_descriptors}, on the {part}; " + "; ".join(e.synonyms)


def text_sims(card, entries, embed=None) -> dict:
    if embed is None:
        from .evaluate import embed
    if not entries:
        return {}
    c = embed([card.summary()])[0]
    E = embed([entry_text(e) for e in entries])
    return {e.id: float(v) for e, v in zip(entries, E @ c)}


def featurise(card, kb, ont, sources, embed=None, top: int = 60):
    """Candidates (soft retrieval) and their feature matrix."""
    pool = K.retrieve_soft(card, kb, ont, top=10_000)
    sims = text_sims(card, [e for e, _ in pool], embed)
    cands = K.retrieve_soft(card, kb, ont, sims=sims, top=top)
    X = []
    for e, f in cands:
        q = QUALITY.get(sources[e.source["key"]]["quality"], 0.6)
        X.append([f["exact"], f["family"], f["family_any"], f["material"], f["part_type"], f["part_name"], f["text"],
                  f["visible"], q, float(e.shape in ("line", "spot", "edge", "area", "marking")), 1.0])
    return [e for e, _ in cands], np.array(X, dtype=np.float64).reshape(-1, len(NAMES))


def label(card, entries, glosses: dict, ont, tau: float = 0.5) -> np.ndarray:
    """1 if the entry (with its best part) matches any labelled defect type of the product."""
    from .evaluate import match_matrix
    labs = [v["gloss"] for v in glosses.values()]
    texts = [proposal_text(e, K.pair(e, card, ont)[0]) for e in entries]
    M = match_matrix(texts, labs, tau)
    return M.any(axis=1).astype(np.float64) if len(texts) else np.zeros(0)


def fit(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 3000, lr: float = 0.1) -> np.ndarray:
    """L2-regularised logistic regression, classes weighted to equal total weight."""
    w = np.zeros(X.shape[1])
    pos = max(y.sum(), 1.0); neg = max(len(y) - y.sum(), 1.0)
    sw = np.where(y > 0, len(y) / (2 * pos), len(y) / (2 * neg))
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w)))
        g = X.T @ (sw * (p - y)) / len(y) + l2 * np.r_[w[:-1], 0.0] / len(y)
        w -= lr * g
    return w


def predict(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(X @ w)))


def load_blind(dataset: str):
    """The blind knowledge base of a dataset (data_blind/<dataset>) as entries and sources."""
    import yaml
    d = K.DATA.parent / "data_blind" / dataset
    kb = [K.Entry(**r) for r in yaml.safe_load((d / "kb_blind.yaml").read_text(encoding="utf-8"))]
    return kb, yaml.safe_load((d / "sources_blind.yaml").read_text(encoding="utf-8"))


def load_family():
    """The process-family knowledge base (data_family/kb/*.yaml): entries written per process family, for no
    particular product, and their sources (data_family/sources/*.yaml)."""
    import yaml
    d = K.DATA.parent / "data_family"
    kb, src = [], {}
    for f in sorted((d / "kb").glob("*.yaml")):
        kb += [K.Entry(**r) for r in (yaml.safe_load(f.read_text(encoding="utf-8")) or [])]
    for f in sorted((d / "sources").glob("*.yaml")):
        src.update(yaml.safe_load(f.read_text(encoding="utf-8")) or {})
    return kb, src


def kb_for_test(test: str):
    """Knowledge base for testing on `test` without label knowledge of it: the blind entries of `test` plus the
    author entries written for the other dataset's products (whose author saw only that dataset's labels)."""
    blind, bsrc = load_blind(test)
    other = [e for e in K.load_kb() if not _written_for(e, test)]
    return blind + other, {**K.load_sources(), **bsrc}


def _written_for(e, dataset: str) -> bool:
    """Author entries were written per dataset: VisA entries live in data/kb/visa_products.yaml."""
    return (e.id.split(".")[0] in VISA_PREFIXES) == (dataset == "visa")


VISA_PREFIXES = {"candle", "softgel", "cashew", "gum", "snack", "pasta", "pcb"}


def load_glosses(dataset: str) -> dict:
    import yaml
    return yaml.safe_load((K.DATA / "glosses" / f"{dataset}.yaml").read_text(encoding="utf-8"))


def train(dataset: str, embed=None, out: Path | None = None, kb=None, sources=None) -> dict:
    """Train on every product of `dataset` (cards and glosses); returns and optionally saves the weights.
    `kb` and `sources` default to data/kb; pass another knowledge base (for example a blind one) to train on it."""
    kb, ont, src = kb or K.load_kb(), K.load_ontology(), sources or K.load_sources()
    gl = load_glosses(dataset)
    Xs, ys = [], []
    for key, card in K.load_cards(dataset=dataset).items():
        ents, X = featurise(card, kb, ont, src, embed)
        labs = {k: v for k, v in gl.get(key, {}).items() if v.get("gloss")}
        Xs.append(X); ys.append(label(card, ents, labs, ont))
    X, y = np.vstack(Xs), np.concatenate(ys)
    w = fit(X, y)
    model = {"trained_on": dataset, "features": NAMES, "weights": w.round(4).tolist(),
             "n": int(len(y)), "positives": int(y.sum())}
    if out:
        Path(out).write_text(json.dumps(model, indent=1), encoding="utf-8")
    return model


def rank_card(card, model: dict, embed=None, k: int | None = None, kb=None, sources=None):
    """Entries for a card ordered by the learned probability: [(entry, probability)]."""
    kb, ont, src = kb or K.load_kb(), K.load_ontology(), sources or K.load_sources()
    ents, X = featurise(card, kb, ont, src, embed)
    p = predict(np.array(model["weights"]), X)
    # cited knowledge first: entries whose process is on the card come first (ordered by the model), and the
    # learned transfer candidates fill the remaining places. Ranking all candidates by the model alone lost
    # coverage in both directions (VisA->MVTec AD 76.6% against 80.7%; MVTec AD->VisA 77.2% against 85.0%).
    order = np.lexsort((-p, -X[:, NAMES.index("exact")]))
    out = [(ents[i], float(p[i])) for i in order]
    return out[:k] if k else out
