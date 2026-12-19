"""Stage C: rank candidate (defect mode, part) hypotheses.

score(h) = lambda * P_VLM(h | image, card) + (1 - lambda) * w_KB(h)
Camera-visible modes are listed before modes that need another test, in every arm.

The model only rates candidates that the knowledge base retrieved; it cannot add new ones. Without a GPU the
prior-only ranker is used (lambda = 0).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

QUALITY_WEIGHT = {"standard": 1.0, "regulation": 1.0, "manufacturer": 0.9, "peer_reviewed": 0.9, "textbook": 0.85,
                  "secondary": 0.7}


@dataclass
class Hypothesis:
    entry_id: str
    mode: str
    part: str
    render_class: str
    detectability: str
    source: str
    prior: float
    vlm: float | None = None
    score: float = 0.0
    prompt: str = ""
    extra: dict = field(default_factory=dict)


def build(card, entries, pair_fn, sources) -> list[Hypothesis]:
    """One hypothesis per (entry, paired part); the prior is the source quality spread over the entry's parts."""
    hyps = []
    for e in entries:
        parts = pair_fn(e, card)
        q = QUALITY_WEIGHT.get(sources[e.source["key"]]["quality"], 0.7)
        for p in parts:
            hyps.append(Hypothesis(e.id, e.mode, p, e.render_class, e.detectability, e.source["key"],
                                   prior=q / len(parts),
                                   prompt=f"{e.visual_descriptors}, on the {p} of a {card.product}, "
                                          f"industrial inspection photo, sharp focus"))
    return hyps


ASK = ("You are a manufacturing quality engineer. {card}\n\nCandidate defect: '{mode}' on the {part}. "
       "How likely is this defect to occur on this product during its production and handling? "
       "Answer with a single digit from 1 (very unlikely) to 5 (very likely).")


class VLMRanker:
    def __init__(self, model: str = "Qwen/Qwen2.5-VL-7B-Instruct", use_images: bool = True):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch = torch
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model, torch_dtype=torch.bfloat16,
                                                                        device_map="auto")
        self.proc = AutoProcessor.from_pretrained(model)
        self.use_images = use_images

    def _digit_ids(self):
        if not hasattr(self, "_ids"):
            tok = self.proc.tokenizer
            self._ids = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(1, 6)]
        return self._ids

    def rate(self, card, hyp: Hypothesis, images) -> float:
        """Expected rating from the model's probabilities over the digits 1-5 for its first answer token.

        Greedy decoding returned '3' for almost every candidate, so the integer answer carried no signal. The
        expected value keeps the model's graded preference (e.g. 2.6 vs 3.4) and needs one forward pass.
        """
        imgs = list(images) if self.use_images else []
        content = [{"type": "image"} for _ in imgs] + [
            {"type": "text", "text": ASK.format(card=card.summary(), mode=hyp.mode, part=hyp.part)}]
        prompt = self.proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
        inputs = self.proc(text=[prompt], images=imgs or None, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            logits = self.model(**inputs).logits[0, -1].float()
        probs = self.torch.softmax(logits[self._digit_ids()], dim=-1)
        ev = float((probs * self.torch.arange(1, 6, device=probs.device, dtype=probs.dtype)).sum())
        hyp.extra["vlm_probs"] = [round(float(x), 4) for x in probs]
        return (ev - 1) / 4


def rank(hyps: list[Hypothesis], lam: float = 0.7) -> list[Hypothesis]:
    """Ratings are min-max rescaled within the product so that the model's relative preference, not its overall
    level, is what moves the ranking; the raw value is kept in extra['vlm_raw']."""
    pmax = max((h.prior for h in hyps), default=1.0)
    rated = [h.vlm for h in hyps if h.vlm is not None]
    lo, hi = (min(rated), max(rated)) if rated else (0.0, 0.0)
    for h in hyps:
        p = h.prior / pmax
        if h.vlm is None:
            h.score = p
            continue
        h.extra.setdefault("vlm_raw", h.vlm)
        v = (h.extra["vlm_raw"] - lo) / (hi - lo) if hi - lo > 1e-6 else 0.5
        h.vlm = v
        h.score = lam * v + (1 - lam) * p
    # The system targets camera inspection: modes the knowledge base marks as visible with the configured camera
    # come first, and modes that need another test or imaging set-up follow, each group ordered by score.
    return sorted(hyps, key=lambda h: (h.detectability != "visible_as_configured", -h.score))


def top_k_modes(ranked: list[Hypothesis], k: int) -> list[Hypothesis]:
    """The top k distinct defect modes (each keeps its best part), which is what coverage is scored on."""
    out, seen = [], set()
    for h in ranked:
        if h.entry_id not in seen:
            seen.add(h.entry_id); out.append(h)
        if len(out) == k:
            break
    return out
