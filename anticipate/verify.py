"""Check renders with the vision-language model: does the edited close-up show the described defect?

CLIP could not tell a real crack from an untouched surface (its scores differed by about 0.005 between tries, run 5).
Here Qwen2.5-VL sees the zoomed area before and after rendering, with the knowledge-base description, and the
probability of its first answer token being "Yes" rather than "No" scores the try. A try below the threshold is not
used, so a hypothesis can end as "not drawn" instead of showing a wrong render.

Runs after the inpainter is unloaded (the two do not fit on a 24 GB GPU together with the part finder).
"""
from __future__ import annotations

from PIL import Image

ASK = ("Image 1 is a close-up of a good {product}. Image 2 is the same area of another unit. "
       "Does image 2 show {defect} on the {part} that image 1 does not, and does it look like a real photograph "
       "of that defect? Answer Yes or No.")


class Verifier:
    def __init__(self, model: str = "Qwen/Qwen2.5-VL-7B-Instruct"):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch = torch
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model, torch_dtype=torch.bfloat16,
                                                                        device_map="auto")
        self.proc = AutoProcessor.from_pretrained(model)
        tok = self.proc.tokenizer
        self.yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "yes")]
        self.no = [tok.encode(w, add_special_tokens=False)[0] for w in ("No", "no")]

    def __call__(self, before: Image.Image, after: Image.Image, defect: str, part: str, product: str) -> float:
        content = [{"type": "image"}, {"type": "image"},
                   {"type": "text", "text": ASK.format(product=product, defect=defect, part=part)}]
        prompt = self.proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
        inputs = self.proc(text=[prompt], images=[before.resize((448, 448)), after.resize((448, 448))],
                           return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            logits = self.model(**inputs).logits[0, -1].float()
        p = self.torch.softmax(logits[self.yes + self.no], dim=-1)
        return float(p[: len(self.yes)].sum())
